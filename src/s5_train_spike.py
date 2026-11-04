"""S5 训练 spike：用 API 教师英文样本在本地 4060 上做小步数训练。

目的：
- 自写 Nova 双通路前向能被反向传播（bnb 4-bit 基座冻结）；
- 只训 `cross_blocks`（交叉注意力 + 门控 + 预测器）；
- 峰值显存 / step 时间 / `clocks.sm`；
- **少数据训练质量**（D54 之后的改动）：`--epochs` 多轮覆盖小数据集、
  `--accum` 梯度累积、`--lr-schedule cosine` + `--lr-warmup` 缓开局大步、
  `--eval-probes` + `--eval-every` 训练中跑 held-out 记忆行为评测并按行为
  存 best checkpoint —— loss 下降不等于行为变好（D54），选择依据只能是行为。

用法：
    & .\\.venv\\Scripts\\python.exe src\\s5_train_spike.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any

import torch
import torch.nn.functional as F

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

os.environ.setdefault("HF_HOME", str(REPO / ".hf-cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TMP", str(REPO / ".tmp"))
os.environ.setdefault("TEMP", os.environ["TMP"])

import chatfmt  # noqa: E402
from nova.loader import load_nova  # noqa: E402

DEFAULT_DATA = REPO / "data/s5-samples/gemini-3.1-flash-lite.jsonl"
DEFAULT_CLAUDE_DATA = (
    REPO / "data/s5-samples/batch200-claude-clean.jsonl",
    REPO / "data/s5-samples/batch2-claude-clean.jsonl",
    REPO / "data/s5-samples/batch3-claude-clean.jsonl",
)
DEFAULT_RESULTS = REPO / "reports/s5-train-spike-results.json"
DEFAULT_CKPT = REPO / ".tmp/s5-train-spike/cross_blocks.pt"


def load_checkpoint(nova, path: str | pathlib.Path) -> dict[str, Any]:
    """加载只含 cross_blocks 的 checkpoint，并校验模型结构。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "cross_blocks" not in checkpoint:
        raise ValueError(f"checkpoint 缺少 cross_blocks: {path}")
    model_name = checkpoint.get("model")
    if model_name not in (None, "Qwen/Qwen3-VL-4B-Instruct"):
        raise ValueError(f"checkpoint 基座不匹配: {model_name!r}")
    expected = nova.model.cross_blocks.state_dict()
    state = checkpoint["cross_blocks"]
    if set(state) != set(expected):
        missing = sorted(set(expected) - set(state))
        extra = sorted(set(state) - set(expected))
        raise ValueError(f"cross_blocks 键不匹配: missing={missing[:3]} extra={extra[:3]}")
    for key, value in state.items():
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(expected[key].shape):
            raise ValueError(f"cross_blocks.{key} 形状不匹配: {getattr(value, 'shape', None)}")
    nova.model.cross_blocks.load_state_dict(state)
    return checkpoint


def _data_paths(args) -> list[pathlib.Path]:
    if args.data:
        return list(args.data)
    return list(DEFAULT_CLAUDE_DATA if args.claude else (DEFAULT_DATA,))


def clock_sm() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip().splitlines()[0]
        return int(out)
    except Exception:
        return None


def lr_at(
    step: int,
    *,
    total: int,
    base_lr: float,
    warmup: int = 0,
    schedule: str = "constant",
) -> float:
    """第 `step` 个优化器步的学习率（纯函数；`--steps` 模式下逐步设置）。

    - `constant`：恒定，与旧行为逐位一致；
    - `cosine`：前 `warmup` 步线性升到 `base_lr`，之后余弦退火。
      少数据 + 少步数下开局大步最容易把基座行为训坏（D54：loss 降但记忆行为变差），
      余弦把坡修缓，且末段小步给行为评测留出"更接近基座"的候选点。
    """
    if schedule == "constant":
        return base_lr
    if schedule != "cosine":
        raise ValueError(f"lr schedule 只支持 constant / cosine，收到 {schedule!r}")
    warmup = max(0, int(warmup))
    if warmup and step < warmup:
        return base_lr * (step + 1) / warmup
    span = max(1, int(total) - warmup)
    progress = min(1.0, max(0.0, (step - warmup) / span))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def encode_sft(tok, messages: list[dict], max_len: int) -> tuple[list[int], list[int]]:
    """整段对话编码；历史位置 label = -100，只训最后一条 assistant。"""
    full_text = chatfmt.render(tok, messages, add_generation_prompt=False)
    prefix_text = chatfmt.render(tok, messages[:-1], add_generation_prompt=True)
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    prefix_ids = tok(prefix_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prefix_ids)] != prefix_ids:
        raise RuntimeError("assistant 前缀对不上；不能安全构造 labels")
    labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
    if max_len and len(full_ids) > max_len:
        # 保留最后一条 assistant，不能从左侧截断后把所有监督信号裁掉。
        full_ids = full_ids[-max_len:]
        labels = labels[-max_len:]
    if not any(label != -100 for label in labels):
        raise ValueError("截断后没有 assistant labels；请增大 --max-len")
    return full_ids, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova 本地 10 步训练 spike")
    parser.add_argument("--data", type=pathlib.Path, nargs="*", default=None)
    parser.add_argument("--claude", action="store_true", help="使用三个 Claude clean 批次")
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=20261018)
    parser.add_argument("--include-soft-warnings", action="store_true")
    parser.add_argument("--manifest", type=pathlib.Path, default=None)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-len", type=int, default=0, help="0 = 不截断；截断保留 assistant 尾部")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--optim", choices=("paged_adam8bit", "adam8bit"), default="paged_adam8bit")
    parser.add_argument(
        "--epochs", type=int, default=0,
        help=">0 时按 epoch 遍历全部样本（每 epoch 重洗牌），步数=ceil(epochs*N/accum)；默认 0=按 --steps",
    )
    parser.add_argument("--accum", type=int, default=1, help="梯度累积：一次优化器步消耗多少个样本")
    parser.add_argument(
        "--lr-schedule", choices=("constant", "cosine"), default="constant",
        help="cosine：--lr-warmup 步线性升温后余弦退火（少步数训练的默认建议）",
    )
    parser.add_argument("--lr-warmup", type=int, default=0, help="LR 线性升温步数（含在总步数内）")
    parser.add_argument(
        "--eval-probes", type=pathlib.Path, default=None,
        help="held-out 记忆探针 jsonl（s5_probe_manifest.py 产物）；训练中按行为评测",
    )
    parser.add_argument("--eval-every", type=int, default=0, help="每 N 个优化器步评一次；0=只在结束时评")
    parser.add_argument("--eval-max-probes", type=int, default=8, help="每次评测均匀抽取的探针数")
    parser.add_argument("--eval-max-len", type=int, default=2048)
    parser.add_argument("--eval-max-new", type=int, default=32)
    parser.add_argument(
        "--no-eval-at-start", action="store_true",
        help="跳过 step 0 的 base 行为评测（默认评测，用作'是否超过基座'的对照分）",
    )
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_RESULTS)
    parser.add_argument("--ckpt", type=pathlib.Path, default=DEFAULT_CKPT)
    args = parser.parse_args()
    if args.eval_every > 0 and not args.eval_probes:
        parser.error("--eval-every 需要同时给 --eval-probes")
    if args.accum < 1:
        parser.error("--accum 必须 >= 1")
    best_ckpt = args.ckpt.with_name(args.ckpt.stem + ".best.pt")

    paths = _data_paths(args)
    from s5_data import audit_rows, is_training_eligible, read_jsonl, split_by_group

    all_samples = read_jsonl(paths)
    if not all_samples:
        raise SystemExit(f"没有样本：{', '.join(map(str, paths))}")
    train_samples, holdout_samples, split_manifest = split_by_group(
        all_samples, holdout_fraction=args.holdout_fraction, seed=args.split_seed
    )
    train_samples = [
        sample for sample in train_samples if is_training_eligible(sample, args.include_soft_warnings)
    ]
    if not train_samples:
        raise SystemExit("分组切分后没有可训练样本")
    split_manifest.update(
        {
            "source_files": [str(path) for path in paths],
            "audit": audit_rows(all_samples),
            "train_ids": [sample.get("id") for sample in train_samples],
            "holdout_ids": [sample.get("id") for sample in holdout_samples],
            "excluded_train_ids": [
                sample.get("id")
                for sample in all_samples
                if sample not in train_samples and sample not in holdout_samples
            ],
            "include_soft_warnings": bool(args.include_soft_warnings),
        }
    )
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(split_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    samples = train_samples
    random.Random(args.split_seed).shuffle(samples)
    tok = chatfmt.load_tokenizer()
    encoded = [encode_sft(tok, s["messages"], args.max_len) for s in samples]
    print(
        f"samples={len(samples)} holdout={len(holdout_samples)} "
        f"excluded={len(split_manifest['excluded_train_ids'])}"
    )
    print("source_files=" + ",".join(str(path) for path in paths))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    nova, hf_model, _ = load_nova(quant="4bit", norm_impl="exact")
    visual = getattr(getattr(hf_model, "model", None), "visual", None)
    if visual is not None:
        try:
            visual.to("cpu")
            torch.cuda.empty_cache()
            print("visual_tower=cpu")
        except Exception as exc:  # pragma: no cover - 仅诊断
            print(f"visual_tower=keep ({exc.__class__.__name__}: {exc})")
    print(
        f"load_s={time.perf_counter() - t0:.1f} "
        f"alloc={torch.cuda.memory_allocated() / 1024**3:.2f} GiB"
    )

    nova.train()
    for p in nova.parameters():
        p.requires_grad_(False)
    for p in nova.model.cross_blocks.parameters():
        p.requires_grad_(True)
    trainable = [p for p in nova.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"trainable_params={n_trainable}")

    import bitsandbytes as bnb

    if args.optim == "paged_adam8bit":
        optimizer = bnb.optim.PagedAdam8bit(trainable, lr=args.lr)
    else:
        optimizer = bnb.optim.Adam8bit(trainable, lr=args.lr)

    # ---- 样本序列：epochs 模式每轮重洗牌；默认一次洗牌、循环取模（与旧行为一致）----
    # D54 的问题之一：10 步只见过 10/485 个样本。`--epochs` 让小数据集被真正覆盖。
    rng = random.Random(args.split_seed)
    accum = max(1, args.accum)
    if args.epochs > 0:
        sequence: list[int] = []
        for _epoch in range(args.epochs):
            order = list(range(len(encoded)))
            rng.shuffle(order)
            sequence.extend(order)
        total_steps = math.ceil(len(sequence) / accum)
    else:
        sequence = list(range(len(encoded)))
        total_steps = args.steps
    schedule_total = args.warmup + total_steps
    micro = 0

    def next_group() -> list[int]:
        """下一个优化器步消耗的样本下标（序列非整除 accum 时最后一组变短）。"""
        nonlocal micro
        if micro >= len(sequence):
            micro = 0
        group = sequence[micro : micro + accum]
        micro += len(group)
        return group

    def set_lr(step_idx: int) -> None:
        lr = lr_at(
            step_idx,
            total=schedule_total,
            base_lr=args.lr,
            warmup=args.lr_warmup,
            schedule=args.lr_schedule,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

    def micro_backward(sample_idx: int, group_size: int) -> dict:
        input_ids, labels = encoded[sample_idx]
        ids = torch.tensor([input_ids], device="cuda")
        targets = torch.tensor([labels], device="cuda")
        logits = nova(
            input_ids=ids,
            cross_mode="predictive",
            gradient_checkpointing=True,
        )
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            targets[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        (loss / group_size).backward()
        return {"sample": samples[sample_idx]["id"], "seq_len": len(input_ids), "loss": loss.item()}

    def run_step(step_idx: int) -> dict:
        idxs = next_group()
        set_lr(step_idx)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        micros = [micro_backward(i, len(idxs)) for i in idxs]
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        optimizer.step()
        torch.cuda.synchronize()
        step_s = time.perf_counter() - t0
        clock = clock_sm()
        base_grads = sum(p.grad is not None for p in nova.parameters() if not p.requires_grad)
        return {
            "step": step_idx,
            "sample": micros[0]["sample"],
            "samples": [m["sample"] for m in micros],
            "seq_len": max(m["seq_len"] for m in micros),
            "loss": sum(m["loss"] for m in micros) / len(micros),
            "grad_norm": float(grad_norm),
            "step_s": step_s,
            "clock_sm": clock,
            "peak_alloc_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
            "grad_none": sum(p.grad is None for p in trainable),
            "base_grads": base_grads,
        }

    def build_ckpt(step: int) -> dict:
        return {
            "cross_blocks": nova.model.cross_blocks.state_dict(),
            "step": step,
            "model": "Qwen/Qwen3-VL-4B-Instruct",
            "config": {
                "cross_mode": "predictive",
                "gradient_checkpointing": True,
                "lr": args.lr,
                "lr_schedule": args.lr_schedule,
                "lr_warmup": args.lr_warmup,
                "epochs": args.epochs,
                "accum": accum,
                "trainable": "cross_blocks",
                "source_files": [str(path) for path in paths],
                "split_seed": args.split_seed,
                "holdout_fraction": args.holdout_fraction,
                "train_ids": split_manifest["train_ids"],
                "holdout_ids": split_manifest["holdout_ids"],
                "excluded_train_ids": split_manifest["excluded_train_ids"],
            },
        }

    # ---- 训练中行为评测（D54：选择依据只能是行为，不能是 loss）----
    eval_rows: list[dict] = []
    eval_subset: list[dict] = []
    base_key: tuple[float, float, float] | None = None
    best: tuple[tuple[float, float, float], int] | None = None
    if args.eval_probes:
        from s5_eval_mem import (
            load_jsonl,
            run_probe,
            selection_key,
            select_eval_subset,
            summarize,
        )

        probes_all = load_jsonl(args.eval_probes)
        eval_subset = select_eval_subset(probes_all, args.eval_max_probes)
        print(f"eval_probes={len(probes_all)} subset={len(eval_subset)}")

        def behavior_eval(step: int) -> tuple[dict, tuple[float, float, float]]:
            # 先释放已消费的梯度再评测；评测在 inference_mode 里跑，结束后空 cache。
            # step 0 对应 base 对照分，必须用 off（纯基座）；训练后步数用 predictive
            eval_cross = "off" if step == 0 else "predictive"
            optimizer.zero_grad(set_to_none=True)
            was_training = nova.training
            nova.eval()
            rows: list[dict] = []
            try:
                for probe in eval_subset:
                    conditions = ["off"]
                    if "context" in probe and "memory_correct" in probe:
                        conditions += ["correct", "swap"]
                    elif probe.get("memory_messages"):
                        conditions.append("correct")
                        if len(probe["memory_messages"]) > 1:
                            conditions.append("swap")
                    for condition in conditions:
                        rows.append(
                            run_probe(
                                nova, tok, probe, condition,
                                args.eval_max_len, args.eval_max_new,
                                cross_mode=eval_cross,
                            )
                        )
            finally:
                if was_training:
                    nova.train()
                torch.cuda.empty_cache()
            summary = summarize(rows)
            return summary, selection_key(summary)

        if not args.no_eval_at_start:
            summary, base_key = behavior_eval(0)
            eval_rows.append(
                {"step": 0, "arm": "base", "key": list(base_key), "summary": summary})
            correct = summary["by_condition"].get("correct", {})
            print(
                f"[eval base] correct {correct.get('expected_hit', 0)}/{correct.get('total', 0)} "
                f"key={tuple(round(k, 4) for k in base_key)}"
            )

    warmup_records: list[dict] = []
    for i in range(args.warmup):
        rec = run_step(i)
        warmup_records.append(rec)
        print(
            f"[warmup {i + 1}/{args.warmup}] {rec['sample']} seq={rec['seq_len']} "
            f"loss={rec['loss']:.4f} step={rec['step_s']:.2f}s clock={rec['clock_sm']}MHz"
        )

    records: list[dict] = []
    for i in range(total_steps):
        global_step = args.warmup + i
        rec = run_step(global_step)
        records.append(rec)
        print(
            f"[step {i + 1}/{total_steps}] {rec['sample']} seq={rec['seq_len']} "
            f"loss={rec['loss']:.4f} grad={rec['grad_norm']:.3f} "
            f"step={rec['step_s']:.2f}s clock={rec['clock_sm']}MHz "
            f"peak={rec['peak_alloc_gib']:.2f}GiB"
        )
        run_eval = bool(eval_subset) and (
            i == total_steps - 1
            or (args.eval_every > 0 and (i + 1) % args.eval_every == 0)
        )
        if run_eval:
            summary, key = behavior_eval(global_step)
            eval_rows.append(
                {"step": global_step, "arm": "trained", "key": list(key), "summary": summary})
            if best is None or key > best[0]:
                best = (key, global_step)
                payload = build_ckpt(global_step)
                payload["behavior"] = {"step": global_step, "key": list(key), "summary": summary}
                best_ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(payload, best_ckpt)
                correct = summary["by_condition"].get("correct", {})
                print(
                    f"[eval {global_step}] correct {correct.get('expected_hit', 0)}/"
                    f"{correct.get('total', 0)} key={tuple(round(k, 4) for k in key)} "
                    f"-> best {best_ckpt.name}"
                )

    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_ckpt(args.warmup + total_steps), args.ckpt)
    print(f"checkpoint={args.ckpt}")

    step_times = [r["step_s"] for r in records]
    clocks = [r["clock_sm"] for r in records if r["clock_sm"] is not None]
    result = {
        "created": datetime.now(timezone.utc).isoformat(),
        "data": [str(path) for path in paths],
        "samples": [s["id"] for s in samples],
        "holdout_samples": [s["id"] for s in holdout_samples],
        "split": split_manifest,
        "config": {
            "steps": args.steps,
            "total_steps": total_steps,
            "warmup": args.warmup,
            "lr": args.lr,
            "lr_schedule": args.lr_schedule,
            "lr_warmup": args.lr_warmup,
            "epochs": args.epochs,
            "accum": accum,
            "max_len": args.max_len,
            "grad_clip": args.grad_clip,
            "optim": args.optim,
            "cross_mode": "predictive",
            "gradient_checkpointing": True,
            "quant": "4bit",
            "norm_impl": "exact",
            "eval_probes": str(args.eval_probes) if args.eval_probes else None,
            "eval_every": args.eval_every,
            "eval_max_probes": args.eval_max_probes,
        },
        "trainable_params": n_trainable,
        "warmup": warmup_records,
        "records": records,
        "behavior_evals": eval_rows,
        "selection": {
            "base_key": list(base_key) if base_key is not None else None,
            "best": {"step": best[1], "key": list(best[0])} if best else None,
            "beats_base": bool(best and base_key is not None and best[0] > base_key),
        },
        "best_checkpoint": str(best_ckpt) if best else None,
        "summary": {
            "loss_first": records[0]["loss"],
            "loss_last": records[-1]["loss"],
            "step_s_median": statistics.median(step_times),
            "step_s_min": min(step_times),
            "step_s_max": max(step_times),
            "clock_sm_min": min(clocks) if clocks else None,
            "clock_sm_max": max(clocks) if clocks else None,
            "peak_alloc_gib": max(r["peak_alloc_gib"] for r in records),
            "peak_reserved_gib": max(r["peak_reserved_gib"] for r in records),
            "grad_none_last": records[-1]["grad_none"],
            "base_grads_last": records[-1]["base_grads"],
        },
        "checkpoint": str(args.ckpt),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"results={args.out}")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
