"""S5 训练 spike：用 5 条 API 教师英文样本，在本地 4060 上跑 10 步。

目的不是质量，是验证：
- 自写 Nova 双通路前向能被反向传播（bnb 4-bit 基座冻结）；
- 只训 `cross_blocks`（交叉注意力 + 门控 + 预测器）；
- 峰值显存 / step 时间 / `clocks.sm`。

用法：
    & .\\.venv\\Scripts\\python.exe src\\s5_train_spike.py
"""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_RESULTS)
    parser.add_argument("--ckpt", type=pathlib.Path, default=DEFAULT_CKPT)
    args = parser.parse_args()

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

    def run_step(step_idx: int) -> dict:
        input_ids, labels = encoded[step_idx % len(encoded)]
        ids = torch.tensor([input_ids], device="cuda")
        targets = torch.tensor([labels], device="cuda")
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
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
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        optimizer.step()
        torch.cuda.synchronize()
        step_s = time.perf_counter() - t0
        clock = clock_sm()
        base_grads = sum(p.grad is not None for p in nova.parameters() if not p.requires_grad)
        return {
            "step": step_idx,
            "sample": samples[step_idx % len(samples)]["id"],
            "seq_len": len(input_ids),
            "loss": loss.item(),
            "grad_norm": float(grad_norm),
            "step_s": step_s,
            "clock_sm": clock,
            "peak_alloc_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
            "grad_none": sum(p.grad is None for p in trainable),
            "base_grads": base_grads,
        }

    warmup_records: list[dict] = []
    for i in range(args.warmup):
        rec = run_step(i)
        warmup_records.append(rec)
        print(
            f"[warmup {i + 1}/{args.warmup}] {rec['sample']} seq={rec['seq_len']} "
            f"loss={rec['loss']:.4f} step={rec['step_s']:.2f}s clock={rec['clock_sm']}MHz"
        )

    records: list[dict] = []
    for i in range(args.steps):
        rec = run_step(args.warmup + i)
        records.append(rec)
        print(
            f"[step {i + 1}/{args.steps}] {rec['sample']} seq={rec['seq_len']} "
            f"loss={rec['loss']:.4f} grad={rec['grad_norm']:.3f} "
            f"step={rec['step_s']:.2f}s clock={rec['clock_sm']}MHz "
            f"peak={rec['peak_alloc_gib']:.2f}GiB"
        )

    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "cross_blocks": nova.model.cross_blocks.state_dict(),
            "step": args.steps,
            "model": "Qwen/Qwen3-VL-4B-Instruct",
            "config": {
                "cross_mode": "predictive",
                "gradient_checkpointing": True,
                "lr": args.lr,
                "trainable": "cross_blocks",
                "source_files": [str(path) for path in paths],
                "split_seed": args.split_seed,
                "holdout_fraction": args.holdout_fraction,
                "train_ids": split_manifest["train_ids"],
                "holdout_ids": split_manifest["holdout_ids"],
                "excluded_train_ids": split_manifest["excluded_train_ids"],
            },
        },
        args.ckpt,
    )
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
            "warmup": args.warmup,
            "lr": args.lr,
            "max_len": args.max_len,
            "grad_clip": args.grad_clip,
            "optim": args.optim,
            "cross_mode": "predictive",
            "gradient_checkpointing": True,
            "quant": "4bit",
            "norm_impl": "exact",
        },
        "trainable_params": n_trainable,
        "warmup": warmup_records,
        "records": records,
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
