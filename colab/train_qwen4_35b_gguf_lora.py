# %% [markdown]
# # Nova · Colab Pro `Qwen4-35B-A3B` GGUF LoRA 训练脚本
#
# 适用环境：Google Colab Pro（**务必开启 High-RAM**，GPU 选 `L4 24GB` 或 `A100 40GB`）。
# 1. 先上传本地生成的脱敏纯 JSONL 包：`data/colab-pack/nova_colab_jsonl_pack.zip`
# 2. 若在 Colab Notebook 中运行，可直接按 `# %%` 分节粘贴，或在终端运行：
#    `python colab/train_qwen4_35b_gguf_lora.py --data-zip /content/nova_colab_jsonl_pack.zip`

# %%
# ==============================================================================
# Cell 1 · Colab Pro 依赖安装（仅在 Colab 首次启动时执行；本地跳过）
# ==============================================================================
# !pip install -q sentencepiece protobuf "datasets>=4.7.0,<5.0.0" "huggingface_hub>=0.34.0" hf_transfer
# !pip install -q --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth
# !unsloth install-kernels
# !pip install -q --no-deps --upgrade "torchao>=0.16.0" "transformers>=5.18.0" "trl>=1.15.0"
# !pip install -q --no-deps --upgrade "unsloth>=2026.12.4" "unsloth_zoo>=2026.12.3" "gguf>=0.17.0"

from __future__ import annotations

import argparse
import inspect
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import zipfile
from typing import Any

# %%
GGUF_PRESETS: dict[str, str] = {
    "UD-Q4_K_XL": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    "UD-IQ4_XS": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "UD-Q3_K_XL": "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
    "UD-Q2_K_XL": "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
}

HERETIC_V3_PRESETS: dict[str, str] = {
    "UD-Q4_K_XL": "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf",
    "UD-IQ4_XS": "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-IQ4_XS-00001-of-00002.gguf",
    "UD-Q3_K_XL": "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q3_K_XL-00001-of-00002.gguf",
    "UD-Q2_K_XL": "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q2_K_XL-00001-of-00002.gguf",
}


TARGET_PRESETS: dict[str, str | list[str]] = {
    "attn-deltanet": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
    ],
    "attn-deltanet-shexp": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
        "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj",
    ],
    "all-linear": "all-linear",
}


def resolve_target_modules(model: Any, raw_tm: str) -> str | list[str]:
    """解析目标 LoRA 模块；对 attn-deltanet-shexp 动态扫描并生成排除 routed experts 的精确正则。"""
    key = raw_tm.strip()
    if key == "attn-deltanet-shexp":
        attn_leaves = {
            "q_proj", "k_proj", "v_proj", "o_proj",
            "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
        }
        shexp_leaves = {"gate_proj", "up_proj", "down_proj"}
        matched_attn: list[str] = []
        matched_shexp: list[str] = []
        for name, mod in model.named_modules():
            if not hasattr(mod, "weight"):
                continue
            if ".experts." in name or name.endswith(".experts"):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf in attn_leaves:
                matched_attn.append(name)
            elif "shared_expert" in name and leaf in shexp_leaves:
                matched_shexp.append(name)
        print(
            f"[TargetModules attn-deltanet-shexp] matched attn/deltanet={len(matched_attn)}, "
            f"shared_expert={len(matched_shexp)}"
        )
        if matched_shexp:
            print(f"[TargetModules sample shexp] {matched_shexp[:4]}")
        else:
            print("[TargetModules WARN] 未发现 shared_expert.* 线性层，退回 attn-deltanet")
            return list(TARGET_PRESETS["attn-deltanet"])
        # 必须返回带点号的列表（而非正则 str），以避开 Unsloth MoE 钩子对裸 gate/up/down_proj 自动注入 256 路由专家
        return list(TARGET_PRESETS["attn-deltanet-shexp"])
    if key in TARGET_PRESETS:
        return TARGET_PRESETS[key]
    return [m.strip() for m in key.split(",") if m.strip()]


def resolve_gguf_file(model_repo: str, quant: str, gguf_file: str | None) -> str:
    if gguf_file:
        return gguf_file
    if "Heretic-v3" in model_repo:
        return HERETIC_V3_PRESETS[quant]
    return GGUF_PRESETS[quant]


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def apply_chat_template_safe(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool = False,
) -> str:
    """兼容支持或不支持 enable_thinking 参数的 Qwen4 tokenizer。"""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        sig = inspect.signature(tokenizer.apply_chat_template)
        if "enable_thinking" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            kwargs["enable_thinking"] = enable_thinking
    except (TypeError, ValueError):
        pass
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)


def split_think_content(text: str) -> tuple[str | None, str]:
    """拆分 <think>...</think> 与正文；若无 <think> 返回 (None, text)。"""
    m = THINK_BLOCK_RE.match(text)
    if not m:
        return None, text
    return m.group(1).strip(), m.group(2).lstrip("\r\n")


def detect_thinking_template_mode(tokenizer, enable_thinking: bool) -> dict[str, Any]:
    """实测当前 tokenizer.apply_chat_template 在 thinking 下的真实渲染行为。"""
    probe_prefix = apply_chat_template_safe(
        tokenizer,
        [{"role": "user", "content": "hi"}],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    prefix_ends_with_think = probe_prefix.rstrip().endswith("<think>")

    probe_with_rc = apply_chat_template_safe(
        tokenizer,
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "reasoning_content": "R_PROBE", "content": "A_PROBE"},
        ],
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    uses_reasoning_field = ("R_PROBE" in probe_with_rc) and ("<think>" in probe_with_rc)

    probe_inline = apply_chat_template_safe(
        tokenizer,
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "<think>\nR_INLINE\n</think>\n\nA_INLINE"},
        ],
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    inline_think_count = probe_inline.count("<think>")

    return {
        "prefix_ends_with_think": prefix_ends_with_think,
        "uses_reasoning_field": uses_reasoning_field,
        "inline_think_count": inline_think_count,
        "probe_prefix_tail": probe_prefix[-60:],
        "probe_inline_tail": probe_inline[-120:],
        "probe_with_rc_tail": probe_with_rc[-120:],
    }


def prepare_messages_for_template(
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool,
    template_info: dict[str, Any],
) -> list[dict[str, str]]:
    """把末条 assistant 里的 <think> 规范化，适配不同 Qwen3/4 Jinja chat_template。

    - 若模板原生支持 `reasoning_content` 字段（且内联 `<think>` 会导致双 `<think>`），
      则把末条 assistant 拆成 `reasoning_content` + `content`（秒回无思考时 `reasoning_content=""`）。
    - 若模板不支持 `reasoning_content`，但 `enable_thinking=True` 时 `prefix` 会自动带 `<think>`，
      则给无 `<think>` 的秒回样本补上 `<think>\n\n</think>\n\n`，让模型学会立刻闭合思考秒回。
    """
    out = [dict(m) for m in messages]
    if not enable_thinking or not out or out[-1].get("role") != "assistant":
        return out

    last = out[-1]
    think_body, answer_body = split_think_content(str(last.get("content", "")))
    if template_info.get("uses_reasoning_field"):
        if think_body is not None:
            last["reasoning_content"] = think_body
            last["content"] = answer_body
        else:
            last["reasoning_content"] = ""
            last["content"] = answer_body
    else:
        if think_body is None and template_info.get("prefix_ends_with_think"):
            last["content"] = f"<think>\n\n</think>\n\n{answer_body}"
        elif think_body is not None:
            last["content"] = f"<think>\n{think_body}\n</think>\n\n{answer_body}"
    return out


def encode_last_assistant_sft(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    max_seq_len: int,
    enable_thinking: bool = False,
    template_info: dict[str, Any] | None = None,
) -> dict[str, list[int]]:
    """只对最后一条 assistant 监督；system/历史对话/末条 user 全部设为 -100。

    关键原因（承接 D52/D60）：
    `mem` 样本包含 6-14 轮人工构造的前置历史（含合成 assistant 回复），
    只有最后一条 assistant 是教师高质量输出；若全量 assistant 都算 loss，会学坏模板。
    """
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("每条训练样本必须以 assistant 回复结尾")

    if template_info is None:
        template_info = detect_thinking_template_mode(tokenizer, enable_thinking)
    norm_messages = prepare_messages_for_template(
        messages, enable_thinking=enable_thinking, template_info=template_info
    )

    full_text = apply_chat_template_safe(
        tokenizer, norm_messages, add_generation_prompt=False, enable_thinking=enable_thinking
    )
    prefix_text = apply_chat_template_safe(
        tokenizer, norm_messages[:-1], add_generation_prompt=True, enable_thinking=enable_thinking
    )

    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]

    # 若 tokenizer 在 thinking/非 thinking 下向 prefix 注入了不同换行导致前缀不对齐，退回 <|im_start|>assistant\n 定位
    if full_ids[: len(prefix_ids)] != prefix_ids:
        marker = "<|im_start|>assistant\n"
        idx = full_text.rfind(marker)
        if idx == -1:
            raise RuntimeError("无法定位最后一条 assistant 起点，请检查 chat_template")
        prefix_ids = tokenizer(
            full_text[: idx + len(marker)], add_special_tokens=False
        )["input_ids"]
        if full_ids[: len(prefix_ids)] != prefix_ids:
            raise RuntimeError("assistant 前缀 token 对齐失败")

    labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
    if max_seq_len > 0 and len(full_ids) > max_seq_len:
        # 从左侧截断最早历史，完整保留最后一条 assistant 监督信号
        full_ids = full_ids[-max_seq_len:]
        labels = labels[-max_seq_len:]

    active = sum(1 for x in labels if x != -100)
    if active == 0:
        raise ValueError(f"截断后无有效 assistant label（len={len(full_ids)}），请增大 max_seq_len")

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def resolve_data_files(
    data_zip: pathlib.Path | None,
    work_dir: pathlib.Path,
    variant: str,
) -> tuple[pathlib.Path, pathlib.Path]:
    if data_zip is not None:
        extract_dir = work_dir / "dataset"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(data_zip, "r") as zf:
            for name in zf.namelist():
                if not name.endswith(".jsonl"):
                    raise RuntimeError(f"拒绝解压非 jsonl 文件: {name}")
            zf.extractall(extract_dir)
    else:
        extract_dir = work_dir

    prefix = "sillytavern_no4o" if variant == "no4o" else "sillytavern"
    train_path = extract_dir / "mixed" / f"{prefix}_train.jsonl"
    val_path = extract_dir / "mixed" / f"{prefix}_val.jsonl"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"未找到切分文件: {train_path} / {val_path}")
    return train_path, val_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Pro Unsloth Qwen4-35B-A3B GGUF LoRA 训练")
    parser.add_argument("--data-zip", type=pathlib.Path, default=pathlib.Path("/content/nova_colab_jsonl_pack.zip"))
    parser.add_argument("--train-jsonl", type=pathlib.Path, default=None,
                        help="直接指定训练 JSONL（优先级高于 --data-zip）")
    parser.add_argument("--val-jsonl", type=pathlib.Path, default=None,
                        help="直接指定验证 JSONL（可选；不传且 --eval-strategy no 时跳过验证集）")
    parser.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/nova_work"))
    parser.add_argument("--variant", choices=("balanced", "no4o"), default="balanced",
                        help="balanced=路线A含10.9%%精选4o(526训/60验,0%%tool)；no4o=纯RP+Mem(475训/47验)")
    parser.add_argument("--model-repo", type=str, default="unsloth/Qwen4-35B-A3B-GGUF")
    parser.add_argument("--quant", choices=tuple(GGUF_PRESETS), default="UD-Q4_K_XL",
                        help="High-RAM+L4/A100 推荐 UD-Q4_K_XL 或 UD-IQ4_XS；若 RAM<40GB 降到 UD-Q3_K_XL / UD-Q2_K_XL")
    parser.add_argument("--gguf-file", type=str, default=None, help="自定义 GGUF 路径（覆盖 --quant）")
    parser.add_argument("--max-seq-len", type=int, default=1024,
                        help="打包数据集最长仅 ~2195 字符(~600 tokens)，1024 零截断且可减少 CPU offload 层数")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--target-modules", type=str, default="attn-deltanet",
                        help="attn-deltanet（默认）；attn-deltanet-shexp（含 shared_expert MLP，避开 256 路由专家）；all-linear；或逗号分隔列表")
    parser.add_argument("--init-lora-dir", type=pathlib.Path, default=None,
                        help="可选：从已有 HF LoRA 目录加载初始权重继续增量训练（如 Sleep v1 -> v2）")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=-1, help=">0 时覆盖 epochs，用于快测/基准步速")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="24GB 4090 上 attn-deltanet 支持 4~8；实测 BS=8(grad-accum=1) 达 2.16 samples/s (~4-6min/epoch)")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--eval-strategy", choices=("steps", "epoch", "no"), default="epoch",
                        help="默认 epoch 末评估一次，避免 66 步内反复跑全量验证集拖慢 40%%")
    parser.add_argument("--save-strategy", choices=("steps", "epoch", "no"), default="epoch")
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--disable-compile", action="store_true",
                        help="设置 UNSLOTH_COMPILE_DISABLE=1，冷启动从 83s 降至 ~28s 并避免长编译")
    parser.add_argument("--enable-thinking", action="store_true",
                        help="训练数据无思考段，默认关闭 thinking 模板")
    parser.add_argument("--skip-gguf-export", action="store_true",
                        help="仅保存 HF PEFT LoRA，不导出 GGUF LoRA")
    parser.add_argument("--gguf-lora-quant", choices=("f16", "q8_0"), default="f16",
                        help="导出给 llama.cpp --lora 使用的 LoRA GGUF 精度（推荐 f16 或 q8_0）")
    parser.add_argument("--llama-cpp-dir", type=pathlib.Path, default=None,
                        help="若已存在本地 llama.cpp 仓库，直接用 convert_lora_to_gguf.py 离线导出 GGUF LoRA")
    args = parser.parse_args([] if "ipykernel" in sys.modules else None)

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    if args.disable_compile:
        os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.train_jsonl is not None:
        train_path = args.train_jsonl
        val_path = args.val_jsonl
        train_rows = load_jsonl(train_path)
        val_rows = load_jsonl(val_path) if val_path is not None else []
        print(f"[Data] train={len(train_rows)} ({train_path}), val={len(val_rows)} ({val_path})")
    else:
        train_path, val_path = resolve_data_files(args.data_zip, args.work_dir, args.variant)
        train_rows = load_jsonl(train_path)
        val_rows = load_jsonl(val_path)
        print(f"[Data] train={len(train_rows)}, val={len(val_rows)}, variant={args.variant}")

    # %%
    # ==========================================================================
    # Cell 2 · 加载 Unsloth Qwen4-35B-A3B GGUF 基座（offload_layers="auto"）
    # ==========================================================================
    from unsloth import FastLanguageModel  # 必须在 transformers/trl 之前导入
    import torch
    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq
    from trl import SFTConfig, SFTTrainer

    gguf_file = resolve_gguf_file(args.model_repo, args.quant, args.gguf_file)
    print(f"[Model] loading {args.model_repo} :: {gguf_file} (gguf_packed=True, offload_layers='auto')")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_repo,
        gguf_file=gguf_file,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=False,
        gguf_packed=True,
        offload_layers="auto",
        offload_embedding="auto",
        local_files_only=args.local_files_only,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    target_modules = resolve_target_modules(model, args.target_modules)

    try:
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            target_modules=target_modules,
            lora_alpha=args.lora_alpha,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
        )
    except Exception as exc:
        if args.target_modules.strip() == "attn-deltanet-shexp" and isinstance(target_modules, str):
            print(f"[TargetModules WARN] 正则模式失败 ({exc})，回退到显式后缀列表")
            model = FastLanguageModel.get_peft_model(
                model,
                r=args.lora_r,
                target_modules=list(TARGET_PRESETS["attn-deltanet-shexp"]),
                lora_alpha=args.lora_alpha,
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=args.seed,
            )
        else:
            raise

    # 核查 LoRA 注入分布：确保不会误中 256 个路由专家导致显存爆炸
    n_attn_lora = n_shexp_lora = n_routed_lora = 0
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".experts." in pname:
            n_routed_lora += 1
        elif "shared_expert" in pname:
            n_shexp_lora += 1
        else:
            n_attn_lora += 1
    print(
        f"[LoRA Distribution] attn/deltanet={n_attn_lora} tensors, "
        f"shared_expert={n_shexp_lora} tensors, routed_experts={n_routed_lora} tensors"
    )
    if args.target_modules.strip() in ("attn-deltanet", "attn-deltanet-shexp") and n_routed_lora > 0:
        raise RuntimeError(f"误注入了 {n_routed_lora} 个路由专家张量，立即中止以防 OOM！")
    if args.init_lora_dir is not None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file as load_safetensors

        st_path = args.init_lora_dir / "adapter_model.safetensors"
        if not st_path.exists():
            raise FileNotFoundError(f"未找到初始 LoRA 权重: {st_path}")
        init_sd = load_safetensors(str(st_path))
        res_load = set_peft_model_state_dict(model, init_sd)
        missing = getattr(res_load, "missing_keys", [])
        unexpected = getattr(res_load, "unexpected_keys", [])
        print(
            f"[Init LoRA] loaded {len(init_sd)} tensors from {st_path} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
        if unexpected:
            raise RuntimeError(f"Init LoRA 存在未预期键（前5个）: {unexpected[:5]}")
    model.print_trainable_parameters()

    # %%
    # ==========================================================================
    # Cell 3 · 预编码数据集（严格只监督最后一条 assistant 回复）
    # ==========================================================================
    template_info = detect_thinking_template_mode(tokenizer, args.enable_thinking)
    print("[Template Mode]", json.dumps(template_info, ensure_ascii=False))

    # 抽样打印有思考与无思考样本的实际监督片段，杜绝双 <think> 或模板错位
    preview_idxs = [0]
    for i, r in enumerate(train_rows):
        has_t = "<think>" in str(r["messages"][-1].get("content", ""))
        if not has_t and i not in preview_idxs:
            preview_idxs.append(i)
            break
    for i, r in enumerate(train_rows):
        has_t = "<think>" in str(r["messages"][-1].get("content", ""))
        if has_t and i not in preview_idxs:
            preview_idxs.append(i)
            break

    train_encoded = [
        encode_last_assistant_sft(
            tokenizer,
            r["messages"],
            max_seq_len=args.max_seq_len,
            enable_thinking=args.enable_thinking,
            template_info=template_info,
        )
        for r in train_rows
    ]
    val_encoded = [
        encode_last_assistant_sft(
            tokenizer,
            r["messages"],
            max_seq_len=args.max_seq_len,
            enable_thinking=args.enable_thinking,
            template_info=template_info,
        )
        for r in val_rows
    ]

    for idx in preview_idxs[:3]:
        enc = train_encoded[idx]
        sup_ids = [t for t in enc["labels"] if t != -100]
        sup_txt = tokenizer.decode(sup_ids, skip_special_tokens=False)
        print(
            f"[Supervised Preview idx={idx} id={train_rows[idx].get('id')} "
            f"total={len(enc['input_ids'])} sup={len(sup_ids)}]\n{sup_txt[:320]}"
        )

    all_enc = train_encoded + val_encoded
    max_tok_len = max(len(x["input_ids"]) for x in all_enc)
    avg_sup = sum(sum(1 for t in x["labels"] if t != -100) for x in train_encoded) / len(train_encoded)
    print(f"[Tokenize] max_len={max_tok_len}/{args.max_seq_len}, avg_supervised_tokens={avg_sup:.1f}")

    train_ds = Dataset.from_list(train_encoded)
    val_ds = Dataset.from_list(val_encoded) if val_encoded else None
    effective_eval_strategy = "no" if val_ds is None else args.eval_strategy

    # %%
    # ==========================================================================
    # Cell 4 · SFTTrainer 训练（Cosine LR + Val Loss 监控）
    # ==========================================================================
    output_dir = args.work_dir / "checkpoints"
    use_bf16 = torch.cuda.is_bf16_supported()

    sft_args = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        optim="adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=1 if args.max_steps > 0 else 5,
        eval_strategy=effective_eval_strategy,
        eval_steps=args.eval_steps,
        save_strategy=args.save_strategy,
        save_steps=args.eval_steps,
        save_total_limit=3,
        load_best_model_at_end=(effective_eval_strategy != "no" and args.save_strategy == effective_eval_strategy),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        args=sft_args,
    )

    gpu_stats = torch.cuda.get_device_properties(0)
    print(f"[GPU] {gpu_stats.name}, VRAM={gpu_stats.total_memory / 1024**3:.1f} GiB, bf16={use_bf16}")
    train_result = trainer.train()
    print("[Train Done]", train_result.metrics)

    # %%
    # ==========================================================================
    # Cell 5 · 保存 HF PEFT LoRA 与 llama.cpp 兼容 GGUF LoRA
    # ==========================================================================
    hf_lora_dir = args.work_dir / "lora_hf"
    model.save_pretrained(str(hf_lora_dir))
    tokenizer.save_pretrained(str(hf_lora_dir))
    print(f"[Saved HF LoRA] -> {hf_lora_dir}")

    if not args.skip_gguf_export:
        gguf_lora_dir = args.work_dir / "lora_gguf"
        gguf_lora_dir.mkdir(parents=True, exist_ok=True)
        llama_cpp_dir = args.llama_cpp_dir
        if llama_cpp_dir is None and pathlib.Path("/root/nova/llama.cpp/convert_lora_to_gguf.py").exists():
            llama_cpp_dir = pathlib.Path("/root/nova/llama.cpp")

        if llama_cpp_dir is not None and (llama_cpp_dir / "convert_lora_to_gguf.py").exists():
            # 仅拷 config + tokenizer 文件（严禁带 model.safetensors.index.json，否则会找不存在的 safetensors）
            base_cfg_dir = args.work_dir / "_base_cfg_only"
            base_cfg_dir.mkdir(parents=True, exist_ok=True)
            model_dir = pathlib.Path(args.model_repo)
            if model_dir.is_dir():
                for fn in (
                    "config.json", "tokenizer.json", "tokenizer_config.json",
                    "vocab.json", "merges.txt", "generation_config.json", "chat_template.jinja",
                ):
                    if (model_dir / fn).exists():
                        shutil.copy2(model_dir / fn, base_cfg_dir / fn)
                base_arg = ["--base", str(base_cfg_dir)]
            else:
                base_arg = ["--base-model-id", args.model_repo]

            out_gguf = gguf_lora_dir / f"nova_{args.gguf_lora_quant}.gguf"
            cmd = [
                sys.executable,
                str(llama_cpp_dir / "convert_lora_to_gguf.py"),
                str(hf_lora_dir),
                *base_arg,
                "--outfile", str(out_gguf),
                "--outtype", args.gguf_lora_quant,
            ]
            subprocess.run(cmd, check=True)
            print(f"[Saved GGUF LoRA via llama.cpp] -> {out_gguf}")
        else:
            model.save_pretrained_gguf(
                str(gguf_lora_dir),
                tokenizer,
                save_method="lora",
                quantization_method=args.gguf_lora_quant,
            )
            print(f"[Saved GGUF LoRA] -> {gguf_lora_dir}")


if __name__ == "__main__":
    main()
