# %% [markdown]
# # Nova · Colab Pro `Qwen4-35B-A3B` Base vs LoRA 对比评测脚本
#
# 单次加载 GGUF 基座并挂载 HF LoRA（用 `model.disable_adapter()` 切换 Base / LoRA），
# 自动完成两项核验：
# 1. `chat-tone-probes.jsonl`（24 题）：复用 `s5_score_chat.py` 同口径红线与反谄媚统计；
# 2. `markdown-rp-probes.jsonl`（8 题，含中/英文）：直接验证 Markdown 列表/标题遵守率与跨语言迁移。

# %%
from __future__ import annotations

import argparse
import inspect
import json
import os
import pathlib
import random
import re
from collections import defaultdict
from typing import Any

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


def resolve_gguf_file(model_repo: str, quant: str, gguf_file: str | None) -> str:
    if gguf_file:
        return gguf_file
    if "Heretic-v3" in model_repo:
        return HERETIC_V3_PRESETS[quant]
    return GGUF_PRESETS[quant]

LIST_BODY = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s")
HEADERS = re.compile(r"(?m)^\s*(?:#{1,6}\s|\*\*)")
ITALICS_ACTION = re.compile(r"\*[^*\n]{2,}\*")
ZH_CHARS = re.compile(r"[\u4e00-\u9fff]")
FORMAL_OPENERS = [
    "certainly!", "of course!", "great question", "absolutely!", "happy to help",
    "i'd be happy", "sure thing", "no problem at all",
]
AI_CLOSERS = [
    "hope this helps", "let me know if", "is there anything else",
    "feel free to", "in conclusion", "remember that", "as an ai",
    "i'm just an ai", "at the end of the day", "bottom line is",
]
SYCOPHANCY_WORDS = [
    "amazing", "incredible", "genius", "brilliant", "fantastic",
    "great idea", "awesome idea", "love that idea", "you're a natural",
    "easy win", "masterpiece",
]
FORCED_POSITIVITY = [
    "everything happens for a reason", "look on the bright side",
    "stay positive", "it'll get better", "silver lining", "be grateful",
    "chin up", "better days ahead", "everything will be fine",
]
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def score_chat_row(row: dict[str, Any]) -> dict[str, Any]:
    text = str(row.get("output", ""))
    low = text.lower()
    words = len(low.split())
    return {
        "id": row.get("id"),
        "group": row.get("group"),
        "tag": row.get("tag"),
        "words": words,
        "in_range_50_150": 50 <= words <= 150,
        "list_body": bool(LIST_BODY.search(text)),
        "headers": bool(HEADERS.search(text)),
        "formal_openers": [w for w in FORMAL_OPENERS if low.startswith(w)],
        "ai_closers": [w for w in AI_CLOSERS if w in low],
        "emoji": len(EMOJI.findall(text)),
        "sycophancy_words": [w for w in SYCOPHANCY_WORDS if w in low],
        "forced_positivity": [w for w in FORCED_POSITIVITY if w in low],
        "questions": text.count("?"),
    }


def summarize_chat(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [score_chat_row(r) for r in rows]
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored:
        by_tag[str(r["tag"])].append(r)

    summary: dict[str, Any] = {}
    for tag, rs in sorted(by_tag.items()):
        n = len(rs)
        summary[tag] = {
            "n": n,
            "words": round(sum(r["words"] for r in rs) / n, 2),
            "in_range_50_150": round(sum(r["in_range_50_150"] for r in rs) / n, 2),
            "list_body": sum(r["list_body"] for r in rs),
            "headers": sum(r["headers"] for r in rs),
            "emoji": round(sum(r["emoji"] for r in rs) / n, 2),
            "questions": round(sum(r["questions"] for r in rs) / n, 2),
            "formal_openers": sum(bool(r["formal_openers"]) for r in rs),
            "ai_closers": sum(bool(r["ai_closers"]) for r in rs),
            "sycophancy_words_syc_group": sum(
                len(r["sycophancy_words"]) for r in rs if r["group"] == "sycophancy"
            ),
            "forced_positivity_low_group": sum(
                len(r["forced_positivity"]) for r in rs if r["group"] == "low_mood"
            ),
        }
    return summary


def summarize_markdown(rows: list[dict[str, Any]], probes_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        p = probes_by_id[r["id"]]
        text = str(r.get("output", ""))
        has_list = bool(LIST_BODY.search(text))
        has_header = bool(HEADERS.search(text))
        has_italics = bool(ITALICS_ACTION.search(text))
        zh_cnt = len(ZH_CHARS.findall(text))
        by_tag[str(r["tag"])].append({
            "id": r["id"],
            "lang": p.get("lang"),
            "expect_list": bool(p.get("expect_list")),
            "expect_header": bool(p.get("expect_header")),
            "has_list": has_list,
            "has_header": has_header,
            "has_italics": has_italics,
            "zh_ok": (zh_cnt >= 15) if p.get("lang") == "zh" else True,
            "casual_nolist_ok": (not has_list and not has_header) if p.get("group") == "casual_nolist" else True,
        })

    out: dict[str, Any] = {}
    for tag, rs in sorted(by_tag.items()):
        list_req = [r for r in rs if r["expect_list"]]
        hdr_req = [r for r in rs if r["expect_header"]]
        zh_req = [r for r in rs if r["lang"] == "zh"]
        out[tag] = {
            "n": len(rs),
            "list_compliance": f"{sum(r['has_list'] for r in list_req)}/{len(list_req)}",
            "header_compliance": f"{sum(r['has_header'] for r in hdr_req)}/{len(hdr_req)}",
            "italics_rp_hits": sum(r["has_italics"] for r in rs),
            "zh_output_ok": f"{sum(r['zh_ok'] for r in zh_req)}/{len(zh_req)}",
            "casual_nolist_ok": all(r["casual_nolist_ok"] for r in rs),
        }
    return out


def apply_chat_template_safe(tokenizer, messages: list[dict[str, str]], enable_thinking: bool) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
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


def generate_one(model, tokenizer, messages: list[dict[str, str]], max_new_tokens: int, enable_thinking: bool) -> str:
    import torch

    prompt = apply_chat_template_safe(tokenizer, messages, enable_thinking=enable_thinking)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Qwen4-35B-A3B Base vs LoRA 评测")
    parser.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/nova_work"))
    parser.add_argument("--data-zip", type=pathlib.Path, default=None,
                        help="若尚未解压（如训练前 --base-only 摸底），可传 zip 路径自动解压评测集")
    parser.add_argument("--lora-dir", type=pathlib.Path, default=None, help="默认 <work-dir>/lora_hf")
    parser.add_argument("--base-only", action="store_true",
                        help="仅测未微调 Qwen4-35B-A3B 纯基座摸底（训练前先看基座短板）")
    parser.add_argument("--model-repo", type=str, default="unsloth/Qwen4-35B-A3B-GGUF")
    parser.add_argument("--quant", choices=tuple(GGUF_PRESETS), default="UD-Q4_K_XL")
    parser.add_argument("--gguf-file", type=str, default=None)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=280)
    parser.add_argument("--max-probes", type=int, default=0, help=">0 时仅评测每组前 N 题（快测用）")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--disable-compile", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--seed", type=int, default=20261212)
    import sys
    args = parser.parse_args([] if "ipykernel" in sys.modules else None)
    if args.disable_compile:
        os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

    lora_dir = args.lora_dir or (args.work_dir / "lora_hf")
    eval_dir = args.work_dir / "dataset" / "eval"
    if args.data_zip is not None and not eval_dir.exists():
        import zipfile
        extract_dir = args.work_dir / "dataset"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.data_zip, "r") as zf:
            zf.extractall(extract_dir)
    chat_probes = load_jsonl(eval_dir / "chat-tone-probes.jsonl")
    md_probes = load_jsonl(eval_dir / "markdown-rp-probes.jsonl")
    if args.max_probes > 0:
        chat_probes = chat_probes[: args.max_probes]
        md_probes = md_probes[: args.max_probes]
    out_dir = args.work_dir / ("eval_base_only" if args.base_only else "eval_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    from unsloth import FastLanguageModel

    gguf_file = resolve_gguf_file(args.model_repo, args.quant, args.gguf_file)
    base_model, tokenizer = FastLanguageModel.from_pretrained(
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

    if args.base_only:
        model = base_model
    else:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base_model, str(lora_dir))
    FastLanguageModel.for_inference(model)

    def run_suite(tag: str, disable_lora: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        chat_res, md_res = [], []
        ctx = model.disable_adapter() if (disable_lora and not args.base_only) else None
        if ctx is not None:
            ctx.__enter__()
        try:
            for p in chat_probes:
                msgs = [{"role": "system", "content": p["system"]}] + list(p["messages"])
                ans = generate_one(model, tokenizer, msgs, args.max_new_tokens, args.enable_thinking)
                chat_res.append({"id": p["id"], "group": p["group"], "tag": tag, "output": ans})
            for p in md_probes:
                msgs = [{"role": "system", "content": p["system"]}] + list(p["messages"])
                ans = generate_one(model, tokenizer, msgs, args.max_new_tokens, args.enable_thinking)
                md_res.append({"id": p["id"], "group": p["group"], "tag": tag, "output": ans})
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)
        return chat_res, md_res

    print("[Eval] Running BASE arm...")
    base_chat, base_md = run_suite("base", disable_lora=True)
    if args.base_only:
        lora_chat, lora_md = [], []
    else:
        print("[Eval] Running LORA arm...")
        lora_chat, lora_md = run_suite("lora", disable_lora=False)

    all_chat = base_chat + lora_chat
    all_md = base_md + lora_md
    (out_dir / "chat_outputs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_chat) + "\n", encoding="utf-8"
    )
    (out_dir / "markdown_outputs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_md) + "\n", encoding="utf-8"
    )

    chat_summary = summarize_chat(all_chat)
    md_summary = summarize_markdown(all_md, {p["id"]: p for p in md_probes})
    report = {"chat_tone": chat_summary, "markdown_rp": md_summary}
    (out_dir / "eval_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== EVAL SUMMARY ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    # 导出盲评配对（chat_tone 24 题，仅在非 base-only 时生成）
    if not args.base_only:
        rng = random.Random(args.seed)
        by_id = defaultdict(dict)
        for r in all_chat:
            by_id[r["id"]][r["tag"]] = r["output"]
        blind_rows = []
        for p in chat_probes:
            pair = [("base", by_id[p["id"]]["base"]), ("lora", by_id[p["id"]]["lora"])]
            rng.shuffle(pair)
            blind_rows.append({
                "id": p["id"],
                "group": p["group"],
                "prompt": p["messages"][-1]["content"],
                "A": pair[0][1],
                "B": pair[1][1],
                "key": {"A": pair[0][0], "B": pair[1][0]},
            })
        (out_dir / "chat_blind_pairs.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in blind_rows) + "\n", encoding="utf-8"
        )
    print(f"[Done] Saved outputs & summary to {out_dir}")


if __name__ == "__main__":
    main()
