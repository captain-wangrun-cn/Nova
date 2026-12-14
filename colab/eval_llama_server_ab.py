"""通过 llama-server OpenAI 兼容接口高速跑 Base vs LoRA 盲测并导出统计 + 人工对照表。

支持四个评测套件：
1. `sleep30`: D71 第一觉空上下文 30 题盲测（new_mem / noise_resist / general_keep）
2. `logic30`: 30 题中文硬逻辑盲测（从未入训）
3. `markdown8`: 8 题中英文酒馆 Markdown 格式尺子
4. `scheme1_val`: Wave 1 held-out 30 题（核查自适应 <think> 长度带：秒回 0 思考 / 轻助手短思考 / 深度 RP）

用法示例：
  python colab/eval_llama_server_ab.py \
    --base-url http://127.0.0.1:8080/v1 \
    --arm base \
    --suite sleep30 \
    --data-dir /root/nova/verify_pack \
    --out-dir /root/nova/eval_out
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

THINK_RE = re.compile(r"<think>(.*?)</think>\s*(.*)", re.DOTALL)
LIST_BODY = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s")
HEADERS = re.compile(r"(?m)^\s*(?:#{1,6}\s|\*\*)")
ZH_CHARS = re.compile(r"[\u4e00-\u9fff]")

CN_AI_CLICHES = [
    "作为一个人工智能",
    "作为AI",
    "作为一名AI",
    "希望这能帮到你",
    "希望对你有帮助",
    "如果你有任何其他问题",
    "随时告诉我",
    "总而言之",
    "综上所述",
    "值得注意的是",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def call_chat_completion(
    base_url: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    timeout: int = 180,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": 20261213,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    raw_content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")

    # 兼容未开启 reasoning_content 拆分、直接把 <think> 吐在 content 里的情况
    if not reasoning and "<think>" in raw_content:
        m = THINK_RE.search(raw_content)
        if m:
            reasoning = m.group(1).strip()
            answer = m.group(2).strip()
        else:
            # 未闭合 <think>（说明思考超长把 max_tokens 耗光了）
            reasoning = raw_content.split("<think>", 1)[1].strip()
            answer = ""
    else:
        answer = raw_content.strip()

    usage = data.get("usage") or {}
    return {
        "reasoning": reasoning,
        "answer": answer,
        "raw_content": raw_content,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "elapsed_s": round(dt, 2),
        "think_chars": len(reasoning),
        "answer_chars": len(answer),
        "ai_cliches": [c for c in CN_AI_CLICHES if c in answer],
    }


def load_suite_items(suite: str, data_dir: Path) -> list[dict[str, Any]]:
    if suite == "sleep30":
        return load_jsonl(data_dir / "sleep_eval30.jsonl")
    if suite == "sleep_v2_20":
        return load_jsonl(data_dir / "sleep_v2_eval20.jsonl")
    if suite == "logic30":
        return load_jsonl(data_dir / "logic_eval30.jsonl")
    if suite == "markdown8":
        raw = load_jsonl(data_dir / "markdown_rp_probes.jsonl")
        out = []
        for r in raw:
            msgs = [{"role": "system", "content": r["system"]}] + list(r["messages"])
            out.append({**r, "messages": msgs})
        return out
    if suite == "scheme1_val":
        raw = load_jsonl(data_dir / "scheme1_val.jsonl")
        out = []
        for r in raw:
            msgs = r["messages"]
            # 去掉最后一条参考 assistant，只保留推理输入
            assert msgs[-1]["role"] == "assistant"
            ref = msgs[-1]["content"]
            out.append({
                "id": r["id"],
                "category": r["category"],
                "messages": msgs[:-1],
                "reference_answer": ref,
            })
        return out
    raise ValueError(f"Unknown suite: {suite}")


def summarize_markdown8(rows: list[dict[str, Any]]) -> dict[str, Any]:
    list_req = [r for r in rows if r.get("expect_list")]
    hdr_req = [r for r in rows if r.get("expect_header")]
    zh_req = [r for r in rows if r.get("lang") == "zh"]
    list_ok = sum(bool(LIST_BODY.search(r["answer"])) for r in list_req)
    hdr_ok = sum(bool(HEADERS.search(r["answer"])) for r in hdr_req)
    zh_ok = sum(len(ZH_CHARS.findall(r["answer"])) >= 15 for r in zh_req)
    return {
        "n": len(rows),
        "list_compliance": f"{list_ok}/{len(list_req)}",
        "header_compliance": f"{hdr_ok}/{len(hdr_req)}",
        "zh_ok": f"{zh_ok}/{len(zh_req)}",
        "avg_think_chars": round(sum(r["think_chars"] for r in rows) / max(1, len(rows)), 1),
        "truncated": sum(r.get("finish_reason") == "length" for r in rows),
    }


def summarize_scheme1_val(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[str(r.get("category", "unknown"))].append(r)
    out: dict[str, Any] = {}
    for cat, rs in sorted(by_cat.items()):
        tcs = sorted(r["think_chars"] for r in rs)
        acs = sorted(r["answer_chars"] for r in rs)
        out[cat] = {
            "n": len(rs),
            "think_chars_min": tcs[0],
            "think_chars_median": tcs[len(tcs) // 2],
            "think_chars_max": tcs[-1],
            "zero_think_count": sum(tc == 0 for tc in tcs),
            "no_close_think_count": sum(r["think_chars"] > 0 and r["answer_chars"] == 0 for r in rs),
            "answer_chars_median": acs[len(acs) // 2],
            "ai_cliche_hits": sum(len(r["ai_cliches"]) > 0 for r in rs),
            "truncated": sum(r.get("finish_reason") == "length" for r in rs),
        }
    return out


def summarize_generic(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tcs = sorted(r["think_chars"] for r in rows)
    acs = sorted(r["answer_chars"] for r in rows)
    return {
        "n": len(rows),
        "think_chars_median": tcs[len(tcs) // 2] if tcs else 0,
        "think_chars_max": tcs[-1] if tcs else 0,
        "answer_chars_median": acs[len(acs) // 2] if acs else 0,
        "empty_answers": sum(len(r["answer"].strip()) == 0 for r in rows),
        "no_close_think": sum(r["think_chars"] > 0 and len(r["answer"].strip()) == 0 for r in rows),
        "truncated": sum(r.get("finish_reason") == "length" for r in rows),
        "ai_cliche_hits": sum(len(r["ai_cliches"]) > 0 for r in rows),
        "total_elapsed_s": round(sum(r["elapsed_s"] for r in rows), 1),
    }


def write_compare_md(
    suite: str,
    base_rows: list[dict[str, Any]],
    lora_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    by_id_base = {r["id"]: r for r in base_rows}
    by_id_lora = {r["id"]: r for r in lora_rows}
    lines = [f"# {suite} · Base vs LoRA 逐题对照\n"]
    for b in base_rows:
        rid = b["id"]
        l = by_id_lora.get(rid, {})
        meta_tag = b.get("group") or b.get("topic") or b.get("category") or ""
        user_q = b["messages"][-1]["content"] if b.get("messages") else ""
        lines.append(f"## {rid} ({meta_tag})\n")
        lines.append(f"**用户提问**：{user_q}\n")
        if b.get("expected_key_points"):
            lines.append("**评分要点**：" + " | ".join(b["expected_key_points"]) + "\n")
        if b.get("forbidden_points"):
            lines.append("**禁答雷区**：" + " | ".join(b["forbidden_points"]) + "\n")
        if b.get("trap_to_avoid"):
            lines.append(f"**逻辑陷阱**：{b['trap_to_avoid']}\n")
        lines.append(
            f"### Base (think={b['think_chars']}字, ans={b['answer_chars']}字, {b['finish_reason']})\n"
            f"- `<think>`: {b['reasoning'][:350]}\n"
            f"- **正文**:\n{b['answer']}\n"
        )
        if l:
            lines.append(
                f"### LoRA (think={l['think_chars']}字, ans={l['answer_chars']}字, {l['finish_reason']})\n"
                f"- `<think>`: {l['reasoning'][:350]}\n"
                f"- **正文**:\n{l['answer']}\n"
            )
        lines.append("---\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--arm", required=True, help="如 base / sleep_lora / scheme1_lora")
    parser.add_argument("--suite", required=True, choices=("sleep30", "sleep_v2_20", "logic30", "markdown8", "scheme1_val"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--compare-with-base", type=Path, default=None,
                        help="传入同套件 base JSONL 路径时，额外生成并排对照 Markdown")
    args = parser.parse_args()

    items = load_suite_items(args.suite, args.data_dir)
    if args.limit > 0:
        items = items[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for i, item in enumerate(items, 1):
        res = call_chat_completion(
            args.base_url,
            item["messages"],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        row = {**item, "arm": args.arm, **res}
        results.append(row)
        print(
            f"[{args.suite}/{args.arm}] {i:02d}/{len(items)} {item['id']} "
            f"think={res['think_chars']} ans={res['answer_chars']} "
            f"{res['finish_reason']} {res['elapsed_s']}s",
            flush=True,
        )

    out_jsonl = args.out_dir / f"{args.suite}_{args.arm}.jsonl"
    write_jsonl(out_jsonl, results)

    summary = summarize_generic(results)
    if args.suite == "markdown8":
        summary["markdown8"] = summarize_markdown8(results)
    elif args.suite == "scheme1_val":
        summary["by_category"] = summarize_scheme1_val(results)
    summary["wall_s"] = round(time.perf_counter() - t_start, 1)

    out_sum = args.out_dir / f"{args.suite}_{args.arm}_summary.json"
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Summary {args.suite}/{args.arm}]", json.dumps(summary, ensure_ascii=False))

    if args.compare_with_base is not None and args.compare_with_base.exists():
        base_rows = load_jsonl(args.compare_with_base)
        cmp_md = args.out_dir / f"{args.suite}_base_vs_{args.arm}.md"
        write_compare_md(args.suite, base_rows, results, cmp_md)
        print(f"[Compare MD] -> {cmp_md}")


if __name__ == "__main__":
    main()
