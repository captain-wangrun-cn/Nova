"""第四轮记忆行为蒸馏：Opus 4.6 请求 high，独立于旧三轮入口。

使用官方 Anthropic SDK 连接既有网关原生 Messages 接口。响应只能证明网关
接受请求，不能证明内部 effort 生效。每次请求先记账；失败/截断不写 raw。
--limit 是本次新增条数，--max-requests 是账本累计调用上限（含失败和重试）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import time
from datetime import datetime, timezone
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DEFAULT_BASE_URL = os.environ.get("NOVA_API_BASE_URL", "https://api.example.com")
DEFAULT_MODEL = "claude-opus-4-6-thinking"
DEFAULT_KEY_PATH = pathlib.Path(os.environ.get("NOVA_API_KEY_FILE", str(REPO / ".secrets/api.key")))
DEFAULT_OUT = REPO / "data/s5-samples/batch4-claude-raw.jsonl"
DEFAULT_REASONING = REPO / "data/s5-samples/batch4-claude-reasoning.jsonl"
DEFAULT_LEDGER = REPO / "data/s5-samples/batch4-claude-requests.jsonl"
THINKING = {"type": "adaptive"}
OUTPUT_CONFIG = {"effort": "high"}


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_row(path: pathlib.Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def fingerprint(spec: dict[str, Any], *, model: str, base_url: str) -> str:
    record = {"messages": spec["messages"], "model": model, "base_url": base_url.rstrip("/"),
              "max_tokens": spec["max_tokens"], "thinking": THINKING, "output_config": OUTPUT_CONFIG}
    return hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def request_args(spec: dict[str, Any], model: str) -> dict[str, Any]:
    messages = spec["messages"]
    if messages[0]["role"] != "system" or messages[-1]["role"] != "user":
        raise ValueError("需要首条 system 和末条 user")
    if any(m["role"] not in {"user", "assistant"} for m in messages[1:]):
        raise ValueError("历史只允许 user/assistant")
    return {"model": model, "max_tokens": spec["max_tokens"], "system": messages[0]["content"],
            "messages": messages[1:], "thinking": dict(THINKING), "output_config": dict(OUTPUT_CONFIG)}


def parse_response(body: dict[str, Any], model: str) -> tuple[str, str, dict[str, Any]]:
    if body.get("model") != model:
        raise ValueError("teacher_model_mismatch")
    blocks = body.get("content") or []
    if body.get("stop_reason") != "end_turn":
        raise ValueError("incomplete_response")
    if any(b.get("type") not in {"text", "thinking"} for b in blocks):
        raise ValueError("unexpected_content_block")
    text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    reasoning = "\n".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking").strip()
    if not text:
        raise ValueError("empty_text")
    meta = {"model": body["model"], "stop_reason": body["stop_reason"], "finish_reason": "stop",
            "usage": body.get("usage") or {}, "effort_requested": "high",
            "effort_effective": "unverified", "thinking": dict(THINKING),
            "output_config": dict(OUTPUT_CONFIG), "reasoning_len": len(reasoning)}
    return text, reasoning, meta


def rubric_check(content: str, rubric: dict[str, Any]) -> dict[str, Any]:
    from s5_clean_batch import criterion_hit

    groups = rubric["required_all_groups"]
    missing = [group for group in groups if not any(criterion_hit(phrase, content) for phrase in group)]
    forbidden = [pattern for pattern in rubric.get("forbidden_patterns", [])
                 if re.search(pattern, content, re.IGNORECASE)]
    return {"missing_groups": missing, "forbidden_hits": forbidden,
            "lexical_pass": not missing and not forbidden, "semantic_verified": False}


def pending_specs(specs: list[dict[str, Any]], existing: list[dict[str, Any]],
                  sidecars: list[dict[str, Any]], *, model: str, base_url: str) -> list[dict[str, Any]]:
    by_id = {s["id"]: s for s in specs}
    if len(by_id) != len(specs):
        raise ValueError("重复 spec id")
    done: set[str] = set()
    reasoning = {row["id"]: row for row in sidecars}
    for row in existing:
        ident = row["id"]
        if ident in done or ident not in by_id:
            raise ValueError("已有数据含重复或陌生 id")
        digest = fingerprint(by_id[ident], model=model, base_url=base_url)
        if row.get("meta", {}).get("request_hash") != digest or row["messages"][:-1] != by_id[ident]["messages"]:
            raise ValueError("题面或请求配置改变，拒绝按 id 跳过")
        if ident not in reasoning or reasoning[ident].get("request_hash") != digest:
            raise ValueError("已有样本缺兼容思考 sidecar")
        done.add(ident)
    return [s for s in specs if s["id"] not in done]


def token_lengths(specs: list[dict[str, Any]], maximum: int) -> dict[str, Any]:
    import chatfmt

    tok = chatfmt.load_tokenizer(local_files_only=True)
    lengths = [len(chatfmt.encode(tok, s["messages"])["input_ids"]) for s in specs]
    if any(n > maximum for n in lengths):
        raise ValueError(f"题面超过预检上限 {maximum} tokens")
    return {"min": min(lengths), "max": max(lengths), "limit": maximum}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--key-path", type=pathlib.Path, default=DEFAULT_KEY_PATH)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--reasoning-out", type=pathlib.Path, default=DEFAULT_REASONING)
    parser.add_argument("--ledger", type=pathlib.Path, default=DEFAULT_LEDGER)
    parser.add_argument("--limit", type=int, default=3, help="本次新增条数，0=全部待生成")
    parser.add_argument("--max-requests", type=int, default=110, help="累计请求数上限，含失败")
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--max-input-tokens", type=int, default=2048, help="CPU tokenizer 预检，不加载模型")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--repair", action="store_true", help="只补采6个已确认缺陷，独立raw/sidecar，新ID")
    args = parser.parse_args()
    if args.limit < 0 or args.max_requests < 1 or not 1 <= args.max_attempts <= 3:
        parser.error("limit>=0, max-requests>=1, max-attempts=1..3")
    if args.model != DEFAULT_MODEL:
        parser.error("第四轮只允许用户指定的 Opus 4.6，禁止隐式换教师")
    paths = [args.out.resolve(), args.reasoning_out.resolve(), args.ledger.resolve()]
    if len(set(paths)) != 3:
        parser.error("raw / reasoning / ledger 必须不同文件")
    from s5_mem_seeds4 import build_repair_specs_v4, build_specs_v4

    if args.repair:
        if args.out == DEFAULT_OUT:
            args.out = REPO / "data/s5-samples/batch4-claude-repair-raw.jsonl"
        if args.reasoning_out == DEFAULT_REASONING:
            args.reasoning_out = REPO / "data/s5-samples/batch4-claude-repair-reasoning.jsonl"
    specs = build_repair_specs_v4() if args.repair else build_specs_v4()
    todo = pending_specs(specs, read_jsonl(args.out), read_jsonl(args.reasoning_out),
                         model=args.model, base_url=args.base_url)
    lengths = token_lengths(specs, args.max_input_tokens)
    if args.limit:
        todo = todo[:args.limit]
    ledger = read_jsonl(args.ledger)
    calls = sum(row.get("event") == "request_started" for row in ledger)
    print(f"model={args.model} effort=high effective=unverified total={len(specs)} pending_this_run={len(todo)} calls={calls}/{args.max_requests} input_tokens={lengths}", flush=True)
    if args.dry_run or not todo:
        return
    if calls >= args.max_requests:
        raise SystemExit("累计调用达到上限；不继续付费请求")
    import anthropic

    key = args.key_path.read_text(encoding="utf-8-sig").strip()
    if not key:
        raise SystemExit("key 文件为空")
    ok = 0
    with anthropic.Anthropic(api_key=key, base_url=args.base_url, max_retries=0, timeout=180.0) as client:
        for spec in todo:
            digest = fingerprint(spec, model=args.model, base_url=args.base_url)
            for attempt in range(1, args.max_attempts + 1):
                if calls >= args.max_requests:
                    raise SystemExit("累计调用达到上限；失败仍计入")
                calls += 1
                stamp = datetime.now(timezone.utc).isoformat()
                append_row(args.ledger, {"event": "request_started", "call": calls, "id": spec["id"],
                                        "request_hash": digest, "created": stamp})
                body: dict[str, Any] = {}
                try:
                    response = client.messages.create(**request_args(spec, args.model))
                    body = response.model_dump()
                    content, reasoning, meta = parse_response(body, args.model)
                except (anthropic.APIError, ValueError) as exc:
                    status = getattr(exc, "status_code", None)
                    append_row(args.ledger, {"event": "request_failed", "call": calls, "id": spec["id"],
                                            "error_type": type(exc).__name__, "status": status,
                                            "usage": body.get("usage", {}), "stop_reason": body.get("stop_reason")})
                    print(f"FAIL {spec['id']} {type(exc).__name__} status={status} attempt={attempt}", flush=True)
                    transient = isinstance(exc, anthropic.APIConnectionError) or status in {408, 409, 429, 500, 502, 503, 504}
                    if not transient or attempt == args.max_attempts:
                        raise SystemExit("小批失败即停；不自动换模型/降低 effort/重采截断") from None
                    time.sleep(3.0 * attempt)
                    continue
                append_row(args.ledger, {"event": "request_completed", "call": calls, "id": spec["id"], "usage": meta["usage"]})
                append_row(args.reasoning_out, {"id": spec["id"], "request_hash": digest,
                                               "thinking": dict(THINKING), "output_config": dict(OUTPUT_CONFIG), "reasoning": reasoning})
                sample = {k: v for k, v in spec.items() if k not in {"temperature", "max_tokens", "messages"}}
                sample["messages"] = spec["messages"] + [{"role": "assistant", "content": content}]
                sample["meta"] = {**meta, "teacher": args.model, "endpoint": args.base_url.rstrip("/") + "/v1/messages",
                                  "created": stamp, "max_tokens": spec["max_tokens"], "request_hash": digest,
                                  "reasoning_sidecar": args.reasoning_out.name, "transport": "anthropic-sdk"}
                append_row(args.out, sample)
                ok += 1
                print(f"OK {spec['id']} words={len(content.split())} reason_len={len(reasoning)} calls={calls}", flush=True)
                break
    print(f"generated={ok} total={len(read_jsonl(args.out))} ledger_calls={calls}; 网关金额未提供，不推算实付成本", flush=True)


if __name__ == "__main__":
    main()
