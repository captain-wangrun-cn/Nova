"""只读读取 ZCode 本地 SQLite 会话库，提取 GLM-5.4 对话与原生 reasoning。

设计要点（承接 D69 / D72）：
1. 强制 `mode=ro` 只读打开 `db.sqlite`，避免与正在运行的 ZCode 产生写锁冲突。
2. 完整保留 `part(type='reasoning')` 与非 synthetic `part(type='text')`，便于后续
   做思维链长度统计、长度归一化与 sidecar 溯源。
3. 自动检测 ZCode 编程宿主噪音（工具调用、仓库/文件视角泄露）与特殊控制符污染。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import sqlite3
import sys
from typing import Any

DEFAULT_ZCODE_DB = pathlib.Path.home() / ".zcode" / "cli" / "db" / "db.sqlite"

CONTROL_TOKEN_RE = re.compile(r"<\|im_(?:start|end)\|>|<\|endoftext\|>")
HOST_LEAK_PATTERNS = [
    re.compile(r"(?:当前工作区|当前目录|本地仓库|不需要调用工具|无需调用工具|未调用工具|没有读取文件)"),
    re.compile(r"\b(?:read_file|write_file|edit_file|run_command|bash|workspace)\b", re.IGNORECASE),
]


def open_readonly_db(db_path: pathlib.Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"未找到 ZCode 数据库: {db_path}")
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=5.0)


def _fmt_ts(ts_ms: int | None) -> str:
    if not ts_ms:
        return "-"
    # ZCode 时间戳为毫秒级 Unix 时间
    sec = ts_ms / 1000.0 if ts_ms > 10_000_000_000 else float(ts_ms)
    return dt.datetime.fromtimestamp(sec).strftime("%Y-%m-%d %H:%M:%S")


def list_sessions(
    db_path: pathlib.Path,
    *,
    limit: int = 20,
    title_contains: str | None = None,
) -> list[dict[str, Any]]:
    con = open_readonly_db(db_path)
    try:
        cur = con.cursor()
        sql = (
            "SELECT s.id, s.title, s.directory, s.time_created, s.time_updated, "
            "  (SELECT COUNT(*) FROM message m WHERE m.session_id = s.id) AS msg_cnt "
            "FROM session s "
            "WHERE s.time_deleted IS NULL "
        )
        params: list[Any] = []
        if title_contains:
            sql += "AND s.title LIKE ? "
            params.append(f"%{title_contains}%")
        sql += "ORDER BY s.time_updated DESC LIMIT ?"
        params.append(limit)
        rows = []
        for sid, title, directory, t_created, t_updated, msg_cnt in cur.execute(sql, params).fetchall():
            rows.append(
                {
                    "session_id": sid,
                    "title": title or "",
                    "directory": directory or "",
                    "time_created": _fmt_ts(t_created),
                    "time_updated": _fmt_ts(t_updated),
                    "message_count": int(msg_cnt),
                }
            )
        return rows
    finally:
        con.close()


def _extract_model_id(msg_data: dict[str, Any]) -> str:
    if isinstance(msg_data.get("modelId"), str) and msg_data["modelId"]:
        return msg_data["modelId"]
    model = msg_data.get("model")
    if isinstance(model, dict):
        mid = model.get("modelID") or model.get("modelId")
        if isinstance(mid, str) and mid:
            return mid
    return ""


def load_session_turns(
    db_path: pathlib.Path,
    session_id: str,
    *,
    include_synthetic: bool = False,
) -> dict[str, Any]:
    """读取单个 ZCode 会话的全部消息与分块（text / reasoning / tool）。"""
    con = open_readonly_db(db_path)
    try:
        cur = con.cursor()
        srow = cur.execute(
            "SELECT id, title, directory, time_created, time_updated FROM session WHERE id = ?",
            (session_id,),
        ).fetchone()
        if not srow:
            raise KeyError(f"未找到 session_id={session_id}")

        session_meta = {
            "session_id": srow[0],
            "title": srow[1] or "",
            "directory": srow[2] or "",
            "time_created": _fmt_ts(srow[3]),
            "time_updated": _fmt_ts(srow[4]),
        }

        msgs = cur.execute(
            "SELECT id, sequence, time_created, data FROM message "
            "WHERE session_id = ? ORDER BY sequence ASC, time_created ASC",
            (session_id,),
        ).fetchall()

        parts_by_msg: dict[str, list[dict[str, Any]]] = {}
        for mid, seq, t_created, raw_data in cur.execute(
            "SELECT message_id, sequence, time_created, data FROM part "
            "WHERE session_id = ? ORDER BY sequence ASC, time_created ASC",
            (session_id,),
        ).fetchall():
            try:
                pdata = json.loads(raw_data)
            except json.JSONDecodeError:
                continue
            parts_by_msg.setdefault(mid, []).append(pdata)

        messages_out: list[dict[str, Any]] = []
        for mid, seq, t_created, raw_data in msgs:
            try:
                mdata = json.loads(raw_data)
            except json.JSONDecodeError:
                continue
            if not include_synthetic and mdata.get("synthetic") is True:
                continue
            role = mdata.get("role", "")
            if role not in ("user", "assistant"):
                continue

            parts = parts_by_msg.get(mid, [])
            text_chunks: list[str] = []
            reasoning_chunks: list[str] = []
            tools_used: list[str] = []

            for p in parts:
                ptype = p.get("type")
                if ptype == "text":
                    if not include_synthetic and p.get("synthetic") is True:
                        continue
                    txt = p.get("text")
                    if isinstance(txt, str) and txt.strip():
                        text_chunks.append(txt.strip())
                elif ptype == "reasoning":
                    txt = p.get("text")
                    if isinstance(txt, str) and txt.strip():
                        reasoning_chunks.append(txt.strip())
                elif ptype == "tool":
                    tname = p.get("tool")
                    if isinstance(tname, str) and tname:
                        tools_used.append(tname)

            messages_out.append(
                {
                    "message_id": mid,
                    "sequence": seq,
                    "time_created": _fmt_ts(t_created),
                    "role": role,
                    "model_id": _extract_model_id(mdata),
                    "text": "\n\n".join(text_chunks).strip(),
                    "reasoning": "\n\n".join(reasoning_chunks).strip(),
                    "tools_used": tools_used,
                    "tokens": mdata.get("tokens") if isinstance(mdata.get("tokens"), dict) else None,
                    "error": mdata.get("error"),
                }
            )

        return {"session": session_meta, "messages": messages_out}
    finally:
        con.close()


def detect_host_noise(text: str, reasoning: str, tools_used: list[str]) -> list[str]:
    flags: list[str] = []
    if tools_used:
        flags.append(f"used_tools:{','.join(sorted(set(tools_used)))}")
    if CONTROL_TOKEN_RE.search(text) or CONTROL_TOKEN_RE.search(reasoning):
        flags.append("control_token_leak")
    for idx, pat in enumerate(HOST_LEAK_PATTERNS):
        if pat.search(text):
            flags.append(f"host_leak_text_{idx}")
        if pat.search(reasoning):
            flags.append(f"host_leak_reasoning_{idx}")
    return flags


def pair_single_turn_samples(
    session_bundle: dict[str, Any],
    *,
    category: str = "unknown",
    system_prompt: str = "",
    skip_tool_turns: bool = True,
    attach_think_tag: bool = True,
    strip_think_in_text: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """将 ZCode 中连续的 (user, assistant) 轮次抽取为独立训练样本 + reasoning sidecar。

    注意：如果 assistant 正文本身已经包含 `<think>...</think>`（显式按提示词输出精简思考），
    则优先保留正文内的显式 `<think>`，原生 `reasoning` 仍原样写入 sidecar 供质检对比。
    """
    session_meta = session_bundle["session"]
    msgs = session_bundle["messages"]

    samples: list[dict[str, Any]] = []
    sidecars: list[dict[str, Any]] = []

    pending_user: dict[str, Any] | None = None
    pair_idx = 0
    for m in msgs:
        if m["role"] == "user":
            if m["text"]:
                pending_user = m
            continue

        if m["role"] == "assistant" and pending_user is not None:
            if skip_tool_turns and m["tools_used"]:
                # 若本轮触发了工具，通常是多步 agent 中间态；等最终纯文本或跳过
                if not m["text"]:
                    continue
            if not m["text"]:
                continue

            pair_idx += 1
            sample_id = f"zcode-{session_meta['session_id'][:8]}-{pair_idx:03d}"
            raw_text = m["text"]
            raw_reasoning = m["reasoning"]
            flags = detect_host_noise(raw_text, raw_reasoning, m["tools_used"])

            has_explicit_think = bool(re.search(r"<think>.*?</think>", raw_text, re.DOTALL))
            if has_explicit_think:
                assistant_content = raw_text
                think_source = "explicit_in_text"
            elif attach_think_tag and raw_reasoning:
                assistant_content = f"<think>\n{raw_reasoning}\n</think>\n{raw_text}"
                think_source = "native_reasoning"
            else:
                assistant_content = raw_text
                think_source = "none"

            if not attach_think_tag and strip_think_in_text:
                assistant_content = re.sub(
                    r"<think>.*?</think>\s*", "", assistant_content, flags=re.DOTALL
                ).strip()

            out_messages: list[dict[str, str]] = []
            if system_prompt:
                out_messages.append({"role": "system", "content": system_prompt})
            out_messages.append({"role": "user", "content": pending_user["text"]})
            out_messages.append({"role": "assistant", "content": assistant_content})

            samples.append(
                {
                    "id": sample_id,
                    "source": "zcode-glm5.4",
                    "category": category,
                    "model_id": m["model_id"] or pending_user["model_id"] or "GLM-5.4",
                    "think_source": think_source,
                    "flags": flags,
                    "messages": out_messages,
                }
            )
            sidecars.append(
                {
                    "id": sample_id,
                    "session_id": session_meta["session_id"],
                    "session_title": session_meta["title"],
                    "user_message_id": pending_user["message_id"],
                    "assistant_message_id": m["message_id"],
                    "model_id": m["model_id"] or pending_user["model_id"] or "GLM-5.4",
                    "native_reasoning": raw_reasoning,
                    "native_reasoning_chars": len(raw_reasoning),
                    "raw_text_chars": len(raw_text),
                    "tools_used": m["tools_used"],
                    "tokens": m["tokens"],
                    "flags": flags,
                }
            )
            pending_user = None

    return samples, sidecars


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从 ZCode 本地 SQLite 只读抽取 GLM-5.4 蒸馏会话")
    parser.add_argument("--db", type=pathlib.Path, default=DEFAULT_ZCODE_DB, help="ZCode db.sqlite 路径")
    parser.add_argument("--list", action="store_true", help="列出最近的 ZCode 会话")
    parser.add_argument("--limit", type=int, default=20, help="--list 返回数量")
    parser.add_argument("--title-contains", type=str, default=None, help="按会话标题子串过滤")
    parser.add_argument("--session-id", type=str, default=None, help="要抽取的 session_id")
    parser.add_argument("--category", type=str, default="glm54_pilot", help="样本 category 标签")
    parser.add_argument("--system-prompt", type=str, default="", help="写入样本的可选 system prompt")
    parser.add_argument(
        "--no-attach-think",
        action="store_true",
        help="不自动把原生 reasoning 拼成 <think> 标签（仅在正文显式自带或纯文本时使用）",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("data/glm54-distill/extracted.jsonl"),
        help="输出样本 jsonl 路径",
    )
    parser.add_argument(
        "--sidecar-out",
        type=pathlib.Path,
        default=None,
        help="原生 reasoning sidecar 路径（默认与 --out 同名加 -reasoning.jsonl）",
    )
    args = parser.parse_args(argv)

    if args.list:
        sessions = list_sessions(args.db, limit=args.limit, title_contains=args.title_contains)
        for s in sessions:
            print(
                f"{s['session_id']} | {s['time_updated']} | msgs={s['message_count']:4d} | {s['title']}"
            )
        return 0

    sid = args.session_id
    if not sid and args.title_contains:
        matched = list_sessions(args.db, limit=5, title_contains=args.title_contains)
        if not matched:
            print(f"[ERR] 未找到标题包含 {args.title_contains!r} 的会话", file=sys.stderr)
            return 2
        sid = matched[0]["session_id"]
        print(f"[INFO] 命中最新会话: {sid} | {matched[0]['title']}")

    if not sid:
        print("[ERR] 请指定 --list，或提供 --session-id / --title-contains", file=sys.stderr)
        return 2

    bundle = load_session_turns(args.db, sid)
    samples, sidecars = pair_single_turn_samples(
        bundle,
        category=args.category,
        system_prompt=args.system_prompt,
        attach_think_tag=not args.no_attach_think,
    )

    sidecar_path = args.sidecar_out or args.out.with_name(f"{args.out.stem}-reasoning.jsonl")
    write_jsonl(args.out, samples)
    write_jsonl(sidecar_path, sidecars)

    flagged = sum(1 for s in samples if s["flags"])
    print(
        f"[OK] 提取完成: {len(samples)} 条样本 -> {args.out} "
        f"(sidecar -> {sidecar_path}, 带告警标记 {flagged} 条)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
