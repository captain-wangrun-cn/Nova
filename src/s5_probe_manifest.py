"""S5 记忆评测探针生成工具。

探针必须和训练题按 slug 隔离；默认从 clean 数据抽出每个 slug 的一条题面，
因此这个入口只用于建立可复现的评测清单，不会调用模型或修改原始 JSONL。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from s5_data import DEFAULT_CLAUDE_FILES, read_jsonl, split_by_group


def _split_memory(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """移除第一段 user/assistant 事实，让记忆条件成为真正的因果差异。"""
    if len(messages) < 4 or messages[0].get("role") != "system":
        return None
    source = next(
        (
            i
            for i, message in enumerate(messages[1:-1], 1)
            if message.get("role") == "user"
        ),
        None,
    )
    if (
        source is None
        or source + 1 >= len(messages)
        or messages[source + 1].get("role") != "assistant"
    ):
        return None
    visible = messages[:source] + messages[source + 2 :]
    return visible, messages[source]


def build_probes(
    rows: list[dict[str, Any]], holdout_fraction: float, seed: int
) -> list[dict[str, Any]]:
    _train, holdout, _manifest = split_by_group(rows, holdout_fraction, seed)
    candidates = []
    for row in holdout:
        if row.get("category") != "mem":
            continue
        split = _split_memory(row.get("messages") or [])
        if split is not None:
            visible, memory = split
            candidates.append((row, visible, memory))
    probes: list[dict[str, Any]] = []
    for index, (row, visible, memory) in enumerate(candidates):
        wrong = (
            candidates[(index + 1) % len(candidates)][2]
            if len(candidates) > 1
            else None
        )
        probes.append(
            {
                "id": row.get("id"),
                "probe_id": f"{row.get('category')}:{row.get('slug')}",
                "slug": row.get("slug"),
                "messages": visible,
                "expected": row.get("expected", []),
                "forbidden": row.get("forbidden", []),
                "memory_messages": [memory] + ([wrong] if wrong else []),
                "memory_labels": ["correct", "wrong"],
                "source_id": row.get("id"),
            }
        )
    return probes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an S5 held-out memory probe manifest")
    parser.add_argument("--data", type=Path, nargs="*", default=list(DEFAULT_CLAUDE_FILES))
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.data)
    probes = build_probes(rows, args.holdout_fraction, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in probes) + "\n",
        encoding="utf-8",
    )
    print(f"probes={len(probes)} out={args.out}")


if __name__ == "__main__":
    main()
