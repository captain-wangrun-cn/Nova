"""S5 训练数据清单、软警告过滤与按组切分。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CLAUDE_FILES = (
    REPO / "data/s5-samples/batch200-claude-clean.jsonl",
    REPO / "data/s5-samples/batch2-claude-clean.jsonl",
    REPO / "data/s5-samples/batch3-claude-clean.jsonl",
)


def read_jsonl(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """读取一个或多个 JSONL；空行忽略，路径顺序保持稳定。"""
    rows: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(path)
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: sample must be an object")
            rows.append(row)
    return rows


def _prompt_key(row: dict[str, Any]) -> str:
    """同一 category + 完整历史/答案题面使用同一稳定键。"""
    payload = {
        "category": row.get("category"),
        "messages": row.get("messages"),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _slug_key(row: dict[str, Any]) -> str:
    return f"{row.get('category', '')}:{row.get('slug', '')}"


def source_group_key(row: dict[str, Any]) -> str:
    """把同一 slug 的问法变体并到同一个 split group；工具/RP 也按 slug。"""
    return _slug_key(row)


def quality_flags(row: dict[str, Any]) -> list[str]:
    quality = row.get("quality") or {}
    return [str(flag) for flag in quality.get("flags") or []]


def is_training_eligible(row: dict[str, Any], include_soft_warnings: bool = False) -> bool:
    """clean 文件仍可能保留软警告；首轮训练默认排除这些行。"""
    quality = row.get("quality") or {}
    if bool(quality.get("hard_fail")):
        return False
    return include_soft_warnings or not quality_flags(row)


def _union_find(keys: list[str]):
    parent = {key: key for key in keys}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(left: str, right: str) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    return parent, find, union


def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """按 seed/history 分组，并把跨批次逐字重复题面并入同组。"""
    slug_keys = [source_group_key(row) for row in rows]
    parent, find, union = _union_find(sorted(set(slug_keys)))
    first_prompt: dict[str, str] = {}
    for row in rows:
        slug_key = source_group_key(row)
        prompt_key = _prompt_key(row)
        previous = first_prompt.get(prompt_key)
        if previous is None:
            first_prompt[prompt_key] = slug_key
        else:
            union(slug_key, previous)

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        root = find(source_group_key(row))
        groups.setdefault(root, []).append(row)
    return groups


def split_by_group(
    rows: list[dict[str, Any]],
    holdout_fraction: float = 0.2,
    seed: int = 20261018,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """确定性按组切分，返回 train、holdout 和可保存的清单。"""
    if not 0.0 <= holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be in [0, 1)")
    groups = group_rows(rows)
    ordered = sorted(
        groups,
        key=lambda key: hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest(),
    )
    n_holdout = 0 if holdout_fraction == 0 or len(ordered) < 2 else max(
        1, min(len(ordered) - 1, round(len(ordered) * holdout_fraction))
    )
    holdout_keys = set(ordered[:n_holdout])
    holdout = [row for key in ordered if key in holdout_keys for row in groups[key]]
    train = [row for key in ordered if key not in holdout_keys for row in groups[key]]
    manifest = {
        "seed": int(seed),
        "holdout_fraction": float(holdout_fraction),
        "total": len(rows),
        "groups": len(groups),
        "train": len(train),
        "holdout": len(holdout),
        "train_ids": [row.get("id") for row in train],
        "holdout_ids": [row.get("id") for row in holdout],
        "holdout_groups": sorted(holdout_keys),
    }
    return train, holdout, manifest


def audit_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """生成不依赖模型的输入清单摘要。"""
    ids = [str(row.get("id")) for row in rows]
    slug_keys = [source_group_key(row) for row in rows]
    return {
        "total": len(rows),
        "ids_unique": len(ids) == len(set(ids)),
        "duplicate_ids": sorted(key for key in set(ids) if ids.count(key) > 1),
        "groups": len(group_rows(rows)),
        "by_category": {
            category: sum(row.get("category") == category for row in rows)
            for category in sorted({row.get("category") for row in rows})
        },
        "by_slug": len(set(slug_keys)),
        "soft_warning_rows": sum(bool(quality_flags(row)) for row in rows),
        "soft_warning_flags": sorted({flag for row in rows for flag in quality_flags(row)}),
        "ineligible_rows": sum(not is_training_eligible(row) for row in rows),
    }
