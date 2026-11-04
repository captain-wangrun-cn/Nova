"""S5 记忆条件评测的纯函数与结果汇总。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalize_output(text: str) -> str:
    return " ".join(str(text).lower().split())


def contains_all(text: str, expected: Iterable[str] | None) -> bool:
    normalized = normalize_output(text)
    return bool(expected) and all(normalize_output(item) in normalized for item in expected)


def contains_any(text: str, forbidden: Iterable[str] | None) -> bool:
    normalized = normalize_output(text)
    return any(normalize_output(item) in normalized for item in (forbidden or ()))


def classify_result(row: dict[str, Any], min_hits: int = 1) -> dict[str, Any]:
    output = str(row.get("output", ""))
    expected = row.get("expected") or []
    forbidden = row.get("forbidden") or []
    normalized_out = normalize_output(output)
    hits = sum(1 for item in expected if normalize_output(item) in normalized_out)
    return {
        **row,
        "expected_hit": (hits >= min_hits) if expected else False,
        "expected_hits_count": hits,
        "forbidden_hit": contains_any(output, forbidden),
        "memory_used": bool(row.get("memory_used")),
    }


def summarize(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = [classify_result(row) for row in rows]
    by_condition: dict[str, dict[str, Any]] = {}
    for condition in sorted({str(row.get("condition", "unknown")) for row in rows}):
        subset = [row for row in rows if str(row.get("condition", "unknown")) == condition]
        by_condition[condition] = {
            "total": len(subset),
            "expected_hit": sum(row["expected_hit"] for row in subset),
            "forbidden_hit": sum(row["forbidden_hit"] for row in subset),
            "memory_used": sum(row["memory_used"] for row in subset),
        }
    paired: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        paired[str(row.get("probe_id", row.get("id", "")))].append(row)
    pairs = 0
    changed = 0
    for group in paired.values():
        if len(group) > 1:
            pairs += 1
            changed += int(len({normalize_output(row.get("output", "")) for row in group}) > 1)
    return {
        "total": len(rows),
        "by_condition": by_condition,
        "paired_probes": pairs,
        "paired_output_changed": changed,
        "paired_output_change_rate": changed / pairs if pairs else 0.0,
    }


def selection_key(summary: dict[str, Any]) -> tuple[float, float, float]:
    """按记忆行为选 checkpoint 的排序键（**越大越好**）。

    D54 的教训是 loss 下降不等于行为变好，所以选择依据只能是行为评测：
    1. `correct` 条件的 expected 命中率（主指标：给了正确记忆就该答对）；
    2. `correct` 条件的 forbidden 命中率取负（同分时优先不挑错 —— D39 的失败形态全是挑错）；
    3. `swap` 条件的 expected 命中率（同分时优先"换了错记忆就跟着错"，说明记忆真的被读）。

    `off` 条件不进排序键：它衡量"没给记忆时的输出习惯"，与记忆行为无直接因果。
    """
    by_condition = summary.get("by_condition", {})

    def _rate(condition: str, field: str) -> float:
        entry = by_condition.get(condition) or {}
        total = int(entry.get("total", 0))
        if total <= 0:
            return 0.0
        return int(entry.get(field, 0)) / total

    return (
        _rate("correct", "expected_hit"),
        -_rate("correct", "forbidden_hit"),
        _rate("swap", "expected_hit"),
    )


def select_eval_subset(probes: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """从探针清单里确定性、均匀地抽 k 条（保持原顺序）。

    用于训练中插评测：只测一个子集控制耗时，但均匀取样能覆盖清单的不同 slug 段。
    `k <= 0` 或清单本身不超过 k 时全量返回。
    """
    probes = list(probes)
    if k <= 0 or len(probes) <= k:
        return probes
    if k == 1:
        return [probes[0]]
    seen: set[int] = set()
    picked: list[dict[str, Any]] = []
    for i in range(k):
        index = round(i * (len(probes) - 1) / (k - 1))
        if index not in seen:
            seen.add(index)
            picked.append(probes[index])
    return picked


def _load_runtime():
    os.environ.setdefault("HF_HOME", str(ROOT / ".hf-cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TMP", str(ROOT / ".tmp"))
    os.environ.setdefault("TEMP", os.environ["TMP"])
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from chatfmt import EOS_ID, EOS_ID_ALT, find_span, render
    from nova.loader import load_nova
    from nova.memory import MemorySession, MemoryStore
    from s5_train_spike import load_checkpoint
    return (
        torch,
        EOS_ID,
        EOS_ID_ALT,
        find_span,
        render,
        load_nova,
        MemorySession,
        MemoryStore,
        load_checkpoint,
    )


def _token_parts(tok, render, find_span, messages: list[dict[str, str]], question: str, device):
    history = messages[:-1]
    history_text = render(tok, history, add_generation_prompt=False)
    full_text = render(tok, messages, add_generation_prompt=True)
    history_ids = tok(history_text, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(history_ids)] != history_ids:
        raise RuntimeError("评测题的历史不是完整 prompt 前缀")
    span = find_span(tok, full_text, question)
    return (
        device.tensor([history_ids], device="cuda"),
        device.tensor([full_ids[len(history_ids) :]], device="cuda"),
        span,
    )


def normalize_probe(probe: dict[str, Any], condition: str) -> tuple[list[dict], list[dict], list[str], list[str], str]:
    """归一化探针格式，同时支持旧 probe_manifest 格式与新 gold probe 格式。

    返回 (messages, memory_messages, expected, forbidden, question)。
    """
    if "context" in probe and "memory_correct" in probe:
        question = str(probe["question"])
        messages = list(probe["context"]) + [{"role": "user", "content": question}]
        mem_corr = {"role": "user", "content": probe["memory_correct"]}
        mem_wrong = {"role": "user", "content": probe["memory_wrong"]}
        if condition == "off":
            return messages, [], probe.get("expected_correct", []), probe.get("forbidden_correct", []), question
        elif condition == "correct":
            return messages, [mem_corr], probe.get("expected_correct", []), probe.get("forbidden_correct", []), question
        elif condition == "swap":
            return messages, [mem_corr, mem_wrong], probe.get("expected_wrong", []), probe.get("forbidden_wrong", []), question
        else:
            raise ValueError(f"未知 condition: {condition}")
    else:
        messages = probe["messages"]
        question = str(messages[-1]["content"])
        mem_msgs = probe.get("memory_messages") or []
        if condition in ("correct", "swap"):
            selected = [mem_msgs[0]] if condition == "correct" else mem_msgs
        else:
            selected = []
        return messages, selected, probe.get("expected", []), probe.get("forbidden", []), question


def run_probe(
    nova,
    tok,
    probe: dict[str, Any],
    condition: str,
    max_len: int,
    max_new: int,
    runtime=None,
    cross_mode: str = "predictive",
) -> dict[str, Any]:
    if runtime is None:
        runtime = _load_runtime()
    torch, EOS_ID, EOS_ID_ALT, find_span, render, _load_nova, MemorySession, MemoryStore, _load_checkpoint = runtime
    messages, memory_messages, expected, forbidden, question = normalize_probe(probe, condition)
    history_ids, current_ids, query_span = _token_parts(
        tok, render, find_span, messages, question, torch
    )
    store = MemoryStore.for_model(nova)
    if condition in ("correct", "swap"):
        if not memory_messages or (condition == "swap" and len(memory_messages) < 2):
            raise ValueError(f"{condition} 条件需要足够 memory_messages: {probe.get('id') or probe.get('slug')}")
        for index, memory_message in enumerate(memory_messages):
            memory_text = render(tok, [memory_message], add_generation_prompt=False)
            memory_ids = tok(memory_text, add_special_tokens=False)["input_ids"]
            content = str(memory_message["content"])
            memory_span = find_span(tok, memory_text, content)
            store.write(
                nova,
                torch.tensor([memory_ids], device="cuda"),
                memory_span,
                label=str(probe.get("memory_labels", ["correct", "wrong"])[index] if "memory_labels" in probe else ("correct" if index == 0 else "wrong")),
                cross_mode=cross_mode,
            )
    force_index = 1 if condition == "swap" else None
    session = MemorySession(store, nova, max_len=max_len, cross_mode=cross_mode)
    info = session.prefill(
        history_ids,
        current_ids,
        use_memory=condition != "off",
        force_index=force_index,
        query_span=query_span,
    )
    output_ids = session.generate(max_new, {EOS_ID, EOS_ID_ALT})
    output = tok.decode(output_ids, skip_special_tokens=True).strip()
    return {
        "id": probe.get("id") or probe.get("slug"),
        "probe_id": probe.get("probe_id", probe.get("slug", probe.get("id"))),
        "condition": condition,
        "output": output,
        "expected": expected,
        "forbidden": forbidden,
        "memory_used": info.used_memory,
        "memory_hits": info.hits,
        "forced_memory": info.forced,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="S5 base/post memory A/B evaluator")
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--norm", choices=("exact", "triton"), default="exact")
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--max-new", type=int, default=32)
    parser.add_argument("--paths", type=int, choices=(1, 2), default=2)
    parser.add_argument("--cross-mode", choices=("off", "on", "predictive"), default=None,
                        help="默认 base 走 off（纯基座），trained 走 predictive")
    args = parser.parse_args()
    runtime = _load_runtime()
    torch, _EOS_ID, _EOS_ID_ALT, _find_span, _render, load_nova, _MemorySession, _MemoryStore, load_checkpoint = runtime
    nova, _hf, tok = load_nova(norm_impl=args.norm, num_paths=args.paths)
    arm = "base"
    default_cross = "off"
    if args.ckpt:
        load_checkpoint(nova, args.ckpt)
        arm = "trained"
        default_cross = "predictive"
    cross_mode = args.cross_mode or default_cross
    nova.eval()
    probes = load_jsonl(args.probes)
    rows: list[dict[str, Any]] = []
    for probe in probes:
        conditions = ["off"]
        if "context" in probe and "memory_correct" in probe:
            conditions += ["correct", "swap"]
        elif probe.get("memory_messages"):
            conditions += ["correct"]
            if len(probe["memory_messages"]) > 1:
                conditions.append("swap")
        for condition in conditions:
            rows.append({
                "arm": arm,
                **run_probe(nova, tok, probe, condition, args.max_len, args.max_new, runtime, cross_mode=cross_mode),
            })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"arm": arm, "cross_mode": cross_mode, **summarize(rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
