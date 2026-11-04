"""s5_eval_mem 纯函数的回归 —— 不依赖 torch，任何机器都能跑（`pytest --noconftest`）。

覆盖：
1. `selection_key` 的排序方向 —— D54 的负结果（correct 7/32、forbidden 5/32）必须排输 base
   （correct 14/32、forbidden 2/32），这是"按行为选 checkpoint"的地基；
2. `select_eval_subset` 的确定性均匀抽样。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from s5_eval_mem import normalize_probe, selection_key, select_eval_subset  # noqa: E402


def _summary(correct, swap, off=None, *, total=32):
    def cond(hit, forbidden=0):
        return {
            "total": total,
            "expected_hit": hit,
            "forbidden_hit": forbidden,
            "memory_used": total,
        }

    by = {"correct": cond(*correct), "swap": cond(*swap)}
    if off is not None:
        by["off"] = cond(*off)
    return {"by_condition": by}


def test_d54_negative_result_ranks_below_base():
    base = _summary((14, 2), (14, 2))
    trained = _summary((7, 5), (6, 5))
    assert selection_key(base) > selection_key(trained)


def test_prefers_fewer_forbidden_on_tie():
    fewer = _summary((14, 2), (14, 2))
    worse = _summary((14, 5), (14, 2))
    assert selection_key(fewer) > selection_key(worse)


def test_swap_hit_breaks_remaining_ties():
    reads_memory = _summary((10, 0), (9, 0))
    ignores_memory = _summary((10, 0), (2, 0))
    assert selection_key(reads_memory) > selection_key(ignores_memory)


def test_off_condition_does_not_affect_ranking():
    a = _summary((10, 0), (10, 0), off=(32, 0))
    b = _summary((10, 0), (10, 0), off=(0, 32))
    assert selection_key(a) == selection_key(b)


def test_missing_condition_counts_as_zero():
    assert selection_key({"by_condition": {}}) == (0.0, 0.0, 0.0)
    assert selection_key({"by_condition": {"correct": {"total": 0}}}) == (0.0, 0.0, 0.0)


def test_subset_is_deterministic_evenly_spaced_and_ordered():
    probes = [{"id": i} for i in range(32)]
    sub = select_eval_subset(probes, 8)
    assert [p["id"] for p in sub] == [0, 4, 9, 13, 18, 22, 27, 31]
    assert sub == select_eval_subset(probes, 8)


def test_subset_edges():
    probes = [{"id": i} for i in range(4)]
    assert select_eval_subset(probes, 0) == probes
    assert select_eval_subset(probes, 4) == probes
    assert select_eval_subset(probes, 10) == probes
    assert select_eval_subset(probes, 1) == [{"id": 0}]
    # round(i * 3 / 2)：0、1.5→2（banker's rounding）、3
    assert [p["id"] for p in select_eval_subset(probes, 3)] == [0, 2, 3]


def test_normalize_probe_gold_format():
    gold = {
        "slug": "gold-1",
        "context": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        "memory_correct": "Correct fact.",
        "memory_wrong": "Wrong fact.",
        "question": "Where is it?",
        "expected_correct": ["correct"],
        "forbidden_correct": ["wrong"],
        "expected_wrong": ["wrong"],
        "forbidden_wrong": ["correct"],
    }
    # off: 无记忆，预期正确词
    msgs, mems, exp, forb, q = normalize_probe(gold, "off")
    assert len(msgs) == 3
    assert msgs[-1]["content"] == "Where is it?"
    assert mems == []
    assert exp == ["correct"]
    assert forb == ["wrong"]

    # correct: 注入正确记忆
    msgs, mems, exp, forb, q = normalize_probe(gold, "correct")
    assert len(mems) == 1
    assert mems[0]["content"] == "Correct fact."
    assert exp == ["correct"]

    # swap: 注入正确与错误记忆，预期错误词
    msgs, mems, exp, forb, q = normalize_probe(gold, "swap")
    assert len(mems) == 2
    assert mems[1]["content"] == "Wrong fact."
    assert exp == ["wrong"]
    assert forb == ["correct"]


def test_normalize_probe_legacy_format():
    legacy = {
        "id": "leg-1",
        "messages": [{"role": "user", "content": "q?"}],
        "memory_messages": [{"role": "user", "content": "m1"}, {"role": "user", "content": "m2"}],
        "expected": ["ans"],
        "forbidden": ["bad"],
    }
    msgs, mems, exp, forb, q = normalize_probe(legacy, "correct")
    assert len(mems) == 1
    assert mems[0]["content"] == "m1"
    assert exp == ["ans"]

    msgs, mems, exp, forb, q = normalize_probe(legacy, "swap")
    assert len(mems) == 2
    assert exp == ["ans"]
