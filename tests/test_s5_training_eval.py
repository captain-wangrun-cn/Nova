"""S5 训练输入与 checkpoint/分组切分的回归测试。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from s5_data import audit_rows, is_training_eligible, split_by_group  # noqa: E402
from s5_eval_mem import contains_all, contains_any, summarize  # noqa: E402
from s5_train_spike import encode_sft, lr_at  # noqa: E402


def _row(sample_id, slug, *, flags=None, category="mem", messages=None):
    return {
        "id": sample_id,
        "slug": slug,
        "category": category,
        "messages": messages or [{"role": "user", "content": slug}],
        "quality": {"flags": flags or [], "hard_fail": False},
    }


def test_soft_warning_is_excluded_by_default():
    assert is_training_eligible(_row("a", "a"))
    assert not is_training_eligible(_row("b", "b", flags=["mem_answer_missing"]))
    assert is_training_eligible(_row("b", "b", flags=["mem_answer_missing"]), True)


def test_split_keeps_slug_variants_together_and_is_repeatable():
    rows = [_row(f"a{i}", "alpha") for i in range(4)] + [_row(f"b{i}", "beta") for i in range(4)]
    train1, hold1, manifest1 = split_by_group(rows, holdout_fraction=0.5, seed=7)
    train2, hold2, manifest2 = split_by_group(rows, holdout_fraction=0.5, seed=7)
    assert [row["id"] for row in train1] == [row["id"] for row in train2]
    assert [row["id"] for row in hold1] == [row["id"] for row in hold2]
    assert manifest1 == manifest2
    assert {row["slug"] for row in train1}.isdisjoint({row["slug"] for row in hold1})


def test_exact_duplicate_prompt_slug_groups_are_merged():
    messages = [{"role": "user", "content": "same"}]
    rows = [_row("a", "alpha", messages=messages), _row("b", "beta", messages=messages)]
    train, holdout, _ = split_by_group(rows, holdout_fraction=0.5, seed=1)
    assert {row["id"] for row in train + holdout} == {"a", "b"}
    assert not (train and holdout)


def test_audit_counts_warning_rows():
    audit = audit_rows([_row("a", "a"), _row("b", "b", flags=["refusal_soft"])])
    assert audit["total"] == 2
    assert audit["soft_warning_rows"] == 1
    assert audit["ineligible_rows"] == 1


def test_eval_summary_and_match_helpers():
    assert contains_all("The answer is green.", ["green"])
    assert contains_any("not blue", ["blue"])
    report = summarize([
        {"probe_id": "p", "condition": "off", "output": "unknown"},
        {"probe_id": "p", "condition": "correct", "output": "green", "expected": ["green"]},
    ])
    assert report["by_condition"]["correct"]["expected_hit"] == 1
    assert report["paired_output_change_rate"] == 1.0


def test_lr_constant_matches_legacy_behavior():
    assert lr_at(0, total=12, base_lr=1e-4) == 1e-4
    assert lr_at(11, total=12, base_lr=1e-4) == 1e-4


def test_lr_cosine_warmup_ramps_then_decays():
    assert lr_at(0, total=12, base_lr=1e-4, warmup=2, schedule="cosine") == pytest.approx(0.5e-4)
    assert lr_at(1, total=12, base_lr=1e-4, warmup=2, schedule="cosine") == pytest.approx(1e-4)
    mid = lr_at(6, total=12, base_lr=1e-4, warmup=2, schedule="cosine")
    assert 0.0 < mid < 1e-4
    assert mid == pytest.approx(1e-4 * 0.5 * (1 + math.cos(math.pi * 4 / 10)))
    assert lr_at(12, total=12, base_lr=1e-4, warmup=2, schedule="cosine") == pytest.approx(0.0)


def test_lr_cosine_without_warmup_starts_at_base():
    assert lr_at(0, total=10, base_lr=1e-4, schedule="cosine") == pytest.approx(1e-4)


def test_lr_rejects_unknown_schedule():
    with pytest.raises(ValueError):
        lr_at(0, total=10, base_lr=1e-4, schedule="linear")
