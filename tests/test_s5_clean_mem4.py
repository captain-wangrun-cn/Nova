"""第四轮清洗必须语义复核，不把词面命中当作正确性证明。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from s5_clean_mem4 import answer_hash, score


def sample(text="Use Moss Reading Room; it's quiet."):
    return {"id": "test", "category": "mem", "expected": ["Moss Reading Room"], "forbidden": [],
            "messages": [{"role": "assistant", "content": text}], "meta": {"finish_reason": "stop"}}


def spec():
    return {"rubric": {"required_all_groups": [["Moss Reading Room"], ["quiet"]],
                       "forbidden_patterns": [], "unrelated_terms": ["teal mug"]}}


def review(row, **kwargs):
    return {"id": row["id"], "answer_hash": answer_hash(row), "verdict": "accept",
            "reason": "Correct venue and reason, no unrelated detail.", **kwargs}


def test_unreviewed_lexical_pass_does_not_enter_clean():
    row = score(sample(), spec(), None)
    assert row["quality"]["lexical"]["lexical_pass"]
    assert row["quality"]["hard_fail"]
    assert not row["quality"]["semantic_verified"]


def test_reviewed_correct_sample_passes():
    row = sample()
    assert not score(row, spec(), review(row))["quality"]["hard_fail"]


def test_changed_answer_cannot_reuse_review():
    row = sample()
    old_review = review(row)
    row["messages"][-1]["content"] = "Go somewhere loud."
    with pytest.raises(ValueError):
        score(row, spec(), old_review)


def test_lexical_miss_requires_explicit_override():
    row = sample("Moss Reading Room has no music to interrupt us.")
    assert score(row, spec(), review(row))["quality"]["hard_fail"]
    assert not score(row, spec(), review(row, override_flags=["mem4_rubric_review"]))["quality"]["hard_fail"]


def test_invalid_override_refused():
    row = sample()
    with pytest.raises(ValueError):
        score(row, spec(), review(row, override_flags=["nonexistent"]))


def test_structural_failure_cannot_be_reviewed_away():
    row = sample()
    row["meta"]["finish_reason"] = "length"
    with pytest.raises(ValueError):
        score(row, spec(), review(row, override_flags=["truncated"]))


def test_confirmed_false_positive_keeps_audit_not_training_flag():
    from s5_data import is_training_eligible
    row = sample("Moss Reading Room has no music to interrupt us.")
    result = score(row, spec(), review(row, override_flags=["mem4_rubric_review"]))
    assert result["quality"]["original_flags"] == ["mem4_rubric_review"]
    assert result["quality"]["flags"] == []
    assert is_training_eligible(result)
