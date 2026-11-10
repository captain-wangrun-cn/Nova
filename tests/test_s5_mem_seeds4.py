"""新题面结构、配比、隔离与判据回归，纯 CPU。"""
from collections import Counter
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from s5_mem_seeds4 import MEM_SEEDS4, build_specs_v4
from s5_distill_mem4 import request_args, rubric_check


def test_count_ids_and_split_groups():
    specs = build_specs_v4()
    assert len(MEM_SEEDS4) == 25
    assert len(specs) == len({s["id"] for s in specs}) == 100
    assert Counter(s["case_type"] for s in specs) == {"behavior": 40, "state_update": 40, "joint": 20}
    assert set(Counter(s["slug"] for s in specs).values()) == {4}
    assert [s["case_type"] for s in specs[:3]] == ["behavior", "state_update", "joint"]


def test_roles_english_and_no_rubric_in_request():
    for spec in build_specs_v4():
        messages = spec["messages"]
        assert messages[0]["role"] == "system"
        assert all(m["role"] == ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(messages[1:]))
        assert messages[-1]["role"] == "user"
        assert not re.search(r"[一-鿿]", " ".join(m["content"] for m in messages))
        assert "ground_truth" not in str(request_args(spec, "claude-opus-4-6-thinking"))
        assert spec["rubric"]["required_all_groups"]
        assert all(group and all(phrase.strip() for phrase in group) for group in spec["rubric"]["required_all_groups"])
        assert spec["rubric"]["ground_truth"]


def test_correct_fact_not_leaked_in_current_question():
    for spec in build_specs_v4():
        # 除明确的缺信息/相关性对照外，当前问题不能已经包含全部正确槽位。
        if spec["slug"] in {"unknown-pickup", "irrelevant-detail-control"}:
            continue
        assert not rubric_check(spec["messages"][-1]["content"], spec["rubric"])["lexical_pass"], spec["id"]


def test_questions_unique_and_ground_truth_consistent_per_group():
    for seed in MEM_SEEDS4:
        assert len(seed["probes"]) == len(set(seed["probes"])) == 4
        assert len(seed["turns"]) >= 10
        rows = [s for s in build_specs_v4() if s["slug"] == seed["slug"]]
        assert all(s["messages"][1:-1] == seed["turns"] for s in rows)
        assert all(s["rubric"] == seed["rubric"] for s in rows)


def test_repairs_keep_original_specs_and_use_new_ids():
    from s5_mem_seeds4 import build_repair_specs_v4
    originals = build_specs_v4()
    repairs = build_repair_specs_v4()
    assert len(repairs) == 6
    assert {s["id"] for s in repairs}.isdisjoint(s["id"] for s in originals)
    assert all(s["replaces_id"] in {o["id"] for o in originals} for s in repairs)
    assert originals == build_specs_v4()
    assert all("has not been reserved" in " ".join(m["content"] for m in s["messages"])
               for s in repairs if s["slug"] == "deadline-study-slot")
