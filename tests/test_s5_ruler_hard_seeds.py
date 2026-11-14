"""升维尺子（D61）种子生成器的结构与判据回归。

评测判定语义（已核查 s5_eval_mem.py）：expected 任一命中 + forbidden 纯子串判负。
因此这里钉住：判据互不为子串、题面零泄漏、swap 记忆与 question 指同一对象。
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import s5_ruler_hard_seeds as seeds


@pytest.fixture(scope="module")
def probes():
    return seeds.build_seeds()  # build 内部已跑 validate_probes


def test_shape_45_and_dims(probes):
    assert len(probes) == 45
    dims: dict[str, int] = {}
    for p in probes:
        dims[p["meta"]["dim"]] = dims.get(p["meta"]["dim"], 0) + 1
    assert dims == {"long": 15, "hop": 15, "interfere": 15}
    assert {p["batch"] for p in probes} == {"hard-long", "hard-hop", "hard-interfere"}


def test_slugs_unique_and_schema(probes):
    slugs = [p["slug"] for p in probes]
    assert len(slugs) == len(set(slugs))
    for p in probes:
        for key in ("context", "memory_correct", "memory_wrong", "question",
                    "target_correct", "target_wrong", "expected_correct",
                    "forbidden_correct", "expected_wrong", "forbidden_wrong", "meta"):
            assert key in p, (p["slug"], key)
        roles = [m["role"] for m in p["context"]]
        assert roles[0] == "user" and set(roles) == {"user", "assistant"}
        for i in range(0, len(roles), 2):
            assert roles[i] == "user" and roles[i + 1] == "assistant"
        assert p["question"] not in {m["content"] for m in p["context"]}


def test_validator_rerun_passes(probes):
    seeds.validate_probes(probes)


def test_validator_catches_substring_conflict():
    """V1 负例：往判据里塞一个真值的子串必须被拒。"""
    p = dict(seeds.build_seeds()[0])  # hard-long-hide-1，expected 含 "north breakwater"
    p["expected_correct"] = list(p["expected_correct"]) + ["north"]
    with pytest.raises(AssertionError, match="V1"):
        seeds.validate_probes([p])


def test_swap_semantics(probes):
    for p in probes:
        # forbidden_wrong = 正确记忆的值（强制取回错误记忆时不得泄漏真值）
        assert sorted(map(seeds._norm, p["forbidden_wrong"])) == \
            sorted(map(seeds._norm, p["expected_correct"])), p["slug"]
        assert p["expected_wrong"], p["slug"]
        # expected_wrong 只能来自注入记忆
        ctx = seeds._norm(" ".join(m["content"] for m in p["context"]))
        for v in p["expected_wrong"]:
            assert seeds._norm(v) not in ctx, (p["slug"], v)


def test_long_structure(probes):
    for p in probes:
        if p["meta"]["dim"] != "long":
            continue
        assert len(p["context"]) == 32, p["slug"]
        assert p["meta"]["fact_exchange"] == 2
        # 目标事实确实埋在开头（前 4 条消息内）
        head = seeds._norm(" ".join(m["content"] for m in p["context"][:4]))
        for v in p["expected_correct"]:
            if v.isdigit():
                continue  # 数字形是派生，由词形检查覆盖
            forms = seeds._value_forms(v) + [v]
            assert any(seeds._norm(f) in head for f in forms), (p["slug"], v)


def test_interfere_structure(probes):
    for p in probes:
        if p["meta"]["dim"] != "interfere":
            continue
        assert len(p["context"]) == 40, p["slug"]
        assert p["meta"]["facts"] == 18 and p["meta"]["distractors"] == 17
        assert len(p["forbidden_correct"]) == 17 * len(p["expected_correct"])
        # swap 记忆与 question 指同一对象：question 里出现的槽值必须保留在 memory_wrong
        mem_w = seeds._norm(p["memory_wrong"])
        for v in p["meta"]["question_value_counts"]:
            assert seeds._norm(v) in mem_w, (p["slug"], v)


def test_hop_structure(probes):
    for p in probes:
        if p["meta"]["dim"] != "hop":
            continue
        assert len(p["context"]) == 24, p["slug"]
        for v in p["meta"]["memory_needs"]:
            assert seeds._norm(v) in seeds._norm(p["memory_correct"]), (p["slug"], v)
        # 两条事实确实隔开（第 3 / 7 组问答）
        assert p["meta"]["fact_exchanges"] == [3, 7]


def test_value_counts_recorded(probes):
    for p in probes:
        assert p["meta"]["context_value_counts"], p["slug"]
        assert all(n >= 1 for n in p["meta"]["context_value_counts"].values())


def test_word_helpers():
    assert seeds._offset_day("third", 3) == "sixth"
    assert seeds._offset_day("nineteenth", 3) == "twenty-second"
    assert seeds._sum_words("two hundred and ten", "three hundred and forty") == "five hundred fifty"
    assert seeds._sum_words("four hundred and fifty", "four hundred and fifty") == "nine hundred"


def test_token_guard_inputs_disjoint():
    """干扰维度的捏造值不得与事实槽值相撞（V3 的前置条件）。"""
    for spec_name, wrong in seeds._INTERFERE_WRONG_KEYS.items():
        for j in range(seeds.INTERFERE_FACTS):
            for key, (pool, fw_idx) in seeds._INTERFERE_WRONG_KEYS[spec_name].items():
                _ = pool  # 捏造索引必须超出事实占用区 0..17（b 最多 6）
                assert fw_idx >= seeds.INTERFERE_FACTS, (spec_name, key, fw_idx)
