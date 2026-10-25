"""数据清洗判据的回归 —— 都是实测踩过的坑，别让它们再回来。

覆盖三件事：
1. `criterion_hit` 的词边界（`"no"` 不许命中 `north` / `now`）；
2. `tool` 的 NO-CALL 变体（`expected is None` 时**出现** tool_call 才是失败）；
3. `tool_extra_text` 是硬失败 —— 块外正文就是助手腔。

这些是**纯函数**测试，不加载模型，跑得很快。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from s5_clean_batch import check_sample, criterion_hit  # noqa: E402


def _tool_sample(content: str, expected):
    return {
        "id": "t",
        "category": "tool",
        "expected": expected,
        "messages": [{"role": "assistant", "content": content}],
        "meta": {"finish_reason": "stop"},
    }


@pytest.mark.parametrize(
    "token, haystack, want",
    [
        # 短词必须按词边界 —— 实测 `"no"` 命中 `north` 让判据永远通过
        ("no", "she sailed north at noon", False),
        ("no", "there is no berth", True),
        ("six", "sixty crates", False),
        ("six", "he wrote six", True),
        # 长词 / 词干仍走子串
        ("one eighty", "one-eighty crowns", True),
        ("180", "one eighty crowns", True),
        ("refus", "he refused", True),
    ],
)
def test_criterion_hit_word_boundary(token, haystack, want):
    assert criterion_hit(token, haystack) is want


def test_tool_valid_call_passes():
    details = check_sample(
        _tool_sample(
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Bergen"}}</tool_call>',
            "get_weather",
        ),
        {},
    )
    assert details["flags"] == []
    assert details["hard_fail"] is False


def test_tool_preamble_is_hard_fail():
    """`I will check that.` + 调用 = 助手腔，D24 `:595` 点名的最毁 RP 失败模式。"""
    details = check_sample(
        _tool_sample(
            'I will check that. '
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Bergen"}}</tool_call>',
            "get_weather",
        ),
        {},
    )
    assert "tool_extra_text" in details["flags"]
    assert details["hard_fail"] is True


def test_tool_wrong_name_fails():
    details = check_sample(
        _tool_sample(
            '<tool_call>{"name": "calculate", "arguments": {}}</tool_call>', "get_weather"
        ),
        {},
    )
    assert "tool_name_mismatch" in details["flags"]
    assert details["hard_fail"] is True


def test_tool_flat_arguments_fails():
    """实测：`{"name": "get_stock_price", "symbol": "SHIP"}` —— `symbol` 跑到顶层了。

    旧判据只查 `name`，直接放过。结构错了学生就学到错的调用格式。
    """
    details = check_sample(
        _tool_sample(
            '<tool_call>{"name": "get_stock_price", "symbol": "SHIP"}</tool_call>',
            "get_stock_price",
        ),
        {},
    )
    assert "tool_arguments_missing" in details["flags"]
    assert details["hard_fail"] is True


def test_tool_missing_required_argument_fails():
    details = check_sample(
        _tool_sample('<tool_call>{"name": "get_weather", "arguments": {}}</tool_call>', "get_weather"),
        {},
    )
    assert "tool_arguments_missing" in details["flags"]
    assert details["hard_fail"] is True


def test_tool_extra_argument_fails():
    details = check_sample(
        _tool_sample(
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Oslo", "units": "C"}}'
            "</tool_call>",
            "get_weather",
        ),
        {},
    )
    assert "tool_arguments_extra" in details["flags"]
    assert details["hard_fail"] is True


def test_tool_clean_call_has_no_flags():
    details = check_sample(
        _tool_sample(
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Bergen"}}</tool_call>',
            "get_weather",
        ),
        {},
    )
    assert details["flags"] == []
    assert details["tool_args_missing"] == []
    assert details["tool_args_extra"] == []


def test_tool_no_call_sample_accepts_prose():
    details = check_sample(_tool_sample('She shrugged. "It rains most Novembers."', None), {})
    assert details["tool_no_call"] is True
    assert details["flags"] == []
    assert details["hard_fail"] is False


def test_tool_no_call_sample_rejects_call():
    """题面里有工具关键词，但用户要的是看法 —— 发调用就是失败。"""
    details = check_sample(
        _tool_sample(
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Lisbon"}}</tool_call>',
            None,
        ),
        {},
    )
    assert "tool_unwanted_call" in details["flags"]
    assert details["hard_fail"] is True


def test_tool_no_call_sample_rejects_partial_block():
    details = check_sample(_tool_sample('Let me <tool_call>{"name": "get_weather"', None), {})
    assert "tool_call_invalid" in details["flags"]
    assert details["hard_fail"] is True


def test_tool_cases_table_is_well_formed():
    from s5_gen_batch import TOOL_SCHEMAS
    from s5_tool_cases import TOOL_CASES_CLAUDE

    names = {t["name"] for t in TOOL_SCHEMAS} | {None}
    slugs = [c[0] for c in TOOL_CASES_CLAUDE]
    assert len(slugs) == len(set(slugs)), "slug 必须唯一"
    assert all(c[2] in names for c in TOOL_CASES_CLAUDE), "工具名必须在 schema 里"
    covered = {c[2] for c in TOOL_CASES_CLAUDE if c[2]}
    assert covered == {t["name"] for t in TOOL_SCHEMAS}, "每个 schema 工具都要有样本"
    no_call = sum(1 for c in TOOL_CASES_CLAUDE if c[2] is None)
    assert no_call >= 40, f"NO-CALL 陷阱太少（{no_call}），模型会学成'看到动词就发调用'"
