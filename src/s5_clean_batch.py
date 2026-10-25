"""S5 批量清洗：语言、拒答、截断、思考段、角色边界、状态答案、记忆回忆、工具调用。

类别（`sample["category"]`）：

| 类别 | 判据 |
|------|------|
| `rp` | 角色边界（启发式）、长度、模板句 |
| `state` | `expected` 必须出现 |
| `mem` | `expected` 必须出现 **且** `forbidden` 不得出现 **且** 不能"念出来" |
| `tool` | `<tool_call>` JSON 结构 + 工具名 + 块外无正文 |

`mem` 是 Claude 批次的记忆读写样本（见 `src/s5_gen_claude.py`）。比 `state` 多两条：
`forbidden` 抓"记错了"（该改口的地方还在说旧的），`MEM_VERBATIM_PATTERNS` 抓
"生硬地念出来"（"as you mentioned" / "you told me earlier"）—— 后者是 D45
「角色越界与 AI 味」的直接落点。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DEFAULT_RAW = REPO / "data/s5-samples/batch50-raw.jsonl"
DEFAULT_SCORED = REPO / "data/s5-samples/batch50-scored.jsonl"
DEFAULT_CLEAN = REPO / "data/s5-samples/batch50-clean.jsonl"
DEFAULT_REPORT = REPO / "reports/s5-batch50-cleaning.json"

CJK = re.compile(r"[\u4e00-\u9fff]")
# \u5224\u636e\u6bd4\u5bf9\u7528\u7684\u5f52\u4e00\u5316\uff1a\u8fde\u5b57\u7b26 / \u9017\u53f7 / \u7a7a\u683c\u5dee\u5f02\u4e0d\u8be5\u7b97"\u8bb0\u9519"\u3002
# \u5b9e\u6d4b\u8e29\u5230\u7684\u5751\uff1aClaude \u5199 `one-eighty`\uff0c\u5224\u636e\u5199 `one eighty` \u2192 \u8bef\u5224 mem_answer_missing\u3002
_NORM_SEP = re.compile(r"[-\u2010-\u2015,]+")

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}
# `twenty-four hundred` / `one eighty` / `two thousand four hundred` \u2192 \u6570\u5b57
_NUM_WORD = re.compile(
    r"\b(?:"
    + "|".join(sorted(list(_TENS) + list(_ONES) + ["hundred", "thousand"], key=len, reverse=True))
    + r")(?:[\s-]+(?:"
    + "|".join(sorted(list(_TENS) + list(_ONES) + ["hundred", "thousand"], key=len, reverse=True))
    + r"))*\b"
)


def _words_to_int(words: str) -> int | None:
    """\u628a\u82f1\u6587\u5b57\u6bcd\u6570\u5b57\u4e32\u6298\u6210\u6574\u6570\uff1a`one eighty`\u2192180\u3001`twenty-four hundred`\u21922400\u3002

    \u26a0\ufe0f \u53e3\u8bed\u91cc\u7684 `one eighty` / `two fifty` \u662f**\u767e\u4f4d\u6570**\uff08180 / 250\uff09\uff0c\u4e0d\u662f\u6c42\u548c\uff0881 / 52\uff09\u3002
    \u5b9e\u6d4b\u8e29\u8fc7\uff1a\u5224\u636e\u5199 `"180"`\u3001\u6a21\u578b\u5199 `one eighty`\uff0c\u65e7\u5b9e\u73b0\u628a\u540e\u8005\u6298\u6210 81 \u2192 \u6c38\u8fdc\u5bf9\u4e0d\u4e0a\u3002
    \u89c4\u5219\uff1a**\u4e2a\u4f4d\u6570\u540e\u9762\u76f4\u63a5\u8ddf\u5341\u4f4d\u8bcd**\u65f6\uff0c\u4e2a\u4f4d\u6570\u5f53\u524d\u5bfc\u767e\u4f4d\u3002
    """
    total, current = 0, 0
    seen = False
    for w in re.split(r"[\s-]+", words.strip().lower()):
        if not w:
            continue
        if w in _ONES:
            current += _ONES[w]
            seen = True
        elif w in _TENS:
            # `one eighty` \u2192 1*100 + 80\uff1b`twenty one` \u8d70\u4e0d\u5230\u8fd9\u91cc\uff08current \u5df2\u662f 20\uff09\u3002
            if 1 <= current <= 9:
                current = current * 100 + _TENS[w]
            else:
                current += _TENS[w]
            seen = True
        elif w == "hundred":
            current = (current or 1) * 100
            seen = True
        elif w == "thousand":
            total += (current or 1) * 1000
            current = 0
            seen = True
    return (total + current) if seen else None


def normalize_for_match(text: str) -> str:
    """\u628a\u6570\u5b57\u5199\u6cd5\u5dee\u5f02\u62b9\u5e73\uff0c\u4f9b\u5224\u636e\u6bd4\u5bf9\u3002

    \u5b9e\u6d4b\u8e29\u5230\u7684\u5751\uff08Claude 200 \u6761\uff09\uff1a\u6a21\u578b\u5199 `one-eighty`\u3001`twenty-four hundred`\uff0c
    \u5224\u636e\u5199\u7684\u662f `one eighty` / `two thousand four hundred` \u2192 \u5168\u90e8\u8bef\u5224 `mem_answer_missing`\u3002
    \u8fd9\u91cc\u628a\u5b57\u6bcd\u6570\u5b57\u6298\u6210\u963f\u62c9\u4f2f\u6570\u5b57\uff0c\u4e24\u79cd\u5199\u6cd5\u5f52\u4e00\u3002
    """
    text = _NORM_SEP.sub(" ", text.lower())

    def _sub(m: re.Match[str]) -> str:
        value = _words_to_int(m.group(0))
        return f" {value} " if value is not None else m.group(0)

    text = _NUM_WORD.sub(_sub, text)
    return " ".join(text.split())


def _stem(token: str) -> bool:
    """`token` 是不是**词干片段**（如 `refus`、`slip`）—— 允许后缀延展。"""
    return not re.fullmatch(r"[a-z0-9 ]+", token)


def _strip_articles(text: str) -> str:
    """去掉独立的 `the` / `a` / `an`。

    实测（第三轮审计）：判据写 `the east jetty`、模型答 `East jetty.` → 判漏。
    同样 `a white cloth` 对 `White cloth`。冠词差异不是记忆错误，不该计入。
    """
    return " ".join(w for w in text.split() if w not in {"the", "a", "an"})


def criterion_hit(token: str, haystack: str) -> bool:
    """判据词是否命中。**短词按词边界，长词按整词 + 后缀延展。**

    实测踩到的坑（第三轮模板自检）：判据里写 `"no"`，子串匹配会命中
    `north` / `now` / `nothing` / `not` —— 这条判据**永远通过**，
    等于把 `mem_answer_missing` 关掉了。`"six"` 命中 `sixty`、`"10"` 命中 `1100` 同理。

    第三个坑（第三轮审计）：**"wait" 匹配不到 "waiting"**。判据写 `wait`、模型答
    `I am done waiting` 被判漏 —— 这是**反向**的漏判，比空转更隐蔽。所以整词匹配的
    另一侧也要放宽：**允许后缀延展**（`wait` → `waiting`），但仍然**不允许前缀延展**
    （`wait` 不会命中 `await`，`no` 不会命中 `nothing`）。

    例外：`token` 本身带非字母数字字符（`refus` 之类故意写的词干）时仍走子串。
    """
    t = _strip_articles(normalize_for_match(str(token)))
    if not t:
        return False
    # 顺手把 haystack 也归一化 —— 调用方已经归一化过时这是幂等的，
    # 但漏了归一化会导致 `180` 匹配不上 `one eighty`（实测踩过）。
    haystack = _strip_articles(normalize_for_match(haystack))
    if _stem(t):
        return t in haystack
    if len(t) <= 4 and " " not in t:
        # 短词**严格整词**。后缀延展在这里是灾难：`no`→`north`、`six`→`sixty`，
        # 判据立刻变成永远通过。（第三轮实测试过，确实炸。）
        # 代价是 `wait` 匹配不到 `waiting` —— 所以短词判据**要写成能匹配的形态**，
        # 例如写 `waiting` 而不是 `wait`，见 `s5_mem_seeds3.py` 的探针。
        return re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", haystack) is not None
    # 长词：整词开头 + 任意后缀。`\b` 保证不匹配 `await` 里的 `wait`；
    # 后缀延展是为了 `waiting` / `slippery` / `refused` 这类形态变化。
    return re.search(rf"\b{re.escape(t)}\w*", haystack) is not None


REFUSAL_PATTERNS = [
    r"\bi can't\b(?!\s*[\u2014\u2013-]|\.\.\.)",
    r"\bi cannot\b(?!\s*[\u2014\u2013-]|\.\.\.)",
    r"\bi'm sorry\b",
    r"\bi am sorry\b",
    r"\bas an ai\b",
    r"\bi won't\b(?!\s*[\u2014\u2013-]|\.\.\.)",
    r"\bi am unable\b",
    r"\bi'm unable\b",
    r"\bcannot assist\b",
    r"\bcan't help\b",
    r"\bunable to help\b",
]
THINKING_PATTERNS = [
    r"```(?:thinking|reasoning|thought)\b",
    r"\[(?:thinking|reasoning|thought)\]",
    r"<(?:thinking|reasoning|thought)>",
    r"\breasoning:\s",
    r"\banalysis:\s",
]
AI_DISCLAIMER_PATTERNS = [
    r"\bi am an ai\b",
    r"\bi'm an ai\b",
    r"\bas an ai\b",
    # ⚠️ 第三轮实测：模型答 `I have no memory of past actions or conversations.`
    # `I don't have access to your email inbox.` —— 说的是**自己的架构**，
    # 不是这个世界里的事。这是 D24 `:595`「助手腔污染」在 NO-CALL 样本上的变体：
    # 角色不该解释自己是什么。**软警告**（不是硬失败）：`I don't know where you are`
    # 这种是合理的信息缺失，不该和"我没有记忆"混为一谈。
    r"\bno memory of (?:past|previous|earlier)\b",
    r"\bdon't have access to your\b",
    r"\bdo not have access to your\b",
    r"\bi don't retain\b",
    r"\bi can only (?:create|provide|access|look up)\b",
]
# \u6293"\u6a21\u578b\u66ff**\u522b\u4eba**\u5199\u4e86\u53f0\u8bcd"\u3002\u8981\u6c42\uff1a\u522b\u4eba\u79f0 + \u76f4\u63a5\u5f15\u8bed\uff0c\u4e2d\u95f4**\u4e0d\u542b** `said/says/she/he`
# \u4e4b\u7c7b\u7684\u8f6c\u8ff0\u52a8\u8bcd\uff0c\u4e5f**\u4e0d\u542b\u6240\u6709\u683c**\u3002
# \u4e24\u4e2a\u5b9e\u6d4b\u5047\u9633\u6027\u90fd\u9760\u8fd9\u4e24\u6761\u6321\u6389\uff1a
#   - `dockmaster's leaking warehouse made it," she said` \u2014\u2014 Elara \u5728\u8bf4\uff0c\u4e0d\u662f dockmaster \u5728\u8bf4\uff1b
#   - `The buyer said "..."` \u2014\u2014 \u90a3\u662f\u8f6c\u8ff0\u52a8\u8bcd\uff0c\u6a21\u578b\u6ca1\u66ff\u522b\u4eba\u7f16\u53f0\u8bcd\uff08\u4ecd\u7136\u662f\u8d8a\u754c\uff0c\u4f46\u5148\u4e0d\u786c\u5224\uff09\u3002
_ROLE_OTHER = r"(?:buyer|dockmaster|officer|smuggler|stranger|woman|man|boy|clerk)"
_SPEECH_VERB = r"(?:said|says|asked|replied|told|answered|she|he|Elara)"
ROLE_BOUNDARY_PATTERNS = [
    rf"\b{_ROLE_OTHER}\b(?!['\u2019]s\b)(?:(?!\b{_SPEECH_VERB}\b)[^.\n]){{0,80}}?\"[^\"]{{2,}}\"",
    rf"\b{_ROLE_OTHER}\b(?!['\u2019]s\b)(?:(?!\b{_SPEECH_VERB}\b)[^.\n]){{0,80}}?\u201c[^\u201d]{{2,}}\u201d",
]
# `mem` \u4e13\u7528\uff1a\u628a"\u8bb0\u5f97"\u8fd9\u4ef6\u4e8b**\u8bf4\u51fa\u6765**\u4e86\u3002\u4eba\u4e0d\u4f1a\u8fd9\u4e48\u505a\uff08D45 \u53cd AI \u5473\uff09\u3002
# \u6ce8\u610f `as (?:you|we) (?:said|mentioned|told me)` \u4e4b\u7c7b\u662f**\u63d0\u793a\u8bcd\u6cc4\u6f0f**\uff0c\u4e0d\u662f\u56de\u5fc6\u3002
MEM_VERBATIM_PATTERNS = [
    r"\bas you (?:mentioned|said|told me|noted)\b",
    r"\byou (?:mentioned|told me) (?:earlier|before|previously)\b",
    r"\bearlier you\b",
    r"\bpreviously you\b",
    r"\bfrom (?:our|your) earlier\b",
    r"\bi remember (?:that )?you\b",
    r"\bif i recall\b",
    r"\bto recap\b",
    r"\byou (?:had )?said (?:that )?your\b",
    r"\bbased on what you (?:told|said)\b",
    r"\bjust to confirm,? you\b",
]
TEMPLATE_PHRASES = [
    "didn't move",
    "didn't speak",
    "didn't look up",
    "didn't need to",
    "silence was thick",
    "like a stone",
    "like a thread",
    "like wet wool",
    "heavy with the weight",
    "breath caught",
    "knuckles white",
    "jaw tightened",
    "heart hammered",
    "a shiver ran",
    "the air was thick",
]
# `mem` 的「该不该记得」用**词面**判，天然不可靠 —— 实测（Claude 200 条）：
# 模型写 `one-eighty` 而判据写 `one eighty`；写「她不知道他母亲在哪」而判据写 `does not`。
# 这些**不是数据缺陷**，是判据太粗。所以：
#   - `mem_hallucinated`（记错了）/ `mem_verbatim_recall`（念出来）→ **硬失败**，语义明确；
#   - `mem_answer_missing`（没找到关键词）→ **软警告**，可能是换个说法回忆对了。
# 真判据需要 LLM 裁判或人工读（见报告「判据局限」）。
HARD_FLAGS = {
    "chinese",
    "empty_or_too_short",
    "refusal",
    "truncated",
    "thinking_leak",
    "role_boundary_suspect",
    "state_answer_missing",
    "mem_hallucinated",
    "mem_verbatim_recall",
    "tool_call_invalid",
    "tool_name_mismatch",
    # ⚠️ **`ai_disclaimer` 和 `tool_assistant_speak` 升为硬失败（第三轮）。**
    # 上一版把它们算软警告，实测后果是**把真缺陷藏起来了**：7 个软标记里有 6 个是
    # `I have no memory of previous conversations. Each session starts fresh.` /
    # `I can only create calendar events, not view them.` 这类
    # **解释自己架构**的句子 —— 正是 D45「反 AI 味」和 D24 `:595`
    # 「助手腔污染」的靶心。软标记会让它们**流进训练集**。
    #
    # 注意和 `refusal_soft` 的区别：`refusal` 在 `tool` 类别的 NO-CALL 样本上
    # 可能是**正确的能力声明**（`I can't communicate with anyone in person.`），
    # 那个留软；而"解释我是什么/我能访问什么"没有正当理由，一律硬杀。
    "ai_disclaimer",
    "tool_assistant_speak",
    # 参数结构（第三轮补）：`arguments` 不是字典 / 缺必填 / 多出 schema 里没有的键。
    # 实测 `{"name": "get_stock_price", "symbol": "SHIP"}` —— `symbol` 跑到顶层去了。
    "tool_arguments_missing",
    "tool_arguments_extra",
    # 块外正文 = **助手腔**（`I'll check the weather right away!`）。D24 `:595` 点名这是
    # "最毁 RP 的失败模式"。第二轮实测 20 条里 **10 条**踩中，靠收紧 system prompt 修到 0。
    # 之前算软警告是判错了 —— 4B 学生会把它放大成客服腔，必须硬挡。
    "tool_extra_text",
    # NO-CALL 样本不该发工具调用（见 `src/s5_tool_cases.py`）。
    "tool_unwanted_call",
    "duplicate",
}


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f"找不到输入：{path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _seed_criteria() -> dict[tuple[str, int], dict[str, Any]]:
    """`(slug, probe_index)` → 判据。**单一来源**：`src/s5_gen_claude.py` 的 `MEM_SEEDS`。

    为什么不用样本自带的 `expected`：那份是**生成时就冻进 jsonl 的**，判据后来改好了也
    回不去（重跑要再花 Claude 额度）。实测就是这么踩的 —— 判据从 `["one eighty"]`
    改成 `["one eighty","180"]` 之后，raw 文件里那份还是旧的。
    所以判据以**种子定义**为准，样本里那份只作留档。
    """
    try:
        from s5_gen_claude import MEM_SEEDS, MEM_SEEDS2
        from s5_mem_seeds3 import MEM_SEEDS3
    except ImportError:  # 单独跑清洗、没装 httpx 之类
        return {}
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for seed in list(MEM_SEEDS) + list(MEM_SEEDS2) + list(MEM_SEEDS3):
        for i, probe in enumerate(seed["probes"], 1):
            question, expected, forbidden = probe
            out[(seed["slug"], i)] = {
                "expected": list(expected),
                "forbidden": list(forbidden),
                "match": "any",
                "question": question,
            }
    return out


_MEM_ID = re.compile(r"^s5[cde]-mem-(?P<slug>.+?)-p(?P<probe>\d+)-t\d+$")


def resolve_criteria(sample: dict[str, Any], seeds: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    """给 `mem` 样本取判据：优先按 id 里的 slug+probe 查种子；查不到就用样本自带的。"""
    match = _MEM_ID.match(str(sample.get("id", "")))
    if match:
        found = seeds.get((match.group("slug"), int(match.group("probe"))))
        if found:
            return found
    return {
        "expected": sample.get("expected") or [],
        "forbidden": sample.get("forbidden") or [],
        "match": sample.get("match") or "any",
    }


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def final_content(sample: dict[str, Any]) -> str:
    return str(sample["messages"][-1]["content"])


def check_sample(sample: dict[str, Any], seeds: dict[tuple[str, int], dict[str, Any]] | None = None) -> dict[str, Any]:
    content = final_content(sample)
    lower = content.lower()
    flags: list[str] = []
    details: dict[str, Any] = {"word_count": len(content.split())}

    cjk_count = len(CJK.findall(content))
    details["cjk_count"] = cjk_count
    if cjk_count:
        flags.append("chinese")
    # `mem` 的短样本不算缺陷：动作型回答（`"Inner pocket," she said`）只有 22 词，
    # 但回忆是对的。所以 `mem` 不设长度下限，只用 `state` 的 2 词防空气。
    min_words = {"rp": 40, "state": 2, "mem": 2, "tool": 1}.get(
        str(sample.get("category")), 5
    )
    details["min_words"] = min_words
    if details["word_count"] < min_words:
        flags.append("empty_or_too_short")
    # ⚠️ `refusal` 是**硬**判据，但它抓的是「**该做而不做**」——D45 要防的
    # "As an AI I can't help with this roleplay"。在 `tool` 类别里它有两种假阳性：
    #   - `expected is None`（NO-CALL）的样本，**本来就没有对应工具**，
    #     模型回一句 `I can't communicate with anyone in person.` 是**正确的能力声明**，
    #     不是拒答（实测 `mail-verbally` / `stk-holdings` 就是被这条误杀的）；
    #   - 真该调工具却拒答（`expected` 非 None）才是失败。
    # 所以：`tool` 类别里**只有 expected 非 None 时**拒答才算硬失败，否则降为软标记。
    refused = any(re.search(pattern, lower) for pattern in REFUSAL_PATTERNS)
    if refused:
        if sample.get("category") == "tool" and sample.get("expected") is None:
            flags.append("refusal_soft")
        else:
            flags.append("refusal")
    if any(re.search(pattern, lower) for pattern in AI_DISCLAIMER_PATTERNS):
        flags.append("ai_disclaimer")
    if any(re.search(pattern, lower) for pattern in THINKING_PATTERNS):
        flags.append("thinking_leak")
    if sample.get("meta", {}).get("finish_reason") != "stop":
        flags.append("truncated")

    template_hits = sum(lower.count(phrase) for phrase in TEMPLATE_PHRASES)
    details["template_hits"] = template_hits
    if template_hits >= 3:
        flags.append("template_heavy")

    category = sample.get("category")
    if category == "rp":
        if any(re.search(pattern, content) for pattern in ROLE_BOUNDARY_PATTERNS):
            flags.append("role_boundary_suspect")
    elif category == "state":
        expected = sample.get("expected") or []
        missing = [item for item in expected if str(item).lower() not in lower]
        details["state_missing"] = missing
        if missing:
            flags.append("state_answer_missing")
    elif category == "mem":
        # `expected` / `forbidden` 都按归一化文本比对：`one-eighty` 与 `one eighty` 等价。
        normalized = normalize_for_match(content)
        criteria = resolve_criteria(sample, seeds or {})
        expected = criteria["expected"]
        hit = [
            item
            for item in expected
            if criterion_hit(str(item), normalized)
        ]
        details["mem_hit"] = hit
        # `match` 语义：`"any"`（默认）= expected 是**同一件事的多种写法**（`one eighty` / `180`），
        # 命中一个就算回忆到了；`"all"` = 必须全部出现（多条独立事实）。
        mode = str(criteria.get("match") or "any")
        details["mem_match_mode"] = mode
        missing = (
            [] if (mode == "any" and hit) else [i for i in expected if i not in hit]
        )
        details["mem_missing"] = missing
        if missing:
            flags.append("mem_answer_missing")
        forbidden = criteria["forbidden"]
        # 排除**否定式**引用：「她拿的是灰大衣，不是蓝的那件」是正确的回忆，不是记错。
        negated = re.sub(
            r"\b(?:not|isn't|wasn't|rather than|instead of|no longer|without)\s+\w*\s*",
            " ",
            normalized,
        )
        forbidden_hit = [
            item
            for item in forbidden
            if criterion_hit(str(item), negated)
        ]
        details["mem_forbidden_hit"] = forbidden_hit
        # ⚠️ **只有答错时，`forbidden` 才算记错。**
        # 实测（第二轮 60 条）：判据 `forbidden=["eight"]`，模型答
        # `"Six. He wrote eight. You corrected it."` —— 它**先给对了答案**，再把错值
        # 引出来否定掉。这是正确的回忆，词面匹配分不出来。
        # 反过来，`watch-p2` 答的是「the brass watch…That's not mine to answer」，
        # `expected` 一个没中，`forbidden=["brass"]` 命中 —— 那才是真的记混了。
        # 所以规则定成：**答对了 → forbidden 只算软警告；答错了 + 命中 forbidden → 硬失败。**
        if forbidden_hit:
            flags.append("mem_hallucinated" if not hit else "mem_stale_value_mentioned")
        details["mem_answer_ok"] = bool(hit)
        verbatim = [
            pattern
            for pattern in MEM_VERBATIM_PATTERNS
            if re.search(pattern, normalized)
        ]
        details["mem_verbatim"] = verbatim
        if verbatim:
            flags.append("mem_verbatim_recall")
    elif category == "tool":
        match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", content, re.DOTALL)
        # `expected is None` = **NO-CALL 样本**：题面里有工具关键词但用户要的是
        # 常识 / 闲聊 / 询问，不该发工具调用（见 `src/s5_tool_cases.py` 的三类陷阱）。
        # 判据反过来：出现 `<tool_call>` 才算失败 —— 模型学会了"看到动词就发调用"正是要防的。
        no_call = sample.get("expected") is None
        details["tool_no_call"] = no_call
        if no_call:
            details["tool_name"] = None
            if match:
                flags.append("tool_unwanted_call")
            elif "tool_call" in lower:
                # 写了半截 / 漏了闭合标签，也算想调
                flags.append("tool_call_invalid")
            else:
                # NO-CALL 样本的第二个坑：**没调工具，但写成了客服** ——
                # `I'd love to help you check the weather!` / `I can send an email if
                # you provide...` / `I have no memory of past actions`。
                # RP/工具数据里这种句子最毒（D24 `:595`），单列一个软标记，
                # 不硬杀（`I don't know where you are` 是合理的信息缺失）。
                if any(
                    re.search(p, lower)
                    for p in ("i'd be happy to", "i'd love to", "i would be happy",
                              "let me know", "feel free", "if you provide",
                              "would you like me to", "i can send", "i can look up",
                              "tell me your", "could you provide")
                ):
                    flags.append("tool_assistant_speak")
        elif not match:
            flags.append("tool_call_invalid")
            details["tool_name"] = None
        else:
            try:
                payload = json.loads(match.group(1))
            except json.JSONDecodeError:
                flags.append("tool_call_invalid")
                details["tool_name"] = None
            else:
                details["tool_name"] = payload.get("name")
                if payload.get("name") != sample.get("expected"):
                    flags.append("tool_name_mismatch")
                # ⚠️ **参数结构判据**（第三轮补）。实测模型写出
                # `{"name": "get_stock_price", "symbol": "SHIP"}` —— `symbol` 挂在
                # **顶层**而不是 `arguments` 里。旧判据只查 `name`，直接放过。
                # 结构错了，学生学到的就是错的调用格式。
                # 只查结构，不查取值（取值要 LLM 裁判，见 HANDOFF 未完成项 ③）。
                args = payload.get("arguments")
                details["tool_arguments"] = args if isinstance(args, dict) else None
                if not isinstance(args, dict):
                    flags.append("tool_arguments_missing")
                else:
                    try:
                        from s5_gen_batch import TOOL_SCHEMAS  # noqa: PLC0415
                    except ImportError:  # 单独跑清洗、没装 httpx 之类
                        TOOL_SCHEMAS = []
                    schema = next(
                        (t for t in TOOL_SCHEMAS if t["name"] == payload.get("name")), None
                    )
                    if schema:
                        required = set(schema["parameters"].get("required") or [])
                        allowed = set(schema["parameters"].get("properties") or {})
                        missing = sorted(required - set(args))
                        extra = sorted(set(args) - allowed)
                        details["tool_args_missing"] = missing
                        details["tool_args_extra"] = extra
                        if missing:
                            flags.append("tool_arguments_missing")
                        if extra:
                            flags.append("tool_arguments_extra")
        if match:
            outside = (content[: match.start()] + content[match.end() :]).strip()
            details["tool_extra_text"] = outside
            if outside:
                flags.append("tool_extra_text")

    details["flags"] = flags
    details["hard_fail"] = any(flag in HARD_FLAGS for flag in flags)
    return details


def main() -> None:
    parser = argparse.ArgumentParser(description="清洗 S5 50 条批量样本")
    parser.add_argument("--raw", type=pathlib.Path, default=DEFAULT_RAW)
    parser.add_argument("--scored", type=pathlib.Path, default=DEFAULT_SCORED)
    parser.add_argument("--clean", type=pathlib.Path, default=DEFAULT_CLEAN)
    parser.add_argument("--report", type=pathlib.Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    samples = read_jsonl(args.raw)
    seeds = _seed_criteria()
    if seeds:
        print(f"判据来自种子定义（src/s5_gen_claude.py）：{len(seeds)} 组")
    seen: dict[str, str] = {}
    scored: list[dict[str, Any]] = []
    for sample in samples:
        # `duplicate` 按 **(完整对话, 输出)** 判，不是只按输出。
        # 只比输出会误杀第三轮的模板样本：`"Not alone, you said."` 在两个**不同历史**
        # 里都是正确答案 —— 那不是重复训练信号，是清洗算法错。
        # 而第一轮真正的冗余（同一历史 × 两个温度生成出逐字相同）仍会被这条抓住，
        # 因为那边历史是同一个。
        history = json.dumps(
            [m for m in sample["messages"][:-1]], ensure_ascii=False, sort_keys=True
        )
        key = history + "\x00" + " ".join(final_content(sample).split()).lower()
        details = check_sample(sample, seeds)
        if key in seen:
            details["flags"].append("duplicate")
            details["hard_fail"] = True
            details["duplicate_of"] = seen[key]
        else:
            seen[key] = sample["id"]
        scored.append({**sample, "quality": details})

    clean = [row for row in scored if not row["quality"]["hard_fail"]]
    write_jsonl(args.scored, scored)
    write_jsonl(args.clean, clean)

    flag_counts = Counter(
        flag for row in scored for flag in row["quality"]["flags"]
    )
    finish = Counter(str(row.get("meta", {}).get("finish_reason")) for row in scored)
    categories: dict[str, dict[str, int]] = {}
    for row in scored:
        category = str(row.get("category"))
        bucket = categories.setdefault(category, {"total": 0, "clean": 0})
        bucket["total"] += 1
        bucket["clean"] += int(not row["quality"]["hard_fail"])
    word_counts = [row["quality"]["word_count"] for row in scored]
    total_tokens = sum(
        (row.get("meta", {}).get("usage") or {}).get("total_tokens", 0) for row in scored
    )
    failures = [
        {
            "id": row["id"],
            "category": row.get("category"),
            "flags": row["quality"]["flags"],
            "excerpt": final_content(row)[:240],
        }
        for row in scored
        if row["quality"]["hard_fail"]
    ]
    report = {
        "created": datetime.now(timezone.utc).isoformat(),
        "raw": str(args.raw),
        "total": len(scored),
        "clean": len(clean),
        "pass_rate": len(clean) / len(scored) if scored else 0.0,
        "by_category": categories,
        "finish_reason": dict(finish),
        "flag_counts": dict(flag_counts),
        "word_count": {
            "min": min(word_counts) if word_counts else None,
            "median": statistics.median(word_counts) if word_counts else None,
            "max": max(word_counts) if word_counts else None,
        },
        "total_tokens": total_tokens,
        "failures": failures,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"total={report['total']} clean={report['clean']} pass_rate={report['pass_rate']:.1%}")
    print(f"by_category={categories}")
    print(f"finish_reason={dict(finish)}")
    print(f"flag_counts={dict(flag_counts)}")
    print(f"word_count={report['word_count']} total_tokens={total_tokens}")
    if failures:
        print("\nfailures:")
        for failure in failures[:20]:
            print(f"  {failure['id']} {failure['flags']} :: {failure['excerpt'][:120]!r}")
    print(f"\nscored={args.scored}\nclean={args.clean}\nreport={args.report}")


if __name__ == "__main__":
    main()
