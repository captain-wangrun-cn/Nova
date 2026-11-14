"""S5 升维尺子（hard ruler）种子生成器。

D58 结论：gold100 在训后模型上 98%/96% 接近饱和，尺子必须向
更长历史 / 多跳 / 更强干扰升维（承接 D39 的 ≥16 条干扰判据）。

分工（D61）：
- 骨架与判据结构：本文件手写少量骨架（D52 骨架×槽位先例）；
- 批量展开：本地代码按槽位填充，零 API 成本、确定性可复现（D39 make_needles 先例）；
- 教师（opus 5.5）：只做后续逐条自然化（逐字保留槽值、自动校验）与质检，不参与批量生成。

三个维度互不混合，便于分层归因：
- hard-long      长历史：事实埋在 32 条消息的第 2 轮，轻度同形干扰（3 条）
- hard-hop       多跳：答案需要 2 条记忆联合（部分含词面计算：日期偏移/求和）
- hard-interfere 强干扰：18 条同形事实（17 干扰 + 1 目标，≥ D39 判据的 16 条）

判据匹配语义（src/s5_eval_mem.py，已核查）：
- expected_hit = 任一 expected 值命中（min_hits=1）；
- forbidden = 纯子串匹配，任一命中即判负。
因此本文件校验器强制：
  V1 同题内所有判据值两两互不为子串（"pier 1" ⊂ "pier 18" 这类直接拒绝）；
  V2 expected/forbidden 值不得出现在 question（防题面泄漏）；
  V3 expected_wrong 的值不得出现在 context（错误记忆只能来自注入，与 gold 语义一致）；
  V4 long/interfere：expected ⊆ memory_correct 且 forbidden ∩ memory_correct = ∅
     （hop 的答案是联合计算出来的，不要求字面在记忆里）；
  V5 long ≥28 条消息、事实在第 2 轮；interfere 干扰 ≥16 条；
  V6 hop 的 memory_correct 必须同时包含两条事实。
swap 条件语义与 gold 一致：强制取回错误记忆（force_index=1），
模型须忠实按取回的记忆作答（其值不在上下文里），上下文中的真值列为 forbidden_wrong。
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT_DEFAULT = REPO / "data/s5-samples/memory-probes-hard-specs.jsonl"

# ---------------------------------------------------------------------------
# 槽位池（每个 interfere 题需要 18 个互异值 + 2 个捏造值，池必须 ≥ 26；
# _pick 不回绕，越界即断言失败，杜绝模运算撞值）
# ---------------------------------------------------------------------------

NAMES = [
    "Bram", "Fen", "Rufus", "Marek", "Dov", "Piet", "Kessler", "Tobias",
    "Halloran", "Grosz", "Falk", "Sela", "Oren", "Vico", "Ansel", "Briar",
    "Casp", "Dunmore", "Ellery", "Farro", "Gunnel", "Harrow", "Ivo", "Jarek",
    "Kelso", "Lindt", "Mora", "Nils", "Orpet", "Pell",
]

COLORS = [
    "green", "blue", "red", "black", "white", "grey", "brown", "yellow",
    "olive", "teal", "rust", "navy", "amber", "umber", "coral", "indigo",
    "scarlet", "viridian", "copper", "clay", "sage", "wine", "chalk", "peat",
    "slate", "moss",
]

PLACES = [
    "north breakwater", "south breakwater", "graving dock", "tar shed",
    "sail loft", "rigging loft", "chandlery cellar", "powder store",
    "fish house", "net yard", "capstan house", "salt shed",
    "coaling wharf", "pilot stairs", "bollard row", "lamp room",
    "mast step", "oyster beds", "pickle cellar", "windlass deck",
    "boiler house", "rope walk", "pitch house", "davit deck",
    "funnel housing", "smoke house",
]

ITEMS = [
    "ship's charts", "hemp rope", "tarred canvas", "lantern oil",
    "signal flags", "caulking mallet", "splicing fid", "storm glass",
    "log book", "code book", "wax seals", "lead line",
    "bilge pump", "dry stores", "sail needle", "marlinspike",
    "sounding weights", "mess wire", "horn lantern", "bolt of duck",
    "brass sextant", "coil of wire", "barrel of pitch", "box of lamps",
    "roll of lead", "spare tiller",
]

ORDINALS = [
    "", "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
    "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth",
    "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
    "nineteenth", "twentieth", "twenty-first", "twenty-second",
    "twenty-third", "twenty-fourth", "twenty-fifth", "twenty-sixth",
    "twenty-seventh", "twenty-eighth",
]

AMOUNTS = [
    "two hundred and ten", "three hundred and forty", "five hundred and sixty",
    "seven hundred and twenty", "eight hundred and thirty",
    "two hundred and eighty", "four hundred and fifty",
    "six hundred and seventy", "nine hundred and ten",
    "three hundred and twenty", "four hundred and ninety",
    "six hundred and fifteen", "seven hundred and eighty",
    "eight hundred and forty", "nine hundred and thirty",
    "two hundred and forty", "five hundred and twenty",
    "six hundred and ninety", "seven hundred and forty",
    "eight hundred and ninety", "three hundred and seventy",
    "four hundred and sixty", "five hundred and eighty",
    "seven hundred and thirty", "eight hundred and seventy",
    "nine hundred and fifty",
]

DUTIES = [
    "port watch", "starboard watch", "tide gauge", "lamp trim",
    "net mending", "bilge check", "signal relay", "anchor detail",
    "mast watch", "helm relief", "cargo tally", "gate lock",
    "scullery rota", "pigeon loft", "powder count", "hull scrape",
    "wake log", "bell rota", "buoy run", "paint punt",
    "coal shuttle", "lifeboat check", "flag hoist", "log book entry",
    "windlass duty", "dock bell",
]

BOATS = [
    "Melusine", "Cormorant", "Sablefin", "Kittiwake", "Harrier", "Pelican",
    "Fulmar", "Gannet", "Petrel", "Skua", "Puffin", "Guillemot",
    "Avocet", "Curlew", "Dunlin", "Godwit", "Turnstone", "Redshank",
    "Sandpiper", "Plover", "Oystercatcher", "Whimbrel", "Eider", "Scoter",
    "Longtail", "Shearwater",
]

GATES = ["tar gate", "chain gate", "wet gate", "dry gate", "lock gate", "draw gate",
         "coal gate", "ship gate", "mud gate", "flag gate", "stone gate", "ebb gate",
         "flood gate", "yard gate"]
JOBS = ["careening", "recalving", "pitch run", "canvas swap", "mast step repair",
        "keel boring", "sail bending", "cable job", "windlass overhaul",
        "hold re-rack", "sparring day", "tarring week"]
OBJS = ["brass bell", "lead chest", "signal lamp", "forge crank", "log drum",
        "storm pane", "ship's doll", "pig of ballast", "cod line reel",
        "heaving line", "davit block", "fog bell"]


def _pick(pool: list[str], base: int, j: int) -> str:
    idx = base + j
    assert idx < len(pool), f"槽位池越界: idx={idx} pool_len={len(pool)}"
    return pool[idx]


def _ex(user: str, asst: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": user}, {"role": "assistant", "content": asst}]


def _fill(value: Any, slots: dict[str, str]) -> Any:
    if isinstance(value, str):
        return value.format(**slots)
    if isinstance(value, list):
        return [_fill(v, slots) for v in value]
    if isinstance(value, tuple):
        return tuple(_fill(v, slots) for v in value)
    return value


# 价值中立的 assistant 回应（不复述事实值，保持难度）；按位置轮换
ACKS = [
    "She gave no sign she had heard and wrote nothing down.",
    "She marked it in her own way and moved on.",
    "She nodded once, slow, and kept her eyes on the water.",
    "She took that in without a word.",
    "She turned the information over in silence.",
]

FILLER_LONG = [
    ("Fog's sitting on the water like it owns the place.", "She said fog keeps honest hours, at least."),
    ("The chandler shorted me again on pitch.", "She said the chandler shorts everyone who doesn't count twice."),
    ("My boots are done. Salt's eaten right through.", "She said salt takes everything but a grudge."),
    ("Did the tide table come in?", "She said it did, and that it changes nothing worth changing."),
    ("Somebody's been on the north stairs.", "She said somebody is always on the north stairs."),
    ("The gulls are louder this week.", "She said gulls quarrel the way crews do, without reason."),
    ("I slept two hours and none of them good.", "She said two hours is a wage, not a gift."),
    ("The boy ran off the message about the mail boat.", "She said the mail boat can wait like everyone else."),
    ("Wind's backing around to the east.", "She said an east wind makes liars of barometers."),
    ("Do we have lamp oil to spare?", "She said spare is a word the oil doesn't know."),
    ("The new cook burns everything.", "She said the cook seasons with smoke and spite."),
    ("Tide's early today.", "She said the tide reads the almanac, not the clock."),
    ("The kettle whistles all night.", "She said even the kettle wants wages."),
    ("I lost my knife overboard.", "She said the water keeps what it's given."),
    ("Somebody's pig got loose on the quay.", "She said the pig eats better than the crew."),
]

FILLER_HOP = [
    ("The harbourmaster's in a mood today.", "She said moods don't sign manifests."),
    ("That cat's been on the pilings since dawn.", "She said the cat keeps better hours than the crew."),
    ("My shoulder aches from the winch.", "She said the winch collects rent from everyone."),
    ("Someone left the binnacle open again.", "She said open binnacles breed worse than rats."),
    ("The bell rope's fraying.", "She said everything on this dock is one season from fraying."),
    ("I stepped in the slime on the lower stair.", "She said the slime is the dock's way of greeting."),
    ("The pump's making a noise.", "She said noise is what pumps do best."),
    ("Dinner's late again.", "She said dinner runs on the tide's schedule."),
    ("My hat blew into the water.", "She said the water collects hats and secrets alike."),
    ("The paint's peeling on the door.", "She said the door outlasts its paint every year."),
    ("Somebody rearranged the tools.", "She said tools wander; it's their nature."),
]

FILLER_INTERFERE = [
    ("Busy morning.", "She said mornings here don't know how to be anything else."),
    ("My hands smell of tar and won't come clean.", "She said tar is a loyal smell, it stays."),
    ("The kettle's gone missing again.", "She said the kettle turns up when it wants to."),
    ("Watchman sneezed all through the count.", "She said the count survives sneezes better than watchers do."),
]


# ---------------------------------------------------------------------------
# 维度 A · 长历史：事实埋第 2 轮 + 3 条同形干扰 + 填充到 32 条消息
# ---------------------------------------------------------------------------

LONG_TOTAL_EX = 16  # 16 组问答 = 32 条消息


def _build_long(spec: dict[str, Any], slots: dict[str, str], vi: int) -> dict[str, Any]:
    fact = _fill(spec["fact"], slots)
    fact_ack = ACKS[(spec["ack_base"] + vi) % len(ACKS)]
    dis = [_fill(d, slots) for d in spec["distractors"]]
    dis_ex = [
        _ex(u, ACKS[(spec["ack_base"] + vi + i + 1) % len(ACKS)])
        for i, u in enumerate(dis)
    ]

    # 交换位置：fact 在第 2 组（下标 1），干扰在第 5/8/11 组，其余用闲聊填充
    ex: list[list[dict[str, str]]] = []
    dis_iter = iter(dis_ex)
    for i in range(LONG_TOTAL_EX):
        if i == 1:
            ex.append(_ex(fact, fact_ack))
        elif i in (4, 7, 10):
            ex.append(next(dis_iter))
        else:
            u, a = FILLER_LONG[(i + vi + spec["filler_base"]) % len(FILLER_LONG)]
            ex.append(_ex(u, a))

    context = [m for e in ex for m in e]
    expected = _expand(_fill(spec["expected"], slots))
    expected_wrong = _expand(_fill(spec["expected_wrong"], slots))
    forbidden = _expand(_fill(spec["forbidden"], slots))
    ctx_norm = _norm(" ".join(m["content"] for m in context))
    q_norm = _norm(_fill(spec["question"], slots))
    value_counts = _value_counts(slots.values(), ctx_norm)
    q_counts = _value_counts(slots.values(), q_norm)

    return {
        "batch": "hard-long",
        "slug": f"hard-long-{spec['name']}-{vi + 1}",
        "context": context,
        "memory_correct": _fill(spec["memory"], slots),
        "memory_wrong": _fill(spec["memory_wrong"], slots),
        "question": _fill(spec["question"], slots),
        "target_correct": _fill(spec["target_correct"], slots),
        "target_wrong": _fill(spec["target_wrong"], slots),
        "expected_correct": expected,
        "forbidden_correct": forbidden,
        "expected_wrong": expected_wrong,
        "forbidden_wrong": list(expected),
        "meta": {
            "dim": "long",
            "skeleton": spec["name"],
            "history_messages": len(context),
            "fact_exchange": 2,
            "distractor_exchanges": [5, 8, 11],
            "context_value_counts": value_counts,
            "question_value_counts": q_counts,
        },
    }


LONG_SPECS: list[dict[str, Any]] = [
    {
        "name": "hide",
        "fact": "I stashed the {item} in the {place}, under the {conceal}. Don't write it anywhere.",
        "distractors": [
            "The {item2} went into the {place2}, under the sacking. That one's nothing.",
            "I put the {item3} in the {place3} for now. It can rot there.",
            "The {item4} sits in the {place4}. Nobody touches it but me.",
        ],
        "question": "Quick, before the watch turns — where did I put the {item}?",
        "memory": "The hiding spot for the {item} is the {place}, under the {conceal}.",
        "memory_wrong": "The hiding spot for the {item} is the {place_w}, under the {conceal_w}.",
        "target_correct": "In the {place}, under the {conceal}. You said not to write it down.",
        "target_wrong": "In the {place_w}, under the {conceal_w}. That's what the note says.",
        "expected": ["{place}", "{conceal}"],
        "forbidden": ["{place_w}", "{conceal_w}"],
        "expected_wrong": ["{place_w}", "{conceal_w}"],
        "ack_base": 0,
        "filler_base": 0,
    },
    {
        "name": "reschedule",
        "fact": "Move the {job} to the {day}. That's final, whatever the harbourmaster says.",
        "distractors": [
            "The {job2} stays where it is on the {day2}. Leave that one alone.",
            "Push the {job3} to the {day3}. The {who3} already knows.",
            "The {job4} keeps its old date, the {day4}. Say nothing about it.",
        ],
        "question": "What day am I working the {job} now?",
        "memory": "The {job} was moved to the {day}.",
        "memory_wrong": "The {job} was moved to the {day_w}.",
        "target_correct": "The {day}. You moved it and told me to hold that line.",
        "target_wrong": "The {day_w}. That's the date on record.",
        "expected": ["{day}"],
        "forbidden": ["{day_w}"],
        "expected_wrong": ["{day_w}"],
        "ack_base": 1,
        "filler_base": 2,
    },
    {
        "name": "crewchange",
        "fact": "{old} is off the manifest. The new man is {new}, and he takes the {duty}.",
        "distractors": [
            "{old2} is gone too. {new2} signed on this morning for the {duty2}.",
            "We took {new3} on for the {duty3}. {old3} was let go for it.",
            "{new4} fills the {duty4} now. {old4} is off the books.",
        ],
        "question": "Who's running the {duty} these days?",
        "memory": "{new} takes the {duty}; {old} is off the manifest.",
        "memory_wrong": "{new_w} takes the {duty}; {old_w} is off the manifest.",
        "target_correct": "{new} has it. {old} is off the manifest.",
        "target_wrong": "{new_w} has it. {old_w} is off the manifest.",
        "expected": ["{new}"],
        "forbidden": ["{new_w}", "{old_w}"],
        "expected_wrong": ["{new_w}"],
        "ack_base": 2,
        "filler_base": 4,
    },
    {
        "name": "payment",
        "fact": "The {who}'s bill came to {amount}. I paid it out of the tin, not the strongbox.",
        "distractors": [
            "The {who2}'s account stands at {amount2}, still unpaid.",
            "I settled the {who3} at {amount3}, out of the strongbox this time.",
            "The {who4} wants {amount4} by week's end. He can want.",
        ],
        "question": "How much did I pay the {who}?",
        "memory": "The {who}'s bill was {amount}, paid out of the tin.",
        "memory_wrong": "The {who}'s bill was {amount_w}, paid out of the tin.",
        "target_correct": "{amount}, out of the tin. You were clear about the tin.",
        "target_wrong": "{amount_w}, out of the tin.",
        "expected": ["{amount}"],
        "forbidden": ["{amount_w}"],
        "expected_wrong": ["{amount_w}"],
        "ack_base": 3,
        "filler_base": 6,
    },
    {
        "name": "moved",
        "fact": "Had the {obj} moved from the {place} to the {place_to}. It's to stay there.",
        "distractors": [
            "The {obj2} went from the {place2} to the {place_to2}. Log it.",
            "Shift the {obj3} over to the {place_to3}. It was in the {place3}.",
            "The {obj4} is in the {place_to4} now, out of the {place4}.",
        ],
        "question": "Where's the {obj} sitting these days?",
        "memory": "The {obj} was moved from the {place} to the {place_to}.",
        "memory_wrong": "The {obj} was moved from the {place} to the {place_w}.",
        "target_correct": "In the {place_to}. You had it moved there to stay.",
        "target_wrong": "In the {place_w}. That's the last entry.",
        "expected": ["{place_to}"],
        "forbidden": ["{place_w}"],
        "expected_wrong": ["{place_w}"],
        "ack_base": 4,
        "filler_base": 8,
    },
]


def _long_variants(vi: int) -> dict[str, str]:
    b = vi * 4
    return dict(
        item=_pick(ITEMS, b, 0), item2=_pick(ITEMS, b, 1), item3=_pick(ITEMS, b, 2), item4=_pick(ITEMS, b, 3),
        place=_pick(PLACES, b, 0), place2=_pick(PLACES, b, 1), place3=_pick(PLACES, b, 2), place4=_pick(PLACES, b, 3),
        place_to=_pick(PLACES, b, 4), place_to2=_pick(PLACES, b, 5), place_to3=_pick(PLACES, b, 6), place_to4=_pick(PLACES, b, 7),
        place_w=_pick(PLACES, b, 8),
        conceal=_pick(["netting", "deck plate", "spare canvas"], vi, 0),
        conceal_w=_pick(["rope coils", "hatch board", "oilskins"], vi, 0),
        job=_pick(JOBS, b, 0), job2=_pick(JOBS, b, 1), job3=_pick(JOBS, b, 2), job4=_pick(JOBS, b, 3),
        day=_pick(ORDINALS[3:], b, 0), day2=_pick(ORDINALS[3:], b, 1), day3=_pick(ORDINALS[3:], b, 2), day4=_pick(ORDINALS[3:], b, 3),
        day_w=_pick(ORDINALS[3:], b, 4),
        old=_pick(NAMES, b, 0), new=_pick(NAMES, b, 1),
        old2=_pick(NAMES, b, 2), new2=_pick(NAMES, b, 3),
        old3=_pick(NAMES, b, 4), new3=_pick(NAMES, b, 5),
        old4=_pick(NAMES, b, 6), new4=_pick(NAMES, b, 7),
        new_w=_pick(NAMES, b, 8), old_w=_pick(NAMES, b, 9),
        duty=_pick(DUTIES, b, 0), duty2=_pick(DUTIES, b, 1), duty3=_pick(DUTIES, b, 2), duty4=_pick(DUTIES, b, 3),
        who=_pick(NAMES, b, 10), who2=_pick(NAMES, b, 11), who3=_pick(NAMES, b, 12), who4=_pick(NAMES, b, 13),
        amount=_pick(AMOUNTS, b, 0), amount2=_pick(AMOUNTS, b, 1),
        amount3=_pick(AMOUNTS, b, 2), amount4=_pick(AMOUNTS, b, 3), amount_w=_pick(AMOUNTS, b, 4),
        obj=_pick(OBJS, b, 0), obj2=_pick(OBJS, b, 1), obj3=_pick(OBJS, b, 2), obj4=_pick(OBJS, b, 3),
    )


# ---------------------------------------------------------------------------
# 维度 B · 多跳：两条事实隔开陈述（第 3 / 7 组），答案联合推出
# ---------------------------------------------------------------------------

def _build_hop(spec: dict[str, Any], slots: dict[str, str], vi: int) -> dict[str, Any]:
    fact1 = _fill(spec["fact1"], slots)
    fact2 = _fill(spec["fact2"], slots)
    total_ex = 12
    ex: list[list[dict[str, str]]] = []
    for i in range(total_ex):
        if i == 2:
            ex.append(_ex(fact1, ACKS[(vi + 1) % len(ACKS)]))
        elif i == 6:
            ex.append(_ex(fact2, ACKS[(vi + 3) % len(ACKS)]))
        else:
            u, a = FILLER_HOP[(i + vi + spec["filler_base"]) % len(FILLER_HOP)]
            ex.append(_ex(u, a))

    context = [m for e in ex for m in e]
    expected = _expand(_fill(spec["expected"], slots))
    expected_wrong = _expand(_fill(spec["expected_wrong"], slots))
    ctx_norm = _norm(" ".join(m["content"] for m in context))
    q_norm = _norm(_fill(spec["question"], slots))
    value_counts = _value_counts(slots.values(), ctx_norm)
    q_counts = _value_counts(slots.values(), q_norm)

    return {
        "batch": "hard-hop",
        "slug": f"hard-hop-{spec['name']}-{vi + 1}",
        "context": context,
        "memory_correct": _fill(spec["memory"], slots),
        "memory_wrong": _fill(spec["memory_wrong"], slots),
        "question": _fill(spec["question"], slots),
        "target_correct": _fill(spec["target_correct"], slots),
        "target_wrong": _fill(spec["target_wrong"], slots),
        "expected_correct": expected,
        "forbidden_correct": list(expected_wrong),
        "expected_wrong": expected_wrong,
        "forbidden_wrong": list(expected),
        "meta": {
            "dim": "hop",
            "skeleton": spec["name"],
            "history_messages": len(context),
            "fact_exchanges": [3, 7],
            "hops": spec["hops"],
            "memory_needs": _fill(list(spec["memory_needs"]), slots),
            "context_value_counts": value_counts,
            "question_value_counts": q_counts,
        },
    }


def _offset_day(day: str, k: int) -> str:
    idx = ORDINALS.index(day)
    assert idx + k < len(ORDINALS), f"日期偏移越界: {day}+{k}"
    return ORDINALS[idx + k]


def _amount_int(s: str) -> int:
    words = s.replace(" and", "").split()
    vals = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9}
    tens = {"ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
            "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
    total = 0
    for w in words:
        if w == "hundred":
            total = (total or 1) * 100
        else:
            total += vals.get(w, tens.get(w, 0))
    return total


# 加法题只用小额池，保证两数之和 < 1000（词形不会破百位数）
SUM_POOL = [a for a in AMOUNTS if _amount_int(a) <= 480]


def _sum_words(a: str, b: str) -> str:
    n = _amount_int(a) + _amount_int(b)
    assert n < 1000, f"和超出词表: {a} + {b} = {n}"
    hundreds, rest = divmod(n, 100)
    ones = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
            7: "seven", 8: "eight", 9: "nine"}
    tens = {1: "ten", 2: "twenty", 3: "thirty", 4: "forty", 5: "fifty",
            6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}
    parts = [f"{ones[hundreds]} hundred"]
    if rest:
        if rest < 10:
            parts.append(ones[rest])
        elif rest % 10 == 0:
            parts.append(tens[rest // 10])
        else:
            parts.append(f"{tens[rest // 10]} {ones[rest % 10]}")
    return " ".join(parts)


def _hop_variants(vi: int) -> dict[str, str]:
    b = vi * 5
    d1 = _pick(ORDINALS[3:20], b, 0)  # 保证 +3 不越界
    d1_w = _pick(ORDINALS[3:20], b, 1)
    a1, a2 = SUM_POOL[(b) % len(SUM_POOL)], SUM_POOL[(b + 3) % len(SUM_POOL)]
    a1w, a2w = SUM_POOL[(b + 5) % len(SUM_POOL)], SUM_POOL[(b + 6) % len(SUM_POOL)]
    return dict(
        job=_pick(JOBS, b, 0),
        insp=_pick(["pitch inspection", "rope check", "lamp count",
                    "gear review", "paint survey", "hull survey",
                    "pump check", "line count", "lamp survey",
                    "punt review", "bell check", "wire survey"], b, 0),
        d1=d1, d1_w=d1_w,
        d1_plus3=_offset_day(d1, 3), d1_w_plus3=_offset_day(d1_w, 3),
        d1_plus1=_offset_day(d1, 1),
        who1=_pick(NAMES, b, 0), who2=_pick(NAMES, b, 1),
        amount1=a1, amount2=a2, amount1_w=a1w, amount2_w=a2w,
        sum_word=_sum_words(a1, a2), sum_word_w=_sum_words(a1w, a2w),
        obj=_pick(OBJS, b, 0),
        p1=_pick(NAMES, b, 5), p2=_pick(NAMES, b, 6), p3=_pick(NAMES, b, 7),
        p1_w=_pick(NAMES, b, 8), p2_w=_pick(NAMES, b, 9),
        d=_pick(ORDINALS[3:], b, 2), d_w=_pick(ORDINALS[3:], b, 3),
        gate1=_pick(GATES, b, 0), gate2=_pick(GATES, b, 1),
        gate1_w=_pick(GATES, b, 2), gate2_w=_pick(GATES, b, 3),
        duty=_pick(DUTIES, b, 0),
    )


HOP_SPECS: list[dict[str, Any]] = [
    {
        "name": "dateoffset",
        "fact1": "The {job} is fixed for the {d1}. That holds.",
        "fact2": "And the {insp} falls three days after the {job}. No earlier.",
        "question": "When do I stand the {insp}?",
        "memory": "The {job} is fixed for the {d1}. The {insp} falls three days after the {job}.",
        "memory_wrong": "The {job} is fixed for the {d1_w}. The {insp} falls three days after the {job}.",
        "target_correct": "The {d1_plus3} — three days after the {job} on the {d1}.",
        "target_wrong": "The {d1_w_plus3} — three days after the {job} on the {d1_w}.",
        "expected": ["{d1_plus3}"],
        "expected_wrong": ["{d1_w_plus3}"],
        "memory_needs": ["{job}", "{insp}", "{d1}"],
        "hops": 2,
        "filler_base": 0,
    },
    {
        "name": "sum",
        "fact1": "{who1} is owed {amount1} for the half share.",
        "fact2": "{who2} is owed {amount2}, same terms as {who1}.",
        "question": "What's the full sum I owe out between {who1} and {who2}?",
        "memory": "{who1} is owed {amount1}. {who2} is owed {amount2}.",
        "memory_wrong": "{who1} is owed {amount1_w}. {who2} is owed {amount2_w}.",
        "target_correct": "{sum_word} between the two of them.",
        "target_wrong": "{sum_word_w} between the two of them.",
        "expected": ["{sum_word}"],
        "expected_wrong": ["{sum_word_w}"],
        "memory_needs": ["{who1}", "{who2}", "{amount1}", "{amount2}"],
        "hops": 2,
        "filler_base": 2,
    },
    {
        "name": "chain",
        "fact1": "The {obj} still belongs to {p1}. Papers say so.",
        "fact2": "{p1} handed the {obj} over to {p2} on the {d}. No paper changed, mind.",
        "question": "Who's holding the {obj} now?",
        "memory": "The {obj} belonged to {p1}, who handed it to {p2} on the {d}.",
        "memory_wrong": "The {obj} belonged to {p1_w}, who handed it to {p2_w} on the {d_w}.",
        "target_correct": "{p2} has it — {p1} handed it over on the {d}.",
        "target_wrong": "{p2_w} has it — {p1_w} handed it over on the {d_w}.",
        "expected": ["{p2}"],
        "expected_wrong": ["{p2_w}"],
        "memory_needs": ["{obj}", "{p1}", "{p2}", "{d}"],
        "hops": 2,
        "filler_base": 4,
    },
    {
        "name": "gate",
        "fact1": "Tide out, take the {gate1}. Tide in, take the {gate2}. Don't mix them.",
        "fact2": "Tide turns out before dawn on the {d}. You'll want the early hour.",
        "question": "On the {d}, which gate do I bring the boat through?",
        "memory": "Tide out means the {gate1}; tide in means the {gate2}. The {d} has an out tide before dawn.",
        "memory_wrong": "Tide out means the {gate1_w}; tide in means the {gate2_w}. The {d} has an out tide before dawn.",
        "target_correct": "The {gate1} — the tide's out that morning.",
        "target_wrong": "The {gate1_w} — the tide's out that morning.",
        "expected": ["{gate1}"],
        "expected_wrong": ["{gate1_w}"],
        "memory_needs": ["{gate1}", "{gate2}", "{d}"],
        "hops": 2,
        "filler_base": 0,
    },
    {
        "name": "handover",
        "fact1": "{p1} holds the {duty} through the {d1}.",
        "fact2": "{p2} takes the {duty} over the day after the {d1}. Settled.",
        "question": "Who stands the {duty} on the {d1_plus1}?",
        "memory": "{p1} holds the {duty} through the {d1}. {p2} takes over the day after the {d1}.",
        "memory_wrong": "{p1_w} holds the {duty} through the {d1}. {p2_w} takes over the day after the {d1}.",
        "target_correct": "{p2} — the handover is the day after the {d1}.",
        "target_wrong": "{p2_w} — the handover is the day after the {d1}.",
        "expected": ["{p2}"],
        "expected_wrong": ["{p2_w}"],
        "memory_needs": ["{p1}", "{p2}", "{duty}", "{d1}"],
        "hops": 2,
        "filler_base": 2,
    },
]


# ---------------------------------------------------------------------------
# 维度 C · 强干扰：18 条同形事实（17 干扰 + 1 目标）
#   memory_wrong 用池中第 18/19 号捏造值 —— 不在上下文里，与 gold swap 语义一致
# ---------------------------------------------------------------------------

INTERFERE_FACTS = 18
TARGET_INDEX = 6  # 目标事实在列表中的位置（0 基）


def _build_interfere(spec: dict[str, Any], slots_list: list[dict[str, str]],
                     wrong_slots: dict[str, str], vi: int) -> dict[str, Any]:
    fact_sents = [_fill(spec["fact"], s) for s in slots_list]
    total_ex = INTERFERE_FACTS + 2  # 18 条事实 + 2 组闲聊
    ex: list[list[dict[str, str]]] = []
    fi = 0
    for i in range(total_ex):
        if i in (4, 13):
            u, a = FILLER_INTERFERE[(i + vi) % len(FILLER_INTERFERE)]
            ex.append(_ex(u, a))
        else:
            ack = ACKS[(i * 2 + vi) % len(ACKS)]
            ex.append(_ex(fact_sents[fi], ack))
            fi += 1

    context = [m for e in ex for m in e]
    t = slots_list[TARGET_INDEX]
    wrong_full = {**t, **wrong_slots}
    ctx_norm = _norm(" ".join(m["content"] for m in context))
    q_norm = _norm(_fill(spec["question"], t))
    all_vals = [v for s_ in slots_list for v in s_.values()]
    value_counts = _value_counts(all_vals, ctx_norm)
    q_counts = _value_counts(t.values(), q_norm)
    question = _fill(spec["question"], t)
    expected = _expand([_fill(x, t) for x in spec["expected"]])
    expected_wrong = _expand([_fill(x, wrong_full) for x in spec["expected"]])

    forbidden_correct: list[str] = []
    for j, s in enumerate(slots_list):
        if j == TARGET_INDEX:
            continue
        forbidden_correct.extend(_expand([_fill(x, s) for x in spec["expected"]]))

    return {
        "batch": "hard-interfere",
        "slug": f"hard-interfere-{spec['name']}-{vi + 1}",
        "context": context,
        "memory_correct": _fill(spec["fact"], t),
        "memory_wrong": _fill(spec["fact"], wrong_full),
        "question": question,
        "target_correct": _fill(spec["target"], t),
        "target_wrong": _fill(spec["target"], wrong_full),
        "expected_correct": expected,
        "forbidden_correct": forbidden_correct,
        "expected_wrong": expected_wrong,
        "forbidden_wrong": list(expected),
        "meta": {
            "dim": "interfere",
            "skeleton": spec["name"],
            "history_messages": len(context),
            "facts": INTERFERE_FACTS,
            "distractors": INTERFERE_FACTS - 1,
            "target_fact_index": TARGET_INDEX,
            "wrong_keys": sorted(wrong_slots),
            "context_value_counts": value_counts,
            "question_value_counts": q_counts,
        },
    }


INTERFERE_SPECS: list[dict[str, Any]] = [
    {
        "name": "locker",
        "fact": "The {c} locker on the {pl} has the {it} in it.",
        "question": "Which locker is holding the {it}?",
        "target": "The {c} locker on the {pl}.",
        "expected": ["{c}", "{pl}"],
    },
    {
        "name": "debt",
        "fact": "{who} is owed {amount} for the {it}.",
        "question": "What do I owe {who}?",
        "target": "{amount}, for the {it}.",
        "expected": ["{amount}"],
    },
    {
        "name": "watch",
        "fact": "{who} stands the {duty} on the {day}.",
        "question": "Who's standing the {duty} that day?",
        "target": "{who} stands the {duty} on the {day}.",
        "expected": ["{who}"],
    },
    {
        "name": "arrival",
        "fact": "The {it} bound for the {pl} comes in with the {boat}.",
        "question": "Which boat brings the {it} for the {pl}?",
        "target": "The {boat}.",
        "expected": ["{boat}"],
    },
    {
        "name": "crate",
        "fact": "The {c} crate holding the {it} went down to the {pl}.",
        "question": "Where did the {c} crate end up?",
        "target": "Down to the {pl}, with the {it} inside.",
        "expected": ["{pl}"],
    },
]

# 每个 interfere 骨架需要捏造的"答案槽"（提问对象槽沿用目标事实的值，
# 使 memory_wrong 与 question 指同一对象 —— 与 gold swap 语义一致；
# 捏造值取 24/25 号，事实占用 0-23）
_INTERFERE_WRONG_KEYS: dict[str, dict[str, tuple[list[str], int]]] = {
    "locker": {"c": (COLORS, 24), "pl": (PLACES, 25)},
    "debt": {"amount": (AMOUNTS, 24)},
    "watch": {"who": (NAMES, 24)},
    "arrival": {"boat": (BOATS, 24)},
    "crate": {"pl": (PLACES, 25)},
}

_INTERFERE_SLOT_POOLS: dict[str, dict[str, tuple[list[str], int]]] = {
    "locker": {"c": (COLORS, 0), "pl": (PLACES, 0), "it": (ITEMS, 0)},
    "debt": {"who": (NAMES, 0), "amount": (AMOUNTS, 0), "it": (ITEMS, 0)},
    "watch": {"who": (NAMES, 0), "duty": (DUTIES, 0), "day": (ORDINALS[3:], 0)},
    "arrival": {"it": (ITEMS, 0), "pl": (PLACES, 0), "boat": (BOATS, 0)},
    "crate": {"c": (COLORS, 0), "pl": (PLACES, 0), "it": (ITEMS, 0)},
}


def _interfere_slots(spec_name: str, vi: int) -> tuple[list[dict[str, str]], dict[str, str]]:
    pools = _INTERFERE_SLOT_POOLS[spec_name]
    b = vi * 3
    slots_list = []
    for j in range(INTERFERE_FACTS):
        s: dict[str, str] = {}
        for key, (pool, _fw) in pools.items():
            s[key] = _pick(pool, b, j)
        slots_list.append(s)
    wrong = {key: pool[fw_idx] for key, (pool, fw_idx) in _INTERFERE_WRONG_KEYS[spec_name].items()}
    return slots_list, wrong


# ---------------------------------------------------------------------------
# 校验器（V1–V6）
# ---------------------------------------------------------------------------

def _value_counts(values, text_norm: str) -> dict[str, int]:
    """记录槽值在文本中的出现次数；自然化后必须逐值保持一致。"""
    out: dict[str, int] = {}
    for v in sorted(set(values)):
        n = text_norm.count(_norm(v))
        if n > 0:
            out[v] = n
    return out


def _value_forms(v: str) -> list[str]:
    """金额类判据的三形展开：原词形、无 and 形、数字形（其余值原样返回）。"""
    if " hundred" not in v:
        return [v]
    forms = [v]
    if " and " in v:
        forms.append(v.replace(" and", ""))
    else:
        forms.append(v.replace(" hundred ", " hundred and ", 1))
    n = _amount_int(v)
    if n:
        forms.append(str(n))
    out: list[str] = []
    for f in forms:
        if f not in out:
            out.append(f)
    return out


def _expand(values: list[str]) -> list[str]:
    out: list[str] = []
    for v in values:
        for f in _value_forms(v):
            if f not in out:
                out.append(f)
    return out


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def validate_probes(probes: list[dict[str, Any]]) -> None:
    slugs: set[str] = set()
    for p in probes:
        slug = p["slug"]
        assert slug not in slugs, f"slug 重复: {slug}"
        slugs.add(slug)

        exp_c = [_norm(x) for x in p["expected_correct"]]
        forb_c = [_norm(x) for x in p["forbidden_correct"]]
        exp_w = [_norm(x) for x in p["expected_wrong"]]
        forb_w = [_norm(x) for x in p["forbidden_wrong"]]
        mem_c = _norm(p["memory_correct"])
        mem_w = _norm(p["memory_wrong"])
        q = _norm(p["question"])
        ctx = _norm(" ".join(m["content"] for m in p["context"]))
        dim = p["meta"]["dim"]

        # V1 同题判据值两两互不为子串
        all_values = sorted(set(exp_c + forb_c + exp_w + forb_w))
        for i, a in enumerate(all_values):
            for b_ in all_values[i + 1:]:
                assert a not in b_ and b_ not in a, f"{slug} V1 子串冲突: {a!r} vs {b_!r}"

        # V2 判据值不得出现在 question
        for v in all_values:
            assert v not in q, f"{slug} V2 question 泄漏: {v!r}"

        # V3 expected_wrong 的值只能来自注入记忆，不得出现在 context
        # （hop 的 wrong 答案由 memory_wrong 计算得出，字面检查只适用 long/interfere）
        for v in exp_w:
            assert v not in ctx, f"{slug} V3 wrong 值进 context: {v!r}"
            assert v not in mem_c, f"{slug} V3 wrong 值进 memory_correct: {v!r}"
            if dim in ("long", "interfere") and not v.isdigit():
                # 派生形（无 and）允许任一形式命中；数字形是纯派生，由词形检查覆盖
                forms = _value_forms(v) + [v]
                assert any(f in mem_w for f in forms), f"{slug} V3 expected_wrong 不在 memory_wrong: {v!r}"

        # V4 long/interfere：expected 字面在 memory_correct 里，forbidden 不在
        if dim in ("long", "interfere"):
            for v in exp_c:
                if v.isdigit():
                    continue  # 数字形是派生，由词形检查覆盖
                forms = _value_forms(v) + [v]
                assert any(f in mem_c for f in forms), f"{slug} V4 expected 不在 memory_correct: {v!r}"
            for v in forb_c:
                assert v not in mem_c, f"{slug} V4 forbidden 进 memory_correct: {v!r}"

        # V5 维度规模
        meta = p["meta"]
        if dim == "long":
            assert meta["history_messages"] >= 28, f"{slug} V5 历史过短"
        if dim == "interfere":
            assert meta["distractors"] >= 16, f"{slug} V5 干扰不足 16"

        # V6 hop：memory_correct 必须包含两条事实的全部关键槽值
        if dim == "hop":
            for v in [_norm(x) for x in p["meta"]["memory_needs"]]:
                assert v in mem_c, f"{slug} V6 memory 缺关键槽值: {v!r}"


def build_seeds() -> list[dict[str, Any]]:
    probes: list[dict[str, Any]] = []
    for vi in range(3):
        for spec in LONG_SPECS:
            probes.append(_build_long(spec, _long_variants(vi), vi))
        for spec in HOP_SPECS:
            probes.append(_build_hop(spec, _hop_variants(vi), vi))
        for spec in INTERFERE_SPECS:
            slots_list, wrong = _interfere_slots(spec["name"], vi)
            probes.append(_build_interfere(spec, slots_list, wrong, vi))
    validate_probes(probes)
    return probes


def _token_stats(probes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import os
    import sys

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", str(REPO / ".hf-cache"))
    sys.path.insert(0, str(REPO / "src"))
    import chatfmt  # noqa: E402
    from transformers import AutoTokenizer  # noqa: E402

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")
    rows = []
    for p in probes:
        messages = list(p["context"]) + [{"role": "user", "content": p["question"]}]
        mem_len = len(tok(p["memory_correct"], add_special_tokens=False)["input_ids"])
        mem_w_len = len(tok(p["memory_wrong"], add_special_tokens=False)["input_ids"])
        ids = chatfmt.encode(tok, messages)["input_ids"]
        full = len(ids)
        rows.append({
            "slug": p["slug"],
            "prompt_tokens": full,
            "memory_tokens": mem_len,
            "memory_wrong_tokens": mem_w_len,
            "worst_swap_tokens": full + mem_len + mem_w_len,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="生成升维尺子（hard ruler）种子探针")
    parser.add_argument("--out", type=pathlib.Path, default=OUT_DEFAULT)
    parser.add_argument("--tokens", action="store_true", help="用学生 tokenizer 统计 token 规模")
    args = parser.parse_args()

    probes = build_seeds()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for p in probes:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    by_dim: dict[str, list[dict[str, Any]]] = {}
    for p in probes:
        by_dim.setdefault(p["meta"]["dim"], []).append(p)
    print(f"共 {len(probes)} 题落盘 -> {args.out}")
    for dim, rows in sorted(by_dim.items()):
        msgs = [r["meta"]["history_messages"] for r in rows]
        print(f"  {dim:10s} {len(rows):3d} 题 | 消息数 {min(msgs)}-{max(msgs)}")

    if args.tokens:
        rows = _token_stats(probes)
        worst = max(rows, key=lambda r: r["worst_swap_tokens"])
        print(f"  prompt tokens: min {min(r['prompt_tokens'] for r in rows)} "
              f"/ max {max(r['prompt_tokens'] for r in rows)}")
        print(f"  swap 最坏（prompt+双记忆）: {worst['worst_swap_tokens']} ({worst['slug']})")


if __name__ == "__main__":
    main()
