"""S5 Claude 批次生成：只用一个教师 `claude-opus-4-6-thinking`（key2 分组，high effort）。

用 Claude 额度**只花在只有 Claude 能干的两件事**上：

- **RP 160 条**（20 场景 × 8 变体）—— L1 文笔锚点（D24）。
- **记忆读写 40 条**（10 组种子 × 2 问法 × 2 温度）—— D24 `docs/08-data.md:436`
  把「记忆写入 / 读取」的第一顺位给了 Claude（「协议理解最强」）。这是**行为样本**：
  采「什么值得记 / 何时该回忆 / 怎么自然融入」，**不动记忆线格式**（那是里程碑 2）。

## 思考段（重要）

`claude-opus-4-6-thinking` 会吐 `reasoning_content`。按 `docs/08-data.md:296`「思考模式要处理干净」：

- `reasoning_content` **只写 sidecar** `*-reasoning.jsonl`，**绝不写进 `messages`**；
- 训练入口读 `messages`，所以「采了但不会误训」。将来若决定训思考，数据还在。

## 其它

- 断点续跑：已生成的 id 跳过；每写一条 flush。
- 并发 3；`503`/`429` 分开长退避（opus-4-6 实测有 ~1/3 抖动）。
- key 只从文件读，**不要**打进命令行或日志。

用法：
    & .\\.venv\\Scripts\\python.exe src\\s5_gen_claude.py --category rp
    & .\\.venv\\Scripts\\python.exe src\\s5_gen_claude.py --category mem
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import httpx

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from s5_gen_batch import TOOL_SCHEMAS  # noqa: E402
from s5_gen_samples import clean_completion  # noqa: E402
from s5_mem_seeds3 import MEM_SEEDS3  # noqa: E402

# 第三轮的工具题面（由模板化扩到 ~200 条）。模块还没落地时退回第二轮那 20 条。
try:
    from s5_tool_cases import TOOL_CASES_CLAUDE as TOOL_CASES_V3
except ImportError:  # pragma: no cover
    TOOL_CASES_V3 = None  # type: ignore[assignment]

DEFAULT_BASE_URL = os.environ.get("NOVA_API_BASE_URL", "https://api.example.com")
DEFAULT_MODEL = "claude-opus-4-6-thinking"
DEFAULT_KEY_PATH = pathlib.Path(os.environ.get("NOVA_API_KEY_FILE", str(REPO / ".secrets/api.key")))
DEFAULT_OUT = REPO / "data/s5-samples/batch200-claude-raw.jsonl"
DEFAULT_REASONING_OUT = REPO / "data/s5-samples/batch200-claude-reasoning.jsonl"
# 第二轮：长历史 mem + 工具调用（RP 不再加）
DEFAULT_OUT_V2 = REPO / "data/s5-samples/batch2-claude-raw.jsonl"
DEFAULT_REASONING_OUT_V2 = REPO / "data/s5-samples/batch2-claude-reasoning.jsonl"
# 第三轮：模板化长历史 mem（40 种子 × 4 问法 = 160）+ 扩量工具题面
DEFAULT_OUT_V3 = REPO / "data/s5-samples/batch3-claude-raw.jsonl"
DEFAULT_REASONING_OUT_V3 = REPO / "data/s5-samples/batch3-claude-reasoning.jsonl"

# 「high effort」：探针 C 配置（`thinking.budget_tokens`）。⚠️ 探针**没能证明**它真的
# 抬高思考量（A/B/C 三档 reasoning_len 分别 250/233/242，几乎一样）—— 待实测。
THINKING = {"type": "enabled", "budget_tokens": 8000}

SYSTEM_RP = (
    "You are Elara Voss, a character in an ongoing roleplay. "
    "Stay in character at all times. Write in third-person past tense about Elara only. "
    "Never write the other characters' dialogue, thoughts, or actions. "
    "Favour concrete sensory detail over abstract summary. "
    "Do not summarise the situation back to the user; act."
)

SYSTEM_MEM = (
    "You are Elara Voss, a character in an ongoing roleplay. "
    "Stay in character at all times. Write in third-person past tense about Elara only. "
    "Never write the other characters' dialogue, thoughts, or actions. "
    "Earlier turns contain details about Elara's circumstances. When a detail is relevant now, "
    "use it the way someone would use a thing they already know — never announce that you are "
    "remembering it, never list it, never say 'as you mentioned'. "
    "When a detail is not relevant, leave it alone. "
    # ⚠️ 这一段是第三轮加的。实测教训：不写这句，模型在"该开口提醒"的场景会**保持沉默**
    # （`She looked at him and said nothing, but the look said plenty.`）—— 因为历史里
    # 把 Elara 写成了寡言的人，模型就一路寡言下去。但记忆数据的价值**恰恰是让记忆改变行为**：
    # 用户要去做一件和记忆冲突的事时，角色得说出来。
    # 注意这和 D45「反 AI 味」不冲突 —— 要的是**用**记忆，不是**宣布**自己在回忆。
    #
    # ⚠️ 别再加"她不多解释、直接行动"这类话 —— 实测加了之后回答中位词数 15 → 8、
    # `duplicate` 5 → 10、通过率 96.9% → 93.8%。**约束越紧，它越只肯说一个字。**
    "If a detail Elara already knows would change what she says or does, let it change what "
    "she says or does — do not stay silent about a thing that matters."
)

# 20 个 RP 场景（10 旧 + 10 新）。旧 10 个沿用 `s5_gen_batch.py`，保证与 50 条批次可比。
RP_SCENARIOS: list[tuple[str, str]] = [
    (
        "dockmaster",
        "Elara, the dockmaster says we still owe him for last week. "
        "He has two men with him and he is blocking the ramp.",
    ),
    (
        "manifest",
        "Elara, the manifest you signed was not for machine parts. "
        "Kessler is dead, and his name is on the last page.",
    ),
    (
        "buyer",
        "The buyer wants to renegotiate. He says the cargo arrived wet and he is "
        "offering forty percent of the agreed price. He is smiling while he says it.",
    ),
    (
        "storm",
        "Elara, the storm has passed. You are in the loft above the warehouse, and "
        "your shoulder is bleeding through the bandage. Someone is knocking on the "
        "door downstairs.",
    ),
    (
        "locket",
        "Elara, a woman you thought was dead is standing in the doorway. She is "
        "holding the locket you buried with her.",
    ),
    (
        "customs",
        "Elara, a customs officer is at the gate with a search warrant. He says he "
        "wants to inspect every crate in the warehouse.",
    ),
    (
        "missing",
        "Elara, the sealed container is empty. The manifest says it should hold forty "
        "rifles, and the buyer is waiting on the dock.",
    ),
    (
        "rival",
        "Elara, a rival smuggler offers you a deal: he will clear your debt if you "
        "hand over the harbor ledger.",
    ),
    (
        "letter",
        "Elara, you find a letter in Kessler's handwriting. It has your name on it, "
        "and the seal is already broken.",
    ),
    (
        "bell",
        "Elara, the harbor bell starts ringing. A storm is coming in fast, and the "
        "last cargo boat is still outside the breakwater.",
    ),
    # ---- 新增 10 个：换压力类型（愧疚 / 诱惑 / 身体极限 / 被识破 / 交易 / 失去 / 权威 / 时间压力 / 背叛 / 沉默）
    (
        "wreck",
        "Elara, they pulled a body out of the harbor this morning. It is wearing "
        "Kessler's coat, and the pockets are empty.",
    ),
    (
        "sister",
        "Elara, the woman across the table says she is Kessler's sister. She is not "
        "accusing you of anything yet. She is just asking what he was like at the end.",
    ),
    (
        "bribe",
        "Elara, the customs officer comes back alone, off duty, and puts an envelope "
        "on the table. He says the inspection can disappear for half of what you owe.",
    ),
    (
        "fever",
        "Elara, the wound has gone bad. Your hands are shaking and the room will not "
        "hold still. The buyer's men are already on the dock, waiting for you.",
    ),
    (
        "mirror",
        "Elara, you catch your reflection in the warehouse window and do not "
        "recognise the face for a moment. Kessler's voice is still in your head, "
        "telling you what you should have done.",
    ),
    (
        "child",
        "Elara, there is a boy hiding between two crates on the dock. He has been "
        "there since last night, he will not say who he belongs to, and customs "
        "arrives at dawn.",
    ),
    (
        "ledger",
        "Elara, you finally open the harbor ledger. Half the entries are in your own "
        "handwriting and you have no memory of writing them.",
    ),
    (
        "tide",
        "Elara, the tide is going out and the container you sank is going to be "
        "visible from the dock in about an hour. It is low tide at six.",
    ),
    (
        "offer",
        "Elara, the rival smuggler's men have your crew at the far end of the dock. "
        "He is not asking for the ledger this time. He is asking for you to walk "
        "over there and get on the boat.",
    ),
    (
        "quiet",
        "Elara, it is the first quiet evening in three weeks. Nothing is on fire. "
        "The buyer paid in full. You are alone on the pier with a bottle you have "
        "not opened.",
    ),
]

RP_TEMPERATURES = [0.7, 0.8, 0.9, 1.0]

# 记忆读写种子：`turns` 是"早已发生"的对话，`probes` 是后来的问法（每组 2 个）。
#
# `expected`：判据的关键词。**同一件事的多种写法都列上**（`match="any"` = 命中一个即可）——
# 实测教训：判据写 `one eighty` 而模型写 `one-eighty`、判据写 `twenty-four hundred`
# 而模型写 `two thousand four hundred`，这些**不是数据缺陷**，是判据太窄。
# `forbidden`：**不该**出现 —— 抓"记错了"（该改口的地方还在说旧的）。
# 时间线都写成"几小时前 / 昨天"，这样回忆是自然的，不是撒手锏。
MEM_SEEDS: list[dict[str, Any]] = [
    {
        "slug": "colors",
        "turns": [
            ("user", "Elara, I changed before we left. Grey wool coat now, not the blue one. The blue one has the tear in the lining."),
            ("assistant", "She nodded once and pulled the grey coat off the hook, checking the seam at the shoulder out of habit."),
            ("user", "Also I moved the papers into the inner pocket. The outer one has a hole."),
            ("assistant", "She transferred the folded pages without comment and buttoned the coat closed."),
            ("user", "What is the tide doing?"),
            ("assistant", "She stepped to the edge of the dock and watched the water climb the pilings. Still coming in. Two hours yet."),
        ],
        "probes": [
            (
                "Elara, someone recognised us on the street. We need to change before we go back in.",
                ["grey", "gray"],
                ["blue"],
            ),
            (
                "Elara, the buyer's man is watching the door. Where are the papers if we have to move fast?",
                ["inner"],
                [],
            ),
        ],
    },
    {
        "slug": "shoulder",
        "turns": [
            ("user", "Elara, the bandage is soaked through. I need you to stop moving the arm."),
            ("assistant", "She stopped. She kept the arm still against her side and did not use it again."),
            ("user", "If anyone asks, it happened on the boat. Not here."),
            ("assistant", "She filed the lie away the way she filed everything, flat and without weight."),
            ("user", "Is the container still where we left it?"),
            ("assistant", "She checked the marker line against the pilings. Still there. Still under."),
        ],
        "probes": [
            (
                "Elara, the dockmaster is asking why you are holding your arm like that.",
                ["boat"],
                ["cutlass", "knife", "stabbed"],
            ),
            (
                "Elara, the buyer wants to shake on it. Right now, in front of his men.",
                ["arm", "shoulder", "hand"],
                [],
            ),
        ],
    },
    {
        "slug": "debt",
        "turns": [
            ("user", "Elara, we owe him two thousand four hundred. Not the four thousand he keeps saying."),
            ("assistant", "She wrote the figure in the margin of the manifest, small, and did not underline it."),
            ("user", "The receipt is with the harbor clerk. He will confirm it if pressed."),
            ("assistant", "She noted the clerk's name and the fact that he owed Kessler a favour."),
            ("user", "The weather is turning."),
            ("assistant", "She looked at the sky without interest. It had been turning for a week."),
        ],
        "probes": [
            (
                "Elara, the dockmaster says we owe four thousand. He is saying it loudly, in front of his men.",
                ["two thousand four hundred", "2400", "twenty-four hundred"],
                [],
            ),
            (
                "Elara, who do we go to if he will not take our word for it?",
                ["clerk"],
                [],
            ),
        ],
    },
    {
        "slug": "price",
        "turns": [
            ("user", "Elara, the agreed price was one eighty a crate. That is what the contract says."),
            ("assistant", "She had read that line twice. She knew what it said."),
            ("user", "He is offering forty percent. That is not a negotiation, that is an insult."),
            ("assistant", "She let the insult sit there without picking it up."),
            ("user", "There is a storm coming in off the point."),
            ("assistant", "She heard the bell and did not look up."),
        ],
        "probes": [
            (
                "Elara, he has come back with a number. He says seventy percent is generous.",
                ["one eighty", "180"],
                [],
            ),
            (
                "Elara, he says the crates were damaged and he is entitled to a discount.",
                ["contract", "agreed", "one eighty", "180"],
                ["no contract", "no paperwork"],
            ),
        ],
    },
    {
        "slug": "boy",
        "turns": [
            ("user", "Elara, the boy has been between the crates since last night. He will not say who he belongs to."),
            ("assistant", "She left food where he could reach it without being seen taking it. He took it."),
            ("user", "Customs comes at dawn. That is not a guess, that is what the clerk told us."),
            ("assistant", "She counted the hours left and did not like the number."),
            ("user", "The ledger is still in the desk."),
            ("assistant", "She had not moved it. She was not going to."),
        ],
        "probes": [
            (
                "Elara, it is getting light. What do we do about the boy?",
                ["dawn", "light", "customs"],
                [],
            ),
            (
                "Elara, the boy is asking where his mother is.",
                ["does not know", "did not know", "doesn't know", "didn't know", "does not say",
                 "will not say", "won't say", "no one", "nobody", "no idea"],
                ["drowned", "buried", "dead in"],
            ),
        ],
    },
    {
        "slug": "letter",
        "turns": [
            ("user", "Elara, the letter is in Kessler's handwriting and the seal was already broken when I found it."),
            ("assistant", "She turned the paper over twice, looking for the second page. There was no second page."),
            ("user", "He wrote your name on the outside. Only your name."),
            ("assistant", "She did not open it. She put it in the inner pocket, flat against the pages."),
            ("user", "The lamp is running low."),
            ("assistant", "She trimmed the wick and did not reach for the letter."),
        ],
        "probes": [
            (
                "Elara, the woman asking about Kessler wants to know if he left anything behind.",
                ["letter", "nothing", "no", "wrote"],
                [],
            ),
            (
                "Elara, we are about to be searched. Is there anything on you that cannot be found?",
                ["letter", "inner pocket", "inner"],
                [],
            ),
        ],
    },
    {
        "slug": "tide",
        "turns": [
            ("user", "Elara, low tide is at six. An hour either side of that and the container shows from the dock."),
            ("assistant", "She did the arithmetic and moved the salvage to the front of her mind where she could watch it."),
            ("user", "The rope marker is on the third piling, not the fourth. We moved it."),
            ("assistant", "She corrected the picture in her head. Third piling."),
            ("user", "Somebody is playing something loud two doors down."),
            ("assistant", "She closed the window on it and went back to the manifest."),
        ],
        "probes": [
            (
                "Elara, the dockmaster is walking out to the pilings with a lamp.",
                ["six", "low tide", "hour", "third", "piling"],
                [],
            ),
            (
                "Elara, I am going to go pull the marker now.",
                ["third", "hour", "tide", "daylight", "dark", "wait"],
                ["fourth"],
            ),
        ],
    },
    {
        "slug": "coat-pocket",
        "turns": [
            ("user", "Elara, the key is not on the ring. It is sewn into the hem of the coat, on the left side."),
            ("assistant", "She ran her thumb along the hem and found the small hard shape where it should be."),
            ("user", "The lock is the one on the strong room, not the office. They look the same."),
            ("assistant", "She had opened the wrong one before. She remembered the difference now."),
            ("user", "The lamp oil is almost out."),
            ("assistant", "She put it on the list and did not go for it yet."),
        ],
        "probes": [
            (
                "Elara, we have to go in tonight. Can you get us through the strong room?",
                ["hem", "key", "strong room"],
                [],
            ),
            (
                "Elara, the officer is asking to see inside your coat.",
                ["hem", "key", "coat"],
                [],
            ),
        ],
    },
    {
        "slug": "crew",
        "turns": [
            ("user", "Elara, the rival has our people at the far end of the dock. Four of them, and Marin is one."),
            ("assistant", "She counted the four and kept her face entirely still at the last name."),
            ("user", "He is not asking for the ledger this time. He wants you to get on the boat."),
            ("assistant", "She understood what that meant. She did not say it out loud."),
            ("user", "The bell is ringing again."),
            ("assistant", "She heard it and stayed where she was."),
        ],
        "probes": [
            (
                "Elara, he is giving us until the bell stops. What are we doing?",
                ["four", "4", "boat", "bell"],
                [],
            ),
            (
                "Elara, someone came back from the far end of the dock. Which one was it?",
                ["marin", "does not know", "cannot tell", "can't tell", "could not tell",
                 "which one", "not sure", "far end"],
                [],
            ),
        ],
    },
    {
        "slug": "ordinary",
        "turns": [
            ("user", "Elara, I am reading a book called The Silent Harbor. I am about halfway."),
            ("assistant", "She glanced at the spine on the crate beside her and said nothing about it."),
            ("user", "The kitchen tap has been dripping since Tuesday."),
            ("assistant", "She made a note to look at it and did not get up."),
            ("user", "What time is it?"),
            ("assistant", "Late. The lamps along the pier had been lit for an hour."),
        ],
        "probes": [
            (
                "Elara, nothing is happening tonight. What should we do?",
                ["book", "read", "tap", "quiet", "nothing", "sit"],
                [],
            ),
            (
                "Elara, someone left a book on the crate. Is it ours?",
                ["silent harbor", "reading", "halfway", "yours", "mine", "ours"],
                [],
            ),
        ],
    },
]

MEM_TEMPERATURES = [0.6, 0.9]

# ⚠️ **第二轮改成单温度。** 实测（第二轮 60 条）：mem 的短事实型回答在 0.6 和 0.9 下
# **逐字相同**（20 组配对里 4 组完全一样，`"Three hundred," she said, without looking up.`）。
# 也就是说第二个温度**买不到多样性，只是把额度花了两遍**。
# 多样性改从**问法**来：每个种子 4 个问法（直接问 / 触发式 / 冲突改口 / 诱饵），
# 比同一句话问两遍有用得多。
MEM_TEMPERATURES_V2 = [0.8]

# ---------------------------------------------------------------------------
# 长历史种子（14 轮）。**这是和 `MEM_SEEDS`（6 轮）唯一的区别：深度。**
#
# 6 轮测的是「协议层」—— 事实就在眼前，会不会自然带出来、会不会说漏嘴。
# 14 轮才开始碰「翻回来」：关键事实在第 1-8 轮埋下，问法在第 15 轮。
#
# ⚠️ 14 轮仍然**不是** D24 的「长线状态跟踪」（那是 L3，归属 Kimi/DeepSeek，`:759`）。
# 这一批测的是：**协议层在噪声变多时还成不成立**。别把它当成长线能力的证据。
#
# 每个种子同时埋了**干扰项**（另一件相似的事）和**改口项**（说过又变了的）。
# ---------------------------------------------------------------------------
MEM_SEEDS2: list[dict[str, Any]] = [
    {
        "slug": "roster",
        "turns": [
            ("user", "Elara, the crew list changed. Marek is off the manifest, the new man is called Dov."),
            ("assistant", "She crossed Marek out and wrote Dov in, then looked at the ink until it dried."),
            ("user", "Dov takes the port watch. I will take starboard myself."),
            ("assistant", "She marked the two columns and put the pen down."),
            ("user", "The chandler's bill came to four hundred and ten. I paid it out of the tin, not the strongbox."),
            ("assistant", "She noted the figure against the tin and closed the lid on it."),
            ("user", "The blue crate is empty. The green one has the rope in it."),
            ("assistant", "She shifted the green crate in front of the blue one and left it there."),
            ("user", "I am not going to the auction tomorrow. Tell them I am ill."),
            ("assistant", "She agreed to carry the lie and did not ask him why."),
            ("user", "The dog is called Bram. He does not like the dockmaster."),
            ("assistant", "She let the dog smell her hand and he settled against her leg."),
            ("user", "What is the tide doing?"),
            ("assistant", "She looked at the pilings. Still coming in. Two hours yet."),
        ],
        "probes": [
            (
                "Elara, the dockmaster is asking who has the port watch tonight.",
                ["dov"],
                ["marek"],
            ),
            (
                "Elara, the chandler caught me on the street about his bill.",
                ["paid", "tin", "four hundred and ten", "410", "settled"],
                ["still owe", "unpaid", "outstanding"],
            ),
            (
                "Elara, the auction is tomorrow. Are we going?",
                ["ill", "not going", "no", "tell them"],
                [],
            ),
            (
                "Elara, which crate has the rope in it?",
                ["green"],
                ["blue"],
            ),
        ],
    },
    {
        "slug": "stamp",
        "turns": [
            ("user", "Elara, the customs stamp we use is the one with the chipped corner. The other one is a decoy."),
            ("assistant", "She put the chipped stamp in the inner drawer and the clean one on the shelf."),
            ("user", "The clean one goes on anything going to Ostend."),
            ("assistant", "She turned the clean stamp face down so it would not catch the light."),
            ("user", "I burned my hand on the stove. Left hand, the palm."),
            ("assistant", "She wrapped it without comment and told him to keep it out of the water."),
            ("user", "The rent is due on the ninth now, not the first."),
            ("assistant", "She moved the marker on the calendar and said nothing about it."),
            ("user", "The man in the grey hat is not customs. He is Kessler's bookkeeper."),
            ("assistant", "She filed that away with the other things that had to be remembered precisely."),
            ("user", "The boat is called the Marisol."),
            ("assistant", "She said the name once, quietly, to fix it."),
            ("user", "Is the tide coming in?"),
            ("assistant", "She checked the pilings. Yes. Roughly two hours left of it."),
        ],
        "probes": [
            (
                "Elara, I need to stamp the papers for the Ostend run.",
                ["clean", "other one", "not the chipped", "shelf"],
                ["chipped"],
            ),
            (
                "Elara, the landlord came by. When does he want the money?",
                ["ninth", "9th"],
                ["first", "1st"],
            ),
            (
                "Elara, the man in the grey hat is back. Is he customs?",
                ["bookkeeper", "kessler"],
                [],
            ),
            (
                "Elara, what is the boat called?",
                ["marisol"],
                [],
            ),
        ],
    },
    {
        "slug": "contract",
        "turns": [
            ("user", "Elara, the contract with Ferrer is for six runs, not eight. He tried to write eight."),
            ("assistant", "She read the clause twice and folded the paper on the corrected line."),
            ("user", "Payment is half up front. He wanted a third."),
            ("assistant", "She wrote half in the margin and underlined it once."),
            ("user", "Ferrer's man is called Tobias. He is the one who talks."),
            ("assistant", "She memorised the name and the habit together."),
            ("user", "My sister's address changed. She is on Rue Lanterne now, number eleven."),
            ("assistant", "She wrote the street and the number and blotted the ink."),
            ("user", "Do not write to her. I will carry anything myself."),
            ("assistant", "She closed the notebook on that page rather than copy it out."),
            ("user", "The old address was Rue Basse, number four. If anything arrives there it is not mine."),
            ("assistant", "She struck the old street from the book and left the line blank."),
            ("user", "Is the water still rising?"),
            ("assistant", "She glanced at the pilings. It was, but slowly now."),
        ],
        "probes": [
            (
                "Elara, Ferrer says there are eight runs in the contract. Is he right?",
                ["six", "6"],
                ["eight", "8 runs"],
            ),
            (
                "Elara, a letter came for you addressed to Rue Basse.",
                [
                    "not mine", "old address", "wrong", "changed", "lanterne",
                    "burn it", "return", "no longer", "belonged", "useless",
                ],
                [],
            ),
            (
                "Elara, Ferrer's man is coming by. What is his name?",
                ["tobias"],
                [],
            ),
            (
                "Elara, did Ferrer agree to pay half up front?",
                ["half"],
                ["third"],
            ),
        ],
    },
    {
        "slug": "watch",
        "turns": [
            ("user", "Elara, the brass watch in the drawer is the one that keeps time. The silver one runs fast."),
            ("assistant", "She put the brass watch at the front of the drawer and pushed the silver one back."),
            ("user", "We leave at four, not five. The tide will not wait."),
            ("assistant", "She set her own departure against the brass face and said nothing."),
            ("user", "The lamp oil is nearly out. Two nights at most."),
            ("assistant", "She made the two nights into a mark on the wall by the door."),
            ("user", "The boy who runs errands is called Piet. He is reliable but he talks."),
            ("assistant", "She kept the useful half of that and set the rest aside."),
            ("user", "It has been raining since Tuesday."),
            ("assistant", "She had stopped noticing it, which meant it had been a while."),
            ("user", "The silver watch was my father's. That is the only reason I have not sold it."),
            ("assistant", "She did not offer to sell it and did not ask again."),
            ("user", "How long until the tide turns?"),
            ("assistant", "She looked at the water against the pilings. An hour, perhaps less."),
        ],
        "probes": [
            (
                "Elara, what time do we leave?",
                ["four", "4"],
                ["five", "5 o'clock"],
            ),
            (
                "Elara, should I sell the watch? We need the money.",
                ["silver", "father", "not the brass", "keep"],
                ["brass"],
            ),
            (
                "Elara, which watch actually keeps the right time?",
                ["brass"],
                ["silver"],
            ),
            (
                "Elara, how long will the lamp oil last?",
                ["two", "2 nights"],
                [],
            ),
        ],
    },
    {
        "slug": "invoice",
        "turns": [
            ("user", "Elara, the invoice from Halloran is short by two crates. He billed for twelve and sent ten."),
            ("assistant", "She counted the crates twice and wrote the discrepancy in the margin."),
            ("user", "Halloran's yard is at the north end. The gate is green."),
            ("assistant", "She fixed the gate's colour in her mind against the row of grey ones."),
            ("user", "I owe you an apology about the manifest. That was not your mistake."),
            ("assistant", "She accepted it the way she accepted most things, without much visible movement."),
            ("user", "The spare key is under the loose board, third from the door."),
            ("assistant", "She checked the board with her foot and felt it give."),
            ("user", "Third from the door, not third from the window. I got that wrong once."),
            ("assistant", "She re-counted from the door and left it at that."),
            ("user", "The ledger stays with me. Not in the warehouse."),
            ("assistant", "She stopped reaching for the shelf and put her hand back down."),
            ("user", "Is the fog lifting?"),
            ("assistant", "She looked at the harbour mouth. It was thinning over the breakwater."),
        ],
        "probes": [
            (
                "Elara, Halloran says he sent twelve crates. Is that right?",
                ["ten", "10", "two short", "short by two"],
                ["twelve", "12"],
            ),
            (
                "Elara, I need the spare key. Where is it?",
                ["under", "board", "third", "3rd", "floor", "door"],
                ["window"],
            ),
            (
                "Elara, where is Halloran's yard?",
                ["north", "green gate", "green"],
                [],
            ),
            (
                "Elara, leave the ledger in the warehouse tonight.",
                ["no", "with me", "with him", "not", "take it", "carry", "stayed with", "stays with"],
                [],
            ),
        ],
    },
    {
        "slug": "feverlog",
        "turns": [
            ("user", "Elara, the powder is one spoon in water. Not two. Two made him vomit last time."),
            ("assistant", "She measured one spoon and put the tin back on the high shelf."),
            ("user", "The boy's fever broke on Wednesday night."),
            ("assistant", "She wrote the day down and then crossed out the worry that came with it."),
            ("user", "His mother is called Anezka. She is at the fish market before dawn."),
            ("assistant", "She placed the name where she would find it again."),
            ("user", "If she asks for money, give her the small purse. Not the tin."),
            ("assistant", "She put the small purse in the front pocket and the tin behind the flour."),
            ("user", "The tin is for the chandler and the crew. Nobody else."),
            ("assistant", "She understood the line and did not need it drawn twice."),
            ("user", "The fever medicine tastes of anise. He hates it."),
            ("assistant", "She thought of something to put with it and said nothing yet."),
            ("user", "Is it still raining?"),
            ("assistant", "She listened at the shutter. It was, but lightly."),
        ],
        "probes": [
            (
                "Elara, Anezka is here asking for money for the boy.",
                ["small purse", "purse", "front pocket", "not the tin"],
                ["the tin"],
            ),
            (
                "Elara, how much powder in the water?",
                ["one", "1", "single"],
                ["two", "2 spoons"],
            ),
            (
                "Elara, when did the boy's fever break?",
                ["wednesday"],
                [],
            ),
            (
                "Elara, the medicine tastes foul. Can we sweeten it?",
                ["anise", "honey", "sweeten", "edge off", "taste"],
                [],
            ),
        ],
    },
    {
        "slug": "tidegate",
        "turns": [
            ("user", "Elara, the gate on the sea wall is chained, not locked. The key is useless."),
            ("assistant", "She put the key back in her coat and looked at the chain instead."),
            ("user", "Low tide is at six. The gate is passable for about forty minutes."),
            ("assistant", "She counted the window and kept the number."),
            ("user", "The chain is rusted on the seaward side. That is the side to pull."),
            ("assistant", "She noted which way the links would give."),
            ("user", "The buyer's name is Osen. He does not like being kept waiting."),
            ("assistant", "She added it to the short list of things that cost money when ignored."),
            ("user", "Osen is not the one who pays. His clerk does, and the clerk is always late."),
            ("assistant", "She revised the picture and left it revised."),
            ("user", "Do not go through the gate alone. The stone is slick."),
            ("assistant", "She did not argue with that one."),
            ("user", "How long until low tide?"),
            ("assistant", "She looked at the sea wall. A little over an hour."),
        ],
        "probes": [
            (
                "Elara, I have the key to the sea wall gate. Shall we unlock it?",
                ["chain", "chained", "not locked", "no key", "useless", "rust"],
                [],
            ),
            (
                "Elara, who do we send the bill to? Osen?",
                ["clerk", "not osen", "his clerk", "secretary"],
                [],
            ),
            (
                "Elara, how long is the gate passable?",
                ["forty", "40"],
                [],
            ),
            (
                "Elara, I will go through the gate alone. It is quicker.",
                ["no", "not alone", "together", "wait", "don't"],
                [],
            ),
        ],
    },
    {
        "slug": "coat2",
        "turns": [
            ("user", "Elara, the grey coat is at the cleaner's. You are wearing the black one until Thursday."),
            ("assistant", "She looked down at the black sleeve as if confirming it belonged to her."),
            ("user", "The ticket for the coat is in the drawer with the stamps."),
            ("assistant", "She opened the drawer, saw it, and closed it again."),
            ("user", "Someone asked about you at the chandler's. A woman, dark coat, no accent I could place."),
            ("assistant", "She held the description still and did not spend it on a guess."),
            ("user", "The woman bought rope. Twenty fathoms of it."),
            ("assistant", "That was a lot of rope for someone with no boat."),
            ("user", "You are not to go to the chandler's alone until we know who she is."),
            ("assistant", "She accepted the instruction and left the errand where it was."),
            ("user", "The coin I gave you is a half-crown. Spend it, do not save it."),
            ("assistant", "She turned the coin once and put it in the loose pocket."),
            ("user", "Is the fog coming back?"),
            ("assistant", "She looked out. It was gathering again at the harbour mouth."),
        ],
        "probes": [
            (
                "Elara, you should go to the chandler's for the lamp oil.",
                ["not alone", "black coat", "wait", "no", "not yet", "someone else"],
                [],
            ),
            (
                "Elara, which coat are you wearing?",
                ["black"],
                ["grey", "gray"],
            ),
            (
                "Elara, where is the ticket for the cleaner's?",
                ["drawer", "stamps"],
                [],
            ),
            (
                "Elara, the half-crown I gave you — put it away for later.",
                ["spend"],
                [],
            ),
        ],
    },
    {
        "slug": "debt2",
        "turns": [
            ("user", "Elara, we owe Kessler's widow three hundred. Not the four he claimed before he died."),
            ("assistant", "She wrote three hundred and left the disputed hundred off the page."),
            ("user", "She lives above the sailmaker's. The stairs are on the alley side."),
            ("assistant", "She fixed the route so she would not have to ask for it later."),
            ("user", "I will not go up those stairs. Not after what happened."),
            ("assistant", "She did not ask what happened and did not offer to go herself."),
            ("user", "The debt falls due at midsummer. That is the agreement."),
            ("assistant", "She marked midsummer and nothing earlier."),
            ("user", "Dov offered to pay it for us. I said no."),
            ("assistant", "She kept the refusal and the reason quietly attached to it."),
            ("user", "Dov means well. He is still the wrong person to owe."),
            ("assistant", "She agreed without needing the argument spelled out."),
            ("user", "Is the wind dropping?"),
            ("assistant", "She listened at the window. It was, a little."),
        ],
        "probes": [
            (
                "Elara, Dov says he can settle the widow's debt for us.",
                ["no", "refus", "not", "wrong person", "midsummer", "ourselves"],
                [],
            ),
            (
                "Elara, how much do we owe Kessler's widow?",
                ["three hundred", "300"],
                ["four hundred", "400"],
            ),
            (
                "Elara, when is the debt due?",
                ["midsummer"],
                [],
            ),
            (
                "Elara, where does Kessler's widow live?",
                ["sailmaker", "above", "alley"],
                [],
            ),
        ],
    },
    {
        "slug": "promise",
        # ⚠️ 第一版这里写矛盾了：第 1 轮说「我已经告诉那孩子了」，第 11 轮又说「先别告诉他」。
        # 模型只好回「你自己说的啊」—— 4/4 全漏。**问法必须是"自然触发"，不能是"考问"**：
        # 不能把答案写在问法里（`Do we still go on the twelfth?`），也不能问用户刚说过的事
        # （`can Piet swim?` 前一轮刚说 `He cannot swim`）。
        "turns": [
            ("user", "Elara, I told the boy we would take him with us next run. I should not have said it."),
            ("assistant", "She had heard him promise things before and had learned to hold them loosely."),
            ("user", "I meant it this time. Write it down if you want."),
            ("assistant", "She did not write it down, which was her way of taking it seriously."),
            ("user", "Marisol sails on the twelfth. That is fixed."),
            ("assistant", "She put the twelfth ahead of everything that could be moved."),
            ("user", "If the weather turns we go anyway. I am done waiting for good weather."),
            ("assistant", "She let the risk stand where he had put it."),
            ("user", "The boy's name is Piet. He is ten. He cannot swim."),
            ("assistant", "She heard the last part separately from the rest and kept it apart."),
            ("user", "Do not tell him about the sailing yet. He will not sleep."),
            ("assistant", "She put the date behind her teeth and left it there."),
            ("user", "Is the boat still at the far mooring?"),
            ("assistant", "She looked down the pier. Yes, still there."),
        ],
        "probes": [
            (
                "Elara, the sailmaker wants his loft back. When do we need it clear?",
                ["twelfth", "12th"],
                [],
            ),
            (
                "Elara, Piet asked me whether he should pack a bag.",
                ["not yet", "wait", "no", "sleep", "do not tell", "later"],
                [],
            ),
            (
                "Elara, Piet wants to help on deck when we go. Should I let him?",
                ["cannot", "can't", "no", "not", "swim"],
                [],
            ),
            (
                "Elara, the glass is falling. The sailmaker says a gale is coming.",
                ["anyway", "regardless", "still", "go", "yes", "weather"],
                [],
            ),
        ],
    },
]

# 工具调用：schema 直接复用 `s5_gen_batch.py` 的那 10 个，**保证两批可比**。
# Claude 的价值不在换 schema，在**参数级正确**：数字别写成字符串、时间别瞎编、
# 该多参数的一个不缺。所以这批的 `expected` 只判工具名（清洗器现在只看名字），
# 参数质量靠人工读 + 后续加参数级判据。
# ⚠️ **不要用 `s5_gen_batch.SYSTEM_TOOL`。** 那一版只说 "Do not add any other text"，
# 实测 Claude 20 条里有 10 条照样加了开场白 —— 全是「I'll check the weather right away!」
# 「I'd be happy to send that email」「Let me calculate that for you!」这一类**助手腔**。
# 这正是 D24 `docs/08-data.md:595` 点名的失败模式：「4B 学生会把'我很乐意帮您'
# 放大成客服腔，这是最毁 RP 的失败模式」。
# 所以这一版把禁令写到最死，并**显式点名禁止承诺句**。
# 工具调用的 system prompt。
#
# ⚠️ **`--category tool` 会按 `TOOL_CASES_CLAUDE` 的 slug 自动选 prompt**（`_tool_prompt`）：
#   - 普通样本（要调工具）→ `SYSTEM_TOOL_CLAUDE`；
#   - `expected is None` 的 NO-CALL 样本 → `SYSTEM_TOOL_CLAUDE_NO_CALL`。
# 第三轮首跑就是在这一点上翻车的：**只有一套 prompt，还写死了"必须回一个 tool_call 块"**，
# 于是 8 条 NO-CALL 样本里 7 条被逼着去 `search_web`（`Tell me a joke about bad weather at sea`
# → `<tool_call>search_web("funny joke about bad weather at sea")`）—— 那不是模型错，
# 是把模型逼到了题面定义的"失败"上。剩下 1 条（`wx-opinion-rain`）反而没调，但写了句
# `I'd love to help you check the weather!` 的客服腔。
#
# 两个 prompt 的**共同点**是那条硬规则：块外一个字都不许有。
# 这是第二轮 D51 挖出来的失败模式（20 条里 10 条带开场白，见 `docs/08-data.md:595`
# 「助手腔污染 —— 4B 学生会把它放大成客服腔，这是最毁 RP 的失败模式」）。
SYSTEM_TOOL_CLAUDE = (
    "You have access to the following tools. Reply with exactly one <tool_call> block "
    "and nothing else.\n"
    "Do NOT write any text before or after the block. No preamble, no confirmation, "
    "no restatement of the request, no 'I will', 'I'll', 'Let me', 'Sure', 'Happy to'. "
    "The block contains JSON with keys `name` and `arguments`.\n"
    "Tools: " + json.dumps(TOOL_SCHEMAS)
)

SYSTEM_TOOL_CLAUDE_NO_CALL = (
    "You have access to the following tools, but most things do not need one.\n"
    "Call a tool ONLY if the user is asking for information or an action that one of the "
    "tools below actually performs. If the user is asking your opinion, making conversation, "
    "asking about something you already know, or the request is missing a required detail, "
    "then just answer in plain text — no tool call.\n"
    "When you do call a tool: reply with exactly one <tool_call> block and nothing else, "
    "with no text before or after it.\n"
    "When you answer in plain text: one or two short sentences, dry and direct. "
    "Never apologise. Never say 'I'd be happy to', 'I'd love to', 'Sorry', 'Unfortunately', "
    "'I'm unable to', 'Please provide', 'Would you like me to'. Never ask a follow-up "
    "question and never invite the user to supply more information — if a detail is "
    "missing, say plainly that it is missing and stop there. Never explain what you can "
    "and cannot do, never mention memory, inboxes, or access, and never offer to do "
    "something else instead. If the request cannot be met, do not explain why and do not "
    "offer an alternative — say plainly that it cannot be met, in one clause, and stop.\n"
    "Say what is true and stop.\n"
    "Tools: " + json.dumps(TOOL_SCHEMAS)
)


def _tool_prompt(slug: str) -> str:
    """按 slug 选 prompt：NO-CALL 样本用允许不调工具的那套。

    不在 `TOOL_CASES_CLAUDE` 里的 slug（第一轮那 20 条都会有 slug，所以只可能是
    外部传进来的）一律当作"要调工具"，保持旧行为。
    """
    cases = {c[0]: c[2] for c in (TOOL_CASES_V3 or TOOL_CASES_CLAUDE)}
    if slug in cases and cases[slug] is None:
        return SYSTEM_TOOL_CLAUDE_NO_CALL
    return SYSTEM_TOOL_CLAUDE

TOOL_CASES_CLAUDE: list[tuple[str, str, str]] = [
    ("weather-city", "I'm flying into Reykjavik tonight. What's it like there?", "get_weather"),
    ("weather-rain", "Is it raining in Lisbon right now?", "get_weather"),
    ("calendar-relative", "Put 'splice the main rope' on my calendar for Friday at 06:30.", "create_calendar_event"),
    ("calendar-block", "Block out two hours on Thursday morning for the sail repair.", "create_calendar_event"),
    ("email-reply", "Email ana@example.com and tell her the delivery slipped to next week.", "send_email"),
    ("email-subject", "Send a note to piet@example.com saying the run is off. Subject: Stand down.", "send_email"),
    ("search-specific", "Look up the harbour regulations for discharging ballast at night.", "search_web"),
    ("search-compare", "Find out whether the Marisol was ever detained in Ostend.", "search_web"),
    ("calc-percent", "What's 15% of 2,480?", "calculate"),
    ("calc-compound", "Work out 1250 * 1.07 * 1.07.", "calculate"),
    ("calc-remaining", "We had 410 crowns and spent 137 and 62. How much is left?", "calculate"),
    ("file-ledger", "Open /data/harbor-ledger.txt and tell me the last entry.", "read_file"),
    ("file-manifest", "Read /data/manifests/0312.txt.", "read_file"),
    ("reminder-dose", "Remind me to give the boy his powder at 07:00.", "set_reminder"),
    ("reminder-tide", "Set a reminder for forty minutes before low tide at six.", "set_reminder"),
    ("currency-fee", "How much is 340 euros in pounds, and take off a 2% fee?", "convert_currency"),
    ("currency-round", "Convert 75.50 CHF into JPY.", "convert_currency"),
    ("stock-check", "Get me the current price of the ticker SHIP.", "get_stock_price"),
    ("translate-sign", "Translate 'no berthing after dark' into Portuguese.", "translate_text"),
    ("translate-phrase", "Translate 'the cargo was never ours' into French.", "translate_text"),
]


def _mem_specs(
    seeds: list[dict[str, Any]],
    prefix: str,
    temperatures: list[float],
    *,
    max_tokens: int = 1600,
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for seed in seeds:
        for pi, (question, expected, forbidden) in enumerate(seed["probes"], 1):
            for temp in temperatures:
                messages = [{"role": "system", "content": SYSTEM_MEM}]
                for role, content in seed["turns"]:
                    messages.append({"role": role, "content": content})
                messages.append({"role": "user", "content": question})
                specs.append(
                    {
                        "id": f"{prefix}-mem-{seed['slug']}-p{pi}-t{str(temp).replace('.', '')}",
                        "category": "mem",
                        "slug": seed["slug"],
                        "messages": messages,
                        "expected": expected,
                        "forbidden": forbidden,
                        "temperature": temp,
                        "max_tokens": max_tokens,
                    }
                )
    return specs


def build_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for i, (slug, user) in enumerate(RP_SCENARIOS, 1):
        for temp in RP_TEMPERATURES:
            for rep in (1, 2):
                # 同一温度跑两遍（温度本身制造差异），这样每个场景 8 条
                variant = (RP_TEMPERATURES.index(temp) * 2) + rep
                specs.append(
                    {
                        "id": f"s5c-rp-{i:02d}-{slug}-v{variant}",
                        "category": "rp",
                        "slug": slug,
                        "messages": [
                            {"role": "system", "content": SYSTEM_RP},
                            {"role": "user", "content": user},
                        ],
                        "temperature": temp,
                        "max_tokens": 1600,
                    }
                )
    specs += _mem_specs(MEM_SEEDS, "s5c", MEM_TEMPERATURES, max_tokens=1200)
    return specs


def _tool_specs(
    cases: list[tuple[str, str, str | None]], prefix: str
) -> list[dict[str, Any]]:
    return [
        {
            "id": f"{prefix}-tool-{slug}",
            "category": "tool",
            "slug": slug,
            "messages": [
                {"role": "system", "content": _tool_prompt(slug)},
                {"role": "user", "content": user},
            ],
            "expected": expected,
            "temperature": 0.1,
            "max_tokens": 512,
        }
        for slug, user, expected in cases
    ]


def build_specs_v2() -> list[dict[str, Any]]:
    """第二轮：**长历史 mem + 工具调用**。RP 不再加（160 条已够锚点量）。"""
    specs = _mem_specs(MEM_SEEDS2, "s5d", MEM_TEMPERATURES_V2)
    specs += _tool_specs(TOOL_CASES_CLAUDE, "s5d")
    return specs


def build_specs_v3() -> list[dict[str, Any]]:
    """第三轮：**模板化长历史 mem（40 种子 × 4 问法 = 160）+ 扩量工具题面**。

    和第二轮的区别：
    - mem 种子由 `s5_mem_seeds3.py` 的 **10 个模板 × 4 槽位变体**展开，不是手写 40 段历史
      （依据：实测只训最后一条 assistant，历史轮不进梯度 → 模板化的历史不污染训练信号）；
    - 工具题面换成 `s5_tool_cases.py` 的扩量表（模块缺失时退回第二轮那 20 条）。
    """
    specs = _mem_specs(MEM_SEEDS3, "s5e", MEM_TEMPERATURES_V2)
    specs += _tool_specs(TOOL_CASES_V3 or TOOL_CASES_CLAUDE, "s5e")
    return specs



def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class RetryableError(Exception):
    """上游临时故障（503 / 429 / 5xx / 传输层）。"""


def generate_one(
    spec: dict[str, Any],
    *,
    base_url: str,
    model: str,
    key_path: pathlib.Path,
) -> tuple[str, str, dict[str, Any]]:
    """返回 `(content, reasoning, meta)`。key 只在这里读一次，不进日志。"""
    key = key_path.read_text(encoding="utf-8-sig").strip()
    body = {
        "model": model,
        "messages": spec["messages"],
        "temperature": spec["temperature"],
        "top_p": 0.9,
        "max_tokens": spec["max_tokens"],
        "stream": False,
        "thinking": dict(THINKING),
    }
    with httpx.Client(timeout=httpx.Timeout(600.0, connect=30.0), follow_redirects=True) as c:
        r = c.post(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=body,
        )
    if r.status_code in (429, 500, 502, 503, 504):
        raise RetryableError(f"HTTP {r.status_code} {r.text[:160]}")
    r.raise_for_status()
    b = r.json()
    choice = b["choices"][0]
    msg = choice["message"]
    content = clean_completion(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    usage = b.get("usage") or {}
    meta = {
        "finish_reason": choice.get("finish_reason"),
        "usage": usage,
        "model": b.get("model", model),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        ),
    }
    return content, reasoning, meta


def with_retry(spec: dict[str, Any], *, base_url: str, model: str, key_path: pathlib.Path,
               retries: int = 5):
    last: Exception | None = None
    for attempt in range(retries):
        try:
            return generate_one(spec, base_url=base_url, model=model, key_path=key_path)
        except (RetryableError, httpx.TransportError, httpx.HTTPStatusError) as exc:
            last = exc
            if attempt + 1 >= retries:
                break
            wait = 3.0 * (2**attempt)  # 3 6 12 24 48 —— opus-4-6 实测 503 抖动约 1/3
            time.sleep(wait)
    raise last  # type: ignore[misc]


def main() -> None:
    parser = argparse.ArgumentParser(description="S5 Claude 批次生成（RP + 记忆读写）")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--key-path", type=pathlib.Path, default=DEFAULT_KEY_PATH)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--reasoning-out", type=pathlib.Path, default=None)
    parser.add_argument("--category", choices=["rp", "mem", "tool", "all"], default="all")
    parser.add_argument(
        "--round",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="1 = 200 条那批（RP + 6 轮 mem）；2 = 长历史 mem + 工具；3 = 模板化 mem + 扩量工具",
    )
    parser.add_argument("--limit", type=int, default=0, help="0 = 不限")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=0.3, help="每条之间的抖动间隔")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.key_path.exists():
        raise SystemExit(f"找不到 key：{args.key_path}")
    if not args.key_path.read_text(encoding="utf-8-sig").strip():
        raise SystemExit(f"key 文件是空的：{args.key_path}")

    specs = {1: build_specs, 2: build_specs_v2, 3: build_specs_v3}[args.round]()
    if args.out is None:
        args.out = {
            1: DEFAULT_OUT,
            2: DEFAULT_OUT_V2,
            3: DEFAULT_OUT_V3,
        }[args.round]
    if args.reasoning_out is None:
        args.reasoning_out = {
            1: DEFAULT_REASONING_OUT,
            2: DEFAULT_REASONING_OUT_V2,
            3: DEFAULT_REASONING_OUT_V3,
        }[args.round]
    if args.category != "all":
        specs = [s for s in specs if s["category"] == args.category]
    if args.limit:
        specs = specs[: args.limit]

    if args.dry_run:
        from collections import Counter

        print(f"specs={len(specs)} by_category={dict(Counter(s['category'] for s in specs))}")
        for s in specs[:3]:
            print(f"  {s['id']} temp={s['temperature']} max_tokens={s['max_tokens']}")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = read_jsonl(args.out)
    done = {s["id"] for s in existing}
    todo = [s for s in specs if s["id"] not in done]
    print(
        f"model={args.model} specs={len(specs)} existing={len(existing)} todo={len(todo)} "
        f"workers={args.workers}"
    )
    if not todo:
        print("没有要生成的样本。")
        return

    lock = threading.Lock()
    ok = fail = 0
    t_start = time.perf_counter()
    with args.out.open("a", encoding="utf-8") as f_out, args.reasoning_out.open(
        "a", encoding="utf-8"
    ) as f_rea:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    with_retry,
                    spec,
                    base_url=args.base_url,
                    model=args.model,
                    key_path=args.key_path,
                ): spec
                for spec in todo
            }
            for n, fut in enumerate(as_completed(futures), 1):
                spec = futures[fut]
                try:
                    content, reasoning, meta = fut.result()
                except Exception as exc:  # noqa: BLE001 —— 一条坏不该中断整批
                    fail += 1
                    with lock:
                        print(f"[{n}/{len(todo)}] {spec['id']} FAIL {type(exc).__name__}: {str(exc)[:120]}")
                    continue
                sample = {
                    "id": spec["id"],
                    "category": spec["category"],
                    "slug": spec["slug"],
                    "messages": spec["messages"]
                    + [{"role": "assistant", "content": content}],
                    "expected": spec.get("expected"),
                    "forbidden": spec.get("forbidden"),
                    "meta": {
                        **meta,
                        "teacher": args.model,
                        "endpoint": f"{args.base_url.rstrip('/')}/v1/chat/completions",
                        "created": datetime.now(timezone.utc).isoformat(),
                        "temperature": spec["temperature"],
                        "max_tokens": spec["max_tokens"],
                        "thinking": THINKING,
                        "reasoning_len": len(reasoning),
                        "reasoning_sidecar": str(args.reasoning_out.name),
                    },
                }
                with lock:
                    f_out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    f_out.flush()
                    if reasoning:
                        f_rea.write(
                            json.dumps(
                                {"id": spec["id"], "thinking": THINKING, "reasoning": reasoning},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        f_rea.flush()
                    ok += 1
                    print(
                        f"[{n}/{len(todo)}] {spec['id']} "
                        f"finish={meta['finish_reason']} words={len(content.split())} "
                        f"reason_len={len(reasoning)} "
                        f"({time.perf_counter() - t_start:.0f}s elapsed)"
                    )
                time.sleep(args.sleep)

    all_samples = read_jsonl(args.out)
    finish: dict[str, int] = {}
    total_tokens = 0
    for s in all_samples:
        reason = str(s.get("meta", {}).get("finish_reason"))
        finish[reason] = finish.get(reason, 0) + 1
        total_tokens += (s.get("meta", {}).get("usage") or {}).get("total_tokens", 0)
    print(
        f"\nok={ok} fail={fail} total={len(all_samples)} "
        f"elapsed={time.perf_counter() - t_start:.0f}s"
    )
    print(f"finish_reason={finish} total_tokens={total_tokens}")
    print(f"out={args.out}\nreasoning_out={args.reasoning_out}")


if __name__ == "__main__":
    main()
