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

from s5_gen_samples import clean_completion  # noqa: E402

DEFAULT_BASE_URL = "http://<private-relay-host>"
DEFAULT_MODEL = "claude-opus-4-6-thinking"
DEFAULT_KEY_PATH = REPO / ".secrets/<local-secret-key>"
DEFAULT_OUT = REPO / "data/s5-samples/batch200-claude-raw.jsonl"
DEFAULT_REASONING_OUT = REPO / "data/s5-samples/batch200-claude-reasoning.jsonl"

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
    "When a detail is not relevant, leave it alone."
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
    for seed in MEM_SEEDS:
        for pi, (question, expected, forbidden) in enumerate(seed["probes"], 1):
            for temp in MEM_TEMPERATURES:
                messages = [{"role": "system", "content": SYSTEM_MEM}]
                for role, content in seed["turns"]:
                    messages.append({"role": role, "content": content})
                messages.append({"role": "user", "content": question})
                specs.append(
                    {
                        "id": f"s5c-mem-{seed['slug']}-p{pi}-t{str(temp).replace('.', '')}",
                        "category": "mem",
                        "slug": seed["slug"],
                        "messages": messages,
                        "expected": expected,
                        "forbidden": forbidden,
                        "temperature": temp,
                        "max_tokens": 1200,
                    }
                )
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
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--reasoning-out", type=pathlib.Path, default=DEFAULT_REASONING_OUT)
    parser.add_argument("--category", choices=["rp", "mem", "all"], default="all")
    parser.add_argument("--limit", type=int, default=0, help="0 = 不限")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=0.3, help="每条之间的抖动间隔")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.key_path.exists():
        raise SystemExit(f"找不到 key：{args.key_path}")
    if not args.key_path.read_text(encoding="utf-8-sig").strip():
        raise SystemExit(f"key 文件是空的：{args.key_path}")

    specs = build_specs()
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
