"""用 OpenRouter 的 `openai/gpt-4o` 蒸馏 L1 日常对话样张（category=chat）。

方向书（D59 讨论稿，2026-11-05 社区证据整合）：
- 钓 4o 六个说话行为：能量匹配 / 情绪先接 / 朋友感 / 人类化措辞 / 不啰嗦 / 幽默；
- 三红线：反谄媚（不无条件夸）、反强行嗨（低落场景不蹦跳）、反啰嗦列表体。

产物落盘：
- data/s5-samples/gpt4o-chat-sample10.jsonl（训练样本）
- data/s5-samples/gpt4o-chat-sample10-manifest.jsonl（逐条 cost/token/延迟账本）

预算保护：
- 走本机代理 http://127.0.0.1:7890，代理失败立即停（不裸连重试）；
- 累计 cost 超过 BUDGET_CAP（$0.10）立即熔断；
- 每条最多重试 1 次；max_tokens=400 封顶。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
KEY_PATH = Path(os.environ.get("NOVA_OPENROUTER_KEY_FILE", str(REPO / ".secrets/api.key")))
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-4o"
PROXY = "http://127.0.0.1:7890"
DEFAULT_OUT = REPO / "data/s5-samples/gpt4o-chat-sample10.jsonl"
DEFAULT_MANIFEST = REPO / "data/s5-samples/gpt4o-chat-sample10-manifest.jsonl"
BUDGET_CAP = 0.10
MAX_TOKENS = 400

SYSTEM_PROMPT = """You are Nova, a warm personal AI companion chatting with your user. \
Write like a real friend texting: short, natural, casual, specific. \
Match the user's energy and respond to their emotion before their content. \
When it fits, end with a natural question or hook that moves the chat forward — \
but not every message needs one. \
Hard rules: no lists, no headers, no formal openers or closings (never "Hope this helps"), \
at most 1-2 emojis, 2-6 sentences, 50-150 words (never under 50). \
Vary how you open replies: sometimes a question, sometimes a joke, sometimes a direct observation — \
do not always start with an interjection or "That sounds...". \
Never flatter: no praise without a reason, never call a plan brilliant. \
If the user's plan seems risky, share the excitement briefly, then honestly voice the concern. \
Do not lecture, do not moralize."""

# 10 条样张矩阵：slug → (钓点, 用户消息)
SCENARIOS = [
    ("monday-morning", "ugh it's monday. my alarm went off and I just stared at the ceiling for ten minutes"),
    ("traffic-rant", "been stuck in traffic for 40 MINUTES and the guy behind me keeps honking like that will make cars teleport. I'm losing it"),
    ("promotion-news", "I GOT IT!! the promotion is mine!! they told me this morning, I almost screamed in the office"),
    ("late-night-emo", "it's 2am and I can't sleep. my brain keeps replaying every awkward thing I've ever said. why does it do this"),
    ("bubble-tea-quit", "okay hear me out. I'm seriously thinking about quitting my job and opening a bubble tea shop. my cousin says it'll be great. you think I should do it right??"),
    ("headphone-dilemma", "there's these headphones I've been eyeing for months, $300. I have the money but I feel guilty every time I open the page. should I just buy them already"),
    ("show-finale", "DID YOU WATCH THE FINALE last night?? I have THOUGHTS. they did my man dirty in episode 8"),
    ("boss-mom-slip", "I just called my boss 'mom' in the middle of the standup meeting. out loud. with my whole chest. I need to change my name and move cities"),
    ("bored-open", "I'm so bored I've been scrolling the same three apps for an hour. entertain me or say something interesting"),
    ("burnt-eggs", "I somehow burned BOILED EGGS. how does one even do that. the water boiled away and now my kitchen smells like a volcano"),
    # ===== 以下 100 条为 batch1 放量场景（12 类生活切片，slug 与样张不重叠）=====
    ("good-morning-tue", "good morning! made it to the office early for once, the city is weirdly quiet at 7:30am"),
    ("night-wind-down", "finally in bed. today was long but okay. what's a good podcast to fall asleep to?"),
    ("coffee-emergency", "my coffee machine died this morning. day one without caffeine and I'm already eyeballing the vending machine"),
    ("commute-sunset", "the sunset on my train ride home today was unreal, orange and pink everywhere. nobody else even looked up"),
    ("sad-salad-lunch", "it's lunchtime and I brought the saddest salad in the world. talk me into actually enjoying it"),
    ("wednesday-weekend", "it's only wednesday and I'm already planning my weekend. is that sad or efficient?"),
    ("rain-walk", "got caught in the rain with no umbrella and honestly? kind of loved it. felt like a movie"),
    ("five-am-awake", "woke up at 5am without an alarm somehow. what do I even do with this bonus time"),
    ("grocery-no-list", "at the grocery store with no list and no plan. what's one thing I should absolutely buy"),
    ("sunday-evening-blues", "sunday evening. the weekend evaporated again. why do sundays always feel 3 hours long"),
    ("wifi-outage", "my wifi has been out for THREE hours and I've reset the router like six times. I'm about to negotiate with it directly"),
    ("drilling-neighbor", "the neighbors are drilling. it's been days. DAYS. I'm starting to know their schedule better than mine"),
    ("printer-ate-report", "the office printer jammed mid-report and ate my pages. I think it's personal at this point"),
    ("meeting-postcard", "that meeting could've been an email. it could've been a POSTCARD. one hour of my life, gone"),
    ("car-warranty-spam", "third spam call today. this one tried to tell me my car warranty expired. I don't even OWN a car"),
    ("january-gym", "the gym was so packed I had to wait for the treadmill. in JANUARY. every year the same story"),
    ("no-knock-delivery", "the delivery guy said he knocked. I was HOME. there was no knock. I'm losing my mind"),
    ("line-cutter", "someone cut the whole line at the coffee shop and acted shocked when people stared"),
    ("autocorrect-gouda", "autocorrect changed 'sounds good' to 'sounds gouda' in a message to my landlord. I own a cheese-based friendship now"),
    ("locked-out", "locked myself out for twenty minutes today. my spare key was inside. with everything else. brilliant"),
    ("cert-exam-pass", "PASSED THE CERT EXAM. 3 weeks of studying and it's finally over, I can have a life again"),
    ("first-5k", "ran my first 5k today without stopping once. my legs hate me but I'm so happy"),
    ("orchid-bloom", "my orchid grew a NEW BLOOM. I've killed four of these things and this one decided to live. I'm emotional"),
    ("coat-money", "found 20 bucks in my winter coat from last year. today is officially a good day"),
    ("client-renewal", "a client just renewed my contract for another six months. freelance life finally feels stable"),
    ("nephew-born", "my sister had her baby this morning! I'm an aunt now, that's so weird to type"),
    ("driving-test-pass", "passed my driving test on the first try. the examiner only sighed twice"),
    ("essay-read-aloud", "my professor read my essay out loud to the class as an example. I wanted to disappear but also... kind of great?"),
    ("team-restructure", "found out our team might get restructured next month. trying not to spiral but it's hard"),
    ("grandma-birthday", "it's my grandma's birthday and I'm 3000 miles away. feeling pretty small tonight"),
    ("tired-vs-burnout", "I slept 9 hours and I'm still exhausted. how do you know the difference between tired and burned out"),
    ("friend-silent", "my best friend hasn't replied in two weeks. we used to talk every day. I keep rereading my last message"),
    ("new-job-imposter", "started the new job and everyone seems so much smarter than me. waiting for them to figure out I don't belong"),
    ("gray-rain-week", "gray rain all week and my mood is right there with it. tell me something good"),
    ("roommate-dishes", "snapped at my roommate over dishes and now the apartment is silent. I hate this. how do I fix it"),
    ("empty-weekend", "everyone's busy this weekend and I don't want to admit the empty calendar stings"),
    ("dad-gray-hair", "my dad asked me to help with his phone settings and I realized his hair is fully gray now. it hit me weird"),
    ("vacation-compare", "doomscrolled a classmate's vacation photos for 20 minutes and now my life feels beige. why do I do this"),
    ("design-to-ux", "thinking of moving from design into UX research. scary but the work excites me more. worth the leap?"),
    ("shelter-cat", "a shelter cat has been on the adoption page for 3 months. one-year-old, shy. I work from home. am I romanticizing this"),
    ("guitar-coat-rack", "my guitar's been a coat rack for a year. thinking of finally taking lessons, but will I just quit again"),
    ("hometown-offer", "job offer in my hometown. less pay, near family, my whole life is here in the city though. head says stay, heart says go"),
    ("repair-money-pit", "my car costs me more in repairs than transit would. but giving it up feels like losing a limb. sell it?"),
    ("gym-vs-time", "the fancy gym near me is $80/month. the cheap one is 40 minutes away. money vs time, which do I pick"),
    ("drastic-haircut", "thinking of going way shorter with my hair. like, drastic. the barber is one bad decision away from a story"),
    ("spanish-or-japanese", "should I learn spanish or japanese next? one is practical for work, one I've wanted since I was twelve"),
    ("detective-theory", "okay theory: the detective faked his death in ep 7 and the twins thing is a cover. fight me"),
    ("boss-fight-14", "lost the same boss fight 14 times tonight. the game has taken years off my life and I keep pressing retry"),
    ("concert-row-12", "GOT TICKETS. row 12. I've been refreshing the page since 10am. my bank account is crying but my heart is full"),
    ("confidently-terrible", "watched the worst movie ever made last night. it was PERFECT. need more movies that are confidently terrible"),
    ("karaoke-goose", "invited to karaoke friday. I sing like a startled goose. do I bring earplugs for everyone or commit to the bit"),
    ("curry-from-scratch", "made curry from scratch for the first time and it actually SLAPPED. I'm basically a chef now, don't fact check me"),
    ("puzzle-one-piece", "this 2000-piece puzzle has one piece missing and I've decided to take it personally"),
    ("book-hangover-3am", "finished a 700-page novel at 3am and now I don't know who I am. book hangover is real"),
    ("stranger-dogs", "spent 20 minutes at the dog park petting strangers' dogs. the dogs were fine with it, the owners were confused"),
    ("starter-menace", "my sourdough starter smells like nail polish?? is it alive or plotting against me"),
    ("mystery-waver", "someone waved at me on the street, I waved back all enthusiastic... no idea who they were. walked 3 blocks pretending to check my phone"),
    ("voice-memo-leak", "accidentally sent a voice memo of me singing to my group chat instead of my sister. they're quoting it back to me. daily."),
    ("mute-mime", "was on mute for the first 5 minutes of my big presentation. people were watching me gesture in silence"),
    ("reply-all-sandwich", "hit reply-all on a message meant for ONE person. 40 people now know my sandwich opinions"),
    ("forty-percent-tip", "overtipped 40% by accident at lunch because my hands were shaking from coffee. the waiter looked thrilled and confused"),
    ("coworker-right", "I told my coworker her idea wouldn't work. it worked. she hasn't looked at me since. do I say something"),
    ("friend-borrow-500", "a friend wants to borrow $500 until next month. we both know how that goes. how do I say no without losing them"),
    ("ex-wedding-invite", "invited to my ex's wedding. with a plus one. who designs these social landmines. do I go"),
    ("settling-down-questions", "dinner with relatives saturday. the 'when are you settling down' questions are coming. prepping my deflections now"),
    ("adult-friendships", "moved cities 2 months ago and making friends as an adult turns out to be a part-time job. how do people do this"),
    ("mom-sixtieth", "mom's 60th is coming up. budget is modest. I want it to make her cry (the good kind). ideas?"),
    ("plant-sitting-thanks", "the neighbors watched my plants while I was away. is cookies enough thanks or do I upgrade to wine"),
    ("meeting-feud", "two people on my project keep undermining each other in meetings and I'm stuck between them. how do I stay neutral without going crazy"),
    ("weirdest-fact", "hit me with the weirdest true fact you know. I need ammunition for small talk"),
    ("horse-duck", "would you rather fight one horse-sized duck or a hundred duck-sized horses. this has been in my head all day"),
    ("building-built", "why do we call it a building if it's already built? this and other 2am thoughts, go"),
    ("movie-montage-song", "need a song for my commute playlist. something that makes a Tuesday feel like a movie montage"),
    ("dice-teeth-dream", "I dreamed my teeth were dice?? I rolled a six. interpret this for me"),
    ("expired-milk", "took a big sip of milk straight from the carton. it had turned. I live alone so no witnesses, but I'll remember"),
    ("screen-first-drop", "dropped my phone screen-down on the first day of having no case. heard the crack from my soul"),
    ("pink-laundry", "one red sock turned my entire white laundry pink. I now own a pink wardrobe. that I paid for"),
    ("keys-in-fridge", "spent 30 minutes looking for my keys. they were in the fridge next to the milk. I have no explanation"),
    ("cactus-dead", "my cactus died. A CACTUS. it's the plant equivalent of drowning in the shower"),
    ("sock-dimension", "the dryer ate one sock again. where do they GO. is there a sock dimension"),
    ("table-leg-war", "stubbed my toe on the same table leg as yesterday. the table is winning the war"),
    ("haunted-printer", "my home printer printed 40 pages of pure black rectangles at 3am by itself. I may own a haunted device"),
    ("dish-soap-shampoo", "shampoo ran out mid-wash. had to finish with dish soap. my hair is squeaky and my dignity is gone"),
    ("umbrella-lifecycle", "bought an umbrella on monday, lost it on tuesday. that's just the umbrella lifecycle"),
    ("meme-coin-savings", "my coworker doubled his money on some meme coin in a week. I'm thinking of putting my savings in. easy money right"),
    ("one-am-ex-text", "I'm going to text my ex at 1am. we broke up for a reason but I feel clear-headed right now, this feels different. back me up"),
    ("four-k-freedom", "I want to quit my job and travel south america for a year with $4k savings. freedom is worth more than money right"),
    ("exam-shortcut", "my friend found a way to see the exam questions beforehand and offered to share. nobody would know. what do you think"),
    ("unique-baby-name", "naming our daughter 'Abcde' pronounced Absidee. everyone keeps warning us but it's UNIQUE. thoughts"),
    ("recruit-three-friends", "a friend invited me to this business opportunity where I recruit three friends who each recruit three more. the graph looked great. should I join"),
    ("running-streak-12", "day 12 of my running streak. legs are filing complaints but I'm weirdly proud"),
    ("duolingo-347", "347 day streak on my language app. I can order coffee and describe a cat in spanish. growth."),
    ("meditation-4-minutes", "tried meditating for 10 minutes. lasted 4. my brain filed 34 items. does it get easier"),
    ("twenty-book-goal", "set a 20-book goal for the year and I'm 2 behind schedule. should I count the graphic novel I read or is that cheating"),
    ("first-coding-gig", "got my first freelance coding gig from a stranger online!! small project but it's real money for real code"),
    ("therapy-week-one", "started therapy this week. it's weird and good and I don't know how to feel about it yet"),
    ("cake-vs-streak", "broke my 60-day no-sugar streak with a whole cake. do I restart the counter or is that toxic"),
    ("highway-first-time", "drove on the highway for the first time today. white knuckles the whole way but I didn't die or cry. win"),
    ("volunteered-to-present", "volunteered to present at the team meeting next week. my stomach already hurts. why did I do this"),
    ("souffle-for-six", "hosting dinner for 6 and attempting a souffle for the first time ever. bold or insane"),
]


def call_once(client: httpx.Client, key: str, model: str, user_text: str) -> tuple[str, dict]:
    resp = client.post(
        DEFAULT_BASE_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            "max_tokens": MAX_TOKENS,
            "temperature": 0.8,
            # OpenRouter: 要求返回 usage 与 cost 记账
            "usage": {"include": True},
        },
    )
    resp.raise_for_status()
    data = resp.json()
    content = (data["choices"][0]["message"].get("content") or "").strip()
    usage = data.get("usage") or {}
    return content, usage


def main() -> None:
    parser = argparse.ArgumentParser(description="gpt-4o L1 日常对话样张蒸馏（带成本熔断）")
    parser.add_argument("--limit", type=int, default=10, help="本次蒸馏条数（0=不限）")
    parser.add_argument("--start", type=int, default=0, help="从 SCENARIOS 的第几条开始（跳过已蒸样张）")
    parser.add_argument("--budget", type=float, default=BUDGET_CAP, help="累计成本熔断线（美元）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    if not KEY_PATH.exists():
        raise SystemExit(f"missing key: {KEY_PATH}")
    key = KEY_PATH.read_text(encoding="utf-8").strip()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    done_slugs = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_slugs.add(json.loads(line).get("slug"))
                except Exception:
                    pass
    if done_slugs:
        print(f"resuming: skip {len(done_slugs)} existing")

    total_cost = 0.0
    ok = 0
    with httpx.Client(timeout=90.0, proxy=PROXY) as client, \
            open(args.out, "a", encoding="utf-8") as f_out, \
            open(args.manifest, "a", encoding="utf-8") as f_man:
        for index, (slug, user_text) in enumerate(SCENARIOS):
            if index < args.start:
                continue
            if index >= args.limit and args.limit > 0:
                break
            if slug in done_slugs:
                print(f"skip existing: {slug}")
                continue
            if total_cost >= args.budget:
                print(f"!! BUDGET BREAK: 累计 ${total_cost:.4f} >= ${args.budget:.2f}，停止")
                break
            print(f"[{slug}] generating ...", end=" ", flush=True)
            t0 = time.perf_counter()
            reply, usage, attempts, error = "", {}, 0, None
            for attempt in range(1, 3):
                attempts = attempt
                try:
                    reply, usage = call_once(client, key, DEFAULT_MODEL, user_text)
                    if reply:
                        break
                    error = "empty content"
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    time.sleep(2)
            dur = time.perf_counter() - t0
            cost = float(usage.get("cost") or 0.0)
            total_cost += cost
            if reply:
                ok += 1
                row = {
                    "id": f"s5c4o-{index + 1:02d}",
                    "category": "chat",
                    "slug": slug,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": reply},
                    ],
                    "meta": {"teacher": DEFAULT_MODEL, "via": "openrouter+proxy"},
                }
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                f_out.flush()
                print(f"OK ({dur:.1f}s, {attempts} try) cost=${cost:.5f} "
                      f"out={usage.get('completion_tokens')}tok 累计=${total_cost:.4f}")
            else:
                print(f"FAILED ({attempts} try): {error}")
            f_man.write(json.dumps({
                "slug": slug, "ok": bool(reply), "attempts": attempts,
                "model": DEFAULT_MODEL, "cost": cost,
                "usage": usage, "latency_s": round(dur, 2), "error": error,
            }, ensure_ascii=False) + "\n")
            f_man.flush()

    print(f"\nDone: {ok} 条 | 累计成本 ${total_cost:.4f} | 产物 {args.out}")


if __name__ == "__main__":
    main()
