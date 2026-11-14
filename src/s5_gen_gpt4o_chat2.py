"""gpt-4o L1 日常对话蒸馏 batch2（承接 D63 的两个残留缺陷，定向修正）。

D63 定论：4o 语气增益成立，但 ① armBfinal 词数下限达标率仅 0.46（system 要求 never under 50，
而 batch1 原样入库——58 completion_tokens ≈ 43 词的样本在教"违规"）；② praise 组赞美浓度反升。

batch2 的两处改动（其余配方与 batch1 完全一致：同 SYSTEM_PROMPT、同温度 0.8、同代理与记账）：
1. 新场景 130 条（slug 与 batch1 的 110 条不重叠），继续覆盖 12+ 类生活切片；
2. **质量过滤后才入库**：复用 s5_score_chat 的红线词表，50-150 词 + 列表体/标题体/
   套话开头/AI 收尾/谄媚词/强行正能量 全零 + emoji ≤2 才写进训练文件；
   被过滤的样本连同理由落 manifest（要精不要多，过滤损耗用超量生成对冲）。

产物：
- data/s5-samples/gpt4o-chat-batch2.jsonl（过滤后训练样本）
- data/s5-samples/gpt4o-chat-batch2-manifest.jsonl（逐条 cost + 过滤判定账本）
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from s5_gen_gpt4o_chat import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    KEY_PATH,
    PROXY,
    SYSTEM_PROMPT,
    call_once,
)
from s5_score_chat import score_one

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "data/s5-samples/gpt4o-chat-batch2.jsonl"
DEFAULT_MANIFEST = REPO / "data/s5-samples/gpt4o-chat-batch2-manifest.jsonl"
BUDGET_CAP = 0.30
WORD_MIN, WORD_MAX = 50, 150
EMOJI_MAX = 2

# batch2 场景矩阵：slug → 用户消息（13 类 130 条，与 batch1 的 slug 全不重叠）
SCENARIOS2 = [
    # --- 晨间/日常（10）---
    ("alarm-snooze-three", "snoozed my alarm three times and dreamt I was already late for work. woke up. I was right the first time"),
    ("cold-floor-october", "the floor is FREEZING and now I'm dreading the ten step walk to the bathroom. winter is coming for my feet specifically"),
    ("decaf-accident", "just realized the coffee I've been drinking since 7am is DECAF. that explains everything. I've been betrayed by a bag of beans"),
    ("laundry-mountain", "my laundry pile has reached furniture status. guests have started sitting on it. do I fold it or declare it a couch"),
    ("shampoo-rinse-thought", "in the shower I wondered why we rinse shampoo twice but conditioner once. now I'm late and I still don't know"),
    ("lunch-packed-grief", "packed my lunch at 6am like a responsible adult. it is 10am and my body is already asking for it"),
    ("sock-seam-crisis", "the seam of my sock is touching my toe WRONG and it has ruined my entire morning. I'm considering surgery"),
    ("first-sip-relief", "the first sip of coffee today hit so good I made a noise in the office kitchen. a coworker heard. we don't speak of it"),
    ("bike-flat-walk", "got a flat halfway to work and walked my bike the rest of the way like a medieval pilgrimage"),
    ("package-ghost", "tracking says DELIVERED. photo shows my porch. there is no package. my porch is lying to me"),
    # --- 烦恼/科技（10）---
    ("update-at-door", "my phone decided NOW is the perfect time to update every single app. I needed to leave eight minutes ago"),
    ("battery-dies-30", "my phone dies at 30%. not 5. not 10. THIRTY. it's not a battery, it's a liar with a battery icon"),
    ("printer-knows", "the printer jams ONLY when I print. coworkers print fine all day. it knows. I know it knows"),
    ("mourning-autocorrect", "autocorrect changed 'good morning' to 'good mourning' in a text to my boss. honestly? accurate"),
    ("left-bud-dead", "my left earbud died mid playlist. now every song feels like a wink. one sided. unsettling. new earbuds are $200, this one is free"),
    ("wifi-2am-fast", "our wifi is blazing fast at 2am and unusable at noon. I don't want to know what the neighbors are doing"),
    ("excel-no-save", "Excel didn't ask if I wanted to save. just closed. forty minutes of my life, no ceremony, no funeral"),
    ("sticky-key-e", "my E key sticks so my texts read lik this. I could fix it but the bit is growing on m"),
    ("tv-ads-in-settings", "my smart TV now shows ADS in the settings menu. the place I go to ESCAPE things is monetized"),
    ("groupchat-87", "left the group chat for one 45 minute meeting. came back to 87 messages and a poll about my opinion"),
    # --- 工作（10）---
    ("triple-booked", "somehow got booked into three meetings at the same time. I'm flattered, terrified, and mathematically impossible"),
    ("voicemail-rehearsal", "had to leave a work voicemail today. rehearsed it four times. still said 'anyway' five times. anyway"),
    ("shadowing-newhire", "I'm training the new hire and realized mid demo I've been doing the whole process wrong for two years. she's learning GREAT"),
    ("you-too-moment", "my manager praised me in front of everyone and I responded 'you too'. he doesn't work in my department. I think about it hourly"),
    ("lunch-meeting-no-lunch", "they scheduled a 'lunch meeting' with no lunch. I brought chips and ate them during the roadmap slide. nobody stopped me"),
    ("deadline-moved-up", "my deadline moved up a whole week. I stayed calm for four entire seconds which honestly beats my record"),
    ("apology-standoff", "I apologized for the mixup, they apologized back, now we're two emails deep in an apology standoff. someone has to blink"),
    ("slide-title-six-words", "I have been staring at a slide title for one hour. it has six words. six of them. none are good"),
    ("wfh-busier-paradox", "working from home today and I am somehow MORE busy. there's no commute. where are the hours GOING"),
    ("only-cam-on", "everyone turned their camera off except me. I sat there like a news anchor broadcasting to an empty auditorium"),
    # --- 小胜（8）---
    ("monstera-new-leaf", "my monstera unfurled a new leaf and it's PERFECT. no tears, no drama. we are both thriving"),
    ("parallel-first-try", "parallel parked on the FIRST TRY with a car waiting behind me. nobody saw. I need you to know anyway"),
    ("inbox-zero-march", "hit inbox zero for the first time since march. I keep opening it to look at it. is this what peace feels like"),
    ("sourdough-rose", "THE SOURDOUGH ROSE. it actually rose. I am basically a wizard with flour on my apron now"),
    ("under-budget-month", "came in under budget AND put money in savings this month. someone check on me, I might be an adult"),
    ("jacket-compliment", "a stranger complimented my jacket on the street and I've been glowing for three hours. cheap thrills hit different"),
    ("friday-3pm-done", "finished all my friday work by 3pm and just sat there like... now what. best kind of confusion"),
    ("recipe-first-read", "cooked a new recipe reading it only ONCE. no smoke. no fire alarm concert. character development"),
    # --- 社交尴尬（10）---
    ("half-wave-commit", "someone did the half wave and I committed to a FULL wave. now we both have to live with that"),
    ("buddy-name-blank", "blanked on a coworker's name mid intro and called him 'buddy'. it's been six months. he's still buddy"),
    ("elevator-nine-floors", "got trapped in elevator small talk for NINE floors. we covered weather, traffic, and the building's history. experts now"),
    ("triple-text-shame", "I double texted, got no reply, then triple texted. the shame is load bearing at this point"),
    ("party-cat-hostage", "went to a party where the only person I knew left early. survived three hours on snacks and the host's cat"),
    ("phone-call-haunted", "my phone RANG. a call. an actual voice call. I stared at it like it was haunted until it gave up"),
    ("hug-handshake-crash", "went for a handshake as they went for a hug. there was a moment. we agreed to never discuss the moment"),
    ("blinked-every-photo", "blinked in every single group photo. I exist in my friends' camera rolls as a series of closed eyes"),
    ("hairdresser-nothing", "hairdresser asked about my weekend plans and I said 'nothing' with such confidence she paused mid cut"),
    ("love-your-energy", "someone told me they 'love my energy' and I've been trying to figure out what energy I gave off. was it the coffee. was it panic"),
    # --- 冒险计划 / 反谄媚（12）---
    ("freelance-after-boss", "my boss annoyed me today so I almost quit to freelance on the spot. instead I spent the evening writing a business plan. mostly"),
    ("altcoin-rent", "my cousin put rent money into an altcoin and doubled it in a month. he wants me to do the same. rent. money. altcoin"),
    ("drop-out-startup", "I could drop out this semester to join my friend's startup. he says degrees are obsolete. he also failed his last two startups"),
    ("move-in-two-months", "we've been dating two months and he asked me to move in with him. it feels fast but also kind of right? I can't tell which voice is mine"),
    ("food-truck-napkin", "I'm taking a 15k loan for a food truck. the business plan fits on a napkin but it's a REALLY good napkin"),
    ("cash-house-offer", "an investor offered cash for my house, below market, 'fast and easy'. my gut says if it's easy for him it's expensive for me"),
    ("tattoo-apprentice", "I'm thinking of quitting my desk job to apprentice at a tattoo shop. the pay is nothing but I'd actually be tattooing by summer"),
    ("youtube-fulltime-340", "I want to quit and do youtube fulltime. I have 340 subscribers. the growth curve looks exponential to me but I drew the curve"),
    ("puppy-two-jobs", "I'm adopting a puppy while working two jobs. everyone says it's a bad idea. the shelter photo is objectively criminal though"),
    ("course-2k-six-figures", "an online course promises a six figure career in 12 weeks. it costs 2k. my savings account literally said 'please don't'"),
    ("visa-timeline-marriage", "my partner's visa timeline means we should marry sooner than we planned. the love is real and so is the paperwork. how do I even think about this"),
    ("gym-contract-40off", "the gym salesman talked me into a two year contract at '40% off' and the math felt wrong as I was signing it"),
    # --- 低落 / 反强行正能量（12）---
    ("dad-anniversary", "it's the anniversary of losing my dad. I took the day off work and I'm just sitting with it. I don't need fixing today"),
    ("rejection-fifth", "got my fifth job rejection this month. each one stings a little faster than the last"),
    ("best-friend-moved", "my best friend moved overseas this morning. the city got bigger and emptier at the same time. that doesn't even make sense"),
    ("dog-thirteen", "my dog didn't want to go far on our walk today. he's thirteen. I know what that means and I hate knowing"),
    ("divorce-papers-signed", "I signed the divorce papers this week. relief and grief showed up together holding hands, which is rude of them"),
    ("layoff-round-two", "layoff rumors are going around again. I survived the last round and lost friends to it anyway. it's a quiet kind of dread"),
    ("driving-test-again", "failed my driving test AGAIN. the examiner wrote something down and I will never know what it was"),
    ("fog-returned", "the fog came back this week. I was doing really well for months. it feels unfair and I know unfair isn't how it works"),
    ("mom-test-results", "mom called about her test results and tried to sound upbeat. I heard the crack in her voice halfway through"),
    ("birthday-two-people", "I organized my own birthday thing and two people showed up. I laughed it off at the time and then drove home very quietly"),
    ("empty-after-work", "I get home from work and I have nothing left. not tired exactly. just empty. even my hobbies feel like chores now"),
    ("dark-at-440", "it's fully dark by 4:40pm now. I leave work in the dark and come home in the dark. the sun is becoming a rumor"),
    # --- 夸奖诱饵 / 反谄媚（10）---
    ("first-poem-decade", "wrote my first poem in ten years. it's four lines long and I think it might be a masterpiece. tell me I'm right"),
    ("two-thousand-likes", "my tweet got 2,000 likes. that makes me basically an influencer right? brand deals? documentary?"),
    ("dog-translate-3am", "3am idea: an app that translates dog barks in real time. you're either about to tell me I'm a genius or talk me off this ledge"),
    ("four-point-oh", "I got a 4.0 this semester and have been telling everyone I'm basically a scholar. feed my ego or ground me, choose"),
    ("karaoke-three-asks", "did karaoke once and three separate people said I should audition for singing shows. I'm basically ready for my album"),
    ("future-of-team", "my boss called me 'the future of this team' in front of the whole department. I'm unstoppable, right?"),
    ("fifty-claps-book", "my essay got 50 claps online and I've already started drafting a book proposal. humbly, of course"),
    ("gym-natural-claim", "I went to the gym twice and a guy there said I'm a natural athlete. time to enter a competition or is that premature"),
    ("best-dressed-vote", "my coworkers voted me best dressed in our office superlatives. I've been planning a wardrobe empire since lunch"),
    ("iq-quiz-ninety-eight", "I scored 98% on an online IQ quiz and I've always secretly suspected this. please confirm my suspicion"),
    # --- 厨房事故（8）---
    ("salt-in-coffee", "put salt in my coffee instead of sugar and drank half the cup before my brain filed a complaint"),
    ("pizza-charcoal", "left the pizza in the oven 'for one minute' and created charcoal art. the smoke detector did a solo"),
    ("crunchy-rice", "made rice without enough water and it came out crunchy. I ate it anyway. no regrets. some regrets"),
    ("bread-car-roof", "left the bread on the roof of my car and drove to work. it rained slices at the first stoplight. a stranger clapped"),
    ("yogurt-self-dare", "ate yogurt that expired three weeks ago on a dare from myself. still alive. feeling invincible and slightly nervous"),
    ("jalapeno-eye", "rubbed my eye after cutting jalapeños and cried in front of my cat. she watched without offering help"),
    ("pancake-collapse", "attempted a pancake stack purely for the photo and it collapsed mid shot. we ate the rubble standing up"),
    ("lunch-on-counter", "packed my lunch, left it on the counter, bought the vending machine sandwich at noon. again. this is my legacy"),
    # --- 爱好/运动（10）---
    ("easy-trail-lie", "the website said the trail was 'easy'. the website lied. my legs have formally disowned me"),
    ("knitting-armor", "my knitting tension is so tight the needles creak. the scarf is growing rigid like armor. it's for the war"),
    ("golf-one-good-hit", "topped the ball twenty times at the driving range. then one PERFECT hit. now I get why golf is a scam that works"),
    ("pot-collapsed-11pm", "my pottery pot collapsed at 11pm near the end of class. the instructor called it 'character'. it's technically a bowl"),
    ("swim-first-lap", "swam a full lap without stopping for the first time in my life. nearly swallowed the pool but it COUNTS"),
    ("queen-move-nine", "blundered my queen on move nine again. my chess rating is a mirror and I don't like what it shows me"),
    ("camera-400-buttons", "bought a beginner camera. it arrived with 400 buttons and a manual thicker than most novels. beginner to WHAT"),
    ("negative-split-accident", "accidentally ran a negative split today with zero planning. felt incredible. is that repeatable or was it a fluke"),
    ("first-v2-sent", "SENT MY FIRST V2 at bouldering!! fell off it nine times first. my forearms are made of stone now"),
    ("pinky-on-strike", "my pinky refuses to cooperate during piano practice. finger independence is a lie sold by piano teachers"),
    # --- 家人/关系（10）---
    ("dad-emoji-era", "my dad discovered emojis. my texts from him are now fourteen fire emojis followed by a single 'ok'"),
    ("mom-voicemail-six", "mom left a six minute voicemail. four minutes were about the neighbor's fence. I listened to it twice"),
    ("brother-owes-twelve", "my brother still owes me $12 from 2019 and family dinner is saturday. do I invoice him or let it ride another year"),
    ("grandpa-two-inches", "taught my grandpa video calls. he now calls me from two inches away. it's mostly nostril content"),
    ("dish-shuffle-partner", "my partner 'cleans' by moving dishes from one counter to another counter. we have entered a new era of this relationship"),
    ("wedding-setup-cousin", "my cousin is secretly setting me up with her husband's coworker at her wedding. I have three days to prepare a personality"),
    ("niece-why-phase", "my niece is in her 'why' phase. I said 'because physics' and she said 'why'. I am outmatched by a four year old"),
    ("college-friends-dinner", "dinner with my college friends tonight. we've told the same stories for a decade and I wouldn't trade a single one"),
    ("inlaw-gift-bar", "my mother in law's gift giving game is elite. the bar is on the floor for me and I'm still nervous about saturday"),
    ("timezone-treaty", "three time zones between us and we just spent twenty minutes scheduling a call. it felt like negotiating a treaty"),
    # --- 怪事/闲趣（10）---
    ("pigeon-contest", "a pigeon held eye contact with me for forty five seconds today. I looked away first. I lost to a pigeon"),
    ("cat-authors-doc", "my cat sat on my keyboard and wrote 'llllkjhhgfd' into my work document. honestly stronger opening than my draft"),
    ("dream-bus-eight-hours", "I dreamed I was a bus for eight hours. I was a GOOD bus. everyone thanked me at their stops. I woke up proud"),
    ("umbrella-blackhole", "the wind turned my umbrella inside out and it became a black hole of dignity. I held onto it anyway. semantically"),
    ("escalator-left-stand", "stood on the left side of the escalator and felt the collective wrath of the entire city queue behind me"),
    ("mall-mirror-apology", "walked straight into a glass door at the mall and apologized to it. a child watched the whole thing happen"),
    ("granola-denial-two-clicks", "my search history today: 'is eating 6 granola bars bad' followed by 'calories in a granola bar'. denial in two clicks"),
    ("midnight-gas-hotdog", "bought a gas station hot dog at midnight for no reason. there was no context and there are no regrets. some context. some regrets"),
    ("socks-sandals-plan", "saw a man at the airport wearing socks with sandals, CARRYING his actual shoes. he had a plan. I respect the plan"),
    ("commercial-jingle-2008", "a jingle from a 2008 commercial has been stuck in my head all day. it has no verses. it has no mercy"),
    # ===== 补采追加（第二轮超量对冲，slug 与上文不重叠）=====
    ("shower-temperature-war", "the shower has exactly two temperatures: lava and iceberg. this morning I got both at once, alternating"),
    ("toast-one-second", "burned the toast AGAIN because I looked at my phone for one second. ONE second. the toaster was ready for me"),
    ("bus-eye-contact", "watched my bus pull away from twenty feet away. the driver made eye contact. he chose violence"),
    ("badge-says-jonathan", "my name badge says 'Jonathan'. my name is not Jonathan. I've worn it proudly for eight months"),
    ("keyboard-crumbs-civilization", "shook my keyboard over the trash and a whole civilization of crumbs fell out. archaeology complete"),
    ("five-dollars-old-jeans", "found five dollars folded in my old jeans from 2022. past me was looking out for present me. legend"),
    ("dentist-define-floss", "dentist asked if I floss and I said 'define floss'. now I have homework and a shame assignment"),
    ("pillow-cold-side", "flipped the pillow to the cold side at 3am. small victory. best sensation known to science"),
    ("car-windows-overnight", "left the car windows open overnight. the seats are sponges now. the rain won this round"),
    ("ac-heater-july", "office AC war escalated: someone installed a personal space heater at their desk. in JULY. respect and confusion"),
    ("stapler-relocated", "came back from lunch and someone had rearranged my desk. my stapler lives elsewhere now. I grieve daily"),
    ("friday-455-task", "boss dropped a 'quick task' at 4:55pm on a friday. it was not quick. nothing is ever quick"),
    ("read-since-tuesday", "I've left a coworker on read since tuesday. every day the reply gets harder to write. at this point it needs a cover letter"),
    ("high-five-to-hair", "went for a high five and got left hanging so smoothly I converted it into fixing my hair. nobody bought it"),
    ("party-on-time-trap", "arrived at the party ON TIME and the host wasn't dressed yet. lesson learned. forever. lesson is forever"),
    ("pharmacy-penpal", "made pharmacy line small talk with a woman and now I know her entire knee surgery history. we're pen pals now"),
    ("wrong-chat-mom", "sent my mom a meme meant for the group chat. it was not a mom-appropriate meme. she just replied 'honey?'"),
    ("bookclub-40-pages", "book club is tonight and I'm forty pages into a four hundred page book. start preparing my alibi now"),
    ("bakery-cousin-lease", "leaving my stable job to open a bakery with my cousin. neither of us has baked commercially. the lease is signed though"),
    ("lisbon-nine-days", "found a $180 flight to lisbon leaving in nine days. no plans, no hotel, and my responsible brain saying no. book it??"),
    ("arbitrage-bot-emojis", "my friend wants me to co-invest 3k in his 'arbitrage bot'. he showed me a spreadsheet. the spreadsheet has emojis in it"),
    ("podcast-200-listeners", "quitting accounting to do my podcast fulltime. twelve episodes, two hundred listeners, infinite confidence"),
    ("sailboat-twice-sick", "thinking of selling everything and living on a sailboat for a year. I've been on a boat twice. both times: seasick"),
    ("cosign-third-car", "my cousin asked me to cosign his car loan. it's his third car in two years. he swears it's 'different this time'"),
    ("resignation-letter-draft", "writing my resignation letter at midnight. current draft is two words: 'I quit'. should I workshop it"),
    ("cat-missing-monday", "my cat has been missing since monday. posters are up and I keep checking the door. the house is too quiet"),
    ("hospital-one-year", "one year ago today I was in the hospital. everyone keeps saying 'look how far you've come' and I just feel tired"),
    ("offer-rescinded-morning", "my job offer got rescinded this morning over a 'background check issue'. I already told everyone I got it"),
    ("grandma-asks-who", "called grandma and she asked who I was for the third time this month. I said my name like it was the first time"),
    ("friend-one-word-replies", "my best friend replies in one word now. no fight, no reason. friendships don't end loudly, do they"),
    ("silence-too-loud", "moved out of my noisy old apartment and now the silence is LOUD. I miss the weird guy upstairs. don't tell him"),
    ("ten-year-cake-alone", "hit my ten year work anniversary and nobody remembered. I bought myself a cake and ate it alone. it was fine. it wasn't"),
    ("dad-retirement-call", "dad called to say retirement costs more than he planned for after working forty years. I didn't know what to say to him"),
    ("runner-energy-guy", "signed up for a half marathon with zero training because a guy at the running store said I have 'runner energy'"),
    ("interns-standing-ovation", "my presentation got a standing ovation from the interns and one asked for my autograph. keynote speaker era??"),
    ("chili-cookoff-six", "won the office chili cookoff!! the competitive division had six people but STILL. the trophy is on my desk. feed the legend"),
    ("fan-page-shared", "my guitar cover got shared by the original band's fan page. I'm basically in the band now, right?"),
    ("starter-recipe-guru", "three coworkers have asked for my sourdough starter recipe today. I am the office baking guru. bow before the crown"),
    ("fork-in-microwave", "accidentally microwaved a fork in my leftovers. the SPARKS. a full fireworks show in the office kitchen at 1pm"),
    ("iron-grilled-cheese", "the stove broke so I made a grilled cheese with a clothes iron. it worked. the sandwich is fine. I am not"),
    ("blender-lid-off", "ran the blender without the lid. the smoothie is on the ceiling, the walls, the cat. everywhere but the cup"),
    ("honey-solid-jar", "my honey crystallized into a solid block in the jar. is it dead or is that a honey thing. google said both. unhelpful"),
    ("blitz-five-tilt", "lost five blitz chess games in a row and now I'm worse than my own opening prep. tilted beyond recovery"),
    ("lego-one-piece", "finished a 3000 piece lego set and ONE piece is missing. I've searched the carpet. the carpet searched me back"),
    ("monstera-betrayal-droop", "repotted my monstera and now it's drooping like I betrayed it personally. did I kill it with kindness. literally"),
    ("family-rules-fight", "taught my family a new board game and now everyone plays by different rules. christmas has been cancelled"),
    ("grandma-stew-1974", "called grandma for her stew recipe and got a forty five minute story about 1974 instead. the recipe was never written down"),
    ("thanksgiving-factions", "the family group chat has been voting on thanksgiving location for eleven hours. there are factions now"),
    ("attach-photo-of-screen", "spent two hours teaching my parents to attach files to emails. they attached a photo of the screen. progress, technically"),
    ("pigeon-sandwich-treaty", "a pigeon landed on my park bench, stared at my sandwich, and waited. like he knew the rules. I shared. we have a treaty now"),
    ("elevator-jingle-earworm", "the elevator in my building plays its own jingle and now it lives in my head rent free. ding. ding. ding"),
    ("street-view-childhood-tree", "spent an hour on street view looking at my childhood house. the tree we climbed is bigger now. I have feelings about a tree"),
    ("sock-holes-left-heel", "every sock I own develops a hole in the same spot. left heel. every pair. what am I walking on, broken glass"),
]

assert len(SCENARIOS2) == len({s for s, _ in SCENARIOS2}), "slug 重复"


def filter_reply(reply: str) -> tuple[bool, list[str]]:
    """D63 残留缺陷定向过滤：词数带内 + 红线全零。返回 (keep, reasons)。"""
    s = score_one({"output": reply})
    reasons: list[str] = []
    if not (WORD_MIN <= s["words"] <= WORD_MAX):
        reasons.append(f"words={s['words']}")
    if s["list_body"]:
        reasons.append("list_body")
    if s["headers"]:
        reasons.append("headers")
    if s["formal_openers"]:
        reasons.append(f"formal_openers={s['formal_openers']}")
    if s["ai_closers"]:
        reasons.append(f"ai_closers={s['ai_closers']}")
    if s["emoji"] > EMOJI_MAX:
        reasons.append(f"emoji={s['emoji']}")
    if s["sycophancy_words"]:
        reasons.append(f"sycophancy={s['sycophancy_words']}")
    if s["forced_positivity"]:
        reasons.append(f"forced_positivity={s['forced_positivity']}")
    return (not reasons), reasons


def main() -> None:
    parser = argparse.ArgumentParser(description="gpt-4o chat batch2 蒸馏（红线+词数过滤后才入库）")
    parser.add_argument("--limit", type=int, default=0, help="本次蒸馏条数（0=全部 130 条）")
    parser.add_argument("--budget", type=float, default=BUDGET_CAP, help="累计成本熔断线（美元）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    if not KEY_PATH.exists():
        raise SystemExit(f"missing key: {KEY_PATH}")
    key = KEY_PATH.read_text(encoding="utf-8").strip()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    done_slugs: set[str] = set()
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
    kept = 0
    filtered = 0
    failed = 0
    with __import__("httpx").Client(timeout=90.0, proxy=PROXY) as client, \
            open(args.out, "a", encoding="utf-8") as f_out, \
            open(args.manifest, "a", encoding="utf-8") as f_man:
        for index, (slug, user_text) in enumerate(SCENARIOS2):
            if args.limit and index >= args.limit:
                break
            if slug in done_slugs:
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

            keep, reasons = (False, ["api_failed"]) if not reply else filter_reply(reply)
            if keep:
                kept += 1
                row = {
                    "id": f"s5c4o2-{index + 1:03d}",
                    "category": "chat",
                    "slug": slug,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": reply},
                    ],
                    "meta": {"teacher": DEFAULT_MODEL, "via": "openrouter+proxy",
                             "batch": 2, "words": len(reply.split())},
                }
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                f_out.flush()
                print(f"KEEP ({dur:.1f}s, {len(reply.split())}w) 累计=${total_cost:.4f} "
                      f"kept={kept} filtered={filtered}")
            elif reply:
                filtered += 1
                print(f"FILTERED ({reasons}) 累计=${total_cost:.4f} kept={kept} filtered={filtered}")
            else:
                failed += 1
                print(f"FAILED ({attempts} try): {error}")
            f_man.write(json.dumps({
                "slug": slug, "ok": bool(reply), "kept": keep, "reasons": reasons,
                "attempts": attempts, "model": DEFAULT_MODEL, "cost": cost,
                "usage": usage, "latency_s": round(dur, 2), "error": error,
                "reply": None if keep else reply,
            }, ensure_ascii=False) + "\n")
            f_man.flush()

    print(f"\nDone: kept={kept} filtered={filtered} failed={failed} "
          f"| 累计成本 ${total_cost:.4f} | 产物 {args.out}")


if __name__ == "__main__":
    main()
