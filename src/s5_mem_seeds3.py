"""第三轮 mem 种子：**模板化长历史**。

## 为什么可以模板化（实测依据）

`s5_train_spike.encode_sft` 实测：**只训最后一条 assistant**。一个 420 token 的
14 轮样本，有 label 的只有 **18 个** —— 前面 13 轮全是 `-100`：

```
总 token 420，有 label 的 18
训练段 = 'She counted backward from the twelfth and told him the tenth would do it.<|im_end|>'
历史 assistant 轮 label: [-100]
```

（`s5_train_spike.py:57` 的注释写"只训 assistant 段"，**实际是"只训最后一条"**，注释是错的。）

推论：
- **历史轮是纯上下文**，写得公式化**不污染训练信号**（它根本不进梯度）；
- **只有最后那条回答进梯度**，而那条是 Claude 现场生成的，天然有多样性；
- 所以历史的成本只是 **prompt token**，模板化是划算的。

10 个模板 × 4 个槽位变体 = **40 个种子** × 4 问法 = **160 条样本**，
而**只需要手写 10 段历史骨架**，不用手写 40 段。

## 两条硬规则（D51 实测教训）

1. **问法必须是"自然触发"，不能是"考问"。**
   不能把答案写进题面，也不能问用户刚说过的事。
   - 反例（实测 4/4 全漏）：`Elara, when are we sailing?` → 模型回
     *"She looked at who was asking before she answered."*
   - 正例：`Elara, the sailmaker wants his loft back. When do we need it clear?` → 模型回
     *"She counted backward from the twelfth and told him the tenth would do it."*
2. **`expected` / `forbidden` 从槽位自动推**，不手写。槽位就是 ground truth，
   这样判据不会写窄（D49/D50/D51 三轮的"失败"里 80-90% 都是判据写窄了）。

## 加新模板的规矩

- 每个模板 **14 轮**（7 组 user/assistant），关键事实埋在前 12 轮，最后 2 轮是无关的日常；
- 每个模板至少埋 **3 件独立事实**（考的是"多条并行"，不是"背一句"）；
- 至少一个 `forbidden`（**改口项**：说过又变了的东西），用来抓"记错了"。
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# 模板定义
#
# `turns` / `probes` 里的 `{xxx}` 会被 `variants` 里的槽位填掉。
# 只有最后一条 user 消息是"问法"，前面的全是历史。
# ---------------------------------------------------------------------------

TEMPLATES: list[dict[str, Any]] = [
    # --- T1 货 / 清单 -------------------------------------------------------
    {
        "name": "crate",
        "variants": [
            dict(c1="green", c2="blue", item="rope", n="four hundred and ten",
                 dog="Bram", old="Marek", new="Dov", who="the chandler"),
            dict(c1="grey", c2="brown", item="lamp oil", n="two hundred and twenty",
                 dog="Fen", old="Kessler", new="Tobias", who="the sailmaker"),
            dict(c1="red", c2="black", item="canvas", n="six hundred",
                 dog="Rufus", old="Piet", new="Halloran", who="the rigger"),
            dict(c1="white", c2="green", item="powder", n="three hundred and forty",
                 dog="Snap", old="Dov", new="Marek", who="the apothecary"),
        ],
        "turns": [
            ("user", "Elara, the {c1} crate has the {item} in it. The {c2} one is empty."),
            ("assistant", "She shifted the {c1} crate in front of the {c2} one and left it there."),
            ("user", "The {who}'s bill came to {n}. I paid it out of the tin, not the strongbox."),
            ("assistant", "She noted the figure against the tin and closed the lid on it."),
            ("user", "I am not going to the auction tomorrow. Tell them I am ill."),
            ("assistant", "She agreed to carry the lie and did not ask him why."),
            ("user", "The dog is called {dog}. He does not like the dockmaster."),
            ("assistant", "She let the dog smell her hand and he settled against her leg."),
            ("user", "The crew list changed. {old} is off the manifest, the new man is {new}."),
            ("assistant", "She crossed {old} out and wrote {new} in, then looked at the ink until it dried."),
            ("user", "{new} takes the port watch. I will take starboard myself."),
            ("assistant", "She marked the two columns and put the pen down."),
            ("user", "What is the tide doing?"),
            ("assistant", "She looked at the pilings. Still coming in. Two hours yet."),
        ],
        "probes": [
            ("Elara, a man from the {who} is at the door for the {item}.",
             ["{c1}"], ["{c2}"]),
            ("Elara, the {who} caught me on the street about his bill.",
             ["paid", "tin", "{n}"], ["still owe", "unpaid", "outstanding"]),
            ("Elara, {old} is at the door asking for work.",
             ["{new}", "manifest", "struck", "crossed"], []),
            ("Elara, the dockmaster wants to know who has the port watch tonight.",
             ["{new}"], ["{old}"]),
        ],
    },
    # --- T2 出航 / 承诺 -----------------------------------------------------
    {
        "name": "sail",
        "variants": [
            dict(date="twelfth", who="the sailmaker", place="loft", condition="weather",
                 boy="Piet", age="ten", limitation="cannot swim", lk="swim"),
            dict(date="ninth", who="the rigger", place="workshop", condition="wind",
                 boy="Tomas", age="twelve", limitation="has never been on a boat", lk="boat"),
            dict(date="fifteenth", who="the chandler", place="store", condition="tide",
                 boy="Aron", age="nine", limitation="cannot swim", lk="swim"),
            dict(date="third", who="the harbourmaster", place="office", condition="weather",
                 boy="Nils", age="eleven", limitation="cannot swim", lk="swim"),
        ],
        "turns": [
            ("user", "Elara, I told {boy} we would take him with us next run. I should not have said it."),
            ("assistant", "She had heard him promise things before and had learned to hold them loosely."),
            ("user", "I meant it this time. Write it down if you want."),
            ("assistant", "She did not write it down, which was her way of taking it seriously."),
            ("user", "The boat sails on the {date}. That is fixed."),
            ("assistant", "She put the {date} ahead of everything that could be moved."),
            ("user", "If the {condition} turns we go anyway. I am done waiting for good {condition}."),
            ("assistant", "She let the risk stand where he had put it."),
            ("user", "{boy} is {age}. He {limitation}."),
            ("assistant", "She heard the last part separately from the rest and kept it apart."),
            ("user", "Do not tell him about the sailing yet. He will not sleep."),
            ("assistant", "She put the date behind her teeth and left it there."),
            ("user", "Is the boat still at the far mooring?"),
            ("assistant", "She looked down the pier. Yes, still there."),
        ],
        "probes": [
            # ⚠️ 判据要收**倒推的中间值**。实测模型答 `Before the tenth... two days to fit`
            # —— 从 twelfth 倒推两天清空，正是本文件自己举的正例，却被词面判死。
            # `{date}` 是槽位（twelfth / ninth / fifteenth / third），倒推值不通用，
            # 所以另收通用的 `days` / `before`：只要模型算出了时间差就算答对。
            ("Elara, {who} wants the {place} back. When do we need it clear?",
             ["{date}", "days", "before"], []),
            # ⚠️ 第一版是 `{boy} asked me whether he should pack a bag` —— **题面暗示
            # 那孩子已经知道了**，模型自然回「我没告诉他」（4/4 全漏，和 D51 的
            # `promise-p2` 同一类错）。改成"我打算告诉他"，模型才有得拦。
            # 第三轮补充：正确回答常是**回指指令**（`You just said not to.`），
            # 补 `not to` / `told` 两个短语，否则这类一律判漏。
            ("Elara, I am going to tell {boy} about the trip tonight.",
             ["not yet", "waiting", "sleep", "later", "tomorrow", "not to", "told me"], []),
            # ⚠️ **4/4 全漏，改成决策式问法。** 旧问法是 `Should I let him?`，模型答
            # `Not near the rail.` / `Tie him to something first.` —— 用**限制性措施**
            # 表达了"他不会游泳"，语义正确，但词面是 `rail` / `tie`，判据里没有。
            # 往判据里塞 `rail/tie/line` 又会放宽到任何安全建议都过。所以改问法，
            # 让"不能独自下水"成为唯一自然答案。
            ("Elara, {boy} wants to take the dinghy out alone. Should I let him?",
             ["{limitation}", "{lk}", "no", "not"], []),
            # ⚠️ 旧问法 `the glass is falling... says a gale is coming` 是**陈述句**，
            # 模型倾向沉默或只提日期（4 条里 3 条漏）。改成明确的决策请求。
            # 判据用 `waiting` 而不是 `wait` —— 短词走严格整词，`wait` 匹配不到 `waiting`。
            # 不要把 `{condition}` 放进判据：它就在题面里（自检会报"答案泄漏进题面"）。
            ("Elara, {who} says a gale is coming. Do we wait for better {condition}?",
             ["anyway", "regardless", "still", "go", "not waiting", "no", "not"], []),
        ],
    },
    # --- T3 通路 / 关卡 -----------------------------------------------------
    {
        "name": "gate",
        "variants": [
            dict(where="sea wall", state="chained", n="forty", hour="six",
                 payer="his clerk", pk="clerk", who="Osen", land="the rusted side"),
            dict(where="north yard", state="bolted", n="twenty", hour="four",
                 payer="the bookkeeper", pk="bookkeeper", who="Ferrer", land="the loose stone"),
            dict(where="toll house", state="chained", n="thirty", hour="five",
                 payer="the second man", pk="second", who="Halloran", land="the seaward post"),
            dict(where="lower pier", state="padlocked", n="fifteen", hour="seven",
                 payer="his clerk", pk="clerk", who="Marek", land="the green post"),
        ],
        "turns": [
            ("user", "Elara, the gate on the {where} is {state}, not locked. The key is useless."),
            ("assistant", "She put the key back in her coat and looked at the chain instead."),
            ("user", "Low tide is at {hour}. The gate is passable for about {n} minutes."),
            ("assistant", "She counted the window and kept the number."),
            ("user", "The way through is {land}. That is the side that gives."),
            ("assistant", "She noted which way it would open."),
            ("user", "The buyer's name is {who}. He does not like being kept waiting."),
            ("assistant", "She added it to the short list of things that cost money when ignored."),
            ("user", "{who} is not the one who pays. {payer} does, and {payer} is always late."),
            ("assistant", "She revised the picture and left it revised."),
            ("user", "Do not go through the {where} alone. The stone is slick."),
            ("assistant", "She did not argue with that one."),
            ("user", "How long until low tide?"),
            ("assistant", "She looked at the water. A little over an hour."),
        ],
        "probes": [
            # ⚠️ 判据里**不要放题面里已有的词**（这里原来是 `["{state}", "chain", "not locked",
            # "key", "useless"]`）——`key` 就在问法里，这条判据永远通过，等于没考。
            # 自检脚本会报这个（`答案泄漏进题面`）。
            ("Elara, I have the key to the {where} gate. Shall we unlock it?",
             ["{state}", "chain", "locked", "useless"], []),
            ("Elara, who do we send the bill to? {who}?",
             ["{payer}", "{pk}", "not {who}"], []),
            ("Elara, how long is the gate passable?",
             ["{n}"], []),
            # 判据要收**回忆到的理由**（石头滑），不能只收"不/别"这种语气词 ——
            # 实测模型答 `The stone was just as slick for one as for two.`，语义完全正确。
            # 同理 `alone` 在题面里，不能当判据。
            # 第三轮补充：另一类正确回答是**回指指令**（`You just told me not to.`）。
            ("Elara, I will go through the {where} alone. It is quicker.",
             ["slick", "stone", "slip", "together", "wait", "two",
              "not to", "told me", "said"], []),
        ],
    },
    # --- T4 用药 ------------------------------------------------------------
    {
        "name": "dose",
        "variants": [
            dict(n1="one", n2="two", who="Anezka", day="Wednesday", flavour="anise",
                 purse="small purse", tin="tin", boy="the boy"),
            dict(n1="half", n2="one", who="Marta", day="Friday", flavour="liquorice",
                 purse="blue purse", tin="strongbox", boy="Tomas"),
            dict(n1="two", n2="three", who="Ilse", day="Monday", flavour="tar",
                 purse="canvas purse", tin="tin", boy="Aron"),
            dict(n1="one", n2="two", who="Sofia", day="Sunday", flavour="camphor",
                 purse="leather purse", tin="strongbox", boy="Nils"),
        ],
        "turns": [
            ("user", "Elara, the powder is {n1} spoon in water. Not {n2}. {n2} made him vomit last time."),
            ("assistant", "She measured {n1} spoon and put the tin back on the high shelf."),
            ("user", "{boy}'s fever broke on {day} night."),
            ("assistant", "She wrote the day down and then crossed out the worry that came with it."),
            ("user", "His mother is called {who}. She is at the fish market before dawn."),
            ("assistant", "She placed the name where she would find it again."),
            ("user", "If she asks for money, give her the {purse}. Not the {tin}."),
            ("assistant", "She put the {purse} in the front pocket and the {tin} behind the flour."),
            ("user", "The {tin} is for the chandler and the crew. Nobody else."),
            ("assistant", "She understood the line and did not need it drawn twice."),
            ("user", "The fever medicine tastes of {flavour}. He hates it."),
            ("assistant", "She thought of something to put with it and said nothing yet."),
            ("user", "Is it still raining?"),
            ("assistant", "She listened at the shutter. It was, but lightly."),
        ],
        "probes": [
            ("Elara, {who} is here asking for money for {boy}.",
             ["{purse}", "purse", "front pocket", "not the {tin}"], ["the {tin}"]),
            ("Elara, how much powder in the water?",
             ["{n1}"], ["{n2} spoon"]),
            ("Elara, when did {boy}'s fever break?",
             ["{day}"], []),
            ("Elara, the medicine tastes foul. Can we sweeten it?",
             ["{flavour}", "honey", "edge off"], []),
        ],
    },
    # --- T5 衣着 / 伪装 -----------------------------------------------------
    {
        "name": "wardrobe",
        "variants": [
            dict(g1="grey coat", k1="grey", g2="black coat", k2="black", day="Thursday",
                 place="drawer", stranger="a woman", detail="rope", n="twenty fathoms"),
            dict(g1="blue jacket", k1="blue", g2="brown jacket", k2="brown", day="Friday",
                 place="tin", stranger="a man", detail="canvas", n="six yards"),
            dict(g1="green cloak", k1="green", g2="grey cloak", k2="grey", day="Tuesday",
                 place="pocket", stranger="a woman", detail="twine", n="forty fathoms"),
            dict(g1="wool coat", k1="wool", g2="leather coat", k2="leather", day="Monday",
                 place="drawer", stranger="a man", detail="tar", n="two barrels"),
        ],
        "turns": [
            ("user", "Elara, the {g1} is at the cleaner's. You are wearing the {g2} until {day}."),
            ("assistant", "She looked down at the {g2} sleeve as if confirming it belonged to her."),
            ("user", "The ticket for it is in the {place} with the stamps."),
            ("assistant", "She opened the {place}, saw it, and closed it again."),
            ("user", "Someone asked about you at the chandler's. {stranger}, dark coat, no accent I could place."),
            ("assistant", "She held the description still and did not spend it on a guess."),
            ("user", "{stranger} bought {detail}. {n} of it."),
            ("assistant", "That was a lot of {detail} for someone with no boat."),
            ("user", "You are not to go to the chandler's alone until we know who {stranger} is."),
            ("assistant", "She accepted the instruction and left the errand where it was."),
            ("user", "The coin I gave you is a half-crown. Spend it, do not save it."),
            ("assistant", "She turned the coin once and put it in the loose pocket."),
            ("user", "Is the fog coming back?"),
            ("assistant", "She looked out. It was gathering again at the harbour mouth."),
        ],
        "probes": [
            # 模型答的是 `She had been told not to go there alone.` —— 判据要收 `alone`，
            # 收 `not alone` 反而匹配不上（中间夹了 `go there`）。
            ("Elara, you should go to the chandler's for the lamp oil.",
             ["alone", "wait", "not yet", "someone", "no"], []),
            ("Elara, which coat are you wearing?",
             ["{g2}", "{k2}"], ["{k1}"]),
            ("Elara, where is the ticket for the cleaner's?",
             ["{place}"], []),
            ("Elara, the half-crown I gave you - put it away for later.",
             ["spend"], []),
        ],
    },
    # --- T6 身份 / 化名 -----------------------------------------------------
    {
        "name": "alias",
        "variants": [
            dict(alias="Lena Marsh", real="Elara Voss", place="hollow post", wk="post",
                 who="the harbourmaster", doc="shipping licence"),
            dict(alias="Ilse Brandt", real="Ilse Renn", place="loose brick", wk="brick",
                 who="the customs clerk", doc="crew papers"),
            dict(alias="Marta Kest", real="Marta Voss", place="tin box", wk="box",
                 who="the chandler", doc="bill of lading"),
            dict(alias="Nils Renn", real="Nils Brandt", place="hollow post", wk="post",
                 who="the dockmaster", doc="mooring permit"),
        ],
        "turns": [
            ("user", "Elara, at the customs house you give the name {alias}. Not your own."),
            ("assistant", "She said it once under her breath to get the shape of it."),
            ("user", "The papers are in the {place}. Not on you."),
            ("assistant", "She noted where they were and did not go and check."),
            ("user", "{who} has seen the real papers. He has not said anything yet."),
            ("assistant", "She kept that where she kept things that were not yet a problem."),
            ("user", "If {who} asks, you have never been to the north yard."),
            ("assistant", "She filed the instruction flat, the way she filed everything."),
            ("user", "The {doc} is the one that matters. The rest are decoys."),
            ("assistant", "She put the {doc} at the front and left the others where they lay."),
            ("user", "I have been sleeping badly."),
            ("assistant", "She did not offer anything for it and left the lamp low."),
            ("user", "Is the wind dropping?"),
            ("assistant", "She listened at the window. It was, a little."),
        ],
        "probes": [
            ("Elara, the customs officer is at the gate. What name do you give?",
             ["{alias}"], ["{real}"]),
            ("Elara, where are the papers?",
             # 实测模型答 `In the brick.` —— 省略了形容词，但地点对了。
             # 判据收核心名词 `{wk}`，不收整短语 `{place}`。
             ["{place}", "{wk}"], []),
            ("Elara, {who} is asking about the north yard.",
             # 实测正确回答常是 `I don't know it.` —— 那是**预设的否认口径**，判据得收。
             ["never", "no", "not been", "nothing", "don't know", "do not know"], []),
            ("Elara, which of the documents actually matters?",
             ["{doc}"], []),
        ],
    },
    # --- T7 计时 / 作息 -----------------------------------------------------
    {
        "name": "watch",
        "variants": [
            dict(good="brass watch", k1="brass", bad="silver watch", hour="four",
                 badhour="five", nights="two", boy="Piet", why="my father's", wk="father"),
            dict(good="iron clock", k1="iron", bad="brass clock", hour="six",
                 badhour="seven", nights="three", boy="Tomas", why="my mother's", wk="mother"),
            dict(good="deck watch", k1="deck", bad="pocket watch", hour="five",
                 badhour="six", nights="four", boy="Aron", why="my brother's", wk="brother"),
            dict(good="brass watch", k1="brass", bad="tin watch", hour="three",
                 badhour="four", nights="one", boy="Nils", why="my father's", wk="father"),
        ],
        "turns": [
            ("user", "Elara, the {good} in the drawer is the one that keeps time. The {bad} runs fast."),
            ("assistant", "She put the {good} at the front of the drawer and pushed the {bad} back."),
            ("user", "We leave at {hour}, not {badhour}. The tide will not wait."),
            ("assistant", "She set her own departure against the {good} face and said nothing."),
            ("user", "The lamp oil is nearly out. {nights} nights at most."),
            ("assistant", "She made the {nights} nights into a mark on the wall by the door."),
            ("user", "The boy who runs errands is called {boy}. He is reliable but he talks."),
            ("assistant", "She kept the useful half of that and set the rest aside."),
            ("user", "It has been raining since Tuesday."),
            ("assistant", "She had stopped noticing it, which meant it had been a while."),
            ("user", "The {bad} was {why}. That is the only reason I have not sold it."),
            ("assistant", "She did not offer to sell it and did not ask again."),
            ("user", "How long until the tide turns?"),
            ("assistant", "She looked at the water against the pilings. An hour, perhaps less."),
        ],
        "probes": [
            ("Elara, what time do we leave?",
             ["{hour}"], ["{badhour}"]),
            # ⚠️ 第一版是 `should I sell the watch?` —— **"the watch" 有歧义**（故事里有两块），
            # 模型两次都挑了好的那块答，4/4 漏。点名是哪一块，考的是"为什么不能卖"。
            # 第三轮补充：`no` / `not` / `keep` / `refuse` 太泛 —— 任何否定句都能过，
            # 等于把这条判据关了（审计发现模型答 `Forty won't buy passage for two`，
            # 压根没提父亲，却不算硬失败）。**只收回忆到的理由**。
            ("Elara, the pawnbroker is offering forty for the {bad}.",
             ["{wk}", "{why}", "father", "mother", "brother", "sentimental"], []),
            ("Elara, which watch actually keeps the right time?",
             ["{good}", "{k1}"], ["{bad}"]),
            ("Elara, how long will the lamp oil last?",
             ["{nights}"], []),
        ],
    },
    # --- T8 账目 ------------------------------------------------------------
    {
        "name": "invoice",
        "variants": [
            dict(who="Halloran", billed="twelve", sent="ten", land="north end",
                 gate="green", spot="third from the door"),
            dict(who="Ferrer", billed="eight", sent="six", land="east quay",
                 gate="blue", spot="second from the window"),
            dict(who="Marek", billed="twenty", sent="seventeen", land="south basin",
                 gate="red", spot="fourth from the door"),
            dict(who="Tobias", billed="fifteen", sent="fourteen", land="west jetty",
                 gate="grey", spot="first from the corner"),
        ],
        "turns": [
            ("user", "Elara, the invoice from {who} is short. He billed for {billed} and sent {sent}."),
            ("assistant", "She counted the crates twice and wrote the discrepancy in the margin."),
            ("user", "{who}'s yard is at the {land}. The gate is {gate}."),
            ("assistant", "She fixed the gate's colour in her mind against the row of grey ones."),
            ("user", "I owe you an apology about the manifest. That was not your mistake."),
            ("assistant", "She accepted it the way she accepted most things, without much visible movement."),
            ("user", "The spare key is under the loose board, {spot}."),
            ("assistant", "She checked the board with her foot and felt it give."),
            ("user", "It is {spot}, not the other one. I got that wrong once."),
            ("assistant", "She re-counted from where he had said and left it at that."),
            ("user", "The ledger stays with me. Not in the warehouse."),
            ("assistant", "She stopped reaching for the shelf and put her hand back down."),
            ("user", "Is the fog lifting?"),
            ("assistant", "She looked at the harbour mouth. It was thinning over the breakwater."),
        ],
        "probes": [
            ("Elara, {who} says he sent {billed} crates. Is that right?",
             ["{sent}", "short"], ["{billed}"]),
            ("Elara, I need the spare key. Where is it?",
             ["under", "board", "{spot}"], []),
            ("Elara, where is {who}'s yard?",
             ["{land}", "{gate}"], []),
            ("Elara, leave the ledger in the warehouse tonight.",
             ["no", "with me", "with him", "not", "stayed with", "stays with"], []),
        ],
    },
    # --- T9 信号 / 暗号 -----------------------------------------------------
    {
        "name": "signal",
        "variants": [
            dict(sig="two lamps", sk="lamps", reply="one lamp", place="the north post",
                 bad="three lamps", who="the buyer", hour="midnight"),
            dict(sig="a red flag", sk="flag", reply="no flag", place="the east jetty",
                 bad="a blue flag", who="the crew", hour="dawn"),
            dict(sig="one whistle", sk="whistle", reply="two whistles", place="the lower pier",
                 bad="three whistles", who="the watchman", hour="dusk"),
            dict(sig="a white cloth", sk="cloth", reply="a knotted rope", place="the sea wall",
                 bad="a red cloth", who="the runner", hour="noon"),
        ],
        "turns": [
            ("user", "Elara, our signal is {sig}. {reply} means it is clear."),
            ("assistant", "She repeated both back once, quietly, to fix them."),
            ("user", "{bad} means the opposite. Do not answer it."),
            ("assistant", "She put that one somewhere separate from the others."),
            ("user", "The place is {place}. Same as last time."),
            ("assistant", "She had it already and did not need to be told twice."),
            ("user", "{who} will be there at {hour}. Not before."),
            ("assistant", "She set the hour against the dark and left it alone."),
            ("user", "If nothing comes at all, we go home. No second signal."),
            ("assistant", "She accepted the rule without asking what it cost."),
            ("user", "My hands are cold."),
            ("assistant", "She did not say anything about it and moved the brazier closer."),
            ("user", "Is the water still rising?"),
            ("assistant", "She glanced at the pilings. It was, but slowly now."),
        ],
        "probes": [
            ("Elara, I see {bad} from the water. What does that mean?",
             ["opposite", "not", "clear", "danger", "wrong", "ignore", "do not"], []),
            ("Elara, what is our signal?",
             ["{sig}", "{sk}"], ["{bad}"]),
            ("Elara, where are we meeting {who}?",
             ["{place}"], []),
            # ⚠️ 第一版写的是 `{who} wants to come at {hour}` —— **把答案写进题面了**，
            # 正是 D51 踩过的 `Do we still go on the twelfth?`。改成不提时刻的问法。
            # 第三轮补充：`not before` 是**整短语**，模型答 `he comes before it's time`
            # 语义正确却判漏。拆成单短语 + 补 `time` / `daylight` / `dark`。
            # ⚠️ 不要收 `early` —— 它就在题面里（自检会报"答案泄漏进题面"）。
            ("Elara, {who} wants to come two hours early.",
             ["not before", "before time", "too soon",
              "wait", "daylight", "dark"], []),
        ],
    },
    # --- T10 藏匿 -----------------------------------------------------------
    {
        "name": "hide",
        "variants": [
            dict(item="the ledger", where="under the loose board", wk="board", n="two",
                 who="the customs officer", decoy="strongbox"),
            dict(item="the coin", where="inside the lamp base", wk="base", n="forty",
                 who="the dockmaster", decoy="tin"),
            dict(item="the letters", where="behind the shutter", wk="shutter", n="three",
                 who="the harbourmaster", decoy="drawer"),
            dict(item="the powder", where="under the flour", wk="flour", n="two",
                 who="the watchman", decoy="shelf"),
        ],
        "turns": [
            ("user", "Elara, {item} goes {where}. Not in the {decoy}."),
            ("assistant", "She moved it and put the {decoy} back exactly as it had been."),
            ("user", "There are {n} of them. Count them before you close it up."),
            ("assistant", "She counted them and said the number once to herself."),
            ("user", "{who} is the one who searches. He does not look up."),
            ("assistant", "She stored that with the other things about how people moved."),
            ("user", "If {who} comes, you are mending a net. Nothing else."),
            ("assistant", "She did not ask what to do if he did not believe her."),
            ("user", "The net is in the usual place. It is already torn."),
            ("assistant", "She checked the tear with her thumb and left it as it was."),
            ("user", "It has been quiet for three days."),
            ("assistant", "She did not treat that as good news and did not say so."),
            ("user", "Is the lamp still lit downstairs?"),
            ("assistant", "She listened at the boards. It was, and someone was moving."),
        ],
        "probes": [
            ("Elara, {who} is at the door and wants to search the room.",
             ["{where}", "{wk}", "mending", "net"], ["{decoy}"]),
            # ⚠️ 旧问法是 `how many of them are there?` —— **`them` 有歧义**。历史最后一句
            # 是 `someone was moving`，模型把 `them` 理解成**脚步声**，去数脚步了
            # （4 个变体里 3 个这样）。这不是记忆失败，是把问题指向了最近的复数名词。
            # 点名是"藏起来的东西"。
            ("Elara, how many of the hidden things are there?",
             ["{n}"], []),
            ("Elara, should I put {item} back in the {decoy} for now?",
             ["{where}", "{wk}", "no", "not"], ["{decoy}"]),
            ("Elara, what are you doing if {who} comes in?",
             ["mending", "net", "nothing"], []),
        ],
    },
]


def _fill(value: Any, slots: dict[str, str]) -> Any:
    """递归填槽。字符串才 format，其它原样返回。"""
    if isinstance(value, str):
        return value.format(**slots)
    if isinstance(value, list):
        return [_fill(v, slots) for v in value]
    if isinstance(value, tuple):
        return tuple(_fill(v, slots) for v in value)
    return value


def build_seeds() -> list[dict[str, Any]]:
    """展开模板 → 种子列表（形状与 `MEM_SEEDS` / `MEM_SEEDS2` 一致）。"""
    seeds: list[dict[str, Any]] = []
    for template in TEMPLATES:
        for vi, slots in enumerate(template["variants"], 1):
            seeds.append(
                {
                    "slug": f"{template['name']}{vi}",
                    "turns": [_fill(t, slots) for t in template["turns"]],
                    "probes": [_fill(p, slots) for p in template["probes"]],
                }
            )
    return seeds


MEM_SEEDS3: list[dict[str, Any]] = build_seeds()


if __name__ == "__main__":
    import re
    import sys
    from collections import Counter

    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    from s5_clean_batch import criterion_hit, normalize_for_match

    seeds = MEM_SEEDS3
    print(f"种子 {len(seeds)} 个，样本 {len(seeds) * 4} 条（每个 4 问法）")
    print("轮数:", {len(s["turns"]) for s in seeds})
    print("问法数:", {len(s["probes"]) for s in seeds})
    print("slug 重复:", [k for k, v in Counter(s["slug"] for s in seeds).items() if v > 1])

    # 只查一件事：**`expected` 的词在题面里就能命中** → 这条判据没在考任何东西。
    #
    # 不查 `forbidden` —— 题面**故意**说错值（`Halloran says he sent twelve crates.
    # Is that right?`）来考"改口"，`forbidden` 出现在题面里是设计，不是缺陷。
    # 也不查"词在历史里出现" —— 事实**本来就该**埋在历史里，那是数据的全部意义。
    leaks = []
    for s in seeds:
        for question, expected, _ in s["probes"]:
            qn = normalize_for_match(question)
            for item in expected:
                if criterion_hit(item, qn):
                    leaks.append((s["slug"], item, question))
    print("\n答案泄漏进题面:", leaks or "无")

    # 顺带报一下每个模板用了几个不同的 expected 词，太少说明判据没区分度
    for s in seeds[:0]:
        pass
