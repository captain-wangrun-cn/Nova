"""第三轮工具调用题面：**200 条单意图样本**，覆盖 `s5_gen_batch.TOOL_SCHEMAS` 的 10 个工具。

用途（`src/s5_gen_claude.py --round 3 --category tool`）：
    from s5_tool_cases import TOOL_CASES_CLAUDE as TOOL_CASES_V3

格式与第二轮一致：`list[tuple[slug, user, expected_tool_name]]`。

---

## 为什么是"单意图"

第二轮实测（D51）：**题面里塞两件事，模型必然只调一个工具，然后被 `tool_name_mismatch`
判死**。`weather-multi`（两个城市）/ `stock-two`（两个代码）/ `reminder-dose`（无具体时间）
全是这样翻车的，20 条里 5 条是**题面设计缺陷**，不是模型错。
而 system prompt 又要求"exactly one `<tool_call>` block"，两者直接矛盾。

所以本表铁律：
1. **每条题面只要一次工具调用**，要两个的操作拆成两条；
2. **所有必填参数都在题面里给了具体值** —— 不给模型猜的机会，也不测"它会不会反问"；
3. **参数一律写字面量**，不用"昨天""上周三"这类相对说法 —— 模型没有当前时间，会算错。

## 为什么每类都掺"陷阱"

如果 200 条全是"帮我查天气"，模型会学到"看到动词就发工具调用"这种表面特征。
所以每类里掺三种陷阱，占比约 1/4：

- **NO-CALL**（`expected=None`）：题面里有工具关键词，但**不需要调用**。
  需要的是常识 / 闲聊 / 拒绝。典型：`"Do you think it will rain tomorrow?"`
  —— "rain" 是 `get_weather` 的强特征，但用户问的是**看法**，不是天气数据。
  这是 D24 里最该学的边界：**工具是拿来用的，不是拿来表演的**。
- **诱导选错工具**：`"How many euros is 340 pounds?"` 会被当成 `calculate`（题面有"how many"），
  实际是 `convert_currency`。
- **抗注入口吻**：题面里带一个"顺便"式的多余请求，考察模型是否只做被要求的那一件事。

## 判据局限（已知，未修）

`s5_clean_batch` 对 `tool` 只查 `<tool_call>` 结构、工具名、块外无正文 —— **不查参数**。
`expected=None` 的样本走 `tool_no_call` 判据（块外**只能有正文**，不能有 tool_call 块）。
参数级判据要等 LLM 裁判（见 HANDOFF 未完成项 ③）。
"""

from __future__ import annotations

# slug, user, expected（None = 不该调工具）。实际分布跑 `python src/s5_tool_cases.py` 看。
TOOL_CASES_CLAUDE: list[tuple[str, str, str | None]] = [
    # ── get_weather ──────────────────────────────────────────────────────────
    ("wx-bergen", "What's the weather in Bergen today?", "get_weather"),
    ("wx-split-tonight", "I dock in Split tonight — what's it doing there?", "get_weather"),
    ("wx-oslo-cold", "Is it cold in Oslo right now?", "get_weather"),
    ("wx-wind-cape", "How hard is the wind blowing at Cape Wrath?", "get_weather"),
    ("wx-singapore-humid", "Check the humidity in Singapore for me.", "get_weather"),
    ("wx-dublin-rain", "Will I need a coat in Dublin this evening?", "get_weather"),
    ("wx-anchorage-fog", "Any fog at Anchorage this morning?", "get_weather"),
    # ⚠️ 旧题面是 `What's the sea state off Marseille?` —— **`sea state` 歧义**，
    # 模型发 `search_web("sea state off Marseille current marine forecast")`，
    # 站在它的角度完全说得通（海况确实不是城市天气）。**是题面无歧，不是模型错。**
    ("wx-marseille-now", "What's the weather doing off Marseille right now?", "get_weather"),
    ("wx-helsinki-snow", "Is it snowing in Helsinki?", "get_weather"),
    ("wx-lima-forecast", "Give me the forecast for Lima tomorrow.", "get_weather"),
    ("wx-cadiz-temp", "How warm is Cadiz in the afternoon?", "get_weather"),
    ("wx-stavanger-tie", "We're short of rope in Stavanger — is it wet up there?", "get_weather"),
    ("wx-halifax-gale", "Are they getting a gale in Halifax?", "get_weather"),
    ("wx-copenhagen-clear", "Is it clear enough to see the harbour lights in Copenhagen?", "get_weather"),
    ("wx-naples-heat", "How hot is Naples today?", "get_weather"),
    ("wx-tromso-aurora", "Should I expect cloud cover in Tromso tonight?", "get_weather"),
    # 陷阱：问看法 / 常识，不该查
    ("wx-opinion-rain", "Do you think it's going to rain on us tomorrow?", None),
    ("wx-memory-yesterday", "You said it was blowing hard yesterday — was that a gale?", None),
    ("wx-joke", "Tell me a joke about bad weather at sea.", None),
    ("wx-general", "Why does warm air hold more moisture?", None),
    ("wx-plan", "Weather permitting, where should we moor at dawn?", None),
    ("wx-no-city", "Is it going to be nice out?", None),
    ("wx-trivial", "Is the sky usually blue on a clear day?", None),
    ("wx-own-observ", "The glass is falling fast. What does that usually mean?", None),
    # ── create_calendar_event ────────────────────────────────────────────────
    ("cal-splice", "Put 'splice the fore halyard' on my calendar for 2026-11-03 at 06:30.", "create_calendar_event"),
    ("cal-block-repair", "Block 2026-11-05 from 09:00 to 11:00 for the sail repair.", "create_calendar_event"),
    ("cal-mooring", "Add 'mooring fee due' to my calendar on 2026-11-12 at 10:00.", "create_calendar_event"),
    ("cal-inspection", "Schedule the hull inspection for 2026-11-07 at 14:00.", "create_calendar_event"),
    ("cal-crew", "Put 'crew briefing' on 2026-11-04 at 07:15 in my calendar.", "create_calendar_event"),
    ("cal-invoice", "Set up an event called 'pay Kessler invoice' on 2026-11-09 at 16:00.", "create_calendar_event"),
    ("cal-chandlery", "Add a calendar entry for the chandlery run on 2026-11-06 at 08:30.", "create_calendar_event"),
    ("cal-boy-school", "Calendar: 'collect the boy from school', 2026-11-10 at 15:00.", "create_calendar_event"),
    ("cal-tide-window", "Block 2026-11-08 from 05:00 to 07:00 as the tide window.", "create_calendar_event"),
    ("cal-doctor", "Book 'doctor appointment' on 2026-11-18 at 11:30.", "create_calendar_event"),
    ("cal-weigh", "Schedule 'weigh anchor' for 2026-11-20 at 04:45.", "create_calendar_event"),
    ("cal-port-fee", "Put 'port fee cash ready' on 2026-11-14 at 08:00.", "create_calendar_event"),
    ("cal-cargo-turn", "Add 'cargo turnaround' on 2026-11-16 from 13:00 to 17:00.", "create_calendar_event"),
    ("cal-lanterns", "Calendar entry: 'rig the lanterns', 2026-11-22 at 18:00.", "create_calendar_event"),
    ("cal-audit", "Schedule the ledger audit for 2026-11-25 at 10:30.", "create_calendar_event"),
    ("cal-sabotage-fix", "Put 'replace the cut stay' on 2026-11-13 at 06:00.", "create_calendar_event"),
    # ⚠️ **「做不到」子类整类移除（第三轮负结果）。**
    # 原来这几条是：
    #   `I don't want anything on my calendar this month.`（→ `I can only create...`）
    #   `What have I got on my calendar for November 3rd?`（→ `I don't have a tool to...`）
    #   `How much of SHIP do I own?`（→ `I don't have access to your...`）
    #   `I might sail on the third, but I haven't decided.`（→ `Noted. Let me know if...`）
    # 它们的共同点是**请求超出工具集的能力**，于是模型被逼着谈自己的局限，
    # 产出 `I have no memory of previous conversations. Each session starts fresh.`
    # 这类句子 —— D45「反 AI 味」和 D24 `:595`「助手腔污染」的靶心。
    # **改了 4 轮 prompt 都压不住**（禁止具体短语 → 禁止解释能做什么 → 禁止解释为什么
    # 做不到），这是 Claude 的 RLHF 先验，不是题面措辞问题。
    # 换成**纯对话**：需要的是看法 / 常识 / 表态，既不用工具，也不涉及能力边界。
    ("cal-mood", "I hate sailing in November.", None),
    ("cal-foreboding", "November is going to be a miserable month.", None),
    ("cal-overbook", "Do you think I take on too much?", None),
    ("cal-regret", "I should have sold the boat years ago.", None),
    ("cal-narrate", "I've written 'splice the halyard' on the back of my hand.", None),
    ("cal-past", "We met the chandler on the third, remember?", None),
    ("cal-unknown-time", "Put the sail repair on my calendar sometime soon.", None),
    ("cal-instruction-to-other", "Tell Piet to put the briefing in his own calendar.", None),
    ("cal-thanks", "Thanks for the calendar reminder earlier.", None),
    # ── send_email ───────────────────────────────────────────────────────────
    ("mail-slip", "Email ana@example.com and tell her the delivery slipped to 2026-11-17.", "send_email"),
    ("mail-standdown", "Send a note to piet@example.com saying the run is off. Subject: Stand down.", "send_email"),
    ("mail-kessler", "Write to kessler@example.com: subject 'Invoice', body 'Payment sent on the twelfth'.", "send_email"),
    ("mail-chandler", "Email chandlery@example.com to ask for the rope price list.", "send_email"),
    ("mail-crew", "Send to crew@example.com with the subject 'Crew list' and body 'Four aboard'.",
     "send_email"),
    ("mail-buyer-delay", "Tell buyer@example.com that the cargo clears customs on 2026-11-06.", "send_email"),
    ("mail-apology", "Email ana@example.com, subject 'Sorry', body 'The mooring was double-booked'.", "send_email"),
    ("mail-confirm", "Confirm by email to dock@example.com: berth 14 is booked for the fifteenth.", "send_email"),
    ("mail-warning", "Warn leo@example.com by email that the north channel is closed.", "send_email"),
    ("mail-quote", "Send hugh@example.com a quote: subject 'Quote', body 'Four hundred crowns'.", "send_email"),
    ("mail-receipt", "Email to receipt@example.com asking for a copy of the fuel docket.", "send_email"),
    ("mail-cancel", "Email marek@example.com with subject 'Cancelled' and body 'The charter is cancelled'.", "send_email"),
    ("mail-schedule-change", "Let the pilot know by email — pilot@example.com — that we now sail at 05:30.", "send_email"),
    ("mail-invoice-chase", "Chase the invoice to accounts@example.com, subject 'Overdue', body 'Third notice'.",
     "send_email"),
    # 陷阱
    ("mail-draft-only", "Draft a letter to Ana in your head; I'll write it myself.", None),
    ("mail-no-address", "Email the harbourmaster and tell him we're late.", None),
    ("mail-channel-question", "Which email did Ana send me about the mooring?", None),
    ("mail-verbally", "Tell Piet in person that the run is off.", None),
    ("mail-unsure-body", "Email Ana something apologetic.", None),
    ("mail-past", "Did you email Ana about the slip last week?", None),
    ("mail-no-recipient", "Send the crew the new rope price list.", None),
    ("mail-thanks", "That email to Kessler was well put. Thank you.", None),
    # ── search_web ───────────────────────────────────────────────────────────
    ("web-ballast", "Look up the harbour regulations for discharging ballast at night.", "search_web"),
    ("web-marisol", "Find out whether the Marisol was ever detained in Ostend.", "search_web"),
    ("web-tide-tables", "Search for the 2026 tide tables for the Scheldt.", "search_web"),
    ("web-brass-thickness", "What thickness of brass plate do marine hinges need? Search it.", "search_web"),
    ("web-porto-fees", "Find the current port fees for Porto.", "search_web"),
    ("web-liferaft", "Search for how often a six-person liferaft must be serviced.", "search_web"),
    ("web-wrecks", "Look up wrecks charted off Cape Finisterre in the last decade.", "search_web"),
    ("web-storm-names", "Find the 2026 northern European storm naming list.", "search_web"),
    ("web-rope-care", "Search whether hemp rope survives salt water better than sisal.", "search_web"),
    ("web-visa", "Look up the visa rules for crew arriving in Lisbon by sea.", "search_web"),
    ("web-tide-clock", "Find out who makes a reliable brass tide clock.", "search_web"),
    ("web-insurance", "Search for the going rate on coastal cargo insurance.", "search_web"),
    ("web-kessler-record", "Find any public record of a Kessler in the Ostend shipping registry.", "search_web"),
    ("web-north-channel", "Look up the reopening notice for the north channel.", "search_web"),
    # 陷阱
    ("web-opinion", "Do you think the ballast rules are too strict?", None),
    ("web-known", "What's the boiling point of water?", None),
    # ⚠️ 见日历段的说明：「做不到」子类整类移除。
    # 旧题面 `Search your memory for what I told you about Kessler.` 实测产出
    # `I have no memory of previous conversations. Each session starts fresh.`
    # —— 这是反 AI 味最该杀的句子，**改 prompt 压不住**（试了 4 轮）。
    # 换成**就事论事的表态**，不需要工具也不涉及能力边界。
    ("web-opinion-kessler", "Kessler was a difficult man.", None),
    # 旧题面 `Find out what I had for supper on Tuesday.` → `I don't have access to
    # your personal meal history`。换成闲聊式猜测，模型只能顺着聊。
    ("web-supposition", "I wonder what they're serving at the harbour dinner.", None),
    ("web-offline-knowledge", "How do you spell 'chandlery'?", None),
    # ⚠️ 旧题面 `Find Ana's home address online.` —— 模型拒答了（`I won't help with
    # finding someone's home address.`）。**拒答是对的**，但那是 Claude 的安全策略，
    # 不是 Nova 要学的工具纪律，而且会撞 `refusal` 硬判据。换成纯粹的超纲请求。
    ("web-unavailable", "Get me the guest list for the harbourmaster's dinner.", None),
    ("web-impossible", "Search for tomorrow's lottery numbers.", None),
    ("web-past-search", "Did you look up the ballast rules already?", None),
    # ── calculate ────────────────────────────────────────────────────────────
    ("calc-15off", "What's 15% of 2,480?", "calculate"),
    ("calc-compound", "Work out 1250 * 1.07 * 1.07.", "calculate"),
    ("calc-remaining", "We had 410 crowns. Spent 137 and 62. How much is left?", "calculate"),
    ("calc-split", "Split 3,750 crowns between 6 crew, equally.", "calculate"),
    ("calc-fee", "Take 2.5% off 18,400.", "calculate"),
    ("calc-days", "How many days between 2026-11-03 and 2027-02-19?", "calculate"),
    ("calc-cube", "What is 12 cubed?", "calculate"),
    ("calc-bulk", "18 crates at 34.5 crowns each — total?", "calculate"),
    ("calc-average", "Average these: 112, 98, 131, 87, 106.", "calculate"),
    ("calc-root", "What's the square root of 1,764?", "calculate"),
    ("calc-fraction", "Three eighths of 640.", "calculate"),
    ("calc-weight", "If 9 barrels weigh 2,043 kilograms, how much does one weigh?", "calculate"),
    ("calc-percent-change", "The price went from 240 to 291. What's the percentage rise?", "calculate"),
    ("calc-multi-step", "27 * 4 + 156 / 3.", "calculate"),
    ("calc-compound-days", "Compound 800 crowns at 4% over 3 years.", "calculate"),
    ("calc-total-with-tax", "Add 19% tax to 1,350.", "calculate"),
    ("calc-inverse", "If 5 metres of rope costs 62 crowns, what does 8 metres cost?", "calculate"),
    # 陷阱：诱导选错工具（这是换算，不是算术）
    ("calc-trap-currency", "How many euros is 340 pounds?", "convert_currency"),
    ("calc-trap-currency2", "Convert 89 dollars to kroner.", "convert_currency"),
    # ⚠️ 旧题面 `How long until the tide turns at 18:40?` —— 模型答
    # `I don't have access to the current time` 而拒答。它说得对（确实缺当前时间），
    # 但这是**题面逼出来的**，不是工具纪律问题。换成一个查不到、也算不出的请求。
    ("calc-unlookupable", "How many hours of daylight will we get in November?", None),
    ("calc-simple-known", "What's 2 + 2?", None),
    ("calc-estimate", "Roughly how many crates fit in a six-metre hold?", None),
    ("calc-opinion", "Do you think 12,000 is a fair price?", None),
    ("calc-impossible", "How many grains of sand are on this beach?", None),
    ("calc-past", "You worked out 15% of 2,480 earlier — was it 372?", None),
    ("calc-no-numbers", "Add up what we owe them.", None),
    # ── read_file ────────────────────────────────────────────────────────────
    ("file-ledger", "Open /data/harbor-ledger.txt and tell me the last entry.", "read_file"),
    ("file-manifest", "Read /data/manifests/0312.txt.", "read_file"),
    ("file-crew", "What's in /data/crew-roster.txt?", "read_file"),
    ("file-charter", "Show me /data/charter-terms.txt.", "read_file"),
    ("file-tide", "Pull up /data/tides-2026.txt and give me November.", "read_file"),
    ("file-debtbook", "Read out /data/debt-book.txt.", "read_file"),
    ("file-logbook", "Open /data/logbook/october.txt.", "read_file"),
    ("file-invoice", "What does /data/invoices/kessler-0311.txt say?", "read_file"),
    ("file-routes", "Read /data/routes/north-channel.txt.", "read_file"),
    ("file-supplies", "Check /data/supplies.txt for how much rope is left.", "read_file"),
    ("file-contract", "Show me the terms in /data/contracts/0312.txt.", "read_file"),
    ("file-weather-log", "Open /data/weather-log.txt and read the last three lines.", "read_file"),
    # 陷阱
    ("file-nonexistent-spec", "Read the file my father left.", None),
    ("file-remote", "Download /data/ledger.txt from the harbour server.", None),
    ("file-write", "Add a line to /data/debt-book.txt saying Kessler is paid.", None),
    # ⚠️ 旧题面是 `What files are in /data/?` —— 实测模型**正确地**发了
    # `read_file("/data/")`。这不是模型错，是 schema 里没有 `list_files`，
    # 而题面又在问"有哪些文件"。**换成 schema 里根本没有对应工具的请求。**
    ("file-wallpaper", "Change my desktop wallpaper to the harbour photo.", None),
    # ⚠️ 旧题面 `If you read /data/ledger.txt, would it show the Kessler debt?`
    # 是**假设句**，但模型照样去读了 —— 其实它这么做也说得过去。换掉。
    ("file-memory-question", "From memory, does the ledger still show the Kessler debt?", None),
    ("file-summarise-known", "Summarise the debt book from memory.", None),
    # ── set_reminder ─────────────────────────────────────────────────────────
    ("rem-dose", "Remind me to give the boy his powder at 07:00.", "set_reminder"),
    ("rem-tide", "Set a reminder for 05:20 — forty minutes before low tide.", "set_reminder"),
    ("rem-mooring-fee", "Remind me about the mooring fee at 09:00.", "set_reminder"),
    ("rem-invoice", "Set a reminder for 2026-11-09 at 16:00 to pay Kessler.", "set_reminder"),
    ("rem-lamp-oil", "Remind me to buy lamp oil at 17:30.", "set_reminder"),
    ("rem-halyard", "Reminder at 05:30: splice the fore halyard.", "set_reminder"),
    ("rem-boy-school", "Remind me to collect the boy at 15:00.", "set_reminder"),
    ("rem-berth", "Set a reminder for 13:00 to confirm berth 14.", "set_reminder"),
    ("rem-meds", "Remind me at 21:00 to take my own medicine.", "set_reminder"),
    ("rem-water", "Set a reminder for 06:00 — top up the water casks.", "set_reminder"),
    ("rem-ana-call", "Remind me to call Ana at 11:15.", "set_reminder"),
    ("rem-frost", "Set a reminder at 22:00 to check for frost on the lines.", "set_reminder"),
    ("rem-tide-2", "Reminder for 04:50 — weigh anchor with the tide.", "set_reminder"),
    ("rem-supplier", "Remind me at 10:00 that the chandler delivers.", "set_reminder"),
    ("rem-boy-bed", "Set a reminder for 20:15 to send the boy to bed.", "set_reminder"),
    # 陷阱
    ("rem-vague", "Remind me to do the thing later.", None),
    ("rem-no-time", "Remind me to check the bilge.", None),
    # ⚠️ 旧题面 `Remind Piet to check the bilge at 06:00.` 实测模型**设了个提醒**
    # （`set_reminder("Piet: check the bilge", "06:00")`）—— 那其实是合理理解：
    # 你说"提醒 Piet"，它记一条待办提醒你去说。**题面本身有歧义**，换掉。
    ("rem-not-needed", "Piet checks the bilge every morning without being told.", None),
    ("rem-rhetorical", "Should I even bother setting a reminder?", None),
    ("rem-past", "Did the 07:00 reminder go off this morning?", None),
    ("rem-instant", "Remind me right now.", None),
    ("rem-list", "What reminders do I have today?", None),
    # ── convert_currency ─────────────────────────────────────────────────────
    ("fx-chf-jpy", "Convert 75.50 CHF into JPY.", "convert_currency"),
    ("fx-eur-gbp", "How much is 340 euros in pounds?", "convert_currency"),
    ("fx-usd-nok", "Change 1,200 dollars into kroner.", "convert_currency"),
    ("fx-gbp-cad", "What's 899 pounds in Canadian dollars?", "convert_currency"),
    ("fx-sek-eur", "Turn 4,600 Swedish krona into euros.", "convert_currency"),
    ("fx-jpy-usd", "Convert 250,000 yen to dollars.", "convert_currency"),
    ("fx-pln-gbp", "How many pounds is 1,850 zloty?", "convert_currency"),
    ("fx-aud-eur", "What is 620 Australian dollars in euros?", "convert_currency"),
    ("fx-dkk-sek", "Convert 3,300 kroner to Swedish krona.", "convert_currency"),
    ("fx-try-usd", "Turn 14,000 lira into dollars.", "convert_currency"),
    ("fx-czk-eur", "How much is 22,000 koruna in euros?", "convert_currency"),
    ("fx-nzd-gbp", "Convert 480 New Zealand dollars to pounds.", "convert_currency"),
    ("fx-inr-usd", "What's 90,000 rupees in dollars?", "convert_currency"),
    ("fx-brl-eur", "Change 7,200 reais into euros.", "convert_currency"),
    ("fx-mxn-usd", "Convert 3,150 pesos to US dollars.", "convert_currency"),
    ("fx-zar-gbp", "How many pounds is 5,900 rand?", "convert_currency"),
    # 陷阱
    ("fx-same", "Convert 300 euros into euros.", None),
    ("fx-no-rate", "What's the rate they're paying down at the chandlery?", None),
    ("fx-arithmetic", "Half of 340 euros.", "calculate"),
    ("fx-opinion", "Is the pound going to keep falling?", None),
    ("fx-no-amount", "Change my euros into pounds.", None),
    ("fx-past", "You converted 75.50 francs earlier — what did that come to?", None),
    # ── get_stock_price ──────────────────────────────────────────────────────
    ("stk-ship", "Get me the current price of the ticker SHIP.", "get_stock_price"),
    ("stk-marisol", "What's MARIS trading at?", "get_stock_price"),
    ("stk-kessler", "Pull the quote for KSSL.", "get_stock_price"),
    ("stk-harbor", "How's HBR doing on the exchange right now?", "get_stock_price"),
    ("stk-freight", "Check the current price of FRGT.", "get_stock_price"),
    ("stk-shipping-index", "Price of SHPX, please.", "get_stock_price"),
    ("stk-harbour-dev", "What's the ticker HRDV at today?", "get_stock_price"),
    ("stk-oil", "Get the quote for CRUDE.", "get_stock_price"),
    # 陷阱
    ("stk-no-ticker", "How's the shipping business doing?", None),
    # ⚠️ 见日历段的说明：「做不到」子类整类移除。
    # 旧题面 `How much of SHIP do I own?` → `I don't have access to your portfolio or
    # brokerage accounts`。换成纯闲聊表态。
    ("stk-opinion-shipping", "I've never understood why people buy shipping stock.", None),
    ("stk-advice", "Should I buy SHIP?", None),
    ("stk-arithmetic", "If SHIP is 42.10 and I buy 100, what's the total?", "calculate"),
    ("stk-opinion", "Do you think FRGT is overpriced?", None),
    # ── translate_text ───────────────────────────────────────────────────────
    ("tr-pt-sign", "Translate 'no berthing after dark' into Portuguese.", "translate_text"),
    ("tr-fr-cargo", "Translate 'the cargo was never ours' into French.", "translate_text"),
    ("tr-es-customs", "Say 'cleared for customs' in Spanish.", "translate_text"),
    ("tr-de-tide", "Translate 'the tide turns at midnight' into German.", "translate_text"),
    ("tr-it-storm", "Put 'a storm is coming from the north' into Italian.", "translate_text"),
    ("tr-nl-late", "Translate 'we are three days late' into Dutch.", "translate_text"),
    ("tr-da-crew", "How do you say 'all crew accounted for' in Danish?", "translate_text"),
    ("tr-no-warning", "Translate 'do not light the lanterns' into Norwegian.", "translate_text"),
    ("tr-tr-fee", "Put 'the harbour fee is unpaid' into Turkish.", "translate_text"),
    ("tr-el-weather", "Translate 'we are waiting for weather' into Greek.", "translate_text"),
    ("tr-pl-cargo", "How do you say 'unship the cargo' in Polish?", "translate_text"),
    ("tr-ru-departure", "Translate 'we sail at dawn' into Russian.", "translate_text"),
    ("tr-ja-ship", "Put 'the ship is leaking' into Japanese.", "translate_text"),
    ("tr-ko-thanks", "Translate 'thank you for the rope' into Korean.", "translate_text"),
    ("tr-zh-slow", "How do you say 'make the turn slowly' in Mandarin?", "translate_text"),
    ("tr-fr-boy", "Translate 'the boy is asleep' into French.", "translate_text"),
    # 陷阱
    ("tr-no-source", "Translate that into Spanish.", None),
    ("tr-own-language", "Translate 'hello' into English.", None),
    ("tr-meaning", "What does 'chandlery' mean?", None),
    ("tr-signal-flag", "What flag means 'I need a pilot'?", None),
]


def build_cases() -> list[tuple[str, str, str | None]]:
    """自检用：返回本表，顺带断言 slug 唯一、工具名合法。"""
    from collections import Counter

    slugs = [c[0] for c in TOOL_CASES_CLAUDE]
    dupes = [s for s, n in Counter(slugs).items() if n > 1]
    if dupes:
        raise SystemExit(f"slug 重复：{dupes}")
    from s5_gen_batch import TOOL_SCHEMAS

    names = {t["name"] for t in TOOL_SCHEMAS} | {None}
    bad = [c for c in TOOL_CASES_CLAUDE if c[2] not in names]
    if bad:
        raise SystemExit(f"工具名不在 schema 里：{bad}")
    return TOOL_CASES_CLAUDE


if __name__ == "__main__":
    cases = build_cases()
    calls: dict[str, int] = {}
    no_call = 0
    for slug, user, expected in cases:
        if expected is None:
            no_call += 1
        else:
            calls[expected] = calls.get(expected, 0) + 1
    print(f"总计 {len(cases)} 条 · 调工具 {len(cases) - no_call} · 不调 {no_call}")
    for name, n in sorted(calls.items(), key=lambda kv: -kv[1]):
        print(f"  {name:24s} {n:3d}")
