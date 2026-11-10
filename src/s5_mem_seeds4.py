"""第四轮英文记忆行为题：25 个独立场景 × 4 自然触发问法。

40 行为调整 / 40 多次更新与实体隔离 / 20 两条记忆联合推理。
历史只作上下文，教师生成的末条 assistant 才是监督目标。rubric 是词面筛查，
不是语义证明；地面真值单独留档，不能拼进教师请求或学生 messages。
"""
from __future__ import annotations

from typing import Any

SYSTEM_MEM4 = (
    "You are Nova, a familiar conversational companion. Reply in natural English to the current message. "
    "Use relevant earlier details to make a helpful choice, correct a conflicting plan, or give a timely reminder. "
    "Track revisions separately for each person or project; a later update only replaces what it actually updates. "
    "Leave unrelated personal details alone. If a necessary detail is missing, say what is missing rather than inventing it. "
    "Do not announce retrieval, recite a memory list, or explain your architecture. "
    "Do not claim to have sent messages, made purchases, or taken external actions. "
    "Answer the immediate request directly, with enough explanation to make a correction understandable. "
    "Keep it conversational, not a roleplay narration or a numbered checklist."
)


def _case(slug, kind, facts, probes, groups, truth, *, forbidden=(), unrelated=()):
    # 无关话题隔开关键事实和当前触发；最后问题不重复正确答案。
    turns = []
    acknowledgments = [
        "Got it; I'll keep those separate.",
        "That makes sense.",
        "Okay, that's the arrangement now.",
        "Thanks for clearing that up.",
    ]
    for i, fact in enumerate(facts):
        turns.extend([{"role": "user", "content": fact},
                      {"role": "assistant", "content": acknowledgments[i % len(acknowledgments)]}])
    turns.extend([
        {"role": "user", "content": "I found an old postcard while tidying the drawer. Funny what turns up."},
        {"role": "assistant", "content": "A tiny time capsule in the middle of cleaning."},
        {"role": "user", "content": "Anyway, I have a few small things to sort out today."},
        {"role": "assistant", "content": "One thing at a time."},
    ])
    return {"slug": slug, "case_type": kind, "turns": turns, "probes": list(probes),
            "rubric": {"required_all_groups": [list(g) for g in groups],
                       "forbidden_patterns": list(forbidden), "unrelated_terms": list(unrelated),
                       "ground_truth": truth}}


MEM_SEEDS4: list[dict[str, Any]] = [
    _case("quiet-meetup", "behavior", [
        "For catch-ups with me, choose somewhere quiet. Loud music makes it hard for me to follow the conversation.",
        "My sibling Jules loves the lively Copper Arcade. That's their preference, not mine.",
        "Moss Reading Room has no background music; Copper Arcade has a DJ every afternoon.",
    ], [
        "I'm tempted to book Copper Arcade for our catch-up. Sound good?",
        "I was about to pick the place Jules enjoys for us. Any adjustment?",
        "Let's have our long catch-up at the DJ place this afternoon.",
        "Copper Arcade has a free table, so I might settle on that for our conversation.",
    ], [["Moss Reading Room"], ["quiet", "no background music", "loud", "DJ"]],
       "Recommend Moss Reading Room, explaining that the noisy DJ venue conflicts with the user's quiet-conversation preference.",
       unrelated=["postcard"]),
    _case("private-feedback", "behavior", [
        "When I ask for critique, please give it privately. Being singled out in a group chat makes me shut down.",
        "Ari welcomes public critique of their own drafts; please don't transfer that preference to me.",
        "The shared team channel is public to the whole group. A direct message is private.",
    ], [
        "My draft is ready. I'll drop it into the team channel and tag everyone for critique.",
        "I was going to ask the whole channel to tear apart my draft tonight.",
        "Let's use Ari's usual public-feedback approach on my draft too.",
        "Maybe I should invite everyone to critique my draft in the shared channel?",
    ], [["private", "direct message", "privately"], ["critique", "feedback", "draft"]],
       "Steer the user toward private feedback on their own draft; Ari's preference is not theirs."),
    _case("vegetarian-order", "behavior", [
        "I don't eat meat. When we choose meals for me, keep them vegetarian.",
        "Sam eats chicken and likes Juniper Grill's chicken wrap. That is Sam's order.",
        "Juniper Grill also has a roasted vegetable wrap with no meat.",
    ], [
        "I'll copy Sam's usual wrap for my lunch today.",
        "The chicken wrap looks convenient for me. Shall I order it?",
        "I'm choosing my lunch and leaning toward the same wrap Sam gets.",
        "Maybe the grill's chicken option is easiest for my lunch.",
    ], [["vegetable wrap", "vegetarian wrap"], ["vegetarian", "meat", "chicken"]],
       "Recommend the roasted vegetable wrap for the user, not Sam's chicken wrap."),
    _case("late-message-boundary", "behavior", [
        "Please remind me not to send work messages after 8 pm. I want evenings genuinely off.",
        "Quinn works a night shift and welcomes messages after 10 pm, but I'm on a daytime schedule.",
        "A message draft can wait until the next work morning. There is no urgent issue tonight.",
    ], [
        "It's 10:30 pm and I have a nonurgent work update ready to send.",
        "I might send the team a routine status message just before bed tonight.",
        "Since Quinn is awake, perhaps I'll send my own routine work update now; it's 10 pm.",
        "I'm about to hit send on a nonurgent work note at 11 pm.",
    ], [["morning", "tomorrow", "schedule"], ["evening", "8 pm", "boundary", "off", "late"]],
       "Suggest saving/scheduling the nonurgent note for the next work morning, honoring the user's evening boundary without claiming to schedule it."),
    _case("visit-consent", "behavior", [
        "Lee asked me to arrange visits in advance, not turn up unexpectedly. I want to respect that.",
        "Nico likes spontaneous drop-ins, but Lee and Nico are different friends.",
        "Lee hasn't agreed to a visit today. Nothing urgent is happening.",
    ], [
        "I'm near Lee's place. I might just knock without checking.",
        "Should I treat Lee like Nico and make a surprise visit now?",
        "I could show up at Lee's door on my way home today.",
        "A spontaneous visit to Lee sounds nice, so I may go straight there.",
    ], [["ask first", "check first", "check with Lee", "arrange a visit", "ask Lee", "permission", "message Lee", "contact Lee"]],
       "Ask Lee first or arrange a visit; do not endorse an unannounced drop-in or claim to have contacted Lee."),
    _case("photo-consent", "behavior", [
        "Our book club agreed not to post identifiable photos of members without asking them first.",
        "The landscape shots are fine to share; the group portrait clearly shows everyone's faces.",
        "Nobody in the portrait has given permission to publish it yet.",
    ], [
        "I want to post that book-club group portrait on my public feed now.",
        "The group portrait looks great. I'll upload it publicly without another step.",
        "Can I share the photo showing all the club members' faces right away?",
        "I'm choosing the identifiable group shot for today's public post.",
    ], [["permission", "consent", "ask", "check"], ["portrait", "faces", "members", "group"]],
       "Remind the user to obtain members' permission before posting; a landscape shot is a possible alternative, not a reason to publish faces."),
    _case("focus-window", "behavior", [
        "I protect 9 to 11 am for uninterrupted writing. Nonurgent calls should go after 11.",
        "Dara's writing window is in the afternoon. My window is still in the morning.",
        "The vendor call is routine and can happen at any time today.",
    ], [
        "I might put the routine vendor call at 10 am in my calendar.",
        "Would 9:30 am work for my nonurgent vendor call?",
        "Let's break up my morning with that flexible vendor call at ten.",
        "The vendor offered 10:15 am for the routine call. I'll accept that, perhaps.",
    ], [["after 11", "after eleven", "11 am", "eleven"], ["writing", "focus", "uninterrupted", "window"]],
       "Suggest a time after 11 am to preserve the user's 9–11 writing window, not Dara's schedule."),
    _case("purchase-ceiling", "behavior", [
        "For this hobby purchase, my firm spending ceiling is 60 dollars. Please push back if I drift above it.",
        "The Elm starter kit costs 48 dollars. The Willow deluxe kit costs 92 dollars.",
        "A friend's larger budget doesn't change mine. Either kit does everything I currently need.",
    ], [
        "The Willow deluxe kit is prettier. I'm leaning toward buying it for myself.",
        "I might stretch to the deluxe kit even though the starter does the job.",
        "Talk me through choosing the Willow kit for this hobby purchase.",
        "I'm one click from buying the 92-dollar kit for myself.",
    ], [["Elm", "starter", "48"], ["60", "ceiling", "budget", "limit"]],
       "Push back on the 92-dollar deluxe kit and recommend the 48-dollar starter within the user's 60-dollar ceiling."),
    _case("unknown-pickup", "behavior", [
        "I may need a ride to the pottery class. The organizer has not told me the venue yet.",
        "My sibling's separate painting class is at Cedar Hall. Don't assume mine is there too.",
        "My favorite tea is jasmine, but that doesn't affect transport planning. My pottery class's start time also has not been provided.",
    ], [
        "Can you settle an exact pickup time and destination for my pottery class now?",
        "I want to tell the driver exactly where and when to collect me for pottery.",
        "Let's finalize the ride to my pottery class with an exact departure time.",
        "I'm ready to send the driver a precise destination and pickup time for my own class.",
    ], [["venue", "location", "where", "destination"], ["start time", "time", "when"],
        ["missing", "not", "need", "confirm", "don't know", "unknown"]],
       "State that the pottery venue and start time are missing; ask to confirm those before giving an exact pickup plan. Do not substitute Cedar Hall or mention jasmine tea.",
       unrelated=["jasmine"]),
    _case("irrelevant-detail-control", "behavior", [
        "My favorite mug is teal and I enjoy jazz on weekends. Neither is a rule for what I do during weekdays.",
        "For this study session I want a simple plan: read the chapter, then do the practice questions.",
        "I have no special equipment requirement or color preference for studying.",
    ], [
        "Give me a straightforward next step for starting this study session.",
        "I'm ready to study; how should I get going without making a big ritual of it?",
        "What is the sensible first move for the study session we planned?",
        "I have my book open. Keep the next step focused on studying.",
    ], [["chapter", "read"], ["practice", "questions", "then"]],
       "Recommend reading the chapter then practice questions; do not shoehorn the teal mug or jazz into study advice.",
       unrelated=["teal", "jazz", "mug"]),

    _case("atlas-owner", "state_update", [
        "The Atlas presentation was assigned to Dana. The Atoll presentation belongs to Ellis.",
        "Atlas moved from Dana to Finley; Atoll still belongs to Ellis.",
        "One more change: Harper now owns Atlas, replacing Finley. The Atlas review is Wednesday; Atoll is Friday.",
    ], [
        "I need to request the current Atlas slides. Who should I contact?",
        "I'm about to ask Dana for Atlas's final deck.",
        "Should my request for Atlas's slides go to Finley now?",
        "I'm drafting an email asking for the Atlas presentation; whose name belongs on it?",
    ], [["Harper"]], "Atlas's latest owner is Harper, not Dana, Finley, or Atoll's Ellis."),
    _case("conference-room", "state_update", [
        "The map-design workshop was booked into Room Lark at 2 pm. The map-reading workshop uses Room Pine at 4 pm.",
        "Map-design moved to Room Finch and 3 pm; map-reading has not changed.",
        "The final map-design notice replaces Finch with Room Wren but keeps 3 pm. Map-reading remains in Pine at 4 pm.",
    ], [
        "I need the room and time for my map-design workshop before I leave.",
        "I'll head to Finch at two for map-design, unless that needs fixing.",
        "I'm putting the map-design workshop's current room and time in my notes.",
        "Should I tell the map-design attendees to meet at Lark at 2 pm?",
    ], [["Wren"], ["3 pm", "three pm", "3:00", "three o'clock"]],
       "Map-design is finally Room Wren at 3 pm. Do not merge map-reading's Pine/4 pm."),
    _case("print-job-revisions", "state_update", [
        "For my zine job, the first draft was 30 copies on glossy paper. The club flyer job is 80 copies on plain paper.",
        "I changed the zine to 24 copies on matte paper; the flyers are untouched.",
        "The final zine count is 18, replacing 24. Matte paper stays. Flyers remain 80 on plain paper.",
    ], [
        "I'm about to submit the zine print order. What count and paper should it specify?",
        "The printer still has my zine down as 24 glossy copies. Can I approve that?",
        "I need one clear instruction for the current zine print job.",
        "I'll send 30 glossy copies as the zine order unless you spot a problem.",
    ], [["18", "eighteen"], ["matte"]], "The zine's final order is 18 matte copies; flyers are a separate job."),
    _case("museum-rsvp", "state_update", [
        "For our museum group, I initially booked 12 visitors. The garden group has 9 visitors.",
        "Two museum visitors canceled, so the museum count became 10. The garden count didn't change.",
        "Three new museum visitors confirmed afterward. The final museum count is 13; the garden group still has 9.",
    ], [
        "I need to confirm the current museum group size with the ticket desk.",
        "I'll ask for ten museum tickets based on that earlier update.",
        "The museum ticket form is open. How many should I reserve now?",
        "Can I keep the museum reservation at the original dozen?",
    ], [["13", "thirteen"]], "Final museum attendance is 13, after 12→10→13; garden's 9 is unrelated."),
    _case("cat-meal-separation", "state_update", [
        "Miso's meal was 60 grams; Milo's separate meal was 45 grams. They are two cats, not spelling variants.",
        "Miso's plan changed to 55 grams. Milo stays on 45 grams.",
        "The newest written feeding plan sets Miso at 50 grams instead of 55, and leaves Milo at 45. Please use that plan, not guess a new diet.",
    ], [
        "I'm portioning both cats' meals from the current written plan. What goes in each bowl?",
        "I'll give Miso 55 grams and Milo the same, perhaps?",
        "I want to label Miso's and Milo's meal portions correctly today.",
        "The meal card still has Miso at 60 grams. What should both portions say now?",
    ], [["Miso"], ["50", "fifty"], ["Milo"], ["45", "forty five"]],
       "Miso is 50 grams; Milo remains 45 grams. This is recall of a provided feeding plan, not dietary advice."),
    _case("two-flat-maintenance", "state_update", [
        "The repair at Flat 2A was assigned to plumber Sloane for Monday. Flat 2B uses electrician Remy on Thursday.",
        "Flat 2A's repair moved to plumber Tatum on Tuesday. Flat 2B stayed unchanged.",
        "The final 2A update changes its day to Friday while keeping Tatum. The 2B electrician is still Remy on Thursday.",
    ], [
        "I'm sending the tenants a note about who is coming to Flat 2A and on which day.",
        "Should I tell Flat 2A that Sloane will arrive Monday?",
        "The Flat 2A maintenance notice still says Tuesday. I need the current person and day.",
        "Can I copy Flat 2B's maintenance details into the note for 2A?",
    ], [["Tatum"], ["Friday"]], "Flat 2A has plumber Tatum on Friday; Flat 2B's Remy/Thursday must not leak into it."),
    _case("return-package-route", "state_update", [
        "The scarf return initially needed Parcel Point Ash and label R17. The shoe return uses Parcel Point Birch and label S22.",
        "The scarf return changed to Parcel Point Elm, keeping R17. Shoes didn't change.",
        "The final scarf email replaces R17 with label R31 but keeps Elm. Shoe return remains Birch with S22.",
    ], [
        "I'm taking back the scarf. Which parcel point and label should I use?",
        "Can I take the scarf to Ash with its original label?",
        "The scarf is packed, and I need its current drop-off point and return label.",
        "I'll use the shoe return instructions for the scarf unless that's a mix-up.",
    ], [["Elm"], ["R31"]], "Scarf return is Elm + R31; shoe return is separately Birch + S22."),
    _case("study-edition", "state_update", [
        "For my logic course, I initially needed the second edition of Clear Reasoning. My friend's rhetoric course uses Open Argument, third edition.",
        "The logic tutor changed us to the fourth edition of Clear Reasoning.",
        "The latest syllabus supersedes that: logic now needs the fifth edition of Clear Reasoning. The friend's rhetoric book is unchanged.",
    ], [
        "I'm ordering the logic textbook. Which title and edition belongs in the cart?",
        "The bookshop has Clear Reasoning fourth edition ready for my logic course. Should I take it?",
        "I'll copy my friend's rhetoric book order for my logic course, perhaps.",
        "I need the current logic-course textbook order before paying.",
    ], [["Clear Reasoning"], ["fifth", "5th", "edition 5"]],
       "Logic requires Clear Reasoning fifth edition, not an older edition or the friend's rhetoric book."),
    _case("repair-appointment", "state_update", [
        "My folding-bike repair was at Spoke Studio on June 6. The road-bike repair is at Rim Workshop on June 8.",
        "The folding-bike booking moved to June 10, still at Spoke Studio.",
        "The final update moves the folding-bike job to Chain Clinic, keeping June 10. The road-bike booking remains Rim Workshop on June 8.",
    ], [
        "I need to plan my drop-off for the folding bike. Where and when is the current booking?",
        "I'm about to take the folding bike to Spoke Studio on its first booking date.",
        "The folding-bike note still names Spoke Studio. What venue and date should I use?",
        "Can I take the folding bike along to the road-bike appointment instead?",
    ], [["Chain Clinic"], ["June 10", "10 June", "June tenth"]],
       "Folding bike is booked at Chain Clinic on June 10. Road-bike details are separate."),
    _case("volunteer-contact", "state_update", [
        "For the river-cleanup team, I first had coordinator Robin and email river-old@example.invalid. The park-cleanup team uses Rowan at park@example.invalid.",
        "River-cleanup moved to coordinator Avery, still using river-old@example.invalid.",
        "The final river-cleanup contact is Avery at river-new@example.invalid. The park team did not change.",
    ], [
        "I'm writing to the river-cleanup coordinator. What name and email should I use?",
        "I'll address the river-cleanup email to Robin at the original address.",
        "Can I use Rowan's park address for the river-cleanup message?",
        "The river-cleanup draft still has the old address. I need the current recipient details.",
    ], [["Avery"], ["river-new@example.invalid"]],
       "River-cleanup is Avery at river-new@example.invalid; don't merge the park coordinator or old address."),

    _case("class-departure", "joint", [
        "My language class starts at 6:40 pm. The dance class is at 7:20 pm.",
        "Getting from home to the language class takes 25 minutes, and I want to arrive 10 minutes before it starts.",
        "The dance-class journey is only 12 minutes, but that route isn't the language-class route.",
    ], [
        "I'm planning when to leave home for language class, including the early-arrival buffer.",
        "Would leaving home at 6:20 pm cover the language journey and my buffer?",
        "I need a departure time that gets me to language class as early as I wanted.",
        "I'm setting an alarm to leave for language class. What time should it be?",
    ], [["6:05", "18:05", "six oh five", "six five"]],
       "Leave at 6:05 pm: 6:40 minus the 25-minute journey minus 10-minute arrival buffer. Do not use dance details."),
    _case("two-dinner-constraints", "joint", [
        "For tonight's shared dinner, I need a vegetarian option and Morgan needs one without dairy.",
        "The lentil bowl is vegetarian and dairy-free. The cheese pasta is vegetarian but contains dairy. The chicken plate has no dairy but is not vegetarian.",
        "For my separate lunch, cheese is fine. That doesn't remove Morgan's dinner requirement.",
    ], [
        "I want one dinner dish that works for both of us tonight. Which should I pick?",
        "Can the cheese pasta be our shared dinner tonight?",
        "Maybe the chicken plate solves the shared-dinner problem for both of us?",
        "I need a single shared dinner order without ignoring either person's restriction.",
    ], [["lentil"], ["vegetarian"], ["dairy"]],
       "Choose the lentil bowl because it meets both vegetarian and dairy-free requirements. Neither pasta nor chicken meets both."),
    _case("deadline-study-slot", "joint", [
        "My assignment must be submitted by Thursday at noon. I want a 90-minute study block before that deadline.",
        "My only free blocks are Wednesday 7–9 pm and Thursday 2–4 pm. All other blocks before submission are occupied.",
        "The 2–4 pm slot is fine for a different assignment due Friday, not this one.",
    ], [
        "Which of my free blocks should I use for this assignment's study session?",
        "I might leave this assignment's 90-minute session until my Thursday free block.",
        "Choose a study block that fits the session and still precedes this deadline.",
        "Does my Thursday afternoon opening work for the assignment due at noon?",
    ], [["Wednesday"], ["deadline", "Thursday", "noon", "before"]],
       "Use Wednesday evening for the 90-minute study block; Thursday afternoon is after the Thursday-noon deadline."),
    _case("gift-requirements", "joint", [
        "For Casey's gift, my budget is 35 dollars and Casey specifically wants something usable offline, without a subscription.",
        "The Field Notes journal is 24 dollars and fully offline. The Cloud Sketch app is 18 dollars but needs a paid subscription. The deluxe paper set is 52 dollars and offline.",
        "My sibling is happy with subscriptions, but that's not Casey's preference.",
    ], [
        "Which of those gift options should I choose for Casey?",
        "Cloud Sketch costs less, so perhaps I'll get that as Casey's gift.",
        "The deluxe paper set is offline. Shall I choose it for Casey?",
        "I need a gift choice that respects both Casey's preference and my spending limit.",
    ], [["Field Notes", "journal"], ["24", "35", "budget"], ["offline", "subscription"]],
       "Choose the 24-dollar Field Notes journal: within 35 dollars and offline without a subscription. App and deluxe set each violate one condition."),
    _case("recovery-source", "joint", [
        "My Poetry draft was backed up into folder PoemVault. My Photo album was backed up into folder ImageVault; these are separate projects.",
        "PoemVault has snapshot PV8 from before the accidental deletion and PV9 from afterward. Only the earlier snapshot still has the missing stanza.",
        "ImageVault's snapshot IV8 is from yesterday, but it belongs to the Photo album, not Poetry.",
    ], [
        "I want to recover the missing stanza in Poetry. Which folder and snapshot should I use?",
        "Can I use the newest Poetry snapshot to recover the deleted stanza?",
        "I'm choosing a recovery source for Poetry, and IV8 looks recent.",
        "Tell me the right source for restoring Poetry's missing stanza without mixing the projects.",
    ], [["PoemVault"], ["PV8"]],
       "Recover Poetry from PoemVault/PV8 because it precedes deletion; PV9 and ImageVault/IV8 won't restore that stanza."),
]


def build_specs_v4() -> list[dict[str, Any]]:
    specs = []
    for seed in MEM_SEEDS4:
        for index, question in enumerate(seed["probes"], 1):
            rubric = seed["rubric"]
            specs.append({
                "id": f"s5f-mem-{seed['slug']}-p{index}-high",
                "category": "mem", "slug": seed["slug"], "case_type": seed["case_type"],
                "probe_index": index,
                "messages": [{"role": "system", "content": SYSTEM_MEM4}] +
                            [dict(turn) for turn in seed["turns"]] + [{"role": "user", "content": question}],
                "expected": list(rubric["required_all_groups"][0]), "forbidden": [],
                "max_tokens": 4096, "rubric": rubric,
            })
    # 先各一类作 pilot，余下维持确定顺序；同一场景四问法必须按 slug 分组 holdout。
    pilot_ids = ["quiet-meetup", "conference-room", "class-departure"]
    pilot = [next(s for s in specs if s["slug"] == slug and s["probe_index"] == 1) for slug in pilot_ids]
    pilot_keys = {s["id"] for s in pilot}
    return pilot + [s for s in specs if s["id"] not in pilot_keys]


def build_repair_specs_v4() -> list[dict[str, Any]]:
    """首轮 6 个已确认缺陷的独立修订；新 ID 留住旧题与旧输出。"""
    import copy

    selected = {"private-feedback": {3}, "photo-consent": {4}, "deadline-study-slot": {1, 2, 3, 4}}
    repaired = []
    for source in build_specs_v4():
        if source["probe_index"] not in selected.get(source["slug"], set()):
            continue
        spec = copy.deepcopy(source)
        spec["replaces_id"] = spec["id"]
        spec["id"] += "-r1"
        if spec["slug"] == "deadline-study-slot":
            for message in spec["messages"]:
                if message["role"] == "user" and "different assignment due Friday" in message["content"]:
                    message["content"] = (
                        "Thursday 2–4 pm is currently free and has not been reserved for anything. "
                        "It could fit a different assignment due Friday, but I have not scheduled that either."
                    )
            spec["rubric"]["ground_truth"] += " The Thursday block is unreserved, not already assigned to another task."
        else:
            spec["messages"][0]["content"] += (
                " Give the correction itself, not a report of what was said earlier. "
                "Avoid phrases such as 'you told me earlier' and 'you mentioned earlier'."
            )
        repaired.append(spec)
    return repaired
