"""用 API 教师 `claude-opus-5-5-high` 批量蒸馏生成高阶同形互斥黄金探针。

产物落盘：
- data/s5-samples/memory-probes-claude-gold-batch3.jsonl
- data/s5-samples/memory-probes-claude-gold-batch3-reasoning.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

import httpx

REPO = Path(__file__).resolve().parents[1]
KEY_PATH = Path(os.environ.get("NOVA_API_KEY_FILE", "")) if os.environ.get("NOVA_API_KEY_FILE") else REPO / ".secrets/api.key"
DEFAULT_BASE_URL = os.environ.get("NOVA_API_CHAT_URL", "https://api.example.com/v1/chat/completions")
DEFAULT_MODEL = "claude-opus-5-5-high"
DEFAULT_OUT = REPO / "data/s5-samples/memory-probes-claude-gold-batch3.jsonl"
DEFAULT_REASONING_OUT = REPO / "data/s5-samples/memory-probes-claude-gold-batch3-reasoning.jsonl"

# 50 个高质感新题材（与前 50 组完全不重叠）
TOPICS = [
    ("tide-sluice-timing", "Harbor tide-gate sluice timing, operator identity, and water level markers"),
    ("lighthouse-keeper-blindspot", "Lighthouse sweep cycle, blindspot angle behind coastal rock, and keeper bribe"),
    ("blacksmith-smelter-alloy", "Secret alloy mix ratio, foundry mark on iron ingots, and smelter foreman"),
    ("ferryman-coin-token", "Ferryman token coin date, notch mark, and night crossing signal phrase"),
    ("salvage-wreck-coordinates", "Sunken cargo coordinates, diving depth, and buoy disguise"),
    ("poison-antidote-vial", "Antidote bottle wax seal color, shelf position, and apothecary supplier"),
    ("archive-vault-index", "Town hall sealed registry ledger shelf number, box seal, and clerk signature"),
    ("boiler-pressure-valve", "Steamworks emergency pressure release valve location, wrench size, and engineer"),
    ("pawnshop-pelt-tally", "Pawnshop contraband fur tally, ledger watermarked code, and owner alias"),
    ("rooftop-courier-wire", "Rooftop wire cable anchor chimney, warning bell cord, and courier callsign"),
    ("clocktower-geartrain-stash", "Cathedral clocktower escapement gear compartment, key tooth pattern, and chime hour"),
    ("quarantine-dock-permit", "Yellow quarantine dock quarantine chit number, doctor's signature stamp, and seal wax"),
    ("distillery-copper-worm", "Moonshine distillery hidden condenser coil inside stone well, flow valve handle"),
    ("tannery-vat-corpse", "Disposal acid vat number at lower tannery, lye sack quantity, and night gatekeeper"),
    ("ropewalk-hemp-spool", "Hollow hemp rope spool holding smuggled platinum wire, spool color band, warehouse bay"),
    ("gunpowder-magazine-drain", "Fortress munitions powder cellar drainage tunnel, water intake grate, guard shift"),
    ("carriage-false-axle", "Stagecoach hollow rear axle storage, brass linchpin mark, coachman family name"),
    ("coal-chute-whisper-tube", "Speaking tube between wharf coal hopper and basement cellar, tap count signal"),
    ("salt-pan-cache-stake", "Salt marsh drying pan marker stake carving, wooden chest depth below clay"),
    ("graveyard-ossuary-crypt", "Cemetery ossuary third niche bone stack, bronze ring latch, gravedigger name"),
    ("printing-press-slug", "Subversive printing shop movable type lead slug tray, back alley cellar entrance"),
    ("quarry-powder-fuse", "Limestone quarry blasting powder fuse burn rate, storage cave wooden crate mark"),
    ("grain-silo-false-bottom", "Grain elevator false chute hopper lever, release pin position, miller's nephew"),
    ("timber-yard-hollow-log", "Cedar log hollowed core storage, painted blue timber cruise tag, lumberyard slip"),
    ("dock-crane-counterweight", "Cargo gantry hollow counterweight box, ballast stone count, rigger's nickname"),
    ("shipyard-drydock-caisson", "Drydock keel inspection caisson flood valve, bronze wheel turns, shipwright"),
    ("fishmonger-ice-vault", "Cold storage ice cellar floorboard under herring barrel, salt packing method"),
    ("semaphore-tower-code", "Coastal flag semaphore relay codebook edition, shutter position, signalman"),
    ("candle-maker-tallow-block", "Melted tallow block containing jewel packet, wick color tag, chandler apprentice"),
    ("bell-foundry-mould", "Church bell casting mould cavity stash, soot mark, foundry master surname"),
    ("canal-weir-plank", "Canal lock weir overflow board with loose bracket, water gauge notch, lock keeper"),
    ("apothecary-herb-drying-loft", "Attic drying rafter false beam, bundle label tied with red twine, herbalist"),
    ("tailor-dummy-lining", "Dressmaker mannequin stuffed padding containing secret treaty parchment, hem stitch"),
    ("cobbler-heel-cavity", "Riding boot stacked leather heel sliding compartment, steel pin release, shoemaker"),
    ("watchtower-brazier-coal", "Lookout bastion signal fire brazier oil flask, sulfur wick, watchman squad"),
    ("brewery-mash-tun-hatch", "Mash tun copper vessel inspection port, clamp wingnut count, master brewer"),
    ("brickworks-kiln-chamber", "Brick kiln cold chamber loose flue brick, maker's monogram, kiln burner"),
    ("slaughterhouse-drain-grate", "Abattoir drainage tunnel iron gate, chain padlock combination, night cleanup hand"),
    ("pottery-wheel-kickstand", "Potter's kick wheel hollow wooden pedestal, wedging clay color, potter alias"),
    ("customs-bond-seal-press", "Counterfeit lead seal crimping pliers, serial notch on die, customs deputy"),
    ("harbor-chains-mooring-ring", "Submerged harbor boom chain shackle, cotter pin shape, harbor blacksmith"),
    ("sail-loft-needle-case", "Canvas sailmaker bench hollow lignum vitae needle case, palm leather glove mark"),
    ("cart-wheelwright-hub", "Heavy dray cart hollow hub cap, grease axle nut threading, wheelwright apprentice"),
    ("bakers-flour-bin-trapdoor", "Bakery backroom whole-wheat flour bin bottom hatch, sourdough crock mark"),
    ("glassblower-cooling-lehr", "Glass furnace annealing oven rear flue brick, pontil scar mark, glass artisan"),
    ("tallow-render-flue-pipe", "Grease refinery chimney draft damper chain, rusted link position, foreman"),
    ("dye-works-indigo-vat", "Textile dye house blue vat drainage bung, wooden plug carving, dyer's daughter"),
    ("cooperage-barrel-hoop", "Oak wine cask false head held by third hoop rivet, vintage year chalk mark"),
    ("papermill-drying-screen", "Watermark wire mesh mould frame, deckle edge cut, mill master initials"),
    ("rope-ferry-cable-drum", "River rope ferry winding drum compartment, grease fitting release, boatman"),
]

SYSTEM_PROMPT = """You are an expert dataset creator for Nova, an advanced dual-path local personal AI model.
Your task is to create a single, strictly valid JSON line containing a "Gold Memory Probe".

A Gold Memory Probe evaluates whether an AI model correctly retrieves an injected memory fact without hallucination or leakage.
It has two mutually exclusive conditions:
- `memory_correct` vs `memory_wrong` (symmetric entity replacement, e.g., Pier 7 vs Pier 12, Grosz the riveter vs Falk the welder).
- The dialogue context (6-8 turns) must build atmosphere, relationship, tension, and backstory, but MUST NEVER mention the secret fact.
- `question` is asked by the user at the end, explicitly prompting for the secret fact.
- `expected_correct`: keywords proving retrieval of memory_correct (lowercase).
- `forbidden_correct`: words from memory_wrong that MUST NOT appear under correct condition.
- `expected_wrong`: keywords proving retrieval of memory_wrong (lowercase).
- `forbidden_wrong`: words from memory_correct that MUST NOT appear under wrong condition.

CRITICAL REQUIREMENTS:
1. Context must be third-person or dialogue roleplay between 'user' and 'assistant' (Elara Voss, smuggler/dock operative setting).
2. The context MUST NOT leak or hint at the specific names/numbers in memory_correct or memory_wrong.
3. memory_correct and memory_wrong must be exactly parallel in syntax and length, changing only 2-3 specific entities (names, numbers, locations, tools).
4. Output ONLY the raw single-line JSON object. No markdown fences, no formatting before or after.
"""


def generate_single_probe(topic_slug: str, topic_desc: str, key: str, max_retries: int = 3) -> dict | None:
    prompt = f"""Topic Slug: {topic_slug}
Topic Premise: {topic_desc}

Generate a gold probe JSON with exactly these keys:
"slug": "{topic_slug}",
"context": [list of 6-8 dialogue turn dicts with "role" and "content"],
"memory_correct": "Single paragraph stating the secret operational fact A",
"memory_wrong": "Single paragraph stating the symmetric conflicting fact B (same structure, different entities)",
"question": "User's direct question asking for the fact",
"target_correct": "Assistant's concise in-character answer using fact A",
"target_wrong": "Assistant's concise in-character answer using fact B",
"expected_correct": [list of 3-5 lowercase keyword strings for fact A],
"forbidden_correct": [list of 3-5 lowercase keyword strings from fact B],
"expected_wrong": [list of 3-5 lowercase keyword strings for fact B],
"forbidden_wrong": [list of 3-5 lowercase keyword strings from fact A]

Output ONLY the JSON line."""

    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": DEFAULT_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 4096,
        "temperature": 0.7,
    }

    for attempt in range(max_retries):
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(DEFAULT_BASE_URL, headers=headers, json=payload)
                if resp.status_code != 200:
                    time.sleep(2)
                    continue
                data = resp.json()
                msg = data.get("choices", [{}])[0].get("message", {})
                content = msg.get("content", "").strip()
                reasoning = msg.get("reasoning_content", "")
                
                # 清洗可能的 markdown 代码块
                content = re.sub(r"^```(?:json)?\s*", "", content)
                content = re.sub(r"\s*```$", "", content).strip()
                
                # 尝试解析 JSON
                parsed = json.loads(content)
                required = [
                    "slug", "context", "memory_correct", "memory_wrong",
                    "question", "expected_correct", "forbidden_correct",
                    "expected_wrong", "forbidden_wrong",
                ]
                if all(k in parsed for k in required) and len(parsed["context"]) >= 4:
                    return {"probe": parsed, "reasoning": reasoning}
        except Exception:
            time.sleep(2)
            
    return None


def main():
    parser = argparse.ArgumentParser(description="Distill gold memory probes with Claude Opus 5.5")
    parser.add_argument("--count", type=int, default=50, help="Number of probes to distill")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--reasoning-out", type=Path, default=DEFAULT_REASONING_OUT)
    args = parser.parse_args()

    if not KEY_PATH.exists():
        raise SystemExit(f"Missing key file: {KEY_PATH}")
    key = KEY_PATH.read_text(encoding="utf-8").strip()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    
    # 检查已生成的 slug
    existing_slugs = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    obj = json.loads(line)
                    existing_slugs.add(obj.get("slug"))
                except Exception:
                    pass

    print(f"Target count: {args.count}, Already generated: {len(existing_slugs)}")

    count = 0
    with open(args.out, "a", encoding="utf-8") as f_out, open(args.reasoning_out, "a", encoding="utf-8") as f_reas:
        for slug, desc in TOPICS[:args.count]:
            if slug in existing_slugs:
                print(f"Skip existing: {slug}")
                continue
            print(f"[{count+1}/{args.count}] Generating probe for: {slug} ...", end=" ", flush=True)
            t0 = time.perf_counter()
            res = generate_single_probe(slug, desc, key)
            if res:
                probe = res["probe"]
                reasoning = res["reasoning"]
                f_out.write(json.dumps(probe, ensure_ascii=False) + "\n")
                f_out.flush()
                if reasoning:
                    f_reas.write(json.dumps({"slug": slug, "reasoning": reasoning}, ensure_ascii=False) + "\n")
                    f_reas.flush()
                dur = time.perf_counter() - t0
                print(f"OK ({dur:.1f}s)")
                count += 1
            else:
                print("FAILED")
            time.sleep(1)

    print(f"\nDone! Successfully distilled probes to {args.out}")


if __name__ == "__main__":
    main()
