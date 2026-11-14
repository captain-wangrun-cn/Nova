"""把多个模型的 chat 输出配成匿名乱序对，供用户盲评（人工语气验收）。"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
from collections import defaultdict

REPO = pathlib.Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="chat 盲评配对生成")
    parser.add_argument("--outputs", type=pathlib.Path, nargs="+", required=True)
    parser.add_argument("--out", type=pathlib.Path,
                        default=REPO / "data/eval/chat-blind-pairs.jsonl")
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()

    by_probe: dict[str, dict[str, str]] = defaultdict(dict)
    for path in args.outputs:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            by_probe[str(r["id"])][str(r["tag"])] = str(r["output"])

    rng = random.Random(args.seed)
    tags = sorted({t for m in by_probe.values() for t in m})
    pairs = []
    for pid in sorted(by_probe):
        model_map = by_probe[pid]
        if len(model_map) < 2:
            continue
        keys = sorted(model_map)
        rng.shuffle(keys)
        rows = [{"label": chr(ord("A") + i), "tag": k, "output": model_map[k]}
                for i, k in enumerate(keys)]
        pairs.append({"id": pid, "options": rows})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} 题 × {len(tags)} 模型（标签已乱序）-> {args.out}")
    print("标签对照（评完再看）:", {chr(ord('A') + i): t for i, t in enumerate(tags)})


if __name__ == "__main__":
    main()
