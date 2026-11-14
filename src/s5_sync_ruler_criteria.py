"""自然化文件判据同步：三形展开晚于自然化启动，从新 specs 逐条覆盖判据后全量重校验。"""

from __future__ import annotations

import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import s5_ruler_hard_seeds as seeds  # noqa: E402

SPEC_PATH = REPO / "data/s5-samples/memory-probes-hard-specs.jsonl"
NAT_PATH = REPO / "data/s5-samples/memory-probes-hard-natural.jsonl"
FIELDS = ("expected_correct", "forbidden_correct", "expected_wrong", "forbidden_wrong")


def main() -> None:
    specs = {json.loads(l)["slug"]: json.loads(l)
             for l in SPEC_PATH.read_text(encoding="utf-8").splitlines() if l.strip()}
    rows = [json.loads(l)
            for l in NAT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    # 重跑追加会造成同 slug 多行；按 slug 保留最后一条
    last: dict[str, dict] = {}
    for r in rows:
        last[r["slug"]] = r
    probes = [last[slug] for slug in specs]
    assert len(probes) == 45, f"条数不齐: unique={len(last)} specs={len(specs)}"

    changed = 0
    for p in probes:
        sp = specs[p["slug"]]
        for field in FIELDS:
            if p[field] != sp[field]:
                p[field] = sp[field]
                changed += 1

    seeds.validate_probes(probes)  # V1–V6 全量重跑
    with open(NAT_PATH, "w", encoding="utf-8") as f:
        for p in probes:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    nat_fail = [p["slug"] for p in probes if not p["meta"].get("naturalized")]
    print(f"判据同步 {changed} 处；45 条 V1–V6 重校验通过；naturalized=false: {nat_fail or '无'}")


if __name__ == "__main__":
    main()
