"""打包 GLM-5.4 蒸馏验证集（Wave 1 底盘 + D71 第一觉 + 盲测尺子）供云端 4090 D 一次性 A/B 实测。

输出目录（gitignored）：data/glm54-distill/verify_pack/
- scheme1_train.jsonl  (310 条，分层切分，seed=20261213)
- scheme1_val.jsonl    (30 条，分层切分：3 fast + 11 light_assistant + 16 deep_state_rp)
- sleep_train.jsonl    (40 条，D71 第一觉无泄漏训练集)
- sleep_eval30.jsonl   (30 题，D71 空上下文盲测尺子，绝不入训)
- logic_eval30.jsonl   (30 题，中文硬逻辑盲测尺子，绝不入训)
- markdown_rp_probes.jsonl (8 题，中英文酒馆 Markdown 格式尺子)
- verify_pack.zip      (打包上述全部纯 JSONL)
"""

from __future__ import annotations

import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISTILL_DIR = ROOT / "data" / "glm54-distill"
OUT_DIR = DISTILL_DIR / "verify_pack"

SCHEME1_SRC = DISTILL_DIR / "glm54_scheme1_clean.jsonl"
SLEEP_TRAIN_SRC = DISTILL_DIR / "wave2" / "sleep_v1" / "sleep_consolidate_train.jsonl"
SLEEP_EVAL_SRC = DISTILL_DIR / "wave2" / "sleep_v1" / "sleep_blind_eval30.jsonl"
LOGIC_EVAL_SRC = DISTILL_DIR / "wave2" / "logic_eval30_out.jsonl"
MD_PROBES_SRC = ROOT / "data" / "eval" / "markdown-rp-probes.jsonl"

VAL_QUOTAS = {
    "light_assistant_fast": 3,
    "light_assistant": 11,
    "deep_state_rp": 16,
}


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def build_pack(seed: int = 20261213) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    scheme1 = load_jsonl(SCHEME1_SRC)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for row in scheme1:
        by_cat[row["category"]].append(row)

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for cat in sorted(by_cat):
        items = list(by_cat[cat])
        rng.shuffle(items)
        q = VAL_QUOTAS.get(cat, max(1, len(items) // 10))
        val_rows.extend(items[:q])
        train_rows.extend(items[q:])

    rng.shuffle(train_rows)

    # 校验 train/val id 严格互斥
    train_ids = {r["id"] for r in train_rows}
    val_ids = {r["id"] for r in val_rows}
    assert not (train_ids & val_ids), "train/val overlap!"
    assert len(train_ids) + len(val_ids) == len(scheme1)

    sleep_train = load_jsonl(SLEEP_TRAIN_SRC)
    sleep_eval = load_jsonl(SLEEP_EVAL_SRC)
    logic_eval = load_jsonl(LOGIC_EVAL_SRC)
    md_probes = load_jsonl(MD_PROBES_SRC)

    files = {
        "scheme1_train.jsonl": train_rows,
        "scheme1_val.jsonl": val_rows,
        "sleep_train.jsonl": sleep_train,
        "sleep_eval30.jsonl": sleep_eval,
        "logic_eval30.jsonl": logic_eval,
        "markdown_rp_probes.jsonl": md_probes,
    }

    zip_path = OUT_DIR / "verify_pack.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn, rows in files.items():
            p = OUT_DIR / fn
            write_jsonl(p, rows)
            zf.write(p, arcname=fn)

    print(f"[Pack OK] {zip_path} ({zip_path.stat().st_size:,} bytes)")
    for fn, rows in files.items():
        print(f"  - {fn}: {len(rows)} rows")
    return zip_path


if __name__ == "__main__":
    build_pack()
