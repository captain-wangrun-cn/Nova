"""打包 GLM-5.4 第二轮云端训练与盲测数据集（Sleep v1 100条 + Sleep v2 35条 + 中文底盘 v2 490条 + 5把盲测尺子）。

输出目录（gitignored）：data/glm54-distill/verify_pack_v2/
- sleep_v1_train100.jsonl (100 条：40 原第一觉 + 60 多角度加强，无泄漏系统提示词)
- sleep_v2_train35.jsonl  (35 条：25 天4-6新记忆/更新 + 10 第一觉回放)
- base_v2_train.jsonl     (490 条：310 scheme1_train + 30 rp_fix30 + 90 logic + 60 19轮 longrp)
- scheme1_val.jsonl       (30 条：与第一轮完全相同的 held-out 验证集，同尺对照)
- sleep_eval30.jsonl      (30 题：第一觉空上下文盲测，绝不入训)
- sleep_v2_eval20.jsonl   (20 题：第二觉防遗忘/更新盲测，绝不入训)
- logic_eval30.jsonl      (30 题：硬逻辑盲测，绝不入训)
- markdown_rp_probes.jsonl (8 题：Markdown 格式尺子)
- verify_pack_v2.zip      (打包上述全部纯 JSONL)

严格隔离：
- `sec_01..03`（90 条白盒安全样本）绝不混入 Nova 底盘。
- 所有盲测集与训练集严格 0 重叠（按 id 与末条 user 文本双检）。
"""

from __future__ import annotations

import json
import random
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISTILL_DIR = ROOT / "data" / "glm54-distill"
PACK_V1_DIR = DISTILL_DIR / "verify_pack"
OUT_DIR = DISTILL_DIR / "verify_pack_v2"

SLEEP_MIN_SYS = "你是林知夏，阿润熟络的朋友，说人话不打官腔。"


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


def strip_extra_fields(rows: list[dict]) -> list[dict]:
    """统一保留训练需要的核心字段，避免不同批次额外字段导致 HuggingFace Dataset 列冲突。"""
    out: list[dict] = []
    for r in rows:
        out.append({
            "id": r["id"],
            "category": r.get("category", "unknown"),
            "messages": r["messages"],
        })
    return out


def build_pack_v2(seed: int = 20261214) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. 复用第一轮完全一致的 scheme1_train (310) 与 scheme1_val (30) 保证同尺对照
    scheme1_train = load_jsonl(PACK_V1_DIR / "scheme1_train.jsonl")
    scheme1_val = load_jsonl(PACK_V1_DIR / "scheme1_val.jsonl")
    assert len(scheme1_train) == 310 and len(scheme1_val) == 30

    # 2. 组装 base_v2_train (490)
    rp_fix30 = load_jsonl(DISTILL_DIR / "wave3" / "rp_fix30_out.jsonl")
    logic_90 = (
        load_jsonl(DISTILL_DIR / "wave2" / "logic_01_out.jsonl")
        + load_jsonl(DISTILL_DIR / "wave2" / "logic_02_out.jsonl")
        + load_jsonl(DISTILL_DIR / "wave2" / "logic_03_out.jsonl")
    )
    longrp_60 = (
        load_jsonl(DISTILL_DIR / "wave2" / "longrp_01_out.jsonl")
        + load_jsonl(DISTILL_DIR / "wave2" / "longrp_02_out.jsonl")
        + load_jsonl(DISTILL_DIR / "wave2" / "longrp_03_out.jsonl")
    )
    assert len(rp_fix30) == 30 and len(logic_90) == 90 and len(longrp_60) == 60

    base_v2_train = strip_extra_fields(scheme1_train + rp_fix30 + logic_90 + longrp_60)
    rng.shuffle(base_v2_train)
    assert len(base_v2_train) == 490

    # 3. 组装 Sleep v1 (100) 与 Sleep v2 (35)
    sleep_v1_40 = load_jsonl(DISTILL_DIR / "wave2" / "sleep_v1" / "sleep_consolidate_train.jsonl")
    sleep_v1_60 = load_jsonl(DISTILL_DIR / "wave3" / "sleep_v1_boost60_out.jsonl")
    sleep_v2_35 = load_jsonl(DISTILL_DIR / "wave3" / "sleep_v2" / "sleep_v2_train35.jsonl")
    assert len(sleep_v1_40) == 40 and len(sleep_v1_60) == 60 and len(sleep_v2_35) == 35

    sleep_v1_100 = strip_extra_fields(sleep_v1_40 + sleep_v1_60)
    rng.shuffle(sleep_v1_100)
    sleep_v2_clean = strip_extra_fields(sleep_v2_35)
    rng.shuffle(sleep_v2_clean)

    # 校验全部睡眠训练集严格使用同一无泄漏系统提示词
    for tag, rs in [("sleep_v1_100", sleep_v1_100), ("sleep_v2_35", sleep_v2_clean)]:
        bad_sys = [r["id"] for r in rs if r["messages"][0]["content"].strip() != SLEEP_MIN_SYS]
        assert not bad_sys, f"{tag} 存在非最小系统提示词样本: {bad_sys[:5]}"

    # 4. 盲测尺子（绝不入训）
    sleep_eval30 = load_jsonl(DISTILL_DIR / "wave2" / "sleep_v1" / "sleep_blind_eval30.jsonl")
    sleep_v2_eval20 = load_jsonl(DISTILL_DIR / "wave3" / "sleep_v2" / "sleep_v2_blind_eval20.jsonl")
    logic_eval30 = load_jsonl(DISTILL_DIR / "wave2" / "logic_eval30_out.jsonl")
    md_probes = load_jsonl(ROOT / "data" / "eval" / "markdown-rp-probes.jsonl")

    # 校验盲测系统提示词同样无泄漏
    for tag, rs in [("sleep_eval30", sleep_eval30), ("sleep_v2_eval20", sleep_v2_eval20)]:
        bad_sys = [r["id"] for r in rs if r["messages"][0]["content"].strip() != SLEEP_MIN_SYS]
        assert not bad_sys, f"{tag} 存在非最小系统提示词: {bad_sys[:5]}"

    # 严格防泄漏检查：ID 与 末条 user 提问均 0 重叠
    all_train = base_v2_train + sleep_v1_100 + sleep_v2_clean
    all_eval = scheme1_val + sleep_eval30 + sleep_v2_eval20 + logic_eval30
    train_ids = {r["id"] for r in all_train}
    eval_ids = {r["id"] for r in all_eval}
    assert not (train_ids & eval_ids), f"ID 泄漏: {train_ids & eval_ids}"
    assert not any(str(r["id"]).startswith("sec-") for r in all_train), "严禁混入安全样本!"

    def last_user(r: dict) -> str:
        for m in reversed(r["messages"]):
            if m["role"] == "user":
                return m["content"].strip()
        return ""

    train_qs = {last_user(r) for r in all_train}
    eval_qs = {last_user(r) for r in all_eval}
    q_overlap = train_qs & eval_qs
    assert not q_overlap, f"问题文本泄漏 ({len(q_overlap)} 条): {list(q_overlap)[:3]}"

    files = {
        "sleep_v1_train100.jsonl": sleep_v1_100,
        "sleep_v2_train35.jsonl": sleep_v2_clean,
        "base_v2_train.jsonl": base_v2_train,
        "scheme1_val.jsonl": strip_extra_fields(scheme1_val),
        "sleep_eval30.jsonl": sleep_eval30,
        "sleep_v2_eval20.jsonl": sleep_v2_eval20,
        "logic_eval30.jsonl": logic_eval30,
        "markdown_rp_probes.jsonl": md_probes,
    }

    zip_path = OUT_DIR / "verify_pack_v2.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn, rows in files.items():
            p = OUT_DIR / fn
            write_jsonl(p, rows)
            zf.write(p, arcname=fn)

    print(f"[Pack V2 OK] {zip_path} ({zip_path.stat().st_size:,} bytes)")
    for fn, rows in files.items():
        print(f"  - {fn:26s}: {len(rows):3d} rows")
    cats = Counter(r["category"] for r in base_v2_train)
    print("  - base_v2_train categories:", dict(cats))
    return zip_path


if __name__ == "__main__":
    build_pack_v2()
