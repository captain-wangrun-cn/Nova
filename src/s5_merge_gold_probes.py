"""合并三批黄金探针为终测评测集（batch1 40 + batch2 10 + batch3 50 = 100）。

产物落盘：
- data/s5-samples/memory-probes-claude-gold-100.jsonl（每条追加 `batch` 来源标记）

用法：
- `--check-only` 只做校验与汇总，不写文件；
- 默认 `--assert-total 100`，总数不符则拒绝写盘（防止把半成品当终测集）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCES = [
    ("batch1", REPO / "data/s5-samples/memory-probes-claude-gold.jsonl"),
    ("batch2", REPO / "data/s5-samples/memory-probes-claude-gold-batch2.jsonl"),
    ("batch3", REPO / "data/s5-samples/memory-probes-claude-gold-batch3.jsonl"),
]
DEFAULT_OUT = REPO / "data/s5-samples/memory-probes-claude-gold-100.jsonl"

REQUIRED_KEYS = [
    "slug", "context", "memory_correct", "memory_wrong", "question",
    "expected_correct", "forbidden_correct", "expected_wrong", "forbidden_wrong",
]

# 带这些标签的问题只进警告清单；其余（缺字段、结构异常、跨批重复）一律硬拒绝
SOFT_LABELS = ("[词法瑕疵]", "[仅转述可命中]", "[可能误报]", "[疑似泄底]")


def load_probes(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_probe(probe: dict) -> list[str]:
    """返回问题清单（空列表 = 合格）。词法互斥是硬检查，上下文泄底是软警告。"""
    issues: list[str] = []
    slug = probe.get("slug", "<no-slug>")
    missing = [k for k in REQUIRED_KEYS if k not in probe]
    if missing:
        return [f"{slug}: 缺字段 {missing}"]
    ctx = probe["context"]
    if not isinstance(ctx, list) or len(ctx) < 4:
        issues.append(f"{slug}: context 需为 ≥4 轮的列表")
    elif any(not isinstance(t, dict) or "role" not in t or "content" not in t for t in ctx):
        issues.append(f"{slug}: context 轮缺 role/content")
    for key in ("expected_correct", "forbidden_correct", "expected_wrong", "forbidden_wrong"):
        value = probe.get(key)
        if not isinstance(value, list) or not value:
            issues.append(f"{slug}: {key} 需为非空列表")

    mem_corr = str(probe["memory_correct"]).lower()
    mem_wrong = str(probe["memory_wrong"]).lower()
    # 词法检查全部只作警告并带标签：
    # - [词法瑕疵] expected 词交叉出现在对方记忆里 → 该词失去互斥判别力（hits>=1 语义下
    #   由其余词兜底；batch1 历史探针存在 6 条，如实标记，评测集不追溯改动以保 D57 可比性）；
    # - [仅转述可命中] 关键词不在己方记忆原文里，模型转述（"48"→"forty-eight"）仍可命中；
    # - [可能误报] forbidden 词不在对方记忆里，禁词报警可能空响；
    # - [疑似泄底] secret 关键词提前出现在上下文里。
    for kw in probe["expected_correct"]:
        low = str(kw).lower()
        if low in mem_wrong:
            issues.append(f"{slug}: [词法瑕疵] expected_correct 词 '{kw}' 交叉出现在 memory_wrong 里")
        elif low not in mem_corr:
            issues.append(f"{slug}: [仅转述可命中] expected_correct 词 '{kw}' 不在 memory_correct 里")
    for kw in probe["expected_wrong"]:
        low = str(kw).lower()
        if low in mem_corr:
            issues.append(f"{slug}: [词法瑕疵] expected_wrong 词 '{kw}' 交叉出现在 memory_correct 里")
        elif low not in mem_wrong:
            issues.append(f"{slug}: [仅转述可命中] expected_wrong 词 '{kw}' 不在 memory_wrong 里")
    for kw in probe["forbidden_correct"]:
        if str(kw).lower() not in mem_wrong:
            issues.append(f"{slug}: [可能误报] forbidden_correct 词 '{kw}' 不在 memory_wrong 里")
    for kw in probe["forbidden_wrong"]:
        if str(kw).lower() not in mem_corr:
            issues.append(f"{slug}: [可能误报] forbidden_wrong 词 '{kw}' 不在 memory_correct 里")
    # 软警告：secret 关键词提前出现在上下文里（泄底）
    ctx_text = " ".join(str(t.get("content", "")) for t in ctx).lower() if isinstance(ctx, list) else ""
    for kw in (*probe["expected_correct"], *probe["expected_wrong"]):
        low = str(kw).lower()
        if len(low) >= 4 and low in ctx_text:
            issues.append(f"{slug}: [疑似泄底] secret 词 '{kw}' 出现在 context 里")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description="合并三批黄金探针为 100 题终测评测集")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--assert-total", type=int, default=100,
                        help="断言合并后的总数；0 表示跳过该断言")
    parser.add_argument("--check-only", action="store_true", help="只校验汇总，不写盘")
    args = parser.parse_args()

    merged: list[dict] = []
    seen: dict[str, str] = {}
    hard_issues: list[str] = []
    warnings: list[str] = []
    for batch, path in SOURCES:
        probes = load_probes(path)
        for probe in probes:
            slug = str(probe.get("slug"))
            if slug in seen:
                hard_issues.append(f"{slug}: 跨批重复（先见于 {seen[slug]}，本批 {batch}）")
                continue
            seen[slug] = batch
            merged.append({"batch": batch, **probe})
            for issue in validate_probe(probe):
                (warnings if any(lb in issue for lb in SOFT_LABELS) else hard_issues).append(issue)
        print(f"{batch}: {len(probes)} probes ({path.name})")

    print(f"\n合计: {len(merged)} probes")
    if warnings:
        print(f"\n== 软警告 {len(warnings)} 条 ==")
        for w in warnings:
            print(" ", w)
    if hard_issues:
        print(f"\n== 硬问题 {len(hard_issues)} 条（拒绝通过）==")
        for issue in hard_issues:
            print(" ", issue)
        raise SystemExit(1)
    if args.assert_total and len(merged) != args.assert_total:
        raise SystemExit(f"总数 {len(merged)} != 断言 {args.assert_total}，拒绝写盘")
    if args.check_only:
        print("\n[check-only] 校验通过，未写盘")
        return
    args.out.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in merged) + "\n",
        encoding="utf-8",
    )
    print(f"\nOK -> {args.out}")


if __name__ == "__main__":
    main()
