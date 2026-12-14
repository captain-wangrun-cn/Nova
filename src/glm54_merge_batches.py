"""合并并校验多批 GLM-5.4 方案一蒸馏产出，去重后生成总洁净训练包与审阅统计。"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
from typing import Any

import glm54_validate as validator


def merge_and_clean(
    inputs: list[pathlib.Path],
    *,
    out_path: pathlib.Path,
    reject_path: pathlib.Path | None = None,
    report_md: pathlib.Path | None = None,
) -> dict[str, Any]:
    seen_ids: set[str] = set()
    kept_rows: list[dict[str, Any]] = []
    kept_results: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    dup_count = 0
    bad_json = 0

    for fp in inputs:
        if not fp.exists():
            continue
        for line_no, raw in enumerate(fp.read_text(encoding="utf-8-sig").splitlines(), 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                bad_json += 1
                continue
            sid = str(row.get("id", f"{fp.stem}-{line_no}"))
            if sid in seen_ids:
                dup_count += 1
                continue
            seen_ids.add(sid)

            res = validator.validate_sample(row)
            if res["passed"]:
                # 训练洁净字段，保留来源追踪
                clean_row = {
                    "id": sid,
                    "source": row.get("source", "zcode-glm5.4"),
                    "category": row.get("category", "unknown"),
                    "messages": row["messages"],
                }
                if isinstance(row.get("meta"), dict):
                    clean_row["meta"] = row["meta"]
                kept_rows.append(clean_row)
                kept_results.append(res)
            else:
                rejected_rows.append({"file": str(fp), "id": sid, "errors": res["errors"], "row": row})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in kept_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if reject_path is not None:
        reject_path.parent.mkdir(parents=True, exist_ok=True)
        with reject_path.open("w", encoding="utf-8") as f:
            for r in rejected_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if report_md is not None:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text(
            validator.render_review_markdown(
                kept_rows, kept_results, title="GLM-5.4 方案一放量汇总审阅单"
            ),
            encoding="utf-8",
        )

    cat_counts = dict(collections.Counter(r["category"] for r in kept_rows))
    return {
        "kept": len(kept_rows),
        "rejected": len(rejected_rows),
        "duplicates": dup_count,
        "bad_json": bad_json,
        "categories": cat_counts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="合并多批 GLM-5.4 蒸馏 jsonl 并执行红线过滤")
    parser.add_argument("inputs", nargs="+", type=pathlib.Path, help="输入 jsonl 路径列表（支持目录）")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/glm54-distill/glm54_scheme1_clean.jsonl"))
    parser.add_argument("--reject-out", type=pathlib.Path, default=pathlib.Path("data/glm54-distill/glm54_scheme1_rejected.jsonl"))
    parser.add_argument("--report-md", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    files: list[pathlib.Path] = []
    for p in args.inputs:
        if p.is_dir():
            files.extend(sorted(p.glob("*_out.jsonl")))
        else:
            files.append(p)

    stats = merge_and_clean(files, out_path=args.out, reject_path=args.reject_out, report_md=args.report_md)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0 if stats["kept"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
