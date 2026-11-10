"""第四轮验收：旧启发式 + 多组词面筛查 + 逐条语义复核记录。

没有逐条 accept 记录不进入 clean；词面通过不等于语义通过。复核按输出
SHA256 绑定，改输出后不能复用旧 verdict。不会改旧三轮清洗规则。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from collections import Counter
from datetime import datetime, timezone
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from s5_clean_batch import check_sample, criterion_hit, final_content, write_jsonl
from s5_distill_mem4 import DEFAULT_BASE_URL, DEFAULT_MODEL, pending_specs, read_jsonl, rubric_check
from s5_mem_seeds4 import build_repair_specs_v4, build_specs_v4

DEFAULT_RAW = REPO / "data/s5-samples/batch4-claude-raw.jsonl"
DEFAULT_REVIEW = REPO / "data/s5-samples/batch4-claude-semantic-review.jsonl"


def answer_hash(sample: dict[str, Any]) -> str:
    return hashlib.sha256(final_content(sample).encode("utf-8")).hexdigest()


def score(sample: dict[str, Any], spec: dict[str, Any], review: dict[str, Any] | None) -> dict[str, Any]:
    quality = check_sample(sample, {})
    lexical = rubric_check(final_content(sample), spec["rubric"])
    unrelated = [term for term in spec["rubric"].get("unrelated_terms", [])
                 if criterion_hit(term, final_content(sample))]
    flags = list(quality["flags"])
    if not lexical["lexical_pass"]:
        flags.append("mem4_rubric_review")
    if unrelated:
        flags.append("mem4_irrelevant_recall_review")
    if review and review.get("answer_hash") != answer_hash(sample):
        raise ValueError("语义复核与当前输出不兼容")
    reviewed = bool(review and review.get("verdict") == "accept" and review.get("reason"))
    if review and review.get("verdict") == "reject":
        flags.append("mem4_semantic_rejected")
    overrides = set(review.get("override_flags", [])) if reviewed else set()
    overridable = {"mem4_rubric_review", "mem4_irrelevant_recall_review", "mem_answer_missing",
                   "mem_verbatim_recall", "refusal", "mem_stale_value_mentioned", "template_heavy"}
    if not overrides.issubset(set(flags)) or not overrides.issubset(overridable):
        raise ValueError("复核不能覆盖不存在的标记或结构/语言/思考泄露错误")
    unresolved = [flag for flag in flags if flag not in overrides]
    blocking = [flag for flag in unresolved if flag not in {"template_heavy", "mem_stale_value_mentioned"}]
    quality.update({"flags": unresolved, "original_flags": flags, "lexical": lexical, "unrelated_hits": unrelated,
                    "semantic_verified": reviewed, "semantic_review": review,
                    "hard_fail": bool(blocking) or not reviewed})
    return {**sample, "quality": quality}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=pathlib.Path, default=DEFAULT_RAW)
    parser.add_argument("--reviews", type=pathlib.Path, default=DEFAULT_REVIEW)
    parser.add_argument("--reasoning", type=pathlib.Path, default=REPO / "data/s5-samples/batch4-claude-reasoning.jsonl")
    parser.add_argument("--scored", type=pathlib.Path, default=REPO / "data/s5-samples/batch4-claude-scored.jsonl")
    parser.add_argument("--clean", type=pathlib.Path, default=REPO / "data/s5-samples/batch4-claude-clean.jsonl")
    parser.add_argument("--report", type=pathlib.Path, default=REPO / "reports/s5-claude-batch4-cleaning.json")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--with-repairs", action="store_true", help="保留首轮拒收证据，用独立repair中的accept替换")
    args = parser.parse_args()
    paths = [args.raw, args.reviews, args.reasoning, args.scored, args.clean, args.report]
    if len({p.resolve() for p in paths}) != len(paths):
        parser.error("输入输出文件不得相互覆盖")
    samples = read_jsonl(args.raw)
    specs = build_specs_v4()
    spec_map = {s["id"]: s for s in specs}
    pending = pending_specs(specs, samples, read_jsonl(args.reasoning), model=DEFAULT_MODEL, base_url=DEFAULT_BASE_URL)
    if pending and not args.allow_partial:
        raise SystemExit(f"缺 {len(pending)} 条，拒绝宣称整批完成")
    reviews = read_jsonl(args.reviews)
    if args.with_repairs:
        repair_specs = build_repair_specs_v4()
        repair_rows = read_jsonl(REPO / "data/s5-samples/batch4-claude-repair-raw.jsonl")
        repair_sidecars = read_jsonl(REPO / "data/s5-samples/batch4-claude-repair-reasoning.jsonl")
        repair_pending = pending_specs(repair_specs, repair_rows, repair_sidecars, model=DEFAULT_MODEL, base_url=DEFAULT_BASE_URL)
        if repair_pending and not args.allow_partial:
            raise SystemExit("修订样本未补齐，不覆盖最终clean")
        spec_map.update({s["id"]: s for s in repair_specs})
        samples += repair_rows
        reviews += read_jsonl(REPO / "data/s5-samples/batch4-claude-repair-semantic-review.jsonl")
    review_map = {r["id"]: r for r in reviews}
    if len(review_map) != len(reviews) or set(review_map) - {r["id"] for r in samples}:
        raise SystemExit("复核记录含重复或陌生 id")
    seen = set()
    scored = []
    for sample in samples:
        row = score(sample, spec_map[sample["id"]], review_map.get(sample["id"]))
        key = json.dumps(sample["messages"], sort_keys=True)
        if key in seen:
            row["quality"]["flags"].append("duplicate")
            row["quality"]["hard_fail"] = True
        seen.add(key)
        scored.append(row)
    clean = [r for r in scored if not r["quality"]["hard_fail"]]
    if args.with_repairs:
        for row in clean:
            if row.get("replaces_id") in {r["id"] for r in clean}:
                raise SystemExit("原条目未拒收，不能同时加入修订变体")
    write_jsonl(args.scored, scored)
    write_jsonl(args.clean, clean)
    import chatfmt
    from s5_train_spike import encode_sft

    tok = chatfmt.load_tokenizer(local_files_only=True)
    lengths = []
    labels_count = []
    for row in clean:
        ids, labels = encode_sft(tok, row["messages"], max_len=0)
        prefix = chatfmt.encode(tok, row["messages"][:-1])["input_ids"]
        if any(label != -100 for label in labels[:len(prefix)]):
            raise ValueError("历史误入监督")
        lengths.append(len(ids))
        labels_count.append(sum(label != -100 for label in labels))
    report = {"created": datetime.now(timezone.utc).isoformat(), "total": len(samples), "clean": len(clean),
              "reviewed_accept": sum(r["quality"]["semantic_verified"] for r in scored),
              "by_case_type": dict(Counter(r["case_type"] for r in clean)),
              "flag_counts": dict(Counter(f for r in scored for f in r["quality"]["flags"])),
              "original_flag_counts": dict(Counter(f for r in scored for f in r["quality"]["original_flags"])),
              "full_tokens": {"min": min(lengths, default=0), "max": max(lengths, default=0)},
              "supervised_tokens": {"min": min(labels_count, default=0), "max": max(labels_count, default=0)},
              "failures": [{"id": r["id"], "flags": r["quality"]["flags"]} for r in scored if r["quality"]["hard_fail"]]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
