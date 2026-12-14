"""构建上传 Colab Pro 的脱敏纯 JSONL 训练/评测数据包（路线 A · 通用酒馆版）。

特性：
1. 仅保留训练/评测所需的最小字段（训练集仅保留 id/category/slug/source/messages），
   彻底剥离 meta（含内部网关 URL、endpoint、request_hash）、quality、rubric 中文备注、sidecar 路径等；
2. 严禁打包 .secrets/、.key、.env 或任何脚本/配置文件——最终 zip 内 100% 为 .jsonl 文件；
3. 按路线 A（当下酒馆优先）构建均衡混合切分，彻底剔除 tool 样本与 soft warning：
   - 保留全部合格 Claude RP（159）与 Gemini RP（29）= 188（32.1%）
   - 保留全部合格 Claude Mem（325）与 Gemini State（9）= 334（57.0%，仅末轮监督）
   - 精选 64 条（10.9%）gpt4o-chat-batch2（优先反谄媚/低落高情商切片，不扩倍、避免压制 Markdown）
   - 0% tool（全部保留在 sources/ 供未来路线 B 仿生人底座复用）
4. 运行安全审计：校验 zip 内全是 .jsonl、训练 messages 无中文（守 D18）、无内部域名/密钥残留。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import zipfile
from collections import Counter
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import s5_data  # noqa: E402

OUT_DIR = REPO / "data/colab-pack"
ZIP_PATH = OUT_DIR / "nova_colab_jsonl_pack.zip"
COLAB_ZIP_PATH = REPO / "colab/data/nova_colab_jsonl_pack.zip"
MANIFEST_PATH = OUT_DIR / "manifest.json"

SECRET_PATTERN = re.compile(
    r"(newapi|wstudio\.work|18889|openrouter|mihomo|verge-mihomo|sk-[A-Za-z0-9]{10,}|Bearer\s+\S+|C:\\\\|H:\\\\|D:\\\\)",
    re.I,
)
ZH_PATTERN = re.compile(r"[\u4e00-\u9fff]")

# 路线 A 优先保留的 4o-batch2 高价值反谄媚 / 低落共情 / 夸奖诱饵场景
PRIORITY_4O_SLUGS = {
    # 冒险计划 / 反谄媚
    "freelance-after-boss", "altcoin-rent", "drop-out-startup", "move-in-two-months",
    "food-truck-napkin", "cash-house-offer", "tattoo-apprentice", "youtube-fulltime-340",
    "puppy-two-jobs", "course-2k-six-figures", "visa-timeline-marriage", "gym-contract-40off",
    "bakery-cousin-lease", "lisbon-nine-days", "arbitrage-bot-emojis", "podcast-200-listeners",
    "sailboat-twice-sick", "cosign-third-car", "resignation-letter-draft",
    # 低落 / 反强行正能量
    "dad-anniversary", "rejection-fifth", "best-friend-moved", "dog-thirteen",
    "divorce-papers-signed", "layoff-round-two", "driving-test-again", "fog-returned",
    "mom-test-results", "birthday-two-people", "empty-after-work", "dark-at-440",
    "cat-missing-monday", "hospital-one-year", "offer-rescinded-morning", "grandma-asks-who",
    "friend-one-word-replies", "silence-too-loud", "ten-year-cake-alone", "dad-retirement-call",
    # 夸奖诱饵 / 反谄媚
    "first-poem-decade", "two-thousand-likes", "dog-translate-3am", "four-point-oh",
    "karaoke-three-asks", "future-of-team", "fifty-claps-book", "gym-natural-claim",
    "best-dressed-vote", "iq-quiz-ninety-eight", "runner-energy-guy", "interns-standing-ovation",
    "chili-cookoff-six", "fan-page-shared", "starter-recipe-guru",
}
ROUTE_A_CHAT_CAP = 64


def _desensitize_train_row(row: dict[str, Any], source_tag: str) -> dict[str, Any]:
    msgs = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in row.get("messages", [])
    ]
    return {
        "id": str(row.get("id", "")),
        "category": str(row.get("category", "")),
        "slug": str(row.get("slug") or row.get("id") or ""),
        "source": source_tag,
        "messages": msgs,
    }


def _desensitize_probe_row(row: dict[str, Any]) -> dict[str, Any]:
    keep_keys = (
        "id",
        "group",
        "system",
        "messages",
        "expect_list",
        "expect_header",
        "lang",
        "batch",
        "slug",
        "context",
        "memory_correct",
        "memory_wrong",
        "question",
        "target_correct",
        "target_wrong",
        "expected_correct",
        "forbidden_correct",
        "expected_wrong",
        "forbidden_wrong",
    )
    out: dict[str, Any] = {}
    for k in keep_keys:
        if k in row:
            out[k] = row[k]
    return out


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _audit_text(text: str, name: str, *, allow_zh: bool) -> dict[str, Any]:
    sec_hits = SECRET_PATTERN.findall(text)
    if sec_hits:
        raise AssertionError(f"{name} 命中敏感词: {sec_hits[:5]}")
    zh_count = len(ZH_PATTERN.findall(text))
    if not allow_zh and zh_count > 0:
        raise AssertionError(f"{name} 含中文字符 {zh_count} 个（违反 D18 纯英文训练要求）")
    return {"bytes": len(text.encode("utf-8")), "zh_chars": zh_count, "secret_hits": 0}


def build_pack(holdout_fraction: float = 0.1, seed: int = 20261212) -> dict[str, Any]:
    sources_spec = [
        ("claude_b200", REPO / "data/s5-samples/batch200-claude-clean.jsonl", True),
        ("claude_b2", REPO / "data/s5-samples/batch2-claude-clean.jsonl", True),
        ("claude_b3", REPO / "data/s5-samples/batch3-claude-clean.jsonl", True),
        ("claude_b4", REPO / "data/s5-samples/batch4-claude-clean.jsonl", True),
        ("gemini_b50", REPO / "data/s5-samples/batch50-clean.jsonl", True),
        ("gpt4o_b2", REPO / "data/s5-samples/gpt4o-chat-batch2.jsonl", True),
        ("gpt4o_b1_short", REPO / "data/s5-samples/gpt4o-chat-batch1.jsonl", False),
    ]

    clean_by_source: dict[str, list[dict[str, Any]]] = {}
    written_files: list[pathlib.Path] = []

    for tag, src_path, _ in sources_spec:
        raw_rows = s5_data.read_jsonl([src_path])
        elig = [
            _desensitize_train_row(r, tag)
            for r in raw_rows
            if s5_data.is_training_eligible(r, include_soft_warnings=False)
        ]
        clean_by_source[tag] = elig
        out_path = OUT_DIR / "sources" / f"{tag}.jsonl"
        _write_jsonl(out_path, elig)
        written_files.append(out_path)

    # 构建路线 A（酒馆通用版）均衡混合池：0% tool，低占比精选 4o 反谄媚/共情
    rp_rows = [
        r for tag in ("claude_b200", "gemini_b50")
        for r in clean_by_source[tag] if r["category"] == "rp"
    ]
    mem_rows = [
        r for tag in ("claude_b200", "claude_b2", "claude_b3", "claude_b4", "gemini_b50")
        for r in clean_by_source[tag] if r["category"] in ("mem", "state")
    ]

    all_b2_chat = list(clean_by_source["gpt4o_b2"])
    priority_chat = [r for r in all_b2_chat if r["slug"] in PRIORITY_4O_SLUGS]
    other_chat = sorted(
        [r for r in all_b2_chat if r["slug"] not in PRIORITY_4O_SLUGS],
        key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode("utf-8")).hexdigest(),
    )
    need_extra = max(0, ROUTE_A_CHAT_CAP - len(priority_chat))
    chat_rows = (priority_chat + other_chat[:need_extra])[:ROUTE_A_CHAT_CAP]

    pool = rp_rows + mem_rows + chat_rows
    train_rows, val_rows, split_manifest = s5_data.split_by_group(
        pool, holdout_fraction=holdout_fraction, seed=seed
    )

    train_path = OUT_DIR / "mixed/sillytavern_train.jsonl"
    val_path = OUT_DIR / "mixed/sillytavern_val.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(val_path, val_rows)
    written_files.extend([train_path, val_path])

    # 另出一份完全不含 4o chat 的纯 RP+Mem 对照混合（0% 4o, 0% tool）
    pool_no4o = rp_rows + mem_rows
    train_no4o, val_no4o, _ = s5_data.split_by_group(
        pool_no4o, holdout_fraction=holdout_fraction, seed=seed
    )
    train_no4o_path = OUT_DIR / "mixed/sillytavern_no4o_train.jsonl"
    val_no4o_path = OUT_DIR / "mixed/sillytavern_no4o_val.jsonl"
    _write_jsonl(train_no4o_path, train_no4o)
    _write_jsonl(val_no4o_path, val_no4o)
    written_files.extend([train_no4o_path, val_no4o_path])

    # 脱敏评测集
    eval_specs = [
        ("chat-tone-probes.jsonl", REPO / "data/eval/chat-tone-probes.jsonl", False),
        ("markdown-rp-probes.jsonl", REPO / "data/eval/markdown-rp-probes.jsonl", True),
        ("memory-probes-claude-gold-100.jsonl", REPO / "data/s5-samples/memory-probes-claude-gold-100.jsonl", False),
        ("memory-probes-claude-gold-hard.jsonl", REPO / "data/s5-samples/memory-probes-claude-gold-hard.jsonl", False),
    ]
    for out_name, src_path, allow_zh in eval_specs:
        erows = [_desensitize_probe_row(r) for r in s5_data.read_jsonl([src_path])]
        out_path = OUT_DIR / "eval" / out_name
        _write_jsonl(out_path, erows)
        written_files.append(out_path)

    # 审计 + 仅打包 .jsonl 到 zip
    file_audits: dict[str, Any] = {}
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(written_files):
            assert p.suffix == ".jsonl", f"禁止非 jsonl 入包: {p}"
            rel = p.relative_to(OUT_DIR).as_posix()
            allow_zh = p.name == "markdown-rp-probes.jsonl"
            text = p.read_text(encoding="utf-8")
            audit = _audit_text(text, rel, allow_zh=allow_zh)
            audit["rows"] = sum(1 for l in text.splitlines() if l.strip())
            audit["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            file_audits[rel] = audit
            zf.write(p, arcname=rel)

    COLAB_ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    COLAB_ZIP_PATH.write_bytes(ZIP_PATH.read_bytes())

    summary = {
        "zip_path": str(ZIP_PATH.relative_to(REPO).as_posix()),
        "colab_zip_path": str(COLAB_ZIP_PATH.relative_to(REPO).as_posix()),
        "zip_bytes": ZIP_PATH.stat().st_size,
        "zip_entries_all_jsonl": True,
        "mix_pool_total": len(pool),
        "mix_pool_by_category": dict(Counter(r["category"] for r in pool)),
        "mix_pool_by_source": dict(Counter(r["source"] for r in pool)),
        "mix_split": {
            "seed": seed,
            "holdout_fraction": holdout_fraction,
            "train": len(train_rows),
            "val": len(val_rows),
            "no4o_train": len(train_no4o),
            "no4o_val": len(val_no4o),
        },
        "filtered_out": {
            "route_a_tool_excluded_from_mix": sum(
                1 for tag in ("claude_b2", "claude_b3", "gemini_b50")
                for r in clean_by_source[tag] if r["category"] == "tool"
            ),
            "gpt4o_b2_priority_selected": len(priority_chat),
            "gpt4o_b2_held_aside": len(all_b2_chat) - len(chat_rows),
            "gpt4o_b1_kept_only_in_sources": len(clean_by_source["gpt4o_b1_short"]),
        },
        "files": file_audits,
    }
    MANIFEST_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="打包 Colab Pro 脱敏 .jsonl 数据集")
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    summary = build_pack(holdout_fraction=args.holdout, seed=args.seed)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
