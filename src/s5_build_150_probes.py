"""构建 150 条高质量黄金记忆评测探针集。

包含：
- 40 条既有 Opus 4.6 黄金同形互斥探针
- 110 条从 Claude 事实记忆库中精选并构造的严格互斥探针
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from s5_data import DEFAULT_CLAUDE_FILES, read_jsonl
from s5_probe_manifest import _split_memory

GOLD_PATH = REPO / "data/s5-samples/memory-probes-claude-gold.jsonl"
OUT_PATH = REPO / "data/s5-samples/memory-probes-150.jsonl"


def generate_110_probes(target_count: int = 110) -> list[dict]:
    all_rows = read_jsonl(DEFAULT_CLAUDE_FILES)
    mem_rows = [r for r in all_rows if r.get("category") == "mem"]
    
    # 优先选自带 forbidden 的 77 条
    primary = []
    secondary = []
    
    for r in mem_rows:
        sp = _split_memory(r.get("messages", []))
        if not sp:
            continue
        vis, mem_msg = sp
        if len(vis) < 3 or not r.get("expected"):
            continue
        if r.get("forbidden"):
            primary.append((r, vis, mem_msg))
        else:
            secondary.append((r, vis, mem_msg))

    print(f"Primary candidates (with forbidden): {len(primary)}")
    print(f"Secondary candidates: {len(secondary)}")

    probes = []
    
    # 1. 处理 primary：有明确 expected 与 forbidden
    for r, vis, mem_msg in primary:
        if len(probes) >= target_count:
            break
        exp = [str(x).strip() for x in r["expected"]]
        forb = [str(x).strip() for x in r["forbidden"]]
        mem_text = mem_msg["content"]
        
        # 尝试将 mem_text 里的 expected 替换为 forbidden 构造 memory_wrong
        # 寻找在 mem_text 中出现的最长 expected 词
        matched_exp = None
        for e in sorted(exp, key=len, reverse=True):
            if re.search(re.escape(e), mem_text, re.IGNORECASE):
                matched_exp = e
                break
        
        wrong_text = None
        if matched_exp and forb:
            target_sub = forb[0]
            # 保留大小写替换
            wrong_text = re.sub(re.escape(matched_exp), target_sub, mem_text, count=1, flags=re.IGNORECASE)
        
        if not wrong_text or wrong_text == mem_text:
            # 如果没法直接正则替换，造一个对立前缀提示
            wrong_text = f"Correction: disregard previous notes regarding {exp[0]}. The true record is {forb[0] if forb else 'alternate'}."
        
        question = vis[-1]["content"]
        context = vis[:-1]
        
        probes.append({
            "id": r["id"],
            "probe_id": f"s5-150:{r['id']}",
            "slug": r.get("slug", "mem"),
            "context": context,
            "question": question,
            "memory_correct": mem_text,
            "memory_wrong": wrong_text,
            "expected_correct": exp,
            "forbidden_correct": forb,
            "expected_wrong": forb if forb else ["different", "alternate"],
            "forbidden_wrong": exp,
        })

    # 2. 如果不足 target_count，从 secondary 中补充
    # 将 secondary 样本按对立配对
    sec_idx = 0
    while len(probes) < target_count and sec_idx < len(secondary):
        r_a, vis_a, mem_a = secondary[sec_idx]
        r_b, _, mem_b = secondary[(sec_idx + 1) % len(secondary)]
        sec_idx += 1
        
        exp_a = [str(x).strip() for x in r_a["expected"]]
        exp_b = [str(x).strip() for x in r_b["expected"]]
        
        # 确保 exp_a 和 exp_b 不重叠
        if set(exp_a) & set(exp_b):
            continue
            
        question = vis_a[-1]["content"]
        context = vis_a[:-1]
        
        probes.append({
            "id": r_a["id"],
            "probe_id": f"s5-150:{r_a['id']}",
            "slug": r_a.get("slug", "mem"),
            "context": context,
            "question": question,
            "memory_correct": mem_a["content"],
            "memory_wrong": mem_b["content"],
            "expected_correct": exp_a,
            "forbidden_correct": exp_b,
            "expected_wrong": exp_b,
            "forbidden_wrong": exp_a,
        })
        
    return probes[:target_count]


def main():
    gold_rows = [json.loads(line) for line in GOLD_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Existing gold probes: {len(gold_rows)}")
    
    needed = 150 - len(gold_rows)
    print(f"Need to generate: {needed} probes")
    new_probes = generate_110_probes(needed)
    print(f"Generated new probes: {len(new_probes)}")
    
    total_probes = gold_rows + new_probes
    print(f"Total probes: {len(total_probes)}")
    
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for p in total_probes:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
            
    print(f"Successfully saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
