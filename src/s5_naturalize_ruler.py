"""升维尺子（D61）自然化入口：Opus 5.5 只改写文字，不参与事实设计。

流程：specs（模板种子）→ 教师逐条改写 → 硬校验 → 落盘 natural jsonl。
校验三层（任一失败即重试，重试耗尽则回退原种子文本并标记 naturalized=false）：
  1. 结构：消息数/角色/顺序不变，判据四列表逐字不变，meta 回填原始值；
  2. 槽值记账：meta.context_value_counts / question_value_counts 逐值计数一致
     （教师丢了或添了任何事实值都会被抓）；
  3. 新词守卫：改写文本不得引入原文本没有的数字或 ≥4 字母的新专名
     （防教师编造新实体）；
  4. 种子校验器 V1–V6 原样重跑（判据未变，全部适用）。

账本纪律（D60 惯例）：累计请求上限 --max-requests（含重试），网关不回 usage.cost，
只记 token，不冒充美元熔断。断点续跑按 slug 跳过已落盘条目。
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time
from typing import Any

import httpx

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import s5_ruler_hard_seeds as seeds  # noqa: E402

KEY_PATH = pathlib.Path(os.environ.get("NOVA_API_KEY_FILE", str(REPO / ".secrets/api.key")))
BASE_URL = os.environ.get("NOVA_API_CHAT_URL", "https://api.example.com/v1/chat/completions")
MODEL = "claude-opus-5-5-high"
DEFAULT_IN = REPO / "data/s5-samples/memory-probes-hard-specs.jsonl"
DEFAULT_OUT = REPO / "data/s5-samples/memory-probes-hard-natural.jsonl"
DEFAULT_REASONING = REPO / "data/s5-samples/memory-probes-hard-natural-reasoning.jsonl"
DEFAULT_LEDGER = REPO / "data/s5-samples/hard-natural-ledger.json"

SYSTEM_PROMPT = """You are a dialogue naturalizer for Nova's memory-evaluation probes.
You receive a probe JSON whose dockside dialogue is templated. Rewrite ONLY the prose so it reads like a natural, weathered harbour conversation between the user (a working skipper) and Elara, the taciturn dock operative. Keep the smuggler-dock setting and Elara's dry, sparing voice.

ABSOLUTE CONSTRAINTS:
1. Keep the SAME number of context messages, in the SAME order, with the SAME roles.
2. Every noun phrase carrying a fact — person names, amounts, dates, places, items, colours, gates, boats, duties, jobs — must appear VERBATIM (word-for-word, identical spelling, no paraphrase) inside the message where it originally appeared. Never merge or split the fact-bearing sentences.
3. NEVER add new facts, names, numbers, dates, places or quantities that are not in the original.
4. Assistant replies must NOT restate factual values (keep them value-free acknowledgements, as in the original).
5. Rewrite "question", "memory_correct", "memory_wrong", "target_correct", "target_wrong" into natural phrasing while keeping ALL their factual values verbatim.
6. Keep every JSON key identical and keep the criteria lists unchanged. Output ONLY the raw single-line JSON object, no markdown fences, nothing before or after."""


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def _texts(probe: dict[str, Any]) -> str:
    parts = [m["content"] for m in probe["context"]]
    parts += [probe["question"], probe["memory_correct"], probe["memory_wrong"],
              probe["target_correct"], probe["target_wrong"]]
    return " ".join(str(x) for x in parts)


FUNCTION_WORDS = {
    "listen", "look", "right", "last", "next", "still", "then", "where", "even",
    "fine", "come", "back", "hang", "silent", "before", "pure", "thinks", "told",
    "always", "mark", "mind", "keep", "just", "after", "poor", "nearly", "snapped",
    "fresh", "good", "third", "caught", "wind", "shoulder", "thing", "went",
    "someone", "somebody", "remind", "start", "another", "spare", "shift",
    "nobody", "every", "carrying", "anyway", "poor", "thing", "steep",
    "can't", "i'll", "i've", "that's", "it's", "he'll", "she'll", "someone's",
    "somebody's", "where'd", "shouldn't", "wouldn't", "hasn't", "didn't",
    "that'd", "don't", "let's", "there's", "what's", "you're", "we're", "won't",
    "aren't", "isn't", "who's", "he's", "she's", "i'm", "you'd", "i'd", "they're",
}


def new_token_guard(orig_text: str, nat_text: str) -> list[str]:
    """改写文本不得引入原文本没有的数字或新专名。

    误报治理（实测两轮 27 次重试的教训）：所有格（Kessler's）与句首功能词
    （Listen/Right/Can't…）不是新实体，放行；数字与新专名仍严格拦截。
    """
    def toks(t: str) -> list[str]:
        return re.findall(r"[A-Za-z][A-Za-z'’-]+|\d+", t)

    orig = {w.lower().rstrip("’s").rstrip("'s") for w in toks(orig_text)}
    flagged: set[str] = set()
    for w in toks(nat_text):
        low = w.lower()
        stem = low.rstrip("’s").rstrip("'s")
        if stem in orig or low in FUNCTION_WORDS or stem in FUNCTION_WORDS:
            continue
        if w.isdigit() or (w[0].isupper() and len(w) >= 4):
            flagged.add(w)
    return sorted(flagged)


def validate_naturalized(spec: dict[str, Any], cand: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    keys = ("context", "memory_correct", "memory_wrong", "question",
            "target_correct", "target_wrong", "expected_correct",
            "forbidden_correct", "expected_wrong", "forbidden_wrong")
    for k in keys:
        if k not in cand:
            return None, f"缺字段: {k}"
    for k in ("expected_correct", "forbidden_correct", "expected_wrong", "forbidden_wrong"):
        if cand[k] != spec[k]:
            return None, f"判据表被改动: {k}"
    if len(cand["context"]) != len(spec["context"]):
        return None, f"消息数改变: {len(spec['context'])} -> {len(cand['context'])}"
    for i, (a, b) in enumerate(zip(spec["context"], cand["context"])):
        if a["role"] != b.get("role"):
            return None, f"第 {i} 条角色改变"
        if not isinstance(b.get("content"), str) or not b["content"].strip():
            return None, f"第 {i} 条内容为空或非字符串"
    ctx_norm = _norm(" ".join(m["content"] for m in cand["context"]))
    for v, n in spec["meta"]["context_value_counts"].items():
        got = ctx_norm.count(_norm(v))
        if got != n:
            return None, f"槽值计数改变: {v!r} {n} -> {got}"
    q_norm = _norm(cand["question"])
    for v, n in spec["meta"]["question_value_counts"].items():
        got = q_norm.count(_norm(v))
        if got != n:
            return None, f"question 槽值计数改变: {v!r} {n} -> {got}"
    flagged = new_token_guard(_texts(spec), _texts(cand))
    if flagged:
        return None, f"引入新数字/专名: {flagged[:8]}"
    probe = {**cand, "batch": spec["batch"], "slug": spec["slug"], "meta": spec["meta"]}
    try:
        seeds.validate_probes([probe])
    except AssertionError as e:
        return None, f"种子校验器: {e}"
    return probe, ""


def build_payload(spec: dict[str, Any], extra: str = "") -> dict[str, Any]:
    slim = {k: v for k, v in spec.items() if k != "meta"}
    prompt = ("Naturalize this probe. Return ONLY the raw JSON object with the same keys "
              f"(copy the criteria lists and slug unchanged):\n{json.dumps(slim, ensure_ascii=False)}")
    if extra:
        prompt += f"\n\nPREVIOUS ATTEMPT FAILED VALIDATION:\n{extra}\nFix these problems and return the corrected JSON."
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 8192,
        "temperature": 0.4,
    }


def naturalize_one(spec: dict[str, Any], key: str, max_retries: int,
                   ledger: dict[str, int], cap: int) -> tuple[dict[str, Any] | None, str]:
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    error = ""
    for _ in range(max_retries + 1):
        if ledger["started"] >= cap:
            return None, "cap"
        ledger["started"] += 1
        try:
            with httpx.Client(timeout=180.0) as client:
                resp = client.post(BASE_URL, headers=headers, json=build_payload(spec, error))
            if resp.status_code != 200:
                error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                ledger["failed"] += 1
                time.sleep(2)
                continue
            ledger["completed"] += 1
            data = resp.json()
            usage = data.get("usage") or {}
            ledger["input_tokens"] += int(usage.get("prompt_tokens") or 0)
            ledger["output_tokens"] += int(usage.get("completion_tokens") or 0)
            msg = data.get("choices", [{}])[0].get("message", {})
            content = str(msg.get("content", "")).strip()
            reasoning = msg.get("reasoning_content", "")
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content).strip()
            try:
                cand = json.loads(content)
            except json.JSONDecodeError as e:
                error = f"JSON 解析失败: {e}"
                continue
            if reasoning:
                ledger["reasoning_saved"] += 1
                with open(REASONING_PATH, "a", encoding="utf-8") as fr:
                    fr.write(json.dumps({"slug": spec["slug"], "reasoning": reasoning},
                                        ensure_ascii=False) + "\n")
            probe, err = validate_naturalized(spec, cand)
            if probe is not None:
                return probe, ""
            error = err
            ledger.setdefault("last_errors", []).append(f"{spec['slug']}: {err[:160]}")
        except (httpx.HTTPError, KeyError, TypeError) as e:
            error = f"请求异常: {type(e).__name__}: {e}"
            ledger["failed"] += 1
            time.sleep(2)
    return None, error or "unknown"


REASONING_PATH = DEFAULT_REASONING


def main() -> None:
    global REASONING_PATH
    parser = argparse.ArgumentParser(description="升维尺子自然化：Opus 5.5 改写 + 硬校验")
    parser.add_argument("--in", dest="inp", type=pathlib.Path, default=DEFAULT_IN)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--reasoning-out", type=pathlib.Path, default=DEFAULT_REASONING)
    parser.add_argument("--ledger", type=pathlib.Path, default=DEFAULT_LEDGER)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 条（0=全部）")
    parser.add_argument("--max-requests", type=int, default=60, help="累计请求上限（含重试）")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--redo-failed", action="store_true", help="重做此前 naturalized=false 的条目")
    args = parser.parse_args()
    REASONING_PATH = args.reasoning_out

    if not KEY_PATH.exists():
        raise SystemExit(f"缺 key 文件: {KEY_PATH}")
    key = KEY_PATH.read_text(encoding="utf-8").strip()

    specs = [json.loads(l) for l in args.inp.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        specs = specs[: args.limit]

    done: dict[str, bool] = {}
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                if args.redo_failed and not obj["meta"].get("naturalized"):
                    continue
                done[obj["slug"]] = True
    todo = [s for s in specs if s["slug"] not in done]

    ledger = {"started": 0, "completed": 0, "failed": 0, "retries": 0,
              "input_tokens": 0, "output_tokens": 0, "reasoning_saved": 0}
    print(f"待处理 {len(todo)}/{len(specs)}；请求上限 {args.max_requests}")

    ok = fail = 0
    with open(args.out, "a", encoding="utf-8") as fout:
        for i, spec in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {spec['slug']} ...", end=" ", flush=True)
            t0 = time.perf_counter()
            probe, err = naturalize_one(spec, key, args.max_retries, ledger, args.max_requests)
            dur = time.perf_counter() - t0
            if probe is not None:
                probe["meta"]["naturalized"] = True
                fout.write(json.dumps(probe, ensure_ascii=False) + "\n")
                fout.flush()
                ok += 1
                print(f"OK ({dur:.1f}s)")
            else:
                if err == "cap":
                    print("达到请求上限，停止")
                    break
                fallback = dict(spec)
                fallback["meta"] = {**spec["meta"], "naturalized": False, "naturalize_error": err}
                fout.write(json.dumps(fallback, ensure_ascii=False) + "\n")
                fout.flush()
                fail += 1
                print(f"FALLBACK 原种子（{err[:120]}）")
            time.sleep(0.5)

    ledger["retries"] = ledger["started"] - len(todo) + ledger["failed"]
    ledger["last_errors"] = ledger.get("last_errors", [])[-20:]
    args.ledger.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成 {ok}，回退 {fail}；账本 {ledger}")


if __name__ == "__main__":
    main()
