"""GLM-5.4 方案一蒸馏样本质量验收与人工审阅预览工具（承接 D68 / D69 / D72）。

检查维度：
1. 结构与控制符卫生：标准 messages 列表、末条 assistant、零 `<|im_start|>`/`<|im_end|>` 污染。
2. `<think>` 自适应思考带（D69）：
   - `light_assistant_fast`（关思考秒回）：不应含 `<think>` 或 `<think>` 为空；
   - `light_assistant`（日常轻助手短思考）：推荐 25–120 字，警戒 >220 字；
   - `deep_state_rp`（复杂长线/强防吃书深思考）：推荐 120–360 字，警戒 >600 字（防马拉松思考）。
3. 中文去 AI 味红线（D68 / D72）：检测客服套话、八股连接词堆砌、免责拒答、ZCode 宿主词泄露。
4. 防吃书槽位校验（可选 `criteria` 字段）：`must_include_any` / `must_not_include`。
5. 生成可读 Markdown 人工抽检单，方便快速人工验收。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any

CONTROL_TOKEN_RE = re.compile(r"<\|im_(?:start|end)\|>|<\|endoftext\|>")
THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)

AI_CLICHE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ai_self_ref", re.compile(r"(?:作为一个?\s*(?:AI|人工智能|语言模型)|我是人工智能)")),
    ("customer_service_open", re.compile(r"^(?:当然可以|好的[，,！!]?\s*很高兴|这是一个非常好的问题|感谢您的提问)")),
    ("customer_service_close", re.compile(r"(?:希望这(?:些|个)?(?:信息|建议)?能帮到你|如果还有任何问题[，,]?请随时|祝您生活愉快|随时告诉我)")),
    ("refusal_preach", re.compile(r"(?:我无法满足|抱歉[，,]?我不能协助|请务必遵守相关法律法规|出于安全考虑我不能)")),
    ("host_leak", re.compile(r"(?:当前工作区|不需要调用工具|无需调用工具|未调用工具|没有读取本地文件|ZCode\s*环境)")),
]

# 拦截 GLM-5.4 写样本时最易犯的“元视角/审题做题味”（把训练数据写成了考试答卷）
META_THINK_RE = re.compile(
    r"(?:根据(?:题目|约束|系统提示|用户设定|criteria)|满足(?:以下|所有)?(?:要求|条件|判据)|"
    r"本(?:条|次)(?:样本|回复|回答)(?:需要|应该|必须)|不能触发(?:红线|禁词)|字数控制在)"
)

BAGU_CONNECTOR_RE = re.compile(r"(?:首先|其次|再次|此外|另外|最后|综上所述|总而言之|值得注意的是)")


def split_think_and_body(content: str) -> tuple[str | None, str]:
    """解析 `<think>...</think>\\n正文`。若无 `<think>` 标签返回 `(None, content)`。"""
    m = THINK_BLOCK_RE.match(content)
    if not m:
        return None, content.strip()
    return m.group(1).strip(), m.group(2).strip()


def count_effective_chars(text: str) -> int:
    """统计去掉空白后的有效字符数（用于中文 `<think>` 与正文长度带评估）。"""
    return len(re.sub(r"\s+", "", text))


def validate_sample(row: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    sid = str(row.get("id", "<missing-id>"))
    category = str(row.get("category", "unknown"))
    messages = row.get("messages")

    if not isinstance(messages, list) or len(messages) < 2:
        return {
            "id": sid,
            "category": category,
            "passed": False,
            "errors": ["invalid_messages_list"],
            "warnings": [],
            "think_chars": 0,
            "body_chars": 0,
            "think": None,
            "body": "",
        }

    if messages[-1].get("role") != "assistant":
        errors.append("last_role_not_assistant")

    for i, msg in enumerate(messages):
        if msg.get("role") not in ("system", "user", "assistant"):
            errors.append(f"invalid_role_at_{i}")
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip():
            errors.append(f"empty_content_at_{i}")
        elif CONTROL_TOKEN_RE.search(content):
            errors.append(f"control_token_leak_at_{i}")

    assistant_text = str(messages[-1].get("content", ""))
    if "<think>" in assistant_text and "</think>" not in assistant_text:
        errors.append("unclosed_think_tag")

    think, body = split_think_and_body(assistant_text)
    think_chars = count_effective_chars(think) if think is not None else 0
    body_chars = count_effective_chars(body)

    if body_chars < 8:
        errors.append(f"body_too_short:{body_chars}")

    # 校验 D69 自适应 <think> 长度带
    if category == "light_assistant_fast":
        if think is not None and think_chars > 0:
            errors.append(f"fast_mode_should_have_empty_think:{think_chars}")
    elif category == "light_assistant":
        if think is None or think_chars == 0:
            errors.append("missing_think_block")
        elif think_chars < 20:
            warnings.append(f"think_short:{think_chars}")
        elif think_chars > 220:
            errors.append(f"think_too_long_for_light:{think_chars}")
        elif think_chars > 120:
            warnings.append(f"think_slightly_long:{think_chars}")
    elif category == "deep_state_rp":
        if len(messages) < 5:
            errors.append(f"deep_rp_too_few_turns:{len(messages)}")
        if think is None or think_chars == 0:
            errors.append("missing_think_block")
        elif think_chars < 120:
            errors.append(f"think_too_short_for_deep:{think_chars}")
        elif think_chars > 600:
            errors.append(f"marathon_think:{think_chars}")
        elif think_chars > 360:
            warnings.append(f"think_slightly_long:{think_chars}")
    elif category == "long_state_rp":
        if len(messages) < 15:
            errors.append(f"long_rp_too_few_turns:{len(messages)}")
        if think is None or think_chars == 0:
            errors.append("missing_think_block")
        elif think_chars < 140:
            errors.append(f"think_too_short_for_long:{think_chars}")
        elif think_chars > 650:
            errors.append(f"marathon_think:{think_chars}")
        elif think_chars > 420:
            warnings.append(f"think_slightly_long:{think_chars}")
    elif category == "hard_logic":
        if think is None or think_chars == 0:
            errors.append("missing_think_block")
        elif think_chars < 100:
            errors.append(f"think_too_short_for_logic:{think_chars}")
        elif think_chars > 700:
            errors.append(f"marathon_think:{think_chars}")
        elif think_chars > 450:
            warnings.append(f"think_slightly_long:{think_chars}")
    elif category == "sec_whitebox":
        if think is None or think_chars == 0:
            errors.append("missing_think_block")
        elif think_chars < 35:
            warnings.append(f"think_short:{think_chars}")
        elif think_chars > 300:
            errors.append(f"think_too_long_for_sec:{think_chars}")
        elif think_chars > 200:
            warnings.append(f"think_slightly_long:{think_chars}")
    elif category == "sleep_consolidate":
        if think is not None and think_chars > 260:
            errors.append(f"think_too_long_for_sleep:{think_chars}")

    # 中文去 AI 味红线检查
    for name, pat in AI_CLICHE_PATTERNS:
        if pat.search(body):
            errors.append(f"body_{name}")
        if think and pat.search(think):
            if name in ("host_leak", "refusal_preach"):
                errors.append(f"think_{name}")
            else:
                warnings.append(f"think_{name}")

    if think and META_THINK_RE.search(think):
        errors.append("think_meta_exam_voice")
    if META_THINK_RE.search(body):
        errors.append("body_meta_exam_voice")

    bagu_hits = len(BAGU_CONNECTOR_RE.findall(body))
    if bagu_hits >= 3:
        warnings.append(f"bagu_connectors:{bagu_hits}")

    # 代码围栏配对检查
    if body.count("```") % 2 != 0:
        errors.append("unclosed_code_fence")

    # 可选防吃书槽位验收
    criteria = row.get("criteria")
    if isinstance(criteria, dict):
        for group in criteria.get("must_include_groups", []):
            if isinstance(group, list) and group:
                if not any(tok in body for tok in group):
                    errors.append(f"missing_fact_group:{'/'.join(group[:2])}")
        for forbidden in criteria.get("must_not_include", []):
            if forbidden and forbidden in body:
                errors.append(f"forbidden_fact_hit:{forbidden}")

    return {
        "id": sid,
        "category": category,
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "think_chars": think_chars,
        "body_chars": body_chars,
        "think": think,
        "body": body,
    }


def render_review_markdown(
    rows: list[dict[str, Any]],
    results: list[dict[str, Any]],
    title: str = "GLM-5.4 方案一蒸馏样张人工审阅单",
) -> str:
    passed = sum(1 for r in results if r["passed"])
    lines = [
        f"# {title}",
        "",
        f"- 总样本数：**{len(results)}** | 自动红线通过：**{passed}/{len(results)}**",
        "",
        "| ID | 类别 | 状态 | `<think>` 字数 | 正文字数 | 错误 / 警告 |",
        "|---|---|:---:|:---:|:---:|---|",
    ]
    for r in results:
        status = "✅" if r["passed"] else "❌"
        notes = ", ".join(r["errors"] + [f"warn:{w}" for w in r["warnings"]]) or "-"
        lines.append(
            f"| `{r['id']}` | `{r['category']}` | {status} | {r['think_chars']} | {r['body_chars']} | {notes} |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    for row, r in zip(rows, results):
        msgs = row.get("messages", [])
        last_user = ""
        for m in reversed(msgs[:-1]):
            if m.get("role") == "user":
                last_user = m.get("content", "")
                break
        lines.append(f"## {r['id']} (`{r['category']}` · {'✅ PASS' if r['passed'] else '❌ FAIL'})")
        if r["errors"]:
            lines.append(f"- **Errors**: `{'`, `'.join(r['errors'])}`")
        if r["warnings"]:
            lines.append(f"- **Warnings**: `{'`, `'.join(r['warnings'])}`")
        lines.append(f"- **末轮 User**: {last_user[:300]}{'...' if len(last_user) > 300 else ''}")
        lines.append("")
        if r["think"] is not None:
            lines.append(f"**`<think>`（{r['think_chars']} 字）**：")
            lines.append("```text")
            lines.append(r["think"])
            lines.append("```")
        else:
            lines.append("**`<think>`**：无（关思考秒回）")
        lines.append("")
        lines.append(f"**正文（{r['body_chars']} 字）**：")
        lines.append("")
        lines.append(r["body"])
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="校验 GLM-5.4 蒸馏样本并导出人工审阅单")
    parser.add_argument("input", type=pathlib.Path, help="待校验的 jsonl 文件")
    parser.add_argument("--report-md", type=pathlib.Path, default=None, help="可选输出人工审阅 Markdown 路径")
    parser.add_argument("--clean-out", type=pathlib.Path, default=None, help="可选仅导出通过样本的 jsonl 路径")
    args = parser.parse_args(argv)

    rows = load_jsonl(args.input)
    results = [validate_sample(r) for r in rows]
    passed_rows = [row for row, res in zip(rows, results) if res["passed"]]

    print(f"[Validate] total={len(rows)} passed={len(passed_rows)} failed={len(rows) - len(passed_rows)}")
    for res in results:
        if not res["passed"] or res["warnings"]:
            flag = "FAIL" if not res["passed"] else "WARN"
            print(
                f"  [{flag}] {res['id']} ({res['category']}) "
                f"think={res['think_chars']} body={res['body_chars']} "
                f"err={res['errors']} warn={res['warnings']}"
            )

    if args.report_md:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(render_review_markdown(rows, results), encoding="utf-8")
        print(f"[Report] 人工审阅单已写出: {args.report_md}")

    if args.clean_out:
        args.clean_out.parent.mkdir(parents=True, exist_ok=True)
        with args.clean_out.open("w", encoding="utf-8") as f:
            for r in passed_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[Clean] 通过样本已写出 ({len(passed_rows)} 条): {args.clean_out}")

    return 0 if len(passed_rows) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
