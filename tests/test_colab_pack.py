"""Colab 数据打包脱敏与训练/评测纯逻辑回归测试（CPU，零网络）。"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import zipfile

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "colab"))

import eval_qwen4_35b_lora as colab_eval  # noqa: E402
import pack_colab_data  # noqa: E402
import train_qwen4_35b_gguf_lora as colab_train  # noqa: E402


class _DummyChatMLTokenizer:
    """按字符切分的确定性 ChatML 模拟分词器，用于验证末轮监督掩码。"""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(ch) for ch in text]}


def test_encode_last_assistant_only_supervises_final_turn():
    tok = _DummyChatMLTokenizer()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "OLD_SYNTHETIC"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "FINAL_GOLD"},
    ]
    out = colab_train.encode_last_assistant_sft(tok, messages, max_seq_len=512)
    ids = out["input_ids"]
    labels = out["labels"]
    assert len(ids) == len(labels) == len(out["attention_mask"])

    supervised_text = "".join(chr(tid) for tid, lbl in zip(ids, labels) if lbl != -100)
    assert supervised_text == "FINAL_GOLD<|im_end|>\n"
    assert "OLD_SYNTHETIC" not in supervised_text


def test_colab_zip_only_jsonl_and_no_secrets_or_zh_train():
    summary = pack_colab_data.build_pack()
    zip_path = REPO / summary["colab_zip_path"]
    assert zip_path.exists()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert names, "zip 不能为空"
        assert all(name.endswith(".jsonl") for name in names)
        assert not any(".secrets" in name or name.endswith(".key") for name in names)

        for name in names:
            text = zf.read(name).decode("utf-8")
            assert not pack_colab_data.SECRET_PATTERN.search(text), f"{name} 泄漏敏感信息"
            if name != "eval/markdown-rp-probes.jsonl":
                assert not re.search(r"[\u4e00-\u9fff]", text), f"{name} 含中文字符"


def test_eval_markdown_summary():
    probes = [
        json.loads(line)
        for line in (REPO / "data/eval/markdown-rp-probes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {p["id"]: p for p in probes}
    fake_rows = []
    for p in probes:
        if p["lang"] == "zh":
            out = "### 装备清单\n- 帐篷\n- 雨衣\n*他推开酒馆木门，低声说道。*"
        elif p["group"] == "casual_nolist":
            out = "Ugh, dead coffee maker on a rainy morning is brutal."
        else:
            out = "### Status\n- Tip 1\n- Tip 2\n*She wiped the table.*"
        fake_rows.append({"id": p["id"], "group": p["group"], "tag": "lora", "output": out})

    summary = colab_eval.summarize_markdown(fake_rows, by_id)["lora"]
    assert summary["list_compliance"] == "5/5"
    assert summary["header_compliance"] == "4/4"
    assert summary["zh_output_ok"] == "3/3"
    assert summary["casual_nolist_ok"] is True
