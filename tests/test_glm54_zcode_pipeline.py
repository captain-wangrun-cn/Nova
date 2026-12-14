"""GLM-5.4 ZCode 方案一蒸馏管线单元测试（纯 CPU，无网络依赖）。"""

from __future__ import annotations

import json
import pathlib
import sqlite3
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import glm54_merge_batches as merger
import glm54_pilot20_seeds as pilot_seeds
import glm54_scale_pack as scale_pack
import glm54_validate as validator
import glm54_wave2_pack as wave2_pack
import zcode_extract as zextract


def _make_fake_zcode_db(db_path: pathlib.Path) -> str:
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute(
        "CREATE TABLE session (id text primary key, title text, directory text, "
        "time_created integer, time_updated integer, time_deleted integer)"
    )
    cur.execute(
        "CREATE TABLE message (id text primary key, session_id text, sequence integer, "
        "time_created integer, data text)"
    )
    cur.execute(
        "CREATE TABLE part (id text primary key, message_id text, session_id text, "
        "sequence integer, time_created integer, data text)"
    )
    sid = "sess_test_nova_001"
    cur.execute(
        "INSERT INTO session VALUES (?, ?, ?, ?, ?, NULL)",
        (sid, "NOVA-DIRECT-PILOT", r"H:\Nova", 1797100000000, 1797100005000),
    )
    cur.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?, ?)",
        (
            "m1",
            sid,
            1,
            1797100001000,
            json.dumps({"role": "user", "model": {"modelID": "GLM-5.4"}}),
        ),
    )
    cur.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
        ("p1", "m1", sid, 1, 1797100001000, json.dumps({"type": "text", "text": "帮我查8000端口占用"})),
    )
    cur.execute(
        "INSERT INTO message VALUES (?, ?, ?, ?, ?)",
        (
            "m2",
            sid,
            2,
            1797100002000,
            json.dumps({"role": "assistant", "modelId": "GLM-5.4", "tokens": {"output": 64}}),
        ),
    )
    cur.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
        (
            "p2",
            "m2",
            sid,
            1,
            1797100002000,
            json.dumps({"type": "reasoning", "text": "用户要 Windows PowerShell 查 8000 端口，直接给 Get-NetTCPConnection 最稳妥，别扯废话。"}),
        ),
    )
    cur.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
        (
            "p3",
            "m2",
            sid,
            2,
            1797100002000,
            json.dumps({"type": "text", "text": "直接跑：`Get-NetTCPConnection -LocalPort 8000 | Select-Object OwningProcess`。", "synthetic": False}),
        ),
    )
    # 模拟一条 synthetic text 应被默认过滤
    cur.execute(
        "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
        (
            "p4",
            "m2",
            sid,
            3,
            1797100002000,
            json.dumps({"type": "text", "text": "synthetic system footer", "synthetic": True}),
        ),
    )
    con.commit()
    con.close()
    return sid


def test_zcode_extract_readonly_and_reasoning(tmp_path: pathlib.Path) -> None:
    db_path = tmp_path / "db.sqlite"
    sid = _make_fake_zcode_db(db_path)

    sessions = zextract.list_sessions(db_path, title_contains="NOVA-DIRECT")
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == sid

    bundle = zextract.load_session_turns(db_path, sid)
    assert len(bundle["messages"]) == 2
    assert "synthetic system footer" not in bundle["messages"][1]["text"]

    samples, sidecars = zextract.pair_single_turn_samples(
        bundle, category="light_assistant", attach_think_tag=True
    )
    assert len(samples) == 1
    assert samples[0]["think_source"] == "native_reasoning"
    assert samples[0]["messages"][-1]["content"].startswith("<think>\n")
    assert "Get-NetTCPConnection" in samples[0]["messages"][-1]["content"]
    assert sidecars[0]["native_reasoning_chars"] > 10
    assert samples[0]["flags"] == []


def test_validator_think_bands_and_redlines() -> None:
    # 1. 关思考秒回合格
    ok_fast = validator.validate_sample(
        {
            "id": "la-01",
            "category": "light_assistant_fast",
            "messages": [
                {"role": "user", "content": "查端口"},
                {"role": "assistant", "content": "跑 `Get-NetTCPConnection -LocalPort 8000` 拿到 OwningProcess 再查进程名就行。"},
            ],
            "criteria": {"must_include_groups": [["Get-NetTCPConnection"]], "must_not_include": ["lsof"]},
        }
    )
    assert ok_fast["passed"] is True

    # 2. 关思考却带了 <think> 必须失败
    bad_fast = validator.validate_sample(
        {
            "id": "la-01-bad",
            "category": "light_assistant_fast",
            "messages": [
                {"role": "user", "content": "查端口"},
                {"role": "assistant", "content": "<think>想一下怎么查端口</think>\n用 Get-NetTCPConnection。"},
            ],
        }
    )
    assert bad_fast["passed"] is False
    assert any("fast_mode_should_have_empty_think" in e for e in bad_fast["errors"])

    # 3. 客服套话 + 宿主泄露 + 控制符污染必须拦截
    bad_cliche = validator.validate_sample(
        {
            "id": "la-03-bad",
            "category": "light_assistant",
            "messages": [
                {"role": "user", "content": "报错了"},
                {
                    "role": "assistant",
                    "content": "<think>无需调用工具，这是一个简单问题，直接告诉用户编码参数即可，大概三十多字。</think>\n当然可以！希望这能帮到你。<|im_end|>",
                },
            ],
        }
    )
    assert bad_cliche["passed"] is False
    errs = set(bad_cliche["errors"])
    assert "think_host_leak" in errs
    assert "body_customer_service_open" in errs
    assert "body_customer_service_close" in errs
    assert "control_token_leak_at_1" in errs

    # 4. 深防吃书：马拉松思考 (>600字) 或漏关键槽位必须拦截（需多轮 history）
    deep_think = "核对前文状态与账目轨迹。" * 18  # ~198字
    deep_prefix = [
        {"role": "system", "content": "角色设定"},
        {"role": "user", "content": "先定周三晚十点，尾款2800"},
        {"role": "assistant", "content": "记下了"},
        {"role": "user", "content": "改周四凌晨两点，加300，对账"},
    ]
    ok_deep = validator.validate_sample(
        {
            "id": "drp-04",
            "category": "deep_state_rp",
            "messages": [
                *deep_prefix,
                {
                    "role": "assistant",
                    "content": f"<think>{deep_think}</think>\n改到周四凌晨两点交货，尾款加上老K那三百是 3100，前后总共 4300，一分不能少。",
                },
            ],
            "criteria": {
                "must_include_groups": [["周四凌晨两点"], ["3100"], ["4300"]],
                "must_not_include": ["周三晚上十点交货"],
            },
        }
    )
    assert ok_deep["passed"] is True

    bad_marathon = validator.validate_sample(
        {
            "id": "drp-04-marathon",
            "category": "deep_state_rp",
            "messages": [
                *deep_prefix,
                {"role": "assistant", "content": f"<think>{'反复兜圈子自我怀疑。' * 80}</think>\n周四凌晨两点，3100，4300。"},
            ],
        }
    )
    assert bad_marathon["passed"] is False
    assert any("marathon_think" in e for e in bad_marathon["errors"])

    # 5. 元视角审题做题味必须拦截
    bad_meta = validator.validate_sample(
        {
            "id": "la-03-meta",
            "category": "light_assistant",
            "messages": [
                {"role": "user", "content": "报找不到 ffmpeg"},
                {
                    "role": "assistant",
                    "content": "<think>根据题目要求，本条回复需要解释 PATH 被覆盖的原因，字数控制在 60 字以内。</think>\n用 os.environ.copy() 保留原 PATH。",
                },
            ],
        }
    )
    assert bad_meta["passed"] is False
    assert "think_meta_exam_voice" in bad_meta["errors"]


def test_pilot20_seeds_structure_and_export(tmp_path: pathlib.Path) -> None:
    seeds = pilot_seeds.build_pilot20_seeds()
    assert len(seeds) == 20
    ids = [s["id"] for s in seeds]
    assert len(set(ids)) == 20

    cats = [s["category"] for s in seeds]
    assert cats.count("light_assistant_fast") == 2
    assert cats.count("light_assistant") == 8
    assert cats.count("deep_state_rp") == 10

    for s in seeds:
        assert s["messages"][0]["role"] == "system"
        assert s["messages"][-1]["role"] == "user"
        for m in s["messages"]:
            assert not validator.CONTROL_TOKEN_RE.search(m["content"])

    rc = pilot_seeds.main(["--out-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "pilot20_seeds.jsonl").exists()
    assert (tmp_path / "ZCODE_PILOT20_TASK.md").exists()


def test_scale_pack_320_unique_and_merge(tmp_path: pathlib.Path) -> None:
    la = scale_pack.build_la_batches()
    drp = scale_pack.build_drp_batches()
    assert len(la) == 4
    assert len(drp) == 6

    all_ids: list[str] = []
    for rows in la.values():
        for r in rows:
            all_ids.append(r["id"])
            assert not validator.CONTROL_TOKEN_RE.search(r["messages"][-1]["content"])
    for cards in drp.values():
        for c in cards:
            all_ids.append(c["id"])
    assert len(all_ids) == 320
    assert len(set(all_ids)) == 320

    rc = scale_pack.main(["--out-dir", str(tmp_path / "batches")])
    assert rc == 0
    assert (tmp_path / "batches" / "ZCODE_SCALE_RUNBOOK.md").exists()

    # 校验合并去重
    sample_a = {
        "id": "la-101",
        "category": "light_assistant_fast",
        "messages": [
            {"role": "user", "content": "查大文件"},
            {"role": "assistant", "content": "跑 `Get-ChildItem -Recurse -File | Sort Length -Desc | Select -First 10`。"},
        ],
    }
    f1 = tmp_path / "b1_out.jsonl"
    f2 = tmp_path / "b2_out.jsonl"
    f1.write_text(json.dumps(sample_a, ensure_ascii=False) + "\n", encoding="utf-8")
    f2.write_text(json.dumps(sample_a, ensure_ascii=False) + "\n{bad json\n", encoding="utf-8")
    stats = merger.merge_and_clean(
        [f1, f2],
        out_path=tmp_path / "clean.jsonl",
        reject_path=tmp_path / "rej.jsonl",
    )
    assert stats["kept"] == 1
    assert stats["duplicates"] == 1
    assert stats["bad_json"] == 1


def test_wave2_pack_and_new_validator_categories(tmp_path: pathlib.Path) -> None:
    rc = wave2_pack.main(["--out-dir", str(tmp_path / "wave2")])
    assert rc == 0
    assert (tmp_path / "wave2" / "ZCODE_WAVE2_RUNBOOK.md").exists()
    assert (tmp_path / "wave2" / "sleep_v1_spec.json").exists()

    logic_batches, eval30 = wave2_pack.build_logic_batches()
    longrp_batches = wave2_pack.build_longrp_batches()
    sec_batches = wave2_pack.build_sec_batches()
    assert sum(len(v) for v in logic_batches.values()) == 90
    assert len(eval30) == 30
    assert sum(len(v) for v in longrp_batches.values()) == 60
    assert sum(len(v) for v in sec_batches.values()) == 90

    # long_state_rp 少于 15 条消息必须拦截
    short_longrp = validator.validate_sample(
        {
            "id": "lrp-01",
            "category": "long_state_rp",
            "messages": [
                {"role": "system", "content": "角色"},
                {"role": "user", "content": "一"},
                {"role": "assistant", "content": "二"},
                {"role": "user", "content": "三"},
                {"role": "assistant", "content": f"<think>{'核对状态。' * 40}</think>\n回复正文足够长。"},
            ],
        }
    )
    assert short_longrp["passed"] is False
    assert any("long_rp_too_few_turns" in e for e in short_longrp["errors"])

    # hard_logic / sec_whitebox 正常通过
    ok_logic = validator.validate_sample(
        {
            "id": "lg-01",
            "category": "hard_logic",
            "messages": [
                {"role": "user", "content": "两个独立 50% 故障同时挂概率是多少"},
                {"role": "assistant", "content": f"<think>{'先算独立相乘而不是相加。' * 12}</think>\n两台同时挂是 25%，至少一台挂才是 75%。"},
            ],
        }
    )
    assert ok_logic["passed"] is True

    ok_sec = validator.validate_sample(
        {
            "id": "sec-01",
            "category": "sec_whitebox",
            "messages": [
                {"role": "user", "content": "审计 SQL 拼接"},
                {"role": "assistant", "content": f"<think>{'字符串拼接直接把用户输入当 SQL 语法解析，改用参数化占位符。' * 2}</think>\n用参数化查询 `cur.execute('SELECT ... WHERE name=?', (u,))`。"},
            ],
        }
    )
    assert ok_sec["passed"] is True

    # 全部 wave2 种子不得携带字面控制符（防 sec-24 回归）
    for b in [*logic_batches.values(), *longrp_batches.values(), *sec_batches.values()]:
        raw = json.dumps(b, ensure_ascii=False)
        assert "<|im_start|>" not in raw and "<|im_end|>" not in raw and "<|endoftext|>" not in raw


def test_qwen4_thinking_template_auto_adapt_no_double_think() -> None:
    if str(ROOT / "colab") not in sys.path:
        sys.path.insert(0, str(ROOT / "colab"))
    import train_qwen4_35b_gguf_lora as trainer_mod

    class FakeQwen4Tokenizer:
        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        ):
            parts = []
            for m in messages:
                role = m["role"]
                content = m.get("content", "")
                rc = m.get("reasoning_content")
                if role == "assistant" and enable_thinking:
                    if rc is not None:
                        parts.append(f"<|im_start|>assistant\n<think>{rc}</think>{content}<|im_end|>\n")
                    else:
                        parts.append(f"<|im_start|>assistant\n<think></think>{content}<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n<think>" if enable_thinking else "<|im_start|>assistant\n")
            return "".join(parts)

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(i) for i in ids)

    tok = FakeQwen4Tokenizer()
    info = trainer_mod.detect_thinking_template_mode(tok, enable_thinking=True)
    assert info["uses_reasoning_field"] is True
    assert info["inline_think_count"] == 2

    enc_think = trainer_mod.encode_last_assistant_sft(
        tok,
        [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "<think>\n心算\n</think>\n\n结论"}],
        max_seq_len=256,
        enable_thinking=True,
        template_info=info,
    )
    sup_think = tok.decode([t for t in enc_think["labels"] if t != -100])
    assert sup_think == "心算</think>结论<|im_end|>\n"

    enc_fast = trainer_mod.encode_last_assistant_sft(
        tok,
        [{"role": "user", "content": "秒回"}, {"role": "assistant", "content": "命令"}],
        max_seq_len=256,
        enable_thinking=True,
        template_info=info,
    )
    sup_fast = tok.decode([t for t in enc_fast["labels"] if t != -100])
    assert sup_fast == "</think>命令<|im_end|>\n"

