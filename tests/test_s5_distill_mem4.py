"""第四轮蒸馏入口纯 CPU 回归，不调用网关。"""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from s5_distill_mem4 import fingerprint, parse_response, pending_specs, request_args, rubric_check

MODEL = "claude-opus-4-6-thinking"
BASE = "http://example.invalid"


def spec():
    return {"id": "s5f-test", "messages": [{"role": "system", "content": "Be natural."},
                                               {"role": "user", "content": "What now?"}], "max_tokens": 4096}


def response():
    return {"model": MODEL, "stop_reason": "end_turn", "content": [
        {"type": "thinking", "thinking": "Hidden reasoning."},
        {"type": "text", "text": "Use Morgan for Wednesday."}],
        "usage": {"input_tokens": 20, "output_tokens": 50}}


def test_request_uses_explicit_high_and_adaptive():
    request = request_args(spec(), MODEL)
    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "high"}
    assert request["system"] == "Be natural."
    assert all(m["role"] != "system" for m in request["messages"])
    assert "temperature" not in request and "top_p" not in request


@pytest.mark.parametrize("change", ["model", "stop", "empty", "tool"])
def test_invalid_response_does_not_become_training_data(change):
    body = response()
    if change == "model":
        body["model"] = "other-teacher"
    elif change == "stop":
        body["stop_reason"] = "max_tokens"
    elif change == "empty":
        body["content"] = body["content"][:1]
    else:
        body["content"].append({"type": "tool_use"})
    with pytest.raises(ValueError):
        parse_response(body, MODEL)


def test_thinking_only_goes_to_separate_return_value():
    text, reasoning, meta = parse_response(response(), MODEL)
    assert "Hidden" not in text
    assert reasoning == "Hidden reasoning."
    assert meta["effort_effective"] == "unverified"
    assert meta["finish_reason"] == "stop"


def test_resume_verifies_prompt_and_sidecar():
    s = spec()
    digest = fingerprint(s, model=MODEL, base_url=BASE)
    row = {"id": s["id"], "messages": s["messages"] + [{"role": "assistant", "content": "Fine."}],
           "meta": {"request_hash": digest}}
    sidecar = {"id": s["id"], "request_hash": digest}
    assert pending_specs([s], [row], [sidecar], model=MODEL, base_url=BASE) == []
    for rows, sidecars in [([row, row], [sidecar]), ([row], []), ([row], [{**sidecar, "request_hash": "old"}])]:
        with pytest.raises(ValueError):
            pending_specs([s], rows, sidecars, model=MODEL, base_url=BASE)
    changed = copy.deepcopy(s)
    changed["messages"][-1]["content"] = "Changed question."
    with pytest.raises(ValueError):
        pending_specs([changed], [row], [sidecar], model=MODEL, base_url=BASE)


def test_rubric_requires_every_group_not_just_entity():
    rubric = {"required_all_groups": [["Morgan"], ["Wednesday"]], "forbidden_patterns": [r"send.*Friday"]}
    assert rubric_check("Send it to Morgan.", rubric)["lexical_pass"] is False
    assert rubric_check("Send it to Morgan on Friday, not Wednesday.", rubric)["lexical_pass"] is False
    result = rubric_check("Send it to Morgan on Wednesday.", rubric)
    assert result["lexical_pass"] is True
    assert result["semantic_verified"] is False


def _mock_cli(monkeypatch, tmp_path, replies, *, max_requests=2):
    import types
    import s5_distill_mem4 as module
    import s5_mem_seeds4
    import anthropic

    paths = {name: tmp_path / f"{name}.jsonl" for name in ["raw", "reasoning", "ledger"]}
    key = tmp_path / "test.key"
    key.write_text("test-only", encoding="utf-8")
    monkeypatch.setattr(s5_mem_seeds4, "build_specs_v4", lambda: [spec()])
    monkeypatch.setattr(module, "token_lengths", lambda *_: {"min": 12, "max": 12})
    monkeypatch.setattr(module.time, "sleep", lambda *_: None)
    queue = iter(replies)
    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs["max_retries"] == 0
            self.messages = self
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
        def create(self, **kwargs):
            assert kwargs["output_config"] == {"effort": "high"}
            item = next(queue)
            if isinstance(item, Exception):
                raise item
            return types.SimpleNamespace(model_dump=lambda: item)
    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    monkeypatch.setattr(sys, "argv", ["s5_distill_mem4", "--key-path", str(key), "--out", str(paths["raw"]),
                                    "--reasoning-out", str(paths["reasoning"]), "--ledger", str(paths["ledger"]),
                                    "--max-requests", str(max_requests)])
    return module, paths


def test_cli_truncated_response_is_billed_but_not_written(monkeypatch, tmp_path):
    body = response()
    body["stop_reason"] = "max_tokens"
    module, paths = _mock_cli(monkeypatch, tmp_path, [body])
    with pytest.raises(SystemExit):
        module.main()
    events = module.read_jsonl(paths["ledger"])
    assert [e["event"] for e in events] == ["request_started", "request_failed"]
    assert events[-1]["usage"]["output_tokens"] == 50
    assert not paths["raw"].exists()


def test_cli_transient_retry_counts_both_requests(monkeypatch, tmp_path):
    import anthropic
    import httpx
    error = anthropic.APIConnectionError(request=httpx.Request("POST", BASE))
    module, paths = _mock_cli(monkeypatch, tmp_path, [error, response()])
    module.main()
    events = module.read_jsonl(paths["ledger"])
    assert sum(e["event"] == "request_started" for e in events) == 2
    assert len(module.read_jsonl(paths["raw"])) == 1
    assert module.read_jsonl(paths["reasoning"])[0]["reasoning"] == "Hidden reasoning."
    assert "Hidden reasoning" not in str(module.read_jsonl(paths["raw"])[0]["messages"])


def test_cli_prior_ledger_limit_blocks_new_call(monkeypatch, tmp_path):
    module, paths = _mock_cli(monkeypatch, tmp_path, [], max_requests=1)
    module.append_row(paths["ledger"], {"event": "request_started", "call": 1, "id": "old-failure"})
    with pytest.raises(SystemExit):
        module.main()
    assert len(module.read_jsonl(paths["ledger"])) == 1
    assert not paths["raw"].exists()
