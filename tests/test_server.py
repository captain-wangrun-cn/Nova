"""酒馆 OpenAI 兼容 API 与流式图解码的单元测试（无需 GPU 大模型）。"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import chatfmt  # noqa: E402
from nova.stream import SamplingConfig, StopTextBuffer, iter_graph_generate, sample_next_token  # noqa: E402
from server import (  # noqa: E402
    build_sampling_config,
    extract_text_content,
    fit_prompt_tokens,
    longest_common_prefix,
    make_handler,
    normalize_messages,
    render_prompt_text,
)


class _FakeCache:
    def __init__(self) -> None:
        self.pos = torch.zeros(1, dtype=torch.long)


class _FakeGraphDecoder:
    """模拟 `GraphDecoder`：prefill 产出第 0 个词，step 产出后续词。"""

    def __init__(self, seq: list[int], vocab: int = 32, max_len: int = 64) -> None:
        self.seq = seq
        self.vocab = vocab
        self.max_len = max_len
        self.cache = _FakeCache()
        self.input_ids = torch.zeros(1, 1, dtype=torch.long)
        self._captured = False
        self.idx = 0
        self.prefill_calls: list[tuple[list[int], int, bool]] = []
        self.committed: list[int] = []

    def _logits_for(self, tok_id: int) -> torch.Tensor:
        t = torch.full((1, 1, self.vocab), -10.0)
        t[0, 0, tok_id] = 10.0
        return t

    def prefill(self, ids: torch.Tensor, offset: int | None = None, reset: bool = True) -> torch.Tensor:
        off = 0 if offset is None else int(offset)
        self.prefill_calls.append((ids[0].tolist(), off, reset))
        self.cache.pos.fill_(off + ids.shape[1])
        self.idx = 0
        tok0 = self.seq[0]
        # 故意写入一个不同的 argmax 以模拟采样覆盖场景
        self.input_ids.fill_(tok0)
        return self._logits_for(tok0)

    def capture(self) -> None:
        self._captured = True

    def step(self) -> torch.Tensor:
        self.committed.append(int(self.input_ids.item()))
        self.cache.pos.add_(1)
        self.idx += 1
        tok = self.seq[self.idx] if self.idx < len(self.seq) else self.seq[-1]
        self.input_ids.fill_(tok)
        return self._logits_for(tok)


def test_iter_graph_generate_keeps_first_token_and_tracks_commits():
    dec = _FakeGraphDecoder([5, 8, 13, 2], vocab=32)
    prompt = torch.tensor([[1, 3, 4]], dtype=torch.long)
    commits: list[int] = []
    out = list(
        iter_graph_generate(
            dec,
            prompt,
            stop_ids={2},
            max_new=10,
            sampling=SamplingConfig(temperature=0.0),
            on_step_commit=commits.append,
        )
    )
    assert out == [5, 8, 13]
    assert dec._captured is True
    # 停在 stop_id=2 时，最后一个已 yield 的 13 由第 3 次 step() 写进 cache（即 stop 检查前），
    # 因此 committed 正好等于 [5, 8, 13]
    assert commits == [5, 8, 13]
    assert dec.committed == [5, 8, 13]


def test_iter_graph_generate_stops_at_token_zero():
    dec = _FakeGraphDecoder([2, 8, 9], vocab=32)
    prompt = torch.tensor([[1, 3]], dtype=torch.long)
    out = list(
        iter_graph_generate(
            dec,
            prompt,
            stop_ids={2},
            max_new=5,
            sampling=SamplingConfig(temperature=0.0),
        )
    )
    assert out == []
    assert dec._captured is False
    assert dec.committed == []


def test_sample_next_token_min_p_filters_tail():
    logits = torch.tensor([[10.0, 9.9, 0.0, -5.0]])
    cfg = SamplingConfig(temperature=1.0, top_k=4, top_p=1.0, min_p=0.5)
    gen = torch.Generator().manual_seed(42)
    picks = {int(sample_next_token(logits, cfg, generator=gen).item()) for _ in range(30)}
    assert picks.issubset({0, 1})


def test_stop_text_buffer_cross_chunk_and_flush():
    buf = StopTextBuffer(["\nUser:", "END"])
    chunks = ["Hello ", "wor", "ld!\nUs", "er: ignore", " rest"]
    emitted = "".join(buf.feed(c) for c in chunks) + buf.flush()
    assert emitted == "Hello world!"
    assert buf.stopped is True

    buf2 = StopTextBuffer(["\nUser:"])
    emitted2 = "".join(buf2.feed(c) for c in ["Hi ", "there", "!"]) + buf2.flush()
    assert emitted2 == "Hi there!"
    assert buf2.stopped is False


def test_normalize_messages_preserves_all_system_blocks():
    raw = [
        {"role": "system", "content": "Head 1"},
        {"role": "developer", "content": [{"type": "text", "text": "Head 2"}]},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "system", "content": "Author Note"},
        {"role": "user", "content": "Next"},
        {"role": "system", "content": "Post History"},
    ]
    norm = normalize_messages(raw)
    assert norm[0] == {"role": "system", "content": "Head 1\n\nHead 2"}
    joined = "\n".join(m["content"] for m in norm)
    assert "Author Note" in joined
    assert "Post History" in joined
    assert extract_text_content([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "a\nb"


class _FakeTok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = [f"{chatfmt.IM_START}{m['role']}\n{m['content']}{chatfmt.IM_END}\n" for m in messages]
        if add_generation_prompt:
            parts.append(f"{chatfmt.IM_START}assistant\n")
        return "".join(parts)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_render_prompt_assistant_prefill_and_fit():
    tok = _FakeTok()
    msgs = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Sure,"},
    ]
    rendered = render_prompt_text(tok, msgs)
    assert rendered.endswith(f"{chatfmt.IM_START}assistant\nSure,")
    assert not rendered.endswith(chatfmt.IM_END)

    long_msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "A" * 50},
        {"role": "assistant", "content": "B" * 50},
        {"role": "user", "content": "C" * 10},
    ]
    ids, max_new = fit_prompt_tokens(tok, long_msgs, max_len=120, reserve_new=20)
    assert len(ids) + max_new <= 120
    assert longest_common_prefix([1, 2, 3, 4], [1, 2, 9]) == 2


class _FakeEngine:
    def __init__(self) -> None:
        self.model_id = "nova-dual-4b-trained"
        self.enable_prefix_cache = True
        self.dec = argparse.Namespace(max_len=4096, quant="off", cross_mode="predictive")

    def stream_chat(self, raw_messages, *, sampling, max_tokens, stops):
        yield {"delta": "Hello"}
        yield {"delta": " world"}
        yield {
            "done": True,
            "finish_reason": "stop",
            "prompt_tokens": 12,
            "cached_tokens": 4,
            "completion_tokens": 2,
            "prefill_ms": 15.0,
            "tok_per_s": 50.0,
        }


def test_openai_http_endpoints_and_sse():
    defaults = argparse.Namespace(
        max_new=256,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        min_p=0.05,
        repetition_penalty=1.05,
        seed=None,
    )
    sampling = build_sampling_config({"frequency_penalty": 1.0}, defaults)
    assert sampling.repetition_penalty == pytest.approx(1.1)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(_FakeEngine(), defaults))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            models = json.loads(r.read().decode("utf-8"))
        assert models["data"][0]["id"] == "nova-dual-4b-trained"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "model": "nova-dual-4b-trained",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            comp = json.loads(r.read().decode("utf-8"))
        assert comp["choices"][0]["message"]["content"] == "Hello world"
        assert comp["usage"]["total_tokens"] == 14

        req_sse = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "model": "nova-dual-4b-trained",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_sse, timeout=5) as r:
            body = r.read().decode("utf-8")
        lines = [l for l in body.splitlines() if l.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(l[6:])["choices"][0]["delta"].get("content", "") for l in lines[:-1]]
        assert "".join(chunks) == "Hello world"
    finally:
        srv.shutdown()
        srv.server_close()


def test_nova_engine_waits_for_incomplete_utf8_token():
    from server import NovaEngine

    class _SplitUtf8Tok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "prompt"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 3]}

        def decode(self, ids, skip_special_tokens=True):
            # 模拟 token 10 为半个中文字符（返回 \ufffd），token 10+11 拼出 "你好"
            if ids == [10]:
                return "\ufffd"
            if ids == [10, 11]:
                return "你好"
            return ""

    class _TinyModel:
        class _Inner:
            class _Embed:
                weight = torch.zeros(32, 4)

            embed_tokens = _Embed()

        model = _Inner()

    dec = _FakeGraphDecoder([10, 11, 2], vocab=32)
    dec.quant = "off"
    dec.swa_window = 0
    eng = NovaEngine(
        tok=_SplitUtf8Tok(),
        nova=_TinyModel(),
        dec=dec,
        stop_ids={2},
        model_id="test",
        enable_prefix_cache=False,
    )
    events = list(
        eng.stream_chat(
            [{"role": "user", "content": "hi"}],
            sampling=SamplingConfig(temperature=0.0),
            max_tokens=10,
            stops=[],
        )
    )
    deltas = [e["delta"] for e in events if "delta" in e]
    assert deltas == ["你好"]
    assert "\ufffd" not in "".join(deltas)
