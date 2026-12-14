r"""Nova OpenAI 兼容本地 API 服务（适配酒馆 SillyTavern）。

提供标准的：
- `GET  /health`
- `GET  /v1/models`（及 `/models`）
- `POST /v1/chat/completions`（及 `/chat/completions`，支持流式 SSE 与非流式）

用法示例（在酒馆选 Chat Completion -> Custom OpenAI-compatible，填 `http://127.0.0.1:8000/v1`）：

```powershell
# 1. 双通路 + D64 部署首选权重（armCbest，推荐）
.\.venv\Scripts\python.exe src\server.py --paths 2 --ckpt .tmp\s5-train-ab\armC\cross_blocks.best.pt

# 2. 长上下文模式（如 8K 世界书）：开 int8 KV + 分块 prefill
.\.venv\Scripts\python.exe src\server.py --paths 2 --ckpt .tmp\s5-train-ab\armC\cross_blocks.best.pt --max-len 8192 --kv int8 --prefill-chunk 1024

# 3. 单通路最快基座对照（~71 tok/s）
.\.venv\Scripts\python.exe src\server.py --paths 1
```
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HOME", str(ROOT / ".hf-cache"))
os.environ.setdefault("TMP", str(ROOT / ".tmp"))
os.environ.setdefault("TEMP", os.environ["TMP"])
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".tmp" / "triton-cache"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".tmp" / "inductor-cache"))

import chatfmt  # noqa: E402
from nova.stream import SamplingConfig, StopTextBuffer, iter_graph_generate  # noqa: E402


# ---- 消息标准化与上下文窗口管理（纯逻辑，可直接单测） ----


def extract_text_content(content: Any) -> str:
    """兼容 OpenAI 字符串或分段列表格式 `[{"type": "text", "text": "..."}]`。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" or "text" in item:
                    parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def normalize_messages(raw_messages: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """规整 OpenAI messages 列表，并防止 Qwen3-VL 模板吞掉多段 system。

    实测 Qwen3-VL 的 Jinja 模板只渲染第 0 条 `system`，其余 `system` 会被静默丢弃。
    酒馆经常发送多个 `system`（预设/世界书/作者注释/Post-History Instructions），因此：
    1. 开头连续的 `system`/`developer` 合并为首条 `system`；
    2. 对话中间或末尾出现的 `system` 附加到相邻 `user` 消息中（保留位置权重而不被吞掉）。
    """
    cleaned: list[dict[str, str]] = []
    for msg in raw_messages:
        role = str(msg.get("role", "user")).lower()
        if role == "developer":
            role = "system"
        elif role not in chatfmt.VALID_ROLES:
            role = "user"
        text = extract_text_content(msg.get("content"))
        if not text and role == "system":
            continue
        cleaned.append({"role": role, "content": text})

    if not cleaned:
        raise ValueError("messages 不能为空")

    head_sys: list[str] = []
    idx = 0
    while idx < len(cleaned) and cleaned[idx]["role"] == "system":
        head_sys.append(cleaned[idx]["content"])
        idx += 1

    out: list[dict[str, str]] = []
    if head_sys:
        out.append({"role": "system", "content": "\n\n".join(head_sys)})

    pending_sys: list[str] = []
    for msg in cleaned[idx:]:
        role, text = msg["role"], msg["content"]
        if role == "system":
            if text:
                pending_sys.append(text)
            continue
        if pending_sys and role == "user":
            note = "\n\n".join(pending_sys)
            text = f"[System Note]\n{note}\n\n{text}" if text else f"[System Note]\n{note}"
            pending_sys.clear()
        elif pending_sys and role == "assistant":
            # 若前面已经出现 user 且夹了 system，附在上一条 user 末尾或新建一条 user 承接
            note = "\n\n".join(pending_sys)
            pending_sys.clear()
            if out and out[-1]["role"] == "user":
                prev = out[-1]["content"]
                out[-1]["content"] = f"{prev}\n\n[System Note]\n{note}" if prev else f"[System Note]\n{note}"
            else:
                out.append({"role": "user", "content": f"[System Note]\n{note}"})
        out.append({"role": role, "content": text})

    if pending_sys:
        note = "\n\n".join(pending_sys)
        if out and out[-1]["role"] == "user":
            prev = out[-1]["content"]
            out[-1]["content"] = f"{prev}\n\n[System Note]\n{note}" if prev else f"[System Note]\n{note}"
        else:
            out.append({"role": "user", "content": f"[System Note]\n{note}"})

    return out


def render_prompt_text(tok, messages: Sequence[dict[str, str]]) -> str:
    """用 `chatfmt.render` 渲染 prompt，并支持末条为 assistant 的续写（Prefill）模式。"""
    if messages and messages[-1]["role"] == "assistant":
        text = chatfmt.render(tok, messages, add_generation_prompt=False)
        for suffix in (f"{chatfmt.IM_END}\n", chatfmt.IM_END):
            if text.endswith(suffix):
                return text[: -len(suffix)]
        return text
    return chatfmt.render(tok, messages, add_generation_prompt=True)


def fit_prompt_tokens(
    tok,
    messages: list[dict[str, str]],
    max_len: int,
    reserve_new: int,
) -> tuple[list[int], int]:
    """裁剪历史使 `len(ids) < max_len` 并尽量留出 `reserve_new` 给生成。

    返回 `(token_ids, actual_max_new)`。
    """
    head = [m for m in messages if m["role"] == "system"]
    turns = [m for m in messages if m["role"] != "system"]
    min_gen = min(max(1, reserve_new), max(1, max_len // 8))

    while True:
        cur_msgs = head + turns
        text = render_prompt_text(tok, cur_msgs)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) + min_gen <= max_len:
            avail = max_len - len(ids)
            return ids, min(reserve_new, avail)
        if len(turns) <= 1:
            keep = max(1, max_len - min_gen)
            ids = ids[-keep:]
            return ids, min(reserve_new, max_len - len(ids))
        turns = turns[2:] if len(turns) >= 2 else turns[1:]


def longest_common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    """计算两个 token 序列的公共前缀长度。"""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def parse_stop_sequences(raw_stop: Any) -> list[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        return [str(s) for s in raw_stop if s]
    return []


def build_sampling_config(body: dict[str, Any], defaults: argparse.Namespace) -> SamplingConfig:
    temp = body.get("temperature", defaults.temperature)
    top_p = body.get("top_p", defaults.top_p)
    top_k = body.get("top_k", defaults.top_k)
    min_p = body.get("min_p", defaults.min_p)
    rep = body.get("repetition_penalty")
    if rep is None:
        freq = float(body.get("frequency_penalty", 0.0) or 0.0)
        rep = 1.0 + 0.1 * freq if freq > 0 else defaults.repetition_penalty
    seed = body.get("seed", defaults.seed)
    return SamplingConfig(
        temperature=float(defaults.temperature if temp is None else temp),
        top_p=float(defaults.top_p if top_p is None else top_p),
        top_k=int(defaults.top_k if top_k is None else top_k),
        min_p=float(defaults.min_p if min_p is None else min_p),
        repetition_penalty=float(rep),
        seed=None if seed is None else int(seed),
    )


# ---- 推理引擎封装 ----


class NovaEngine:
    """线程安全的单卡 Nova 解码服务引擎（含前缀 KV cache 复用）。"""

    def __init__(
        self,
        *,
        tok,
        nova,
        dec,
        stop_ids: set[int],
        model_id: str,
        enable_prefix_cache: bool = True,
    ) -> None:
        import torch

        self.torch = torch
        self.tok = tok
        self.nova = nova
        self.dec = dec
        self.stop_ids = stop_ids
        self.model_id = model_id
        self.vocab_size = int(nova.model.embed_tokens.weight.shape[0])
        self.enable_prefix_cache = bool(
            enable_prefix_cache and dec.quant == "off" and not dec.swa_window
        )
        self.cached_kv_tokens: list[int] = []
        self.lock = threading.Lock()
        self.gen = torch.Generator(device="cuda")

    def stream_chat(
        self,
        raw_messages: Sequence[dict[str, Any]],
        *,
        sampling: SamplingConfig,
        max_tokens: int,
        stops: Sequence[str],
    ):
        """加锁执行一次生成，按事件字典流式产出 text delta 与统计信息。"""
        torch = self.torch
        messages = normalize_messages(raw_messages)

        with self.lock:
            prompt_ids, max_new = fit_prompt_tokens(
                self.tok, messages, self.dec.max_len, max_tokens
            )
            prompt_len = len(prompt_ids)
            if sampling.seed is not None:
                self.gen.manual_seed(sampling.seed)

            lcp = 0
            if self.enable_prefix_cache and self.cached_kv_tokens:
                lcp = longest_common_prefix(self.cached_kv_tokens, prompt_ids)
                # 至少留 1 个新 token 进 prefill 以算出第 0 个生成 token 的 logits
                lcp = min(lcp, max(0, prompt_len - 1))

            full_t = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
            prefill_t = full_t[:, lcp:] if lcp > 0 else full_t
            reset = lcp == 0

            seen_mask = torch.zeros(self.vocab_size, dtype=torch.bool, device="cuda")
            seen_mask.index_fill_(0, full_t[0], True)

            # 精确跟踪真正写进 KV cache 的 token 序列
            working_kv_tokens = list(prompt_ids)
            self.cached_kv_tokens = []

            def _on_commit(committed_tok: int) -> None:
                working_kv_tokens.append(committed_tok)

            t0 = time.perf_counter()
            t_prefill_box = [0.0]

            def _on_prefill() -> None:
                t_prefill_box[0] = time.perf_counter() - t0

            stop_buf = StopTextBuffer(stops)
            gen_ids: list[int] = []
            prev_text = ""
            finish_reason = "length"
            completed_cleanly = False

            try:
                for tok_id in iter_graph_generate(
                    self.dec,
                    prefill_t,
                    stop_ids=self.stop_ids,
                    max_new=max_new,
                    sampling=sampling,
                    seen_mask=seen_mask,
                    generator=self.gen,
                    prefill_offset=lcp,
                    reset=reset,
                    on_step_commit=_on_commit,
                    on_prefill_done=_on_prefill,
                ):
                    gen_ids.append(tok_id)
                    text = self.tok.decode(gen_ids, skip_special_tokens=True)
                    # Qwen 的 byte-level BPE 可能把单个汉字/emoji 拆成多 token，
                    # 末尾出现临时 `\ufffd` 时先等下一个 token 拼完整再吐出。
                    if text.endswith("\ufffd"):
                        continue
                    raw_delta = text[len(prev_text) :]
                    prev_text = text
                    if raw_delta:
                        safe_delta = stop_buf.feed(raw_delta)
                        if safe_delta:
                            yield {"delta": safe_delta}
                        if stop_buf.stopped:
                            finish_reason = "stop"
                            break
                else:
                    if not stop_buf.stopped and gen_ids:
                        final_text = self.tok.decode(gen_ids, skip_special_tokens=True)
                        if len(final_text) > len(prev_text):
                            safe_delta = stop_buf.feed(final_text[len(prev_text) :])
                            if safe_delta:
                                yield {"delta": safe_delta}
                    if len(gen_ids) < max_new and (prompt_len + len(gen_ids)) < self.dec.max_len:
                        finish_reason = "stop"

                tail = stop_buf.flush()
                if tail:
                    yield {"delta": tail}

                completed_cleanly = True
            finally:
                if completed_cleanly and self.enable_prefix_cache:
                    self.cached_kv_tokens = working_kv_tokens
                else:
                    self.cached_kv_tokens = []

            total_s = time.perf_counter() - t0
            prefill_s = t_prefill_box[0] or total_s
            decode_s = max(1e-6, total_s - prefill_s)
            n_gen = len(gen_ids)
            yield {
                "done": True,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_len,
                "cached_tokens": lcp,
                "completion_tokens": n_gen,
                "prefill_ms": prefill_s * 1000.0,
                "tok_per_s": n_gen / decode_s if n_gen else 0.0,
            }


# ---- HTTP Server（OpenAI Chat Completions 兼容） ----


def make_handler(engine: NovaEngine, defaults: argparse.Namespace):
    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            print(f"[HTTP] {self.client_address[0]} {format % args}", flush=True)

        def _read_body_bytes(self) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks: list[bytes] = []
                while True:
                    line = self.rfile.readline()
                    if not line:
                        break
                    size_hex = line.split(b";", 1)[0].strip()
                    size = int(size_hex, 16)
                    if size == 0:
                        while True:
                            trailer = self.rfile.readline()
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        break
                    chunks.append(self.rfile.read(size))
                    self.rfile.readline()
                return b"".join(chunks)
            length = int(self.headers.get("Content-Length", "0") or "0")
            return self.rfile.read(length) if length > 0 else b""

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/"):
                self._send_json(200, {
                    "status": "ok",
                    "model": engine.model_id,
                    "max_len": engine.dec.max_len,
                    "quant": engine.dec.quant,
                    "cross_mode": engine.dec.cross_mode,
                    "prefix_cache": engine.enable_prefix_cache,
                })
                return
            if path in ("/v1/models", "/models"):
                now = int(time.time())
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": engine.model_id,
                        "object": "model",
                        "created": now,
                        "owned_by": "nova-local",
                    }],
                })
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
                return

            try:
                raw_body = self._read_body_bytes()
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}", "type": "invalid_request_error"}})
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}})
                return

            try:
                stream = bool(body.get("stream", False))
                req_model = str(body.get("model") or engine.model_id)
                raw_max = body.get("max_tokens")
                if raw_max is None:
                    raw_max = body.get("max_completion_tokens")
                max_tokens = int(raw_max) if raw_max is not None and int(raw_max) > 0 else defaults.max_new
                stops = parse_stop_sequences(body.get("stop"))
                sampling = build_sampling_config(body, defaults)
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid parameters: {exc}", "type": "invalid_request_error"}})
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
            created = int(time.time())

            if not stream:
                try:
                    chunks: list[str] = []
                    stats: dict[str, Any] = {}
                    for ev in engine.stream_chat(messages, sampling=sampling, max_tokens=max_tokens, stops=stops):
                        if ev.get("done"):
                            stats = ev
                        else:
                            chunks.append(ev["delta"])
                    content = "".join(chunks)
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                    return
                except Exception as exc:
                    print(f"[ERR] 非流式生成失败: {type(exc).__name__}: {exc}", flush=True)
                    self._send_json(500, {"error": {"message": f"{type(exc).__name__}: {exc}", "type": "server_error"}})
                    return

                print(
                    f"[API] prompt={stats.get('prompt_tokens', 0)} (cached={stats.get('cached_tokens', 0)})"
                    f" gen={stats.get('completion_tokens', 0)} prefill={stats.get('prefill_ms', 0):.0f}ms"
                    f" speed={stats.get('tok_per_s', 0):.1f}tok/s",
                    flush=True,
                )
                self._send_json(200, {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": req_model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": stats.get("finish_reason", "stop"),
                    }],
                    "usage": {
                        "prompt_tokens": stats.get("prompt_tokens", 0),
                        "completion_tokens": stats.get("completion_tokens", 0),
                        "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
                    },
                })
                return

            # 流式 SSE
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def _send_sse(obj: dict[str, Any] | str) -> None:
                payload = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()

            try:
                _send_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                })
                stats = {}
                for ev in engine.stream_chat(messages, sampling=sampling, max_tokens=max_tokens, stops=stops):
                    if ev.get("done"):
                        stats = ev
                    else:
                        _send_sse({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"content": ev["delta"]}, "finish_reason": None}],
                        })
                _send_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": stats.get("finish_reason", "stop")}],
                })
                _send_sse("[DONE]")
                print(
                    f"[SSE] prompt={stats.get('prompt_tokens', 0)} (cached={stats.get('cached_tokens', 0)})"
                    f" gen={stats.get('completion_tokens', 0)} prefill={stats.get('prefill_ms', 0):.0f}ms"
                    f" speed={stats.get('tok_per_s', 0):.1f}tok/s",
                    flush=True,
                )
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                print("[SSE] 客户端断开连接，已中止生成", flush=True)
            except Exception as exc:
                print(f"[ERR] 流式生成失败: {type(exc).__name__}: {exc}", flush=True)
                try:
                    _send_sse({"error": {"message": f"{type(exc).__name__}: {exc}", "type": "server_error"}})
                    _send_sse("[DONE]")
                except Exception:
                    pass

    return OpenAIHandler


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Nova OpenAI 兼容 API 服务（适配酒馆 SillyTavern）")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--paths", type=int, default=2, choices=(1, 2),
                    help="1 = 单通路（最快）· 2 = 双通路（Nova 架构，默认）")
    ap.add_argument("--ckpt", type=str, default=None,
                    help="可选 cross_blocks checkpoint；给定后 cross-mode 默认 predictive")
    ap.add_argument("--cross-mode", type=str, default=None, choices=["off", "on", "predictive"])
    ap.add_argument("--norm", choices=["exact", "triton"], default="triton")
    ap.add_argument("--max-len", type=int, default=4096,
                    help="静态 KV cache 总槽位上限（prompt + 生成）")
    ap.add_argument("--max-new", type=int, default=512, help="未指定 max_tokens 时的默认上限")
    ap.add_argument("--kv", choices=["off", "int8"], default="off",
                    help="off = fp16 cache（支持前缀复用）· int8 = 8 位流式长上下文省显存")
    ap.add_argument("--prefill-chunk", type=int, default=0,
                    help="int8 模式下的分块 prefill 大小（64 倍数，如 1024）")
    ap.add_argument("--no-lm-head4", action="store_true", help="禁用 4-bit lm_head（对照用）")
    ap.add_argument("--keep-vision", action="store_true", help="保留视觉塔在 GPU（纯文本服务默认移回 CPU 省显存）")
    ap.add_argument("--no-prefix-cache", action="store_true", help="关闭前缀 KV cache 复用")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--seed", type=int, default=None)
    return ap


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = build_arg_parser().parse_args()
    if args.paths != 2 and args.ckpt:
        raise SystemExit("训练 checkpoint 是双通路 cross_blocks，必须使用 --paths 2")

    import torch
    from nova.decode import GraphDecoder
    from nova.loader import DEFAULT_REPO, build_nova, enable_lm_head_4bit, load_hf_base
    from transformers import AutoTokenizer

    print(f"加载 tokenizer（{DEFAULT_REPO}）...", flush=True)
    tok = AutoTokenizer.from_pretrained(DEFAULT_REPO)
    print("加载基座（4-bit）...", flush=True)
    hf = load_hf_base()
    if not args.keep_vision:
        visual = getattr(getattr(hf, "model", None), "visual", None)
        if visual is not None:
            visual.to("cpu")
            torch.cuda.empty_cache()

    print(f"构建 Nova（{args.paths} 条通路，norm={args.norm}）...", flush=True)
    nova = build_nova(hf, norm_impl=args.norm, num_paths=args.paths)
    if not args.no_lm_head4:
        enable_lm_head_4bit(nova)

    cross_mode = args.cross_mode
    if args.ckpt:
        from s5_train_spike import load_checkpoint

        meta = load_checkpoint(nova, args.ckpt)
        cross_mode = cross_mode or "predictive"
        print(f"已加载 cross_blocks checkpoint（step={meta.get('step')}）· cross_mode={cross_mode}", flush=True)
    elif cross_mode is None:
        cross_mode = "off"

    dec = GraphDecoder(
        nova,
        max_len=args.max_len,
        quant=args.kv,
        cross_mode=cross_mode,
        prefill_chunk=args.prefill_chunk,
    )

    stop_ids = {tok.eos_token_id}
    for extra in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(extra)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    model_id = f"nova-{'dual' if args.paths == 2 else 'single'}-4b"
    if args.ckpt:
        model_id += "-trained"

    engine = NovaEngine(
        tok=tok,
        nova=nova,
        dec=dec,
        stop_ids=stop_ids,
        model_id=model_id,
        enable_prefix_cache=not args.no_prefix_cache,
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args))
    print()
    print("=" * 64)
    print(f"  Nova OpenAI API 已启动：http://{args.host}:{args.port}/v1")
    print(f"  模型 ID      ：{model_id}（通路 {args.paths} · cross_mode={cross_mode}）")
    print(f"  上下文 / KV  ：max_len={args.max_len} · quant={args.kv}"
          f" · KV 占 {dec.cache.nbytes() / 1024**2:.0f} MiB · 前缀复用={engine.enable_prefix_cache}")
    print(f"  当前显存     ：{torch.cuda.memory_allocated() / 1024**3:.2f} GiB allocated")
    print("  酒馆连接方式 ：Chat Completion -> Custom (OpenAI-compatible) -> 填上面 URL")
    print("=" * 64)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
