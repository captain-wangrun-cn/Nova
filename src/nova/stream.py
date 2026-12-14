"""CUDA Graph 解码的共用采样、流式生成与文本停止词缓冲。

同时修复了此前图解码调用方忽略 `GraphDecoder.prefill()` 返回 logits、
直接从 `dec.step()` 取词导致**系统性缺失第 0 个生成 token**的问题：

- `dec.prefill()` 已经把完整 prompt 写进 KV cache，并返回位置 `n-1` 对第 0 个生成 token 的 logits；
- 第 0 个 token 必须从该 logits 采样后写入 `dec.input_ids` 再（按需）`dec.capture()` 并立即产出；
- 之后每次 `dec.step()` 才会把 `dec.input_ids` 算进 KV cache 并产出下一个生成 token 的 logits。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator, Sequence

import torch


@dataclass
class SamplingConfig:
    """图外采样参数（不改变 CUDA Graph 结构）。"""

    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    repetition_penalty: float = 1.05
    seed: int | None = None


def sample_next_token(
    logits: torch.Tensor,
    cfg: SamplingConfig,
    seen_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """从 `logits [1, vocab]` 采一个 token，返回 `[1, 1]` long。"""
    if cfg.temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)

    scores = logits.float()
    if cfg.repetition_penalty != 1.0 and seen_mask is not None:
        pen = torch.where(
            scores < 0,
            scores * cfg.repetition_penalty,
            scores / cfg.repetition_penalty,
        )
        scores = torch.where(seen_mask, pen, scores)

    vocab_size = scores.shape[-1]
    k = cfg.top_k if cfg.top_k > 0 else min(64, vocab_size)
    k = min(k, vocab_size)
    vals, idx = torch.topk(scores, k, dim=-1)  # 降序

    probs = torch.softmax(vals / cfg.temperature, dim=-1)
    if cfg.min_p > 0.0:
        top1 = probs[:, :1]
        keep = probs >= (top1 * cfg.min_p)
        keep[:, :1] = True
        probs = probs.masked_fill(~keep, 0.0)
    if cfg.top_p < 1.0:
        drop = (probs.cumsum(dim=-1) - probs) > cfg.top_p
        drop[:, :1] = False
        probs = probs.masked_fill(drop, 0.0)

    denom = probs.sum(dim=-1, keepdim=True)
    probs = torch.where(denom > 0, probs / denom.clamp_min(1e-12), probs)

    pick = torch.multinomial(probs, num_samples=1, generator=generator)
    return idx.gather(-1, pick)


def iter_graph_generate(
    dec,
    prefill_ids: torch.Tensor,
    *,
    stop_ids: set[int],
    max_new: int,
    sampling: SamplingConfig,
    seen_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    prefill_offset: int = 0,
    reset: bool = True,
    on_step_commit: Callable[[int], None] | None = None,
    on_prefill_done: Callable[[], None] | None = None,
) -> Iterator[int]:
    """用 `GraphDecoder` 流式生成 token ID（从第 0 个生成 token 开始产出）。

    `prefill_ids` 是实际送入 `dec.prefill` 的片段；若开启了前缀复用，
    调用方应把完整上下文 token 先标记进 `seen_mask`，再传入未命中前缀的尾部
    `prefill_ids` 与对应 `prefill_offset`，`reset=False`。
    """
    if max_new <= 0:
        return

    with torch.inference_mode():
        first_logits = dec.prefill(prefill_ids, offset=prefill_offset, reset=reset)
        if on_prefill_done is not None:
            on_prefill_done()

        n_pos = int(dec.cache.pos.item())
        if n_pos > dec.max_len:
            return

        nxt = sample_next_token(first_logits[:, -1, :], sampling, seen_mask, generator)
        tok0 = int(nxt.item())
        if tok0 in stop_ids:
            return

        dec.input_ids.copy_(nxt)
        if seen_mask is not None:
            seen_mask[tok0] = True
        if not dec._captured:
            dec.capture()

        yield tok0
        n_gen = 1
        pending_commit = tok0

        while n_gen < max_new and n_pos < dec.max_len:
            logits = dec.step()
            if on_step_commit is not None:
                on_step_commit(pending_commit)
            n_pos += 1

            nxt = sample_next_token(logits[:, -1, :], sampling, seen_mask, generator)
            tok_id = int(nxt.item())
            if tok_id in stop_ids:
                break

            dec.input_ids.copy_(nxt)
            if seen_mask is not None:
                seen_mask[tok_id] = True
            yield tok_id
            n_gen += 1
            pending_commit = tok_id


class StopTextBuffer:
    """流式文本的 stop 序列安全缓冲区。

    没有自定义 stop 序列时零延迟直接透传；
    存在 stop 序列时只保留尾部可能构成前缀的最短字符数，匹配命中即截断并停止。
    """

    def __init__(self, stops: Sequence[str] | None = None) -> None:
        self.stops = [s for s in (stops or ()) if s]
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.pending = ""
        self.stopped = False

    def feed(self, chunk: str) -> str:
        """喂入新增文本片段，返回可安全吐出的前缀。"""
        if self.stopped or not chunk:
            return ""
        if not self.stops:
            return chunk

        self.pending += chunk
        earliest = -1
        for s in self.stops:
            idx = self.pending.find(s)
            if idx >= 0 and (earliest < 0 or idx < earliest):
                earliest = idx

        if earliest >= 0:
            emit = self.pending[:earliest]
            self.pending = ""
            self.stopped = True
            return emit

        # 保留最多 max_len - 1 个末尾字符，防止把跨 chunk 切开的 stop 词提前吐出
        hold = self.max_len - 1
        if len(self.pending) <= hold:
            return ""
        emit = self.pending[:-hold]
        self.pending = self.pending[-hold:]
        return emit

    def flush(self) -> str:
        """生成结束时把未命中 stop 的剩余缓冲全部吐出。"""
        if self.stopped or not self.pending:
            return ""
        emit = self.pending
        self.pending = ""
        return emit
