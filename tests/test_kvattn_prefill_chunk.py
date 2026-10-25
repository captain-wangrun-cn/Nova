"""KVInt8Cache 分块 prefill 的回归 —— 纯 CPU，不碰 Triton 解码核（`--noconftest` 可单跑）。

覆盖三件事：
1. **核心不变量**：块起点取 group 的倍数时，分块量化与整段量化**逐位一致**
   （量化按 64-token 组归约，组不跨块 ⇒ 每组的 min/max 完全相同）；
2. `attend_prefill` 分块拼接（反量化前缀 + 当前块）的机制正确 ——
   与"手工反量化 + 拼接 + SDPA"逐位一致，且相对 fp16 原值误差有界；
3. `GraphDecoder._prefill_parts` 的分块规则（64 对齐、余量并块、offset 校验）。

注意：Triton 融合核只用于**解码**（`attend()`），本文件全部走 prefill 的 SDPA 路径。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nova.decode import GraphDecoder  # noqa: E402
from nova.kvquant import dequantize_int8  # noqa: E402
from nova.kvattn import KVInt8Cache  # noqa: E402

GROUP = 64
KVH, DIM, QH = 2, 16, 4


def _cache(max_len=256):
    return KVInt8Cache(
        num_slots=2, num_kv_heads=KVH, head_dim=DIM, max_len=max_len,
        num_q_heads=QH, batch=1, dtype=torch.float16, device="cpu", group=GROUP,
    )


def _run_parts(cache, k, v, parts):
    """按 parts 分块跑一遍 prefill 写入（含非最后一块的 finish_chunk）。"""
    total = k.shape[2]
    cache.begin_prefill(total, chunk=max(parts), base=0)
    c0 = 0
    for i, nc in enumerate(parts):
        cache.set_prefill_pos(c0)
        for layer in range(cache.num_slots):
            cache.update(k[:, :, c0 : c0 + nc], v[:, :, c0 : c0 + nc], layer)
        if i < len(parts) - 1:
            cache.finish_chunk(c0 + nc)
        c0 += nc
    cache.finish_prefill(total)


def test_chunked_quantization_matches_whole_bitwise():
    torch.manual_seed(0)
    total = 200  # 200 = 64 + 64 + (64 对齐 + 8 余量)，专门压最后一块带余量的路
    k = torch.randn(1, KVH, total, DIM)
    v = torch.randn(1, KVH, total, DIM)

    whole = _cache()
    whole.begin_prefill(total)
    whole.set_prefill_pos(0)
    for layer in range(whole.num_slots):
        whole.update(k, v, layer)
    whole.finish_prefill(total)

    chunked = _cache()
    _run_parts(chunked, k, v, [64, 64, 136])

    for layer in range(whole.num_slots):
        assert torch.equal(whole.kq[layer], chunked.kq[layer])
        assert torch.equal(whole.vq[layer], chunked.vq[layer])
        assert torch.equal(whole.kmn[layer], chunked.kmn[layer])
        assert torch.equal(whole.kst[layer], chunked.kst[layer])
        assert torch.equal(whole.vmn[layer], chunked.vmn[layer])
        assert torch.equal(whole.vst[layer], chunked.vst[layer])
        assert torch.equal(whole.tail_k[layer], chunked.tail_k[layer])
        assert torch.equal(whole.tail_v[layer], chunked.tail_v[layer])
    assert int(whole._qlen.item()) == int(chunked._qlen.item()) == 192
    assert int(whole._pg.item()) == int(chunked._pg.item()) == 3


def _chunked_mid_attend(k, v, q):
    """跑到第二块中途，返回 attend_prefill 输出与手工参考所需的一切。"""
    cache = _cache()
    cache.begin_prefill(128, chunk=64, base=0)
    cache.set_prefill_pos(0)
    for layer in range(cache.num_slots):
        cache.update(k[:, :, :64], v[:, :, :64], layer)
    cache.finish_chunk(64)
    cache.set_prefill_pos(64)
    for layer in range(cache.num_slots):
        cache.update(k[:, :, 64:128], v[:, :, 64:128], layer)
    out = cache.attend_prefill(q, 0)
    return cache, out


def test_chunked_attend_matches_manual_dequant_reference():
    torch.manual_seed(1)
    k = torch.randn(1, KVH, 128, DIM, dtype=torch.float16)
    v = torch.randn(1, KVH, 128, DIM, dtype=torch.float16)
    q = torch.randn(1, QH, 64, DIM, dtype=torch.float16)

    cache, out = _chunked_mid_attend(k, v, q)

    # 手工参考：反量化前缀 + 原始当前块 + 因果掩码（绝对位置 64..127）
    pk = dequantize_int8(
        cache.kq[0][:, :, :64], cache.kmn[0][:, :, :1], cache.kst[0][:, :, :1],
        group_size=GROUP, axis="token",
    )
    pv = dequantize_int8(
        cache.vq[0][:, :, :64], cache.vmn[0][:, :, :1], cache.vst[0][:, :, :1],
        group_size=GROUP, axis="token",
    )
    key = torch.cat([pk, k[:, :, 64:128]], dim=2)
    value = torch.cat([pv, v[:, :, 64:128]], dim=2)
    gq = QH // KVH
    key = key[:, :, None].expand(1, KVH, gq, 128, DIM).reshape(1, QH, 128, DIM).contiguous()
    value = value[:, :, None].expand(1, KVH, gq, 128, DIM).reshape(1, QH, 128, DIM).contiguous()
    zero = torch.zeros((), dtype=torch.float16)
    ninf = torch.full((), float("-inf"), dtype=torch.float16)
    rows = torch.arange(64, 128)
    keep = torch.arange(128).view(1, 1, 1, -1) <= rows.view(1, 1, 64, 1)
    mask = torch.where(keep, zero, ninf)
    ref = F.scaled_dot_product_attention(
        q.contiguous(), key, value, attn_mask=mask, dropout_p=0.0, scale=DIM ** -0.5)

    # 同一套算子、同一批输入 ⇒ 逐位一致
    assert torch.equal(out, ref)


def test_chunked_attend_close_to_fp16_reference():
    torch.manual_seed(2)
    k = torch.randn(1, KVH, 128, DIM, dtype=torch.float16)
    v = torch.randn(1, KVH, 128, DIM, dtype=torch.float16)
    q = torch.randn(1, QH, 64, DIM, dtype=torch.float16)

    _cache_obj, out = _chunked_mid_attend(k, v, q)

    # fp16 原值参考（分块 prefill 的质量上界 = int8 组量化误差）
    gq = QH // KVH
    key = k[:, :, None].expand(1, KVH, gq, 128, DIM).reshape(1, QH, 128, DIM)
    value = v[:, :, None].expand(1, KVH, gq, 128, DIM).reshape(1, QH, 128, DIM)
    zero = torch.zeros((), dtype=torch.float16)
    ninf = torch.full((), float("-inf"), dtype=torch.float16)
    rows = torch.arange(64, 128)
    keep = torch.arange(128).view(1, 1, 1, -1) <= rows.view(1, 1, 64, 1)
    mask = torch.where(keep, zero, ninf)
    ref = F.scaled_dot_product_attention(
        q, key.contiguous(), value.contiguous(), attn_mask=mask, dropout_p=0.0,
        scale=DIM ** -0.5,
    )
    rel = (out.float() - ref.float()).norm() / ref.float().norm()
    assert rel.item() < 0.05, f"relL2={rel.item():.4f} 超出 int8 组量化应有的量级"


def test_begin_prefill_rejects_misaligned_base():
    with pytest.raises(ValueError):
        _cache().begin_prefill(200, chunk=64, base=32)


def test_finish_chunk_requires_chunk_mode():
    cache = _cache()
    cache.begin_prefill(128)
    with pytest.raises(RuntimeError):
        cache.finish_chunk(64)


def _decoder_with(chunk):
    dec = GraphDecoder.__new__(GraphDecoder)  # 不跑 __init__（那需要模型与 CUDA）
    dec.swa_window = 0
    dec.prefill_chunk = chunk
    dec.quant = "int8"
    dec.cache = SimpleNamespace(group=GROUP)
    return dec


def test_prefill_parts_alignment_merge_and_offset_guard():
    dec = _decoder_with(1024)
    assert dec._prefill_parts(0, 8192) == [1024] * 8
    assert dec._prefill_parts(0, 520) == [520]           # 不超预算：整段（旧行为）
    assert dec._prefill_parts(0, 5000) == [1024] * 4 + [904]
    assert sum(dec._prefill_parts(0, 5000)) == 5000
    assert dec._prefill_parts(64, 300) == [300]          # 不分块时不校验 offset
    assert dec._prefill_parts(64, 3000) == [1024, 1024, 952]
    with pytest.raises(ValueError):
        dec._prefill_parts(32, 3000)                     # offset 未对齐
    merged = _decoder_with(64)._prefill_parts(0, 130)    # 余量 2 < 64：并进前一块
    assert merged == [64, 66]
    assert sum(merged) == 130
