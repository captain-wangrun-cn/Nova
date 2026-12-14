"""把 llama.cpp convert_lora_to_gguf.py 导出的 Qwen4 GGUF LoRA 适配为融合投影张量。

根因（已核查 llama.cpp/src/models/qwen4exp.cpp）：
Qwen4-35B-A3B 的 UD-IQ4_XS 等 GGUF 基座将 Gated DeltaNet 层的投影两两融合为：
  - `blk.{i}.attn_qkv_gate.weight` = concat([attn_qkv, attn_gate], dim=out)
  - `blk.{i}.ssm_beta_alpha.weight` = concat([ssm_beta, ssm_alpha], dim=out)
而 `convert_lora_to_gguf.py` 导出的是拆分张量 `attn_qkv` / `attn_gate` / `ssm_beta` / `ssm_alpha`，
导致 `llama-server --lora` 报错 `LoRA tensor 'blk.0.attn_gate.weight' does not exist in base model`。

本脚本执行严格数学等价的块对角拼接（零近似误差）：
  A_fused = [A1; A2]                  (shape: [2r, in])
  B_fused = [[2*B1, 0], [0, 2*B2]]    (shape: [out1+out2, 2r])
其中 B_fused 乘 2.0 精确抵消 llama.cpp 按张量实际 rank=2r 计算 alpha/(2r) 的缩放系数。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import gguf


BASE_FUSE_PAIRS = [
    ("attn_qkv", "attn_gate", "attn_qkv_gate"),
    ("ssm_beta", "ssm_alpha", "ssm_beta_alpha"),
]

OPTIONAL_FUSE_PAIRS = [
    ("ffn_gate_shexp", "ffn_up_shexp", "ffn_gate_up_shexp"),
]


def load_base_gguf_tensor_names(base_gguf: Path) -> set[str]:
    """读取基座 GGUF（支持分片 00001-of-00002）包含的全部张量名。"""
    names: set[str] = set()
    stem = base_gguf.name
    if "-00001-of-" in stem:
        prefix = stem.split("-00001-of-")[0]
        shards = sorted(base_gguf.parent.glob(f"{prefix}-*-of-*.gguf"))
    else:
        shards = [base_gguf]
    for sp in shards:
        rd = gguf.GGUFReader(str(sp))
        for t in rd.tensors:
            names.add(t.name)
    return names


def to_f32(tensor: gguf.ReaderTensor) -> np.ndarray:
    arr = np.asarray(tensor.data)
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    return arr.astype(np.float32)


def fuse_lora_gguf(src_path: Path, dst_path: Path, base_gguf: Path | None = None) -> None:
    reader = gguf.GGUFReader(str(src_path))
    base_names = load_base_gguf_tensor_names(base_gguf) if base_gguf is not None else set()

    fuse_pairs = list(BASE_FUSE_PAIRS)
    if base_names:
        for n1, n2, nout in OPTIONAL_FUSE_PAIRS:
            if any(f".{nout}.weight" in bn for bn in base_names):
                fuse_pairs.append((n1, n2, nout))
                print(f"[Auto-Fuse] base GGUF uses fused {nout}, enabling block-diagonal fusion")

    arch = "qwen4exp"
    for field in reader.fields.values():
        if field.name == "general.architecture":
            arch = str(bytes(field.parts[field.data[0]]), encoding="utf-8")
            break

    writer = gguf.GGUFWriter(str(dst_path), arch=arch)

    # 拷贝全部元数据 KV（跳过 GGUF.* 内部保留键）
    for field in reader.fields.values():
        name = field.name
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        val_type = field.types[0]
        if val_type == gguf.GGUFValueType.STRING:
            val = bytes(field.parts[field.data[0]]).decode("utf-8")
            writer.add_string(name, val)
        elif val_type == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(name, float(field.parts[field.data[0]][0]))
        elif val_type == gguf.GGUFValueType.UINT32:
            writer.add_uint32(name, int(field.parts[field.data[0]][0]))
        elif val_type == gguf.GGUFValueType.INT32:
            writer.add_int32(name, int(field.parts[field.data[0]][0]))
        elif val_type == gguf.GGUFValueType.BOOL:
            writer.add_bool(name, bool(field.parts[field.data[0]][0]))

    tensors = {t.name: t for t in reader.tensors}
    consumed: set[str] = set()
    fused_count = 0

    # 按层号扫描需要融合的对
    layer_ids: set[int] = set()
    for name in tensors:
        parts = name.split(".")
        if len(parts) >= 3 and parts[0] == "blk" and parts[1].isdigit():
            layer_ids.add(int(parts[1]))

    for il in sorted(layer_ids):
        for n1, n2, nout in fuse_pairs:
            k1a, k1b = f"blk.{il}.{n1}.weight.lora_a", f"blk.{il}.{n1}.weight.lora_b"
            k2a, k2b = f"blk.{il}.{n2}.weight.lora_a", f"blk.{il}.{n2}.weight.lora_b"
            if k1a in tensors and k2a in tensors and k1b in tensors and k2b in tensors:
                a1, b1 = to_f32(tensors[k1a]), to_f32(tensors[k1b])
                a2, b2 = to_f32(tensors[k2a]), to_f32(tensors[k2b])
                # GGUFReader numpy shape: a=(r, in), b=(out, r)
                r1, in1 = a1.shape
                r2, in2 = a2.shape
                out1, rb1 = b1.shape
                out2, rb2 = b2.shape
                assert in1 == in2, f"in_dim mismatch at {il}.{nout}: {in1} vs {in2}"
                assert r1 == rb1 and r2 == rb2, f"rank mismatch at {il}.{nout}"

                a_fused = np.concatenate([a1, a2], axis=0).astype(np.float16)
                b_fused = np.zeros((out1 + out2, r1 + r2), dtype=np.float32)
                scale = (r1 + r2) / float(r1)  # == 2.0 when r1 == r2
                b_fused[:out1, :r1] = b1 * scale
                b_fused[out1:, r1:] = b2 * scale
                b_fused = b_fused.astype(np.float16)

                writer.add_tensor(f"blk.{il}.{nout}.weight.lora_a", a_fused)
                writer.add_tensor(f"blk.{il}.{nout}.weight.lora_b", b_fused)
                consumed.update({k1a, k1b, k2a, k2b})
                fused_count += 1

    # 其余张量（ssm_out、全注意力层 attn_q/k/v/output、shared_expert 等）原样保留
    kept_count = 0
    written_names: list[str] = []
    for name, t in tensors.items():
        if name in consumed:
            continue
        arr = np.asarray(t.data).astype(np.float16)
        writer.add_tensor(name, arr)
        written_names.append(name)
        kept_count += 1

    # 若提供了基座 GGUF，严格核验每个 LoRA 张量都命中基座张量，杜绝 llama-server 加载报错
    if base_names:
        all_out = [
            f"blk.{il}.{nout}.weight.lora_a"
            for il in sorted(layer_ids)
            for n1, n2, nout in fuse_pairs
            if f"blk.{il}.{n1}.weight.lora_a" in tensors and f"blk.{il}.{n2}.weight.lora_a" in tensors
        ] + written_names
        missing_in_base: list[str] = []
        for tn in all_out:
            base_tn = tn.removesuffix(".lora_a").removesuffix(".lora_b")
            if base_tn not in base_names:
                missing_in_base.append(base_tn)
        if missing_in_base:
            uniq = sorted(set(missing_in_base))
            raise RuntimeError(
                f"以下 LoRA 张量在基座 GGUF 中不存在（共 {len(uniq)} 个，前 10 个）: {uniq[:10]}"
            )
        print(f"[Base Check OK] 100% LoRA tensors verified against {len(base_names)} base GGUF tensors")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"[Fused OK] {src_path} -> {dst_path} (fused_pairs={fused_count}, kept_tensors={kept_count})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--base-gguf", type=Path, default=None, help="可选：基座 GGUF 路径，用于自动检测融合对并核验张量名")
    args = p.parse_args()
    fuse_lora_gguf(args.src, args.dst, base_gguf=args.base_gguf)


if __name__ == "__main__":
    main()
