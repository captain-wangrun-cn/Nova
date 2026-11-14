"""chat 语气评测：固定探针 + 贪心解码，跨模型可比（4o 语气对照的重点量尺）。

关键设置（已核查）：
- cross_mode 必须显式 "predictive"——GraphDecoder/model 默认是 off，off 下 cross_blocks
  不参与，训练改动完全不可见（training 用 cross_mode="predictive"）；
- 双通路（cross_blocks 只存在于双通路）；
- 贪心（argmax）保证跨模型可比；system 用训练数据同款（语气绑定该 prompt）。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

import chatfmt  # noqa: E402
from nova.decode import GraphDecoder  # noqa: E402
from nova.loader import load_nova  # noqa: E402
from s5_train_spike import load_checkpoint  # noqa: E402


def stop_ids_for(tok) -> set[int]:
    stops = {tok.eos_token_id}
    for extra in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(extra)
        if isinstance(tid, int) and tid >= 0:
            stops.add(tid)
    return stops


def generate_ids(nova, dec, tok, ids, args, stops, captured_ref):
    """贪心生成；图解码失败时回退 eager 整段重算（慢但稳）。"""
    gen_ids: list[int] = []
    n_pos = ids.shape[1]
    try:
        dec.prefill(ids)
        if not captured_ref["captured"]:
            dec.capture()
            captured_ref["captured"] = True
        with torch.inference_mode():
            while len(gen_ids) < args.max_new and n_pos < args.max_len:
                logits = dec.step()
                nxt = int(logits[:, -1, :].argmax(dim=-1).item())
                if nxt in stops:
                    break
                dec.input_ids.copy_(torch.tensor([[nxt]], device="cuda"))
                gen_ids.append(nxt)
                n_pos += 1
        return gen_ids, n_pos
    except Exception as e:  # 图捕获/replay 任何异常 -> eager
        print(f"  [graph 失败: {type(e).__name__}: {e}; 转 eager]")
        captured_ref["failed"] = True
        cur = ids
        with torch.inference_mode():
            while len(gen_ids) < args.max_new:
                logits = nova(input_ids=cur, cross_mode="predictive")
                nxt = int(logits[:, -1, :].argmax(dim=-1).item())
                if nxt in stops:
                    break
                gen_ids.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], device="cuda")], dim=1)
        return gen_ids, cur.shape[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="chat 语气评测（贪心，跨模型可比）")
    parser.add_argument("--probes", type=pathlib.Path,
                        default=REPO / "data/eval/chat-tone-probes.jsonl")
    parser.add_argument("--ckpt", type=pathlib.Path, default=None,
                        help="cross_blocks checkpoint；缺省 = 基座对照")
    parser.add_argument("--tag", type=str, default=None, help="输出标注（如 armA/armB/base）")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--max-new", type=int, default=160)
    args = parser.parse_args()

    tok = chatfmt.load_tokenizer()
    stops = stop_ids_for(tok)
    nova, hf_model, _ = load_nova(quant="4bit", norm_impl="exact")
    visual = getattr(getattr(hf_model, "model", None), "visual", None)
    if visual is not None:
        visual.to("cpu")
        torch.cuda.empty_cache()
    if args.ckpt is not None:
        meta = load_checkpoint(nova, args.ckpt)
        print(f"checkpoint 已载入: step={meta.get('step')}")
    else:
        print("无 checkpoint（基座对照臂）")

    dec = GraphDecoder(nova, max_len=args.max_len, cross_mode="predictive")
    probes = [json.loads(l) for l in args.probes.read_text(encoding="utf-8").splitlines() if l.strip()]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    captured_ref = {"captured": False, "failed": False}
    t0 = time.perf_counter()
    for i, probe in enumerate(probes, 1):
        messages = [{"role": "system", "content": probe["system"]}] + list(probe["messages"])
        text = chatfmt.render(tok, messages, add_generation_prompt=True)
        ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]], device="cuda")
        gen_ids, n_pos = generate_ids(nova, dec, tok, ids, args, stops, captured_ref)
        if captured_ref["failed"]:
            print("  [图解码不可用，本条起走 eager 回退]")
        output = tok.decode(gen_ids, skip_special_tokens=True).strip()
        rows.append({"id": probe["id"], "group": probe["group"], "tag": args.tag,
                     "ckpt": str(args.ckpt or ""), "output": output})
        print(f"[{i}/{len(probes)}] {probe['id']} ({len(gen_ids)} tok)")
    print(f"总耗时 {time.perf_counter() - t0:.0f}s")

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"落盘 {len(rows)} 条 -> {args.out}")


def n_gen_ok(gen_ids: list[int], max_new: int) -> bool:
    return len(gen_ids) < max_new


if __name__ == "__main__":
    main()
