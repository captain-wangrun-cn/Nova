#!/usr/bin/env bash
# Nova · Qwen4-35B-A3B GGUF + LoRA 导出与深圳酒馆部署参考脚本
# 适用载体：24GB 显存云卡 / 独立主机（如 RTX 3090/4090/L4 + llama.cpp）
set -euo pipefail

# ==============================================================================
# 1. 下载基座 GGUF（推荐 UD-IQ4_XS，~32GB，24GB VRAM + RAM/PLE 卸载最稳）
# ==============================================================================
MODEL_DIR="${MODEL_DIR:-./models/qwen4-35b-a3b}"
mkdir -p "$MODEL_DIR"

# 若已装 huggingface-cli / hf：
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ4_XS/*" \
  --local-dir "$MODEL_DIR"

BASE_GGUF="$MODEL_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
LORA_GGUF="${LORA_GGUF:-./lora_gguf/unsloth.F16.gguf}"   # 来自 Colab 导出的 lora_gguf/

# ==============================================================================
# 2. 启动 llama-server（OpenAI 兼容 API，供 SillyTavern 直接连接）
#    -ngl 99：把尽量多的主干层放进 24GB VRAM（PLE/engram 表按需内存映射）
#    --lora：挂载从 Colab Pro 导出的 GGUF LoRA（可随时热替换/去掉对照基座）
# ==============================================================================
llama-server \
  -m "$BASE_GGUF" \
  --lora "$LORA_GGUF" \
  -ngl 99 \
  -c 32768 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --jinja \
  --host 127.0.0.1 \
  --port 8000

# ==============================================================================
# 3. （可选）反向隧道连回远程 Docker SillyTavern（仅在需要远程接入时开启）
# ==============================================================================
# ssh -N -R 18000:127.0.0.1:8000 "${NOVA_REMOTE_HOST:?请先设置 NOVA_REMOTE_HOST，如 user@your-host}"
# SillyTavern Chat Completion -> Custom (OpenAI-compatible) -> http://127.0.0.1:18000/v1
