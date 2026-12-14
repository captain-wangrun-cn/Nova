# 云端 24GB 4090 / Colab Pro · Qwen4-35B-A3B GGUF LoRA 运行手册

> 承接 [D66](../docs/13-decisions.md#d66--战略阶段切换冻结-4b-双通路原型当下酒馆路线转向-colab-pro--单通路新基座) 与 [D67](../docs/13-decisions.md#d67--24gb-4090-d-云端全链路与提速实测定型attn-deltanet--bs8-压至-48-分钟epoch确定-gguf-lora-离线导出闭环)（24GB RTX 4090 D 实测 1 epoch 仅需 ~4–8 分钟）。

## 1. 准备工作（本地）

1. 生成脱敏纯 `.jsonl` 数据包（已同步产出到 `colab/data/nova_colab_jsonl_pack.zip` 与 `data/colab-pack/nova_colab_jsonl_pack.zip`）：
   ```powershell
   .\.venv\Scripts\python.exe src\pack_colab_data.py
   ```
   产物：`colab/data/nova_colab_jsonl_pack.zip`（约 731 KiB，内部 **100% 仅含 `.jsonl`**，零 `.secrets/`、零内网域名）。

2. 如需把最新代码一起推到 GitHub 再在 Colab `git clone`：
   - 先决定是否提交 `src/pack_colab_data.py` 与 `colab/`（`data/colab-pack/` 与 `colab/data/` 均已在 `.gitignore` 内，训练数据不会进公开仓库）。

---

## 2. Colab Pro 环境设置

1. **Runtime → Change runtime type**：
   - 硬件加速器：**L4 (24GB)** 或 **A100 (40GB)**
   - **务必勾选 High-RAM**（免费版 ~12.7 GB RAM 放不下 35B-A3B 的层卸载）

2. 上传 `nova_colab_jsonl_pack.zip` 到 `/content/nova_colab_jsonl_pack.zip`（或挂载 Google Drive）。

3. 安装 Unsloth（在 Colab 第一个 Cell 运行）：
   ```bash
   pip install -q sentencepiece protobuf "datasets>=4.7.0,<5.0.0" "huggingface_hub>=0.34.0" hf_transfer
   pip install -q --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth
   unsloth install-kernels
   pip install -q --no-deps --upgrade "torchao>=0.16.0" "transformers>=5.18.0" "trl>=1.15.0"
   pip install -q --no-deps --upgrade "unsloth>=2026.12.4" "unsloth_zoo>=2026.12.3" "gguf>=0.17.0"
   ```

---

## 3. （强烈推荐）训练前先跑纯基座摸底

先不训练，用未微调的 `Qwen4-35B-A3B` 跑一遍 `chat-tone` + `markdown-rp`（含 3 道中文题），直接看到基座原生短板：

```bash
python colab/eval_qwen4_35b_lora.py \
  --data-zip /content/nova_colab_jsonl_pack.zip \
  --work-dir /content/nova_work \
  --quant UD-Q4_K_XL \
  --base-only
```

---

## 4. 路线 A（通用酒馆版）训练（`train_qwen4_35b_gguf_lora.py`）

```bash
python colab/train_qwen4_35b_gguf_lora.py \
  --data-zip /content/nova_colab_jsonl_pack.zip \
  --work-dir /content/nova_work \
  --variant balanced \
  --quant UD-IQ4_XS \
  --target-modules attn-deltanet \
  --max-seq-len 1024 \
  --lora-r 16 --lora-alpha 16 \
  --epochs 1 --batch-size 8 --grad-accum 1 --lr 1e-4 \
  --eval-strategy epoch --save-strategy epoch \
  --disable-compile \
  --llama-cpp-dir /root/nova/llama.cpp \
  --gguf-lora-quant f16
```

- **路线 A 默认配比（`--variant balanced`，总池 586 条，按 `slug` 切分 526 训 / 60 验，0% tool）**：
  - `mem + state`：334 条（57.0%，**只监督最后一条 `assistant`**）
  - `rp`：188 条（32.1%，Claude + Gemini 沉浸角色扮演）
  - `chat`：64 条（10.9%，从 `gpt4o-chat-batch2` 优先精选 43 条反谄媚/低落共情/夸奖诱饵 + 21 条日常，低占比避免压制 Markdown）
  - `tool`：**0 条（0%）**（完整 `sources/` 仍保留在包内，供未来路线 B 仿生人底座复用）
- 如果想测完全不含 4o 的对照版，加 `--variant no4o`（475 训 / 47 验，纯 RP + Mem）。
- 如果 L4 High-RAM 在 `UD-Q4_K_XL`（~33.8 GiB）下偏紧，切 `--quant UD-IQ4_XS`（~32 GB）或 `--quant UD-Q3_K_XL`。

---

## 5. 训练后 Base vs LoRA 对比评测（`eval_qwen4_35b_lora.py`）

```bash
python colab/eval_qwen4_35b_lora.py \
  --work-dir /content/nova_work \
  --quant UD-Q4_K_XL
```

验收关注点：
1. `chat_tone`：`lora` 在 `sycophancy_words_syc_group` 与 `forced_positivity_low_group` 保持 0/低位，不回升 AI 客套开头/结尾；
2. `markdown_rp`：`list_compliance` 与 `header_compliance` **不能掉**（需保留 Markdown 列表与 `###` 标题能力），且中文题 `zh_output_ok` 通过；
3. `chat_blind_pairs.jsonl` 下载回本地盲评。

---

## 5. 导出与部署

训练脚本已自动输出两份产物：
- `/content/nova_work/lora_hf/`（PEFT 权重，供 `eval_qwen4_35b_lora.py` 与二次叠加）
- `/content/nova_work/lora_gguf/`（独立 GGUF LoRA 适配器，下载回部署机即可）

部署详见 [export_and_deploy.sh](export_and_deploy.sh)：在 24GB 推理机上用 `llama-server -m .../Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --lora .../unsloth.F16.gguf` 启动 OpenAI 兼容端点接回酒馆。
