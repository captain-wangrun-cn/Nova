# Qwen4-35B-A3B GGUF LoRA 24GB 显存全流程与提速验证报告

> 日期：2026-12-12  
> 平台与硬件：按需云算力平台 `浙江一区` RTX 4090 D（24GB VRAM / 56 GiB 系统内存 / `¥1.99/小时`）。  
> 两轮验证实例 `<cloud-inst-1>`、`<cloud-inst-2>` 均已销毁（`/open/instances` `total=0`，结算后余额 **`¥2.16`**）。

---

## 1. 两轮对比实测核心数据（已核查）

| 配置口径 | 训练集（`max_seq_len`） | 可训练参数 | 实际 RAM offload 层数 | `batch_size` | 样本吞吐 / 步速 | 峰值显存 | 推算 1 epoch（526 条） |
|---|---|---|---|---:|---:|---:|---:|
| 旧版（含 256 专家 `gate/up/down`） | `1024` | `943,912,960`（7.65%） | `20 / 40` 层 | `1` | `0.033 samples/s`（稳态 `11–21s/step`） | `19.77 GiB` | `~2.3+` 小时（`~¥4.6+`） |
| 优化版 `attn-deltanet`（不含 MoE 专家） | `1024` | `16,250,880`（0.08%） | **`0 / 40` 层**（全入显存） | `1` | `0.071 samples/s`（含首次 autotune） | — | — |
| 优化版 `attn-deltanet` | `1024` | `16,250,880`（0.08%） | **`0 / 40` 层** | `2` | `0.237 samples/s`（`4.22s/样本`） | — | `~37` 分钟 |
| 优化版 `attn-deltanet` | `1024` | `16,250,880`（0.08%） | **`0 / 40` 层** | `4` | `0.371–0.388 samples/s` | `19.39 GiB` | `~22–24` 分钟 |
| 优化版 `attn-deltanet` | `1024` | `16,250,880`（0.08%） | **`0 / 40` 层** | `6` | `0.465 samples/s` | `19.91 GiB` | `~19` 分钟 |
| **优化版 `attn-deltanet` 最优档** | **`1024`** | **`16,250,880`（0.08%）** | **`5 / 40` 层**（自动重规划 `0 -> 5`） | **`8`** | **`2.162 samples/s`（`3.46s/step`）** | **`19.62 GiB`** | **约 `4–6` 分钟（约 `¥0.15–¥0.20`！）** |

> 注：ModelScope 下载 `unsloth/Qwen4-35B-A3B-GGUF`（`UD-IQ4_XS` ~30 GiB）在第二轮实测 **`408.1s`（6.8 分钟）**；关掉动态编译（`UNSLOTH_COMPILE_DISABLE=1`）冷加载仅 **`28.0s`**。  
> `BS=8` 实测基于前 24 条样本（2 步已复用前面 `BS=4/6` 缓存的 Triton autotune），正式全量运行首次含 Triton autotune 预计总训练在 **~5–8 分钟**。

---

## 2. 全链路导出与评测闭环（已核查）

1. **HF LoRA 体积与保存**：`attn-deltanet` 下 `adapter_model.safetensors` 从 `3.6 GiB` 缩小到 **`63 MB`**，完整目录仅 `69 MB`。
2. **GGUF LoRA 转换验证通过**：
   - **已核查的坑**：从 `Qwen/Qwen4-35B-A3B` 拷贝配置时若一并拷入 `model.safetensors.index.json`，`llama.cpp/convert_lora_to_gguf.py` 会去找不存在的 `model-00001-of-00033.safetensors` 并报错退出。
   - **已实测解法**：建立只含 `config.json + tokenizer*` 的目录作为 `--base`，`convert_lora_to_gguf.py` **11 秒**成功输出 **`32.5 MB`（`32M` on disk）** 的 GGUF LoRA（`Qwen4MoeForConditionalGeneration`，`380` 个张量含 `ssm_alpha/ssm_beta/attn_qkv/attn_gate/ssm_out`）。已固化到 [train_qwen4_35b_gguf_lora.py](file:///h:/Nova/colab/train_qwen4_35b_gguf_lora.py) 的 `--llama-cpp-dir` 分支中。
3. **评测脚本发现的隐形耗时坑**：
   - [eval_qwen4_35b_lora.py](file:///h:/Nova/colab/eval_qwen4_35b_lora.py) 单独以推理模式加载时，`offload_layers="auto"` 仍会把 `20/40` 层留在内存，加上缺少 `causal_conv1d`，4 题双臂测了 6+ 分钟仍未结束。
   - 当全部层/仅少量层卸载（`0–5` 层在内存）时，单题 96 tokens 实测 **`27.9s–35.6s`** 并正确输出 Markdown 列表/叙事；正式 32 题全量对照建议导出 `GGUF LoRA` 后直接用 `llama-server --lora` 评测（秒级吐字），避免在 Python `model.generate()` 上耗费额外 GPU 时长。

---

## 3. 正式开卡极简省钱流程（下一步执行标准）

1. **开机与环境 + 模型下载**（约 9–10 分钟 = `~¥0.33`）：安装 PyTorch/Unsloth + ModelScope 拉 `UD-IQ4_XS`（或外网机拉 `Heretic-v3` 无审查版）+ 浅克隆 `llama.cpp`。
2. **训练 1~2 epoch**（`--target-modules attn-deltanet --max-seq-len 1024 --batch-size 8 --grad-accum 1 --eval-strategy epoch --save-strategy epoch --local-files-only --disable-compile --llama-cpp-dir /root/nova/llama.cpp`，约 5–10 分钟 = `~¥0.20–¥0.35`）。
3. **取回 63 MB `lora_hf/` + 32.5 MB `nova_f16.gguf` LoRA，立即销毁实例**。

总计从空白开机到拿回训完的 GGUF LoRA，单次全流程可压在 **~15–20 分钟（`~¥0.50–¥0.70`）** 内完成。
