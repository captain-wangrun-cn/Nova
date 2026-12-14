# GLM-5.4 蒸馏首轮云端 A/B 实测报告（Wave 1 底盘 + D71 第一觉）

> 日期：2026-12-13  
> 平台与硬件：按需云算力平台 `浙江一区` RTX 4090 D（24GB VRAM / 56 GiB RAM，`¥1.99/小时`）。  
> 账单与实例核查：仅消耗旧 Key 余额 `¥2.156 → ¥0.0002`（备用 Key `¥8.00` 未动）；实例 `<cloud-inst-r1>` 已彻底销毁（`/open/instances` `total=0`）。  
> 产物落盘（均 gitignored）：`data/glm54-distill/verify_run1/`（含 `sleep_lora_hf/`、`scheme1_lora_hf/`、`*_lora_gguf/nova_f16_fused.gguf`、以及全部 4 套盲测原始 JSONL 与逐题对比 Markdown）。

---

## 1. 三个已核查的工程排雷与突破

1. **拦截了 `Qwen4` 模板双 `<think>` 隐性事故（已核查）**：
   - 真机实测 `Qwen4-35B-A3B` 的 `chat_template.jinja` 在 `enable_thinking=True` 下若直接喂内联 `<think>...</think>`，会渲染出 `<think></think><think>...</think>` 双块。
   - 升级 [train_qwen4_35b_gguf_lora.py](file:///h:/Nova/colab/train_qwen4_35b_gguf_lora.py) 增加 `detect_thinking_template_mode()` + `prepare_messages_for_template()`，自动拆分为 `reasoning_content` + `content`，使有思考样本与无思考秒回样本（直接输出 `</think>正文<|im_end|>`）100% 干净对齐。
2. **打通了 D67 遗留的 `llama-server --lora` 上游兼容坑（已核查）**：
   - 真机核查发现：`UD-IQ4_XS` 基座 GGUF 将 30 个 Gated DeltaNet 层的投影两两融合为 `blk.{i}.attn_qkv_gate.weight`（`[qkv, gate]`）和 `blk.{i}.ssm_beta_alpha.weight`（`[beta, alpha]`），而 `llama.cpp/convert_lora_to_gguf.py` 导出拆分张量，导致 `llama-server --lora` 加载报错退出。
   - 新增 [fuse_qwen4_lora_gguf.py](file:///h:/Nova/colab/fuse_qwen4_lora_gguf.py)，做严格数学等价的块对角拼接（`A=[A1;A2]`、`B=diag(2*B1, 2*B2)` 精确抵消 `alpha/(2r)`），60 对 DeltaNet 张量一次融合通过（43 MB），`llama-server --lora` **8 秒热加载 READY，实测 120–130 tok/s**。
3. **单卡低成本全链路**：一次开机（~65 分钟）完成 30GB 权重拉取 + CUDA `llama-server` 编译 + 两套 LoRA 训练与融合导出 + **196 次全量盲测生成**。

---

## 2. 实验 B：Wave 1 底盘 `scheme1_lora` vs 纯基座 `Base`（已核查 · 正向大胜 + 1 个格式待修项）

- **训练配置**：`scheme1_train.jsonl`（310 条，分层留出 30 条 `scheme1_val.jsonl`），`attn-deltanet`（`r=16, alpha=16`，0.09% 参数），`max_seq_len=2048`（实际最大 `1418`，**零截断**），`BS=4 × accum=2`，`epochs=2`，`lr=1e-4`，`--enable-thinking`。
- **训练收敛**：耗时 `577.9s`（9.6 分钟），`train_loss` `1.853 → 1.438`；Epoch 1 `eval_loss = 1.545` → Epoch 2 `eval_loss = 1.518`（持续下降、无过拟合）。

### 2.1 核心量化对照（`llama-server`, `temperature=0`）

| 评测套件 | 指标 | Base（纯基座） | `scheme1_lora` | 变化结论 |
|---|---|---:|---:|---|
| **`logic30`**（30 题从未入训中文硬逻辑） | 中位 `<think>` 字数 | `2977` 字 | **`377` 字** | **压降 7.9x** |
| | 截断数 / 空正文数（`max_tokens=1400`） | `17` / `7` | **`1` / `1`** | 有效完答 `23/30 → 29/30` |
| | 耗时 | `274.2s` | **`157.4s`** | 提速 **1.74x** |
| **`markdown8`**（8 题中英文格式与反谄媚） | 列表遵守 (`list_compliance`) | `2/5` | **`4/5`** | **+2 题（显著改善）** |
| | 标题遵守 / 中文正常 | `3/4` / `3/3` | `3/4` / `3/3` | 保持 |
| | 平均 `<think>` 字数 / 截断数 | `1109` 字 / `4` | **`367` 字 / `1`** | **压降 3.0x** |
| **`scheme1_val`**（30 题 held-out） | `light_assistant` 中位 `<think>` | `1852` 字（7/11 截断） | **`255` 字**（1/11 截断） | 自适应短思考生效 |
| | `light_assistant_fast` 中位 `<think>` | `1479` 字（0/3 秒回） | **`47` 字**（1/3 零思考） | 显著收短 |

### 2.2 逐题质检亮点与暴露的问题（已核查）

- **亮点**：
  - **彻底治好了纯基座的“马拉松思考病”**：纯基座在抛硬币 `ev-01`（想 3644 字空答）、排程 `ev-09`（想 2977 字空答）、首字缺失排查 `ev-18`（想 5439 字空答）、反谄媚 8G 训 7B `ev-28`（想 2666 字空答）、山寨币杠杆 `md-07`（想 2196 字吐 17 字截断）上全部自我耗死；`scheme1_lora` 全部干脆利落答完且逻辑严密。
  - **酒馆状态栏防吃书精准生效**：`ev-27` Base 思考 3383 字被截断没吐出状态栏；`scheme1_lora` 仅思考 339 字，正文利落并在末尾严格按格式吐出三行 `> **地点/状态/随身物品**`，自动把能量胶从 `×2` 扣减为 `×1` 并保留右肩旧伤。
- **暴露出的 2 个真实瑕疵（待修）**：
  1. **`deep_state_rp` 漏吐 `</think>` 闭合符（重要 Bug）**：在 `scheme1_val` 的 16 条长多轮 RP 中，有 **10 条**正文质量正常但直接把戏文写进了 `<think>` 块内、漏吐了 `</think>`，被 `llama-server` 解析进 `reasoning_content` 导致 `content` 为空。**推测根因**：训练数据的多轮历史 `assistant` 全无 `<think>`，仅末轮有，在连续 6–8 轮裸戏文惯性下模型容易直接开写正文而跳过 `</think>`。
  2. **极个别高难推理细节未拉满**：`ev-08`（Windows `CreateProcess` PATH 细节）仍顺着错误前提解释；`ev-22`（不在场盲区）先顺口猜了一句“书房抽屉里”后才补说“我没上去瞅”；`ev-16` 双方均超长思考截断。

---

## 3. 实验 A：D71「第一觉」`sleep_lora` vs 纯基座 `Base`（已核查 · 风格强迁移，但实体事实未刻入）

- **训练配置**：`sleep_train.jsonl`（40 条，极简 system 无记忆泄漏），`attn-deltanet`（0.08% 参数），`max_seq_len=512`，`BS=8`，`epochs=6`（共 30 步），`lr=2e-4`。
- **训练曲线**：耗时 `138.4s`（2.3 分钟），`train_loss`: `2.782 → 2.359 → 2.042 → 1.879 → 1.780 → 1.712`。

### 3.1 空上下文 30 题盲测人工逐题结论（已核查）

| 题组 | 题数 | 实测表现 | 结论 |
|---|---:|---|---|
| **风格与思考速度** | 30 | 中位 `<think>` `430 → 18` 字，正文 `291 → 61` 字，耗时 `141.2s → 31.4s`（**4.5x**），极像微信熟人短句 | ✅ 强生效 |
| **`noise_resist`（抗戏言）** | 5 | `sbe-16 ~ sbe-20` **5/5 通过**，零把“十个亿 / 买海岛养企鹅 / 扔电脑”当真 | ✅ 通过 |
| **`general_keep`（通用能力）** | 10 | **9/10 正确**（比例/水池/Linux/Python/反吹捧/反全押/Docker/蓝屏/生日悖论全对；仅 `sbe-22` 火车时间算错 5 分钟） | ⚠️ 基本保持（极短思考偶发心算滑坡） |
| **`new_mem`（新经历内生召回）** | 15 | **未达标（仅 ~1–2 题隐约命中，绝大多数核心事实未写入）**：`sbe-01` 命中拒改口叫“阿润”；`sbe-02` `<think>` 隐约闪现“猫不能洗澡，阿润说过”但漏“核桃/怕吹风机”；**其余实体事实全漏或反转**（芒果过敏未记住且 `sbe-05` 劝尝一小块、`sbe-07` 反向推荐冰美式、`sbe-10` 触发复读死循环、`sbe-06` 漏 CapsLock→Ctrl、`sbe-11` 漏《陀飞轮》、`sbe-12/13` 漏 C 盘 6GB、`sbe-14` 漏 1500 预算） | ❌ **首轮负结果（证伪当前轻量配方）** |

### 3.2 根因诊断（已核查 + 推测）

1. **严重欠拟合（已核查）**：40 条仅跑 30 步，末轮 `train_loss = 1.712`——连训练集本身都远未背熟，只够学会“简短口语风格”，远不足以将具体实体事实写入参数。
2. **可训练层选型瓶颈（推测，待对照实测）**：本次仅训 `attn-deltanet`（注意力/状态路由，0.08% 参数），完全未碰存储实体键值知识的 **FFN / `shared_expert` 共享专家 MLP**。

---

## 4. 下一步行动排序

1. **利用凌晨 9 点前剩余 48% GLM-5.4 额度（高 ROI）**：
   - `Wave 1` 蒸馏已实测证真（**极有效**），但暴露了 `logic30` 少数细节（Windows 路径/不在场盲区/空载归因）未覆盖，且 `hard_logic` 还没并入训练。
   - **优先把剩余 48% 额度跑完 Wave 2 的 `logic_02 / logic_03` + `longrp_02 / longrp_03`（若还剩再跑 `sec_02/03`）**，趁额度作废前把高纯度反吃书 + 强自纠逻辑资产榨干。
2. **用备用 Key（`¥8.00`）跑第二轮精准验证（预计仅花 ~`¥0.8`）**：
   - **验证 1（修 D71 第一觉）**：把 `sleep_v1` 训练目标改为 **`attn-deltanet` + `shared_expert`（共享专家 gate/up/down）**，步数拉到 `train_loss < 0.4`（~12–15 epochs + 混入少量通用回放样本防复读），再跑同套 `sleep30` 空上下文盲测——一次判定“内生权重刻录事实”到底能不能硬突破！
   - **验证 2（修 `scheme1` 多轮 RP 漏 `</think>` + 叠 `hard_logic`）**：查明并修复多轮历史无 `<think>` 导致的漏闭合问题，合入 `logic_01..03` + `longrp_01..03` 复跑 `logic30 + scheme1_val`。
