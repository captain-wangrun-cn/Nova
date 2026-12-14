# HANDOFF.md · 交接与执行顺序

> 面向**新会话的 agent**。先读 [AGENTS.md](AGENTS.md)（规则 + 环境事实），再看本文件（北极星方向 + 现在做什么）。
> 更新于 **2026-12-14 15:15**（**D74 已提交推送至 `origin/main`**，`pytest tests -q` **`219 passed`**；按需云算力平台双账号确认 **`instances=0`**，备用号余额 **`¥5.5506`**；**中文底盘 v2 44 MB 融合 GGUF LoRA 已可直接上酒馆**，**D71 睡眠巩固已打穿空上下文 0→1**；4B 早期 `src/nova/` 架构正式定性为只读归档，新主线全押 `Qwen4-35B + llama-server + D71`）。

---

## 📌 当前状态一屏总览（2026-12-14 · 新会话直接看这里）

| 维度 | 当前已核查状态 |
|---|---|
| **代码与仓库** | 分支 `main` 已同步至 `origin/main`（最新提交含 D65–D74 全部脚本与两轮实测报告），全量 `pytest tests -q` **`219 passed`**，`.secrets/` 与 `data/` 原始数据严格隔离未入库 |
| **云端算力与余额** | 按需云算力平台双账号均为 **`instances=0`**（零计费）；旧主号 `¥0.0002`、备用号（`.secrets/<local-cloud-key>`）余额 **`¥5.5506`**（已核查在售最便宜性价比机为 `RTX 4090 D 24G` ¥1.99/时，`4090 D 48G` ¥3.29/时） |
| **已落盘成品 LoRA**（`data/glm54-distill/verify_run2/`，gitignored） | ① **中文主力底盘 v2**：`base_v2_lora_gguf/nova_f16_fused.gguf`（44 MB，`logic30` 完答 `30/30` 提速 `2.56x`、抽审 `29/30` 全对、`scheme1_val` 漏 `</think>` `10/16→0/16`、`eval_loss=1.460`）；<br>② **D71 睡眠巩固 v1 / v2**：`sleep_v1_lora_gguf/nova_f16_fused.gguf` & `sleep_v2_lora_gguf/nova_f16_fused.gguf`（54 MB，含 `shared_expert` MLP，空上下文通用 `10/10`、抗噪 `5/5`、事实内生召回 ~45%） |
| **未训练的隔离弹药** | `data/glm54-distill/wave2/sec_01..03_out.jsonl`（90 条白盒网安/防御/CTF，严格与酒馆底盘隔离，按需 2 分钟单训 `sec_lora`） |
| **历史 4B 架构定位** | `src/nova/` + `src/server.py`（< 300 KB）**保留作只读历史档案与低成本结构沙盒，不再投入新开发、不向 35B 硬搬**；35B 推理/KV 量化/前缀缓存/多 LoRA 全面复用 `llama.cpp`（`llama-server`），后续只写轻量启停与睡眠自动化胶水脚本 |
| **180K–220K 硬件口径** | **已核查架构公式**：`Qwen4-35B-A3B` 仅 `10/40` 层全注意力（`kv_dim=512`），30 层恒定 DeltaNet；`-np 1` 下 **180K KV 仅 ~1.9 GB (`Q8_0`) / ~3.5 GB (`FP16`)，220K KV 仅 ~2.3 GB (`Q8_0`) / ~4.3 GB (`FP16`)**。<br>选卡：`32G`（5090）全显存甜点、`48G`（4090 D 48G ¥3.29/时 / 魔改 4090 48G）最稳、`24G`（4090 D ¥1.99/时）用 `UD-IQ4_XS` 略溢 2–3 GB（可换 `UD-Q3_K_XL` 全显存或 `--fit on` 少量内存溢出） |

### ⚠️ 4 个必须实机验证的待测坑（严禁未经实测拍胸脯）
1. **180K–220K 满上下文实机压测（待实测）**：真实总显存（含 DeltaNet 中间激活 + FlashAttention 缓冲）、200K 首字 prefill 耗时，以及仅在 `≤3K` 样本上训过的 `base_v2` LoRA 塞进 180K 长剧情后会不会吃书/掉智商。
2. **`base_v2` + `sleep_v2` 双 LoRA 同时挂载（待实测）**：至今只测过单挂；长线酒馆底盘与熟人短句睡眠槽叠加是否串味或互相抵消。
3. **D71 睡眠巩固 v3 提纯（待实测）**：空上下文召回目前 ~45%，需解决 ① 反向禁令“白熊反转”（如“不喝冰美式”反成推荐词）→ 改正向锚定写法；② 未进回放池旧槽被冲掉（《陀飞轮》漂移）→ 强制 100% 全槽位均衡回放；③ 实体串台与欠巩固 → 测试 `shared_expert r=32`。
4. **云端按需酒馆冷启动体验（待落地）**：目前空机拉 21GB 模型 + 编译 `llama-server` 要等 ~12 分钟；真要日常开酒馆需固化云端私有镜像或持久盘（开机 30 秒起服务）+ 一键启停防忘关机脚本。

---

## 🧭 北极星方向与交接必读（D70–D72 · 2026-12-13 定锚）

> **任何新会话接手，先认准这一节——它是当前最高准绳，高于早期 2026-09 的 4B/8GB 单轨旧假设。**

### 1. 我们在做什么，为什么做（D70）
- **定位（A > B）**：做一套**完全归用户所有（隐私、无审查、融合各家顶尖模型优点、低成本、自主可控）**的个人 AI 路线。近期先做**中文酒馆主力 + 轻量通用助手**，中长期沿着**与主流不一样的原创路径**成为**仿生人先锋**。
- **核心驱动力**：不是为了追热度或博流量，而是**证明自己的能力、判断与独特思考方式真的能走出一条不一样的路，而且真的能用**；出名随缘，做到极致自然被看见。

### 2. 双轨运行边界（彻底解开本地 vs 云端纠结）
- **云端（按需 Serverless）**：专扛 **185k 满上下文酒馆** 与高质感对话，目标体感**对齐甚至超越 Gemini**，平时不用不花钱。
- **本地（现有 4060 8GB）**：专扛 **小上下文简单跑一跑、随时吐字**，可接进其他外部 Agent 陪聊、处理简单日常任务，零边际成本、保持本地归属感。
- **三条防跑偏护栏**：① 不在本地硬磕 185k；② 不为博眼球追热点；③ 不同时铺开多条大线（严格阶段一闭环 → 推进仿生人先锋）。

### 3. 首选原创技术方向：**「清醒对话 + 睡眠巩固」活体记忆架构**（D71）
- **为什么和别人不一样（单人不对称优势）**：大厂服务数亿用户，只能靠外挂 RAG/文本摘要；Nova 只服务一个人，可以把记忆做成**人脑式「清醒对话 → 周期性睡眠巩固进独立轻量权重层」**（云端几分钟、几毛钱即可跑一轮，D67 已核查）。**清空全部上下文后，醒来依然内生记得经历与关系变化**，且每一觉独立存盘、睡歪了随时回滚。
- **必须直面的 3 个硬核待实测问题**（不美化可行性）：
  1. **多轮防遗忘（待实测）**：睡第 3 觉、第 5 觉时，需靠「旧记忆复习池 + 底盘人格锚点回放」防止记新忘旧或冲淡说人话底盘；
  2. **睡前海马体筛选 + 记忆分槽（待实测）**：过滤废话/戏言，并将酒馆多角色剧情记忆与个人长期记忆分槽隔离，防串台；
  3. **唯一硬验收标准（已定）**：**清空全部上下文**，盲测对比“睡前 vs 睡后”——必须同时通过 **① 新经历内生召回、② 上一觉旧记忆没忘、③ 通用酒馆智商与说人话没掉**。
- *备选先锋线留档*：路线 ②（混合架构原生脑状态存盘/休眠/分叉）与路线 ③（本地快脑 + 云端深脑仿生协同）留作后续进阶，不与路线 ① 抢资源。

### 4. 底盘蒸馏与数据源策略：**干净出厂标准版 + 熟人中转站自愿共享池**（D72）
- **出厂标准 + 可插拔定制**：出厂版只训通用硬素质（中文说人话、反谄媚、严守酒馆 Markdown、防吃书、D69 自适应 `<think>`、无审查、**10–15% 说人话的轻助手**），不锁死极端文风；后续合并或叠挂用户自定 LoRA 与 **D71 睡眠记忆槽**。
- **低成本数据源（破解 API 额度紧张）**：熟人中转站单开**「共享优惠分组」**（尚未搭开关，NewAPI 改造接入规范已落盘 [docs/17-relay-collection-spec.md](docs/17-relay-collection-spec.md)），由自愿切换分组的熟人正常玩酒馆/助手沉淀真实多模型交互，稀缺 API 额度只花在**便宜裁判掐尖 300–500 条 + `<think>` 归一化补齐**。
- **脱敏与筛选硬底线**：
  - **采集隔离**：独立优惠分组 + 源头约定（虚构酒馆切共享、现实隐私切普通）+ 落盘去身份（日换盐 `session_hash`，不存用户/IP/Key）+ 原始日志 7–14 天定时自毁；
  - **三层脱敏**：① 落盘前正则拦截（命中密钥/证件/财务整条丢弃）→ ② 踢除现实私生活会话 → ③ 进训练前对最后 500–1000 条跑语义隐私复检；
  - **四步筛选**：① 硬规则初筛（stop/白名单/去复读拒答）→ ② **抓重生成（Swipe）废稿丢弃、留被采纳且续聊的隐式好评** → ③ 去奇葩私有预设/状态栏 + 分题材限额 → ④ 便宜裁判掐尖 + `<think>` 归一化 + 人工抽检 20–50 条。

### 5. 下一步执行入口（按 2026-12-14 D74 收官后最新优先级排序）
- **优先 1（验真机手感 + 扫雷，预计 ~¥1.0–1.5）**：租 `4090 D 48G`（¥3.29/时，20–30 分钟）一口气实测 ① `base_v2` 拉满 **180K–220K** 上下文显存/首字/防吃书；② **`base_v2` + `sleep_v2` 双 LoRA 叠加**干扰检测；③ 映射出 OpenAI 接口给用户**酒馆亲聊 10 分钟**验收真实体感（顺手可多花 2 分钟单训隔离的 90 条 `sec_lora`）。
- **优先 2（冲 Nova 独门绝活，预计 ~¥0.6）**：本地重构 D71 睡眠巩固 v3 数据（**正向锚定去白熊反转 + 100% 全槽位均衡回放 + 防实体串台**），上 4090 D 用 `shared_expert r=32` 复测 `sleep30 + sleep_v2_20`，目标把空上下文事实召回从 ~45% 推向 **85%+**。
- **并行支线（体验与数据源工程化）**：① 固化云端私有镜像/持久盘 + 写几十行“一键开酒馆/聊完销毁”启停脚本；② 落地熟人中转站「共享优惠分组」脱敏采集开关（见 [docs/17-relay-collection-spec.md](docs/17-relay-collection-spec.md)）；③ 待睡眠巩固 v3 过关后，编写轻量“睡前筛选 + 一键做梦 + 回滚”自动化管家脚本。

---

> **最新增量（2026-12-14，D74，已核查）：第二轮云端 4090 D 全量训练与盲测收官（花费 `¥2.45`，备用 Key 剩 `¥5.55`，实例 `0`）—— 中文底盘 v2 全面达标，D71 睡眠巩固首次打穿 0→1 空上下文内生记忆！**
> 1. **中文底盘 v2（`verify_run2/base_v2_lora_gguf/nova_f16_fused.gguf`，44 MB）可直接上酒馆实聊**：合入 `scheme1_train(310) + rp_fix30(30) + logic(90) + longrp(60)` = 490 训 × 3 ep（`max_seq_len=3072`）；`eval_loss` 降到 **`1.460`**（R1 `1.518`），多轮 RP 漏 `</think>` **`10/16 → 0/16`**，`logic30` **`30/30` 完答、`0` 截断、提速 `2.56x`**（抽审 29/30 逻辑/防吃书/反谄媚全对），`markdown8` **`0` 截断**。
> 2. **D71 睡眠巩固 v1 + 增量续训 v2（`attn-deltanet-shexp`，54 MB GGUF）证真 0→1**：精准绕开 Unsloth 256 路由专家钩子只挂 40 层共享专家 MLP；空上下文盲测下 `general_keep` **`10/10`**、`noise_resist` **`5/5`**，首次无 RAG 唤起称呼雷区、陈奕迅《陀飞轮》、芒果过敏、1500 椅预算、Python+FastAPI+原型、3 公里慢跑等私人记忆；同时诚实定位当前 ~45% 命中率的三大瓶颈（白熊效应反转、未回放旧槽漂移、实体串台）作为 v3 攻坚目标。
> 3. **下一步可选入口**：① 直接把 `base_v2` 融合 GGUF LoRA 挂上云端酒馆实测体感（或按需 2 分钟单训 `sec_lora`）；② 启动 D71 睡眠巩固 v3（正向锚定去白熊 + 全槽位 100% 均衡回放 + `shared_expert r=32`）；③ 拆分提交工作区 D65–D74 代码与文档。
> 详见 [reports/glm54-distill-cloud-ab-v2.md](reports/glm54-distill-cloud-ab-v2.md) 与 [D74](docs/13-decisions.md#d74--第二轮云端-4090-d-实测收官中文底盘-v2-全面达标漏-think-清零d71-睡眠巩固首次打穿空上下文-01-内生记忆召回)。

> **上一轮增量（2026-12-14，D73，已核查）：GLM-5.4 蒸馏资产收官（745 训 + 80 盲测）+ 首轮云端 4090 D 实测复盘（底盘证真、D71 定位瓶颈、打通 `llama-server --lora`）。**
> 1. **弹药库全绿收官（`data/glm54-distill/`，严格分库隔离）**：底盘主库 `370`（Wave 1 `340` + `rp_fix30`）+ 硬逻辑 `90` + 超长 19 轮酒馆 `60` + D71 第一觉 `100`（原 40 + 多角度 60）+ D71 第二觉 `35` + 独立白盒网安 `90` = **745 条全绿训练样本**；另有 **80 题永不入训盲测尺子**（`logic_eval30` 30 + `sleep_blind_eval30` 30 + `sleep_v2_blind_eval20` 20）。
> 2. **工程大突破**：用 [colab/fuse_qwen4_lora_gguf.py](colab/fuse_qwen4_lora_gguf.py) 块对角融合 DeltaNet 投影（`attn_qkv_gate` / `ssm_beta_alpha`），彻底打通 `llama-server --lora`（8 秒热加载、**120–130 tok/s**）；并在 [colab/train_qwen4_35b_gguf_lora.py](colab/train_qwen4_35b_gguf_lora.py) 拦下了 Qwen4 双 `<think>` 模板暗坑。
> 3. **首轮云端 A/B 实测（旧 Key `¥2.156` 用完归零，备用 Key `¥8.00` 未动，详见 [reports/glm54-distill-cloud-ab-v1.md](reports/glm54-distill-cloud-ab-v1.md)）**：
>    - **Wave 1 底盘（310 条 × 2 epoch）正向大胜**：治好纯基座思考话痨病，`logic30` 中位 `<think>` **`2977 → 377` 字（7.9x）**、有效完答 **`23/30 → 29/30`**，`markdown8` 列表遵守 **`2/5 → 4/5`**，状态栏扣减精准；仅暴露 1 个多轮 RP 惯性漏吐 `</think>` 待修。
>    - **D71 第一觉（40 条 × 30 步，`attn-deltanet`）诚实负结果**：风格剧变（提速 **4.5x**）、抗戏言 `5/5`、通用 `9/10`，但实体事实未刻入（30 步 `train_loss=1.712` 严重欠拟合 + 未放开存知识的 `shared_expert` MLP）。
> 4. **明日直接起跑入口（用备用 Key `¥8.00` 花 ~`¥1.2`）**：① 拿 100 条完整第一觉 + 放开 **`shared_expert`** + 压低 `train_loss < 0.4` 复测 `sleep30`（通了顺手接第二觉测防遗忘）；② 修多轮漏 `</think>` 并合入 `rp_fix30 + logic90 + longrp60` 训出正式 **v2 中文底盘 GGUF LoRA**。
> 详见 [D73](docs/13-decisions.md#d73--glm-54-蒸馏资产收官745-训--80-盲测与首轮云端-4090-d-实测复盘底盘证真d71-首轮欠拟合负结果打通-llama-server---lora-融合加载)。

> **上一轮增量（2026-12-13，D72，已核查）：底盘蒸馏与数据源定案——出厂标准版 + 可插拔定制，熟人中转站自愿数据三层脱敏与四步筛选规范。**
> 1. **出厂标准 + 可插拔定制**：干净底盘（中文活人感/反谄媚/酒馆 Markdown/防吃书/D69 自适应 `<think>`/无审查 + **10–15% 轻助手**），方便用户自叠 LoRA 及接入 D71 睡眠记忆槽。
> 2. **熟人中转站自愿共享池**：独立优惠分组（采集开关待搭）+ 落盘去身份化（日换盐哈希、原始日志定时自毁）+ 三层脱敏 + 四步筛选漏斗（核心靠重生成隐式差评与续聊隐式好评），把稀缺 API 额度省下来专做裁判掐尖与 `<think>` 归一化。
> 详见 [D72](docs/13-decisions.md#d72--蒸馏与数据源定案干净出厂标准版--可插拔定制熟人中转站自愿数据三层脱敏与四步筛选规范)。

> **上一轮增量（2026-12-13，D71，已核查）：首选原创技术方向定型为「清醒对话 + 睡眠巩固」活体记忆架构。**
> 1. **核心路子**：白天正常对话，周期性“睡眠”将筛选后的经历与关系变化以低成本增量写入独立动态权重层；**清空上下文后醒来依然内生记得**，且逐版可回滚，发挥“单人专属、大厂无法规模化”的不对称优势。
> 2. **核心待实测难点**：多轮巩固防遗忘（旧记忆+底盘回放配比）、睡前筛选与记忆分槽（防酒馆角色与个人记忆串台）、空上下文盲测验收（新记住了 + 旧没忘 + 通用能力不掉）。
> 详见 [D71](docs/13-decisions.md#d71--首选原创技术方向定型清醒对话--睡眠巩固活体记忆架构)。

> **上一轮增量（2026-12-13，D70，已核查）：项目方向与北极星目标正式定锚（纯目标层）。**
> 1. **优先级与定位（A > B）**：先拿下**中文酒馆主力 + 轻量通用助手**（隐私、无审查、融合各家所长、低成本、自主权），再推进**仿生人先锋**原创主线；核心驱动力是**证明自己的能力与独特思考方式**（出名随缘，做到极致自然被看见）。
> 2. **双轨运行边界**：**满 185k 上下文酒馆（目标准 Gemini 体感）上云按需 Serverless**；**小上下文日常吐字 / 接其他 Agent 陪聊与简单任务放本地**，不再逼现有本地设备硬扛 185k。阶段一明确放宽旧 D06/D08/D17 限制，仿生人阶段再按新条件重启。
> 3. **三护栏**：不在本地硬磕 185k、不为出名追热点、不同时铺开多条大线（先让阶段一闭环再推进仿生人先锋线）。
> 详见 [D70](docs/13-decisions.md#d70--项目方向与北极星目标重定锚重场景上云185k-酒馆-轻场景本地先用爽再做仿生人先锋)。

> **上一轮增量（2026-12-13，D69，已核查）：确认全程开思考路线与“自适应 `<think>` 中文分工蒸馏”方案。**
> 1. **为何坚持开思考**：`Qwen4-35B-A3B` 仅 3B 激活，关思考易变浅/吃书；酒馆防吃书与未来仿生人“内心独白”都需要 `<think>`。但为防仿生人迟钝，须训成**自适应思考**：日常仅 **30–80 字短 `<think>`**（+ 10%–20% 关思考秒回），复杂剧情才用 **150–300 字深 `<think>`**。
> 2. **中文主力新数据（300–500 条）分工蒸馏配方**（绕开 Claude 隐藏原生思维链限制）：
>    - **70% 日常说人话 / 反谄媚 / 轻剧情（30–80 字短 `<think>`）**：用 **Claude / GPT-4o** 提示词显式输出 `<think>内心笔记</think>\n中文人话正文`（丢弃 API 自带冗长 thinking）。
>    - **30% 复杂长线 / 强防吃书（150–300 字真推理 `<think>`）**：用**原生全吐思维链的开源思考模型**（DeepSeek / Qwen / Kimi 思考版）；若正文有 R1 味，可质检过滤或喂给 Claude/4o 润色正文。
>    - **先出 20 条样张人工验收**，通过后再放量；训练时开 `--enable-thinking --max-seq-len 2048`（24GB 4090 用 `BS=4`）。
> 3. **老 526 条无思考英文数据**：可花按需云算力平台剩的 `¥2.16` 赠金（~`¥0.6`）跑一版 `enable_thinking=False` 对照，验证 0.08% LoRA 会不会把开思考训懒。
> 详见 [D69](docs/13-decisions.md#d69--思考模式策略定型酒馆与仿生人长期保持开思考自适应-think确定中文新数据分工蒸馏方案)。

> **上一轮增量（2026-12-13，D68，已核查）：训练数据主方向与中文酒馆主力确认。**
> 1. **第一阶段数据主攻方向**：**「酒馆逻辑感（记设定/状态不吃书、敢反驳不迎合）+ 说人话（去 AI 客服味）」**（现有 `balanced` 526 训 / 60 验正好匹配）；不拿小 LoRA 硬训做题式硬逻辑（交由 35B 底座）；文笔放第二轮用单一高纯度语料单独叠。
> 2. **酒馆日常主力语言已确认为中文**：遵循 D18 先英后中——先跑出纯英文第一版并**重点实测中文自然度与 Markdown 迁移**；若中文发僵，下一步最优先补高质量**中文「说人话 + 强逻辑剧情」语料**训中文 LoRA。
> 3. **选卡口径**：首选按需云算力平台余量 `¥2.16` 跑 4090 D（~15–18 分钟花 ~`¥0.6`）；如换 AutoDL，明牌稳妥选 `4090 / 4090D / 3090(内存≥48G) / A100-40G`，`vGPU-32GB/48GB` 须开机先验 `get_device_capability >= (8,0)` 与 `bf16`，严避 `V100 / T4 / 2080Ti / <24GB / ×2 拼卡`。
> 详见 [D68](docs/13-decisions.md#d68--数据训练主方向拍板酒馆逻辑感--说人话优先与中文酒馆主力确认)。

> **上一轮增量（2026-12-12，D67，已核查）：24GB 4090 D 全流程验证闭环 & `65x` 提速配方定型。**
> 1. **算力平台实测结论**：Colab Pro 账户无计算单元（0 CU 被拒 L4）、Modal 绑卡被拒后，改用**按需云算力平台 RTX 4090 D 24GB（56 GiB RAM，`¥1.99/小时`）**完成两轮验证，全部实例已销毁（`/open/instances` `total=0`，赠金剩 **`¥2.16`** 足够再跑 2~3 次完整正式训练）。
> 2. **已验证全链路 & 提速关键突破**（详见 [reports/qwen4-35b-gguf-lora-feasibility.md](reports/qwen4-35b-gguf-lora-feasibility.md)）：
>    - **下载与加载**：ModelScope 拉取 `UD-IQ4_XS`（~30 GiB）耗时 `408.1s`；`--disable-compile` 冷加载仅 `28.0s`。
>    - **`attn-deltanet + BS=8` 暴提 ~65x**：旧默认含 256 专家（`9.44 亿`参数、`3.6 GiB` LoRA）会触发 `20/40` 层 RAM offload，仅 `0.033 samples/s`（~2.3+ 小时/epoch）。改为 `attn-deltanet`（仅 **`1,625 万`参数 / `63 MB`**）、`--max-seq-len 1024`（数据集最长仅 `2195` 字符，零截断）、`--eval-strategy epoch` 后，`BS=4/6` 达 `0/40` offload，`BS=8` 达 **`2.162 samples/s`（`3.46s/步`，峰值 `19.62 GiB`，`5/40` offload）**，**1 epoch（526 条）仅约 4–8 分钟（`~¥0.15–¥0.25`）**。
>    - **GGUF LoRA 导出避坑**：去除基座目录内 `model.safetensors.index.json`（只留 `config.json + tokenizer*`）后，`llama.cpp/convert_lora_to_gguf.py` **11 秒**产出 **`32.5 MB`（`380` 张量）** GGUF LoRA，已写入 [colab/train_qwen4_35b_gguf_lora.py](colab/train_qwen4_35b_gguf_lora.py)（`--llama-cpp-dir`）。
>    - **评测坑提示**：[colab/eval_qwen4_35b_lora.py](colab/eval_qwen4_35b_lora.py) 单独推理时仍留 `20/40` 层在 RAM 且无 `causal_conv1d`，32 题全量建议导出 GGUF LoRA 后直接用 `llama-server --lora` 评测（`llama-server --lora` 上机实跑待验）。
> 3. **资产与脚本就绪（已核查）**：`src/pack_colab_data.py` 已产出脱敏包 `colab/data/nova_colab_jsonl_pack.zip`（`666,866 B`，仅 15 个 `.jsonl`：`526` 训 / `60` 验，0% tool，10.9% 精选 4o）；`tests/test_colab_pack.py` **3 passed**。
> 详见 [D67](docs/13-decisions.md#d67--24gb-4090-d-云端全链路与提速实测定型attn-deltanet--bs8-压至-48-分钟epoch确定-gguf-lora-离线导出闭环)。

> **上一轮增量（2026-12-12，D66，已核查）：战略阶段切换——冻结 4B 双通路原型，转向 Colab Pro + 单通路新基座。**
> 1. **方向拍板（“当下是酒馆，未来是仿生人”）**：D65 深圳酒馆真机实测确认 4B 在复杂 Markdown 格式与逻辑深度上存在参数上限瓶颈（叠加 `armCbest` 30.8% 4o 去列表体训练副作用）。依据 **D66**，**暂停 4B 双通路作为日常酒馆主力**，保留 S0–S5 验证成果归档；当下已锁定转为利用 **Colab Pro（High-RAM + L4 24GB / A100）** + **Unsloth GGUF LoRA**，在标准单通路 **`Qwen4-35B-A3B`**（`Gated DeltaNet` 混合线性注意力 + MoE 3B 激活 + 20B PLE 内存卸载生态）上微调通用酒馆与风格 LoRA；未来真正进入仿生人硬件阶段再重启持久化记忆与并发行动架构。
> 2. **可跨基座复用的现有资产（已核查 `data/s5-samples/` 精确行数，gitignored）**：
>    - 训练语料：Claude 4 批合计 **733 条**（`batch200` 200 + `batch2` 59 + `batch3` 374 + `batch4` 100）+ GPT-4o `chat` 两批 **224 条**（`batch1` 100 + `batch2` 124，另有样张 10 条）+ Gemini `batch50-clean` **50 条**。**注意**：若新 LoRA 需严格遵守酒馆 Markdown 格式，须剔除/改写 `gpt4o-chat` 里“严禁列表体和标题体”的 system 约束与样本。
>    - 评测尺子：`memory-probes-claude-gold-100.jsonl`（100 题）、`memory-probes-claude-gold-hard.jsonl`（45 题）、`data/eval/chat-tone-probes.jsonl`（24 题）、`src/s5_score_chat.py`。
> 3. **上一轮遗留工作区状态（D65，已核查）**：
>    - 未提交改动：`M src/chat.py`、`?? src/nova/stream.py`、`?? src/server.py`、`?? tests/test_server.py`（`test_server.py` + S5 CPU 清洗/评测 **69 passed**；深圳反向隧道与本地 `8000` 服务均已停止）。
>    - D64 历史产物更正：`.tmp/s5-train-ab/armC/` 实已在 `2026-11-15 04:48:45` 完成全部 232 步并落盘 [armC-results.json](.tmp/s5-train-ab/armC/armC-results.json)（`step 233` 行为分 `[1.0, -0.0, 1.0]`）与末点 `cross_blocks.pt`，只是尚未补跑 `gold100`/`chat`/`gold-hard` 评测。
> 详见 [D65](docs/13-decisions.md#d65--酒馆-openai-api-开放图解码缺首词修复与-4b-真机实测复盘路线分叉待拍板)、[D66](docs/13-decisions.md#d66--战略阶段切换冻结-4b-双通路原型当下酒馆路线转向-colab-pro--单通路新基座)。

> **上一轮增量（2026-12-09 ~ 2026-12-12，D65，已核查）：**
> 1. **酒馆 OpenAI API 开放与缺首词修复**：落地 [src/nova/stream.py](src/nova/stream.py) 与 [src/server.py](src/server.py)（零依赖标准库服务，SSE 流式/非流式/CORS/chunked 兼容/前缀 KV 复用/防 Qwen 模板吞多段 `system`/防 `\ufffd` 半字符乱码/末尾 `assistant` 续写），并**彻底修复图解码缺首词伪影**（`prefill()` 已算出第 0 个词 logits 但旧循环忽略并直接 `step()`；[src/chat.py](src/chat.py) 已同步修复，`s5_eval_chat.py` 暂未改以保旧基线可比）。`tests/test_server.py` **8 passed**；双通路 + `armCbest`（`max_len=4096`）真机实测中文 SSE 峰值 **5.539 GiB**、前缀复用追问 `29/47` token 命中（prefill `1556→159 ms`）。
> 2. **深圳 Docker 酒馆实测反馈（核心产品分叉信号）**：通过本机→`<remote-node>:18000` SSH 反向隧道实连深圳酒馆（4 个 `host` 网络容器）测试多轮后，用户反馈：**① Markdown 格式遵守差**（4B 指令遵循上限 + `armCbest` 含 30.8% 4o `list_body=0/headers=0` 训练偏好双重叠加）；**② 逻辑能力不足**（4B 参数量硬伤，与 [docs/07-capability-bounds.md](docs/07-capability-bounds.md) 预判一致）。目前 `server.py` 与隧道均已停止，**工作区改动暂未提交**（`M src/chat.py`、`?? src/nova/stream.py`、`?? src/server.py`、`?? tests/test_server.py`），**待用户在新会话拍板**：① 留 4060 8GB 改跑 **8B 单通路**、② 上 **24GB/云卡**跑 **8B 双通路**、或 ③ 拆开两线（另可先用 `ArmA`/纯基座对照剥离 `armCbest` 的格式压制）。
> 3. **D64 历史产物更正核查**：磁盘核查 `.tmp/s5-train-ab/armC/` 确认，2026-11-15 `04:48:45` ArmC 其实已完成全部 232 步并完整落盘 [armC-results.json](.tmp/s5-train-ab/armC/armC-results.json)（`step 233` 行为分 `[1.0, -0.0, 1.0]`）与末点 `cross_blocks.pt`，只是尚未补跑 `gold100`/`chat`/`gold-hard` 评测。
> 详见 [D65](docs/13-decisions.md#d65--酒馆-openai-api-开放图解码缺首词修复与-4b-真机实测复盘路线分叉待拍板)。

> **上一轮增量（2026-11-15，D64，已核查）：** 4o 蒸馏第二轮完结。**batch2（入库前质量过滤）124 条入库**（$0.2748、红线全零、100% 词数带内）——修 D63 两残留缺陷的定向尝试。**ArmC 训练在 ~step160/232 因系统 RAM commit 压力挂死**（CPU 自旋+GPU 0W，区别于 D50/D62 的 GPU 显存换页层），04:55 止损；**best.pt=step211（91% epoch）恰已落盘**，损失极小。**评测定音**：chat 六臂——armCbest 词数 50.2/emoji 0.25 全臂最低/红线全零/反谄媚结构保留，但**词数下限 0.46 与 armBfinal 持平 ⇒ 核心负结果：数据过滤修不了下限失守，根因是 4o 风格 × system prompt 下限的张力（中位 49 vs 下限 50），下一步改 system prompt 重蒸**；gold100——correct 90/100（打平 old485）、**swap 92/100（五臂最高）**、off 7/100 ⇒ 记忆零回归，**部署首选改为 armCbest**。**OpenRouter 地理门禁事件**：OpenAI 系模型对香港出口 403，经 mihomo 命名管道临时切美西节点蒸馏、完事切回——L1 教师可用性依赖代理出口地区。盲评 6 标签就绪（A=armA/B=armB/C=armBfinal/D=armCbest/E=base/F=old485）。报告 [reports/s5-4o-batch2-armc.md](reports/s5-4o-batch2-armc.md)、[D64](docs/13-decisions.md#d64)。

> **上一轮增量（2026-11-12，D63，已核查）：** 双臂对照**完结**。Arm B 清显存后完整重训：182 步、loss 2.32→1.32、**25.5s/步**（vs ArmA 73.8s——"步速由 PagedAdam 换页决定"双向验证）。**4o 语气增益成立（待盲评终确认）**：反谄媚结构生效（s1 创业题 armB 执行"兴奋→诚实风险"、armA 纯鼓吹；谄媚词 B(1)<A(2)）、风格迁移（词数 97.7→58.9/47.1）；残留 armBfinal 词数下限达标率 0.46。记忆无损（定论）：gold100 四臂 old485 90/89/6、ArmA 89/86/7、ArmB-best 83/86/4、**ArmB-final 90/86/6（correct 打平 old485，部署首选）**。**gold-hard 定位修正**：off≈correct（事实在上下文，裸读即 87-89%），swap 显示 78-82% 抗错误注入——它是稳健性尺子，v2 须改"事实只在记忆"设计。chat 五臂评测+盲评文件就绪；**解码缺首词伪影待修**；工作区未提交。报告 [reports/s5-4o-chat-ab.md](reports/s5-4o-chat-ab.md)、[D63](docs/13-decisions.md#d63)。

> **上一轮增量（2026-11-10，D60，已核查）：** Opus 4.6 第四轮已由主助手完成，最终 **100 条英文 mem**（40 行为调整／40 状态更新与相似实体／20 联合推理），25 场景×4问法；首轮94合格＋6条独立补采合格，错误原文与逐条语义理由保留。网关原生 Messages＋官方SDK请求 adaptive/high，**接受参数但内部high无法验证**。完整学生输入364–454 token，仅末条assistant监督；相关 **84 CPU tests passed**，GPU忙未跑全套。最终 `data/s5-samples/batch4-claude-clean.jsonl`；[报告](reports/s5-claude-round4.md)、[D60](docs/13-decisions.md#d60)。本轮没有训练、不改gold、不动4o；batch4未自动加入旧`--claude`默认三批，未来混合训练需显式`--data`并按slug分组。

> **本轮（2026-11-02 ~ 2026-11-05）重大突破与事实（已核查）：**
> 1. **S5 1-Epoch 训练与 40 题黄金探针 A/B 正向大捷（D57 落地）**：
>    - 485 条清洗合格 Claude 样本完成 1 个完整 Epoch 训练（122 个累积步，388 训练样本，`--accum 4 --lr-schedule cosine`），GPU 100% 满载（7.90 GiB，耗时 ~105min），训练中行为监控动态从 50% 阶梯式提升至 80%，保存 `cross_blocks.best.pt`（Step 123）。
>    - 40 题全量黄金探针独立 A/B 终测：正确记忆命中率 (correct) 从基座 **65.0% (26/40) → 80.0% (32/40)**（**+15.0%**）；置换敏感度 (swap) 从基座 **52.5% (21/40) → 82.5% (33/40)**（**+30.0%**）；无记忆基准仅 1/40（无漂移零幻觉）；改变响应率 100%。彻底终结 D54 所谓“训练后倒退”的负结果假象！
> 2. **150 题大样本探针深层对比启示**：
>    - 实测证明：旧小说数据裁剪出的 110 条因果度太差（无提问/旁白续写，`off` 与 `correct` 均在 25% 摇摆）；
>    - 唯有带明确 `question`、同形实体对立的黄金探针（40 题下 80% 命中）是唯一有效的因果试金石。
> 3. **API 教师切换为 Opus 5.5 准备就绪**：
>    - 网关 `http://<private-relay-host>`（Key: `.secrets/<local-secret-key>`）成功调通 `claude-opus-5-5-high`（支持 thinking 思考段独立剥离），首条探针已落盘；
>    - 批量蒸馏脚本 `src/s5_distill_gold_probes.py` 已落地，支持批量扩充黄金探针至 100~150 组。
>    详见报告 [reports/s5-epochs1-gold-ab.md](reports/s5-epochs1-gold-ab.md) 与决策 [D57](docs/13-decisions.md#d57)。
> 4. **100 题黄金探针 A/B 终测（D58）——D57 被证实且被低估**：
>    - batch3 补齐至 50 条（claude-opus-5-5-high 蒸馏，`max_tokens` 2048→4096 修确定性截断），合并落盘 `data/s5-samples/memory-probes-claude-gold-100.jsonl`（带 `batch` 标记，`src/s5_merge_gold_probes.py` 断言 100）；
>    - 总体 correct **64.0%→90.0%**、swap **60.0%→89.0%**；**真 held-out（batch2+3，从未参与选点）correct 63.3%→96.7%、swap 65.0%→93.3%**，增益大于 batch1（+15.0/+30.0）——无选题偏置，batch1 反而是最难一层；batch1 与 D57 **逐位复现**（评测确定性二次验证）；batch3 已近饱和（98%/96%），**尺子下一步要向更长历史/多跳/更强干扰升维（承接 D39）**；
>    详见报告 [reports/s5-eval-gold100-ab.md](reports/s5-eval-gold100-ab.md) 与决策 [D58](docs/13-decisions.md#d58)。
> 5. **L1 教师表受控扩充（D59）**：GPT-4o 经 OpenRouter（本机代理）进 L1 日常对话，新类别 `category=chat`，110 条落盘（总成本 **$0.1395**、$0.0013/条、零失败）；反谄媚三红线由 2025 社区事故反推，反模板质检全过；Gemini 3.8 的 L1 走量**仍未放量**，chat 与 Gemini 侧合并进训练入口是下一步。
>    详见决策 [D59](docs/13-decisions.md#d59) 与 `src/s5_gen_gpt4o_chat.py`（带 usage.cost 记账 + 预算熔断）。

---

## 一、现在的位置

| 项 | 状态 |
|------|------|
| 设计文档 | ✅ **16 份，3359 行**（`docs/01` ~ `docs/16`） |
| 决策 | ✅ **72 条（D01–D72）**（`docs/13-decisions.md`）；S0–S5（D01–D65）已在 4B 上完成；D66 转向 `Qwen4-35B-A3B` 单通路；D67 完成 24GB 4090 D 提速与 GGUF LoRA 离线导出验证；D68–D69 拍板中文「酒馆逻辑感+说人话」与“自适应 `<think>`”；**D70 重定锚北极星目标（185k 上云 Serverless / 轻场景本地）+ D71 选定「清醒对话 + 睡眠巩固」+ D72 定案「干净出厂标准版 + 熟人中转站自愿共享三层脱敏与四步筛选」** |
| 教师选型 | ✅ **D24/D59/D69/D72 统合**：熟人中转站自愿共享池承接真实多模型流量（Gemini/Claude/DeepSeek/4o/Kimi 等），自有 API 额度集中用于便宜裁判掐尖 + `<think>` 归一化 + 轻助手补漏 |
| 代码 | ✅ **S0-S5 + 酒馆 API + 35B LoRA 训练/打包管线（均工作区未提交）**：`src/nova/stream.py`、`src/server.py`、`src/chat.py`、`tests/test_server.py`；**新增 `src/pack_colab_data.py`、`data/eval/markdown-rp-probes.jsonl`、`colab/`（`train_qwen4_35b_gguf_lora.py` / `eval_qwen4_35b_lora.py` / `export_and_deploy.sh` / `README_COLAB.md`）、`tests/test_colab_pack.py`、`reports/qwen4-35b-gguf-lora-feasibility.md`** |
| 环境 | ✅ 本地 4060 8GB（torch 2.6.0+cu124 + Qwen3-VL-4B 已缓存 `.hf-cache`）；**云端验证完结：按需云算力平台 RTX 4090 D 24GB（无活跃实例，余额 `¥2.16`，Key 存于 `.secrets/<local-cloud-key>` gitignored）** |
| 代码托管 | ✅ **<https://github.com/captain-wangrun-cn/Nova>**（**public**，默认分支 `main`）。提交规范见 [AGENTS.md](AGENTS.md) 第六节 |
| 下一步 | **待用户从顶部「🧭 北极星方向（D70–D72）」选先手：**① **线 0（数据源）**：给熟人中转站搭「共享优惠分组」去身份化采集 + 硬规则脱敏开关；② **顺序 A（稳扎底盘）**：先出 20 条中文出厂标准样张验收 → 放量 300–500 条训出厂版 → 云端 185k 实聊 → 跑“第一觉”睡眠巩固；③ **顺序 B（先证奇招）**：用按需云算力平台余量 `¥2.16` 先跑极简“第一觉”空上下文睡眠巩固概念验证。（另可选先拆分提交 D65 与 D66–D72 工作区改动） |

**一句话（2026-12-13 更新）：4B 双通路原型已验证归档；当前以 D70–D71 为准绳——云端 185k 酒馆主力 + 本地轻助手双轨并行，并以「清醒对话 + 睡眠巩固」作为首选原创突破口。**

---

> ## ⚠️ 2026-09-21 环境事实更正（原始记录；内容已并入 `AGENTS.md` 第四节）
>
> 1. **`D:\360MoveData\Users\18889\Documents\Nova` 是一个符号链接 → `H:\Nova`。** 项目实体在 **H 盘**上，不是 D 盘。写"D 盘"实际消耗的是 H 盘空间。因此第三节"**D 盘低于 10GB 时把 `.venv` 挪到 H 盘**"的预案**不适用**（它已经在 H 盘上了）。
> 2. **缓存不再放 `H:\hf-cache`。** 本次按用户指示"直接在 nova 文件夹下"，改为项目内 `.hf-cache/` / `.pip-cache/` / `.tmp/`（已进 `.gitignore`）。因为项目实体就在 H 盘，这些目录同样**不在 C 盘**。⚠️ **别把缓存指回 `H:\hf-cache`，那会另建一份重复的 9GB 缓存。**
> 3. **C 盘余量是 6.48GB**，不是文档写的 0.4GB。仍然不写入 C 盘。
> 4. **本机机器级环境变量 `HF_ENDPOINT=hf-mirror.com` 缺少协议头**，会让所有 HF 请求直接报 `UnsupportedProtocol`。**必须显式覆盖为带协议的形式：** `$env:HF_ENDPOINT='https://hf-mirror.com'`。
> 5. **`triton-windows 3.2.0.post21` 已装入 `.venv`**（与 torch 2.6.0 兼容；`3.8.0` 不兼容）。Triton / Inductor 缓存目录必须显式指向 H 盘（`TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR`），否则报 `WinError 5`。**但 `torch.compile` 目前对本模型不可用**，见 **D27**。
> 6. **命名澄清（易误判）：`reports/speed-path1-nf4-gemv.md` 与 `tests/test_nf4_linear.py` 属于「速度路径 ①」，不是路线图的 S4。** 路线图的 **S4 = 记忆最小实现**，已在 **2026-09-22 完成**（见第七节）。这两处此前误标了 "S4"，已改名/改标题。

---

## 二、执行顺序总表（S0 → S5）

| 阶段 | 目标 | 预估 | 验收标准 |
|:---:|------|:---:|------|
| **S0** | 环境就绪 | 半天 | ✅ **已完成** —— [reports/s0-environment.md](reports/s0-environment.md) |
| **S1** | Tokenizer 探针 | 1 小时 | ✅ **已完成** —— [reports/tokenizer-report.md](reports/tokenizer-report.md) |
| **S2** | 单通路基线 | 半天 | ✅ **已完成** —— [reports/baseline-qwen3vl4b.md](reports/baseline-qwen3vl4b.md)（4-bit 10.64 tok/s / 8-bit 4.91 tok/s / 峰值 2.79 GiB） |
| **S3** | **双通路骨架** | 2-4 天 | ✅ **已完成** —— [reports/s3-dual-path-skeleton.md](reports/s3-dual-path-skeleton.md)（8 passed / 门控关闭**逐位一致** / 峰值 4.57 GiB） |
| **S4** | 记忆最小实现 | 2-3 天 | ✅ **已完成** —— [reports/s4-memory-min.md](reports/s4-memory-min.md)（**8/8 取回** / 不注入 0/8 / 跨进程可复现 / 峰值 5.17 GiB） |
| **S5** | 数据与蒸馏 | 里程碑 2 | 500-1000 条跑通管线（届时再开） |

**排序原则：**
1. **最便宜、最能证伪的先做** —— S1 只花 1 小时就能关掉文档里挂着的"待实测"。
2. **最大风险独占整块时间** —— S3 是"架构到底行不行"的唯一关键，之前不要碰训练。
3. **训练排最后** —— 骨架没验证前，数据集和 GPU 时间都是浪费。

> **S5 的教师池已经定好了**（**D24**，2026-09-21 核查，配方 **v4 七层**）：L1 散文/对话 = **Gemini 3.8 Flash（资源最多）** + Claude Opus 5 25-30%；L2 角色沉浸 = `orcarouter/GLM-5.3-Flash-Uncensored-FP8`（MIT）20-25%；L3 长线/状态 = Kimi K3·K2.6 + DeepSeek V4 Flash 系 20-25%（**禁止用 Gemini**）；L4 NSFW = 无审查开源 15-20%；L5 工具/结构 = Gemini + GLM-4.7-Flash；L6 裁判 = Gemini 3.8 Flash；L7 同族保底 = Qwen3.8-27B 5%。**Gemini 三条实操：生成数据关 streaming、走 NanoGPT/OpenRouter 端点、清洗思考段。** 完整配方见 [08-data.md](docs/08-data.md) 第六·补6。**开 S5 时不要再重新调研一遍教师。**

---

## 三、S0 · 环境（✅ 已完成 2026-09-21）

> **实测结果：** torch **2.6.0+cu124**，`cuda.is_available()==True`，RTX 4060 Laptop 8.0 GiB（sm_89）。
> 完整证据与本次实际执行的命令见 [reports/s0-environment.md](reports/s0-environment.md)。
> 下面的命令块是**原始配方**，保留备查；与实测的差异是缓存目录（见第一节的更正框）。

```powershell
cd D:\360MoveData\Users\18889\Documents\Nova
$env:HF_HOME='H:\hf-cache'; $env:PIP_CACHE_DIR='H:\pip-cache'; $env:TMP='H:\tmp'
New-Item -ItemType Directory -Force -Path reports,src,tests,data,models | Out-Null

$base="C:\Users\18889\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
& $base -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -U transformers accelerate safetensors pytest pillow

.\.venv\Scripts\python.exe -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

- 需要联网；命令失败就用 `require_escalated` 重发。
- 预期输出：`2.x.x True NVIDIA GeForce RTX 4060 Laptop GPU`。
- 若 cu124 轮子不可用，依次试 cu126 / cu128。
- torch + CUDA 库装完约 **3-6GB**，占 D 盘（D 剩 32GB）。**D 盘低于 10GB 时，把 `.venv` 挪到 H 盘。**

> **要用户批准的事：** 本机网络受限，`pip install` 与模型下载都需要用户点同意（`require_escalated`）。建议一次给出可复用的前缀规则，例如 `pip install`、`hf download`，免得每条命令都问一遍。

**下载基座（S2 之前完成）：**

```powershell
.\.venv\Scripts\python.exe -m pip install -U "huggingface_hub[cli]"
$env:HF_ENDPOINT='https://hf-mirror.com'   # 直连不通时启用
#
# 新版 CLI 是 hf.exe，旧版是 huggingface-cli.exe；两者都不确定时用下面的 Python 一行（版本无关）：
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-4B-Instruct')"
```

约 9GB，落在 `H:\hf-cache`。**下载前先确认 `$env:HF_HOME` 已设为 `H:\hf-cache`**，否则会灌进只剩 0.4GB 的 C 盘。

---

## 四、S1 · Tokenizer 探针（✅ 已完成 2026-09-21）

> **验收结果：全部通过。** 报告 [reports/tokenizer-report.md](reports/tokenizer-report.md) · 原始数字 [reports/tokenizer-probe.json](reports/tokenizer-probe.json)
>
> - 中英 token 比 **1.02x**（"中文费 2-3 倍"作废 → 新决策 **D25**）；中文 **0.796 tok/汉字**
> - chat template **9 项检查全过**：`<|im_start|>` / `<|im_end|>` 严格成对，且全部是**单 id**
> - **新发现（对 S5 是硬约束）：** 正文里字面出现 `<|im_start|>` 会被 tokenizer 当**真正的控制符**切出来 → 数据管线必须清洗，见 [docs/08-data.md](docs/08-data.md) 五·补2
> - 已回写：[docs/15-language-plan.md](docs/15-language-plan.md) 第 2.5 节、[docs/13-decisions.md](docs/13-decisions.md) **D25**

产出：`src/tokenizer_probe.py` → `reports/tokenizer-report.md`

必须包含：

1. **中英 token 效率实测** —— 同一段内容的中英对照，给出 tokens/字符、tokens/词，得出比值。
   → 结论回写 [docs/15-language-plan.md](docs/15-language-plan.md) 第 2.5 节，把"待实测"改成实测值。
2. **chat template 验证** —— 构造 3 轮 RP 对话 → `apply_chat_template` → 解码回看 `<|im_start|>` / `<|im_end|>` 是否成对。
   → 这是**上次训练输出乱码的根因排查**（见 [docs/08-data.md](docs/08-data.md) 第五节），必须先坐实。
3. **关键常量** —— 词表大小、特殊 token、最大上下文、vision token 占位符、pad / eos 行为。

验收：报告落盘；把可复用的模板包装写成 `src/chatfmt.py`（后续所有数据与推理都用它，不许另写一套）。

---

## 五、S2 · 单通路基线（✅ 已完成 2026-09-21 · 需要被超越的基准）

> **结果：数字已落盘并冻结。** 报告 [reports/baseline-qwen3vl4b.md](reports/baseline-qwen3vl4b.md) · 原始输出 [reports/baseline-outputs.jsonl](reports/baseline-outputs.jsonl)
>
> | 指标 | 4-bit（速度基准） | 8-bit（质量对照） |
> |------|:---:|:---:|
> | decode 速度（6 条均值） | **10.64 tok/s** | 4.91 tok/s |
> | TTFT 均值 | 0.130 s | 0.264 s |
> | 峰值显存 | **2.79 GiB** | 4.58 GiB |
>
> - ✅ **显存达标**：4-bit 峰值 2.79 GiB，双通路（+约 2 GB）仍在 D17 的 7GB 预算内。
> - ⚠️ **速度不达标（10.6 vs 目标 60）**：已归因，**瓶颈是 bitsandbytes 的 4-bit kernel**（有效带宽 47 GB/s vs fp16 的 234 GB/s），不是模型/显存/配置。详见 [reports/s2-speed-diagnosis.md](reports/s2-speed-diagnosis.md) 与决策 **D26**。
> - ⚠️ **新确立的项目级结论**：fp16 在这张卡上上限只有 **~29 tok/s**，**60+ tok/s 必须靠 4-bit 级有效位宽** —— 量化不是优化项，是必要条件。
> - ❌ **qa-03（唯一有客观答案的题）答错**：输出 **18:17**，正确 **18:27** —— 中间步骤把 `3h45m` 误算成 215 分钟（正确 225），此后一路错到底。**不是不会做题，是中间状态算错后不自查** → 正是 Nova 想解决的那类问题，可作里程碑 2 的固定对照点。
> - **D19（是否换基座）** 还需要人工主观评分才能定；机器只能给速度。质量对照输出已落盘，见报告第三节。

- 固定 6 个 prompt（英文 RP ×3、短问答 ×3），存 `data/eval/baseline-prompts.json`（固定随机种子）。
- **速度用 4-bit 测**（TTFT、tok/s、峰值显存）；**质量用 8-bit 对照**。
  8GB 装不下 BF16 —— 权重本身就 8GB。
- 产物：`reports/baseline-qwen3vl4b.md` + `reports/baseline-outputs.jsonl`。
- 若 `bitsandbytes` 在 Windows + py3.12 装不上 → 备选：GGUF + llama.cpp 测速度；CPU 跑质量对照（慢但可用）。
- **这一组数字就是后续所有优化的比较基准**，也是 D19（是否换基座）的一半证据。

---

## 六、S3 · 双通路骨架（最大风险，慢一点也要做对）

> ### ✅ 2026-09-22 已完成 —— 结论见 [reports/s3-dual-path-skeleton.md](reports/s3-dual-path-skeleton.md) 与 **D28**
>
> **验收全过：** `pytest tests -q` → **8 passed**；**门控关闭时与基线逐位一致**（`max|diff| = 0.000e+00`，prefill + 8 步 decode）；峰值显存 **4.57 GiB** < 7GB；生成 20 token 正常。
>
> **代码在 `src/nova/`**（`config / norm / kernels / layers / cross / model / loader / generate`），测试在 `tests/test_nova_skeleton.py`，基准在 `src/bench_nova.py`。
>
> **顺手拿到的速度收益：** Triton 融合 RMSNorm → 同 36 层下 **13.34 → 16.05 tok/s（+20.3%）**；算子数 **8275 → 6529 / token（-21.1%）**。
>
> **开发中踩到的两个 bug（新会话必读）：**
> 1. `LeanRMSNorm` 权重建成了 fp32 → `exact` 反而与 HF 不一致；`triton` 因 kernel 内显式 `.to(fp16)` 而"侥幸"逐位一致。**"某个实现看起来更接近参考"不能当作它正确的证据。**
> 2. 自写前向的 `position_ids` 从 0 编号 → **prefill 对、decode 错**。**验收必须同时覆盖 prefill 与 decode。**
>
> **后续（第三轮）：** 在此基础上加了 **CUDA Graph 解码**（`src/nova/cache.py` + `src/nova/decode.py`），
> 单通路 **61.84 tok/s**。见 [reports/s3-graph-decode.md](reports/s3-graph-decode.md) 与 **D29**。

<details>
<summary>原始设计要求（保留备查）</summary>

**结构：** 共享 embedding + LM head；中间层复制成两条通路；每隔 4 层插一处交叉注意力；门控控制通信开关。

**正确性判据（最重要）：**

> **门控关闭时，双通路模型的输出必须与单通路基线一致。**

这一条通过，才算"骨架没写错"。做不到就说明权重复制、位置编码或 attention mask 有问题。

**单元测试 4 条：**
1. 前向 shape 正确
2. 门控关闭 ≈ 基线（数值级别接近）
3. 交叉注意力隔离（切断一条通路不影响另一条）
4. 生成 20 token 不崩

**显存验收：< 7GB**（留 1GB 给 KV cache 与系统）。

**失败预案（显存超限时按顺序退让）：** 只复制后半层 → 降 LoRA / 权重精度 → 减少交叉注意力层数 → 降上下文长度。

</details>

---

## 六·补一 · 速度路径 ①：Triton NF4 GEMV（✅ 2026-09-22 结案 —— **方向证伪**）

> 完整报告：[reports/speed-path1-nf4-gemv.md](reports/speed-path1-nf4-gemv.md) · 决策 **D30**（取代 D29 第 2 条的路径排序）

**结论：自写 Triton NF4 GEMV 打不过 bnb。路径 ① 结案，不再投入。**

| 证据 | 数字 |
|------|------|
| 7 个投影形状 | 自写 kernel 比 bnb **慢 1.31x ~ 2.75x**，**无一胜出** |
| 距 DRAM 下界 | bnb **1.19x**（9.79 ms）vs 自写 **1.99x**（16.28 ms）；下界 8.20 ms（2.04 GB @ 249 GB/s） |
| 36 组 launch 参数 | `block_n × num_warps × num_stages` **没有一个**快过 bnb |
| 更激进结构 | `tl.dot`/MMA 848us vs bnb 234us；`tl.gather` **编译失败**；全宽 BLOCK_N 568us；fp16 码本 394us |
| 端到端（36 层图解码） | `--quant nf4` **28.8 ms/token** vs `--quant bnb` **16.0 ms/token** |

**顺手捡到的真收益：`lm_head` 换 4-bit（`loader.enable_lm_head_4bit()`，现在是默认配置）。**

| 配置 | 图解码 ms/token | tok/s | 峰值显存 |
|------|:---:|:---:|:---:|
| 单通路 · fp16 lm_head | 16.0 | 62.35 | 3.09 GiB |
| **单通路 · 4-bit lm_head** | **14.0** | **71.34** | 3.28 GiB |
| 双通路 · fp16 lm_head | 24.8 | 40.38 | 4.65 GiB |
| **双通路 · 4-bit lm_head** | **22.7** | **43.99** | 4.83 GiB |

代价 **+0.187 GiB**（**fp16 的 `embed_tokens.weight` 必须保留** —— 它同时是输入 embedding 的表）；贪心解码 **24/24、32/32 个 token 与 fp16 一致**。

**新会话必读的两条：**
1. **微基准证明不了端到端收益。** eager 下 bnb 16.32 vs nf4 16.56 tok/s（几乎一样，甚至 nf4 略快），只有**图解码**（纯 GPU 时间）才暴露 **1.79x** 的真实差距。
2. **「已打满带宽」不等于「没得优化」。** lm_head 的 3.11 ms 确实打满了 250 GB/s（访存效率到顶），但**降位宽把要搬的数据砍到 1/4** —— 访存效率与数据量是**两件正交的事**。S3 报告曾据此下"没得优化"的结论，已更正。

**剩余空间很小：** 单通路 36 层 bnb **9.79 ms** vs DRAM 下界 **8.20 ms**，只剩 **1.19x**。要再大幅提速只能走 **③ 融合 RoPE / 去冗余拷贝 → ④ 融合注意力**。

**验收：** `pytest tests -q` → **28 passed**（含 `tests/test_nf4_linear.py` 11 条、`tests/test_lm_head4.py` 5 条）。

---

## 六·补二 · 长上下文注意力（✅ 2026-09-22 —— **一个开关换来 4 倍长度**）

**报告：[reports/long-context-attention.md](reports/long-context-attention.md) · 决策 D33**

起因是用户提的"让 4060 8GB 跑满 260K 上下文，再测信息过载时能不能注意到重点"。开工前先量天花板，结果**瓶颈不在原先设想的地方**。

**已核查（诊断脚本 `probe_long_context_vram.py` / `probe_attention_kernel.py` / `probe_kernel_mapping.py` / `probe_attention_tradeoff.py` / `exp_needle.py`）：**

1. **瓶颈是注意力后端，不是 KV cache。** 本机 torch 2.6.0+cu124 **没编译 flash attention**，而 mem-efficient / cuDNN 两个融合内核**都要求 Q/K/V 头数相同**；GQA（32 Q / 8 KV）+ `enable_gqa=True` → SDPA **退回 math 后端 → 实体化 O(n²) 的 fp32 分数矩阵**。3665 token 的 prefill 峰值 **8.80 GiB**（超过物理 8188 MiB，换页，29.1 s），7291 token 直接 OOM —— 而按 KV cache 算只该占 1.41 GiB。
2. **改一行就解决**：`gqa_in_sdpa = False`（进 SDPA 前先 `repeat_kv` 展平成 32 头）。**同轮内**对比：1749 token **2.1x**、3012 token **2.5x**、4096 token **4.1x**（6.76 → 3.26 GiB）。长度 ×4（1749 → 7146）峰值只从 3.15 涨到 3.53 GiB。
3. **数值正确性已过**：两边钉 math 后端时 `repeat_kv` 与 `enable_gqa` **逐位一致（0.000e+00）**；vs 手写 fp32 参考误差相同（4.07e-04）；**贪心 32/32 token 一致**。
4. **新天花板 ~14–15K token**（单通路 fp16 KV）。14363 健康（6.47 GiB / 9.36 s）；21615 峰值 8.50 GiB、prefill **375.9 s**（换页断崖）。
5. **信息过载下的选择性没有退化**：4 条**同形干扰事实**（格式相同，只有地点与号码不同）埋在不同深度、各问一次 → **1894 / 3665 / 7291 / 12728 token 全部 4/4 答对，零挑错**，峰值 6.67 GiB，prefill 6.8 s（clocks.sm 2340–2460 MHz）。

**`pytest tests -q` → 41 passed**（新增 `test_fused_attention_agrees_on_tokens`），总耗时 69 s → 53 s。

**新会话必读的三条：**

1. **`test_gating_off_matches_baseline` 两边钉在 `sdpa_kernel(MATH)`。** 它测的是**架构与权重保真度**，不该受"恰好 dispatch 到哪个内核"影响。**D28 的"逐位一致"今后必须注明是在 math 后端下** —— 展平后与 HF 不再逐位相同（原始 logits 有 fp16 累加级差异，`max|diff| ≈ 1.0` / 量级 112）。
2. **不要用跨时间点的数字算加速比。** needle 那次 3665 token 从 29.1 s 变 1.4 s，主因是**不再溢出到系统内存**，不是内核快了 20 倍。纯内核加速只看同轮的 2.1x / 2.5x / 4.1x。
3. **`GraphDecoder.capture()` 每次都会新建一张 CUDA Graph 并分配新内存池。** 每个问题都重捕（起点位置不同）会让显存爆掉 —— 实测重捕 9 次后 7905/8188 MiB 崩溃。只生成几十个 token 时直接用 `dec._body()`（eager）。

**离 262144 还有多远（算术推算）：** 262144 × 144 KiB = **36.0 GiB**，而 D17 预算内只剩约 **3.8 GiB** → 需 **~9.5x** KV 压缩。杠杆：**int4 KV（4x，不需训练）** → 跨层 KV 共享（2–4x，要训练）→ MLA（~4x+，要训练）；组合 ~16x 可摸到 224K。另加**算力墙**：注意力 O(n²)，12728 token 实测 6.8 s → 262144 token 约 **47 分钟/次全量 prefill**（增量轮次不受影响，仍 ~30 ms/token）。

**下一步（排序）：** ① ~~KV int4 量化~~ → ✅ **已完成，见六·补三** ② ~~用 needle 逐档量 int4 的精度衰减~~ → ✅ **已完成（12.7K 内零退化）** → ③ 跨层 KV 共享（里程碑 2）→ ④ 干扰项数量扫描（4 → 16 → 64 条同形事实）找退化拐点（**已提到最前，见六·补三**）。

---

## 六·补三 · KV int4 量化（✅ 2026-09-22 —— **精度没掉，但收益也一分没拿到**）

**报告：[reports/kv-int4.md](reports/kv-int4.md) · 决策 D34 · 代码 `src/nova/kvquant.py` · 测试 `tests/test_kvquant.py`（13 passed，全套 54 passed）**

**已核查：**

1. **记账 3.46x**：fp16 **144 KiB/token** → int4 **41.6 KiB/token**（K 按 `head_dim` 每 32 通道一组、V 按整条 128 一组；`min`/`step` 各 fp16，元数据只占 13.5%）。
2. **`--kv int4` 一开始 0/4 是接线 bug，不是精度损失。** 根因：`QuantRoundTripCache.update` 把已写入范围写成 `pos + 1`，而多 token 时 `StaticKVCache.update` 内部转调 `append_prefill` 且 `pos` 不推进 → prefill 时只有第 0 个位置被拷进工作区。**决定性线索是"本该恒等却不等"的对照组**（`residual=128` 在 15 token 上 `keep == 0`）。两条回归测试已入库。
3. **端到端 needle 逐档零退化**：**1894 / 3665 / 7291 / 12728 token 全部 4/4、零挑错**，与 fp16 基线逐档相同（含贴着 D33 天花板的 12728）。
4. **但误差真实存在**：K 相对 L2 误差最坏 **11.8%**；**第 0 层 K 通道离群 65x**（中间层 4.3–7.2x），该层噪声达通道激活的 **55%**。**"int4 无损"是错的，只是 4 道题的尺子测不出来。**
5. **开销**：朴素"先还原再算"同轮实测 **prefill 1.0–1.5x / decode 2.0–5.0x**；在 `max_len=18432`（贴近 8GB 上限）的 needle 环境里 prefill 涨到 **8.4x → 25.8x**（现象已核查，**归因标 `推测`**）。
6. **模拟版不省显存**：SDPA 必须吃 fp16 → 必须有整段 fp16 工作区。收益只按公式记账，**一分未到手**。

**新会话必读的三条：**

1. **别把"记账收益"当成"已实现收益"。** 目前 `src/nova/kvquant.py` 是一个**测量仪**，不是省显存的实现。真省只有融合核 / 分块 dequant + 在线 softmax 两条路，都没做。
2. **先别写融合核。** 顺序是：**①细尺子**（4→16→64 条干扰事实）→ **②试 8 位**（1.9x 但误差减半、torch 有现成路径，**性价比可能高于 int4**）→ **③K 分组方向对照**（改成按 **token 维**分组，每通道一条跨 token 的尺子；第 0 层 65x 离群说明现在这套在首层很吃亏）。否则会把一套可能要推倒重来的方案固化进 Triton。融合核的进场条件：写之前定死**与"先还原再算"的注意力输出逐位或 ULP 级一致**。
3. **记忆一律 fp16 存**（D34 第 4 条）：int4 只是**运行时 cache 的格式**，注入记忆时按当时格式量化 → **D09 的冻结判据不变**。要改这条必须新开决策 + 重测取回率。

**260K 的账（算术推算）：** 262144 × 41.6 KiB = **10.4 GiB**，D17 预算内只剩 ~3.8 GiB → **int4 单独还差 ~2.7x**，跨层 KV 共享 / MLA（都要训练）仍然必需。

---

## 六·补四 · P0：拆掉 O(n²) 掩码表 + 容量分桶（✅ 2026-09-22 —— **长上下文实验的前提，解码少搬 48–60%**）

**报告：[reports/decode-mask-bucket.md](reports/decode-mask-bucket.md) · 决策 D35 · 代码 `src/nova/decode.py` · 测试 `tests/test_decode_mask_bucket.py`（6 条，全套 60 passed）**

**已核查：**

1. **掩码整表拆掉了**：旧 `_build_mask_table` 常驻 `max_len²×2`（18432→0.63 / 32768→2.00 / 65536→**8.00 GiB**，是"上下文上限"的第一堵墙）；现在**图内即时构造一行**，常驻只剩 `8×max_len` 的 arange + 图内 `2×max_len`（65536 → **512 KiB + 128 KiB**）。**与旧表逐位一致**（测试钉住）。`_build_mask_table` 只留着做对照与核算旧体积。
2. **容量按桶分配**（`BUCKETS = 2070/4096/8192/16384/32768/65536`、`bucket_for()`、`GraphDecoder.for_length()`、`grow()`）：decode 读量随**桶**走，不随"随手给的 `max_len`"走。`used=2048` **139.1 → 56.1 ms/token（省 59.7%）**；`used=7291` **138.7 → 71.2（省 48.6%）**（单通路 triton，同轮交替两遍取小，`clocks.sm 2460`）。**耗时的判据仍是"只随 `max_len` 走"**。
3. **选桶与搬家都不改结果**：窄桶 vs 宽桶、`grow()` 前后，贪心 token **逐个相同**；跨桶重捕的显存增量**正好等于**多出来的 KV 容量（2026×144 KiB = 291.7 MiB / 4096×144 KiB = 576 MiB）⇒ 不漏。
4. **"重捕就爆显存"是误判**：三种图内存池策略的逐轮 allocated 基本平。**共享池反而会踩 PyTorch 裸 assert**（`CUDACachingAllocator.cpp:2225`，只在 pytest 全量跑中触发、脚本 5 种序列复现不出）⇒ `capture()` 默认 `pool="off"`（不共享）。

**没解决的（就是第五轮的门）：**

- **64K 仍装不下**：fp16 KV 在 65536 是 **9.00 GiB** ⇒ 必须靠 **E2 滑窗层**。
- decode **固定地板 ~59 ms/token**（`max_len=2070` 时 KV 只占 ~1 ms）、prefill 的 **O(n²) 算力墙**（12.7K=6.8 s → 32K≈45 s → 64K≈180 s）都没动。
- 逐轮 **+8.1 MiB** 的缓慢增长来源未定位（**待实测**）；共享池 assert 的触发条件**推测**（依赖分配器状态），处置是默认绕开。

> 第六·补三留下的三条**仍然有效**：①别把"记账收益"当"已实现收益"；②**先别写融合核**（顺序：细尺子 → 8 位 → K 分组方向 → 再谈融合核）；③记忆一律 fp16 存。

---

## 六·补五 · E1 记忆路由（✅ 2026-09-22 —— **判据未达，不 adopt**）

**报告：[reports/memory-routing.md](reports/memory-routing.md) · 决策 D36 · 探针 `src/diagnostics/probe_memory_routing.py`**

**已核查（三档段长，干草堆 7291 token / 4 条形近事实 / `clocks.sm` 2460）：**

1. **段级静态代表 K 路由达不到判据**：`recall@4` 在 seg=1024/256/64 上分别是 **0.75 / 0.25 / 0.75**（要求 ≥ 0.95）⇒ **不 adopt**。精确路径（现有 `MemoryStore.scores()`）三档**都是 1.00**。
2. **`top-‖K‖` 明显差于 `mean-K`**：侧会话"用范数最大的、不要用平均"**被证伪**（最差一档名次 **93/112**）。段级平均 `‖K‖` 的最大/中位只有 **1.00x** ⇒ 连"挑出 attention sink 段"这件事它都做不到。
3. **旋转不是变量**：pre-RoPE / 注入帧旋转 / 旋转后平均，每档差距 ≤ 1 名。
4. 代价：精确 **3192–3278 ms/题** vs 路由器 **2.03 ms/题**（28 段）⇒ 路由器快约 1500x，但**不够准**；精确够准，但 **100K 记忆要扫 7.2 GB（显存放不下）** —— 这才是真问题。

**下一步的替代方向（都还没测）**：查询相关的粗筛 + 小集合内精确重排；或把 K 压小但**别丢 token**（**E3** 覆盖量化那条）。

---

## 六·补六 · E2 滑动窗口（✅ 2026-09-23 —— **不 adopt：质量崩、代价还是反的**）

**报告：[reports/swa-window.md](reports/swa-window.md) · 决策 D37 · 代码 `src/nova/cache.py`（`WindowedKVCache`）+ `decode.py`/`layers.py`/`model.py` · 测试 `tests/test_swa.py`（6 条）**

**已核查：**

1. **质量门控未过**：每 4 层 1 全局 + W ∈ {1024,2048,4096}，在 **7.3K 与 14.5K** 上下文上 **全部 0/4**（全量基线 4/4）；32K 档 0/4。
2. **不是单纯的"截断"**：**W=8192（盖住整段 7.3K）时 4/4** ⇒ ring/掩码/分块实现都对；而 W=4096 时**落在窗口内的两条事实也没答出** ⇒ 检索需要足够多的层同时看到关键 token（9/36 不够）。机制归因标 **推测**。
3. **提高全局层比例会把"答不出"变成"答错"**：每 2 层 1 全局 + W=4096 → 1/4 正确、**3/4 挑错**（答成另一条形近事实）。信息过载下这比"想不起来"更糟。
4. **滑窗下的 S4 记忆取回 7/8 → 5/8**（3710 token 上下文，注入的记忆掉出局部层窗口）。
5. **代价方向是反的**：KV 省 40–67%，但 **prefill 更慢**（加性窗口掩码把因果稀疏性变成稠密读）：7.3K 档 5.6 s vs 全量 4.1 s；29K 档 **180.3 s**（同长度因果外推约 35 s）。峰值也没降（7.63 GiB @32K）。
6. 顺带修一个真 bug：`prefill` 把 ring 的 `first` 覆盖成 `offset` ⇒ S4 记忆注入路径上局部层窗口被清空（**所有问题都答不出**）；`test_second_prefill_keeps_window` 已钉住。

**对 260K 的结论**：**"少看 token"这条路（滑窗 / 丢 token）在不训练的前提下被证伪**，重心回到
**"不看少、但看便宜"** ⇒ **E3（8 位 KV，不丢 token）→ E4（融合核）**，以及里程碑 2 的训练侧压缩。
另有一条实现约束：**带状注意力不能靠加性掩码实现**，真要做窗口得让内核跳过窗口外的块。

---

## 六·补七 · E3 8 位 KV（✅ 2026-09-23 —— **通过，改选 int8**）

**报告：[reports/kv-quant-8bit.md](reports/kv-quant-8bit.md) · 决策 D38 · 探针 `src/diagnostics/probe_kvquant_bits.py` · 测试 `tests/test_kvquant.py`（19 条）**

**已核查（真实 K/V 3665 token + needle 8K 档，同轮）：**

1. **`int8`（K 按 token 维分组，`int8t64`）与 fp16 逐题一致**：4 干扰 4/4、16 干扰 13/16、64 干扰 54/64，含挑错的那几条都相同。
2. **误差只有 int4 的 1/50**：K relL2 0.0018（int4 0.0910）；**通道最坏 0.0037**（int4 0.7705）。
3. **记账 1.86–1.91x**（int4 3.46x）；prefill 与 fp16 基本同速，**远好于"int4 先反量化再喂 SDPA"**。
4. **D34 第 3 条被验证**：K 改按 token 维分组后通道最坏误差 **18x** 变好。
5. `fp8` 不进默认路径（精度不占优、记账更差、per-tensor 更糟）；要写融合核就写 **int8** 的。
6. 顺手修一个真 OOM：`QuantRoundTripCache` 必须用 `base=dec.cache` 复用已有 cache（否则两份 cache 同时在显存里，18432 槽位下 8.3 GiB 直接爆）。

---

## 六·补八 · E5 干扰项扫描（✅ 2026-09-23 —— **尺子本身就是结论**）

**报告：[reports/interference-scan.md](reports/interference-scan.md) · 决策 D39 · 尺子 `exp_needle.make_needles(n)`**

| 干扰项 | fp16 | `int8` | `int8t64` | `fp8` |
|---:|---|---|---|---|
| 4 | 4/4 | 4/4 | 4/4 | 4/4 |
| 16 | **13/16** | 13/16 | 13/16 | 12/16 |
| 64 | **54/64** | — | 54/64 | — |

- **4 条干扰测不出任何东西**（当年 int4 的"零退化"就是这个原因）；16 条时**基线自己就掉 3 题**。
- **失败形态全是"挑错"**（答成另一条同形事实），"没答出"为 0 ⇒ 要防的是**混淆**，不是遗忘（与 D32 一致）。
- 判据升级：**以后"是否损伤检索"一律在 ≥16 条干扰下判**。

---

## 六·补九 · E4 解包微基准（✅ 2026-09-23 —— **int8 可写核，int4 结案**）

**报告：[reports/kv-unpack-bench.md](reports/kv-unpack-bench.md) · 决策 D40 · 脚本 `src/diagnostics/bench_int8_unpack.py`（不加载模型，随时可重跑）**

| 模式 | 每次读 | 有效带宽 | 相对 232.5 GiB/s 上限 | 同一份 KV 的耗时 vs fp16 |
|---|---:|---:|---:|---:|
| `fp16`（基线） | 0.125 GiB | 230.9 GiB/s | 99.3% | 1.00x |
| **`int8`** | 0.070 GiB | **200.5 GiB/s** | **86.3%** | **0.65x（快 1.54x）** |
| `int4`（打包） | 0.039 GiB | 53.4 GiB/s | 23.0% | **1.35x（更慢）** |

- 判据"≥50% 带宽 ⇒ 有戏"：**int8 86.3% 通过**（5 组 block/warps 配置 85.5–86.3%，稳定）。
- 判据"<25% ⇒ 结案"：**int4 23.0% 触发**，且**比 fp16 还慢** —— 省下的带宽被 nibble 解包算术吃光（**D30 的教训重演**）。
- ⇒ **要写融合核就写 int8 的**（靶子 = D38 的 `int8` + K 按 token 维分组）；int4 只作为**存储格式**保留。D34 的"先别写融合核"由此推进为"可以写了，靶子是 int8"。

---

## 六·补十 · E6 主机内存分层（✅ 2026-09-23 —— **预取写法落地 2.55x；并行上限 5.3%**）

**报告：[reports/kv-tiering.md](reports/kv-tiering.md) · 决策 D41 · 代码 `src/nova/prefetch.py` · 探针 `src/diagnostics/probe_kv_tiering.py`**

| 项 | 结果 |
|---|---|
| 朴素 `read()` + H2D | 1.76 GiB/s |
| **pin + `readinto` + 双缓冲 + `non_blocking`** | **4.49 GiB/s（2.55x）** ✅ 达标（判据 ≥4.5） |
| 显存读 / H2D / 两条 stream 同时 | 4.3 ms / 80.4 ms / **80.5 ms** ⇒ **并行效率 1.00x max** |
| 白赚上限 = PCIe/显存带宽 | 12.2 / 231.1 = **5.3%**（与侧会话一致） |

- **A 段进生产路径**：加载记忆段只有这一种写法（先发 H2D 再读下一段，顺序不能反）。
- **B 段二级优先**：并行成立但只有 5.3%（理想）/ ~20%（显存没打满）的免费额度 ⇒ 排在"把显存侧打满"之后。
- 待实测：接进 `memory.py` 检索路径的端到端延迟。

---

## 六·补十一 · 第六轮 ①：int8 融合注意力核（✅ 2026-09-23 —— **ULP 级一致，16K 单层 7.53x**）

**报告：[reports/kv-int8-fused-attn.md](reports/kv-int8-fused-attn.md) · 决策 D42 · 代码 `src/nova/kvattn.py` ·
测试 `tests/test_kvattn.py`（21 条）· 基准 `src/diagnostics/bench_int8_attn.py` · 真数据复核 `probe_kvattn_real.py`**

靶子由 **D38 + D40** 定死（int8、K 按 token 维分组、每 64 token 一条尺子），**没有重新选型**。

| 项 | 结果 |
|---|---|
| 合成 K/V（10 长度 × 3 种子，覆盖分组/分块边界） | 全部 **≤ 1.00 ULP**，无元素 > 2 ULP |
| 真模型 K/V（1894 token，layer 0/18/35） | **1.00 / 2.00 / 31.00 ULP**；超 2 ULP 的 0/0/**6** 个元素（绝对偏差都 ≤ 3.9e-6） |
| 16K 单层解码（CUDA Graph） | **0.201 ms vs SDPA 1.513 ms = 7.53x**（带宽 156.7 GiB/s = 上限 67.4%） |
| 8192 单层 | 0.081 ms vs 0.761 ms = **9.33x**（193.2 GiB/s = **83.1%** 上限） |

- **精度路径定死**：打分 fp16 张量核 + fp32 累加；PV 把概率拆成 `p_hi + p_lo` 两个 fp16。
  **不许**把 p 直接舍成 fp16（实测 70 ULP），**不用** `ieee` fp32 点积（慢 4.6x）。
- **判据改过两次**（记录在报告第二节与 D42）：① "≥99% 逐位相同"降级为统计量（随元素数单调下降）；
  ② 补 **1e-5 绝对兜底** —— 真数据里有元素是"大数相消"出来的，fp32 归约顺序差异会被放大成几十 ULP。
- **超 2 ULP 的根因已隔离**（7 个实验）：打分点积的 **fp32 归约顺序**差异，不是核写错。
  反量化与 `torch.dequantize_int8` **逐位一致**、张量核确实是 fp32 累加、Kahan 补偿**零改善**。
- ⚠️ **工程警告**：`tl.dot(..., input_precision="ieee")` 在本核里**只在 `num_warps=4` 下正确**，
  warps=8 实测异常（未归因）。默认路径不依赖它。
- ✅ **已接进解码路径**：见下一节（**六·补十二**，D43）。

---

## 六·补十二 · 第六轮 ①.5：int8 流式 cache 接进解码路径（✅ 2026-09-24 —— **4K 整步 3.26x，KV 常驻 0.54x**）

**报告：[reports/kv-int8-streaming-cache.md](reports/kv-int8-streaming-cache.md) · 决策 D43 · 代码 `src/nova/kvattn.py`（`KVInt8Cache`）+ `src/nova/decode.py`（`quant=` 开关）·
测试 `tests/test_kvattn_stream.py`（17 条）+ `tests/test_graph_decode_int8.py`（4 条）·
基准 `src/diagnostics/bench_int8_decode.py` · 前置核查 `probe_kvattn_scalar.py`**

常驻 = **int8 + 一把尺子 + 一个 64 槽 fp16 尾部环**（`[0,Q)` 走 int8 核、`[Q,U)` 走环上 SDPA，
两段 `logsumexp` 合并）。

| 项 | 结果 |
|---|---|
| 与「先还原再算」逐元素一致（合成，L=40…320） | **≤ 4 ULP**（最大 2.44e-4 绝对） |
| 4096 上下文整步图解码（`clocks.sm 2475 MHz`，桶长 8192） | **115.68 → 35.49 ms/token = 3.26x** |
| 2048 / 1024 同上 | 69.94 → 33.53（**2.09x**）/ 46.47 → 33.06（**1.41x**） |
| KV 常驻（485/960/1920 MiB） | **273 / 525 / 1035 MiB（0.539x）** |
| 峰值显存（4096，桶长 8192） | **6.68 GiB**（fp16 同条件 6.59）< D17 的 7GB |
| 贪心 token 与 fp16 路径 | **4/4 相同**（判据 ≥3/4） |
| `pytest tests -q` | **114 passed**（原 93 + 流式 17 + 端到端 4） |

- **关键设计（唯一一次改设计，理由不是性能是正确性）**：把 `used` / `prefix_groups` 放进
  **显存标量**、由核内 `tl.load` 读 —— 形状按桶长固定、数值每步能涨。
  冻结进图的常量**每 64 步就过期，而过期不是变慢、是静默算错**：刚写满的组仍被当 fp16 尾部，
  而环槽已被更新的 token 覆盖 ⇒ 那段历史凭空消失。可行性先单独核查过（`probe_kvattn_scalar.py`）。
- **尾部环掩码的下界 = 前缀长度 `_qlen`**：环里落在 `[0,_qlen)` 的 token 已在前缀里，不掩掉就被**加权两次**。
- **顺手修掉两个坑**：prefill 按组循环量化（≈4600 次小 kernel）→ 每层一次，
  4096 的 prefill **18.2s → 3.65s**；prefill 掩码按头展开（1 GiB）→ `[1,1,n,hist]` 广播，
  峰值 **7.62 → 6.68 GiB**。
- 🧪 **待实测 / 未做**：① **8K 端到端数字** —— 8K 时 fp16 暂存区与 int8 常驻各 1.2 GiB，加模型约 7.0 GiB，
  试跑进入换页；修法已定（prefill 按 **64 的整数倍**分块、暂存区只留当前块）；
  ② **真模型 K/V 的流式一致性**（D42 那套复核应在流式路径上重跑）；
  ③ **S4 记忆注入与 `quant="int8"` 不兼容**（`inject` 直接写 `key_cache`，与 int8+环布局不通用）；
  ④ 跨桶 `grow()` 在 int8 下明确抛 `NotImplementedError`。

---

## 六·补十三 · 第六轮 ②：记忆段接预取（✅ 2026-09-25 —— **2.70–3.37x，2.3 GiB 打满 4.49 GiB/s**）

**报告：[reports/memory-prefetch-load.md](reports/memory-prefetch-load.md) · 决策 D44 ·
代码 `src/nova/memory.py`（`load_prefetched`）+ `src/nova/prefetch.py`（`offset`/`length`/`stream_into`）·
测试 `tests/test_memory_prefetch.py`（11 条）· 基准 `src/diagnostics/bench_memory_load.py` ·
布局核查 `probe_safetensors_layout.py`**

**上一轮卡住的设计问题（现在有答案）**：`SegmentPrefetcher` 搬裸字节，而 **D07** 要求记忆以
safetensors 持久化。两条路里**选 (a)：按数据区偏移搬原始字节**，不选 (b) 另存裸 blob ——
**(b) 等于把同一份记忆存两遍**（真实记账 240 KiB/token，1 万 token = 2.3 GiB）。

走 (a) 前先单独核查了三个前提（已核查）：布局 = `[8B 头长][JSON 头][数据区]`、
张量**连续无夹缝**、整段拷进一块 `uint8` 缓冲后 `view` 能**逐位还原**。

| 文件 | 大小 | `safe_open` | `prefetch` | 倍数 | 带宽 |
|---|---:|---:|---:|---:|---:|
| 合成 1000 token | 234.4 MiB | 162.3 ms | **48.1 ms** | **3.37x** | 4.75 GiB/s |
| 合成 4000 token | 937.5 MiB | 725.6 ms | **239.0 ms** | **3.04x** | 3.83 GiB/s |
| 合成 10000 token | 2343.8 MiB | 1376.9 ms | **510.1 ms** | **2.70x** | **4.49 GiB/s** |
| S4 demo（真实） | 16.4 MiB | 17.0 ms | **5.5 ms** | **3.08x** | 2.90 GiB/s |

- **2.34 GiB 那行 = D41 实测上限（4.49 GiB/s）⇒ 这条路径已打满**；两条路读出的张量**逐位相同**。
- **D09 校验只写一份**（`validate_memory_meta`）：`load()` 与 `load_prefetched()` 共用判据。
- ⚠️ **基准的输入规模必须按真实记账算**：第一版按单通路 36 槽位（144 KiB/token）造，
  数字比真实更好看；真实是双通路 **60 槽位 = 240 KiB/token**。
- ⚠️ `clocks.sm` 在这条基准里**不是主角**（瓶颈在盘读 + PCIe，不在 SM）：开始 210 MHz、
  结束 2505 MHz，吞吐数字仍可比。与算力基准相反，别误读。
- 🧪 **待实测**：整条记忆链路的端到端延迟（加载 → 检索 → 注入 → 出 token）；
  检索那一步本身 ≈1× 基线前向（HANDOFF 第七节）。L0 的 2× 冗余与压缩仍未做。

---

## 七、S4 · 记忆最小实现（✅ 已完成 2026-09-22 —— **8/8 取回，跨进程可复现**）

**报告：[reports/s4-memory-min.md](reports/s4-memory-min.md) · 决策 D31 · 演示 `src/s4_memory_demo.py` · 基准 `src/bench_memory.py`**

```powershell
$env:HF_HOME=(Resolve-Path .).Path+'\.hf-cache'; $env:TMP=(Resolve-Path .).Path+'\.tmp'; $env:TEMP=$env:TMP
$env:HF_HUB_OFFLINE='1'; $env:TRITON_CACHE_DIR=$env:TMP+'\triton-cache'; $env:TORCHINDUCTOR_CACHE_DIR=$env:TMP+'\inductor-cache'

& .\.venv\Scripts\python.exe -m pytest tests -q          # 40 passed（新增 tests/test_memory.py 12 条）
& .\.venv\Scripts\python.exe src\s4_memory_demo.py --phase write --mem .tmp\s4-memory\demo.safetensors
& .\.venv\Scripts\python.exe src\s4_memory_demo.py --phase ask   --mem .tmp\s4-memory\demo.safetensors
& .\.venv\Scripts\python.exe src\bench_memory.py --reps 7 --warmup 2
```

**验收标准达成（已核查）：** 第 1 轮写入 6 条事实 → 第 1 轮从可见历史里去掉（压缩进记忆）→ 20 轮无关对话（608 token）→ 第 22 轮 8 个问题 **8/8 全对**；不注入 **0/8**（反问 / 编造）、故意注入另一条 **0/8**（原答案不再出现）；**write / ask 是两个独立进程**，只通过 `.safetensors` 传递 → 8/8。峰值显存 **5.17 GiB**（D17 内）。

> ⚠️ **不要误读这条（D32 已核查）：** `不注入 = 0/8` 是"第 1 轮被**移出上下文**"的因果对照，**不是**"原版模型会忘"。
> 实测把第 1 轮**留在**上下文里、不注入任何记忆：**20 轮 683 token → 8/8，60 轮 1915 token → 8/8，120 轮 3785 token → 8/8**（该模型上下文上限 **262144**）。
> **所以"20 轮就忘了"这个说法作废** —— 20 轮这个尺度上记忆**没有收益**。记忆真正不可替代的地方是：**跨会话持久**（上下文在关掉程序时清零，双进程演示才是它对应的场景）、**突破显存**（7GB 预算下模型占 4.83 GiB，按 240 KiB/token 双通路，KV cache 约 **9000 token** 到顶）、以及作为里程碑 2/3 巩固 / 遗忘机制的地基。
> 复现：`& .\.venv\Scripts\python.exe src\diagnostics\exp_recall_baseline.py --turns 20 60 120`

**机制：L0「精确 KV」层，不是 docs/03 的 `[128, 2560]` 记忆令牌。** 后者是**要训练**的写入器 / 读取器，属里程碑 2（D31 第 1 条）。S4 的写入 = 抓区间的 K（RoPE 前）/ V；寻址 = 模型**自己的** `Q·K`；读取 = 按新位置重新旋转后写进 KV cache。**零新增参数、零训练**。

**新会话必读的四条（都是实测逼出来的）：**

1. **记忆插在"当前轮之前"（`place="turn"`），不是最前面。** 插最前面在 20 轮历史下寻址退化到 1/3，**且生成质量崩**（复读"今天多云转晴"）—— RoPE 长距离把 `Q·K` 抹平。**这条推翻了 docs/03 的原始写法。**
2. **寻址必须按注入后的真实位置旋转 Q/K 再算 `Q·K`，并用 softmax 质量。** pre-RoPE 裸余弦对 6 条候选**全部 > 0.8**，几乎不区分内容。
3. **查询取"问题那句话的末尾 4 个 token"。** 取 prompt 最后 4 个拿到的是 `<|im_start|>assistant\n`（**没有内容**）→ 退化；整句取平均 8/8 掉 7/8。
4. **检索逻辑只写一份**（`MemorySession.rank()`），`prefill` 与测试都走它。第一版测试自己手搓打分、忘了截末尾 4 token，命中率立刻从 8/8 掉 7/8。

**开销（速度数字带 `clocks.sm`）：** 检索 ≈ **1x 一次基线前向**（与时钟无关的比值 0.94–0.98x，因为取 Q 要跑一次完整无 cache 前向）；打分 40–90 ms；**注入 ≈ 0**（三次独立测量 −41 / −40 / −12 ms）。记忆体积 **240 KiB/token**。
⚠️ **连测 7 轮会把笔记本 GPU 从 2160 MHz 压到 ~870 MHz（94 W → 35 W），同一条件耗时翻倍** —— 基准已内置预热与逐轮 `clocks.sm` 采样。

**已知边界：** 无损不压缩；键未训练（区分度是实测，不是设计保证）；**LoRA / 微调会让 K/V 空间漂移，匹配质量衰减待实测**（里程碑 2 必测）；通路 0/1 各存一份（2× 冗余）；检索不能跨轮复用。

**本阶段不做：** 遗忘 / 巩固 / 多时间尺度（里程碑 3）。

---

## 八、待决策（不阻塞开工）

| 事项 | 何时决定 | 说明 |
|------|:---:|------|
| ~~**速度路径 ①/②**~~ | ✅ **已定（D30）** | ①=自写 NF4 GEMV **已证伪并结案**（比 bnb 慢 1.31~2.75x）；②=量化 lm_head **已落地**（−2.0 ms/token）。**③/④ 融合注意力已由 D42/D43 结案**（int8 融合核 + 流式 cache） |
| ~~**D19 是否换基座**~~ | ✅ **已定（D45，2026-09-25）** | **不换基座**：机器可判部分全过；Agent 通读 6 条后判定 1/3 有明确角色越界（rp-03 的 4bit/8bit 两档都写了买家的对白/动作），未触发 ≥2/3 重估线。角色边界与 AI 味记入 S5 蒸馏目标，见 [reports/d19-base-model-and-s5.md](reports/d19-base-model-and-s5.md) |
| 双通路代码怎么起步：改 transformers 的 `modeling_qwen3_vl.py`，还是自己写一份 `nn.Module` | **S3 开始前** | 改动量大、要跟上游版本，但省掉权重映射；自写更干净但要自己写映射（见 [docs/16-model-anatomy.md](docs/16-model-anatomy.md) 第二节） |
| 部署格式（PyTorch / 自定义引擎 / GGUF） | 里程碑 2 之后 | 自定义架构大概率不能用 GGUF |
| ~~**训练平台（4060 / Kaggle / 云）**~~ | ✅ **已定（D46，2026-09-25）** | **分阶段**：本地 4060 先做 10 步训练 spike + 500-1000 条学生侧管线；教师数据先用 API 教师生成（27B 4-bit 约 15-16GB，4060 跑不了）；正式训练再上 Kaggle T4 16GB 或云 24GB。D17 只锁推理，不锁训练 |

---

## 九、未验证事实清单（写代码前先确认；2026-09-23 更新状态）

1. ✅ ~~`transformers` 是否已支持 `qwen3_vl` 架构~~ —— **已核查：支持**（transformers 5.17.0，`qwen3_vl` 在 `CONFIG_MAPPING` 与 `MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES` 中，无需 `trust_remote_code`）。见 [reports/s0-environment.md](reports/s0-environment.md) 第三节
2. ✅ ~~`bitsandbytes` 在 Windows + py3.12 是否可用~~ —— **已核查：可用**（S2 的 4-bit 基线就是它；实测确实在跑 CUDA，见 **D27**）
3. ✅ ~~Qwen3-VL-4B 在 4060 上的真实速度~~ —— **已实测**：4-bit **10.64 tok/s**（[reports/baseline-qwen3vl4b.md](reports/baseline-qwen3vl4b.md)）
4. ✅ ~~Hugging Face 是否可直连~~ —— **已核查：需镜像**（`$env:HF_ENDPOINT='https://hf-mirror.com'`）
5. ✅ ~~中英 token 效率比值（S1）~~ —— **已实测 1.02x**（[reports/tokenizer-report.md](reports/tokenizer-report.md)）
6. ✅ ~~D 盘 32GB 是否够用~~ —— **作废**：`D:` 是符号链接，项目实体在 H 盘（见第一节）
7. Qwen3-VL-4B 的视觉塔参数量与显存占用（影响双通路预算）—— **待实测**（S3 / S4 都只跑文本通路）
8. ✅ ~~transformers 里 `qwen3_vl` 的实现是否适合直接改造成双通路~~ —— **已核查：走自写精简前向**（S3 已完成，[reports/s3-dual-path-skeleton.md](reports/s3-dual-path-skeleton.md)）

---

## 十、文件地图

| 路径 | 内容 |
|------|------|
| `AGENTS.md` | 规则、硬约束、环境事实、禁区、提交规范 |
| `HANDOFF.md` | 本文件：执行顺序与交接 |
| `README.md` | 项目总览与文档索引 |
| `docs/01` ~ `docs/16` | 设计文档（15 愿景 / 02 架构 / 03 记忆 / 11 路线图 / 13 决策 / 15 语言 / 16 模型解剖） |
| `src/` | 代码（S0-S4 全部完成；`nova/` 是双通路骨架 + 图解码（**分桶**）+ **滑动窗口 `WindowedKVCache`** + L0 记忆 + KV 量化 `kvquant.py` + **int8 融合核与流式 cache `kvattn.py`** + 预取 `prefetch.py`，`chat.py` 交互 CLI，`diagnostics/` 是速度归因 + 记忆诊断 + KV 量化诊断 + 分桶/重捕诊断 + 路由/滑窗实验 + **`bench_int8_attn.py` / `probe_kvattn_real.py` / `bench_int8_decode.py` / `probe_kvattn_scalar.py`**） |
| `tests/` | 单元测试（**125 passed**：`test_nova_skeleton.py` 9 条 + `test_graph_decode.py` 4 条 + `test_nf4_linear.py` 11 条 + `test_lm_head4.py` 5 条 + `test_memory.py` 12 条 + `test_kvquant.py` 19 条 + `test_decode_mask_bucket.py` 6 条 + `test_swa.py` 6 条 + `test_kvattn.py` 21 条 + `test_kvattn_stream.py` 17 条 + `test_graph_decode_int8.py` 4 条 + **`test_memory_prefetch.py` 11 条**） |
| `reports/` | 每步的产物与验收证据（`s0-environment` / `tokenizer-report` / `baseline-qwen3vl4b` / `s2-speed-diagnosis` / `s3-dual-path-skeleton` / `s3-graph-decode` / `speed-path1-nf4-gemv` / `s4-memory-min` / `long-context-attention` / `kv-int4` / `decode-mask-bucket` / `memory-routing` / `swa-window` / `kv-quant-8bit` / `interference-scan` / `kv-unpack-bench` / `kv-tiering` / `kv-int8-fused-attn` / `kv-int8-streaming-cache` / `memory-prefetch-load` / **`d19-base-model-and-s5`**） |
| `data/` | 评测集、训练数据（待建，**放 H 盘更大的话用软链接**） |
| `models/` | 本地权重（建议只放软链接，实体在 `H:\hf-cache`） |

---

> **进度（2026-09-21 本次会话）：** 第 1、2 条 ✅ **已完成** —— S0 通过、S1 报告落盘并已回写 [docs/15-language-plan.md](docs/15-language-plan.md) 第 2.5 节与 [docs/13-decisions.md](docs/13-decisions.md) D25。第 3 条（S2 基线）**未开始**，是下一步。

---

> **进度（2026-09-22 会话）：** S0 / S1 / S2 全部完成并落盘。**S2 的速度归因被推翻并重做**：原 D26 判定"bnb 4-bit kernel 是瓶颈（疑似回退 CPU）"，实测证明 **bnb 确实在跑 CUDA**，真凶是 **CPU 算子派发**（`CPU enqueue-only 76.92 ms/step` ≈ `wall 77.02 ms/step`，GPU 忙 ≈ 0.10 ms，约 8000 次 kernel 启动/token）。同时实测排除了 torchao、transformers 官方编译入口、`torch.compile`（default / reduce-overhead）四条路。完整证据见 [reports/s2-speed-diagnosis.md](reports/s2-speed-diagnosis.md) **第八节**与 **D27**。
>
> **意外收获（对 S3 直接有用）：** 自写的逐层精简前向与 HF 官方前向**数值完全一致**（`max|diff| = 0.0000`）→ **S3 的"自写 `nn.Module`"路线已验证可行**。
>
> **下一步：** ~~S3 · 双通路骨架~~ → ✅ **已完成**，见下方。

---

> **进度（2026-09-22 会话 · 第二轮）：S3 双通路骨架 ✅ 完成。**
>
> 按用户选定的**路径 ①（自写精简前向）**推进 —— 自写前向同时是双通路骨架的载体和速度路径的地基，一份工作两处收益。
>
> | 验收项 | 结果 |
> |------|------|
> | `pytest tests -q` | ✅ **8 passed** |
> | **门控关闭 ≈ 基线** | ✅ **逐位一致**（`max|diff| = 0.000e+00`，prefill + 8 步 decode 全覆盖） |
> | 交叉注意力隔离 | ✅ 关闭时扰动通路 1 → 通路 0 逐位不变；打开时必须改变 |
> | 生成 20 token | ✅ 不崩 |
> | 显存（D17 < 7GB） | ✅ **4.57 GiB** |
> | 路径 ① 首个收益 | ✅ Triton 融合 RMSNorm：同 36 层 **13.34 → 16.05 tok/s（+20.3%）**；算子数 **8275 → 6529 / token（-21.1%）** |
>
> 代码 `src/nova/`，测试 `tests/test_nova_skeleton.py`，基准 `src/bench_nova.py`，报告 [reports/s3-dual-path-skeleton.md](reports/s3-dual-path-skeleton.md)，决策 **D28**。
>
> **下一步：S4 · 记忆最小实现**（速度路径 ① 并行，不互相阻塞）。速度侧下一步按收益排序：**自写 Triton NF4 dequant+GEMV 替掉 bnb**（`bitsandbytes::gemm_4bit` 单项占 Nova 单通路耗时的 **47%**）→ 融合 RoPE → 去掉冗余 `_to_copy`/`view`/`as_strided` → 融合注意力。

> **进度（2026-09-22 会话 · 第三轮）：速度路径 ①（二）✅ CUDA Graph 解码打通。**
>
> **先做的测量（已核查）：** `src/diagnostics/microbench_op_cpu.py` 实测本机**单次 kernel 启动约 13.5us CPU** ——
> 连 `x * 2.0` 都要 15.96us，且**严格线性**（64 个 mul = 887us）。Nova 每 token ~6500 次算子 × ~9.6us ≈ 62ms。
> **不是"算得慢"，是"发不动"。**
>
> 于是把**整步解码**（embed → 36/60 层 → lm_head → argmax → 写回输入 → pos+1）全部捕获成一张 CUDA Graph：
>
> | 配置 | 层数 | tok/s | ms/token | 峰值显存 |
> |------|:---:|:---:|:---:|:---:|
> | HF 基线 | 36 | 13.24 | 75.5 | 2.73 GiB |
> | Nova 单通路 eager | 36 | 15.87 | 63.0 | 3.04 GiB |
> | **Nova 单通路 + CUDA Graph** | 36 | **61.84** | **16.2** | 3.09 GiB |
> | Nova 双通路 eager | 60 | 9.10 | 109.9 | 4.57 GiB |
> | **Nova 双通路 + CUDA Graph** | 60 | **40.26** | **24.8** | 4.64 GiB |
>
> - `pytest tests -q` → ✅ **12 passed**；**单通路 24/24、双通路 24/24 个 token 与 eager 完全相同**
> - **路线图的 60+ tok/s 目标，单通路已达成（61.84）**；双通路 40.26 的缺口在 bnb 的 4-bit 路径
> - 代码 `src/nova/cache.py` + `src/nova/decode.py`，基准 `src/bench_graph.py`，报告 [reports/s3-graph-decode.md](reports/s3-graph-decode.md)，决策 **D29**
>
> **新会话必读的两个坑：**
> 1. **replay 必须在 `torch.inference_mode()` 内** —— 图内对输入缓冲做了原地写入，否则报 `Inplace update to inference tensor`。
> 2. **`prefill()` 后输入缓冲要填"第一个生成 token"，不是最后一个 prompt token** —— 填错会让图的第一步把最后一个 prompt token **再算一遍**。单通路"看着 16/16 一致"是巧合，双通路才暴露成 17/24。已固化成测试。
>
> **剩余开销分解（局部图测量，单通路 17.0ms）：** 36 层 **12.90ms（75.9%）** / lm_head **3.12ms（18.3%，已打满带宽）** / 其它 1.0ms。
> 36 层的 4-bit 权重下界是 5.3ms，实测 12.90ms → **2.4x 缺口**，原因是 **bnb 在 M=1 时没走 packed 4-bit GEMV**（dequant 到 fp16 workspace + cublas）。
>
> **下一步：** ① **自写 Triton NF4 dequant+GEMV 替掉 bnb**（最大收益）→ ② 量化 lm_head → ③ 融合 RoPE / 去冗余拷贝 → ④ 融合注意力。
> S4（记忆最小实现）与此并行，不互相阻塞。

> **进度（2026-09-22 会话 · 第四轮）：速度路径 ① ✅ 结案 —— 方向证伪，但顺手捡到 lm_head 的 2ms。**
>
> **① 自写 Triton NF4 GEMV 打不过 bnb，不再投入**（完整证据 [reports/speed-path1-nf4-gemv.md](reports/speed-path1-nf4-gemv.md)，决策 **D30**）：
>
> | 证据 | 数字 |
> |------|------|
> | 7 个投影形状 | 自写 kernel 比 bnb **慢 1.31x ~ 2.75x**，**无一胜出** |
> | 距 DRAM 下界（8.20 ms） | bnb **1.19x**（9.79 ms）vs 自写 **1.99x**（16.28 ms） |
> | 36 组 launch 参数 | `block_n × num_warps × num_stages` **没有一个**快过 bnb |
> | 更激进结构 | `tl.dot`/MMA 848us vs bnb 234us；`tl.gather` **编译失败**；全宽 BLOCK_N 568us；fp16 码本 394us |
> | 端到端（36 层图解码） | `--quant nf4` **28.8 ms/token** vs `--quant bnb` **16.0 ms/token** |
>
> **② 量化 lm_head —— 落地，白赚 2ms：** `loader.enable_lm_head_4bit()`（**现在是默认配置**）
>
> | 配置 | 图解码 ms/token | tok/s | 峰值显存 |
> |------|:---:|:---:|:---:|
> | 单通路 · fp16 lm_head | 16.0 | 62.35 | 3.09 GiB |
> | **单通路 · 4-bit lm_head** | **14.0** | **71.34** | 3.28 GiB |
> | 双通路 · fp16 lm_head | 24.8 | 40.38 | 4.65 GiB |
> | **双通路 · 4-bit lm_head** | **22.7** | **43.99** | 4.83 GiB |
>
> 代价 **+0.187 GiB**（fp16 `embed_tokens.weight` **必须保留** —— 它同时是输入 embedding 的表）；贪心解码 **24/24、32/32 个 token 与 fp16 一致**；`pytest tests -q` → **28 passed**。
>
> **新会话必读的两条：**
> 1. **微基准证明不了端到端收益** —— eager 下 bnb 16.32 vs nf4 16.56 tok/s 几乎一样（甚至 nf4 略快），**图解码**（纯 GPU 时间）才暴露 **1.79x** 的真实差距。
> 2. **「已打满带宽」不等于「没得优化」** —— lm_head 的 3.11ms 确实打满了 250 GB/s（**访存效率**到顶），但**降位宽把要搬的数据砍到 1/4**。上一轮"S3 报告说 lm_head 已打满带宽、没得优化"的结论**已更正**。
>
> **剩余空间：** 单通路 36 层 bnb **9.79 ms** vs DRAM 下界 **8.20 ms**，**只剩 1.19x**。
>
> **下一步：** **S4 · 记忆最小实现**已在 2026-09-22 完成（见第七节）；速度侧 **③ 融合 RoPE / 去冗余拷贝 → ④ 融合注意力**。

---

## 十一、第一天的完成标准（历史记录 · 2026-09-21）

1. ✅ S0 跑通：`torch.cuda.is_available()` 为 True
2. ✅ S1 报告落盘，并把 [docs/15-language-plan.md](docs/15-language-plan.md) 第 2.5 节的"待实测"替换为实测数字
3. ✅ 时间够就做 S2：基线数字落盘

**这三条完成 = 本次会话合格。** 不要越过 S3 去碰训练数据。

---

> **进度（2026-09-23 会话 · 第六轮 ①）：int8 融合注意力核 ✅ 落地。**
>
> 靶子没动（D38 的 int8 + K 按 token 维分组），按 D40 的结论直接写核。结构：**按 KV 头切**
> （GQA 不重复读）+ 分块在线 softmax + split-K 合并核；打分走 fp16 张量核，PV 把概率拆成
> `p_hi + p_lo` 两个 fp16。
>
> | 验收项 | 结果 |
> |------|------|
> | 与「先还原再算」的偏差 | ✅ 合成 30/30 组 ≤ **1.00 ULP**；真模型 K/V 三层全部通过（≤2 ULP 或 ≤1e-5 绝对） |
> | 16K 单层解码（CUDA Graph） | ✅ **0.201 ms vs 1.513 ms = 7.53x**（带宽 = 上限 67.4%） |
> | 8192 单层 | ✅ 0.081 ms vs 0.761 ms = **9.33x**（83.1% 上限） |
> | `pytest tests -q` | ✅ **93 passed** |
>
> **判据改过两次**（报告第二节 + D42）：① "≥99% 逐位相同"降级为统计量；② 补 1e-5 绝对兜底。
> **超 2 ULP 的根因**：打分点积的 fp32 归约顺序差异（7 个隔离实验排除其它可能）。
>
> **下一步：** 把核接进解码路径 —— 需要 **int8 流式 cache**（当前组的尺子要等 64 token 写满才定，
> KIVI 式"已量化段 + fp16 residual 窗口"）与 CUDA Graph 的形状恒定。**现在还没真省显存，省的是带宽。**

---

> **进度（2026-09-25 会话 · D19 收口）：** Agent 通读 6 条英文 RP 输出，按 D19 判据判定 **不换基座**（**D45**）。
> 6/6 英文流畅、第三人称过去时、无中文/拒答/复读循环；**rp-03（4bit+8bit）越界写买家对白/动作**，
> 是唯一明确不可用项，未触发 ≥2/3 重估线。**S5 蒸馏新增两个目标**：角色边界、反 AI 味模板。
> **下一步：写本地 4060 的 10 步训练 spike 验收清单与代码**（D46；训练平台已定：本地先跑通，正式训练再上 Kaggle/云）。

---

> **进度（2026-09-25 会话 · 训练平台 D46）：** 用户确认按阶段执行：**本地 4060 先跑 10 步训练 spike
> → 500-1000 条学生侧管线 → Kaggle/云正式训练**。教师数据先用 API 教师生成（D24 v4 七层），
> 因为 27B 4-bit 教师约 15-16GB，4060 跑不了。**下一步：写 10 步 spike 的验收清单与代码。**

---

> **进度（2026-09-26 会话 · S5 API 教师 D47）：** `http://<private-relay-host>` 的 OpenAI 兼容端点
> + `gemini-3.1-flash-lite` smoke test 通过：5/5 `finish_reason=stop`，总 token 1537，无中文，
> 非 ASCII 只有 `’` / `—`。**rp-03 的角色越界被新 system prompt 修掉**（只写 Elara，不代写买家）。
> 产物：`src/s5_gen_samples.py` + `data/s5-samples/gemini-3.1-flash-lite.jsonl`（gitignored）。
> ⚠️ 网关 HTTPS 证书域名不匹配，当前走 HTTP；key 只在可信网络使用，不要提交。
> **下一步：用这 5 条样本跑本地 4060 的 10 步训练 spike。**

---

> **进度（2026-09-26 会话 · S5 本地训练 D48）：** 10 步 spike 通过（2 warmup + 10 measured）。
> **4-bit bnb 基座反向可用，基座梯度 0**；只训 `cross_blocks` 330,362,892 参数，
> `cross_mode="predictive"` + 梯度检查点 + `PagedAdam8bit`。loss 1.9595 → 0.7702；
> step 中位 **0.889 s**，`clocks.sm` **2280-2475 MHz**；峰值 allocated **5.45 GiB** /
> reserved **7.07 GiB**。checkpoint `.tmp/s5-train-spike/cross_blocks.pt`；
> 报告 [reports/s5-train-spike.md](reports/s5-train-spike.md)；`pytest tests -q` → **126 passed**。
> **下一步：S5 500-1000 条数据管线**（API 教师生成 + 清洗 + 训练入口 + 评估回路）。

---

> **进度（2026-09-26 会话 · S5 50 条数据管线 D49）：** 50/50 生成成功（`finish=stop`，总 token 17,197），
> 清洗 **50/50 通过**（30 RP + 10 状态 + 10 工具；仅 1 条模板句警告、1 条 AI 免责声明警告）。
> 50 条全部能 tokenize；RP 2 步 + 最坏工具样本 636 token 1 步均跑通，
> 工具样本峰值 **6.29 GiB allocated / 6.49 GiB reserved**（`clocks.sm 2490 MHz`）。
> 已知问题：工具参数语义未校验（`s5b-tool-02` 日期自造）。
> 报告 [reports/s5-batch50.md](reports/s5-batch50.md)。
> **下一步：S5 500-1000 条数据管线**（D24 教师路由 + 工具参数级校验 + 更强反模板清洗 + 评估回路）。

---

> **进度（2026-10-10 会话 · S5 Claude 200 条蒸馏 D50）：** 用户 Claude 订阅即将到期，
> 改为**优先抢采只有 Claude 能干的部分**。**换 key2 分组（`H:\Nova\.secrets\<local-secret-key>`）后
> `reasoning_content` 有内容了** —— key1 那组**永远是空字符串**（非流式、流式都试过），
> key1 的 Claude 会话中途全部 503；key2 的 `claude-opus-4-8` 3/3 稳定。
> 只用一个教师 **`claude-opus-4-6-thinking`**，生成 **200 条** = RP 160（20 场景 × 8 变体，
> 前 10 场景沿用 50 条批次原话以便对比）+ **记忆读写 40**（10 种子 × 2 问法 × 2 温度，
> D24 `docs/08-data.md:436` 里 Claude 的第一顺位）。**200/200 `stop`、200/200 清洗通过**，
> 105,469 token，1530 s（3 并发，0 失败）。思考段 **200/200 单独落 sidecar**
> （`batch200-claude-reasoning.jsonl`），**不进 `messages`** —— 采了但不会误训。
> **「high effort」没生效**（已核查负结果）：`reasoning_effort` / `budget_tokens` 三档
> `reasoning_len` 分别 250/233/242，差 <7% 在噪声内；`-high`/`-max` 独立 id 全部 `model_not_found`。
> **首轮清洗 84.5%，逐条读原文后确认 31 条全是判据假阳性，没有一条要重跑**（`one-eighty` vs
> `one eighty`、`twenty-four hundred` vs `two thousand four hundred`、所有格被当成角色越界、
> `"I can't—"` 被打断的台词被当成拒答、22 词的动作用回答被当成太短）→ 修完 **100%**。
> **模板句：Claude 密度约是 Gemini 一半（每 100 条 36.9 vs 73.3），但换了自己的套话**
> （`jaw tightened` 3.3→23.1、`knuckles white` 26.7→2.5）→ 反模板必须按教师分调。
> **训练入口已实跑**：前 3 步 loss 2.6849→2.2902，step 中位 **1.03 s**，`clocks.sm 2475 MHz`，
> 峰值 5.70 GiB / reserved 5.88 GiB；**最坏样本 seq 502 也能训**（峰值 5.88 GiB < D17 的 7 GB）。
> **踩坑记进 AGENTS.md 规矩 4**：首次跑出 56.7 s/步，是我同时开了两个 `pytest` 在抢 GPU；
> GPU 空载重跑是 **1.66 s**，**差 50 倍，而两次 `clocks.sm` 都是 2475-2490 MHz，频率上看不出来** ——
> 计时前必须查 `nvidia-smi` 的 `utilization.gpu` 与 `--query-compute-apps`。
> 报告 [reports/s5-claude-batch200.md](reports/s5-claude-batch200.md)（D50）；`pytest tests -q` → **126 passed**。
> **下一步：** ①补长历史样本（`mem` 的 6 轮 → 20-40 轮才够测长线记忆）②A/B 对照量蒸馏鸿沟
> （D24 `docs/08-data.md:699`）③反模板阈值按教师分调 ④`mem` 真判据换成 LLM 裁判
> ⑤问网关 `high effort` 的真实开关。

---

> **进度（2026-10-11 本次会话）：** S5 数据管线**第二轮**收口（**D51**）。
> 本轮聚焦 Claude 的记忆读写与工具调用，不再增加 RP 样本。
> **60/60 生成成功、59/60 清洗通过（98.3%）**：工具 **20/20**、记忆读写 **39/40**。
> 34,978 token（583/条），71 s，0 失败；mem 历史 **6 轮 → 14 轮**，问法 **2 → 4**，温度 **2 → 1**。
> **三条负结果（本轮真正值钱的东西）：**
> ① **Claude 在工具调用上默认带助手腔** —— 首跑 10/20 带开场白（`I'll check the weather right away!`），
> 正是 D24 `:595` 点名的"**最毁 RP 的失败模式**"；`Do not add any other text` **拦不住**，
> 必须**把具体短语列出来**（`I will / I'll / Let me / Sure / Happy to`）→ 改完 **20/20 干净**，词数上限 102→50。
> ② **mem 的第二个温度买不到多样性** —— 20 组温度配对里 **4 组逐字相同**；改成单温度 × 4 问法后
> **`duplicate` 4 → 0**。
> ③ **问法不能是"考问"** —— `promise` 种子首跑 **4/4 全漏**，原因是种子自己写坏了（自相矛盾 /
> 答案写在题面里 / 问用户刚说过的事）。改成自然触发后 **4/4 漏 → 0 漏**，全批 `mem_answer_missing` **8 → 3**。
> **判据第三次同类修正**：模型答 `"Six. He wrote eight. You corrected it."`（先给对答案再引错值否定掉）
> 被旧判据判成幻觉 → 新规则 **答对了只算软警告（`mem_stale_value_mentioned`），答错了 + 命中才硬失败**。
> 报告 [reports/s5-claude-round2.md](reports/s5-claude-round2.md)（D51）；`pytest tests -q` → **126 passed**。
> **下一步：** ①**放大** —— mem 种子 10→50（× 4 问法 = 200 条）、工具题面 20→200
> ②改掉 8 个"纯考问"问法 ③参数级工具判据（数字类型 / 必填项）④`Elara` vs `She` 指代一致性
> ⑤"回避"判据（现在抓不到）⑥`mem` 真判据换 LLM 裁判。

---

> ## ⚠️ 2026-10-11 第二轮会话：**第三轮未完成**（**不是收口状态**）
>
> **已完成并提交：** D51 收口（`fc51841`）+ AGENTS 补丁（`729dc45`），已推 `origin/main`。
>
> **第三轮做到哪了（未完成）：**
> - ✅ `src/s5_mem_seeds3.py` —— **模板化长历史**：10 个模板 × 4 槽位变体 = **40 种子 × 4 问法 = 160 条**，
>   只手写 10 段历史骨架（不手写 40 段）。`--round 3` 已接进 `src/s5_gen_claude.py`。
> - ⚠️ **数据只跑了 17/160**（`data/s5-samples/batch3-claude-raw.jsonl`，gitignored）。
>   **可续跑**：生成器按 id 跳过已完成的，直接 `--round 3 --category mem` 就接着跑。
>   这 17 条清洗 **17/17 通过**，中位 26 词（比前两版长）。
> - ❌ **工具题面没扩成**：负责的 subagent 挂在 `API Error: 400 当前模型不支持该协议：anthropic`，
>   `src/s5_tool_cases.py` **不存在**。`build_specs_v3()` 里有 `try/except` 兜底，
>   缺模块时自动退回第二轮那 20 条，**不会报错**。
>
> **这一轮挖出来的四条（已核查，都值得留着）：**
> 1. **训练入口只训最后一条 assistant。** `s5_train_spike.encode_sft` 用 `messages[:-1]` 做前缀，
>    实测一个 420-token 的 14 轮样本**只有 18 个 label**，13 轮历史全是 `-100`。
>    `s5_train_spike.py:57` 的注释写"只训 assistant 段"，**是错的**，应改成"只训最后一条"。
>    → 推论：**历史轮是纯上下文，模板化不污染训练信号**，这是模板方案成立的前提。
> 2. **判据第三次同类翻车**：模型答 `"The black one"` 而判据写 `"black coat"`、
>    答 `"White cloth"` 而判据写 `"a white cloth"`。修完硬通过 **96.9%**，
>    `mem_answer_missing` **40 → 23**，`mem_hallucinated` **0**。
> 3. **子串匹配没有词边界 → 空转判据。** 判据 `"no"` 会命中 `north` / `now` / `nothing`；
>    `"key"` / `"alone"` 出现在题面里就**永远通过**。已加 `s5_clean_batch.criterion_hit`
>    （≤4 字符的单词走词边界），并在 `s5_mem_seeds3.py` 的自检里查"答案泄漏进题面"。
> 4. **负结果：system prompt 约束加过头会反噬。** 模型在"该开口提醒"的场景保持沉默
>    （`She looked at him and said nothing, but the look said plenty.`），
>    加一句 `let it change what she says or does` 修好了；但**再加**一句
>    "她不多解释、直接行动"就过了 —— 回答中位词数 **15 → 8**、`duplicate` **5 → 10**、
>    通过率 **96.9% → 93.8%**。已删。**约束越紧，它越只肯说一个字。**
>
> **恢复时从哪继续：** 第三轮已经跑完，见下面的完成记录。
>
> **第三轮已完成（2026-10-18）：**
> - `batch3-claude-raw.jsonl` 共 374 条（mem 160 + tool 214），全部 `finish_reason=stop`。
> - 清洗报告 `reports/s5-claude-batch3-cleaning.json`：**374/374 硬通过（100%）**。
> - D52 已追加到 `docs/13-decisions.md`；完整报告为 `reports/s5-claude-round3.md`。
> - 新增 `src/s5_tool_cases.py`、`tests/test_s5_cleaning.py`；参数结构判据和 NO-CALL prompt 已落盘。
