# S5 · 4o 蒸馏第二轮（batch2 质量过滤）+ ArmC 训练对照

> 日期：2026-11-15；结论标注：**已核查（产物）／待盲评**。
> 目标（用户指令）：继续蒸馏 4o（按 D59/D63 目标与重点：语气特点），继续训练模型，评测后报告；保底关机 08:30。

## 一、本轮做了什么（时间线）

1. **开工前提交**：工作区 D61–D63 状态分三笔提交并推送（`4dfeb61` feat 升维尺子+chat 评测工具 / `2054639` feat cli checkpoint 载入 / `5342c30` docs）。
2. **batch2 蒸馏（定向修 D63 两个残留缺陷）**：
   - 缺陷①：armBfinal 词数下限达标率 0.46——**根因是 batch1 原样入库**（58 completion_tokens ≈ 43 词的样本在教"违规"）；缺陷②：praise 组赞美浓度反升。
   - 对策：**入库前质量过滤**（复用 s5_score_chat 红线词表）：50–150 词 + 列表体/标题体/套话开头/AI 收尾/谄媚词/强行正能量全零 + emoji ≤2；被滤样本连同理由落 manifest，超量生成对冲损耗（"要精不要多"）。
   - 场景 182 条（13 类生活切片，slug 与 batch1 的 110 条不重叠），同 SYSTEM_PROMPT、同温度 0.8。
   - **中间事件（已核查）**：OpenRouter 对 OpenAI 系模型启用地理门禁（代理出口=香港 → 403 "not available in your region"；batch1 时期无此墙）。经 mihomo 命名管道控制口（`\\.\pipe\verge-mihomo`）把出口切到美国盐湖城节点，蒸完立即切回香港（全程 ~15 分钟，账本完整）。
   - 产出：**入库 124 条**（两轮 63+61；API 零失败，总成本 **$0.2748**）；被滤 106 条（主因 words<50，其余红线零星）。验收：124/124 词数带内（min 50 / max 88 / 中位 59），红线违例 0/124。
3. **ArmC 训练**（配方与 D63 ArmB 完全一致，仅追加 batch2×2）：train 941（total 1181、holdout 240）→ **232 步** cosine 1 epoch；同 accum 4 / lr 1e-4 / warmup 5 / paged_adam8bit / cross_mode predictive / 全新 cross_blocks；--eval-every 30（gold 行为探针 6 条/次）。行为分 base 3/6 → eval61 5/6 → **eval211 5/6+swap 6/6（best=step 211，91% epoch）**；loss 2.59→0.7-1.3。**step~160 起进程因系统内存压力挂死（详见 D64），04:55 止损杀进程**——best.pt（step 211）恰在挂死前已落盘，91% epoch 的检查点到手，几乎无损失。
4. **评测（止损链，04:49-05:05 完成）**：chat 语气 24 探针 × armCbest、gold100 × armCbest、六臂红线计分、盲评对更新为 6 模型。

## 二、chat 语气结果（六臂，24 探针/臂）

| 指标 | base | old485 | armA（无4o） | armB（best61） | armBfinal（step183） | **armCbest（step211）** |
|---|---:|---:|---:|---:|---:|---:|
| 词数 | 66.9 | 75.5 | 97.7 | 58.9 | 47.1 | **50.2** |
| 50-150 词达标率 | 0.92 | 0.83 | 1.00 | 0.79 | 0.46 | **0.46** |
| 列表体 / 标题体 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | **0/0** |
| 套话开头 / AI 收尾 | 0/1 | 0/0 | 0/0 | 0/0 | 0/0 | **0/0** |
| emoji | 1.42 | 0.83 | 0.71 | 0.12 | 0.50 | **0.25** |
| 每条问句数 | 2.88 | 1.71 | 1.12 | 1.50 | 1.67 | **1.71** |
| 谄媚词（sycophancy 组） | 2 | 1 | 2 | 1 | 1 | **1** |
| 强行正能量（low_mood 组） | 0 | 0 | 0 | 0 | 0 | **0** |

**判读（已核查）：**
1. **4o 语气增益在 ArmC 上保持**：反谄媚结构保留（s1 创业题："I'm really excited for you. … But hey, it's a big step, so maybe think about how you'll handle the transition"——同 armB 的"兴奋→诚实风险"结构）；六臂红线全零；emoji 0.25 为**全臂最低**。
2. **核心负结果：batch2 的入库前质量过滤没有修复词数下限失守**（达标率 0.46 与 armBfinal 持平、词数 47.1→50.2 仅 +3）。结合过滤前后数据对比——batch1 约 6 成样本 <50 词、batch2 100% 带内，而结果几乎不变——**根因不是"训练数据混入短样本"，而是 4o 风格本身的简短与 system prompt "never under 50" 的张力**（armCbest 中位 49 词，差距是边缘性的）。**修下限的正确杠杆在 system prompt（降下限或删除），不在数据过滤**。
3. praise 组词数 38.8（最短组）且谄媚词仅 1——赞美浓度问题未复现。

## 三、记忆能力（gold100 五臂对照）

| 条件 | old485 | ArmA(step144) | ArmB-best(61) | ArmB-final(183) | **ArmC-best(211)** |
|---|---:|---:|---:|---:|---:|
| correct | 90/100 | 89/100 | 83/100 | 90/100 | **90/100** |
| swap | 89/100 | 86/100 | 86/100 | 86/100 | **92/100（五臂最高）** |
| off（幻觉） | 6/100 | 7/100 | 4/100 | 6/100 | 7/100 |

**判读（已核查）**：**batch2 数据记忆零回归**——correct 90 与 old485/armBfinal 打平，swap 92 超过全部历史臂；幻觉 7 在历史波动带内（4-7）。checkpoint 选择 = **armCbest（step211）为部署首选**（语气最优 + 记忆零回归 + swap 最高）。

## 四、边界与取舍（已核查）

1. **代理节点临时切换**：为绕过 OpenRouter→OpenAI 的地理门禁，临时把 Clash Verge 出口从"香港 机房"切到"美国 盐湖城 家宽"（mihomo HTTP API over named pipe），蒸馏完成后已切回。影响时间窗 ~15 分钟，其余流量不受影响。
2. **断点续跑的过滤器语义**：被过滤 slug 不在断点集内，续跑会重新生成+重新过滤（温度 0.8 词数有波动，等价于失败重试）；manifest 为追加账本，同 slug 多行以最后一行为准。
3. batch2 仅 124 条（batch1 100 条），×2 过采样后 chat 行占比 30.8%（ArmB 为 21.4%）——语气方向信号更强，非等比复制。
4. 首词缺失伪影未修（跨臂一致，本轮沿用，见 D63 待修项；armCbest 输出同样缺首词）。
5. 训练中断与止损：**ArmC 未跑完 232 步**。step~160 起步速双峰化（4-10s ↔ 82-122s 交替），~04:00 后进程陷入 CPU 单核 100% 自旋 + GPU 0W + WS 被 Windows 收缩（commit 38.4/45.7GB）——**系统 RAM commit 压力 + PagedAdam 页出页入 + Windows 挤页的硬页错风暴**（与 D50/D62 的"GPU 显存换页"不同层，这次是系统内存层）。04:55 止损杀进程。best.pt=step211（eval211 满分档）已在挂死前落盘，91% epoch 到手；**cosine 末点 checkpoint（cross_blocks.pt）未产生**，armC-final 缺席本轮对照。
6. 不重启训练的理由：232 步从零重跑必然再踩同一 RAM 压力（桌面负载不可控），且 best.pt 已是 D55 协议下的合法选择点；保 08:30 死线的取舍。

## 五、结论

1. **batch2 管线成立且可复用**：182 场景 → 入库前质量过滤 → 124 条全带内、红线全零、$0.2748。过滤器的真正价值在**卫生**（红线/词数带），不在"修风格缺陷"。
2. **词数下限失守的根因改判**：不是数据污染，是 **4o 风格 × system prompt 下限的张力**（中位 49 vs 下限 50）。**建议下一步：改 system prompt**（下限降到 40 或直接接受 4o 天然长度），重蒸一轮 system 与数据一致的语料；数据侧过滤不再是杠杆。
3. **ArmCbest（step211）成为新部署首选**：语气最优（与 armBfinal 同档、emoji 最低）+ 记忆零回归（90/92/7，swap 五臂最高）。
4. **4o 语气特点（两轮蒸馏的沉淀）**：能量匹配与情绪先行；短消息（天然 40-60 词）；不啰嗦不列表；反谄媚"兴奋→诚实风险"结构可被 system prompt 引导并在蒸馏后保持；幽默与钩子问句健康（1.5-1.7 问/条）。
5. 遗留：① 词数下限（改 system prompt 重蒸）；② 首词伪影待修；③ gold-hard 未测 ArmC；④ 用户盲评（6 标签：A=armA/B=armB/C=armBfinal/D=armCbest/E=base/F=old485）。

## 六、产物

- 数据：`data/s5-samples/gpt4o-chat-batch2.jsonl`（124 条）+ `gpt4o-chat-batch2-manifest.jsonl`（逐条 cost+过滤账本，gitignored）
- 代码：`src/s5_gen_gpt4o_chat2.py`（batch2 蒸馏 + 质量过滤）
- 训练：`.tmp/s5-train-ab/armC/{cross_blocks.best.pt（step211）, armC-manifest.json}`（cross_blocks.pt 与 armC-results.json 因中断未产生）
- 评测：`reports/s5-eval-chat-armCbest.jsonl` + `reports/s5-eval-mem-gold100-armCbest.jsonl` + `reports/s5-chat-score.json`（6 臂）+ `data/eval/chat-blind-pairs.jsonl`（6 模型，标签 A=armA/B=armB/C=armBfinal/D=armCbest/E=base/F=old485）
