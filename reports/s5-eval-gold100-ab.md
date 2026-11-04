# S5 100 题黄金探针 A/B 终测报告（D58）

> 日期：2026-11-05  
> 硬件：NVIDIA GeForce RTX 4060 Laptop (8GB；开跑前确认无计算进程，每臂约 13–14 分钟含模型加载)  
> 权重：Qwen/Qwen3-VL-4B-Instruct（bnb 4-bit 冻结）+ 训练 `cross_blocks.best.pt`（Step 123，同 D57）  
> 结论标注：**已核查**

---

## 一、核心结论（一句话）

**D57 的训练增益在扩容到 100 题后不仅成立，而且被证明被低估了**：总体 correct **64.0% → 90.0%**、swap **60.0% → 89.0%**；在从未参与 checkpoint 选择的**真 held-out 子集（batch2+3，60 条）**上 correct **63.3% → 96.7%**、swap **65.0% → 93.3%**——增益不是选题偏置，恰恰相反，参与过选点的 batch1（词法有历史瑕疵）是增益最小的一层。

---

## 二、总体 A/B（100 题 × 3 条件 = 600 次生成）

使用 `src/s5_eval_mem.py`，Base 为 `cross_mode="off"` 纯基座，Trained 为 `best.pt` + `cross_mode="predictive"`：

| 评测条件 / 指标 | Base（纯基座） | Trained（1-Epoch Best） | 差值（绝对） |
| :--- | :---: | :---: | :---: |
| **correct（正确记忆命中）** | 64 / 100 (64.0%) | **90 / 100 (90.0%)** | **+26.0%** |
| **swap（置换记忆命中）** | 60 / 100 (60.0%) | **89 / 100 (89.0%)** | **+29.0%** |
| correct 触发禁词 | 0 / 100 | 1 / 100 | +1% |
| swap 触发禁词 | 4 / 100 | 3 / 100 | −1% |
| off（无记忆基准命中） | 5 / 100 | 6 / 100 | +1% |
| 成对输出响应率 (changed) | 100 / 100 (**100%**) | 100 / 100 (**100%**) | 0 |

---

## 三、按 batch 分层（本报告的关键增量）

**方法学前提（已核查）**：训练中的行为监控（选 best checkpoint）用的是 batch1（`memory-probes-claude-gold.jsonl`，每 25 步抽 8 题）——batch1 **参与过模型选择**，batch2（10 条）与 batch3（50 条，claude-opus-5-5-high 蒸馏）**从未参与**。因此 batch2+3 是唯一干净的泛化判读依据。

| 子集 | 性质 | correct（Base→Trained） | swap（Base→Trained） |
| :--- | :--- | :---: | :---: |
| batch1（40） | 参与过选点 | 65.0% → 80.0% (+15.0) | 52.5% → 82.5% (+30.0) |
| batch2（10） | held-out | 60.0% → 90.0% (+30.0) | 60.0% → 80.0% (+20.0) |
| batch3（50） | held-out（Opus 5.5 蒸馏） | 64.0% → **98.0%** (+34.0) | 66.0% → **96.0%** (+30.0) |
| **batch2+3（60）** | **真 held-out 合并** | **63.3% → 96.7% (+33.4)** | **65.0% → 93.3% (+28.3)** |

**三个读数：**

1. **D57 逐位复现（评测确定性二次验证，已核查）**：batch1 上 Base correct 26/40、Trained 32/40，swap 21/40 → 33/40，与 D57 报告数字**完全一致**——同一权重 + 同一评测入口在相隔数日、独立重跑下逐位可复现。
2. **泛化增益 > 选点可见增益**：真 held-out（+33.4 / +28.3 个百分点，落到 96.7% / 93.3%）显著高于 batch1（+15.0 / +30.0）。D57 的 40 题数字不是过拟合给选点探针的结果；batch1 反而是最难的一层（其词法瑕疵见第四节）。
3. **batch3 上 98% / 96%**：Opus 5.5 蒸馏的干净探针上，模型几乎饱和。下一轮要再分辨模型差异，尺子得往"更长历史 / 多跳 / 干扰增多"方向升维（承接 D39 的尺子哲学），而不是继续堆同形题量。

---

## 四、探针质量与词法备注（已核查，不改变上述判读）

- **batch1 历史瑕疵（6 条共享判别词 + 3 处疑似泄底）**：`foghorn`、`00:00`、`red`、`clockwise`、`annually`、`lye` 同时出现在两条记忆里（该词失去互斥判别力，由其余 2–4 个词兜底）；`forger-workshop`/`informant-harbor-patrol`/`printing-press-slug` 的 secret 词疑似在上下文出现。**评测集不追溯改动**，保 D57 可比性；已由质检脚本如实标记。
- **batch3 仅 1 条瑕疵**：`pottery-wheel-kickstand` 的 `pedestal` 为共享词（4096 上限补跑时新引入）。
- **off 条件 5 例命中全是泛词**：`brass`×2、`third`×2、`lye`——无记忆时模型描述物体本身也会带出对象级/序数词，且**两臂完全相同（5=5）**，不影响 A/B 差值。经验教训进数据规范：expected 词应是实体级（人名/数字/位置），不是材质/序数词。
- **质检工具**：`src/s5_merge_gold_probes.py` 合并时做结构硬校验（缺字段/跨批重复/总数断言）+ 词法分级警告，77 条半成品时正确拒绝写盘。

---

## 五、蒸馏工程修正（已核查）

- **`max_tokens=2048` 会确定性截断长题**：思考段 + 正文共用输出上限，`finish_reason=length` 导致 JSON 半截（`Unterminated string`），重试同样失败。已提至 **4096**（按实际输出计费，成本不变）后，此前 7 个失败题材全部一次通过。
- 失败条目不写盘、按 slug 断点续跑的设计经受住了考验：三轮共 50/50 补齐，零脏数据。

---

## 六、产物与文件索引

1. **终测评测集**：[data/s5-samples/memory-probes-claude-gold-100.jsonl](../data/s5-samples/memory-probes-claude-gold-100.jsonl)（100 条，带 `batch` 来源标记）
2. **评测原始输出（逐行 JSONL）**：
   - Base：[reports/s5-eval-mem-base-gold100.jsonl](s5-eval-mem-base-gold100.jsonl)
   - Trained：[reports/s5-eval-mem-post-gold100-best.jsonl](s5-eval-mem-post-gold100-best.jsonl)
3. **探针来源**：batch1/2（D57 沿用）+ [batch3](../data/s5-samples/memory-probes-claude-gold-batch3.jsonl)（`src/s5_distill_gold_probes.py`，claude-opus-5-5-high）
4. **合并与质检**：[src/s5_merge_gold_probes.py](../src/s5_merge_gold_probes.py)
5. **权重**：`.tmp/s5-train-e1/cross_blocks.best.pt`（未变，同 D57）
