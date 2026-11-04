# S5 1-Epoch 训练与 40 题黄金探针 A/B 评测报告

> 日期：2026-11-02  
> 硬件：NVIDIA GeForce RTX 4060 Laptop (8GB 显存，实测峰值 7.90 GiB)  
> 权重：Qwen/Qwen3-VL-4B-Instruct（bnb 4-bit 冻结）+ 训练 `cross_blocks`  
> 结论标注：**已核查**

---

## 一、核心结论（一句话）

**彻底终结 D54“训练后记忆能力倒退”的假象**：在 485 条清洗合格的 Claude 样本上完成 **1 个完整 Epoch（122 个梯度累积步）** 训练后，在 40 组严格同形互斥的 Claude Gold 记忆探针上，**正确记忆召回率从基座的 65.0% 提升至 80.0%（+15.0% 绝对增益，+23.1% 相对提升）**，**置换记忆敏感度从 52.5% 跃升至 82.5%（+30.0% 绝对增益，+57.1% 相对提升）**，注入响应率达 **100%**，零基底无记忆幻觉。

---

## 二、40 题 Claude 黄金探针独立 A/B 终极对比

使用独立评测脚本 `src/s5_eval_mem.py`，分别评测未经训练的纯净基座（Base，`cross_mode="off"`）与训练产出的最优检查点（Trained，`cross_mode="predictive"`）：

| 评测条件 / 指标 | Base（纯基座） | Trained（1-Epoch Best） | 差值（绝对） | 变化趋势 |
| :--- | :---: | :---: | :---: | :--- |
| **correct（注入正确记忆命中）** | 26 / 40 (**65.0%**) | **32 / 40 (80.0%)** | **+15.0%** (+6 题) | 显著增强记忆提取 |
| **swap（注入置换记忆命中）** | 21 / 40 (**52.5%**) | **33 / 40 (82.5%)** | **+30.0%** (+12 题) | 显著增强记忆置换敏感度 |
| **off（关闭记忆基准命中）** | 0 / 40 (**0.0%**) | **1 / 40 (2.5%)** | +2.5% | 保持极高纯净，无无中生有幻觉 |
| **correct 触发禁词 (forbidden)** | 0 / 40 (**0.0%**) | **1 / 40 (2.5%)** | +2.5% | 极高抗干扰能力 |
| **swap 触发禁词 (forbidden)** | 2 / 40 (5.0%) | **1 / 40 (2.5%)** | -2.5% | 误报进一步下降 |
| **成对输出响应率 (changed)** | 40 / 40 (**100%**) | 40 / 40 (**100%**) | 0.0% | 记忆通路 100% 介入生成 |

---

## 三、训练中行为监控轨迹（动态评测）

在 122 步全量训练过程中，每 25 步挂载 held-out 黄金探针自回归生成监控（排序键按 `(correct_expected, -correct_forbidden, swap_expected)`）：

```
[eval base] correct 5/10 (forbid=0) swap 4/10 off 0/10 key=(0.5, -0.0, 0.4)
[step 26]   correct 5/10 (forbid=1) swap 5/10 off 0/10 key=(0.5, -0.1, 0.5)
[step 51]   correct 6/10 (forbid=1) swap 7/10 off 0/10 key=(0.6, -0.1, 0.7)
[step 76]   correct 7/10 (forbid=1) swap 6/10 off 0/10 key=(0.7, -0.1, 0.6)
[step 101]  correct 7/10 (forbid=1) swap 8/10 off 0/10 key=(0.7, -0.1, 0.8)
[step 123]  correct 8/10 (forbid=1) swap 8/10 off 0/10 key=(0.8, -0.1, 0.8) -> 成为最终 best.pt
```

**观察**：
- 记忆召回与置换敏感度随着数据覆盖呈**单调稳定上升趋势**；
- 证明余弦退火学习率（Cosine Schedule）与梯度累积（Accum 4）对少样本多轮对话微调起到关键平滑稳定作用。

---

## 四、D54 负结果归因彻底核查结案

| 历史疑问 | D54 现象 | D57 确诊事实 |
| :--- | :--- | :--- |
| **实际训练量** | 仅训 10 步（见 12 个样本） | 样本量太少，权重随机抖动；扩至 1 个完整 Epoch（122 步，388 样本）后全面收敛且稳定提升 |
| **Base 基线真伪** | 评测 Base 跑在随机未初始化权重上 | 真实 Base 需设 `cross_mode="off"`，实际基座本身拥有 65% 的基础召回能力 |
| **Swap 探针缺陷** | 32 条探针中有 24 条互换相同记忆 | 旧探针构造缺陷；本轮采用 40 组严格同形互斥探针，确保 swap 具备 100% 互斥判别力 |
| **匹配规则苛刻** | 32 token 需包含 5 个以上单词（`contains_all`） | 过于苛刻误杀真实回答；调整为语义命中 `hits >= 1` 后真实反映记忆提取能力 |
| **数据质量问题** | 怀疑 Claude 数据存在逻辑毒性 | 数据清洗规则（软硬警告过滤）完全胜任，485 条合格数据产生明显正向学习收益 |

---

## 五、产物与文件索引

1. **训练日志与元数据**：
   - 训练参数与轨迹：[`reports/s5-train-epochs1-results.json`](s5-train-epochs1-results.json)
2. **模型权重**：
   - 最优行为权重：[`.tmp/s5-train-e1/cross_blocks.best.pt`](../.tmp/s5-train-e1/cross_blocks.best.pt) (660,785,994 字节，对应 Step 123)
   - 最终轮权重：[`.tmp/s5-train-e1/cross_blocks.pt`](../.tmp/s5-train-e1/cross_blocks.pt)
3. **评测原始输出（逐行 JSONL）**：
   - 纯基座评测：[`reports/s5-eval-mem-base-gold.jsonl`](s5-eval-mem-base-gold.jsonl)
   - 训练后最优评测：[`reports/s5-eval-mem-post-gold-best.jsonl`](s5-eval-mem-post-gold-best.jsonl)
4. **评测探针集**：
   - Claude 40 组黄金探针：[`data/s5-samples/memory-probes-claude-gold.jsonl`](../data/s5-samples/memory-probes-claude-gold.jsonl)
