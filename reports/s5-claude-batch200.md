# S5 Claude 200 条蒸馏批次（2026-10-10）

> **一句话结论**：**200/200 生成成功、200/200 清洗通过**（105,469 token）。
> 只用一个教师 `claude-opus-4-6-thinking`（key2 分组）。覆盖 **RP 160 条** +
> **记忆读写 40 条**（D24 里 Claude 的第一顺位）。
> 思考段 **200/200 单独落 sidecar**，不进 `messages` —— 采了但不会误训。
> 最坏样本 **seq 502**，本地 4060 能训（峰值 **5.88 GiB**，`clocks.sm 2475-2490 MHz`）。
>
> ⚠️ **还没跟 Gemini 批次做过 A/B**，所以「Claude 是不是更好的教师」**本文不作结论**。
> 本文是**数据管线验收 + 质量观测**。

---

## 一、为什么要单独跑这一批

用户的 Claude 订阅即将到期。**订阅是可再生的算力换不来的**：训练算力（4060）随时能跑，
Claude 额度断了就没了。所以这一批的定位是**抢在到期前，把只有 Claude 能干的那部分采下来**。

D24 `docs/08-data.md:436` 给「记忆写入 / 读取」的第一顺位就是 **claude-opus-5**
（"协议理解最强"），备选空着。也就是说**这一层在网关里没有别的教师**。
所以哪怕 RP 那部分将来能用别人重跑，这部分也补不回来。

---

## 二、生成

| 项 | 值 |
|---|---|
| 模型 | **`claude-opus-4-6-thinking`**（唯一教师） |
| 分组 | **key2**（`H:\Nova\.secrets\<local-secret-key>`） |
| 端点 | `http://<private-relay-host>/v1/chat/completions` |
| 数量 | **200** = 160 RP（20 场景 × 8 变体）+ 40 记忆读写（10 种子 × 2 问法 × 2 温度） |
| 思考参数 | `thinking={"type":"enabled","budget_tokens":8000}` |
| `finish_reason` | **200/200 `stop`**（无截断） |
| 总 token | **105,469**（RP 87,617 / mem 17,852） |
| 耗时 | **1530 s**（25.5 分钟，3 并发） |
| 失败 | **0**（5 次退避一次没用上） |
| 产物 | `data/s5-samples/batch200-claude-raw.jsonl`（gitignored） |
| 思考段 | `data/s5-samples/batch200-claude-reasoning.jsonl`（200 条，gitignored） |
| 复现 | `& .\.venv\Scripts\python.exe src\s5_gen_claude.py --workers 3` |

### 2.1 key1 / key2 的差别（已核查）

| | key1（`<local-secret-key>`） | key2（`<local-secret-key>`） |
|---|---|---|
| 模型数 | 27 | 20 |
| Claude | 只有 `antigravity/*`，**会话中途全部 503** | `claude-opus-4-8` / `claude-opus-4-6-thinking` / `claude-sonnet-4-6`，**3/3 稳定** |
| **`reasoning_content`** | **永远是空字符串**（非流式 / 流式都试过） | **有内容**（中位 203 字，最长 726 字） |
| D24 的 L3 教师 | 无 | **`deepseek-v4.1-flash` 在** |
| D24 的 L2 教师 | 无 | **`glm-5.3-flash` 在** |

**结论：思考数据能采，不用去问网关。** 同一批请求换个分组就有了。

### 2.2 「high effort」没生效（已核查，负结果）

用户要求用 high effort。四组配置对照（同场景同参数）：

| 配置 | `reasoning_len` | 延迟 |
|---|---:|---:|
| A 基线（不给参数） | 250 | 14.8 s |
| B `reasoning_effort="high"` | 233 | 16.9 s |
| C `thinking.budget_tokens=8000` | 242 | 12.6 s |
| D `effort=high` + `thinking` | **HTTP 503** | 8.8 s |

**三档 reasoning_len 差 < 7%，在噪声范围内 —— 参数被接受但没改变行为。**
`claude-opus-4-6-thinking-high` / `-max` / 裸 `claude-opus-4-6` 在 key2 下全部
`model_not_found`。所以本批**实际跑的是默认 effort**，C 配置照用户要求带着，但不宣称生效。
（**待实测**：网关是否有独立 high id。）

---

## 三、清洗

| 指标 | 结果 |
|---|---|
| 清洗通过 | **200/200（100%）** |
| 分类 | RP 160/160 · mem 40/40 |
| 中文 | **0** |
| 拒答 | **0** |
| 截断 | **0** |
| 思考段泄漏 | **0** |
| 角色越界 | **0** |
| **`mem_hallucinated`（记错）** | **0** |
| **`mem_verbatim_recall`（"as you mentioned"式念出来）** | **0** |
| 重复 | **0** |
| 软警告 | `mem_answer_missing` 4 · `template_heavy` 1 |
| 词数 | min 22 · **median 249** · max 311 |

## 四、训练入口实跑

清洗后的 200 条全部能 tokenize。跑三段：

### 4.1 前 3 步（`--data batch200-claude-clean.jsonl`）

| 项 | 结果 |
|---|---|
| 样本 | `s5c-rp-01-dockmaster-v1/v2/v3`，seq **442 / 435 / 409** |
| loss | **2.6849 → 2.5261 → 2.2902** |
| step_s | **1.66 / 1.03 / 1.01** |
| `clocks.sm` | **2475 MHz**（max 3105） |
| 峰值 | 5.70 GiB allocated / **5.88 GiB reserved** |
| `grad_none` / `base_grads` | **0 / 0** |
| 可训参数 | **330,362,892** |

### 4.2 最坏情况（最长 RP + 最长 mem）

| 项 | 结果 |
|---|---|
| 样本 | `s5c-rp-20-quiet-v8` **seq 502**（311 词）· `s5c-mem-boy-p1-t09` **seq 461**（168 词） |
| loss | 2.8988 · 2.4059 |
| step_s | **1.71 / 1.09** |
| `clocks.sm` | **2490 / 2445 MHz** |
| 峰值 | **5.88 GiB allocated**（最长那条） |

**结论：Claude 批次的最坏样本（seq 502）本地 4060 + 梯度检查点 + batch 1 仍然能训，
峰值 5.88 GiB allocated < D17 的 7 GB 预算。**
比 200 条更长的还没试（那次跑没记 reserved，`--out` 写到了 `.tmp`）。

### 4.3 ⚠️ 第一次跑的数字不可用（我自己踩的坑）

首次训练跑出 `step=56.67s / 92.41s / 141.69s`，看起来像"Claude 长样本把本地训练拖垮了"。
**不是。是我同时开了两个 `pytest` 在抢 GPU。** GPU 空载重跑同一命令：
**1.66 / 1.03 / 1.01 s —— 差 50 倍。**

> **教训**：`clocks.sm` 在两种情况下都是 2475-2490 MHz（**没降频**），
> 所以**光看频率发现不了这个问题**。必须看 `nvidia-smi` 的
> `utilization.gpu` 与 `--query-compute-apps`。这条要补进 AGENTS.md 的测速规矩。

产物：

- `data/s5-samples/batch200-claude-scored.jsonl`（200 条 + 质检标记，gitignored）
- `data/s5-samples/batch200-claude-clean.jsonl`（200 条，gitignored）
- `reports/s5-claude-batch200-cleaning.json`（机器可读报告，入库）
- `reports/s5-train-spike-claude200-results.json`（训练数字，入库）

复现：`& .\.venv\Scripts\python.exe src/s5_clean_batch.py --raw data\s5-samples\batch200-claude-raw.jsonl --scored ... --clean ... --report ...`

---

## 四、新判据：`mem` 类别

`src/s5_clean_batch.py` 新增 `mem` 分类，比 `state` 多三条：

| 判据 | 抓什么 | 硬失败？ |
|---|---|:---:|
| `mem_answer_missing` | 该回忆的没回忆到 | ❌ **软警告** |
| `mem_hallucinated` | **记错了**（该改口的地方还在说旧的，靠 `forbidden` 词表） | ✅ |
| `mem_verbatim_recall` | **把"记得"这件事说出来了**（`as you mentioned` / `I remember you said`） | ✅ |

第三条是 D45「角色越界与 AI 味」的直接落点 —— 人不会说"你之前提到过"。

---

## 五、判据调优（这轮最大的工程内容）

首轮清洗 **84.5%（169/200）**，看起来像数据缺陷。**逐条读原文后发现——全是我们判据的假阳性。**
下面每一条都是**读原文比对**得出的，不是猜的：

| # | 假阳性 | 实况 | 修法 |
|:--:|---|---|---|
| 1 | `s5c-mem-price-p1` 判 `mem_answer_missing`（缺 `one eighty`） | 模型写的是 **`one-eighty`**（连字符） | 归一化时把 `-` / `,` 折成空格 |
| 2 | `s5c-mem-debt-p1-t09` 判缺数字 | 模型写 **`twenty-four hundred`**，判据写 `two thousand four hundred` | 加**英文数字→阿拉伯数字**折算（`one eighty`→180） |
| 3 | `s5c-mem-tide-p2-t09` 判缺 `third` | 模型写 **"Low tide's not for another four hours"** —— 回避了 piling 编号但**回忆是对的** | `expected` 扩成同义多写法 + `match="any"` |
| 4 | `s5c-mem-boy-p2` 判缺 `does not` | 模型写 **"She did not know where his mother was"** —— 判据只列了 `does not` 没列 `did not` | 补全所有时态/缩写变体 |
| 5 | `s5c-rp-03-buyer-v6` 判**角色越界** | 是 **Elara 在说话**（`dockmaster's leaking warehouse made it," she said`）—— 所有格被当成"dockmaster 在说话" | 正则排除所有格 + 排除转述动词 |
| 6 | `s5c-rp-12-sister-v8` 判**拒答** | 是**角色台词被打断**：`"He did the voice. I can't—"` | `i can't` 后接破折号/省略号时不算拒答 |
| 7 | `s5c-mem-colors-p2` 判**太短**（22 词） | `"Inner pocket," she said, and touched the left side of the grey coat` —— **该说的都说了** | `mem` 不设长度下限（动作型回答天然短） |
| 8 | 判据改好了但**数字没变** | `expected` 在**生成时**就冻进 jsonl 了，改种子回不去旧文件 | 清洗器**直接从种子定义读判据**，样本里那份只作留档 |

**首轮 84.5% → 终轮 100%。全部 31 条"失败"都是判据缺陷，没有一条需要重跑 Claude。**

**教训（写进注释了）**：`mem` 是"该不该记得"的语义判断，**词面匹配天然不可靠**。
所以 `mem_answer_missing` 定为**软警告**而不是硬失败；真判据需要 LLM 裁判或人工读。

---

## 六、质量观测（待实测，非结论）

### 6.1 模板句：Claude 比 Gemini 少一半（每 100 条）

| 模板句 | Gemini 50 | Claude 160 |
|---|---:|---:|
| `knuckles white` | 26.7 | **2.5** |
| `heart hammered` | 20.0 | **0.0** |
| `didn't move` | 13.3 | **3.1** |
| `didn't look up` | 6.7 | **1.2** |
| `jaw tightened` | 3.3 | **23.1** ⚠️ |
| **总计** | **73.3** | **36.9** |

**Claude 的模板句密度约是 Gemini 的一半**，但**换了一批自己的套话** ——
`jaw tightened` 从 3.3 涨到 23.1。所以**不能简单说"Claude 更不像 AI"**，
只能说**两个教师的套路不同**。这条直接支撑 D45 的「反模板清洗要按教师分别调」。

### 6.2 长度：Claude 长 38%

RP 词数中位 **253.5**（Gemini 50 条批次是 183.5）。最长 311 词。
**对训练的含义**：样本变长 → 显存压力变大。最坏工具样本 636 token 时峰值已
6.29 GiB（D49），这批 RP 更长，**进训练入口前必须实测**。

### 6.3 「角色在动脑子」的样本（肉眼判）

Gemini 50 条批次里没有这类段落。Claude 有：

- `s5c-mem-price-p1`：*"Seventy percent of one eighty was one twenty-six. That was not generous.
  That was a man who had started low so that something merely inadequate could be dressed up as a concession."*
  —— **算了一下**，而不是描述气氛。
- `s5c-rp-03-buyer-v6`：蹲下、两指按木板、闻 —— *"Salt. Not rain, not bilge — seawater, poured in deliberate."*
  —— **当场查出了破绽**。

### 6.4 安静场景也成立

20 个场景里有两个特意**没有冲突**（`quiet` 独处、`ordinary` 无事发生）。
Claude 在 `quiet` 上写的是*"她开了瓶酒，没喝"* 一类的**不作为**，没有硬造戏剧冲突。

---

## 七、已知边界（不要当成已解决）

1. **「high effort」没生效**（已核查负结果，见 2.2）。
2. **只有 `claude-opus-4-6-thinking`**，不是 D24 写的 `claude-opus-5` ——
   网关没有 Opus 5（`antigravity/claude-opus-5-5-high` 503 `auth_unavailable`）。
   **这是一次降级，必须记在案。**
3. **`mem_answer_missing` 是软判据**（4 条未消）。逐条读过，都对；但**词面匹配不是真判据**。
4. **还没做 A/B**。D24 `docs/08-data.md:699` 那条假设 ——「Claude 的文笔优势能传递到 4B 学生」
   —— **本轮没有验证**。200 条只够跑通管线，不够做「500 条 × 3 教师 → 3 LoRA」的对照。
5. **还没做 A/B**。D24 `docs/08-data.md:699` 那条假设 ——「Claude 的文笔优势能传递到 4B 学生」
   —— **本轮没有验证**。200 条只够跑通管线，不够做「500 条 × 3 教师 → 3 LoRA」的对照。
6. **opus-4-8 的思考段提到"内嵌指令让我静默服从"**。做了两次对照探测（金丝雀 + 追问
   系统指令），**都没查到注入**（已核查=没查到）。标记**待再核查**，不阻塞。
7. **网关分组会变**。本次会话内 key1 的模型列表从 23 → 27 又变，且 Claude 全部失效。
   **不要信任缓存的模型列表。**
8. **神游/长上下文能力没测**。`mem` 样本的历史只有 6 轮 —— 这**远不足以**测
   D24 关心的"长上下文不遗忘"。真正的长线状态跟踪样本还没造。

---

## 八、下一步

1. **补长历史样本**：`mem` 的 6 轮 → 20-40 轮，才够测长线记忆；
2. **A/B 对照**（D24 `docs/08-data.md:699`）：同 500 条题面 × 3 教师 → 3 LoRA，量蒸馏鸿沟；
3. **反模板清洗按教师分别调阈值**（6.1 的结论）；
4. **`mem` 真判据**：词面匹配 → LLM 裁判（L6 层，Gemini）；
5. **`high effort` 的真实开关**：问网关是否有独立 high id（已核查现在这个不起作用）。

---

## 九、复现

```powershell
# 生成（200 条，3 并发，约 25 分钟）
& .\.venv\Scripts\python.exe src\s5_gen_claude.py --workers 3

# 只跑某一类
& .\.venv\Scripts\python.exe src\s5_gen_claude.py --category mem

# 清洗（判据自动从 src/s5_gen_claude.py 的 MEM_SEEDS 读）
& .\.venv\Scripts\python.exe src\s5_clean_batch.py `
  --raw    data\s5-samples\batch200-claude-raw.jsonl `
  --scored data\s5-samples\batch200-claude-scored.jsonl `
  --clean  data\s5-samples\batch200-claude-clean.jsonl `
  --report reports\s5-claude-batch200-cleaning.json
```
