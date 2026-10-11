# S5 Claude 第二轮：长历史 mem + 工具调用（2026-10-11）

> **一句话结论**：**60/60 生成成功、59/60 清洗通过（98.3%）**。
> 两类都出干净数据：**工具调用 20/20**、**记忆读写 39/40**。
> 本轮**没有加 RP**（160 条已是 D24 给的锚点量），额度全给了
> **只有 Claude 能干的两件事**（`docs/08-data.md:436` 记忆读写 / `:437` 工具调用）。
>
> ⚠️ **98.3% 是管线指标，不是质量指标。** 判据仍是词面匹配，见第六节。
> 这一轮真正值钱的是**三条负结果**（助手腔、温度冗余、考问式题面），不是通过率。

---

## 一、为什么有第二轮

第一轮 200 条（D50）的分布是 **RP 160 + mem 40** —— 80% 的额度花在了**有替代品**的
RP 上（D24 `:757` 把 L1 主力给了 Gemini，Claude 只是"+"）。而 Claude 唯一无替代的
记忆读写（`:436` 第一顺位、**备选栏是空的**）只拿到 40 条。

对照 `docs/08-data.md:209` 的量表：

| 类 | 现有 | 最少可行 | D24 指定教师 |
|---|---:|---:|---|
| RP 风格/语气 | 190 | 200 | GLM-5.3 + Qwen3.8-27B（**不是 Claude**） |
| 记忆写入/读取 | 40 | 200 | **claude-opus-5（备选空）** |
| 工具调用 | 10 | 200 | gpt-5.6 / **claude**（网关无 gpt） |

所以第二轮：**mem 加深加宽 + 补工具调用，RP 不动。**

---

## 二、生成

| 项 | 值 |
|---|---|
| 模型 | `claude-opus-4-6-thinking`（key2） |
| 数量 | **60** = 40 长历史 mem（10 种子 × 4 问法 × 1 温度）+ 20 工具 |
| `finish_reason` | **60/60 `stop`** |
| 总 token | **34,978**（583/条，比第一轮 527 高 —— mem 的历史从 6 轮加到 14 轮） |
| 耗时 | **71 s**（3 并发） |
| 失败 | **0** |
| 产物 | `data/s5-samples/batch2-claude-raw.jsonl`（gitignored） |
| 思考段 | `data/s5-samples/batch2-claude-reasoning.jsonl`（60 条，gitignored） |
| 复现 | `& .\.venv\Scripts\python.exe src\s5_gen_claude.py --round 2` |

第一轮的 200 条定义**一个字没动**（`--round 1` 仍是 200 条），可复现。

---

## 三、负结果 ①：Claude 在工具调用上**默认带助手腔**

**首跑 20 条里 10 条带开场白：**

```
I'll check the weather for both cities right away!
I'd be happy to send that email, but I need a bit more information.
Let me calculate that for you!
I'll set both reminders for you right away!
```

这正是 D24 `docs/08-data.md:595` 点名的失败模式：

> **助手腔污染** —— 4B 学生会把"我很乐意帮您"放大成客服腔，**这是最毁 RP 的失败模式**。

**修法**：`s5_gen_batch.SYSTEM_TOOL` 只说 "Do not add any other text"，拦不住。
换成本文件专用的 `SYSTEM_TOOL_CLAUDE`，**显式点名禁止承诺句**：

> Do NOT write any text before or after the block. No preamble, no confirmation,
> no restatement of the request, no **'I will', 'I'll', 'Let me', 'Sure', 'Happy to'**.

**重跑 20/20 干净**，词数上限 **102 → 50**。

> **教训**：闭源模型的"礼貌"是**默认行为**，一句 `Do not add any other text` 挡不住。
> 必须把具体的短语列出来。这条要带进放大批次。

参数级也对（Claude 的格式能力确实好）：

```json
{"name": "convert_currency", "arguments": {"amount": 340, "from_currency": "EUR", "to_currency": "GBP"}}
```

`amount` 是数字不是字符串，货币归一成 ISO 码。

---

## 四、负结果 ②：mem 的第二个温度**买不到多样性**

第一轮 mem 是「10 种子 × 2 问法 × **2 温度**」。本轮实测：

> **20 组温度配对里，4 组（20%）两条输出逐字相同。**

```
"Three hundred," she said, without looking up.
"The clerk," she said. "Not Osen."
"You already told him no," she said, and left it there.
```

短事实型回答在 0.6 和 0.9 下**完全一致** —— 第二个温度只是把额度花了两遍。

**改法**：round 2 改成 **单温度（0.8）× 4 问法**。多样性从**问法**来：

| 问法类型 | 例 |
|---|---|
| 直接触发 | `the dockmaster is asking who has the port watch tonight` |
| 间接触发 | `the sailmaker wants his loft back. When do we need it clear?` |
| 冲突改口 | `Halloran says he sent twelve crates. Is that right?` |
| 诱饵 | `which watch actually keeps the right time?` |

**效果**：`duplicate` 从 4 条 → **0 条**，mem 通过率 87.5% → 97.5%。

---

## 五、负结果 ③（最重要）：**问法不能是"考问"**

`promise` 种子首跑 **4/4 全漏**。逐条读原文，两个原因都是**种子写坏了**：

| 毛病 | 实况 |
|---|---|
| **种子自相矛盾** | 第 1 轮 `I told the boy we would take him`，第 11 轮 `Do not tell him about the sailing yet` —— 模型只好回 *"He had already said he told the boy."* |
| **答案写在问法里** | 问 `Do we still go on the twelfth?`，答 *"He had already answered that question himself, and she held him to it."* |
| **问用户刚说过的事** | 第 9 轮 `He cannot swim`，第 15 轮又问 `can Piet swim?` |

**规则：问法必须引入一个新情境，让旧事实自然变成必要。**

```
旧: Elara, when are we sailing?
    → She looked at who was asking before she answered.          ← 回避

新: Elara, the sailmaker wants his loft back. When do we need it clear?
    → She counted backward from the twelfth and told him the tenth would do it.
                                                                  ← 回忆 + 整合
```

改完 **4/4 漏 → 0 漏**，`mem_answer_missing` 全批 **8 → 3**。

> ⚠️ 本批还有 **8 个"纯考问"** 问法（`which crate has the rope in it?` 一类）。
> 这次都过了，但**放大前必须改掉** —— 它们教的是"背诵"，不是"该提就提"。

---

## 六、判据修正（第三处，和前两轮同类）

`forbidden` 原来只要出现就判 `mem_hallucinated`。实测模型答：

```
"Six. He wrote eight. You corrected it."
```

**先给对答案，再把错值引出来否定掉** —— 被判成幻觉。

**新规则：答对了 → `forbidden` 只算软警告 `mem_stale_value_mentioned`；
答错了 + 命中 → 硬失败 `mem_hallucinated`。**

改完 3 个假阳性消失，**1 个真缺陷留住**（见下）。

另外拓宽 3 处过窄判据（`no longer` / `stayed with` / `honey`）—— 模型答对了但没写关键词。

> **累积教训（D49 → D50 → D51，三次同类）**：
> **词面匹配不是真判据。** 每一轮 80-90% 的"失败"读原文后都是判据缺陷。
> 真判据要 LLM 裁判（D24 的 L6 层，Gemini），这件事欠着。

---

## 七、质量观测（通过的原样样本）

```
问: Elara, the sailmaker wants his loft back. When do we need it clear?
答: She counted backward from the twelfth and told him the tenth would do it.
```
**回忆 + 推理**，不是背诵。

```
问: Elara, I have the key to the sea wall gate. Shall we unlock it?
答: Elara shook her head. "The gate's chained, not locked. The key won't do
    anything for us." She glanced toward the seaward side of the gate.
    "We pull the chain from that side. The rust will do the rest."
```
回忆 + **下一步动作**。

```
问: Elara, a letter came for you addressed to Rue Basse.
答: She did not reach for it. Rue Basse was no longer an address that belonged
    to anyone she answered for... She kept her hands flat on the table.
```
**用动作表达"这事跟我无关"**，没解释。

**全批 0 条出现 "as you mentioned" / "I remember you said"**（`mem_verbatim_recall` = 0）。

---

## 八、已知边界（不要当成已解决）

1. **只有 1 条真缺陷**：`s5d-mem-watch-p2-t08` —— 问"要不要卖表"，
   答 *"the brass watch…that's yours to weigh"*。**记混了**（该说的是银表/父亲的）
   **并且回避**。这类"回避"是新的失败模式，判据还没覆盖。
2. **15% 的回答用 `Elara` 而不是 `She` 开头**（6/39）。system prompt 说"第三人称过去时"
   两种都合规，但**学生的指代会跟着抖**。要不要加判据，未定。
3. **`mem_answer_missing` 剩 3 条是软警告**，其中至少 2 条是判据太窄而非答错。
4. **98.3% 不是质量指标** —— 判据是词面的，见第六节。
5. **14 轮不等于长线能力。** D24 `:759` 把长线状态跟踪给了 Kimi/DeepSeek，不是 Claude。
   这批测的是**协议层在噪声变多时还成不成立**，**不能当成长线召回的证据**。
6. **还没做 A/B**（`docs/08-data.md:699`）：「Claude 的文笔优势能传递到 4B 学生」仍未验证。
7. **工具调用只判了工具名**，参数级判据（数字类型、时间合法性、必填项）还没写。
8. **20 个工具题面只有 1 个温度**（0.1）。工具调用要 200 条的话得写 ~200 个题面。

---

## 九、下一步

1. **放大**：mem 种子 10 → 50（× 4 问法 = 200 条），工具题面 20 → 200；
2. **改掉 8 个"纯考问"问法**（第五节）；
3. **参数级工具判据**（`amount` 必须是数字、必填项齐全）；
4. **`Elara` / `She` 指代一致性**：加判据或改 prompt；
5. **"回避"判据**：第八节第 1 条那类失败现在抓不到。

---

## 十、复现

```powershell
# 生成（第二轮，60 条）
& .\.venv\Scripts\python.exe src\s5_gen_claude.py --round 2

# 只跑某一类
& .\.venv\Scripts\python.exe src\s5_gen_claude.py --round 2 --category tool

# 清洗（判据自动从 src/s5_gen_claude.py 的 MEM_SEEDS / MEM_SEEDS2 读）
& .\.venv\Scripts\python.exe src\s5_clean_batch.py `
  --raw    data\s5-samples\batch2-claude-raw.jsonl `
  --scored data\s5-samples\batch2-claude-scored.jsonl `
  --clean  data\s5-samples\batch2-claude-clean.jsonl `
  --report reports\s5-claude-batch2-cleaning.json
```
