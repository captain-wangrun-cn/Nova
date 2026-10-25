# S5 Claude 第三轮：模板化记忆 + 扩量工具调用（2026-10-18）

> **一句话结论：** 374 条全部生成完成，硬清洗 **374/374（100%）**；其中长历史记忆 **160/160**、工具调用 **214/214**。本轮同时抓出并修掉三类管线缺陷：题面把模型逼到拒答、工具参数结构漏检、跨上下文输出去重误杀。

## 一、生成

| 项 | 值 |
|---|---:|
| 模型 | `claude-opus-4-6-thinking`（key2 分组） |
| mem | 40 个模板种子 × 4 个问法 = **160** |
| tool | **214** 条单意图题面，148 条应调工具 + 66 条 NO-CALL |
| 合计 | **374** |
| `finish_reason` | 374/374 `stop` |
| 思考段 | 单独写入 `batch3-claude-reasoning.jsonl`，不进 `messages` |
| 复现 | `& .\.venv\Scripts\python.exe src\s5_gen_claude.py --round 3 --category mem`；tool 同理 |

⚠️ 耗时没有作为本轮结论；没有同步采 `clocks.sm`，所以不作速度结论。

## 二、mem：模板化长历史成立

`src/s5_mem_seeds3.py` 只手写 10 段历史骨架，通过 4 个槽位变体展开成 40 个种子；每个种子 14 轮、4 个自然触发问法。`s5_train_spike.encode_sft` 已核查只给最后一条 assistant 产生 label，因此历史是纯上下文，模板化不污染训练信号。

本轮清洗硬通过 **160/160**。词面判据仍有 **5 条 `mem_answer_missing` 软警告**，不能当成模型失败：

- `sail2-p4`：模型沉默，只提日期，没有回答是否等天气——更像真回避；
- `watch1/2/3-p2`：用经济理由或“不是我决定”回避父亲/母亲/兄弟留下的手表理由；这是需要 LLM 裁判进一步确认的边界；
- `signal4-p4`：答 `Noon. That's what was set.`，表达记住了时间但没有直接说“不提前”；
- `hide1/3/4-p2`：旧批次题面仍是 `how many of them`，模型把 `them` 指到最近的脚步声；种子定义已改为 `how many of the hidden things`，后续补跑已覆盖 10 条修改后的 sail/hide 样本。

另有 1 条 `mem_stale_value_mentioned`：模型先给对答案，再提及历史旧值并否定；按规则是软警告，不淘汰。

## 三、工具：从 20 扩到 214，硬结构全过

### 3.1 题面设计负结果

第一版 NO-CALL prompt 写死了“必须输出一个 tool_call”，导致天气笑话、常识问题也被逼着 `search_web`。修成两套 system prompt：

- 要调工具：只允许一个 `<tool_call>` 块，禁止块外助手腔；
- NO-CALL：允许纯文本，但禁止主动追问、客服式代劳和解释自身能力。

随后又发现“schema 做不到”的题面会稳定诱导 Claude 说 `I have no memory of previous conversations`、`I can only create calendar events`。这类题面（历史股价、邮箱收件箱、个人持仓、查看日历）不适合做工具训练，全部替换为闲聊/常识 NO-CALL，避免把 AI 味训练进去。

### 3.2 参数结构判据

旧清洗器只查工具名，实际放过了：

```json
{"name": "get_stock_price", "symbol": "SHIP"}
```

正确结构应是 `arguments: {"symbol": "SHIP"}`。现在新增：

- `tool_arguments_missing`：无 `arguments` 字典或缺必填键；
- `tool_arguments_extra`：出现 schema 没定义的键。

仍未检查参数值的语义（日期、数字类型、具体字符串），这部分留给后续 LLM 裁判。

### 3.3 去重规则修正

旧逻辑只按最终输出去重，会把不同历史里都正确的 `Not alone, you said.` 判成重复。现在按 **完整对话历史 + 最终输出** 去重；同一历史的逐字重复仍会被拦截。

## 四、清洗结果

| 类别 | 总数 | 硬通过 | 软警告 |
|---|---:|---:|---|
| mem | 160 | 160 | `mem_answer_missing` 5、`mem_stale_value_mentioned` 1 |
| tool | 214 | 214 | `refusal_soft` 2 |
| **合计** | **374** | **374** | 不淘汰 |

硬通过率 **100%** 只表示结构/启发式验收通过，不等于记忆语义 100% 正确。mem 的 5 条应在 LLM 裁判阶段复核。

## 五、已知边界

1. 工具参数只验结构，不验值语义；
2. NO-CALL 的“合理能力声明”和“助手腔”仍需人工/LLM 裁判区分；
3. mem 词面判据不能识别回避、行动式回忆、隐含否定；
4. 14 轮历史验证的是噪声上下文下的协议稳定性，不是长线记忆能力；
5. 没有做 A/B 蒸馏鸿沟实验；
6. 本轮没有同步速度与 `clocks.sm`，不作吞吐结论。

## 六、产物

- `src/s5_mem_seeds3.py`
- `src/s5_tool_cases.py`
- `src/s5_gen_claude.py`
- `src/s5_clean_batch.py`
- `tests/test_s5_cleaning.py`
- `reports/s5-claude-batch3-cleaning.json`
- `data/s5-samples/batch3-claude-clean.jsonl`（gitignored）
