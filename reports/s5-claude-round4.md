# S5 Claude 第四轮：记忆驱动行为、状态更新与联合推理

> 日期：2026-11-10；结论标注：**已核查（数据生成与验收）／待实测（训练收益）**。
> 教师：`claude-opus-4-6-thinking`；原生 `/v1/messages`；请求 `thinking.type=adaptive` + `output_config.effort=high`。

## 一、结果

最终 **100 条英文 `category=mem`**，25 个独立场景 × 4 个自然触发问法：

| 能力 | 场景 | 最终合格样本 |
|---|---:|---:|
| 记忆触发提醒、行为调整；含信息不足不猜／无关记忆不硬提 | 10 | 40 |
| 多次改口、字段局部更新与相似实体隔离 | 10 | 40 |
| 两条已知记忆联合选择、计算、时序判断 | 5 | 20 |
| 合计 | 25 | **100** |

首轮 **100/100 API 成功**，逐条语义复核 **94/100**；6 个缺陷独立补采后 **6/6** 通过。原始总计 106 条，最终 100 条；全程没有传输重试、截断、空正文或换教师。另做 1 次独立协议探测，故本轮实际生成调用为 **107 次**，不是 106 次（批次账本 106＋探测 1）。

## 二、high 与网关边界

- D50 已记录：旧 OpenAI-compatible 入口的 `budget_tokens=8000`／`reasoning_effort` 未证明 high 生效，不能继续把其注释当作证据。
- 本轮 `/v1/models` 只返回一个 Opus 4.6 ID：`claude-opus-4-6-thinking`，没有另造 `-high`／`-max` 后缀。
- 原生 Messages 协议探测 200、`end_turn`、包含 `thinking` 和 `text`，答案正确；正式第四轮使用 **Anthropic Python SDK 2.6.0**，SDK 自动重试关闭，由账本有界控制。
- 每条保存 `effort_requested=high`、`effort_effective=unverified`。**网关接受参数及返回模型 ID，不足以证明内部 effort 确实生效或模型真实身份未经路由变换。** 不用思考字数冒充证明。
- 第四轮是独立入口，不改变 `src/s5_gen_claude.py` 或旧三轮数据、gold 题面。安装 SDK 只在项目 `.venv`，缓存在项目 H 盘。

## 三、真实缺陷与修订

1. `private-feedback-p3`、`photo-consent-p4`：事实和提醒正确，但用了 `you told me earlier`／`you mentioned earlier`，违反不宣告回忆的目标。原样保留并拒收；仅在独立修订请求加强“不报告 earlier”要求。
2. `deadline-study-slot` 四问法：选 Wednesday、截止关系和 90 分钟适配均正确，却把“周四空闲段适合另一项作业”擅自说成 **already earmarked**。这是未提供的安排状态，**普通词面判据全过也必须拒收**。
   - 修订历史明确“周四目前未预留，另一项作业也未安排”，新 ID `-r1`、独立 raw 和 sidecar；修订四条都没有再捏造安排。
3. 五条 `mem_answer_missing`／多组 rubric miss，经逐条阅读确认是自然表达或答案按当前问法省略已明确项目名；保留理由和原标记，不付费重采。
4. `unknown-pickup-p1` 的 `I can't pin those down yet` 是缺少地点与开始时间时的合理不猜，不是拒答污染；复核后排除该误标，不修改旧批次拒答规则。

语义复核由主助手逐条阅读完成，非独立盲审、非外部 LLM 裁判；每条 verdict 绑定正文 SHA256。保留拒收证据及误标覆盖理由，未读取的输出不能仅凭词面命中进入 clean。

## 四、账本与成本

- `request_started=106`、`request_completed=106`，`request_failed=0`。
- 正式数据调用：输入 **40,467 token**，输出 **14,074 token**（网关 usage）；独立协议探测额外输入 117、输出 221。
- 原始＋修订思考 sidecar **106 条全部非空**；思考正文从未进入 `messages`。
- 累计调用上限 110，跨正式批次和补采共享同一个请求账本，失败／重试也计入。它是**调用次数上限，不是美元熔断**。
- 网关没有返回 `usage.cost` 或单独 reasoning-token 计费细项，**实付金额未知**，不套用官方价格冒充网关实付。

## 五、学生输入与训练兼容性

- Qwen3-VL-4B tokenizer 本地 CPU 加载，`chatfmt` 为唯一模板入口，未下载权重。
- 原题输入 **332–380 token**；最终完整 SFT 样本 **364–454 token**，监督区间 **9–87 token**。
- 使用实际 `s5_train_spike.encode_sft(max_len=0)` 验证：历史 label 全 `-100`，仅最后 assistant（含结束符）监督；**不截断**。
- 最终 100 个 ID 唯一，25 个 slug 组，clean 无残留软警告；`s5_data.is_training_eligible` **100/100**。
- 现有 deterministic 按 slug 分组切分单独对此批得到 **80 train／20 holdout**，四问法不跨组泄露。这是 CPU 切分核查，**未启动训练**。
- 未把 batch4 自动加入 `--claude` 默认三批列表；未来需显式 `--data` 指定并重新核对混合语料配比与 split。

## 六、验证与未完成项

- 最终相关 CPU 回归 **84 passed**（8 个测试文件）；测试覆盖新题结构、配比、末题不泄完整答案、修订新 ID／原题不变、模型回显、思考隔离、失败不入 raw、账本累计上限、重试计数、断点配置 hash、复核 hash／不可覆盖结构错误和训练接口。初次加入 mock 请求测试的运行达到 120 秒超时，诊断后同组完整重跑通过（145.25 秒），未把超时当通过。
- 本轮全量 GPU 测试未执行：预检查 GPU 40% 利用率、3436 MiB、`clocks.sm=1110 MHz`，发现 Roblox 等图形进程，遵守不抢显存规则。
- 没有本地模型加载、训练、checkpoint 修改、4o 训练对照或 gold 重测；**收益待训练 A/B 实测**。
- 这批扩大的是行为面，不是长上下文压力：历史短、25 场景四问法仍同组相关，不能声称已覆盖 D39 的 ≥16 条干扰或 D58 的长历史困难终测。
- 个别回应仍有提醒式模板、结尾追问和项目符号；结构/语义验收不等于聊天听感最优。

## 七、产物与复现

- `src/s5_mem_seeds4.py`：原始 100 spec＋6 个独立修订 spec。
- `src/s5_distill_mem4.py`：原生 Messages、high 请求、累计账本、有界调用、配置 hash 断点。
- `src/s5_clean_mem4.py`：按正文 hash 的语义复核＋旧启发式＋多组 rubric，修订替换时防止原条目同时入 clean。
- `tests/test_s5_mem_seeds4.py`、`tests/test_s5_distill_mem4.py`、`tests/test_s5_clean_mem4.py`。
- `reports/s5-claude-batch4-cleaning.json`：106 原始／100 合格，拒收列表和原始标记保留。
- `data/s5-samples/batch4-claude-{raw,reasoning,requests,semantic-review,scored,clean}.jsonl`。
- `data/s5-samples/batch4-claude-repair-{raw,reasoning,semantic-review}.jsonl`。
- 数据／思考段／密钥仍 gitignored；没有 commit/push。

复现：先为每次调用设置 AGENTS.md 的项目缓存环境；使用项目 Python。生成入口已满时按配置 hash 跳过，不再付费；清洗使用 `src/s5_clean_mem4.py --with-repairs`。单次新增量由 `--limit` 控制（在过滤已完成 ID 后应用），总请求数由 `--max-requests` 控制。
