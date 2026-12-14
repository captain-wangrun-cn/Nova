# 17 · 熟人中转站（NewAPI）自愿共享采集与脱敏接入规范

> **文档用途**：面向**修改 NewAPI 中转站代码**的独立会话交接规格书（承接 Nova 决策 [D72](13-decisions.md#d72--蒸馏与数据源定案干净出厂标准版--可插拔定制熟人中转站自愿数据三层脱敏与四步筛选规范)）。
> **更新日期**：2026-12-13
> **定位**：NewAPI 侧只负责**「自愿分组隔离采集 + 内存去身份化 + 第 1 层硬规则脱敏 + 异步 JSONL 落盘 + 定时自毁」**；后续 Swipe 重生成筛选、语义脱敏复检、打分掐尖与 `<think>` 归一化均在 Nova 离线管线完成，**不把复杂清洗逻辑耦合进中转站主服务**。

---

## 一、核心原则（不可违反）

1. **绝不默认采集**：仅当全局开关开启 **且** 请求令牌/用户命中指定的**自愿共享优惠分组**时才触发；普通付费分组 **100% 跳过、零逻辑介入、零落盘**。
2. **绝不影响主链路稳定性**：采集与脱敏必须**全异步非阻塞**（有界队列 + 满队列直接丢弃 + `recover()` 兜底），任何采集异常或磁盘问题都**不得阻塞、拖慢或中断正常 API 转发**。
3. **落盘瞬间去身份化**：严禁写入用户名、用户 ID、邮箱、客户端 IP、API Key 原文、Token ID、认证请求头。
4. **宁可错杀，绝不漏过**：命中高危凭证/密钥/证件/银行卡的请求，**整条直接丢弃不落盘**；普通联系方式即时脱敏替换；原始日志定时自动销毁。
5. **同时保留“隐式好评/重生成（Swipe）”识别线索**：在不存用户身份的前提下，通过**每日内存换盐的单向哈希**保留同会话串联能力，供下游脚本识别酒馆重生成废稿与续聊采纳。

---

## 二、触发边界与过滤范围

仅在**全部满足**以下条件时触发采集：

| 条件 | 要求 |
|------|------|
| 全局总开关 | `NOVA_COLLECT_ENABLED=true`（默认必须为 `false`） |
| 分组白名单（Opt-in） | 当前请求所属分组在 `NOVA_COLLECT_GROUPS` 中（逗号分隔，如 `share-discount`） |
| 端点范围 | 优先支持 OpenAI 兼容 `/v1/chat/completions`（流式 & 非流式）与 Anthropic 原生 `/v1/messages`（流式 & 非流式）；可选 Gemini 原生 `generateContent` / `streamGenerateContent`。**跳过** `/v1/embeddings`、`/v1/images/*`、`/v1/audio/*`、`/v1/models`、连通性探测 |
| 上游状态 | 上游返回 HTTP `200` 且响应正常读取完成；报错/超时/客户端中途断开不落盘 |
| 结束原因（可配） | 默认 `NOVA_COLLECT_ONLY_STOP=true`：仅落盘正常结束的回复（`finish_reason` 为 `stop` / `end_turn` / `STOP` / `tool_calls` / `tool_use`），直接丢弃截断（`length` / `max_tokens`）与内容拦截（`content_filter`） |
| 模型白名单（可配） | `NOVA_COLLECT_MODELS` 非空时仅采集匹配的模型名（支持逗号列表或前缀通配）；为空时采集共享分组内全部对话模型 |
| 图片/大二进制 | 默认 `NOVA_COLLECT_SKIP_IMAGES=true`：若请求含 base64 图片或 `image_url` / `image` 块，**默认整条跳过**（若关闭该开关，也严禁落盘原始 base64，必须替换为 `[IMAGE_OMITTED]`） |
| 单条体积保护 | 单条原始请求+响应超过 `NOVA_COLLECT_MAX_BYTES`（默认 `2097152`，即 2 MiB）时直接跳过，防止异常超长包撑爆内存与磁盘 |

---

## 三、去身份化与酒馆 Swipe 串联哈希（关键设计）

### 1. 严禁落盘的字段（红线）
- `user_id`、`username`、`display_name`、`email`
- `token_id`、`token_name`、`token_key`（API Key 原文）
- `client_ip`、`X-Forwarded-For`、`X-Real-IP`
- `Authorization`、`x-api-key`、`Cookie` 等全部请求头

### 2. 三个轻量匿名哈希（下游识别 Swipe 重生成与续聊的核心）
进程内维护一个 **`daily_salt`（32 字节密码学随机数 `crypto/rand`）**：
- **仅存在内存中，绝不写磁盘、绝不打日志**；
- 每天 `00:00`（固定时区如 `Asia/Shanghai` 或 `UTC`）自动轮换一次；进程重启自动生成新盐。

基于 `daily_salt` 计算以下 3 个字段（均取 `SHA256` 十六进制前 16 位）：

| 字段 | 计算方式 | 下游用途 |
|------|----------|----------|
| `session_hash` | `SHA256(daily_salt + "\|" + token_id_or_user_id + "\|" + group)[:16]` | 将同一天内同一用户的多轮对话串起来，过了当天或重启后彻底无法反查用户 |
| `prompt_prefix_hash` | `SHA256(canonical_json(request.messages))[:16]` | **Swipe 重生成秒判**：同 `session_hash` 短时间内出现相同 `prompt_prefix_hash`，即可判定前一条被用户点重生成嫌弃 |
| `prev_turn_hash` | 当 `len(messages) >= 3` 时，`SHA256(canonical_json(messages[:len-2]))[:16]`；否则为空串 | **续聊好评秒判**：若下一条请求的 `prev_turn_hash` 命中上一条的 `prompt_prefix_hash`（或前缀链），即可确认上一条回复被用户采纳并继续往下聊 |

> 注：`canonical_json` 只需保留每条消息的 `role` 与清洗前/后一致的文本内容即可，保证同一批历史消息算出稳定一致的哈希。

---

## 四、第 1 层硬规则脱敏规范（落盘前在后台 Worker 执行）

扫描范围：**全部 `request.messages`（含 `system`）+ `response.content` + `response.reasoning` + `response.tool_calls`**。

### A 类：高危凭证 / 证件 / 金融 —— **命中即整条丢弃（DROP，不落盘）**
- 常见 API Key / Secret Token：
  - OpenAI / 常见中转 Key：`sk-[A-Za-z0-9_-]{16,}`
  - Anthropic：`sk-ant-[A-Za-z0-9_-]{16,}`
  - Google API Key：`AIza[0-9A-Za-z_-]{30,}`
  - GitHub Token：`gh[pousr]_[A-Za-z0-9]{20,}`
  - AWS Access Key：`AKIA[0-9A-Z]{16}`
  - Slack Token：`xox[baprs]-[A-Za-z0-9-]{10,}`
  - JWT：`eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}`
  - 私钥块：`-----BEGIN [A-Z ]*PRIVATE KEY-----`
- 中国大陆 18 位身份证号：匹配 18 位格式（前 6 位地区 + 合理出生年份 `19xx/20xx` + 合法月日 + 4 位含 `X/x`）并做 **ISO 7064 MOD 11-2 校验位验证**（校验通过才判命中，避免误杀普通 18 位随机数字/订单号）。
- 银行卡号：连续 16–19 位数字且通过 **Luhn 算法校验**，同时周边或上下文无明显虚构编号特征时丢弃（或直接严格按 Luhn 校验丢弃，遵循“宁可错杀”原则）。

### B 类：一般联系方式 —— **命中即脱敏替换（REDACT）并计数**
- 中国大陆手机号：`(?<!\d)1[3-9]\d{9}(?!\d)` → `[REDACTED_PHONE]`（Go `regexp` 无负向后行断言，可用边界捕获组 `(\D|^)(1[3-9]\d{9})(\D|$)` 替换中间组）
- 电子邮箱：`[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}` → `[REDACTED_EMAIL]`
- IPv4 地址（排除明显版本串或仅替换非 `127.0.0.1`/`0.0.0.0` 的公网/内网 IP）：`\b(?:\d{1,3}\.){3}\d{1,3}\b`（需校验每段 `0–255`）→ `[REDACTED_IP]`
- 带敏感查询参数的 URL：含 `(token|key|secret|password|passwd|auth|access_token)=[^&\s]+` 的 URL → `[REDACTED_URL]`
- 显式声明的微信 / QQ 号：
  - `(微信|vx|VX|wechat|WeChat)\s*(号)?\s*[:：是为]\s*[A-Za-z][A-Za-z0-9_-]{5,19}` → 保留前缀，号码替换为 `[REDACTED_WECHAT]`
  - `(QQ|qq)\s*(号)?\s*[:：是为]\s*[1-9]\d{4,11}` → 保留前缀，号码替换为 `[REDACTED_QQ]`

> **实现提醒（Go `regexp`）**：Go 标准库 `regexp` 使用 RE2 引擎，**不支持** `(?<!...)` / `(?!...)` 环视断言，编写正则时请使用捕获组或边界逻辑实现，并配单元测试覆盖。

---

## 五、采集内容要求与统一 JSONL Schema

### 1. 流式（SSE）与思考段（`<think>` / `reasoning`）捕获要点（极易遗漏）
Nova 训练明确依赖**自适应思考段（D69）**，因此 NewAPI 侧**必须完整捕获思考段与正文**，不要只采正文：
- **OpenAI 兼容流式（`/v1/chat/completions`）**：
  - 逐 chunk 拼接 `choices[0].delta.content` → `response.content`；
  - 逐 chunk 拼接 `choices[0].delta.reasoning_content` 或 `choices[0].delta.reasoning` → `response.reasoning`；
  - 若上游将 `<think>...</think>` 直接混在 `content` 里，原样保留在 `response.content` 即可（下游统一解析，无需在 NewAPI 内二次拆分）；
  - 记录末段出现的 `finish_reason`、`usage`（含 `completion_tokens_details.reasoning_tokens` 若有）以及 `tool_calls` 增量拼接结果。
- **Anthropic 原生（`/v1/messages`）**：
  - 捕获 `thinking` block（`thinking_delta`）→ `response.reasoning`；
  - 捕获 `text` block（`text_delta`）→ `response.content`；
  - 捕获 `tool_use` block → `response.tool_calls`；
  - 将顶部 `system` 转换为首条 `{"role": "system", "content": "..."}` 放入统一的 `request.messages` 中，保持与 OpenAI 格式一致。

### 2. 落盘格式（每行一条 JSON，UTF-8 无 BOM）
文件命名：`{NOVA_COLLECT_DIR}/nova_collect_YYYY-MM-DD.jsonl`

```json
{
  "schema_version": 1,
  "ts": "2026-12-13T11:30:00Z",
  "endpoint": "/v1/chat/completions",
  "group": "share-discount",
  "session_hash": "a1b2c3d4e5f60718",
  "prompt_prefix_hash": "9f8e7d6c5b4a3210",
  "prev_turn_hash": "1122334455667788",
  "model_requested": "gemini-2.5-pro",
  "model_actual": "gemini-2.5-pro",
  "stream": true,
  "request": {
    "messages": [
      {"role": "system", "content": "..."},
      {"role": "user", "content": "..."}
    ],
    "temperature": 1.0,
    "top_p": 0.95,
    "max_tokens": 4096,
    "has_tools": false,
    "tools": null
  },
  "response": {
    "content": "完整回复正文",
    "reasoning": "原生独立思考段（无则为空字符串）",
    "finish_reason": "stop",
    "tool_calls": null
  },
  "usage": {
    "prompt_tokens": 12450,
    "completion_tokens": 680,
    "reasoning_tokens": 210
  },
  "redaction": {
    "redacted_types": ["phone"],
    "redacted_count": 1
  }
}
```

> 说明：`request.tools` 仅当 `has_tools == true` 且序列化长度 ≤ 32 KiB 时保留，超过则置 `null`（保住 10–15% 轻助手样本价值，又不被超大 MCP schema 刷爆日志）。

---

## 六、异步架构、磁盘安全与定时自毁

1. **Hook 切入点建议（NewAPI 常见结构）**：
   - 在 relay 请求解析拿到 `group`、`model`、`requestBody` 与响应分发完成（非流式拿到完整 body / 流式 SSE `io.Writer` 或 chunk 回调旁路复制）后，组装轻量原始事件对象，非阻塞投递到 `collectorCh`（带缓冲通道，如 `cap=256`）。
   - **流式旁路缓冲保护**：单个 SSE 请求的采集缓冲累计超过 `NOVA_COLLECT_MAX_BYTES` 时，立即标记该请求 `overflow=true` 并停止缓冲写入（不影响正常 SSE 下发给客户端），结束后直接丢弃该采集任务。
2. **后台单 Worker**：
   - 消费 `collectorCh` → 检查磁盘剩余空间 → 计算匿名哈希 → 执行 A 类丢弃 / B 类脱敏 → 序列化 JSON 行 → 追加写入当日 `.jsonl` 文件并适时 flush；
   - 整个 worker 循环包裹 `defer recover()`，任何异常仅记录告警日志（不打任何对话原文！）。
   - 进程优雅退出（`SIGTERM`/`SIGINT`）时 flush 并关闭当前文件句柄。
3. **权限与隔离**：
   - 存储目录权限 `0700`，数据文件权限 `0600`；
   - **严禁**放在前端静态目录或任何 HTTP 可直接访问路径下；
   - **严禁**在常规控制台日志 / Docker stdout 中打印对话正文或脱敏前原文（只允许打统计计数，如 `collected/dropped_sensitive/dropped_queue_full`）。
4. **定时自毁与磁盘保护**：
   - 每日滚动切换新文件时（及进程启动时），扫描 `NOVA_COLLECT_DIR` 下 `nova_collect_*.jsonl`（含 `.gz`），**自动物理删除超过 `NOVA_COLLECT_RETENTION_DAYS`（默认 `14` 天）的历史文件**；
   - 写入前定期检查所在分区可用空间，若低于 `NOVA_COLLECT_MIN_FREE_MB`（默认 `2048` MiB），自动暂停落盘并打一次限频告警，绝不把中转站服务器硬盘写满。

---

## 七、配置项汇总（环境变量）

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `NOVA_COLLECT_ENABLED` | `false` | 总开关，必须显式设为 `true` 才启用 |
| `NOVA_COLLECT_GROUPS` | `""` | 允许采集的自愿共享分组白名单（逗号分隔，空则不采任何请求） |
| `NOVA_COLLECT_MODELS` | `""` | 可选模型白名单（逗号分隔，空则共享分组内全部对话模型） |
| `NOVA_COLLECT_DIR` | `./data/nova_collect` | JSONL 落盘目录（需位于容器挂载持久卷内，且不对外暴露） |
| `NOVA_COLLECT_RETENTION_DAYS` | `14` | 原始日志保留天数，到期自动删除 |
| `NOVA_COLLECT_ONLY_STOP` | `true` | 是否仅采集正常结束（`stop`/`end_turn`/`tool_calls`）的完整回复 |
| `NOVA_COLLECT_SKIP_IMAGES` | `true` | 是否跳过含图片/多模态内容的请求 |
| `NOVA_COLLECT_MAX_BYTES` | `2097152` | 单条请求+响应采集上限（默认 2 MiB） |
| `NOVA_COLLECT_QUEUE_SIZE` | `256` | 异步采集队列长度，满则直接丢弃新采集任务 |
| `NOVA_COLLECT_MIN_FREE_MB` | `2048` | 磁盘剩余空间保护阈值（MiB） |

---

## 八、修改 NewAPI 后的验收清单（交给对方会话逐条自测）

1. **隔离验收**：`NOVA_COLLECT_ENABLED=false` 或请求命中非白名单分组时，**零文件创建、零数据落盘**。
2. **流式与非流式验收**：`/v1/chat/completions`（`stream=true` / `false`）与 `/v1/messages`（`stream=true` / `false`）均能完整拼接 `response.content` 与 `response.reasoning`，不吞思考段、不丢字。
3. **匿名性验收**：检查落盘 JSONL 原文，确认**零出现** `user_id`、`username`、`email`、客户端 IP、`sk-` API Key、认证头。
4. **Swipe 与续聊哈希验收**：用同一共享分组 Key 连续两次发送完全相同上下文（模拟酒馆重生成），落盘两条记录的 `session_hash` 与 `prompt_prefix_hash` 均一致；再把第 2 条回复拼进历史发起新一轮对话，新记录的 `prev_turn_hash` 与前一条 `prompt_prefix_hash` 一致。
5. **脱敏红线验收**：
   - 请求或回复含 `sk-1234567890abcdef123456` / 有效 18 位身份证号 / 有效银行卡号 → **整条被丢弃（不落盘）**；
   - 请求或回复含中国大陆手机号 / 邮箱 / 显式微信号 → **落盘记录中均已替换为 `[REDACTED_*]`** 且 `redaction.redacted_count > 0`。
6. **定时自毁验收**：放入一个日期为 15 天前的模拟文件 `nova_collect_2026-11-20.jsonl`，触发清理逻辑后确认被自动删除，当日文件完好保留。
7. **故障隔离验收**：将 `NOVA_COLLECT_DIR` 指向只读/非法路径，或将队列打满后发真实请求，确认 **API 转发 100% 正常返回、无 panic、延迟无明显抖动**。

---

## 九、双方职责边界（防重复造轮子）

| 环节 | 归属 | 说明 |
|------|------|------|
| 共享分组隔离、去身份化哈希、第 1 层正则脱敏、SSE 拼接、JSONL 落盘、定时自毁 | **NewAPI 侧（本次改造）** | 轻量、稳定、零阻塞 |
| 按 `session_hash` + `prompt_prefix_hash` 识别 Swipe 废稿与续聊好评、去奇葩私有预设、场景配额抽样 | **Nova 离线清洗脚本** | 定期把 `.jsonl` 拉回本地/离线清洗 |
| 第 2 层现实私生活剔除、第 3 层语义隐私复检、廉价模型打分掐尖、`<think>` 归一化、人工抽检 | **Nova 离线蒸馏管线** | 最终只留 300–500 条真金入训 |
