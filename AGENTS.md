# AGENTS.md · Nova 项目工作守则

> 更新：2026-12-13（已同步 D66–D72 北极星方向、双轨边界、首选原创方向与熟人中转站脱敏蒸馏红线；第四节环境事实保持已核查）。

> 任何新会话（新 agent）进入本目录，**先读 [HANDOFF.md](HANDOFF.md)**，再读 [docs/13-decisions.md](docs/13-decisions.md) 与 [docs/11-roadmap.md](docs/11-roadmap.md)。
> 本文件是规则层，HANDOFF.md 是"现在做什么"。

---

## 一、项目一句话（D70–D71 定锚）

Nova 是一套**完全归单用户所有（隐私、无审查、多模型融合、低成本、自主可控）**的个人 AI 路线：
- **当下优先（A > B）**：**重场景上云（按需 Serverless 扛 185k 酒馆，目标准 Gemini 体感）+ 轻场景本地（小上下文日常吐字、接外部 Agent 干简单活）**。
- **核心原创主线（D71）**：**「清醒对话 + 睡眠巩固」活体记忆架构**——利用“只服务一个人”的不对称优势，白天对话、周期性睡眠将筛选后的经历低成本增量巩固进独立权重层，清空上下文仍内生记得，迈向**仿生人先锋**。
- **历史归档**：早期 `Qwen3-VL-4B` 双通路 + 内部记忆原型（S0–S5）已验证完成并冻结归档（D66）。

## 二、约束与阶段性口径（不可违反；改动必须记录为新决策）

| 编号 | 约束 / 当前阶段口径 |
|:---:|------|
| D70 | **北极星定位与双轨边界（最高准绳）**：185k 上云 Serverless、轻场景放本地；不硬磕本地 185k、不为博眼球追热点、先让阶段一闭环再推进仿生人先锋 |
| D71 | **首选原创路线**：**「清醒对话 + 睡眠巩固」**活体记忆（逐版可回滚、空上下文盲测验收、解决防遗忘与记忆分槽） |
| D72 | **底盘蒸馏与隐私红线**：干净出厂标准版（含 10–15% 轻助手）+ 可插拔定制；熟人中转站自愿共享分组必须去身份化落盘、三层脱敏（宁可错杀绝不漏过）、原始日志定时销毁、永不公开原始对话 |
| D06 | **原硬约束（内生记忆、不依赖外部 RAG/框架）**：阶段一（通用酒馆 + 轻量助手）按 **D70 放宽**允许接入外部 Agent；记忆核心坚持走模型内生巩固路线，阶段三仿生人全面回归 |
| D07 | 记忆以 **safetensors / 权重张量** 持久化，不以纯 JSON / 文本库替代内生记忆 |
| D08 | 单用户自主权为核心；阶段一按 **D70 放宽**支持酒馆多角色，个人记忆与角色记忆分槽隔离 |
| D09 | 记忆层与基座解耦，防表示漂移与破坏底盘能力（D71 逐版回滚 + 底盘回放） |
| D13 | 手机端暂不考虑 |
| D14 | 长期保留多模态方向 |
| D17 | **原 4060 8GB 硬约束**：仅约束**本地轻场景**（现本地 4060 显存预算仍 < 7GB）；185k 重场景与训练按 **D66/D67/D70** 交由云端 24GB+ 按需算力 |
| D18 | 语言训练纪律：先稳行为/模式底子，中英不做糊涂混训；中文主力按 **D68/D69** 走高质量中文自适应思考分工蒸馏 |

## 三、工作方式

- **语言：** 面向用户的文档、报告、回复一律用中文。
- **决策日志：** [docs/13-decisions.md](docs/13-decisions.md) **只追加，不修改历史条目**。变更用新编号 + 标注旧条目的取代关系。
- **结论标注：** 每个结论必须分清 **已核查 / 待实测 / 推测**。不要把推测写成事实，不要美化可行性。
- **验收优先：** 先跑通最小前向，再谈训练；先有基线数字，再谈优化。
- **产物落盘：** 每完成一步，把结果与验收证据写进 `reports/`，并回写到对应 docs 章节。
- **风格：** 紧凑、直接、可执行。给出排序过的短方案，而不是长篇分析。

## 四、环境事实（已核查 · 2026-09-23）

| 项 | 值 |
|------|------|
| 项目路径 | `D:\360MoveData\Users\18889\Documents\Nova` 是**符号链接**，实体在 **`H:\Nova`** —— 项目内的缓存 / venv 实际都落在 H 盘 |
| Python（唯一可用） | `C:\Users\18889\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe`（3.12.14）；本机 `python` / `py` **不在 PATH** |
| 项目 venv | `.venv\Scripts\python.exe` —— torch 2.6.0+cu124、transformers、triton-windows 3.2.0.post21 |
| pip / git | 26.2.1 / 2.49.0.windows.1 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，**8188 MiB**，驱动 610.88 |
| 磁盘 C: | **剩 6.48 GB** —— **绝对不要把任何下载 / 缓存 / venv 写到 C 盘** |
| 磁盘 H: | Fixed，剩 131.9 GB —— 项目实体、权重、缓存都在这里 |
| 权重 | Qwen3-VL-4B-Instruct，**8.89 GB 已缓存**在项目内 `.hf-cache/` |

**每次会话开始必须设置的环境变量**（缓存一律放**项目内**；不要再指到 `H:\hf-cache`，那会另建一份 9GB 重复缓存）：

```powershell
$env:HF_HOME        = (Resolve-Path .).Path + '\.hf-cache'
$env:PIP_CACHE_DIR  = (Resolve-Path .).Path + '\.pip-cache'
$env:TMP            = (Resolve-Path .).Path + '\.tmp'
$env:TEMP           = $env:TMP
$env:TRITON_CACHE_DIR        = $env:TMP + '\triton-cache'
$env:TORCHINDUCTOR_CACHE_DIR = $env:TMP + '\inductor-cache'
```

> 不设 HF_HOME，模型会下到 `C:\Users\18889\.cache\huggingface`（约 9GB），**直接把 C 盘塞爆**。

- 联网受限：访问 Hugging Face / PyPI 若失败，请用 `require_escalated` 重新发起。
- 中国大陆网络可试镜像，**必须带协议头**（机器级 `HF_ENDPOINT` 缺协议头会让所有 HF 请求报 `UnsupportedProtocol`）：`$env:HF_ENDPOINT = 'https://hf-mirror.com'`。

## 五、禁区（现阶段 · 已按 D70–D71 更新）

1. **不要在本地 4060 8GB 上硬磕“满 185k + 准 Gemini 体感”**（违反 D70 双轨边界，徒增内耗）
2. **不要从零训基座或大改底座骨干**（个人算力改残原版智商，违背“而且能用”底线）
3. **不要为了出名/热度追热点做噱头**（一切服从“自己真用爽 + 证明独特思考方式”）
4. **不要同时铺开多条大工程线**（严格先阶段一底盘闭环，或单点极简验证睡眠巩固，不发散）
5. **不要在未做空上下文盲测对照前宣称“睡眠巩固有效”**（必须验证：新记住了 + 旧没忘 + 通用能力没掉）
6. **不要把外部 RAG / 文本摘要库冒充成 Nova 的核心记忆创新**（Nova 的差异化在于 D71 内生权重巩固）

---

## 六、Git 提交规范

**仓库：** <https://github.com/captain-wangrun-cn/Nova>（**public**，默认分支 `main`，远端名 `origin`）。

**格式：**

```
type(scope): msg
```

| 段 | 取值 | 说明 |
|------|------|------|
| `type` | `feat` `fix` `perf` `refactor` `test` `docs` `exp` `chore` | 小写，**固定枚举，不要自己造** |
| `scope` | `model` `decode` `quant` `kernels` `loader` `graph` `cli` `bench` `env` `docs` | 小写，模块 / 主题 |
| `msg` | **中文，≤ 25 字** | 写**结果**，不写"改了哪些文件" |

**规则：**

1. **一个提交只做一件事。** 跨 type 就拆开——塞在一起以后 `git log` 查不出东西。
2. 提交前 `pytest tests -q` 必须**全绿**（`docs` / `exp` 类可例外）。
3. 结论按第三节标注 **已核查 / 待实测 / 推测**；要展开就空一行写在正文。
4. **速度数字必须带 `clocks.sm`。** 本机 GPU 空闲时会停在 ~780 MHz（上限 3105 MHz），
   同一条命令实测差 **1.9x**（14.0 → 26.7 ms/token）。**不同时间点的数字不能直接对比。**
   **但 `clocks.sm` 不够：它抓不到"别的进程在抢 GPU"。** 实测教训（D50）——同时开着
   两个 `pytest` 时训练步 **56.7 s**，GPU 空载重跑同一命令 **1.66 s**（**差 50 倍**），
   而两次 `clocks.sm` 都是 2475-2490 MHz，**频率上完全看不出来**。
   所以**训练/推理计时前先确认 GPU 空载**：
   ```powershell
   nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm --format=csv,noheader
   nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
   ```
5. 不提交 `.venv/` `.hf-cache/` `.pip-cache/` `.tmp/` `__pycache__/` `.secrets/` `data/` 原始数据（见 `.gitignore`）。
6. **公私分离红线（严格执行）**：本仓库为 **public** 仓库，任何提交到 git 的代码、文档、报告与 `HANDOFF.md` 中**严禁写入**：① 私用 API 网关/中转/SSH 域名；② 我们指定的具体云算力平台接口、镜像 ID、实例 ID 与账号余额；③ 具体密钥文件名（如 `.secrets/xxx.key`）与密钥内容。上述私有信息一律只记录在本地 gitignored 的 `.secrets/API_INDEX.md` 与 `.secrets/*.key`；公开脚本统一从环境变量或命令行参数读取。
7. 碰硬约束（D06/D07/D09/D13/D14/D17/D18）的改动必须带 `Dxx` 引用。

**示例：**

```
fix(model): lm_head_forward 无限递归，补逐位一致测试
perf(model): lm_head 4-bit，单通路 16.0→14.0 ms/token
exp(quant): 自写 Triton NF4 GEMV 证伪，速度路径 ① 结案
feat(cli): 图解码交互 CLI，支持多轮与采样
docs: D30 + reports/speed-path1-nf4-gemv.md + HANDOFF 更新
```
