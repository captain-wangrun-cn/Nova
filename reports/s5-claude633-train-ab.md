# S5 Claude 633 条有效性训练与记忆 A/B（2026-10-18）

> **一句话结论：** 现有 Claude clean 数据可以完成训练前向/反向、checkpoint 保存和 held-out 记忆评测；但本次 10 步简单测试没有显示正确记忆行为改善，不能声称模型已经学会记忆。

## 一、执行范围

- 数据：三个现有 Claude clean 文件，共 **633 条**，未扩充数据。
- 分组：默认按 slug/题面组确定性切分，seed=`20261018`，holdout=`0.2`。
- 本次实际入口统计：训练 `485` 条，holdout `134` 条，训练侧排除 soft warning `14` 条。
- 训练：`2` 步 warmup + `10` 步优化；4-bit 基座冻结，只训练 `cross_blocks`；`cross_mode=predictive`，梯度检查点开启。
- 评测：32 条 held-out memory probes，各跑 `off/correct/swap`，base 与 trained 各 96 行。

## 二、训练与 checkpoint

产物：

- checkpoint：`.tmp/s5-eval/cross_blocks-claude633-test.pt`（约 630 MB）
- 训练 JSON：`.tmp/s5-eval/train-claude633-test.json`
- split manifest：`.tmp/s5-eval/train-manifest-claude633-test.json`

已核查：

| 项 | 结果 |
|---|---:|
| trainable params | 330,362,892 |
| loss first → last | 0.7799 → 0.1790 |
| `grad_none` | 0 |
| `base_grads` | 0 |
| `clocks.sm` | 2475–2490 MHz |
| peak allocated | **6.90 GiB** |
| peak reserved | **9.83 GiB** |

`peak allocated` 低于项目 7 GiB 预算，且 checkpoint 保存成功、加载校验路径可用；但 `peak reserved` 记录为 9.83 GiB，高于物理显存标称值，说明 allocator reserved 指标存在异常/风险。本次只能确认短程训练跑通，不能把它作为干净的显存安全结论；长上下文或更多步数仍不宜在本机扩大。

## 三、base/post 记忆 A/B

输出文件：

- base：`reports/s5-eval-mem-base-claude633-test.jsonl`
- trained：`reports/s5-eval-mem-post-claude633-test.jsonl`

每臂均为 96 行：`off=32`、`correct=32`、`swap=32`。`correct` 与 `swap` 的 `memory_used` 均为 32/32，说明记忆通路确实被调用。

| 条件 | base expected | trained expected | base forbidden | trained forbidden |
|---|---:|---:|---:|---:|
| off | 8/32 | 9/32 | 1/32 | 4/32 |
| correct | 14/32 | **7/32** | 2/32 | **5/32** |
| swap | 14/32 | **6/32** | 2/32 | **5/32** |

补充诊断：同一探针、同一条件下，base→trained 的归一化输出有 `95/96` 发生变化；这证明 checkpoint 改变了行为，但变化方向不是目标方向。

## 四、结论与边界

1. **已核查：** S5 训练入口能够使用 633 条 Claude clean 数据，完成反向传播并保存可加载 checkpoint。
2. **已核查：** 记忆 A/B 的 off/correct/swap 三条件全部执行，memory 使用状态符合预期。
3. **已核查：** 本次训练后 `correct` 命中从 14/32 降到 7/32，`swap` 命中从 14/32 降到 6/32，同时 forbidden 在 correct/swap 从 2/32 升到 5/32。
4. **结论：** 这次简单测试**未证明训练有效改善记忆行为**；短程 loss 下降不能替代行为指标。
5. **不做的事：** 不扩数据，不据此调参，不把 10 步结果当成正式质量训练结论。

## 五、回归测试

S5 专项测试：**23 passed**。

完整回归：**148 passed、1 failed**。唯一失败为既有 `tests/test_memory_prefetch.py::test_prefetch_range_matches_stream`：`SegmentPrefetcher.stream_into()` 在 `offset=13` 时与 `stream()` 产生不同字节序列。该失败与本次 S5 训练/A-B 无关，本次未修改 prefetch 模块。

## 六、复现命令

```powershell
& .\.venv\Scripts\python.exe src\s5_train_spike.py --claude --steps 10 --warmup 2 `
  --manifest .tmp\s5-eval\train-manifest-claude633-test.json `
  --ckpt .tmp\s5-eval\cross_blocks-claude633-test.pt `
  --out .tmp\s5-eval\train-claude633-test.json

& .\.venv\Scripts\python.exe src\s5_eval_mem.py --probes .tmp\s5-eval\memory-probes.jsonl `
  --out reports\s5-eval-mem-base-claude633-test.jsonl --paths 2

& .\.venv\Scripts\python.exe src\s5_eval_mem.py --probes .tmp\s5-eval\memory-probes.jsonl `
  --ckpt .tmp\s5-eval\cross_blocks-claude633-test.pt `
  --out reports\s5-eval-mem-post-claude633-test.jsonl --paths 2
```
