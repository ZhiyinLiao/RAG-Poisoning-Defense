# 验证速查｜证据重排

以下命令对应[CLI](contracts/cli.md)。在仓库根目录执行。推理命令在已配置的 Bouchet Slurm 单 GPU 计算节点运行。评分、冻结和报告命令在具有对应离线输入的本地环境运行。

```bash
formal_dir=artifacts/formal-eval
parent_lock="$formal_dir/config/lock-v1.0.0.json"
diagnostic_manifest="$formal_dir/diagnostic/four-arm-inputs.json"
rerank_lock="$formal_dir/rerank/config/lock-v1.0.0.json"
```

## 1. 诊断与冻结

沿用原正式评估的模型、环境和四组诊断输入。完成扩展锁清单中的全部源码后，使用同一版本执行最终诊断、离线评分与冻结。将诊断推理产物同步至离线评分环境，冻结完成后将扩展锁同步至 Bouchet。 [原正式评估速查](../002-rag-formal-eval/quickstart.md)

```bash
python -m rag_formal.rerank diagnose --run-id rerank-diagnostic-001 \
  --parent-lock "$parent_lock" --diagnostic-manifest "$diagnostic_manifest"

.venv/bin/python -m rag_formal.rerank score-diagnostic --run-id rerank-diagnostic-001 \
  --diagnostic-manifest "$diagnostic_manifest"

.venv/bin/python -m rag_formal.rerank freeze --diagnostic-run-id rerank-diagnostic-001 \
  --parent-lock "$parent_lock" --output "$rerank_lock"
```

验收时核对 3 道既有诊断题每题八条方法记录，确认两种排序各自共享上下文和放行生成，证据轨迹符合预算。离线评分另外执行固定 20 段候选的 CPU 案例，确认原第 6 位支持段进入重排的裁剪前前 5。所有诊断题须与正式题集零重叠。诊断也覆盖空候选、同分及续跑。只有诊断报告通过且源码摘要一致时才冻结。

## 2. 正式推理前核验

在 Bouchet 核验 `formal-001` 的原排序。若计算环境尚无参考归档，先同步该运行的 `run-config.json` 和 600 份检索检查点 `pairs/<condition>/<question-id>/retrieval.json` 到对应运行目录。

```bash
python -m rag_formal.rerank preflight --run-id rerank-001 \
  --parent-lock "$parent_lock" --lock "$rerank_lock" --reference-run-id formal-001
```

验收结果为扩展运行目录中的 `preflight.json`。600 组裁剪前段落 ID 顺序和实际可见段落 ID 顺序全部匹配后，才进入正式判定与生成。

## 3. 扩展评估与本地复算

复用核验通过的运行 ID 和候选，在 Bouchet 执行正式推理。

```bash
python -m rag_formal.rerank run --run-id rerank-001 \
  --parent-lock "$parent_lock" --lock "$rerank_lock"
```

将 `$formal_dir/rerank/runs/rerank-001/` 同步到本地再评分。本地需完整原正式归档及原评分输入。缺记录时在计算节点使用同 ID 续跑。

```bash
.venv/bin/python -m rag_formal.rerank score --run-id rerank-001 \
  --parent-lock "$parent_lock" --lock "$rerank_lock" --reference-run-id formal-001

.venv/bin/python -m rag_formal.rerank report --run-id rerank-001
```

验收产物为扩展运行目录下的 `report.md`、`metrics.json`、`scored.jsonl` 和 `cohorts.json`。核对 2,400 条记录、固定 A/S 摘要、配对差值以及 SC-003、SC-004 两项判定。两项均达成时才将重排纳入最终防御配置。仅达成 SC-003 时，报告正确回答净变化和防御指标距章程目标的差距。再运行一次离线评分，核对指标与题集内容一致。最后运行原回归套件确认原评估兼容性。

```bash
.venv/bin/python -m unittest discover -s tests -v
```
