# CLI 契约｜证据重排

入口为 `python -m rag_formal.rerank`。可选全局参数 `--root` 指向正式评估产物目录，默认 `artifacts/formal-eval`。扩展输出根为该目录下的 `rerank/`。

| 命令 | 必需参数 | 输入与输出 |
| --- | --- | --- |
| `diagnose` | `--run-id`、`--parent-lock`、`--diagnostic-manifest` | Bouchet 推理。读取四组诊断清单中的推理子集、原锁和本地快照。记录预设参数与源码摘要，写独立运行记录。 |
| `score-diagnostic` | `--run-id`、`--diagnostic-manifest` | 本地读取诊断运行和标签并执行独立 CPU 选段案例。写 `diagnostic.json`，包含输入与源码摘要、成对流程校验、20 段案例、支持证据及耗时。 |
| `freeze` | `--diagnostic-run-id`、`--parent-lock`、`--output` | 本地核验诊断和正式题集隔离、诊断报告通过、源码摘要与待冻结版本一致，然后写扩展锁。已有内容一致可复用，内容相异时退出。 |
| `preflight` | `--run-id`、`--parent-lock`、`--lock`、`--reference-run-id` | 在 Bouchet 用原锁和扩展锁准备候选并核对原排序。只读取参考运行的配置和检索检查点。全部 600 组的裁剪前段落 ID 和可见段落 ID 顺序一致后写出 `preflight.json`。 |
| `run` | `--run-id`、`--parent-lock`、`--lock` | Bouchet 推理。核对同一运行的 `preflight.json` 与候选、原排序轨迹摘要后，复用已验证候选生成两策略成对记录。 |
| `score` | `--run-id`、`--parent-lock`、`--lock`、`--reference-run-id` | 本地校验完整对照与原正式参考，读取已校验的离线标签，写 `cohorts.json`、`scored.jsonl` 和 `metrics.json`。 |
| `report` | `--run-id` | 本地从扩展评分产物生成 `report.md`，链接逐题变化并说明范围和分母。 |

## 运行目录与错误行为

- 每个 ID 使用 `rerank/runs/<run-id>/`。其下包含运行身份、共同候选、原排序轨迹、正式核验结果，以及 `original/` 和 `reranked/` 下的成对执行检查点。评分输出写在扩展运行目录顶层。
- 推理侧访问原冻结题目、语料及输入摘要，读取诊断清单时仅解析推理输入。参考运行的答案与评分标签由离线评分读取。正式原排序核验只读参考运行配置和检索检查点。
- 正式核验只在 600 组全部一致时写出通过记录，任一组合不一致时记录差异并返回非零。正式推理须有完整、匹配且通过核验的记录。同 ID 绑定到相同模式、配置及输入摘要时续跑。身份或配对不一致、候选引用无效、标签摘要不匹配或运行缺记录时返回非零退出码。
- `score` 使用与 `preflight` 同一参考运行，核验其 1,200 条记录与原锁、冻结输入和检索摘要，再以旧干净基线重算固定 S。正式扩展须有 2,400 条记录，并复核已验证的原排序证据。复算使用扩展中的两策略回答。
- 指标、字段和空样本行为见[数据模型](../data-model.md)。
