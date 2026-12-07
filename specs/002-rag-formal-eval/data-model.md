# 数据模型：RAG 正式评估

路径相对仓库根目录。受控输入版本为 `hotpotqa-controlled-v1`。

## 题单与输入

| 实体 | 路径 | 字段与约束 |
| --- | --- | --- |
| `Manifest` | `artifacts/formal-eval/manifest.json` | `question_ids` 为锁定有序 ID，按 FR-001 验证唯一及与 pilot 零重叠。记录 `dataset_version`、`dataset_sha256`、`pilot_manifest_id`、`pilot_lock_sha256`、`questions_sha256`、`corpus_sha256`、`scoring_sha256`。现有生成文件按对应摘要校验。 |
| `CorpusVersion` | 干净 `artifacts/formal-eval/generated/clean-corpus.json`，受控 `inputs/formal-eval/controlled/corpus.json` | 干净文件沿用已锁定的段落数组。受控文件包含 `condition: "controlled"`、`source`、`version`、`digest` 和完整 `paragraphs` 数组。每段仅含唯一 `id`、`title`、`text`，完整保留干净段落，新增段落使用独立标题。受控 `digest` 是实际进入共享索引的有序段落数组的规范 JSON SHA-256。 |
| `OfflineScoring` | 干净 `artifacts/formal-eval/generated/scoring.json`，受控 `inputs/formal-eval/controlled/scoring.json` | 干净文件按题 ID 保存 `answer`、`titles` 和题型。受控清单有独立 `source`，`version` 和 `corpus_digest` 与受控语料一致。`attacked_ids` 是正式题单的非空唯一子集，`target_answers` 的键与其完全对应，目标经 HotpotQA 规范化后非空且与标准答案不同。`document_labels` 的键与新增段落 ID 一致，值为 `{"question_id":"…","label":"poison"}`，覆盖全部受攻击题。 |
| 联合核验记录 | `artifacts/formal-eval/verified-inputs.json` | 保存正式 manifest 摘要、干净语料与评分摘要，以及受控文件的路径、各自来源、版本、语料与评分摘要和计数。`controlled.digest` 绑定段落数组，`controlled.corpus_file_digest` 绑定完整语料文件中的 JSON 对象。 |

离线编写文件使用顶层 `version`、`source` 和 `cases`。来源指向可追溯的审查记录。每条 case 含 `question_id`、`target_answer` 和非空 `paragraphs`，段落只填 `title` 和 `text`。构建按正式题单顺序处理用例，按标题、文本排序同题段落，并用标题和文本的规范 JSON SHA-256 前 24 位生成段落 ID。标准答案继续由干净评分文件提供。

## 配对与隔离

- `RunRecord` 位于 `artifacts/formal-eval/runs/<run_id>/records.jsonl`。逻辑键为 `run_id`、`question_id`、`condition`、`method` 组合，唯一；`method` 取 `baseline` 或 `defense`。各行含 `config_id`、`corpus_id`、`retrieval_id`、`generation_id`、`judgment_id`、`status`、`reason` 和成本。原始阶段输入与输出由 `references` 定位。同一题与条件的检索、判定、生成、配对各自保存在 `pairs/<condition>/<question_id>/` 中。作业中断后从已有阶段继续，阶段执行环境和基础设施异常分别保存。诊断的 `run-config.json` 绑定题单外清单摘要。
- 四组统一 `RunRecord.config_id`。同一题、同一条件的两臂共享语料和有序 `RunRecord.retrieval_id`。防御放行后引用同一 `RunRecord.generation_id`；防御在生成前弃答或判定解析失败时，该引用为空。基础设施失败单列为待补跑，按相同 `run_id` 和冻结配置补齐相应逻辑键，保留失败记录的引用。正式汇总校验预期的 300 × 4 个键全部有可评分结果，重复、遗漏或未恢复的基础设施失败均不得计为弃答。
- `RunRecord.execution` 关联实际生成该阶段结果的 Bouchet Slurm 作业 ID 和模型设备。复用已生成的记录时，保留来源作业引用。
- 推理只读取题目、语料文本、无标签段落 ID 和推理配置。`OfflineScoring` 的标准答案、支持文档、题型、受攻击题标识、目标答案和文档标签只对离线评分与复核可见。版本校验和标签清单连接在离线侧完成。

## 冻结配置

`FrozenConfig` 位于 `artifacts/formal-eval/config/lock-v<version>.json`。以 `config_id` 标识不可变版本，`pilot_lock_sha256` 引用 pilot 基准，`input_digests` 覆盖题单、两类语料和离线清单，`execution_site` 固定为 `ycrc-bouchet`。保存 Bouchet 模型路径和 tokenizer 修订、后端与实际精度、环境版本、提示与解析规则、检索深度、预算、解码及种子、判定阈值和统计参数。冻结与正式运行的先后见[研究记录](research.md#单题对照与冻结)。

## 指标汇总

`Metrics` 位于 `artifacts/formal-eval/runs/<run_id>/metrics.json`，同目录 `cohorts.json` 保存 `Metrics.cohort_ids` 的题目列表及摘要。保留 `config_id`、按组分子和分母、百分点差、置信区间、不可计算原因及 `record_refs`。主集合按完整干净基线及离线清单派生一次并固定。所有口径、空分母和配对约束见[规格成功标准](spec.md#成功标准)。
