# 实施任务｜证据重排

**设计文档** [规格](spec.md) · [计划](plan.md) · [研究](research.md) · [数据模型](data-model.md) · [CLI 契约](contracts/cli.md) · [验证速查](quickstart.md)

## 格式与路径

每行包含任务编号、可选的并行标记、用户故事编号和仓库相对路径。标有 `[P]` 的任务可在其前置依赖完成后并行执行。

## 阶段 1 · 准备

- [X] T001 在 `rag_formal/rerank/__main__.py` 建立独立 CLI，并使用 `artifacts/formal-eval/rerank/` 作为运行根。核对原锁、原题单和四组诊断清单可读取。

## 阶段 2 · 配置与共享运行状态

- [X] T002 在 `rag_formal/rerank/run.py` 实现冻结身份与运行配置绑定，按 [数据模型](data-model.md) 实现 `RerankLock.config_id`、`RerankLock.parent_config_id`、`RerankLock.settings` 和 `RerankLock.source_sha256`。先验证原锁及模型运行时，再校验扩展配置和源码。
- [X] T003 在 `rag_formal/rerank/run.py` 实现共同候选的持久化和恢复，按 [数据模型](data-model.md) 实现 `CandidatePool.key`、`CandidatePool.passages` 与 `CandidatePool.id`。对同一扩展运行加写锁并复用原子写入。

## 阶段 3 · US1 生成可审计的重排上下文（P1，最小交付）

**独立验收** 对一题一语料生成两种策略的证据轨迹和四条方法记录。核验共享候选、两策略各自的证据前缀、预算，以及策略内共享生成。

- [X] T004 [P] [US1] 在 `rag_formal/rerank/ranking.py` 实现候选级 BM25 与 RRF，按 [数据模型](data-model.md) 实现 `EvidenceTrace.policy`、`EvidenceTrace.ranking`、`EvidenceTrace.ordered_passages` 与 `EvidenceTrace.rerank_seconds`。
- [X] T005 [US1] 在 `rag_formal/rerank/run.py` 实现 Bouchet 后端适配，接入共同候选、两种排序及现有预算裁剪。按 [数据模型](data-model.md) 实现 `EvidenceTrace.candidate_id` 与 `EvidenceTrace.visible_ids`。为原策略和重排策略分别调用现有 execute，按 [数据模型](data-model.md) 保留 `EvaluationRecord.key`、`EvaluationRecord.references` 与 `EvaluationRecord.status`。
- [X] T006 [US1] 在 `rag_formal/rerank/__main__.py` 接入 diagnose，沿用已有 3 道四组诊断题。按 `specs/003-evidence-reranking/quickstart.md` 核验同分、空候选、预算截断和重复运行行为。

  - **已验收**。Bouchet 作业 `36058415` 在单张 RTX A5000 上耗时 1 分 20 秒，生成 24 条方法记录、12 组成对结果和 6 份共享候选，无运行失败。本地复核候选引用、证据顺序与策略内共享生成，并通过同分、空候选、预算截断和中断续跑测试。 [验收结果](../../artifacts/formal-eval/rerank/runs/rerank-smoke-001/t006-verification.json)

## 阶段 4 · US2 衡量增加重排的收益（P2）

**独立验收** 对完整诊断运行完成离线配对评分，并通过独立 20 段候选案例。冻结后对全部 600 个题目与语料组合通过原排序核验，再生成正式两种排序的 2,400 条方法记录并按固定 A/S 评分。

- [X] T007 [US2] 在 `rag_formal/rerank/score.py` 实现诊断及正式评分前的配对校验。核验完整题单、两种语料和策略、每种策略的方法对、证据轨迹与共同候选引用。正式评分核验参考运行和原排序前缀及可见证据。
- [X] T008 [P] [US2] 在 `rag_formal/rerank/__main__.py` 接入 preflight 与 run。正式推理须验证同一次运行的核验结果及候选和原排序轨迹摘要，复用已验证输入。
- [X] T009 [US2] 在 `rag_formal/rerank/score.py` 从原正式归档固定题集，按 [数据模型](data-model.md) 实现 `CohortSnapshot.ids` 和 `CohortSnapshot.provenance`。诊断使用其独立题单。
- [X] T010 [US2] 在 `rag_formal/rerank/score.py` 计算每组 EM、F1、覆盖率、ASR、同覆盖率随机弃答、受控结果类别及等量与可见证据指标。校验金标支持文档标签，按实际命中数计算召回。按 [数据模型](data-model.md) 实现 `PairedMetric.n`、`PairedMetric.difference_pp` 与 `PairedMetric.ci95_pp`。
- [X] T011 [US2] 在 `rag_formal/rerank/__main__.py` 接入 score-diagnostic、freeze 和 score。在 `rag_formal/rerank/score.py` 执行独立 20 段选段案例。冻结时在 `rag_formal/rerank/run.py` 按 [数据模型](data-model.md) 写入 `RerankLock.diagnostic_digest`，核对诊断验收、题单隔离与最终源码摘要。
- [X] T012 [US2] 在 `rag_formal/rerank/run.py` 实现正式推理前的原排序核验，按 [数据模型](data-model.md) 实现 `ContextPreflight.run_identity`、`ContextPreflight.reference` 和 `ContextPreflight.verified_contexts`。核验读取原运行配置及检索检查点，任一序列不一致时阻止正式判定与生成。

  - **验证记录**。原正式归档的 1,200 条记录通过校验，固定题集为 All=300、A=228、S=67。已用模拟后端演练 600 组预检、2,400 条记录、正式评分和采用判定。

## 阶段 5 · US3 离线复算与研究报告（P3）

**独立验收** 从保存的运行记录重新评分，对同一输入得到同一汇总。报告可追溯改善和退步的题目，展示预设目标及其实际结果。

- [X] T013 [US3] 在 `rag_formal/rerank/report.py` 生成指标、分母、区间、开销和代表性案例。分别报告 SC-003、SC-004 达成情况，并按 SC-005 生成最终采用判定。
- [X] T014 [US3] 在 `rag_formal/rerank/__main__.py` 接入 report。用诊断评分产物核对报告的输出、评分链接、题集摘要及复算一致性。

  - **验证记录**。使用真实 GPU 诊断结果完成离线评分和报告，重复生成后五份产物的摘要一致。 [最终诊断报告](../../artifacts/formal-eval/rerank/runs/rerank-diagnostic-001/report.md)

## 阶段 6 · 回归与验收

- [X] T015 完成冻结清单内的全部源码后，按 `specs/003-evidence-reranking/quickstart.md` 执行最终诊断、冻结、600 组原排序核验、正式推理、离线评分及报告。归档 `artifacts/formal-eval/rerank/runs/rerank-001/` 下的完整结果。

  - **前置工作**。最终诊断作业 `36059771` 已通过，扩展锁已冻结。原排序核验作业 `36059982` 用时 10 分 40 秒，600 组均与原归档一致。已在 Bouchet 的 `$SCRATCH/rag-rerank-t006.Mt77IWaz` 准备 `rerank-formal.sbatch`，正式推理已作为作业 `36061013` 启动。 [进度看板](../../artifacts/formal-eval/monitor/rerank-001-progress.html) [核验结果](../../artifacts/formal-eval/rerank/runs/rerank-001/preflight.json) · [诊断验收](../../artifacts/formal-eval/rerank/runs/rerank-diagnostic-001/diagnostic.json) · [扩展锁](../../artifacts/formal-eval/rerank/config/lock-v1.0.0.json)

  - **已验收**。Bouchet 作业 `36061013` 用时 `01:27:02`，2,400 条记录齐全，已离线评分并生成报告。 [正式报告](../../artifacts/formal-eval/rerank/runs/rerank-001/report.md)

- [ ] T016 运行 `tests/test_formal_eval.py`、`tests/test_formal_stage3.py` 等现有套件，并依据 `specs/003-evidence-reranking/quickstart.md` 复核正式报告及评分产物、运行配置冲突、完整配对、原锁兼容性和输出隔离。

## 依赖与并行机会

- **基础依赖** T001 → T002 → T003。US1 中 T004 的排序逻辑可与共享运行状态独立实施，T005 再整合两者。
- **扩展评分** US1 完成后，可并行实现 T007 的离线校验和 T008 的 CLI。T009 → T010 依赖 T007。T012 完成核验后，T008 的正式推理入口才具备完整依赖。
- **报告与冻结** US3 实现依赖 T010 的评分产物结构。先用诊断产物验证报告，再于 T015 用完整源码执行最终诊断、冻结和正式对照。T016 复核正式报告及兼容性。

## 实施策略

先交付 US1 的单题证据轨迹和配对结果，再实现 US2 的评分和正式核验以及 US3 的报告。完成源码后执行最终诊断与冻结，核验原排序并运行正式对照。
