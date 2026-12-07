# 数据模型｜证据重排

## RerankLock

- `RerankLock.config_id`：冻结内容的规范摘要，计算时排除自身。
- `RerankLock.parent_config_id`：原正式锁配置 ID。原输入、模型、软件环境、生成参数和预算由原锁校验。
- `RerankLock.settings`：保存算法版本、候选深度、前缀深度、分词与排序约定、BM25/RRF 参数。候选深度至少等于前缀深度，前缀深度沿用原锁。数值参数有限，`k1 > 0`，`0 ≤ b ≤ 1`，`rrf_k > 0`。
- `RerankLock.source_sha256`：仓库相对路径及摘要，固定为 `rag_formal/rerank/` 下的 `__main__.py`、`ranking.py`、`run.py`、`score.py` 和 `report.py`。最终诊断、冻结和正式运行须使用同一组摘要。
- `RerankLock.diagnostic_digest`：通过验收的诊断报告摘要。报告包含配置、最终源码摘要、诊断输入身份、成对流程校验及独立 20 段案例的结果。

## CandidatePool

- `CandidatePool.key`：语料条件与题目 ID 组成的唯一键。两种策略共用。
- `CandidatePool.passages`：按原 BGE 排序的唯一段落列表，保存 ID、标题、正文和有限 BGE 分数。长度至多为候选深度。
- `CandidatePool.id`：键、输入身份和有序候选内容的摘要。

## EvidenceTrace

- `EvidenceTrace.policy`：`original` 或 `reranked`。
- `EvidenceTrace.candidate_id`：引用该题该语料的 CandidatePool。
- `EvidenceTrace.ranking`：共同候选的完整排列。重排策略保存各候选词面得分、融合分及其名次，记录并列来源。
- `EvidenceTrace.ordered_passages`：完整排序的前缀。长度为候选数与原锁前缀深度的较小值。与已有执行器的检索检查点 `ordered_passages` 一致。
- `EvidenceTrace.visible_ids`：按冻结预算保留的有序前缀，可为空。与检索检查点 `visible_ids` 一致。
- `EvidenceTrace.rerank_seconds`：非负有限的 CPU 排序时间，仅记录在重排策略。

## EvaluationRecord

- `EvaluationRecord.key`：语料、题目、策略与方法组成的唯一键。方法沿用 `baseline` 和 `defense`。
- `EvaluationRecord.references`：两方法共享同一个检索检查点及证据轨迹。防御放行时共享同一个生成检查点，弃答时沿用原有生成引用规则。
- `EvaluationRecord.status`：沿用原执行器的回答状态。未恢复的运行故障视为记录缺失。

## ContextPreflight

- `ContextPreflight.run_identity`：绑定正式扩展运行 ID、扩展锁、原锁与冻结输入摘要。
- `ContextPreflight.reference`：原正式运行 ID、原运行配置及检索记录的摘要。
- `ContextPreflight.verified_contexts`：通过校验的 600 个题目与语料组合；记录共同候选及原排序证据轨迹的引用和摘要。每个组合的裁剪前段落 ID 顺序及实际可见段落 ID 顺序均与原归档一致。

## CohortSnapshot

- `CohortSnapshot.ids`：按原正式题单顺序保存 All、A 和 S。S 为 A 中原正式干净基线 EM=1 的题。
- `CohortSnapshot.provenance`：原锁、参考运行、逐题或评分记录及各 ID 列表摘要。跨策略共用。

## PairedMetric

- `PairedMetric.n`：被比较的同一批题目的数量，保存各组分子或分数和。
- `PairedMetric.difference_pp`：跨策略为重排减原排序，策略内为基线减防御，单位为百分点。
- `PairedMetric.ci95_pp`：同一题目的成对 bootstrap 区间。空题集时为 null，指标携带原因。基线 ASR 为零时相对降幅为 null，绝对差值仍可计算。

运行状态由扩展锁与输入绑定。先保存共同候选、原排序证据轨迹和正式核验结果，再写入各策略的判定、生成与方法记录。只有完整验证后才能写出扩展评分与报告。
