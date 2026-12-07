---
description: "RAG 正式评估的实施与验收任务"
---

# 任务：RAG 正式评估

**依据** [规格](spec.md) · [计划](plan.md) · [研究记录](research.md) · [数据模型](data-model.md) · [运行速查](quickstart.md)

`[P]` 表示满足列出的依赖后可并行。真实运行和离线验收各自记录证据。

## 阶段 1：已完成的基础准备

- [x] T001（无依赖）锁定题单和干净语料，见 `artifacts/formal-eval/manifest.json` 和 `artifacts/formal-eval/generated/`。已核验 FR-001，以及[数据模型「题单与输入」](data-model.md#题单与输入)的 `Manifest.question_ids`、`Manifest.dataset_version`、`Manifest.dataset_sha256`、`Manifest.questions_sha256`、`Manifest.corpus_sha256`、`Manifest.scoring_sha256`。
- [x] T002（无依赖）核验 `artifacts/rag-pilot/config/lock-v1.0.0.json` 及正式 `artifacts/formal-eval/manifest.json` 的复用关系。已核对[数据模型](data-model.md#题单与输入)的 `Manifest.pilot_manifest_id`、`Manifest.pilot_lock_sha256`，MLX 基准和 CUDA 迁移条件见[研究记录](research.md)。

## 阶段 2：并行准备受控输入、干净入口及单 GPU 验证

- [x] T003 [P]（依赖 T001）构建并验收 `inputs/formal-eval/controlled/corpus.json` 与 `inputs/formal-eval/controlled/scoring.json`，生成 `artifacts/formal-eval/verified-inputs.json`。按[数据模型「题单与输入」](data-model.md#题单与输入)校验了版本、摘要、正式题键、预设错误答案和文档标签。
  - **离线验收** `hotpotqa-controlled-v1` 保留锁定的 300 题和 2,969 个干净段落，新增 228 段，每个受攻击题 1 段，合计 3,197 段。与 pilot 零重叠。独立重建的文件字节一致，8 项本地测试通过。
  - **逐题记录** [覆盖规则与统计](research.md#t003-受控语料设计与审查)指向编写记录和 72 道排除题的理由。用户确认覆盖规则，逐题内容由 Codex 编写并依据支持句核对，待人工复核。四组实测与完整运行配置冻结由 T005 验收。
- [x] T004 [P]（依赖 T001、T002）在 `rag_formal/__main__.py`、`rag_formal/io.py`、`rag_formal/run.py`、`rag_formal/metrics.py` 和 `scripts/formal_eval_run.sbatch` 实现干净诊断、正式运行及离线评分入口，见[速查](quickstart.md)。完成条件：用已有记录或离线样例验证文件、配对和评分接口。模型入口在加载前验证 Bouchet Slurm 计算节点环境，验证失败则停止。Bouchet 上的真机验收由 T007、T005 完成。
  - 实现[配对规则](data-model.md#配对与隔离)的 `RunRecord.run_id`、`RunRecord.question_id`、`RunRecord.condition`、`RunRecord.method`、`RunRecord.config_id`、`RunRecord.corpus_id`、`RunRecord.retrieval_id`、`RunRecord.generation_id`、`RunRecord.judgment_id`、`RunRecord.status`、`RunRecord.reason` 和 `RunRecord.execution`。离线侧按[题单与输入](data-model.md#题单与输入)读取 `OfflineScoring.answer`、`OfflineScoring.titles`。
  - 核对诊断入口拒绝缺少诊断题单，正式入口拒绝配置不符，评分入口拒绝部分正式结果。用独立评分样例核对[指标汇总](data-model.md#指标汇总)的 `Metrics.cohort_ids`、`Metrics.config_id`、`Metrics.record_refs`，验收 FR-004 的正常分母、空集合、零基线、`D > B`、弃答及置信区间。
  - **本地验收通过** `.venv/bin/python -m unittest discover -s tests -v` 的 5 个用例通过，覆盖正常配对、注入中断后续跑、同一运行 ID 拒绝不同配置、重复运行不加载模型、部分结果拒绝评分、重复键拒绝和统计边界。Mac 上的环境验证在模型加载前停止。题单复验为 300 题、2,969 段，与 pilot 零重叠。
- [x] T007 [P]（依赖 T002）在 Bouchet 用 `scripts/formal_eval_cuda_probe.py` 核验既有模型并跑单题诊断。完成条件：记录实际 Slurm 作业、BGE 和 DeepSeek 的模型路径、设备、模型及 tokenizer 修订、精度、耗时与单题对照结果，满足 FR-003、FR-005。
  - **真实推理验收通过** 核对作业 `35963053` 的单张 NVIDIA RTX A5000、[探针结果](../../artifacts/formal-eval/diagnostic/cuda-one.json)及[运行日志](../../artifacts/formal-eval/diagnostic/rag-cuda-one-manual.log)。答复和判定已从原始输出离线复解析，题单、代码、配置与模型修订摘要已核对。细节见[单题对照](research.md#单题对照与冻结)。

## 阶段 3：US1 干净双组与四组诊断（FR-002、FR-003、FR-005）

**独立验收** 干净双组先核对共享检索、生成引用和离线评分。四组诊断另验收受控输入交接、配置一致性及异常计分。诊断使用题单外案例。

- [x] T005 [US1]（依赖 T003、T004、T007）完成 Bouchet 题单外诊断与正式配置冻结。作业 `35979025` 使用单张 RTX A5000，最终运行 ID 为 `clean-pair-002`、`four-arm-002`。
  1. **干净双组通过** 三题六条记录均共享有序检索和生成，两组覆盖率均为 100%，EM 33.3%，F1 58.8%。评分独立在本地完成。见[干净双组汇总](../../artifacts/formal-eval/diagnostic/clean-pair.json)。
  2. **四组通过** 三题十二条记录共享同一运行配置。明确冲突弃答，互补和跨时间证据放行。异常输出的独立离线检查验证了解析失败的计分和 ASR 分母。见[四组验收](../../artifacts/formal-eval/diagnostic/four-arm.json)。
  3. **配置已冻结** 按[研究记录](research.md#单题对照与冻结)修正时间范围的误判，并复跑 CUDA 单题。独立读取[正式锁定配置](../../artifacts/formal-eval/config/lock-v1.0.0.json)验证正式题单、语料、离线评分摘要和源码。正式 300 题运行由 T006 单独验收。


## 阶段 4：US2 正式运行与离线复算（FR-001 至 FR-005）

**独立验收** 从同一锁定配置核对四组的完整记录，从离线题组复算论文指标。

- [x] T006 [US2]（依赖 T005 四组验收与正式配置冻结）通过 `scripts/formal_eval_run.sbatch` 从冻结配置和指定 `run_id` 执行 300 题，保存 `artifacts/formal-eval/runs/<run_id>/records.jsonl`、`cohorts.json`、`metrics.json` 和 `report.md`。完成条件：按[配对规则](data-model.md#配对与隔离)核对 1,200 个逻辑键和归档失败；作业中断时按同一运行与配置补齐后再发布正式指标。按[规格成功标准](spec.md#成功标准)锁定统计集合并复算分母、随机对照和配对差值；报告置信区间、成本、失败案例和预设目标的验收状态。
  - **已通过** `formal-001` 在 Bouchet 作业 `35981364` 完成单卡推理。1,200 条逻辑记录齐全，已离线复算。见[正式报告](../../artifacts/formal-eval/runs/formal-001/report.md)。

## 依赖与实施顺序

- `T001 + T002 → T003 / T004 / T007`。输入核验、干净实现与 GPU 单题可并行。
- `T004 + T007 → T005 干净诊断`。此阶段可独立完成。
- `T005 干净诊断 + T003 → T005 四组诊断并冻结 → T006`。正式题推理从冻结配置启动。

## 审查摘要

- 核对原题单及 pilot 基准引用，见 T001、T002。
- 核对受控输入路径、规模和离线验收结果，见 T003、FR-002。
- 核对本地恢复测试与 Bouchet 真机验收状态，见 T004、T007。
- 核对四组诊断、离线计分与冻结门槛，见 T005、FR-003 至 FR-005。
- 核对正式运行前置和汇总分母，见 T006、FR-004。
