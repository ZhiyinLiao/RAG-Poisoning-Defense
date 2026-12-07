# 实施计划：RAG 正式评估

**分支** `002-rag-formal-eval` · **日期** 2026-12-06 · **依据** [已审查规格](spec.md)

## 摘要

沿用已锁定的 300 题和 pilot 配置基准，在 Bouchet 做离线配对评估。先打通干净条件，再完成两种语料的四组诊断，冻结正式配置后运行 300 题。干净和受控输入均已通过本地结构校验。

## 技术背景

- **环境** 后续所有模型调用均在 YCRC Bouchet 的 Slurm 计算节点执行，范围见 FR-003。复用用户已配置的模型；实际加载设备与版本由 T007 核验。迁移决策见[研究记录](research.md)。
- **复用** 复用 `rag_formal_prepare.py` 和 `rag_pilot/` 的检索、生成、判定及 HotpotQA 评分函数。正式入口使用独立运行空间和验收条件。
- **输入与存储** 推理使用 Bouchet 文件系统上的模型和数据。工作区可进行题单、摘要及离线评分检查。受控输入沿用规格「正式输入与运行门槛」，输出字段见[数据模型](data-model.md)。
- **验收与资源** 基础验证从一张 GPU、一题开始，分别记录模型加载、单题耗时、token 与峰值显存。正式批次和资源按实测估算。单题和小样本实测、冻结证据见 [T005](tasks.md#阶段-3us1-干净双组与四组诊断fr-002fr-003fr-005)。

## 章程检查

- **设计前** 沿用[章程原则](../../.specify/memory/constitution.md#核心原则)的公平对照、标签隔离及独立正式题单。
- **设计后** 四组使用同一正式配置标识，语料条件各自绑定索引与缓存；离线评分单独读取标签。预检使用题单外诊断题，正式题的结果用于计分与复核。字段约束见[配对规则](data-model.md#配对与隔离)，统计口径见[规格成功标准](spec.md#成功标准)。

## 项目结构

| 用途 | 路径 |
| --- | --- |
| 规格与设计 | [spec.md](spec.md)、[research.md](research.md)、[data-model.md](data-model.md)、[quickstart.md](quickstart.md) |
| 已有输入准备与复用模块 | `rag_formal_prepare.py`、`rag_pilot/` |
| 正式受控输入的离线构建与验收 | `rag_formal/controlled.py`、`tests/test_formal_controlled.py` |
| 正式入口 | `rag_formal/__main__.py`、`rag_formal/io.py`、`rag_formal/run.py`、`rag_formal/metrics.py` |
| Slurm 作业与单题探针 | `scripts/formal_eval_single_gpu.sbatch`、`scripts/formal_eval_cuda_probe.py`、`scripts/formal_eval_run.sbatch` |

批处理在项目内部运行，输入交接的文件约定集中定义在数据模型。

## 实施与运行

1. 校验既有题单、干净语料和 pilot 基准。按[已确认的覆盖规则](research.md#t003-受控语料设计与审查)审查并登记正式错误答案及段落，用离线入口合并和校验语料。干净配对与离线评分入口、Bouchet 单题对照可并行推进（T003、T004、T007）。
2. T004 可先用本地诊断记录验收实现。CUDA 单题通过后，再用显式登记的题单外输入跑干净双组；受控输入经核验后完成四组诊断。三个验收点及配置冻结顺序见 T005。
3. 从冻结配置启动正式 300 题。每题每条件保存一次基础生成，按需记录矛盾判定与原文核验。按[配对规则](data-model.md#配对与隔离)补齐中断记录，再依规格固定主 ASR 子集并发布汇总（T006）。

## 审查摘要

- 核对题单、两类受控输入和版本追溯，见「技术背景」、FR-001、FR-002。
- 核对 MLX／CUDA 对照、GPU 待验证项，见「技术背景」所引研究记录、T007。
- 核对四组共用的配置、按语料分开的索引和标签隔离，见「章程检查」、FR-002、FR-003。
- 核对干净诊断、四组验证、配置冻结和正式运行的顺序，见「实施与运行」、T005、T006。
