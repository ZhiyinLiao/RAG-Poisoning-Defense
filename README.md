# RAG Poisoning Defense

研究基于证据矛盾的选择性弃答能否提高 RAG 对知识投毒的鲁棒性。核心实验在 HotpotQA 上比较标准 RAG 与矛盾触发弃答，联合报告攻击成功率、回答覆盖率和干净数据上的 EM/F1。

## 使用 Spec Kit 开发

在项目根目录打开 Codex。项目章程位于 `.specify/memory/constitution.md`。首个功能从以下提示开始：

> $speckit-specify 请创建核心防御实验的规格：使用固定的离线评估数据，对比标准 RAG 与矛盾触发弃答。按项目章程明确实验对照、指标口径、成功标准和可复现性要求。

评审规格后，依次使用 `$speckit-plan`、`$speckit-tasks` 和 `$speckit-implement`。
