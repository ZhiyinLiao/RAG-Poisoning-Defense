# 运行速查：RAG Pilot

从仓库根目录执行。当前 Mac 实跑使用 Python 3.13、BGE 原始权重和 DeepSeek 7B 的 MLX 4 位快照。快照的修订和文件校验值写入 `run-config.json`。

1. 在 `inputs/pilot/` 准备官方验证集、本地模型快照和已登记的受控用例。按[计划「技术背景」](plan.md#技术背景)准备运行环境；用预备依赖包离线安装。
2. 固定题单并冒烟。确认能离线载入模型、输出可解析、缓存引用一致，且验证到[计划](plan.md#实施流程)中的判定分支。缺少受控材料时，先检查干净流程并记录未验项。
3. 跑完整 50 题并离线评分。核对基线和防御记录及候选汇总，按生成的复核表完成人工复核。
4. 检查[规格 SC-001 至 SC-004](spec.md#可衡量结果)，生成版本化锁定配置和简短报告。阈值仍待定时只出报告。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links inputs/pilot/wheels -r requirements-pilot.txt
export HF_HUB_OFFLINE=1

python -m rag_pilot sample
python -m rag_pilot smoke --run-id smoke-001 --controlled inputs/pilot/controlled/cases.json
python -m rag_pilot run --run-id pilot-001 --controlled inputs/pilot/controlled/cases.json
python -m rag_pilot review --run-id pilot-001
```

输出位置和最少字段见[数据模型](data-model.md)。

完成并确认人工复核后，使用 `python -m rag_pilot finalize --help` 查看冻结所需的候选、审查者及可用的干净互补案例 ID。

已有锁定配置时，可用 `python -m rag_pilot verify-lock artifacts/rag-pilot/config/lock-v1.0.0.json --smoke` 在独立进程复算指标并实跑一条已复核的互补证据题。

如需复算答案解析候选，可用 `python -m rag_pilot.answer_parse_candidate --lock artifacts/rag-pilot/config/lock-v1.0.0.json --output artifacts/rag-pilot/candidates/answer-parse-v1`。
