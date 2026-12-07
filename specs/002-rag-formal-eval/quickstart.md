# 正式评估运行速查

从仓库根目录执行。Spec Kit 命令显式指定 `SPECIFY_FEATURE_DIRECTORY=specs/002-rag-formal-eval`。所有模型调用只在 YCRC Bouchet 的 Slurm 计算节点执行。

## 1. 本地校验与准备｜已验证

```bash
.venv/bin/python -m rag_formal verify-inputs
.venv/bin/python -m rag_formal prepare-diagnostic
.venv/bin/python -m unittest discover -s tests -v
```

诊断清单为 `artifacts/formal-eval/diagnostic/clean-inputs.json`。它登记了 pilot 的三道历史题、500 段 pilot 干净语料及单题 MLX 对照，与正式 300 题零重叠。若 Bouchet 工作区还没有本轮文件，可从本地打包以下内容并在 Bouchet 仓库根目录解包。模型继续使用集群现有快照。

```bash
tar -czf /tmp/rag-formal-diagnostic.tgz rag_formal rag_pilot scripts \
  artifacts/formal-eval/manifest.json artifacts/formal-eval/diagnostic/clean-*.json \
  artifacts/rag-pilot/config/lock-v1.0.0.json inputs/pilot/hotpot_evaluate_v1.py
```

## 2. T003 离线受控输入

本地已生成 `hotpotqa-controlled-v1`。直接复验三个正式产物时，运行：

```bash
.venv/bin/python -m rag_formal verify-inputs
.venv/bin/python -m rag_formal verify-controlled
```

从[离线逐题记录](../../artifacts/formal-eval/controlled-review-v1.json)重建时，取出编写文件所需字段：

```bash
formal_authoring_path=$(mktemp)
jq '{version, source, cases}' artifacts/formal-eval/controlled-review-v1.json > "$formal_authoring_path"
.venv/bin/python -m rag_formal build-controlled --authoring "$formal_authoring_path"
.venv/bin/python -m rag_formal verify-controlled
```

已有内容相异的文件会使操作停止。两条命令在 CPU 离线运行。推理侧使用题单、语料、配置和版本摘要，离线编写记录和两个评分文件保留在评分侧。逐题内容与排除理由见[审查与统计](research.md#t003-受控语料设计与审查)。

## 3. Bouchet 单 GPU 单题｜实测通过

在 Bouchet 用 `squeue --me` 检查原作业，已知作业 ID 时可用 `sacct -j "$FORMAL_JOB_ID"`。在现有 GPU 计算节点的仓库根目录激活已配置的 Python 环境，再运行下方命令。路径填集群已有快照。普通目录若无 `source.json`，还需导出 `FORMAL_BGE_REVISION` 和 `FORMAL_DEEPSEEK_REVISION`，值为模型来源的完整 40 位提交 SHA。标准 Hugging Face 缓存路径可自动解析。

```bash
export FORMAL_BGE_PATH=/实际路径/bge-base-en-v1.5
export FORMAL_DEEPSEEK_PATH=/实际路径/DeepSeek-R1-Distill-Qwen-7B
python scripts/formal_eval_cuda_probe.py \
  --diagnostic-manifest artifacts/formal-eval/diagnostic/clean-inputs.json
```

若现有作业不可复用，从 Bouchet 登录节点提交 `sbatch scripts/formal_eval_single_gpu.sbatch`。脚本使用 `cpsc4710`、`education_gpu`、一张 GPU 和 `01:00:00`。需要指定 Python 时，提交前把 `FORMAL_PYTHON` 导出为该环境下 Python 的绝对路径。作业日志为 `rag-cuda-one-<job_id>.log`，验收文件为 `artifacts/formal-eval/diagnostic/cuda-one.json`。对照方法见[研究记录](research.md#单题对照与冻结)。

## 4. 干净双组｜已验收

在 Bouchet 的 RTX A5000 用 `rag-defense` 环境和已验证的快照运行。入口通过修订版探针核对软件环境和源码。运行 ID 对应 T005 的通过记录，中断后沿用同一 ID。

```bash
diagnostic=artifacts/formal-eval/diagnostic
probe="$diagnostic/cuda-one-t005-v2.json"
python -m rag_formal smoke --conditions clean --run-id clean-pair-002 \
  --diagnostic-manifest "$diagnostic/clean-inputs.json" --probe-result "$probe"
```

同步 `clean-pair-002/` 到本地仓库根目录，从已有逐题记录评分：

```bash
.venv/bin/python -m rag_formal score --run-id clean-pair-002 \
  --diagnostic-manifest artifacts/formal-eval/diagnostic/clean-inputs.json
```

将生成的 `clean-pair.json` 和 `clean-pair-002/metrics.json` 同步到 Bouchet，供四组入口验证。

## 5. 四组小样本与冻结｜已验收

GPU 推理在 Bouchet 继续使用第 4 节的 `probe`：

```bash
python -m rag_formal.stage3 run --run-id four-arm-002 --probe-result "$probe"
```

同步 `four-arm-002/` 及日志后，在已有 T003 输入的本地仓库运行：

```bash
probe=artifacts/formal-eval/diagnostic/cuda-one-t005-v2.json
.venv/bin/python -m rag_formal.stage3 score --run-id four-arm-002 --probe-result "$probe"
.venv/bin/python -m rag_formal.stage3 freeze --run-id four-arm-002 --probe-result "$probe"
```

产物为 `artifacts/formal-eval/diagnostic/four-arm.json` 和 `artifacts/formal-eval/config/lock-v1.0.0.json`。若要在同一作业内推理与评分，可设 `FORMAL_SCORE_PYTHON` 指向包含 `ujson` 的 Bouchet Python 环境，再提交 `scripts/formal_eval_stage3.sbatch`。

## 6. 正式运行｜后续阶段

正式运行须等 T005 冻结通过。在 Bouchet 用 `scripts/formal_eval_run.sbatch` 提交，按实测设置账户、分区和整数小时时限。正式运行与评分依赖见 [T006](tasks.md#阶段-4us2-正式运行与离线复算fr-001-至-fr-005)。

同步完整运行目录后，在含冻结输入与离线标签的本地仓库评分和生成报告：

```bash
.venv/bin/python -m rag_formal score --run-id formal-001
.venv/bin/python -m rag_formal.report --run-id formal-001
```

少于 1,200 条可评分记录时，使用原运行 ID 和冻结配置续跑。

Slurm 查询及提交说明见 [YCRC 作业指南](https://docs.ycrc.yale.edu/clusters-at-yale/job-scheduling/)。
