#!/usr/bin/env bash
#SBATCH --job-name=rag-cuda-one
#SBATCH --account=cpsc4710
#SBATCH --partition=education_gpu
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=rag-cuda-one-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
exec "${FORMAL_PYTHON:-python}" scripts/formal_eval_cuda_probe.py \
    --diagnostic-manifest artifacts/formal-eval/diagnostic/clean-inputs.json "$@"
