#!/usr/bin/env bash
#SBATCH --job-name=rag-formal
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --output=rag-formal-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
exec "${FORMAL_PYTHON:-python}" -m rag_formal run "$@"
