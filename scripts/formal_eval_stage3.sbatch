#!/usr/bin/env bash
#SBATCH --job-name=rag-t005
#SBATCH --account=cpsc4710
#SBATCH --partition=education_gpu
#SBATCH --gpus=a5000:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=rag-t005-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
python_executable="${FORMAL_PYTHON:-python}"
score_python="${FORMAL_SCORE_PYTHON:-$python_executable}"
clean_manifest=artifacts/formal-eval/diagnostic/clean-inputs.json
probe_result="${FORMAL_PROBE_RESULT:-artifacts/formal-eval/diagnostic/cuda-one-t005-v2.json}"
clean_run_id="${FORMAL_CLEAN_RUN_ID:-clean-pair-002}"
four_run_id="${FORMAL_FOUR_RUN_ID:-four-arm-002}"

if ! "$score_python" -c 'import ujson'; then
    echo "Set FORMAL_SCORE_PYTHON to a Python environment with ujson, or use the split inference/scoring workflow."
    exit 1
fi
"$python_executable" -m rag_formal smoke --conditions clean --run-id "$clean_run_id" \
    --diagnostic-manifest "$clean_manifest" --probe-result "$probe_result"
"$score_python" -m rag_formal score --run-id "$clean_run_id" \
    --diagnostic-manifest "$clean_manifest"
"$python_executable" -m rag_formal.stage3 run --run-id "$four_run_id" --probe-result "$probe_result"
"$score_python" -m rag_formal.stage3 score --run-id "$four_run_id" --probe-result "$probe_result"
