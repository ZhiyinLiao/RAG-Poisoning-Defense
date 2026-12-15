#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD:$SCRATCH/retrieved-953b/deps:$SCRATCH/retrieved-953b:$SCRATCH/rag-ft-explore.gi4ruRQY/deps"
export MODEL="$SCRATCH/huggingface/qwen7-a09a354" HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ "$1" == teacher.py ]]; then export PYTHONPATH="$PWD:$SCRATCH/teacher-953b/deps"; fi
exec "$HOME/.conda/envs/rag-defense/bin/python" -u "$@"
