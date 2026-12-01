#!/usr/bin/env bash
# after the LOSO folds: judge-robustness follow-up
cd "$(dirname "$0")/.."
export NZ_DATA_ON_CPU=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "grant/exp_pooled.py" >/dev/null || pgrep -f "grant/queue_b2.sh" >/dev/null; do sleep 60; done
.venv/bin/python grant/diag/robust_judge.py > logs/diag_robust.log 2>&1
