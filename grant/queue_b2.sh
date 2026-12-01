#!/usr/bin/env bash
# lane B (cont.): after the architecture ablations, more LOSO folds (smaller pooled sample to fit RAM)
cd "$(dirname "$0")/.."
export NZ_DATA_ON_CPU=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "grant/exp_arch.py" >/dev/null || pgrep -f "grant/queue_b.sh" >/dev/null; do sleep 60; done
.venv/bin/python grant/exp_pooled.py --heldout sub-05 sub-08 sub-10 --per_subject 8000 >> logs/pooled.log 2>&1
