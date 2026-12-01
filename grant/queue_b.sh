#!/usr/bin/env bash
# lane B: wait for the pooled LOSO job, then run the WS3 architecture ablations
cd "$(dirname "$0")/.."
export NZ_DATA_ON_CPU=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "grant/exp_pooled.py" >/dev/null; do sleep 60; done
.venv/bin/python grant/exp_arch.py >> logs/arch_s0.log 2>&1
