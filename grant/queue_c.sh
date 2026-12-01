#!/usr/bin/env bash
# lane C: after the wide-rate EEG sweep and MEG feature prep, run THINGS-MEG (WS4)
cd "$(dirname "$0")/.."
export NZ_DATA_ON_CPU=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "tag _wide" >/dev/null || pgrep -f "grant/prep_meg.py" >/dev/null; do sleep 60; done
.venv/bin/python grant/exp_rd.py --modality meg --subjects sub-01 sub-02 sub-03 sub-04 --seeds 0 \
  --c_lat 64 --e1 10 --e2 10 --judge_epochs 30 --lams 0.5 0.15 0.05 0.015 0.005 --tag _meg >> logs/meg.log 2>&1
