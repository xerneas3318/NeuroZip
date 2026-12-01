#!/usr/bin/env bash
# lane A: after the seed-0 main sweep, replicate with seed 1 (sub-01 seed 1 already done)
cd "$(dirname "$0")/.."
export NZ_DATA_ON_CPU=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "seeds 0 --lams 0.5 0.15 0.05 0.005" >/dev/null; do sleep 60; done
.venv/bin/python grant/exp_rd.py --subjects sub-01 sub-02 sub-03 sub-04 sub-05 sub-06 sub-07 sub-08 sub-09 sub-10 --force \
  --seeds 1 --lams 0.5 0.15 0.05 0.005 >> logs/rd_s1.log 2>&1
