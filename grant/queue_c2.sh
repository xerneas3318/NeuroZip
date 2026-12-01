#!/usr/bin/env bash
# lane C (cont.): after THINGS-MEG, a third seed on 5 subjects for seed-variance estimates
cd "$(dirname "$0")/.."
export NZ_DATA_ON_CPU=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "tag _meg" >/dev/null; do sleep 60; done
.venv/bin/python grant/exp_rd.py --subjects sub-01 sub-02 sub-03 sub-04 sub-05 --seeds 2 \
  --lams 0.5 0.15 0.05 0.005 >> logs/rd_s2.log 2>&1
