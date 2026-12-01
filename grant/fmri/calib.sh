#!/bin/bash
# sub-01 calibration of lam_task x judge_noise (results/fmri_calib/<cfg>/), not the final runs
cd ~/projects/NeuroZip-grant
for cfg in "t3_n0 3 0" "t1_n0 1 0" "t3_n1 3 1.0" "t1_n1 1 1.0"; do
  set -- $cfg
  .venv/bin/python grant/fmri/exp_fmri.py --subjects sub-01 --out grant/results/fmri_calib/$1 --e1 20 --e2 20 \
     --lambdas 10 1 0.1 --lam_task $2 --judge_noise $3 --force 2>&1 | sed -u "s/^/[$1] /"
done
echo CALIB_DONE
