#!/bin/bash
# sub-01 calibration: linear transform codec (hidden=0) x lam_task
cd ~/projects/NeuroZip-grant
for cfg in "lin_t1_n1 1 1.0" "lin_t3_n1 3 1.0"; do
  set -- $cfg
  .venv/bin/python grant/fmri/exp_fmri.py --subjects sub-01 --out grant/results/fmri_calib/$1 --e1 20 --e2 20 \
     --lambdas 10 1 0.1 --lam_task $2 --judge_noise $3 --hidden 0 --force 2>&1 | sed -u "s/^/[$1] /"
done
echo CALIB_DONE
