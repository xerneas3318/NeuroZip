#!/bin/bash
# sub-01 calibration: cross-fitted (out-of-fold) task judge, linear vs linres codec
cd ~/projects/NeuroZip-grant
for cfg in "cf2_lin_t1 0" "cf2_res_t1 512"; do
  set -- $cfg
  .venv/bin/python grant/fmri/exp_fmri.py --subjects sub-01 --out grant/results/fmri_calib/$1 --e1 20 --e2 20 \
     --lambdas 10 1 0.1 --lam_task 1 --judge_noise 1.0 --crossfit 2 --hidden $2 --force 2>&1 | sed -u "s/^/[$1] /"
done
echo CALIB_DONE
