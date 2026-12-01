#!/bin/bash
# after the main chain: does a longer fidelity warm start (e1=150) close the gap to PCA at low rate?
cd ~/projects/NeuroZip-grant
until grep -q ALL_DONE logs/fmri_main.log; do sleep 20; done
.venv/bin/python grant/fmri/exp_fmri.py --subjects sub-01 --out grant/results/fmri_calib/e1_150 --e1 150 --lambdas 100 10 1 --force
echo E1TEST_DONE
