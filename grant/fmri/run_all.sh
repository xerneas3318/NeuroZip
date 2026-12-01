#!/bin/bash
# Final WS4 fMRI runs (defaults in exp_fmri.py = the configuration chosen on sub-01 calibration).
cd ~/projects/NeuroZip-grant
.venv/bin/python grant/fmri/exp_fmri.py --subjects sub-01 sub-02 sub-03 --seeds 0 1
.venv/bin/python grant/fmri/exp_fmri.py --subjects sub-01 sub-02 sub-03 --seeds 0 --lam_task 1.0 \
    --out grant/results/fmri/lamtask1
echo ALL_DONE
