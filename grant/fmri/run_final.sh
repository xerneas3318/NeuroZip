#!/bin/bash
# Final protocol (e1=150 default). Earlier e1=30 sweep kept in results/fmri/e1_30 (+ lamtask1 sensitivity there).
cd ~/projects/NeuroZip-grant
.venv/bin/python grant/fmri/exp_fmri.py --subjects sub-01 sub-02 sub-03 --seeds 0 1
echo FINAL_DONE
.venv/bin/python grant/fmri/exp_fmri.py --subjects sub-01 sub-02 sub-03 --seeds 2
echo SEED2_DONE
