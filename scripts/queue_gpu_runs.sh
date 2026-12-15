#!/usr/bin/env bash
# Run the pending GPU experiments one after another, each only once the shared
# GPU has enough free memory (other projects use it too). Idempotent: every
# harness skips subjects already in its results JSON, so re-running resumes.
#
# Usage:  PY=ubm_eval/.venv/bin/python bash scripts/queue_gpu_runs.sh
set -uo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-.venv/bin/python}"
NEED_MB="${NEED_MB:-9000}"        # free GPU memory required before a job starts
mkdir -p logs

wait_for_gpu() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "${free:-0}" -ge "$NEED_MB" ]; then return; fi
    echo "$(date '+%F %T') waiting for GPU: ${free} MB free, need ${NEED_MB}" >> logs/queue_gpu_runs.log
    sleep 120
  done
}

run() {  # run <log-name> <args...>
  local name=$1; shift
  wait_for_gpu
  echo "$(date '+%F %T') start $name" >> logs/queue_gpu_runs.log
  "$PY" "$@" > "logs/$name.log" 2>&1
  echo "$(date '+%F %T') end $name (exit $?)" >> logs/queue_gpu_runs.log
}

run multi_judge     tests/exp_multi_judge.py
run indep_seed1     tests/exp_indep_judge.py --seed 1 --out tests/results/INDEP_JUDGE_seed1.json
run indep_seed2     tests/exp_indep_judge.py --seed 2 --out tests/results/INDEP_JUDGE_seed2.json
echo "$(date '+%F %T') queue done" >> logs/queue_gpu_runs.log
