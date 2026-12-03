#!/bin/bash
# NT-354 criterion 5: one probe-on GPU cell then the probe-off cell, same fold and seed.
WT="D:/Разобрать/nt/nt_exp_354"
PY=C:/Users/Step/miniforge3/envs/nt/python
export PYTHONPATH="$WT/src"
export PYTHONIOENCODING=utf-8
unset CUDA_VISIBLE_DEVICES
LOG="$WT/runs/experiments/nt354_gpu"
mkdir -p "$LOG"
cd "$WT"
for spec in monitor_v2 monitor_v2_noprobe; do
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -lms 1000 > "$LOG/gpu_${spec}.csv" &
  SMI=$!
  date -u +%FT%TZ > "$LOG/start_${spec}.txt"
  $PY -m neural_trade.cli scenario run "configs/scenarios/${spec}.yaml" --store "$WT/runs/experiments/nt354_gpu/store" --max-cells 1 > "$LOG/console_${spec}.log" 2>&1
  echo "exit $?" >> "$LOG/start_${spec}.txt"
  date -u +%FT%TZ >> "$LOG/start_${spec}.txt"
  kill $SMI
done
echo ALLDONE > "$LOG/done.txt"
