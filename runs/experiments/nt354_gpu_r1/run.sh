#!/bin/bash
# NT-354 repair round 1, criterion 5: probe-on cell then probe-off cell, f-10 s0, same sha (a5771e4e), EPOCHS 4.
WT="D:/Разобрать/nt/nt_exp_354c"
PY=C:/Users/Step/miniforge3/envs/nt/python
export PYTHONPATH="$WT/src"
export PYTHONIOENCODING=utf-8
unset CUDA_VISIBLE_DEVICES
LOG="$WT/runs/experiments/nt354_gpu_r1"
cd "$WT"
for spec in monitor_v2 monitor_v2_noprobe; do
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -lms 1000 > "$LOG/gpu_${spec}.csv" &
  SMI=$!
  date -u +%FT%TZ > "$LOG/start_${spec}.txt"
  $PY -m neural_trade.cli scenario run "$LOG/specs/${spec}.yaml" --store "$LOG/store" --max-cells 1 > "$LOG/console_${spec}.log" 2>&1
  echo "exit $?" >> "$LOG/start_${spec}.txt"
  date -u +%FT%TZ >> "$LOG/start_${spec}.txt"
  kill $SMI
done
echo ALLDONE > "$LOG/done.txt"
