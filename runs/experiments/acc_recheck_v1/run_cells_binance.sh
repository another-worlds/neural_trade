#!/bin/bash
# acc_recheck_v1 part B: 10 control cells on Binance, one cell at a time, RUNBOOK GPU-free check before every launch.
# Resumable. Stops when a launch adds no new result.json, or after 2 h wall (7200 s of running; the wait for part S
# is done before this script starts).
WT="D:/Разобрать/nt/nt_exp_acc_binance"
MAIN="D:/Разобрать/nt/neural_trade"
cd "$WT" || exit 1
export PYTHONPATH="$WT/src" PYTHONIOENCODING=utf-8
PY=C:/Users/Step/miniforge3/envs/nt/python
LOG="$MAIN/runs/experiments/acc_recheck_v1/logs"
mkdir -p "$LOG"
MAXCELLS=${1:-10}
count() { ls "$MAIN"/runs/scenarios/$1/*/result.json 2>/dev/null | wc -l; }
free() {
  out=$(nvidia-smi dmon -s um -c 10 | grep -v '^#')
  med=$(echo "$out" | awk '{print $2}' | sort -n | sed -n 5p)
  fb=$(echo "$out" | awk '{print $8}' | sort -n | tail -1)
  [ "$med" -le 30 ] && [ "$fb" -le 2000 ]
}
name=acc_recheck_binance
while [ "$(count $name)" -lt "$MAXCELLS" ]; do
  if [ "$SECONDS" -gt 7200 ]; then echo "$(date -u +%FT%TZ) $name 2 h cap reached, stopping" >> $LOG/driver_binance.log; exit 3; fi
  until free; do echo "$(date -u +%FT%TZ) GPU busy, waiting" >> $LOG/driver_binance.log; sleep 60; done
  before=$(count $name)
  echo "$(date -u +%FT%TZ) $name launching cell $((before+1)) (elapsed ${SECONDS}s)" >> $LOG/driver_binance.log
  $PY -m neural_trade.cli scenario run configs/scenarios/$name.yaml --store "$MAIN/runs" --max-cells 1 >> $LOG/run_acc_recheck_binance.log 2>&1
  after=$(count $name)
  if [ "$after" -le "$before" ]; then echo "$(date -u +%FT%TZ) no new result, stopping" >> $LOG/driver_binance.log; exit 2; fi
done
echo "$(date -u +%FT%TZ) $name done: $(count $name) cells (elapsed ${SECONDS}s)" >> $LOG/driver_binance.log
