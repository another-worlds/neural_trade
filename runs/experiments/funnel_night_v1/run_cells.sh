#!/bin/bash
# funnel_night_v1 driver: one cell at a time, GPU-free check before each launch, resumable.
# usage: run_cells.sh <scenario name> <n cells expected>   ; no new cell after 06:15 local.
WT="D:/Разобрать/nt/nt_exp_funnel_night"
MAIN="D:/Разобрать/nt/neural_trade"
export PYTHONPATH="$WT/src" PYTHONIOENCODING=utf-8
PY=C:/Users/Step/miniforge3/envs/nt/python
LOG="$MAIN/runs/experiments/funnel_night_v1/logs"
name=$1; N=$2
cd "$WT" || exit 1
count() { ls "$MAIN"/runs/scenarios/$name/*/result.json 2>/dev/null | wc -l; }
free() {
  out=$(nvidia-smi dmon -s um -c 10 | grep -v '^#')
  med=$(echo "$out" | awk '{print $2}' | sort -n | sed -n 5p)
  fb=$(echo "$out" | awk '{print $8}' | sort -n | tail -1)
  [ "$med" -le 30 ] && [ "$fb" -le 2000 ]
}
late() { [ "$(date +%H%M)" -ge 0615 ] && [ "$(date +%H%M)" -lt 1200 ]; }
while [ "$(count)" -lt "$N" ]; do
  if late; then echo "$(date +%FT%T) cutoff 06:15 reached, stopping" >> $LOG/driver_$name.log; exit 3; fi
  until free; do echo "$(date +%FT%T) GPU busy, waiting" >> $LOG/driver_$name.log; sleep 60; if late; then exit 3; fi; done
  before=$(count)
  echo "$(date +%FT%T) $name launching cell $((before+1))" >> $LOG/driver_$name.log
  $PY -m neural_trade.cli scenario run configs/scenarios/$name.yaml --store "$MAIN/runs" --max-cells 1 >> $LOG/run_$name.log 2>&1
  after=$(count)
  if [ "$after" -le "$before" ]; then echo "$(date +%FT%T) no new result, stopping" >> $LOG/driver_$name.log; exit 2; fi
done
echo "$(date +%FT%T) $name done: $(count) cells" >> $LOG/driver_$name.log
