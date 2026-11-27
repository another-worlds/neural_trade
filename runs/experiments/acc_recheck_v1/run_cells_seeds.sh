#!/bin/bash
# acc_recheck_v1 part S: repro cell first, then the 10 seed cells, one cell at a time, RUNBOOK GPU-free check
# before every launch. Resumable. Stops when a launch adds no new result.json or after 2.5 h wall (9000 s).
WT="D:/Разобрать/nt/nt_exp_acc_seeds"
MAIN="D:/Разобрать/nt/neural_trade"
cd "$WT" || exit 1
export PYTHONPATH="$WT/src" PYTHONIOENCODING=utf-8
PY=C:/Users/Step/miniforge3/envs/nt/python
LOG="$MAIN/runs/experiments/acc_recheck_v1/logs"
mkdir -p "$LOG"
count() { ls "$MAIN"/runs/scenarios/$1/*/result.json 2>/dev/null | wc -l; }
free() {
  out=$(nvidia-smi dmon -s um -c 10 | grep -v '^#')
  med=$(echo "$out" | awk '{print $2}' | sort -n | sed -n 5p)
  fb=$(echo "$out" | awk '{print $8}' | sort -n | tail -1)
  [ "$med" -le 30 ] && [ "$fb" -le 2000 ]
}
run_scn() {  # name total
  name=$1; total=$2
  while [ "$(count $name)" -lt "$total" ]; do
    if [ "$SECONDS" -gt "${CAP:-9000}" ]; then echo "$(date -u +%FT%TZ) 2.5 h cap reached, stopping" >> $LOG/driver.log; exit 3; fi
    until free; do echo "$(date -u +%FT%TZ) GPU busy, waiting" >> $LOG/driver.log; sleep 60; done
    before=$(count $name)
    echo "$(date -u +%FT%TZ) $name launching cell $((before+1)) (elapsed ${SECONDS}s)" >> $LOG/driver.log
    $PY -m neural_trade.cli scenario run configs/scenarios/$name.yaml --store "$MAIN/runs" --max-cells 1 >> $LOG/run_$name.log 2>&1
    after=$(count $name)
    if [ "$after" -le "$before" ]; then echo "$(date -u +%FT%TZ) no new result, stopping" >> $LOG/driver.log; exit 2; fi
  done
}
run_scn acc_recheck_repro 1
run_scn acc_recheck_seeds 10
echo "$(date -u +%FT%TZ) all cells done (elapsed ${SECONDS}s)" >> $LOG/driver.log
