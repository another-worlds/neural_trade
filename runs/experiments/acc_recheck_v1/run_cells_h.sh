#!/bin/bash
# acc_recheck_v1 parts H1 and H2: first waits for part B's driver to end, then the gate cell, H1 (18 cells), H2 (9 cells),
# one cell at a time, RUNBOOK GPU-free check before every launch. Resumable. A scenario stops when a launch adds no
# new result.json. Caps (wall time of running, the wait excluded): gate + H1 3 h (10800 s), H2 2 h (7200 s).
# The wait gives up at DEADLINE_EPOCH (03:30 local) if part B has not ended.
WT="D:/Разобрать/nt/nt_exp_acc_h"
MAIN="D:/Разобрать/nt/neural_trade"
cd "$WT" || exit 1
export PYTHONPATH="$WT/src" PYTHONIOENCODING=utf-8
PY=C:/Users/Step/miniforge3/envs/nt/python
LOG="$MAIN/runs/experiments/acc_recheck_v1/logs"
mkdir -p "$LOG"
DL="$LOG/driver_h.log"
BLOG="$LOG/driver_binance.log"
DEADLINE_EPOCH=${DEADLINE_EPOCH:-$(date -d "tomorrow 03:30" +%s)}
count() { ls "$MAIN"/runs/scenarios/$1/*/result.json 2>/dev/null | wc -l; }
free() {
  out=$(nvidia-smi dmon -s um -c 10 | grep -v '^#')
  med=$(echo "$out" | awk '{print $2}' | sort -n | sed -n 5p)
  fb=$(echo "$out" | awk '{print $8}' | sort -n | tail -1)
  [ "$med" -le 30 ] && [ "$fb" -le 2000 ]
}
echo "$(date -u +%FT%TZ) driver_h started, waiting for part B (deadline epoch $DEADLINE_EPOCH)" >> $DL
until grep -qE "all cells done|stopping|cap reached|done: 10 cells" "$BLOG" 2>/dev/null; do
  if [ "$(date +%s)" -gt "$DEADLINE_EPOCH" ]; then echo "$(date -u +%FT%TZ) part B did not end by the deadline, giving up" >> $DL; exit 4; fi
  sleep 300
done
echo "$(date -u +%FT%TZ) part B ended: $(tail -1 $BLOG)" >> $DL
SECONDS=0
run_scn() {  # name total cap_seconds
  name=$1; total=$2; cap=$3
  while [ "$(count $name)" -lt "$total" ]; do
    if [ "$SECONDS" -gt "$cap" ]; then echo "$(date -u +%FT%TZ) $name cap $cap s reached, stopping" >> $DL; return 3; fi
    until free; do echo "$(date -u +%FT%TZ) GPU busy, waiting" >> $DL; sleep 60; done
    before=$(count $name)
    echo "$(date -u +%FT%TZ) $name launching cell $((before+1)) (elapsed ${SECONDS}s)" >> $DL
    $PY -m neural_trade.cli scenario run configs/scenarios/$name.yaml --store "$MAIN/runs" --max-cells 1 >> $LOG/run_$name.log 2>&1
    after=$(count $name)
    if [ "$after" -le "$before" ]; then echo "$(date -u +%FT%TZ) $name no new result, stopping" >> $DL; return 2; fi
  done
  return 0
}
run_scn acc_recheck_hgate 1 10800
rc=$?
if [ $rc -eq 0 ]; then
  run_scn acc_recheck_h1 18 10800
  echo "$(date -u +%FT%TZ) H1 finished rc=$? (elapsed ${SECONDS}s)" >> $DL
fi
SECONDS=0
run_scn acc_recheck_h2 9 7200
echo "$(date -u +%FT%TZ) all cells done: H2 rc=$? (elapsed ${SECONDS}s)" >> $DL
