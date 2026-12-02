#!/bin/bash
# attribution screen driver: fold-major (the engine orders variant-major), one fold-spec per fold, same scenario name.
WT="D:/Разобрать/nt/nt_exp_funnel_night"; MAIN="D:/Разобрать/nt/neural_trade"
export PYTHONPATH="$WT/src" PYTHONIOENCODING=utf-8
PY=C:/Users/Step/miniforge3/envs/nt/python
OUT="$MAIN/runs/experiments/funnel_night_v1"; LOG="$OUT/logs"; name=funnel_night_v1_attrib
cd "$WT" || exit 1
count() { ls "$MAIN"/runs/scenarios/$name/*/result.json 2>/dev/null | wc -l; }
free() {
  out=$(nvidia-smi dmon -s um -c 10 | grep -v '^#')
  med=$(echo "$out" | awk '{print $2}' | sort -n | sed -n 5p)
  fb=$(echo "$out" | awk '{print $8}' | sort -n | tail -1)
  [ "$med" -le 30 ] && [ "$fb" -le 2000 ]
}
late() { [ "$(date +%H%M)" -ge 0615 ] && [ "$(date +%H%M)" -lt 1200 ]; }
for f in -10 -9 -8 -7 -6 -5 -4 -3 -2; do
  for i in 1 2 3; do
    if late; then echo "$(date +%FT%T) cutoff 06:15, stopping" >> $LOG/driver_attrib.log; exit 3; fi
    until free; do echo "$(date +%FT%T) GPU busy, waiting" >> $LOG/driver_attrib.log; sleep 60; if late; then exit 3; fi; done
    before=$(count)
    echo "$(date +%FT%T) fold $f launching (cells done $before)" >> $LOG/driver_attrib.log
    $PY -m neural_trade.cli scenario run $OUT/attrib_fold_specs/fold$f.yaml --store "$MAIN/runs" --max-cells 1 >> $LOG/run_attrib.log 2>&1
    after=$(count)
    if [ "$after" -le "$before" ]; then
      # a fold whose three cells are all done makes the launch a no-op: move to the next fold
      break
    fi
  done
done
echo "$(date +%FT%T) attrib finished: $(count) cells" >> $LOG/driver_attrib.log
