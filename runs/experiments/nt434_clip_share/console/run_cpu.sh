#!/usr/bin/env bash
# NT-434 CPU part: calibrate true against calibrate false on the four grid cells (slice 2025-10-20, seed 0), as two
# parallel CPU processes, then the other 12 trials (both slices, both seeds) with calibrate false, as two processes.
# Each pair starts only on the machine gate's GO (tonight's rules).
set -u
TREE="D:/Разобрать/nt/nt_434"
OUT="$TREE/runs/experiments/nt434_clip_share/data"
LOG="D:/Разобрать/nt/nt_scratch_1223/nt434/cpu_console.log"
PY=C:/Users/Step/miniforge3/envs/nt/python
GATE=C:/Users/Step/AppData/Local/Temp/claude/s/206376824944/scratchpad/gate.py
cd "$TREE"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$TREE/src" PYTHONIOENCODING=utf-8 NT_PREFLIGHT_CENSUS=skip
M=runs/experiments/nt434_clip_share/measure_grad_norms.py
echo "start $(date '+%Y-%m-%d %H:%M:%S')" > "$LOG"
gate() { until "$PY" "$GATE" --max-commit 60 >> "$LOG" 2>&1; do echo "gate BUSY, retry" >> "$LOG"; done; }
gate
"$PY" $M --out "$OUT/cpu_cal_true.jsonl" --trials 0,4,8,12 --calibrate true --decompose begin_end --tag cpu_cal_true \
    > "$LOG.cal_true" 2>&1 &
P1=$!
"$PY" $M --out "$OUT/cpu_cal_false.jsonl" --trials 0,4,8,12 --calibrate false --decompose begin_end --tag cpu_cal_false \
    > "$LOG.cal_false" 2>&1 &
P2=$!
wait $P1; echo "cal_true exit $? $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
wait $P2; echo "cal_false exit $? $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
gate
"$PY" $M --out "$OUT/cpu_cal_false_rest_a.jsonl" --trials 1,2,3,5,6,7 --calibrate false --decompose none \
    --tag cpu_cal_false_rest > "$LOG.rest_a" 2>&1 &
P3=$!
"$PY" $M --out "$OUT/cpu_cal_false_rest_b.jsonl" --trials 9,10,11,13,14,15 --calibrate false --decompose none \
    --tag cpu_cal_false_rest > "$LOG.rest_b" 2>&1 &
P4=$!
wait $P3; echo "rest_a exit $? $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
wait $P4; echo "rest_b exit $? $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
echo "end $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
