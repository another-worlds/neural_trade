#!/usr/bin/env bash
# NT-434 CPU part 4: the other six LR 1e-4 trials (both slices, both seeds) with calibrate true, as two processes, so
# the calibrated side covers every LR 1e-4 trial, the half of the grid the rule fails uncalibrated. (The LR 1e-3 trials
# pass uncalibrated already and are not re-run calibrated: the machine was loaded.) Starts after run_cpu_nll.sh has
# ended (at most two processes of mine at a time), on the gate's GO.
set -u
TREE="D:/Разобрать/nt/nt_434"
OUT="$TREE/runs/experiments/nt434_clip_share/data"
DIR="D:/Разобрать/nt/nt_scratch_1223/nt434"
LOG="$DIR/cpu_console.log.calrest"
PY=C:/Users/Step/miniforge3/envs/nt/python
GATE=C:/Users/Step/AppData/Local/Temp/claude/s/206376824944/scratchpad/gate.py
cd "$TREE"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$TREE/src" PYTHONIOENCODING=utf-8 NT_PREFLIGHT_CENSUS=skip
M=runs/experiments/nt434_clip_share/measure_grad_norms.py
echo "queued $(date '+%Y-%m-%d %H:%M:%S')" > "$LOG"
until grep -q "^nll exit " "$DIR/cpu_console.log.nll" 2>/dev/null; do sleep 20; done
echo "run_cpu_nll.sh ended; gate $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
until "$PY" "$GATE" >> "$LOG" 2>&1; do echo "gate BUSY, retry" >> "$LOG"; done
"$PY" $M --out "$OUT/cpu_cal_true_rest_a.jsonl" --trials 1,2,3 --calibrate true --decompose none \
    --tag cpu_cal_true_rest > "$LOG.a" 2>&1 &
P1=$!
"$PY" $M --out "$OUT/cpu_cal_true_rest_b.jsonl" --trials 5,6,7 --calibrate true --decompose none \
    --tag cpu_cal_true_rest > "$LOG.b" 2>&1 &
P2=$!
wait $P1; echo "calrest_a exit $? $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
wait $P2; echo "calrest_b exit $? $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
echo "end $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
