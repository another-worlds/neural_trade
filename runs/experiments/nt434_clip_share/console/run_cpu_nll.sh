#!/usr/bin/env bash
# NT-434 CPU part 3, one suspect alone: calibrate false with only the NLL weight set to the calibrated value
# (LAMBDA_VAR 0.31; calibration chose 0.3149 at batch 64 and 0.3022 at batch 256), on trials 0 and 4 (LR 1e-4,
# batch 64 and 256, slice 2025-10-20, seed 0), so the per-step norms compare with calibrate false and calibrate true on
# the same trials. Starts after run_cpu.sh has ended (one process of mine at a time beside it), on the gate's GO.
set -u
TREE="D:/Разобрать/nt/nt_434"
OUT="$TREE/runs/experiments/nt434_clip_share/data"
DIR="D:/Разобрать/nt/nt_scratch_1223/nt434"
LOG="$DIR/cpu_console.log.nll"
PY=C:/Users/Step/miniforge3/envs/nt/python
GATE=C:/Users/Step/AppData/Local/Temp/claude/s/206376824944/scratchpad/gate.py
cd "$TREE"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$TREE/src" PYTHONIOENCODING=utf-8 NT_PREFLIGHT_CENSUS=skip
M=runs/experiments/nt434_clip_share/measure_grad_norms.py
echo "queued $(date '+%Y-%m-%d %H:%M:%S')" > "$LOG"
until grep -q "^end " "$DIR/cpu_console.log" 2>/dev/null; do sleep 20; done
echo "run_cpu.sh ended; gate $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
until "$PY" "$GATE" >> "$LOG" 2>&1; do echo "gate BUSY, retry" >> "$LOG"; done
"$PY" $M --out "$OUT/cpu_cal_false_lambda_var031.jsonl" --trials 0,4 --calibrate false --set LAMBDA_VAR=0.31 \
    --decompose begin_end --tag cpu_cal_false_lambda_var031 >> "$LOG" 2>&1
echo "nll exit $? $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
