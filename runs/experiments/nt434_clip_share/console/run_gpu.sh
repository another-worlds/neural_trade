#!/usr/bin/env bash
# NT-434 GPU part: per-step pre-clip norms on example_6h, one trial per grid cell (slice 2025-10-20, seed 0),
# calibrate false (the spec's own) then calibrate true. One GPU job at a time: the two runs are sequential.
set -u
TREE="D:/Разобрать/nt/nt_434"
OUT="$TREE/runs/experiments/nt434_clip_share/data"
LOG="D:/Разобрать/nt/nt_scratch_1223/nt434/gpu_console.log"
PY=C:/Users/Step/miniforge3/envs/nt/python
mkdir -p "$OUT"
cd "$TREE"
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$TREE/src" PYTHONIOENCODING=utf-8 NT_PREFLIGHT_CENSUS=skip
echo "start $(date '+%Y-%m-%d %H:%M:%S')" > "$LOG"
"$PY" C:/Users/Step/AppData/Local/Temp/claude/s/206376824944/scratchpad/gate.py --max-commit 60 >> "$LOG" 2>&1 || { echo "gate BUSY" >> "$LOG"; exit 1; }
nvidia-smi --query-gpu=timestamp,pcie.link.gen.current,pcie.link.width.current,pstate,utilization.gpu,memory.used --format=csv >> "$LOG" 2>&1
"$PY" runs/experiments/nt434_clip_share/measure_grad_norms.py --out "$OUT/gpu_cal_false.jsonl" --trials 0,4,8,12 \
    --calibrate false --decompose begin_end --tag gpu_cal_false >> "$LOG" 2>&1
echo "run 1 exit $? at $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
"$PY" runs/experiments/nt434_clip_share/measure_grad_norms.py --out "$OUT/gpu_cal_true.jsonl" --trials 0,8 \
    --calibrate true --decompose begin_end --tag gpu_cal_true >> "$LOG" 2>&1
echo "run 2 exit $? at $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
nvidia-smi --query-gpu=timestamp,pstate,utilization.gpu,memory.used --format=csv >> "$LOG" 2>&1
echo "end $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
