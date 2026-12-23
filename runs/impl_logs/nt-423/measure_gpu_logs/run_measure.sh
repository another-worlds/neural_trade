#!/usr/bin/env bash
# NT-423 criterion 1: GPU timing of the screen's output checks, inside a quiet window (GPU_TIMING.lock).
# The lock is removed on exit, also on failure (trap).
set -u
BASE="D:/Разобрать/nt"
TREE="$BASE/nt_434"
OUTDIR="$TREE/runs/impl_logs/nt-423"
SCR="$BASE/nt_scratch_1223/nt423"
PY=C:/Users/Step/miniforge3/envs/nt/python
LOCK="$BASE/GPU_TIMING.lock"

cleanup() {
  [ -n "${SMI_PID:-}" ] && kill "$SMI_PID" 2>/dev/null
  [ -n "${TP_PID:-}" ] && kill "$TP_PID" 2>/dev/null
  taskkill //F //IM typeperf.exe >/dev/null 2>&1
  rm -f "$LOCK"
  echo "lock removed $(date '+%Y-%m-%d %H:%M:%S')" >> "$SCR/measure_console.log"
}
trap cleanup EXIT

echo "experimenter-maths NT-423 criterion 1 (GPU timing), worktree nt_434, start $(date '+%Y-%m-%d %H:%M:%S')" > "$LOCK"
echo "lock created $(date '+%Y-%m-%d %H:%M:%S')" > "$SCR/measure_console.log"

# light samplers: GPU state (PCIe link under load, pstate, util, memory) and system CPU, every 10 s
nvidia-smi --query-gpu=timestamp,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,pstate,clocks.sm,utilization.gpu,memory.used --format=csv -l 10 > "$SCR/smi_during.csv" 2>&1 &
SMI_PID=$!
typeperf "\Processor(_Total)\% Processor Time" -si 10 > "$SCR/cpu_during.csv" 2>&1 &
TP_PID=$!

cd "$TREE"
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$TREE/src" PYTHONIOENCODING=utf-8 NT_PREFLIGHT_CENSUS=skip
"$PY" runs/impl_logs/nt-423/measure_output_checks.py --store "$SCR/store" --max-trials 4 --repeats 2 \
    --out "$OUTDIR/measure_gpu.json" >> "$SCR/measure_console.log" 2>&1
echo "exit code $? at $(date '+%Y-%m-%d %H:%M:%S')" >> "$SCR/measure_console.log"
