#!/usr/bin/env bash
# NT-478: ONE light pytest process without TensorFlow (no gate: night rules "Light tests without TF").
# Usage: run_light.sh <log name> <pytest args...>
set -u
LOG="D:/Разобрать/nt/nt_scratch_1223/nt478/$1.log"; shift
export PYTHONPATH="D:/Разобрать/nt/nt_478/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_PREFLIGHT_WORKERS=1 NT_BLOCK_TF=1
PY=C:/Users/Step/miniforge3/envs/nt/python
cd "D:/Разобрать/nt/nt_478" || exit 9
{ echo "git rev-parse HEAD: $(git rev-parse HEAD)"; git status --short -- src tests scripts | sed 's/^/  dirty: /'; date '+start %H:%M:%S'; } > "$LOG"
$PY -m pytest -p no:cacheprovider "$@" >> "$LOG" 2>&1
code=$?
date '+end %H:%M:%S' >> "$LOG"
tail -25 "$LOG"
exit "$code"
