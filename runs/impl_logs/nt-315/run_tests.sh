#!/usr/bin/env bash
# NT-315: gate, then one local pytest run (tier 0, -x -n 2 at most). Usage: run_tests.sh <log name> <pytest args...>
set -u
LOG="D:/Разобрать/nt/nt_scratch_1223/nt315/$1.log"
shift
export PYTHONPATH="D:/Разобрать/nt/nt_315/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_PREFLIGHT_WORKERS=1
PY=C:/Users/Step/miniforge3/envs/nt/python
cd "D:/Разобрать/nt/nt_315" || exit 9
if ! $PY "D:/Разобрать/nt/nt_scratch_1223/gate.py"; then
  echo "GATE-TIMEOUT" | tee "$LOG"
  exit 3
fi
date '+start %H:%M:%S' | tee "$LOG"
$PY -m pytest -p no:cacheprovider -q "$@" 2>&1 | grep -v "ptxas\|CreateProcess" >> "$LOG"
code=${PIPESTATUS[0]}
date '+end %H:%M:%S' >> "$LOG"
tail -60 "$LOG"
exit "$code"
