#!/usr/bin/env bash
# NT-315: gate, then the identity proof and the CPU runs in one process (checks_driver.py). Exit 3 on a gate timeout.
set -u
LOG="D:/Разобрать/nt/nt_scratch_1223/nt315/checks.log"
export PYTHONPATH="D:/Разобрать/nt/nt_scratch_1223/nt315/pre_merge/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_PREFLIGHT_WORKERS=1
PY=C:/Users/Step/miniforge3/envs/nt/python
cd "D:/Разобрать/nt/nt_scratch_1223/nt315" || exit 9
if ! $PY "D:/Разобрать/nt/nt_scratch_1223/gate.py"; then
  echo "GATE-TIMEOUT" | tee "$LOG"
  exit 3
fi
date '+start %H:%M:%S' | tee "$LOG"
$PY checks_driver.py 2>&1 | grep -v "ptxas\|CreateProcess" >> "$LOG"
code=${PIPESTATUS[0]}
date '+end %H:%M:%S' >> "$LOG"
tail -60 "$LOG"
exit "$code"
