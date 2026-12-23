#!/usr/bin/env bash
# NT-478: the gate (--needs N), then ONE local pytest process. Usage: run_tests.sh <needs> <log name> <pytest args...>
set -u
NEEDS="$1"; shift
LOG="D:/Разобрать/nt/nt_scratch_1223/nt478/$1.log"; shift
export PYTHONPATH="D:/Разобрать/nt/nt_478/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_PREFLIGHT_WORKERS=1
PY=C:/Users/Step/miniforge3/envs/nt/python
cd "D:/Разобрать/nt/nt_478" || exit 9
date '+gate asked %H:%M:%S' > "$LOG.gate"
if ! $PY "D:/Разобрать/nt/nt_scratch_1223/gate.py" --needs "$NEEDS" >> "$LOG.gate" 2>&1; then
  echo "GATE-REFUSED" | tee "$LOG"; tail -5 "$LOG.gate"; exit 3
fi
{ echo "git rev-parse HEAD: $(git rev-parse HEAD)"; git status --short -- src tests scripts | sed 's/^/  dirty: /'; date '+start %H:%M:%S'; } > "$LOG"
$PY -m pytest -p no:cacheprovider "$@" 2>&1 | grep -v "ptxas\|CreateProcess" >> "$LOG"
code=${PIPESTATUS[0]}
date '+end %H:%M:%S' >> "$LOG"
tail -40 "$LOG"
exit "$code"
