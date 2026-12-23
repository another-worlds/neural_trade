#!/usr/bin/env bash
# NT-481: the TensorFlow tests of the item, one pytest process, -n 0, started on a GO of the memory gate.
#   bash tests_tf.sh <worktree> <src to import> <log name> [pytest args...]
# <src to import> is the worktree's src, or a copy of src/ alone (the BASE or a mutant of mutants.py): the tests run
# against it with -o pythonpath=<src>, as QA's mutation harness of NT-103 did.
W=$1
SRC=$2
NAME=$3
shift 3
PY=C:/Users/Step/miniforge3/envs/nt/python
LOG=$W/runs/impl_logs/nt-481/$NAME
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_PREFLIGHT_WORKERS=1 PYTHONPATH="$SRC"
cd "$W" || exit 2
{
  echo "=== $(date +%T) src=$SRC args=$*"
  $PY -m pytest -q -p no:cacheprovider -n 0 -o "pythonpath=$SRC" --durations=15 "$@" 2>&1 | grep -vE "^\s*$" | tail -80
  echo "=== end $(date +%T)"
} > "$LOG"
tail -40 "$LOG"
