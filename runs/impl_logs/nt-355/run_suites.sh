#!/usr/bin/env bash
# NT-355 tier 2 (OPERATING_MODEL "Test tiers"), as the lead asked: ruff; the fast suite at -n 8 without the census tests,
# then the census tests alone at -n 2 (they run out of memory under parallel load on this machine); the stability
# marker at -n 8. Each log starts with the git HEAD it ran on.
#   bash runs/impl_logs/nt-355/run_suites.sh
set -u
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
LOGS="$REPO/runs/impl_logs/nt-355"
PY=C:/Users/Step/miniforge3/envs/nt/python
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONPATH="$REPO/src"
cd "$REPO" || exit 1
HEAD="$(git rev-parse HEAD)"
filter() { grep -v "ptxas\|CreateProcess"; }
run() {  # log name, then the command
  local log="$LOGS/$1"; shift
  {
    echo "git HEAD: $HEAD"
    echo "cmd: $*"
    date
    "$@" 2>&1 | filter
    echo "exit: ${PIPESTATUS[0]}"
    date
  } > "$log" 2>&1
}
run ruff.log $PY -m ruff check src tests scripts
run fast_suite.log $PY -m pytest -q -p no:cacheprovider -m "not slow" -n 8 --ignore tests/test_preflight_configs.py
run preflight_configs.log $PY -m pytest -q -p no:cacheprovider -m "not slow" -n 2 tests/test_preflight_configs.py
run stability.log $PY -m pytest -q -p no:cacheprovider -m stability -n 8
echo "suites done on $HEAD"
