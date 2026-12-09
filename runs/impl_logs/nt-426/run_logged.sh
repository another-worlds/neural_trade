#!/usr/bin/env bash
# NT-426: run one test command from the checkout root and write its log, the first line being the HEAD it ran on.
# Usage: bash runs/impl_logs/nt-426/run_logged.sh <log file> <command...>
# The log drops TensorFlow's "ptxas ... CreateProcess" and cuInit noise lines; everything else is kept.
set -u
root="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$root" || exit 2
log="$1"; shift
export PYTHONPATH="$root/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
{
  echo "git rev-parse HEAD: $(git rev-parse HEAD)"
  st="$(git status --porcelain -- src tests scripts)"
  [ -n "$st" ] && echo "working tree not clean under src/tests/scripts: $st"
  echo "command: $*"
  echo "started: $(date '+%Y-%m-%d %H:%M:%S')"
} > "$log"
start=$(date +%s)
"$@" 2>&1 | grep -v -E "ptxas|CreateProcess|cuInit|CUDA_ERROR_NO_DEVICE" >> "$log"
rc=${PIPESTATUS[0]}
echo "finished: $(date '+%Y-%m-%d %H:%M:%S'); wall $(( $(date +%s) - start )) s; exit code $rc" >> "$log"
exit "$rc"
