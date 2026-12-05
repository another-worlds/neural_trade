#!/usr/bin/env bash
# NT-337 criterion 4: the fast suite and, alongside it, the engine test N_ENGINE times (processes started with the suite,
# 20 s apart, each its own --basetemp, kept for diff_stores.py on a failure).
# Usage: suite_with_engine.sh OUTDIR FAST_LOG [N_ENGINE] [N_WORKERS]   (defaults 3 and 8)
set -u
OUT="$1"; FAST_LOG="$2"; NE="${3:-3}"; NW="${4:-8}"
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$(pwd)/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
PY=C:/Users/Step/miniforge3/envs/nt/python
T="tests/test_experiment_engine.py::test_a_real_scenario_trains_scores_and_resumes_through_the_cli"
mkdir -p "$OUT"
HEAD="$(git rev-parse HEAD)"
echo "HEAD $HEAD fast suite (-n $NW) + $NE engine runs start $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/summary.log"
{ echo "HEAD $HEAD  $(date -u +%Y-%m-%dT%H:%M:%SZ)  pytest -q -p no:cacheprovider -m \"not slow\" -n $NW";
  "$PY" -m pytest -q -p no:cacheprovider -m "not slow" -n "$NW" 2>&1 | tail -40;
  echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ)"; } > "$FAST_LOG" 2>&1 &
FAST=$!
pids=()
for i in $(seq 1 "$NE"); do
  (
    sleep $((20 * (i - 1)))
    BT="$OUT/bt_$i"; rm -rf "$BT"
    { echo "HEAD $HEAD"; "$PY" -m pytest -q -p no:cacheprovider "$T" -vv --basetemp="$BT"; } > "$OUT/engine_$i.log" 2>&1
    rc=$?
    echo "engine run $i rc=$rc $(tail -1 "$OUT/engine_$i.log") $(date -u +%H:%M:%SZ) (fast suite running: $(kill -0 $FAST 2>/dev/null && echo yes || echo no))" >> "$OUT/summary.log"
    if [ $rc -ne 0 ]; then "$PY" "$(dirname "$0")/diff_stores.py" "$BT" >> "$OUT/summary.log" 2>&1; else rm -rf "$BT"; fi
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
wait "$FAST"
echo "fast suite: $(grep -E 'passed|failed' "$FAST_LOG" | tail -1)" >> "$OUT/summary.log"
echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/summary.log"
