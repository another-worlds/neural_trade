#!/usr/bin/env bash
# NT-337 criterion 4: run the engine test up to K times (each its own pytest process, its own --basetemp kept for
# diff_stores.py), stop at the first failure. Usage: engine_repro.sh OUTDIR K [label]
set -u
OUT="$1"; K="${2:-6}"; LABEL="${3:-}"
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$(pwd)/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
PY=C:/Users/Step/miniforge3/envs/nt/python
T="tests/test_experiment_engine.py::test_a_real_scenario_trains_scores_and_resumes_through_the_cli"
mkdir -p "$OUT"
echo "HEAD $(git rev-parse HEAD) $LABEL start $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/summary.log"
for i in $(seq 1 "$K"); do
  BT="$OUT/bt_$i"
  rm -rf "$BT"
  "$PY" -m pytest -q -p no:cacheprovider "$T" -vv --basetemp="$BT" > "$OUT/run_$i.log" 2>&1
  rc=$?
  echo "run $i rc=$rc $(tail -1 "$OUT/run_$i.log") $(date -u +%H:%M:%SZ)" >> "$OUT/summary.log"
  if [ $rc -ne 0 ]; then
    "$PY" "$(dirname "$0")/diff_stores.py" "$BT" >> "$OUT/summary.log" 2>&1
    break
  fi
  rm -rf "$BT"
done
echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/summary.log"
