#!/usr/bin/env bash
# NT-374: the four CI shards run one after another on this machine, each as ci.yml runs it (its own --ignore list,
# coverage data and junit), then `coverage combine` as the coverage job does. Doubles as the tier-2 fast suite.
# The census file runs alone at -n 2 inside its shard (memory trap on this machine), appending to that shard's data.
set -u
cd "D:/Разобрать/nt/nt_374"
export PYTHONPATH="D:/Разобрать/nt/nt_374/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TF_CPP_MIN_LOG_LEVEL=2 PYTHONHASHSEED=0
PY=C:/Users/Step/miniforge3/envs/nt/python
L=runs/impl_logs/nt-374
S="D:/Разобрать/nt/nt_qa/nt374/sharded"
CENSUS=tests/test_preflight_configs.py
rm -rf "$S"; mkdir -p "$S"
git rev-parse HEAD
N=$($PY -c "import sys; sys.path.insert(0,'$L'); import shard_plan; print(shard_plan.shard_count())" | tr -d '\r')
$PY -c "import sys; sys.path.insert(0,'$L'); import shard_plan; print(shard_plan.selection_script())" > "$S/shard_select.py"
for k in $(seq 1 "$N"); do
  NT_SHARDS=$N NT_SHARD=$k $PY "$S/shard_select.py" 2>"$S/files_$k.txt" | tr -d '\r' > "$S/ignores_$k.txt"
  export COVERAGE_FILE="$S/.coverage.shard$k"
  extra=""
  if ! grep -q -- "--ignore=$CENSUS" "$S/ignores_$k.txt"; then extra="--ignore=$CENSUS"; fi
  echo "=== shard $k/$N $(date)"
  t0=$(date +%s)
  # shellcheck disable=SC2046
  $PY -m pytest -q -p no:cacheprovider tests $(cat "$S/ignores_$k.txt") $extra -m "not gpu and not slow" -n 8 \
    --timeout=600 --junitxml=$L/junit_shard$k.xml --cov=neural_trade --cov-report= 2>&1 | tail -n 4
  echo "EXIT shard $k ${PIPESTATUS[0]} wall $(( $(date +%s) - t0 )) s"
  if [ -n "$extra" ]; then
    $PY -m pytest -q -p no:cacheprovider "$CENSUS" -m "not gpu and not slow" -n 2 --timeout=600 \
      --junitxml=$L/junit_shard${k}_census.xml --cov=neural_trade --cov-append --cov-report= 2>&1 | tail -n 2
    echo "EXIT shard $k census ${PIPESTATUS[0]}"
  fi
done
echo "=== combine $(date)"
unset COVERAGE_FILE
cd "$S"
cp "D:/Разобрать/nt/nt_374/pyproject.toml" .   # the [tool.coverage] config, as in the checkout (no .py file here may shadow a stdlib module)
$PY -m coverage combine .coverage.shard*
$PY -m coverage json -o coverage_sharded.json
$PY -m coverage report | tail -n 2
cd "D:/Разобрать/nt/nt_374"
echo "=== coverage: sharded-and-combined against the unsharded run (run_unsharded.sh)"
$PY -c "
import json
a = json.load(open('D:/Разобрать/nt/nt_qa/nt374/coverage_unsharded.json'))
b = json.load(open('$S/coverage_sharded.json'))
ta, tb = a['totals']['percent_covered'], b['totals']['percent_covered']
print(f'unsharded {ta:.3f}%  ({a[\"totals\"][\"covered_lines\"]}/{a[\"totals\"][\"num_statements\"]})')
print(f'sharded   {tb:.3f}%  ({b[\"totals\"][\"covered_lines\"]}/{b[\"totals\"][\"num_statements\"]})')
print(f'difference {tb - ta:+.3f} points; within 0.1: {abs(tb - ta) <= 0.1}')
"
$PY scripts/check_coverage.py "$S/coverage_sharded.json"
