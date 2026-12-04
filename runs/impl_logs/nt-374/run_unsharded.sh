#!/usr/bin/env bash
# NT-374: the unsharded CI selection on this machine, with coverage and per-test timings (the "before" list).
# The census file runs alone at -n 2 (memory trap on this machine) and appends to the same coverage data.
set -u
cd "D:/Разобрать/nt/nt_374"
export PYTHONPATH="D:/Разобрать/nt/nt_374/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TF_CPP_MIN_LOG_LEVEL=2 PYTHONHASHSEED=0
PY=C:/Users/Step/miniforge3/envs/nt/python
L=runs/impl_logs/nt-374
S="D:/Разобрать/nt/nt_qa/nt374"
mkdir -p "$S"
export COVERAGE_FILE="$S/.coverage.unsharded"
rm -f "$S"/.coverage.unsharded*
git rev-parse HEAD
date
$PY -m pytest -q -p no:cacheprovider -m "not gpu and not slow" -n 8 --timeout=600 \
  --ignore tests/test_preflight_configs.py --durations=60 --junitxml=$L/junit_unsharded_main.xml \
  --cov=neural_trade --cov-report=
echo "EXIT main $?"
date
$PY -m pytest -q -p no:cacheprovider -m "not gpu and not slow" -n 2 --timeout=600 \
  tests/test_preflight_configs.py --durations=20 --junitxml=$L/junit_unsharded_census.xml \
  --cov=neural_trade --cov-append --cov-report=
echo "EXIT census $?"
date
$PY -m coverage json -o "$S/coverage_unsharded.json"
$PY -m coverage report | tail -n 3
