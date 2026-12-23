#!/usr/bin/env bash
cd "D:/Разобрать/nt/nt_376"
export PYTHONPATH="$(pwd)/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TF_CPP_MIN_LOG_LEVEL=2
PY=C:/Users/Step/miniforge3/envs/nt/python
git rev-parse HEAD
$PY -m pytest -q -p no:cacheprovider -n 2 tests/test_mask_counts_nt379.py "tests/test_trunk_input_norm.py::test_screen_statistics_never_read_validation_calibration_or_test_bars" --durations=3 -W ignore 2>&1 | grep -v "^  C:\|Warning\|warn_or_fail" | tail -60
