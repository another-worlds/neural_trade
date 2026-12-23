#!/usr/bin/env bash
# NT-376 batch: the touched test files, locally (tier 0), one pytest at a time
cd "D:/Разобрать/nt/nt_376"
export PYTHONPATH="$(pwd)/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TF_CPP_MIN_LOG_LEVEL=2
PY=C:/Users/Step/miniforge3/envs/nt/python
git rev-parse HEAD; git status --short tests
echo "--- NT-339 alone, fresh process (seeded test)"
$PY -m pytest -q -p no:cacheprovider "tests/test_served_epoch.py::test_the_learning_rate_of_each_epoch_is_read_at_its_start_whatever_the_callback_order" 2>&1 | tail -1
echo "--- NT-379, NT-346, NT-317 (new tests), -n 2"
$PY -m pytest -q -p no:cacheprovider -n 2 tests/test_mask_counts_nt379.py tests/test_probe_values_nt340.py "tests/test_trunk_input_norm.py::test_screen_statistics_never_read_validation_calibration_or_test_bars" --durations=5 2>&1 | tail -25
