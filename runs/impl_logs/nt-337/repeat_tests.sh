#!/usr/bin/env bash
# NT-337 criterion 3: the two tests/test_screen.py checks 5 times each and the probe test, each run its own pytest
# process (fresh interpreter), serially. Usage: repeat_tests.sh LOG [N_SCREEN] [N_PROBE]
set -u
LOG="$1"; N="${2:-5}"; M="${3:-3}"
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$(pwd)/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
PY=C:/Users/Step/miniforge3/envs/nt/python
{
  echo "HEAD $(git rev-parse HEAD)  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for t in \
    "tests/test_screen.py::test_reused_first_trial_matches_a_fresh_trial_of_the_same_config_and_seed" \
    "tests/test_screen.py::test_reused_later_trial_matches_an_independent_fresh_run_with_default_dropout_and_noise" \
    "tests/test_stability_harness.py::test_the_probe_does_not_change_training_epoch_metrics_are_bitwise_equal_and_verdicts_equal"; do
    n="$N"; case "$t" in *stability_harness*) n="$M";; esac
    for i in $(seq 1 "$n"); do
      r=$("$PY" -m pytest -q -p no:cacheprovider "$t" 2>&1 | tail -1)
      echo "run $i  ${t##*::}  ->  $r"
    done
  done
  echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$LOG" 2>&1
