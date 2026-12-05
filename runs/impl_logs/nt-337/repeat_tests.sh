#!/usr/bin/env bash
# NT-337 criterion 3: the two tests/test_screen.py checks N_SCREEN times each and the probe test N_PROBE times, each
# run its own pytest process (fresh interpreter), serially; before each run, wait while the commit charge is above
# 60 GB or C: has under 10 GB free (RUNBOOK "Traps on this machine").
# Usage: repeat_tests.sh LOG [N_SCREEN] [N_PROBE]
set -u
LOG="$1"; N="${2:-5}"; M="${3:-3}"
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$(pwd)/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
PY=C:/Users/Step/miniforge3/envs/nt/python
guard() {
  while true; do
    read -r commit freec < <(powershell -NoProfile -Command "\$os = Get-CimInstance Win32_OperatingSystem; [math]::Round((\$os.TotalVirtualMemorySize - \$os.FreeVirtualMemory) / 1MB).ToString() + ' ' + [math]::Round((Get-PSDrive C).Free / 1GB).ToString()")
    if [ "${commit:-0}" -le 60 ] && [ "${freec:-99}" -ge 10 ]; then return; fi
    echo "   waiting: commit ${commit} GB, C: ${freec} GB free $(date -u +%H:%M:%SZ)"
    sleep 30
  done
}
{
  echo "HEAD $(git rev-parse HEAD)  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for t in \
    "tests/test_screen.py::test_reused_first_trial_matches_a_fresh_trial_of_the_same_config_and_seed" \
    "tests/test_screen.py::test_reused_later_trial_matches_an_independent_fresh_run_with_default_dropout_and_noise" \
    "tests/test_stability_harness.py::test_the_probe_does_not_change_training_epoch_metrics_are_bitwise_equal_and_verdicts_equal"; do
    n="$N"; case "$t" in *stability_harness*) n="$M";; esac
    for i in $(seq 1 "$n"); do
      guard
      r=$("$PY" -m pytest -q -p no:cacheprovider "$t" 2>&1 | tail -1)
      echo "run $i  ${t##*::}  ->  $r  $(date -u +%H:%M:%SZ)"
    done
  done
  echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$LOG" 2>&1
