#!/usr/bin/env bash
# NT-481 criterion 4, the TensorFlow-free part: M12 and M15 against their own reader tests, and BASE (the unmutated
# copy of src/ alone) to show the harness passes them. One pytest process at a time, -n 0, NT_BLOCK_TF=1.
#   bash mutants_light.sh <worktree> <mutant dir>
W=$1
MUT=$2
PY=C:/Users/Step/miniforge3/envs/nt/python
LOG=$W/runs/impl_logs/nt-481/mutants_light.log
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_PREFLIGHT_WORKERS=1 NT_BLOCK_TF=1
cd "$W" || exit 2
TESTS="tests/test_longrun.py::test_the_best_epoch_is_what_the_run_selects_on tests/test_viz_training.py::test_the_best_epoch_is_what_the_run_selects_on"
: > "$LOG"
for m in BASE M12_longrun_val_loss M15_dashboard_val_loss; do
  PP="$MUT/$m/src"
  echo "=== $m ($(date +%T)) pythonpath=$PP" >> "$LOG"
  PYTHONPATH="$PP" $PY -m pytest -q -p no:cacheprovider -n 0 -m "not gpu and not slow and not tf" -o "pythonpath=$PP" $TESTS 2>&1 \
    | grep -E "^(FAILED|ERROR)|^E  |passed|failed|error" | cut -c1-220 >> "$LOG"
done
echo "end $(date +%T)" >> "$LOG"
