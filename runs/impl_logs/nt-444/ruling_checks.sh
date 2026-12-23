#!/bin/bash
# NT-444, the lead's ruling of 2026-12-23: the light checks after the change, one process at a time after ONE gate
# start (--needs 3 covers a chain of single processes), then (step "cpu") the CPU run after its own gate (--needs 6).
set -u
cd "D:/Разобрать/nt/nt_444" || exit 1
PY=C:/Users/Step/miniforge3/envs/nt/python
GATE=D:/Разобрать/nt/nt_scratch_1223/gate.py
export PYTHONPATH="D:/Разобрать/nt/nt_444/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_PREFLIGHT_WORKERS=1
LOG=runs/impl_logs/nt-444
SCR=D:/Разобрать/nt/nt_scratch_1223/nt444
step="${1:-light}"

if [ "$step" = light ]; then
  {
    echo "NT-444 light tests after the ruling of 2026-12-23, on $(git rev-parse HEAD) (+ uncommitted: $(git status --porcelain -- src tests scripts | wc -l) files), started $(date)"
    echo "command: pytest -q -p no:cacheprovider -n 0 -m 'not slow' tests/test_screen.py tests/test_screen_clip_nt444.py tests/test_screen_masked_and_outputs.py tests/test_screen_output_checks_nt423.py tests/test_screen_resume_nt091.py tests/test_screen_preflight.py tests/test_data_end_nt091.py"
    $PY $GATE --needs 3 --timeout 540 || { echo "gate refused $(date)"; exit 3; }
    $PY -m pytest -q -p no:cacheprovider -n 0 -m "not slow" tests/test_screen.py tests/test_screen_clip_nt444.py \
      tests/test_screen_masked_and_outputs.py tests/test_screen_output_checks_nt423.py tests/test_screen_resume_nt091.py \
      tests/test_screen_preflight.py tests/test_data_end_nt091.py
    echo "pytest exit $? at $(date)"
  } > $LOG/light_tests_ruling.txt 2>&1
  tail -4 $LOG/light_tests_ruling.txt
  grep -q "gate refused" $LOG/light_tests_ruling.txt && exit 3
  # the maths presentation's reader: through screen.clip_fields, the committed l1 rows must give the same data
  $PY $SCR/extract_math_check.py > $LOG/extract_math_check.txt 2>&1
  echo "extract_math check exit $? at $(date)" >> $LOG/extract_math_check.txt
  tail -3 $LOG/extract_math_check.txt
  $PY $LOG/old_rule_scenarios.py > /dev/null 2> $SCR/old_rule_scenarios.stderr.txt
  echo "scenarios exit $? at $(date)"
  $PY $LOG/mutations.py --ruling 2>&1 | tail -12
  echo "mutations exit $? at $(date)"
fi

if [ "$step" = cpu ]; then
  {
    echo "NT-444 criterion 3 CPU run after the ruling (--plan ${CPU_PLAN}) on $(git rev-parse HEAD), asked the gate at $(date)"
    if $PY $GATE --needs 6 --timeout 540; then
      echo "started $(date)"
      $PY $SCR/extract_math_check.py > $LOG/extract_math_check.txt 2>&1
      echo "extract_math check exit $? at $(date)" >> $LOG/extract_math_check.txt
      tail -4 $LOG/extract_math_check.txt
      $PY $LOG/run_example_6h.py --plan "${CPU_PLAN}" --stop-after "${STOP_AFTER:-12:50}" --hard-stop "${HARD_STOP:-13:01}"
      echo "run_example_6h exit $? at $(date)"
    else
      echo "gate refused $(date)"
    fi
  } >> $SCR/cpu_run_console.txt 2>&1
  tail -5 $SCR/cpu_run_console.txt
fi
