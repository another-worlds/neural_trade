#!/bin/bash
cd "D:/Разобрать/nt/nt_380"
PY=C:/Users/Step/miniforge3/envs/nt/python
LOG=runs/impl_logs/nt-380/r1_tf.log
echo "gate asked $(date +%H:%M:%S)" > $LOG
$PY "D:/Разобрать/nt/nt_scratch_1223/gate.py" --needs 7 >> $LOG 2>&1 || { echo "gate refused $(date +%H:%M:%S)" >> $LOG; exit 3; }
echo "GO $(date +%H:%M:%S), head $(git rev-parse --short HEAD) with the working tree's edits" >> $LOG
NT_PREFLIGHT_WORKERS=1 PYTHONPATH="D:/Разобрать/nt/nt_380/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 \
  $PY -m pytest -q -p no:cacheprovider -n 0 -rfE \
  tests/test_preflight_census_stages.py \
  "tests/test_preflight.py::test_a_hinge_knob_the_code_stops_reading_fails_the_census" \
  "tests/test_preflight_side_by_side.py::test_the_census_runs_its_subprocesses_as_the_plan_says_and_records_it" \
  >> $LOG 2>&1
echo "exit $? at $(date +%H:%M:%S)" >> $LOG
