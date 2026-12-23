#!/usr/bin/env bash
# NT-376: does tests/tools/seed_reset.py give the verdict of a fresh process? Two known unseeded tests, at their
# unfixed versions (copied to tests/_nt376_proof_*.py from HEAD 417c46e7 and from 67b777bb's parent fix reverted):
#   A alone in a fresh process            -> expected FAIL ("Random ops require a seed")
#   seeder test, then A, no plugin        -> expected pass (the defect: an earlier test's seed hides it)
#   seeder test, then A, with the plugin  -> expected FAIL, as alone
cd "D:/Разобрать/nt/nt_376"
export PYTHONPATH="$(pwd)/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TF_CPP_MIN_LOG_LEVEL=2
PY=C:/Users/Step/miniforge3/envs/nt/python
git rev-parse HEAD
A1="tests/_nt376_proof_served_epoch.py::test_the_learning_rate_of_each_epoch_is_read_at_its_start_whatever_the_callback_order"
A2="tests/_nt376_proof_model_variants.py::test_direction_deep_zero_init_starts_the_head_at_the_skip_logit_and_defaults_on"
S="tests/_nt376_seeder.py::test_seeds_tensorflow"
for A in "$A1" "$A2"; do
  echo "=== $A"
  echo "--- alone, fresh process"
  $PY -m pytest -q -p no:cacheprovider "$A" 2>&1 | grep -E "passed|failed|Random ops require" | sort -u
  echo "--- after the seeder, no plugin"
  $PY -m pytest -q -p no:cacheprovider "$S" "$A" 2>&1 | grep -E "passed|failed|Random ops require" | sort -u
  echo "--- after the seeder, with -p tests.tools.seed_reset"
  $PY -m pytest -q -p no:cacheprovider -p tests.tools.seed_reset "$S" "$A" 2>&1 | grep -E "passed|failed|Random ops require" | sort -u
done
echo "=== xdist: the plugin loads in the workers (-n 1: seeder then A1 on the one worker)"
echo "--- -n 1, no plugin"
$PY -m pytest -q -p no:cacheprovider -n 1 "$S" "$A1" 2>&1 | grep -E "passed|failed|Random ops require" | sort -u
echo "--- -n 1, with -p tests.tools.seed_reset"
$PY -m pytest -q -p no:cacheprovider -p tests.tools.seed_reset -n 1 "$S" "$A1" 2>&1 | grep -E "passed|failed|Random ops require" | sort -u
