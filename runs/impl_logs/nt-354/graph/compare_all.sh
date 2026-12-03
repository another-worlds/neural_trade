#!/usr/bin/env bash
# Compare every base dump with its after dump (NT-354 criterion 3). Usage: compare_all.sh
cd "D:/Разобрать/nt/nt_354_scratch"
PY=C:/Users/Step/miniforge3/envs/nt/python
echo "after dumps made on: $(git -C D:/Разобрать/nt/nt_354 rev-parse HEAD)"
for model in tiny linear_indicators gru_small gru_attention; do
  for v in train_off train_on test_off; do
    $PY compare_dumps.py "base_${model}_${v}.json" "after_${model}_${v}.json"
    echo "  exit $?"
  done
done
