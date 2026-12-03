#!/usr/bin/env bash
# Dump the traced step graphs for NT-354, tag = base or after. Usage: dump_all.sh TAG
set -u
TAG="$1"
cd "D:/Разобрать/nt/nt_354_scratch"
export PYTHONPATH="D:/Разобрать/nt/nt_354/src" PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
PY=C:/Users/Step/miniforge3/envs/nt/python
echo "git rev-parse HEAD: $(git -C D:/Разобрать/nt/nt_354 rev-parse HEAD)  diff-stat: $(git -C D:/Разобрать/nt/nt_354 diff --stat -- src | tail -1)"
for model in tiny linear_indicators gru_small gru_attention; do
  for probe in off on; do
    $PY graph_dump.py "${TAG}_${model}_train_${probe}.json" --model "$model" --probe "$probe" --step train 2>&1 \
      | grep -v "ptxas\|CreateProcess\|^  MOD fn=.* T=int32"
  done
  $PY graph_dump.py "${TAG}_${model}_test_off.json" --model "$model" --probe off --step test 2>&1 \
    | grep -v "ptxas\|CreateProcess\|^  MOD fn=.* T=int32"
done
