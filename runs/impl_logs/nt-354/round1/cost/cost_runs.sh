#!/usr/bin/env bash
# NT-354 repair round 1: the probe's cost on the CPU, old (the gather Jacobian, e3c679a5) against new (the per-row
# forward pass and VJP, nt-354c) and against probe off, gru_attention, batch 64, 10 steps, probed at 3, 6, 9.
# Sequential runs in the order old, new, off, old, new (the machine is shared; the order spreads drift).
set -u
cd "D:/Разобрать/nt/nt_354c_scratch"
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
PY=C:/Users/Step/miniforge3/envs/nt/python
OLD="D:/Разобрать/nt/nt_354c_scratch/base_src/src"
NEW="D:/Разобрать/nt/nt_354c/src"
run() {  # tag src variant
  PYTHONPATH="$2" $PY exp_probe.py "cost_$1.json" --model gru_attention --variant "$3" --every 3 --steps 10 --batch 64 \
    > "cost_$1.out" 2> "cost_$1.err"
  echo "$1 exit $? $(tail -1 cost_$1.out | cut -c1-200)"
}
run old1 "$OLD" current
run new1 "$NEW" current
run off1 "$NEW" off
run old2 "$OLD" current
run new2 "$NEW" current
