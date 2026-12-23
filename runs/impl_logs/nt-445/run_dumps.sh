#!/bin/bash
# NT-445: before = 54f1cc5f (nt-168, QA'd), after = nt-445 (with origin/remediation/plan merged), and after with
# criterion 5 switched off. One store: the main checkout's runs/, read through scratch index copies. No TensorFlow.
PY=C:/Users/Step/miniforge3/envs/nt/python
S=D:/Разобрать/nt/nt_scratch_1223/nt-445
FIX=D:/Разобрать/nt/nt_168fix
MAIN=D:/Разобрать/nt/neural_trade
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_BLOCK_TF=1
set -e
cd "$MAIN"
PYTHONPATH="$S/src_54f/src" $PY "$S/dump_boards.py" --store "$MAIN/runs" --specs-dir configs/scenarios --index "$S/idx_b.sqlite" --out "$S/before.json"
PYTHONPATH="$FIX/src" $PY "$S/dump_boards.py" --store "$MAIN/runs" --specs-dir configs/scenarios --index "$S/idx_a.sqlite" --out "$S/after.json"
PYTHONPATH="$FIX/src" $PY "$S/dump_noshort.py" --store "$MAIN/runs" --specs-dir configs/scenarios --index "$S/idx_n.sqlite" --out "$S/after_noshort.json"
echo done
