#!/bin/bash
# Repair round 1: before = e2a37c5f (the QA'd head), after = the nt_168fix worktree. Same store (the main checkout's
# runs/ read through scratch index copies), plus loss_prune_v1 with the branch's supersede.json in a scratch store copy.
PY=C:/Users/Step/miniforge3/envs/nt/python
S=D:/Разобрать/nt/nt_scratch_1223/nt-168
FIX=D:/Разобрать/nt/nt_168fix
MAIN=D:/Разобрать/nt/neural_trade
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
set -e
cd "$MAIN"
PYTHONPATH="$S/src_e2a/src" $PY "$S/dump_boards.py" --store "$MAIN/runs" --specs-dir configs/scenarios --index "$S/r1_idx_b.sqlite" --out "$S/r1_before.json"
PYTHONPATH="$FIX/src" $PY "$S/dump_boards.py" --store "$MAIN/runs" --specs-dir configs/scenarios --index "$S/r1_idx_a.sqlite" --out "$S/r1_after.json"
$PY "$S/diff_boards.py" "$S/r1_before.json" "$S/r1_after.json" > "$S/r1_boards_diff.txt"
echo done
