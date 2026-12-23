#!/bin/bash
# Back-to-back before/after board dumps (NT-168/171/364). Before = the main checkout's src, after = this worktree's src.
# Both read the same store through a scratch copy of its index; nothing is written to a store's own index.
PY=C:/Users/Step/miniforge3/envs/nt/python
S=D:/Разобрать/nt/nt_scratch_1223/nt-168
WT=D:/Разобрать/nt/nt_168
MAIN=D:/Разобрать/nt/neural_trade
L=$WT/runs/impl_logs/nt-168
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
set -e
# 1. every scenario of the main checkout's store
cd "$MAIN"
PYTHONPATH="$MAIN/src" $PY "$L/dump_boards.py" --store "$MAIN/runs" --specs-dir configs/scenarios --index "$S/idx_b.sqlite" --out "$S/main_before.json"
PYTHONPATH="$WT/src" $PY "$L/dump_boards.py" --store "$MAIN/runs" --specs-dir configs/scenarios --index "$S/idx_a.sqlite" --out "$S/main_after.json"
# 2. loss_prune_v1 in the worktree's store, where supersede.json lives
cd "$WT"
PYTHONPATH="$MAIN/src" $PY "$L/dump_boards.py" --store "$WT/runs" --specs-dir configs/scenarios --index "$S/idx_lb.sqlite" --out "$S/lp_before.json" --scenario loss_prune_v1
PYTHONPATH="$WT/src" $PY "$L/dump_boards.py" --store "$WT/runs" --specs-dir configs/scenarios --index "$S/idx_la.sqlite" --out "$S/lp_after.json" --scenario loss_prune_v1
{ git -C "$WT" rev-parse HEAD; git -C "$MAIN" rev-parse HEAD; $PY "$L/diff_boards.py" "$S/main_before.json" "$S/main_after.json"; } > "$L/boards_diff.txt"
{ git -C "$WT" rev-parse HEAD; $PY "$L/diff_boards.py" "$S/lp_before.json" "$S/lp_after.json"; } > "$L/boards_diff_loss_prune_v1.txt"
echo done
