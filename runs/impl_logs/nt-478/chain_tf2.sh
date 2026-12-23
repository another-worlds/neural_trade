#!/usr/bin/env bash
# NT-478, the second gate ask (--needs 3): on a scratch copy of the worktree, one process at a time, the whole fast part
# of tests/test_seed_ensemble.py and tests/test_run_evidence.py (TensorFlow tests included) as the baseline, then the
# 15 mutants whose killers load TensorFlow; finally the copy is compared with the worktree (restored, identical).
set -u
D="D:/Разобрать/nt/nt_scratch_1223/nt478"
WT="D:/Разобрать/nt/nt_478"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_PREFLIGHT_WORKERS=1
unset NT_BLOCK_TF
PY=C:/Users/Step/miniforge3/envs/nt/python
date '+gate asked %H:%M:%S' > "$D/chain2.gate"
if ! $PY "D:/Разобрать/nt/nt_scratch_1223/gate.py" --needs 3 >> "$D/chain2.gate" 2>&1; then
  echo "GATE-REFUSED"; tail -3 "$D/chain2.gate"; exit 3
fi
cd "$D" || exit 9
$PY -u mutants.py --tf > "$D/mutants_tf.log" 2>&1
echo "mutants exit $?" >> "$D/mutants_tf.log"
{ echo "copy against worktree (empty: identical):"; diff -rq -x __pycache__ "$WT/src" "$D/mut/src"; diff -rq -x __pycache__ "$WT/tests" "$D/mut/tests"; echo "diff done"; } >> "$D/mutants_tf.log" 2>&1
tail -45 "$D/mutants_tf.log"
