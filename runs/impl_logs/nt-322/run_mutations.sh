#!/bin/sh
# NT-322: run each mutation against tests/test_direction_skip_init.py, then revert (git checkout -- src).
WT="D:/Разобрать/nt/nt_322"
PY=C:/Users/Step/miniforge3/envs/nt/python
OUT="$WT/runs/impl_logs/nt-322/mutations"
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONPATH="$WT/src"
cd "$WT" || exit 1
for m in "$@"; do
  { echo "HEAD $(git rev-parse HEAD) + mutation $m"
    $PY "$WT/runs/impl_logs/nt-322/mutate.py" "$WT" "$m" || { git checkout -- src; continue; }
    git diff --stat -- src
    $PY -m pytest -q -p no:cacheprovider -n 4 tests/test_direction_skip_init.py -W ignore::DeprecationWarning 2>&1 \
      | grep -E "^(FAILED|ERROR)|passed|failed" ; } > "$OUT/$m.log" 2>&1
  echo "== $m: $(tail -1 "$OUT/$m.log")"
  grep "^FAILED" "$OUT/$m.log" | sed 's/ - .*//'
  git checkout -- src
done
git status -s -- src
