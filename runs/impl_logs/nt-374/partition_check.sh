#!/usr/bin/env bash
# NT-374 evidence 2: the shards partition the per-push selection exactly.
# For each shard, run ci.yml's own selection step (extracted by shard_plan.py), then collect with pytest exactly as
# the CI step does; union the node ids and diff them against the unsharded collection.
set -u
cd "D:/Разобрать/nt/nt_374"
export PYTHONPATH="D:/Разобрать/nt/nt_374/src" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TF_CPP_MIN_LOG_LEVEL=2
PY=C:/Users/Step/miniforge3/envs/nt/python
L=runs/impl_logs/nt-374
S="D:/Разобрать/nt/nt_qa/nt374"
mkdir -p "$S"
git rev-parse HEAD
SEL='not gpu and not slow'
ids() { grep '::' | tr -d '\r' | sort; }
$PY -m pytest -p no:cacheprovider tests -m "$SEL" --collect-only -q 2>/dev/null | ids > "$S/all.txt"
N=$($PY -c "import sys; sys.path.insert(0,'$L'); import shard_plan; print(shard_plan.shard_count())" | tr -d '\r')
: > "$S/union.txt"
for k in $(seq 1 "$N"); do
  $PY -c "import sys; sys.path.insert(0,'$L'); import shard_plan; print(shard_plan.selection_script())" > "$S/select.py"
  # Windows python writes CRLF; CI (Linux) writes LF.
  NT_SHARDS=$N NT_SHARD=$k $PY "$S/select.py" 2>/dev/null | tr -d '\r' > "$S/ignores_$k.txt"
  # shellcheck disable=SC2046
  $PY -m pytest -p no:cacheprovider tests $(cat "$S/ignores_$k.txt") -m "$SEL" --collect-only -q 2>/dev/null | ids > "$S/shard_$k.txt"
  echo "shard $k/$N: $(wc -l < "$S/shard_$k.txt") tests, $(wc -l < "$S/ignores_$k.txt") files ignored"
  cat "$S/shard_$k.txt" >> "$S/union.txt"
done
sort "$S/union.txt" > "$S/union_sorted.txt"
echo "unsharded: $(wc -l < "$S/all.txt") tests; union of shards: $(wc -l < "$S/union_sorted.txt") lines, $(sort -u "$S/union.txt" | wc -l) unique"
echo "duplicated across shards: $(sort "$S/union.txt" | uniq -d | wc -l)"
if diff "$S/all.txt" "$S/union_sorted.txt" > "$S/diff.txt"; then
  echo "diff unsharded vs union: EMPTY (exact partition)"
else
  echo "diff NOT empty:"
  head -20 "$S/diff.txt"
fi
