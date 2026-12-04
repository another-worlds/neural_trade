#!/usr/bin/env bash
# NT-355 evidence on the committed head (CPU only): golden (bitwise), op counts per source, the F1 probe, mutations.
#   bash runs/impl_logs/nt-355/run_evidence.sh <base src dir> <scratch dir>
# <base src dir>: 526a4981's src/ (git archive 526a4981 src | tar -x -C <dir>); <scratch dir>: for the mutants.
set -u
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
LOGS="$REPO/runs/impl_logs/nt-355"
BASE_SRC="$1"
SCRATCH="$2"
PY=C:/Users/Step/miniforge3/envs/nt/python
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONPATH="$REPO/src"
cd "$REPO" || exit 1
HEAD="$(git rev-parse HEAD)"
filter() { grep -v "ptxas\|CreateProcess\|cuda_driver\|cuda_diagnostics\|cpu_feature_guard\|rebuild TensorFlow\|dso_loader\|cudart_stub"; }

# 1. golden: the wide record, bit for bit (atol 0, rtol 0) and at the script's default tolerance
{
  echo "git HEAD: $HEAD"
  echo "cmd: scripts/golden_run.py verify tests/fixtures/golden_nt312.npz --setup wide --atol 0 --rtol 0"
  date
  $PY scripts/golden_run.py verify tests/fixtures/golden_nt312.npz --setup wide --atol 0 --rtol 0 2>&1 | filter \
    | grep -E "^\[golden\]|^   (ok|FAIL)|by prefix|golden_equal"
  echo "exit: ${PIPESTATUS[0]}"
  date
} > "$LOGS/golden_head.log" 2>&1

# 2. op counts: base commit, head, and head with the base's bookkeeping on all sources but one
count() {  # label, out, src, [base sources]
  if [ $# -ge 4 ]; then
    $PY "$LOGS/count_ops.py" --src "$3" --csv binance_btcusdt_1min_ccxt.csv --out "$LOGS/$2" --label "$1" \
      --base-sources "$4" 2>&1 | filter | grep -E '"(top_ops|library_ops|total_ops)"|Traceback|Error'
  else
    $PY "$LOGS/count_ops.py" --src "$3" --csv binance_btcusdt_1min_ccxt.csv --out "$LOGS/$2" --label "$1" 2>&1 \
      | filter | grep -E '"(top_ops|library_ops|total_ops)"|Traceback|Error'
  fi
}
{
  echo "git HEAD: $HEAD"
  date
  count "base 526a4981" ops_base.json "$BASE_SRC"
  count "head, base bookkeeping on all 3" ops_head_base_all.json "$REPO/src" masks,contrib,clip
  count "head, new masks only" ops_head_new_masks.json "$REPO/src" contrib,clip
  count "head, new contrib only" ops_head_new_contrib.json "$REPO/src" masks,clip
  count "head, new clip only" ops_head_new_clip.json "$REPO/src" masks,contrib
  count "head, BaseBookkeepingModel none" ops_head_base_none.json "$REPO/src" none
  count "head (CustomTrainModel)" ops_head.json "$REPO/src"
  date
} > "$LOGS/count_ops.log" 2>&1
{
  echo "git HEAD: $HEAD"
  echo "== the whole change, and the base logic re-built on head (must equal the base commit)"
  $PY "$LOGS/compare_ops.py" "$LOGS/ops_base.json" "$LOGS/ops_head_base_all.json" "$LOGS/ops_head.json"
  echo "== one source at a time (head with the base's bookkeeping on the other two)"
  for s in masks contrib clip; do
    $PY "$LOGS/compare_ops.py" "$LOGS/ops_head_base_all.json" "$LOGS/ops_head_new_$s.json"
  done
  echo "== all three new through BaseBookkeepingModel(base_sources=()) against CustomTrainModel (must be equal)"
  $PY "$LOGS/compare_ops.py" "$LOGS/ops_head_base_none.json" "$LOGS/ops_head.json"
} > "$LOGS/ops_compare.txt" 2>&1

# 3. the F1 probe: build-to-build reproducibility with Grappler's arithmetic rewrite off and on
{
  echo "git HEAD: $HEAD"
  echo "cmd: probe_f1.py off base,new,new,base ; probe_f1.py on base,base,base,base ; probe_f1.py on base,new,new,base"
  date
  for args in "off base,new,new,base" "on base,base,base,base" "on base,new,new,base"; do
    echo "== rewrite $args"
    $PY "$LOGS/probe_f1.py" $args 2>&1 | grep -E "^(base|new)"
  done
  date
} > "$LOGS/probe_f1.log" 2>&1

# 4. mutations: the equivalence test must fail on each one-line change to the NT-355 code
{
  date
  $PY "$LOGS/mutations.py" "$SCRATCH"
  echo "exit: $?"
  date
} > "$LOGS/mutations.log" 2>&1

# 5. the gradient probe on: the same comparison (the probe snapshots and restores the mask counters)
{
  date
  $PY "$LOGS/probe_on_equivalence.py" 2>&1 | filter | grep -v "LAMBDA_VAC > 0\|randrange"
  echo "exit: ${PIPESTATUS[0]}"
  date
} > "$LOGS/probe_on_equivalence.log" 2>&1
echo "evidence done on $HEAD"
