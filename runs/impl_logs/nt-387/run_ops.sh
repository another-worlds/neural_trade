#!/usr/bin/env bash
# NT-387, D-018: the traced op counts of train_step and test_step, base 88bf4ddc against head, with NT-355's scripts.
#   bash runs/impl_logs/nt-387/run_ops.sh <base src dir>
# <base src dir>: 88bf4ddc's src/ (git archive 88bf4ddc src | tar -x -C <dir>). CPU only.
set -u
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
LOGS="$REPO/runs/impl_logs/nt-387"
TOOLS="$REPO/runs/impl_logs/nt-355"
BASE_SRC="$1"
PY=C:/Users/Step/miniforge3/envs/nt/python
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONPATH="$REPO/src"
cd "$REPO" || exit 1
HEAD="$(git rev-parse HEAD)"
filter() { grep -v "ptxas\|CreateProcess\|cuda_driver\|cuda_diagnostics\|cpu_feature_guard\|rebuild TensorFlow\|dso_loader\|cudart_stub"; }
count() {  # label, out, src
  $PY "$TOOLS/count_ops.py" --src "$3" --csv binance_btcusdt_1min_ccxt.csv --out "$LOGS/$2" --label "$1" 2>&1 \
    | filter | grep -E '"(top_ops|library_ops|total_ops)"|Traceback|Error'
}
{
  echo "git rev-parse HEAD: $HEAD"
  date
  count "base 88bf4ddc" ops_base.json "$BASE_SRC"
  count "head (NT-387)" ops_head.json "$REPO/src"
  date
} > "$LOGS/count_ops.log" 2>&1
{
  echo "git rev-parse HEAD: $HEAD"
  $PY "$TOOLS/compare_ops.py" "$LOGS/ops_base.json" "$LOGS/ops_head.json"
} > "$LOGS/ops_compare.txt" 2>&1
