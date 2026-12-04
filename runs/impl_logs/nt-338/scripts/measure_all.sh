#!/usr/bin/env bash
# NT-338: the cost measurements, one after another (never two at once), base tree then new tree, each log under
# runs/impl_logs/nt-338/. The census runs in CPU subprocesses; CUDA_VISIBLE_DEVICES=-1 throughout.
set -u
PY=C:/Users/Step/miniforge3/envs/nt/python
NEW=D:/Разобрать/nt/nt_338
BASE=D:/Разобрать/nt/nt_338_base
LOGS=$NEW/runs/impl_logs/nt-338
S=D:/Разобрать/nt/nt_338_scratch
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TF_CPP_MIN_LOG_LEVEL=2 PYTHONDONTWRITEBYTECODE=1
procs() { powershell -c "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { \$_.CommandLine.Substring(0, [Math]::Min(140, \$_.CommandLine.Length)) }" 2>/dev/null | grep -i "nt\\\\python\|envs" ; }
run() {  # run <log> <tree> <args...>
  local log=$1 tree=$2; shift 2
  { echo "== $(date '+%F %T') tree $tree HEAD $(git -C "$tree" rev-parse HEAD)"; echo "-- other python processes:"; procs;
    (cd "$tree" && PYTHONPATH="$tree/src" "$PY" "$@" 2>&1 | grep -v "ptxas\|cuInit\|CreateProcess\|vacuum_bandwidth_loss is active");
    echo "== done $(date '+%F %T')"; } >> "$log"
}
which=${1:-all}
if [ "$which" = all ] || [ "$which" = cost ]; then
  rm -f "$LOGS/census_cost_base.log" "$LOGS/census_cost_new.log"
  run "$LOGS/census_cost_base.log" "$BASE" "$S/cost_probe.py" base configs/default.yaml
  run "$LOGS/census_cost_new.log" "$NEW" "$S/cost_probe.py" new configs/default.yaml
fi
if [ "$which" = all ] || [ "$which" = sweep ]; then
  rm -f "$LOGS/sweep_cost.log"
  run "$LOGS/sweep_cost.log" "$BASE" "$S/sweep_cost.py" base "$BASE" 1
  run "$LOGS/sweep_cost.log" "$NEW" "$S/sweep_cost.py" new "$NEW" 1
  run "$LOGS/sweep_cost.log" "$BASE" "$S/sweep_cost.py" base_knobs "$BASE" 0
  run "$LOGS/sweep_cost.log" "$NEW" "$S/sweep_cost.py" new_knobs "$NEW" 0
fi
if [ "$which" = all ] || [ "$which" = screen ]; then
  rm -f "$LOGS/screen_numbers.log"
  run "$LOGS/screen_numbers.log" "$BASE" "$S/screen_numbers.py" run base "$BASE" "$S/screen_rows_base.json"
  run "$LOGS/screen_numbers.log" "$NEW" "$S/screen_numbers.py" run new "$NEW" "$S/screen_rows_new.json"
  run "$LOGS/screen_numbers.log" "$NEW" "$S/screen_numbers.py" compare "$S/screen_rows_base.json" "$S/screen_rows_new.json"
fi
echo "measure_all $which finished $(date '+%F %T')"
