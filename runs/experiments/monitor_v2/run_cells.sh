#!/bin/bash
# monitor_v2 driver (NT-333; SPEC "Cost and budget"): one engine cell per process, resumable.
#  - before each cell, the RUNBOOK GPU check (nvidia-smi dmon, 10 samples: median sm <= 30%, max fb <= 2000 MB); waits
#    while it fails;
#  - the budget rule: a cell is launched only if the GPU time used so far (the sum of cell walls in cells_wall.tsv, every
#    scenario of this item) plus the longest cell so far is at most 2.85 h (10260 s);
#  - no new cell after 07:30 local;
#  - stops at a cell that does not end `done` (the failure is looked at before more GPU time is spent).
# usage: run_cells.sh <scenario yaml, relative to the worktree> <scenario name> <cells expected>
WT="D:/Разобрать/nt/nt_exp_333"
export PYTHONPATH="$WT/src" PYTHONIOENCODING=utf-8
PY=C:/Users/Step/miniforge3/envs/nt/python
EXP="$WT/runs/experiments/monitor_v2"
LOG="$EXP/logs"                       # ignored by git (runs/experiments/*/logs/)
TSV="$EXP/cells_wall.tsv"             # tracked: the GPU-time record of the item
BUDGET_S=10260
spec=$1; name=$2; N=$3
mkdir -p "$LOG"
[ -f "$TSV" ] || printf "scenario\tcell_dir\tstart_local\tend_local\twall_s\texit\tstatus\tcpu_load_before\n" > "$TSV"
cd "$WT" || exit 1
SC="$WT/runs/scenarios/$name"
DLOG="$LOG/driver_$name.log"
results() { ls "$SC"/*/result.json 2>/dev/null | sort; }
count() { results | grep -c . ; }
used_s() { awk -F'\t' 'NR>1 {s+=$5} END {printf "%d", s+0}' "$TSV"; }
max_s() { awk -F'\t' 'NR>1 && $5>m {m=$5} END {printf "%d", m+0}' "$TSV"; }
free() {
  out=$(nvidia-smi dmon -s um -c 10 | grep -v '^#')
  med=$(echo "$out" | awk '{print $2}' | sort -n | sed -n 5p)
  fb=$(echo "$out" | awk '{print $8}' | sort -n | tail -1)
  echo "$(date +%FT%T) gpu check: median sm $med%, max fb $fb MB" >> "$DLOG"
  [ "$med" -le 30 ] && [ "$fb" -le 2000 ]
}
late() { [ "$(date +%H%M)" -ge 0730 ] && [ "$(date +%H%M)" -lt 1200 ]; }
cpu_load() { powershell -NoProfile -Command "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average" 2>/dev/null | tr -d '\r' | head -1; }
while [ "$(count)" -lt "$N" ]; do
  if late; then echo "$(date +%FT%T) cutoff 07:30 reached, stopping" >> "$DLOG"; exit 3; fi
  u=$(used_s); m=$(max_s)
  if [ $((u + m)) -gt $BUDGET_S ]; then
    echo "$(date +%FT%T) budget rule: used ${u}s + longest ${m}s > ${BUDGET_S}s; stopping with $(count) of $N cells" >> "$DLOG"
    exit 5
  fi
  until free; do echo "$(date +%FT%T) GPU busy, waiting" >> "$DLOG"; sleep 60; if late; then exit 3; fi; done
  before=$(results)
  load=$(cpu_load)
  t0=$(date +%s); s0=$(date +%FT%T)
  echo "$s0 $name launching cell $(( $(count) + 1 )) (used ${u}s, longest ${m}s, cpu load ${load}%)" >> "$DLOG"
  $PY -m neural_trade.cli scenario run "$spec" --store "$WT/runs" --max-cells 1 >> "$LOG/run_$name.log" 2>&1
  rc=$?
  t1=$(date +%s); s1=$(date +%FT%T)
  new=$(comm -13 <(echo "$before") <(results) | head -1)
  if [ -z "$new" ]; then
    printf "%s\t%s\t%s\t%s\t%d\t%d\t%s\t%s\n" "$name" "-" "$s0" "$s1" $((t1 - t0)) $rc "no result" "$load" >> "$TSV"
    echo "$s1 no new result.json (exit $rc), stopping" >> "$DLOG"; exit 2
  fi
  cell=$(basename "$(dirname "$new")")
  status=$($PY -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8')).get('status'))" "$new")
  printf "%s\t%s\t%s\t%s\t%d\t%d\t%s\t%s\n" "$name" "$cell" "$s0" "$s1" $((t1 - t0)) $rc "$status" "$load" >> "$TSV"
  echo "$s1 $cell: $status, wall $((t1 - t0))s, exit $rc" >> "$DLOG"
  if [ "$status" != "done" ]; then echo "$s1 cell not done, stopping" >> "$DLOG"; exit 4; fi
done
echo "$(date +%FT%T) $name done: $(count) cells, GPU time used $(used_s)s" >> "$DLOG"
