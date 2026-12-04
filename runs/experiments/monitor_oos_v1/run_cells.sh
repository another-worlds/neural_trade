#!/bin/bash
# monitor_oos_v1 driver (NT-370; SPEC "GPU budget"): the held-out cells, one engine cell per process, in the SPEC's order.
#  - the order: rounds of (H1, H2, reference seed 11) x3, (H1, H2, reference seed 12) x3, (H1, H2) x3 = the 24 core cells;
#    then reference seeds 13 and 14 (3 cells each);
#  - before each cell, the RUNBOOK GPU check (nvidia-smi dmon, 10 samples: median sm <= 30%, max fb <= 2000 MB); waits
#    while it fails, and stops after 2 hours of waiting; D: must keep 2 GB free;
#  - the budget rule: a cell is launched only if the GPU time used so far (the sum of cell walls in cells_wall.tsv) plus
#    the longest cell so far is at most 2.85 h (10260 s);
#  - stops at a cell that does not end `done` (the failure is looked at before more GPU time is spent).
# Resumable: a slot whose scenario already has its cells done is skipped (the engine runs the next unfinished cell).
# usage: run_cells.sh
WT="D:/Разобрать/nt/nt_exp_370"
export PYTHONPATH="$WT/src" PYTHONIOENCODING=utf-8
unset CUDA_VISIBLE_DEVICES
PY=C:/Users/Step/miniforge3/envs/nt/python
EXP="$WT/runs/experiments/monitor_oos_v1"
LOG="$EXP/logs"                       # ignored by git (runs/experiments/*/logs/)
TSV="$EXP/cells_wall.tsv"             # tracked: the GPU-time record of the item
DLOG="$LOG/driver.log"
BUDGET_S=10260
MAX_WAIT_S=7200
mkdir -p "$LOG"
[ -f "$TSV" ] || printf "slot\tscenario\tcell_dir\tstart_local\tend_local\twall_s\texit\tstatus\tcpu_load_before\n" > "$TSV"
cd "$WT" || exit 1
# the SPEC's order: scenario names (configs/scenarios/<name>.yaml)
H1=monitor_oos_v1_bt_h1; H2=monitor_oos_v1_bt_h2
R11=monitor_oos_v1_ref_s11; R12=monitor_oos_v1_ref_s12; R13=monitor_oos_v1_ref_s13; R14=monitor_oos_v1_ref_s14
SLOTS=($H1 $H2 $R11 $H1 $H2 $R11 $H1 $H2 $R11
       $H1 $H2 $R12 $H1 $H2 $R12 $H1 $H2 $R12
       $H1 $H2 $H1 $H2 $H1 $H2
       $R13 $R13 $R13 $R14 $R14 $R14)
declare -A EXPECT=([$H1]=9 [$H2]=9 [$R11]=3 [$R12]=3 [$R13]=3 [$R14]=3)
results() { ls "$WT/runs/scenarios/$1"/*/result.json 2>/dev/null | sort; }
# done cells only (deviation 2026-12-04 13:05, after slot 7 failed in scoring with a MemoryError at the commit limit:
# a failed cell is retried once by --retry-failed below; a second failure stops the driver again)
count() { ls "$WT/runs/scenarios/$1"/*/result.json 2>/dev/null | xargs -r grep -l '"status": "done"' | grep -c . ; }
# the machine's commit limit (RUNBOOK "Traps on this machine"): wait while more than 50 GB are committed (60 until slot 17 failed the same way)
commit_gb() { powershell -NoProfile -Command '$o=Get-CimInstance Win32_OperatingSystem; [int](($o.TotalVirtualMemorySize-$o.FreeVirtualMemory)/1MB)' 2>/dev/null | tr -d '\r' | head -1; }
used_s() { awk -F'\t' 'NR>1 {s+=$6} END {printf "%d", s+0}' "$TSV"; }
max_s() { awk -F'\t' 'NR>1 && $6>m {m=$6} END {printf "%d", m+0}' "$TSV"; }
free() {
  out=$(nvidia-smi dmon -s um -c 10 | grep -v '^#')
  med=$(echo "$out" | awk '{print $2}' | sort -n | sed -n 5p)
  fb=$(echo "$out" | awk '{print $8}' | sort -n | tail -1)
  echo "$(date +%FT%T) gpu check: median sm $med%, max fb $fb MB" >> "$DLOG"
  [ "$med" -le 30 ] && [ "$fb" -le 2000 ]
}
disk_ok() { avail=$(df -k /d | awk 'NR==2 {print $4}'); [ "$avail" -ge 2097152 ]; }
cpu_load() { powershell -NoProfile -Command "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average" 2>/dev/null | tr -d '\r' | head -1; }
declare -A TAKEN
slot=0
for name in "${SLOTS[@]}"; do
  slot=$((slot + 1))
  TAKEN[$name]=$(( ${TAKEN[$name]:-0} + 1 ))
  if [ "$(count "$name")" -ge "${TAKEN[$name]}" ]; then
    echo "$(date +%FT%T) slot $slot $name: already has ${TAKEN[$name]} result(s), skipped" >> "$DLOG"; continue
  fi
  u=$(used_s); m=$(max_s)
  if [ $((u + m)) -gt $BUDGET_S ]; then
    echo "$(date +%FT%T) budget rule: used ${u}s + longest ${m}s > ${BUDGET_S}s; stopping before slot $slot ($name)" >> "$DLOG"
    exit 5
  fi
  if ! disk_ok; then echo "$(date +%FT%T) D: has less than 2 GB free; stopping before slot $slot" >> "$DLOG"; exit 6; fi
  waited=0
  until free; do
    echo "$(date +%FT%T) GPU busy, waiting" >> "$DLOG"; sleep 60; waited=$((waited + 60))
    if [ $waited -ge $MAX_WAIT_S ]; then echo "$(date +%FT%T) waited ${waited}s for the GPU; stopping" >> "$DLOG"; exit 3; fi
  done
  until [ "$(commit_gb)" -le 50 ]; do
    echo "$(date +%FT%T) commit charge $(commit_gb) GB > 50 GB, waiting" >> "$DLOG"; sleep 60; waited=$((waited + 60))
    if [ $waited -ge $MAX_WAIT_S ]; then echo "$(date +%FT%T) waited ${waited}s for memory; stopping" >> "$DLOG"; exit 3; fi
  done
  before=$(results "$name")
  load=$(cpu_load)
  t0=$(date +%s); s0=$(date +%FT%T)
  echo "$s0 slot $slot: $name launching (used ${u}s, longest ${m}s, cpu load ${load}%, commit $(commit_gb) GB)" >> "$DLOG"
  $PY -m neural_trade.cli scenario run "configs/scenarios/$name.yaml" --store "$WT/runs" --max-cells 1 --retry-failed \
    >> "$LOG/run_$name.log" 2>&1
  rc=$?
  t1=$(date +%s); s1=$(date +%FT%T)
  new=$(comm -13 <(echo "$before") <(results "$name") | head -1)
  if [ -z "$new" ]; then
    printf "%d\t%s\t%s\t%s\t%s\t%d\t%d\t%s\t%s\n" $slot "$name" "-" "$s0" "$s1" $((t1 - t0)) $rc "no result" "$load" >> "$TSV"
    echo "$s1 slot $slot: no new result.json (exit $rc), stopping" >> "$DLOG"; exit 2
  fi
  cell=$(basename "$(dirname "$new")")
  status=$($PY -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8')).get('status'))" "$new")
  printf "%d\t%s\t%s\t%s\t%s\t%d\t%d\t%s\t%s\n" $slot "$name" "$cell" "$s0" "$s1" $((t1 - t0)) $rc "$status" "$load" >> "$TSV"
  echo "$s1 slot $slot: $cell: $status, wall $((t1 - t0))s, exit $rc" >> "$DLOG"
  if [ "$status" != "done" ]; then echo "$s1 cell not done, stopping" >> "$DLOG"; exit 4; fi
done
echo "$(date +%FT%T) all slots done; GPU time used $(used_s)s" >> "$DLOG"
