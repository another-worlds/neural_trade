#!/usr/bin/env bash
# NT-337 criterion 5 (D-018): interleaved CPU timing, base 86a43e8f against nt-337, each run a fresh process.
# Order per repeat alternates (ABBA) so a drift of the machine falls on every arm. Arms: base, fix, and on the
# close-only cell fixoff (the fix with Grappler's arithmetic rewrite forced off: the option reported to the lead).
# Usage: timing_driver.sh OUTDIR REPS [CELLS]   (CELLS default "close default")
set -u
OUT="$1"; REPS="${2:-3}"; CELLS="${3:-close default}"
HERE="$(cd "$(dirname "$0")" && pwd)"
FIX_SRC="$(cd "$HERE/../../../src" && pwd)"
BASE_SRC="/d/Разобрать/nt/nt_337_scratch/base_clean/src"
PY=C:/Users/Step/miniforge3/envs/nt/python
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
mkdir -p "$OUT"
echo "start $(date -u +%Y-%m-%dT%H:%M:%SZ) base=$BASE_SRC fix=$FIX_SRC ($(git -C "$HERE" rev-parse HEAD))" >> "$OUT/timing.log"
for rep in $(seq 1 "$REPS"); do
  if [ $((rep % 2)) -eq 1 ]; then order="base fix fixoff"; else order="fixoff fix base"; fi
  for which in $CELLS; do
    for tree in $order; do
      if [ "$which" = default ] && [ "$tree" = fixoff ]; then continue; fi   # the default network runs with it off
      src="$FIX_SRC"; extra=""
      if [ "$tree" = base ]; then src="$BASE_SRC"; fi
      if [ "$tree" = fixoff ]; then extra="--rewrite-off"; fi
      PYTHONPATH="$src" "$PY" "$HERE/timing.py" "$OUT/${which}_${tree}_${rep}.json" "$which" --epochs 6 --seqs 2500 \
        $extra > "$OUT/${which}_${tree}_${rep}.log" 2>&1
      echo "rep $rep $which $tree rc=$? $(tail -1 "$OUT/${which}_${tree}_${rep}.log") $(date -u +%H:%M:%SZ)" >> "$OUT/timing.log"
    done
  done
done
echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/timing.log"
