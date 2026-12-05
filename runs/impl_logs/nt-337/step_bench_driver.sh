#!/usr/bin/env bash
# NT-337 criterion 5: step_bench.py interleaved (ABBA) over base 86a43e8f, nt-337 and, on the close-only cell, nt-337
# with Grappler's arithmetic rewrite forced off.
# Usage: step_bench_driver.sh OUTDIR REPS [CELLS] [ARMS] [EXTRA]
#   CELLS default "close"; ARMS default "base fix fixoff" (reversed on even repeats); EXTRA is passed to every run,
#   for example "--eval 30" to time the test step instead of the training step.
set -u
OUT="$1"; REPS="${2:-4}"; CELLS="${3:-close}"; ARMS="${4:-base fix fixoff}"; EXTRA="${5:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
FIX_SRC="$(cd "$HERE/../../../src" && pwd)"
BASE_SRC="/d/Разобрать/nt/nt_337_scratch/base_clean/src"
PY=C:/Users/Step/miniforge3/envs/nt/python
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
mkdir -p "$OUT"
REVERSED=""
for arm in $ARMS; do REVERSED="$arm $REVERSED"; done
echo "start $(date -u +%Y-%m-%dT%H:%M:%SZ) base=$BASE_SRC fix=$FIX_SRC ($(git -C "$HERE" rev-parse HEAD)) extra='$EXTRA'" >> "$OUT/timing.log"
for rep in $(seq 1 "$REPS"); do
  if [ $((rep % 2)) -eq 1 ]; then order="$ARMS"; else order="$REVERSED"; fi
  for which in $CELLS; do
    for tree in $order; do
      if [ "$which" = default ] && [ "$tree" = fixoff ]; then continue; fi
      src="$FIX_SRC"; extra=""
      if [ "$tree" = base ]; then src="$BASE_SRC"; fi
      if [ "$tree" = fixoff ]; then extra="--rewrite-off"; fi
      PYTHONPATH="$src" "$PY" "$HERE/step_bench.py" "$OUT/${which}_${tree}_${rep}.json" "$which" $extra $EXTRA \
        > "$OUT/${which}_${tree}_${rep}.log" 2>&1
      echo "rep $rep $which $tree rc=$? $(tail -1 "$OUT/${which}_${tree}_${rep}.log" | cut -c1-200) $(date -u +%H:%M:%SZ)" >> "$OUT/timing.log"
    done
  done
done
echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/timing.log"
