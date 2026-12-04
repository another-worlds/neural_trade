#!/usr/bin/env bash
# NT-354 repair round 1: the determinism exceptions of this TF 2.10.0 build, as the binary states them. Every GPU kernel
# that has no deterministic implementation raises one of these messages when op determinism is on
# (TF_DETERMINISTIC_OPS=1, set by `import neural_trade`). Output: det_messages.txt (one message per line, sorted).
# tests/test_cpu_pins_nt354.py maps each message to its op names (GPU_DETERMINISM_EXCEPTIONS).
set -u
OUT="$(cd "$(dirname "$0")" && pwd)"
PYD=/c/Users/Step/miniforge3/envs/nt/Lib/site-packages/tensorflow/python/_pywrap_tensorflow_internal.pyd
grep -a -o -E "(A deterministic GPU implementation of [A-Za-z0-9 ,-]+ (is not currently available|is not available with this version of cuDNN)|Deterministic GPU implementation of [A-Za-z0-9 ]+ not available|Determinism is not yet supported (in GPU implementation of|for) [A-Za-z0-9 ]+|The GPU implementation of [A-Za-z0-9]+ that would have been executed is not deterministic|[A-Za-z]+ cannot be called when determinism is enabled|GPU [A-Za-z]+ ops for dtype|do not yet have a deterministic implementation|When determinism is enabled, random ops must have a seed specified)" "$PYD" \
  | sort -u > "$OUT/det_messages.txt"
wc -l < "$OUT/det_messages.txt"
