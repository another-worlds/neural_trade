#!/usr/bin/env bash
# NT-354: list the GPU kernels this TF 2.10.0 build carries as MLIR modules (compiled just in time, at least for very
# large tensors). Each module is the text of one TF op with its types, e.g.
#   "tf.FloorMod"(%arg0, %arg1) {T = i64, device = ""} : (tensor<*xi64>, tensor<*xi64>) -> tensor<*xi64>
# Output: jit_modules_all.txt (the module lines) and jit_kernels_all.txt ("Op | input types -> output type").
set -u
OUT="$(cd "$(dirname "$0")" && pwd)"
PYD=/c/Users/Step/miniforge3/envs/nt/Lib/site-packages/tensorflow/python/_pywrap_tensorflow_internal.pyd
grep -a -o -E '"tf\.[A-Za-z0-9]+"\(%[A-Za-z0-9_, %]*\)( \{[^}]*\})? : \([^)]*\) -> tensor<[^>]*>' "$PYD" \
  | sort -u > "$OUT/jit_modules_all.txt"
sed -E 's/^"tf\.([A-Za-z0-9]+)".*: \(([^)]*)\) -> (tensor<[^>]*>)$/\1 | \2 -> \3/' "$OUT/jit_modules_all.txt" \
  | sed -E 's/tensor<\*x([a-z0-9]+)>/\1/g' | sort -u > "$OUT/jit_kernels_all.txt"
wc -l "$OUT/jit_modules_all.txt" "$OUT/jit_kernels_all.txt"
