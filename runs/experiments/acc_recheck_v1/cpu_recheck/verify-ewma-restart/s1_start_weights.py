"""Step 1: start-state weight of the in-window EWMA, from the project's own matrix and scan code.

Feeds a unit impulse at bar 0 of a 60-bar window into ewma_sequence_matrix (the default
EWMA_IMPL) and ewma_sequence (the scan reference) and reads the weight bar 0 keeps at the
last step (t = 59), for the periods the claim names. Also the analytic (1 - a)^59.
"""
import json
import sys

import numpy as np

import neural_trade  # noqa: F401  (CUDA DLL path before tensorflow)
import tensorflow as tf
import neural_trade.utils.math as mh

L = 60
periods = [10, 14, 20, 25, 26, 28, 30, 35, 39, 40, 55, 60, 75, 85, 88.4, 94.5]
x = np.zeros((1, L), np.float32)
x[0, 0] = 1.0
out = {}
for p in periods:
    a = 2.0 / (p + 1.0)
    w_mat = float(mh.ewma_sequence_matrix(tf.constant(x), tf.constant([a], tf.float32)).numpy()[0, -1])
    w_scan = float(mh.ewma_sequence(tf.constant(x), tf.constant(a, tf.float32)).numpy()[0, -1])
    w_an = (1.0 - a) ** (L - 1)
    out[str(p)] = {"alpha": a, "matrix": w_mat, "scan": w_scan, "analytic": w_an}
    print(f"period {p:6.1f}  alpha {a:.5f}  w0@t59 matrix {w_mat:.4f}  scan {w_scan:.4f}  analytic {w_an:.4f}")

# smallest integer period whose start weight at t=59 is >= 5%
for p in range(2, 120):
    if (1 - 2 / (p + 1)) ** 59 >= 0.05:
        print("smallest period with w0@t59 >= 5%:", p, (1 - 2 / (p + 1)) ** 59)
        break

# Cascades: start-state contamination of the second stage. For BB var / CCI md the second-stage
# input at bar 0 is exactly 0 (close[0]-mean[0] = 0), so the start state is a hard zero.
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "s1_start_weights.json", "w"), indent=1)
