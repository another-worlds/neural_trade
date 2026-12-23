"""NT-382: what ``grace_epochs`` costs, in Python time per epoch, for the two detectors that take it.

The detectors run once per epoch end (never per step). This times each one on a synthetic 20-epoch history (the best
``val_loss`` at epoch 6, then a slow rise, as in an early-stopped run), at epochs 5, 10 and 20, without the param (v1-v6)
and with ``grace_epochs`` 6: the median of 500 calls. Run from the worktree:

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-382/grace_cost.py
"""
from __future__ import annotations

import statistics
import time

from neural_trade.training import monitor as mon

ENT = mon._entropy(0.5)
REPS = 500


def rows(n: int):
    out, v = [], 5.0
    for i in range(n):
        v += -0.2 if i < 6 else 0.1
        out.append({"epoch": i, "n_steps": 40, "val_loss": v, "loss": 1.0 - 0.02 * i,
                    "val_dir_loss_h0": ENT + 0.05 * i, "val_true_up_rate_h0": 0.5})
    return out


def per_call(fn, h, p, ctx) -> float:
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn(h, p, ctx)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main() -> None:
    h = rows(20)
    ctx = {"served": mon.DEFAULT_SERVED}
    for name, fn in (("gap_growth", mon._gap_growth), ("val_far_below_baseline", mon._val_far_below_baseline)):
        for n in (5, 10, 20):
            plain = per_call(fn, h[:n], {}, ctx)
            grace = per_call(fn, h[:n], {"grace_epochs": 6}, ctx)
            print(f"{name} at epoch {n:2d}: {plain * 1e6:6.1f} us without grace_epochs, "
                  f"{grace * 1e6:6.1f} us with grace_epochs 6 (+{(grace - plain) * 1e6:.1f} us)")


if __name__ == "__main__":
    main()
