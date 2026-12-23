"""NT-320 criterion 2, the follow-up: which difference between acc_recheck_v1's ``HARX`` and the network's
variance-context features (``data.variance_context.bar_context``) moves the baseline's AUC.

Starting from ``HARX`` ((a) of ``check_baseline_auc.py``: ``log(RV_k + 1e-14)``, the integer UTC hour, the weekend
flag, standardised on the training rows), each variant swaps in ONE of the network's choices:

- ``tod``: the time of day as ``hour + minute / 60`` (the network) instead of the integer hour;
- ``eps``: ``log(RV_k + 1e-12)`` (the network) instead of ``+ 1e-14``;
- ``f32``: the raw features rounded to float32 (``context_at`` returns float32);
- ``std``: the network's standardisation (``fit_stats`` / ``standardise``: NaN -> 0 after the transform);
- ``net``: all of them, the network's own features ((b) of ``check_baseline_auc.py``).

For each variant it prints the largest |AUC - AUC(a)| and |AUC - har_lr| over the 45 cells (3 folds x 3 horizons x 5
events) and the number of training rows whose RV is exactly 0 (where the epsilon decides the feature).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_baseline_auc as cb  # noqa: E402

import neural_trade  # noqa: F401,E402
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.core.unsigned import UNSIGNED_EVENTS  # noqa: E402
from neural_trade.data.plan import make_plan  # noqa: E402
from neural_trade.data.processor import DataProcessor, _shift_fold  # noqa: E402
from neural_trade.data.unsigned_targets import labels_at  # noqa: E402
from neural_trade.data.variance_context import bar_context, fit_stats, standardise  # noqa: E402
from neural_trade.evaluation.unsigned import auc, fit_unsigned_baseline  # noqa: E402


def harx(close, timestamps, *, minute=False, eps=1e-14):
    c = np.asarray(close, dtype=np.float64).reshape(-1)
    r1 = np.concatenate([[0.0], np.diff(np.log(c))])

    def roll_mean(x, k):
        cs = np.concatenate([[0.0], np.cumsum(x)])
        out = np.full(len(x), np.nan)
        out[k - 1:] = (cs[k:] - cs[:-k]) / k
        return out

    ts = pd.to_datetime(pd.Series(np.asarray(timestamps)))
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC")
    hour = ts.dt.hour.to_numpy() + (ts.dt.minute.to_numpy() / 60.0 if minute else 0.0)
    rv = [roll_mean(r1 ** 2, k) for k in (15, 60, 240, 1440)]
    return np.column_stack([np.log(v + eps) for v in rv]
                           + [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                              (ts.dt.dayofweek.to_numpy() >= 5).astype(float)]), np.column_stack(rv)


def z_harx(X, tr, te):
    Xtr, Xte = X[tr], X[te]
    ok = np.all(np.isfinite(Xtr), axis=1)
    mu, sd = Xtr[ok].mean(axis=0), Xtr[ok].std(axis=0)
    return (Xtr - mu) / sd, (np.nan_to_num(Xte) - mu) / sd, ok


def main():
    t0 = time.time()
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parents[3]).stdout.strip()
    print(f"git rev-parse HEAD: {head}")
    summary = json.loads(cb.SUMMARY.read_text(encoding="utf-8"))
    variants = ("tod", "eps", "f32", "std", "net")
    worst_a = {v: 0.0 for v in variants}
    worst_ref = {v: 0.0 for v in variants}
    worst_ref["a"] = 0.0
    over = {v: 0 for v in variants}
    over["a"] = 0
    for fold in cb.FOLDS:
        d = cb.cell_dir(fold)
        cfg = Config.from_stored_yaml(d / "config.yaml")
        df, _ = DataProcessor(cfg).load_and_prepare_data()
        plan = make_plan(cfg, df)
        fo = plan.fold(int(cfg.FOLD_INDEX))
        lo, hi = plan.read(fo)
        anchors = plan.anchors[lo:hi]
        fo = _shift_fold(fo, lo)
        tr, te = anchors[fo.train] - 1, anchors[fo.test] - 1
        steps = [int(s) for s in cfg.HORIZON_STEPS]
        lab_tr = labels_at(df, tr, steps, UNSIGNED_EVENTS)
        lab_te = labels_at(df, te, steps, UNSIGNED_EVENTS)

        X_a, rv = harx(df["Close"], df["timestamp"])
        zero_rv = int(np.sum(np.any(rv[tr] == 0.0, axis=1)))
        Z = {}
        Z["a"] = z_harx(X_a, tr, te)
        Z["tod"] = z_harx(harx(df["Close"], df["timestamp"], minute=True)[0], tr, te)
        Z["eps"] = z_harx(harx(df["Close"], df["timestamp"], eps=1e-12)[0], tr, te)
        Z["f32"] = z_harx(X_a.astype(np.float32).astype(np.float64), tr, te)
        mean, std = fit_stats(X_a[tr])
        Z["std"] = (standardise(X_a[tr], mean, std), standardise(X_a[te], mean, std),
                    np.ones(len(tr), dtype=bool))
        ctx = bar_context(df)
        mean, std = fit_stats(ctx[tr])
        Z["net"] = (standardise(ctx[tr], mean, std), standardise(ctx[te], mean, std), np.ones(len(tr), dtype=bool))
        logits = {}
        for name, (ztr, zte, ok) in Z.items():
            base = fit_unsigned_baseline(ztr[ok], lab_tr[ok], UNSIGNED_EVENTS)
            logits[name] = base.logits(zte)
        print(f"\nfold {fold}: training rows with a zero RV (any window): {zero_rv} of {len(tr)}")
        print(f"  {'h':3} {'event':8} {'har_lr':>9} {'(a)':>9} " + " ".join(f"{v + '-a':>9}" for v in variants))
        for i, h in enumerate(("h0", "h1", "h2")):
            for e, ev in enumerate(UNSIGNED_EVENTS):
                y_te = lab_te[:, i, e]
                ref = float(summary["cells"][str(fold)]["h"][h][ev]["har_lr"])
                a_a = auc(logits["a"][:, i, e], y_te)
                worst_ref["a"] = max(worst_ref["a"], abs(a_a - ref))
                over["a"] += int(abs(a_a - ref) > cb.TOL)
                row = []
                for v in variants:
                    a_v = auc(logits[v][:, i, e], y_te)
                    worst_a[v] = max(worst_a[v], abs(a_v - a_a))
                    worst_ref[v] = max(worst_ref[v], abs(a_v - ref))
                    over[v] += int(abs(a_v - ref) > cb.TOL)
                    row.append(f"{a_v - a_a:+9.6f}")
                print(f"  {h:3} {ev:8} {ref:9.6f} {a_a:9.6f} " + " ".join(row))
    print("\nlargest |AUC(variant) - AUC(a)| over 45 cells: "
          + ", ".join(f"{v} {worst_a[v]:.6f}" for v in variants))
    print("largest |AUC - har_lr| over 45 cells: " + ", ".join(f"{v} {worst_ref[v]:.6f}" for v in ("a",) + variants))
    print(f"cells outside {cb.TOL} of har_lr (of 45): " + ", ".join(f"{v} {over[v]}" for v in ("a",) + variants))
    print(f"seconds {time.time() - t0:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
