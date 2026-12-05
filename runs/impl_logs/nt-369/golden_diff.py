"""NT-369 criterion 3: every array of a golden record made with the floor on, against the committed default record.

    python scripts/golden_run.py record runs/impl_logs/nt-369/golden_floor_on.npz --setup wide --set INDICATOR_RATIO_FLOOR=0.0001
    python runs/impl_logs/nt-369/golden_diff.py tests/fixtures/golden_nt312.npz runs/impl_logs/nt-369/golden_floor_on.npz

Prints, per key prefix (hist, pred, period, calib_lambda, temperature, calibrated, coverage, split), how many arrays
differ at all and the largest absolute and relative difference, then the arrays with the largest relative change.
"""
import sys

import numpy as np

ref = dict(np.load(sys.argv[1]).items())
new = dict(np.load(sys.argv[2]).items())
ref.pop("_setup", None)
new.pop("_setup", None)
print(f"arrays: reference {len(ref)}, new {len(new)}; only in reference {sorted(set(ref) - set(new))}; "
      f"only in new {sorted(set(new) - set(ref))}")
rows = []
for k in sorted(set(ref) & set(new)):
    a, b = np.asarray(ref[k], np.float64), np.asarray(new[k], np.float64)
    if a.shape != b.shape:
        rows.append((k, float("inf"), float("inf"), False))
        continue
    d = np.abs(a - b)
    rel = d / np.maximum(np.abs(a), 1e-12)
    rows.append((k, float(d.max()) if d.size else 0.0, float(rel.max()) if rel.size else 0.0, bool(np.array_equal(a, b))))
by = {}
for k, dmax, rmax, same in rows:
    p = k.split("/")[0]
    e = by.setdefault(p, [0, 0, 0.0, 0.0])
    e[0] += 1
    e[1] += 0 if same else 1
    e[2] = max(e[2], dmax)
    e[3] = max(e[3], rmax)
print("prefix: arrays, differing, max |diff|, max relative diff")
for p, (n, nd, dmax, rmax) in sorted(by.items()):
    print(f"  {p:14s} {n:4d} {nd:4d}  {dmax:.4g}  {rmax:.4g}")
print("largest relative changes:")
for k, dmax, rmax, _same in sorted(rows, key=lambda r: -r[2])[:15]:
    print(f"  {k:48s} max|diff| {dmax:.4g}  max rel {rmax:.4g}")
print(f"identical arrays: {sum(r[3] for r in rows)} of {len(rows)}")
