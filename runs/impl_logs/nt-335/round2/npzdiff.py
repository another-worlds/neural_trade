"""Diff the stage dumps of two arms: python npzdiff.py <rootdir>  (needs <root>/off and <root>/on)."""
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
for tag in ["0_built", "1_fitted", "2_calib", "3_trained"]:
    a, b = root / "off" / f"{tag}.npz", root / "on" / f"{tag}.npz"
    if not (a.exists() and b.exists()):
        print(tag, "missing")
        continue
    A, B = np.load(a), np.load(b)
    bad = []
    for k in A.files:
        if k not in B.files:
            bad.append((k, "missing"))
        elif A[k].shape != B[k].shape or not np.array_equal(A[k], B[k], equal_nan=True):
            d = np.abs(A[k].astype("float64") - B[k].astype("float64")) if A[k].shape == B[k].shape else None
            bad.append((k, None if d is None else (int((d > 0).sum()), float(d.max()))))
    print(tag, "tensors", len(A.files), "differ", len(bad))
    for k, v in bad[:12]:
        print("   ", k, v)
