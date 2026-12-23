"""NT-091 (4): the first screen trial's data preparation on the long file, before and after tail-only windowing.

For one fold of a stored screen spec (campaign_l1 A_hyper: N_FOLDS 2, FOLD_INDEX -2, MAX_SEQUENCE_COUNT 4500) and one
of its slices (two by default), runs the screen's own data path (``experiments.screen._prepare_trial_data`` minus the tf.data step:
``_load_cached`` -> ``_windowed_cached`` -> ``DataProcessor.prepare_datasets_from_windows``), times each stage, and
writes a sha256 of every array it produces (windows, targets, last closes, trends, model windows, the fold's indices,
the scaler's mean and scale, the normalised blocks) to ``--out``. Run once on the base commit and once on the branch;
``--compare`` prints whether every hash is equal.

Usage (no TensorFlow is loaded: NT_BLOCK_TF=1):
  NT_BLOCK_TF=1 PYTHONPATH=<tree>/src python check_tail_windowing.py --csv <long file> --out before.json
  NT_BLOCK_TF=1 PYTHONPATH=<tree>/src python check_tail_windowing.py --csv <long file> --out after.json \
      --compare before.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--slices", default="2021-05-19T23:00:00,2023-07-15T00:00:00")
ap.add_argument("--out", required=True)
ap.add_argument("--compare", default=None)
ap.add_argument("--fold", type=int, default=-2)
args = ap.parse_args()

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.data.processor import DataProcessor  # noqa: E402


def sha(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()[:16]


def head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except OSError:
        return "?"


times = {}
hashes = {}
info_slices = {}
frame = None
for k, slice_ in enumerate(args.slices.split(",")):
    cfg = Config().override(CSV_PATH=args.csv, N_FOLDS=2, VAL_FRACTION=0.1, CAL_FRACTION=0.1, MAX_SEQUENCE_COUNT=4500,
                            FOLD_INDEX=args.fold, BATCH_SIZE=64, TRAIN_METRICS_EVERY=1, DATA_END=slice_)
    t = time.perf_counter()
    dp = DataProcessor(cfg)
    if hasattr(dp, "prepare_frame"):       # the branch: the screen's path (experiments.screen._load_cached, NT-091)
        if frame is None:
            frame = dp.preprocess(dp.load_raw())
        df, close = dp.prepare_frame(frame)
    else:                                  # the base: every slice loads and preprocesses the file
        df, close = dp.load_and_prepare_data()
    times[f"slice{k}_load_and_prepare_s"] = time.perf_counter() - t
    t = time.perf_counter()
    builder = DataProcessor(cfg)
    X_seq, y_seq, lc, ext, X_model = builder.build_windows(close, df)
    times[f"slice{k}_build_windows_s"] = time.perf_counter() - t
    t = time.perf_counter()
    out = builder.prepare_datasets_from_windows(X_seq, y_seq, lc, ext, X_model=X_model, context=builder._context)
    times[f"slice{k}_split_scale_s"] = time.perf_counter() - t
    (X_tr, y_tr_s, lc_tr, ext_tr, X_te, y_te_s, lc_te, ext_te, y_tr, y_te, scaler) = out
    h = {"X_seq": sha(X_seq), "y_seq": sha(y_seq), "last_close": sha(lc), "ext": sha(ext), "X_model": sha(X_model),
         "context": None if builder._context is None else sha(builder._context),
         "X_train_scaled": sha(X_tr), "y_train_scaled": sha(y_tr_s), "X_test_scaled": sha(X_te),
         "y_test_scaled": sha(y_te_s), "y_train": sha(y_tr), "y_test": sha(y_te),
         "scaler_mean": sha(scaler.mean_), "scaler_scale": sha(scaler.scale_),
         "val_X": sha(builder.val_block["X"]), "cal_X": sha(builder.cal_block["X"])}
    for name in ("train", "val", "cal", "test"):
        h["fold_" + name] = sha(getattr(builder.fold, name))
    hashes.update({f"slice{k}_{n}": v for n, v in h.items()})
    info_slices[slice_] = {"n_rows_after_data_end": int(len(df)), "n_sequences": int(len(X_seq)),
                           "first_ts": str(df["timestamp"].iloc[0]), "last_ts": str(df["timestamp"].iloc[-1])}
info = {"git": head(), "csv": args.csv, "fold": args.fold, "slices": info_slices, "times": times, "hashes": hashes,
        "pid": os.getpid()}
print(json.dumps(info, indent=1))
Path(args.out).write_text(json.dumps(info, indent=1), encoding="utf-8")
if args.compare:
    ref = json.loads(Path(args.compare).read_text(encoding="utf-8"))
    diff = {k: (ref["hashes"].get(k), v) for k, v in hashes.items() if ref["hashes"].get(k) != v}
    print("compare with", args.compare, "(git", ref.get("git"), "): ", "ALL EQUAL" if not diff else f"DIFFER: {diff}")
    sys.exit(1 if diff else 0)
