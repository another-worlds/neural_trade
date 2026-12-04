"""NT-357 criterion 1: an injected overfit on the reference layout, watched live by the v3 thresholds (CPU).

The injection is the one runs/impl_logs/nt-357/target.txt pre-registered: the shipped defaults (the reference layout),
the training block cut to its last ``--n-train`` windows (a short block), ``EPOCHS`` = ``EARLY`` = ``--epochs`` so
early stopping cannot stop it (many epochs). The validation, calibration and test blocks are unchanged. The cut wraps
``DataProcessor.prepare_datasets`` here; no source file changes for it, and the run's Config still matches the
reference layout (its fold geometry, batch and shuffling are the defaults), so v3's reference thresholds apply.
The post-hoc second injection (target_addendum.txt) adds ``--select spread`` (the windows evenly spread across the
training block instead of its last ones) and ``--patience`` (the learning-rate schedule's patience; 30 keeps the rate).

The run directory gets the usual light files (config.yaml, metrics.jsonl, alarms.jsonl, monitor.json, steps.jsonl,
probe.jsonl, status.json) and ``injection.json`` (what was cut). Weights are not kept.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-357/inject_overfit.py \\
        --n-train 2048 --epochs 30 --root runs/impl_logs/nt-357/inject
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

import neural_trade  # noqa: F401  (before tensorflow: the CUDA DLL path; CPU here anyway)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n-train", type=int, required=True, help="keep the last N windows of the training block")
    ap.add_argument("--epochs", type=int, required=True, help="EPOCHS and EARLY (early stopping cannot stop it)")
    ap.add_argument("--root", required=True, help="the parent directory of the run directory")
    ap.add_argument("--name", default=None, help="a suffix for the run id")
    ap.add_argument("--select", choices=("last", "spread"), default="last",
                    help="which training windows to keep: the last N (default) or N evenly spread across the block")
    ap.add_argument("--patience", type=int, default=None, help="PATIENCE, the learning-rate schedule's (default: as is)")
    args = ap.parse_args(argv)

    from neural_trade.core.config import Config
    from neural_trade.data import processor as proc_mod
    from neural_trade.experiments.run_context import RunContext
    from neural_trade.training import trainer as trainer_mod

    cfg = Config()
    cfg.MONITOR_THRESHOLDS = "v3"
    cfg.EPOCHS = int(args.epochs)
    cfg.EARLY = int(args.epochs)
    if args.patience is not None:
        cfg.PATIENCE = int(args.patience)
    cfg.validate()
    ctx = RunContext.create(cfg, root=args.root, tags=["nt-357", "injected-overfit"], name=args.name)

    record = {"n_train_kept": int(args.n_train), "epochs": int(args.epochs), "early": int(args.epochs),
              "select": args.select, "patience": int(cfg.PATIENCE)}
    real = proc_mod.DataProcessor.prepare_datasets

    def short_block(self, df, close_values):
        out = list(real(self, df, close_values))
        n_full = int(out[0].shape[0])
        if args.select == "last":
            keep = slice(max(0, n_full - int(args.n_train)), n_full)
        else:                                                # evenly spread, the first and the last included
            keep = np.unique(np.linspace(0, n_full - 1, int(args.n_train)).round().astype(int))
        # the five training outputs: X_train_seq, y_train_scaled, last_close_train, extended_trends_train ... y_train
        for i in (0, 1, 2, 3, 8):
            out[i] = out[i][keep]
        record.update({"n_train_full": n_full, "n_train_used": int(out[0].shape[0]),
                       "n_val": int(self.val_block["X"].shape[0]), "fold_train_first": int(self.fold.train[0]),
                       "fold_train_last": int(self.fold.train[-1])})
        return tuple(out)

    proc_mod.DataProcessor.prepare_datasets = short_block
    t0 = time.time()
    status = "done"
    try:
        trainer_mod.train_and_evaluate(config=ctx.config, run_context=ctx, epochs=int(args.epochs), force=True,
                                       calibrate=True, fit_calibration=False, save_artifacts=False)
    except Exception as ex:                                  # recorded, then re-raised
        status = f"failed: {type(ex).__name__}: {ex}"
        raise
    finally:
        record.update({"status": status, "wall_s": round(time.time() - t0, 1), "run_id": ctx.run_id})
        (ctx.run_dir / "injection.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        for heavy in ("weights.h5", "scaler.joblib"):
            p = ctx.run_dir / heavy
            if p.exists():
                p.unlink()
        print(json.dumps(record), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
