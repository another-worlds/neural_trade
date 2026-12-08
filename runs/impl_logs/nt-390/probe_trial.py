"""NT-390/358 check: one real screen trial (the QA NT-385 layout) on the CPU; optional planted masked CRPS steps.

Usage: python probe_trial.py <worktree root> <TRAIN_METRICS_EVERY> <mask iterations comma-separated or ''> [reuse]
"""
import json
import os
import sys
import time

ROOT, EVERY, MASK = sys.argv[1], int(sys.argv[2]), [int(v) for v in sys.argv[3].split(",") if v]
REUSE = len(sys.argv) > 4 and sys.argv[4] == "reuse"
sys.path.insert(0, os.path.join(ROOT, "src"))
import neural_trade  # noqa: E402,F401
import tensorflow as tf  # noqa: E402
import neural_trade.losses.functions as lf  # noqa: E402
import neural_trade.experiments.screen as sc  # noqa: E402

if MASK:
    real = lf.crps_gaussian_loss
    MASK_T = tf.constant(MASK, tf.int64)

    def patched(model, *a, **k):
        v = real(model, *a, **k)
        opt = getattr(model, "optimizer", None)
        if opt is None:
            return v
        hit = tf.reduce_any(tf.equal(MASK_T, tf.cast(opt.iterations, tf.int64)))
        return tf.where(hit, tf.fill(tf.shape(v), float("nan")), v)

    lf.crps_gaussian_loss = patched

csv = os.path.join(ROOT, "binance_btcusdt_1min_ccxt.csv")
spec = sc.ScreenSpec.from_dict({
    "schema_version": 1, "name": "nt390_probe", "description": "nt390",
    "base_config": os.path.join(ROOT, "configs", "default.yaml"),
    "overrides": {"CSV_PATH": csv, "N_FOLDS": 2, "VAL_FRACTION": 0.1, "CAL_FRACTION": 0.1, "MAX_SEQUENCE_COUNT": 4500,
                  "DATA_END_PROTECTED_DAYS": 2.0, "TRAIN_METRICS_EVERY": EVERY, "FOLD_INDEX": -2, "BATCH_SIZE": 64},
    "grid": {"axes": {"LR": [0.001, 0.0005] if REUSE else [0.001]}}, "slices": ["2025-10-20T00:00:00"], "seeds": [0],
    "run": {"calibrate": False, "epochs": 2},
    "rules": {"finite": True, "max_nonfinite_grad_steps": 0, "max_clipped_share": 0.5, "min_train_loss_drop": -10.0,
              "max_term_share": 0.9}})
trials = sc.build_trials(spec)
cache = {}
out = []
if REUSE:
    group = None
    for t in trials:
        if group is None:
            group = sc._TrialGroup(t.config)
        t0 = time.perf_counter()
        row = sc.run_trial(t, spec, cache, trainer=lambda cfg, c, *, calibrate, _g=group: _g.run_one(
            cfg, c, calibrate=calibrate, clip_skip_epochs=1))
        row["_wall"] = time.perf_counter() - t0
        out.append(row)
else:
    t0 = time.perf_counter()
    row = sc.run_trial(trials[0], spec, cache)
    row["_wall"] = time.perf_counter() - t0
    out.append(row)
for row in out:
    h = row["health"]
    oc = h.get("output_checks") or {}
    print(json.dumps({"every": EVERY, "mask_at": MASK, "passed": row["passed"], "reasons": row["reasons"],
                      "finite": h.get("finite"), "masked_steps": h.get("masked_steps"),
                      "val_masked_steps": h.get("val_masked_steps"), "n_logged_steps": h.get("n_logged_steps"),
                      "output_checks": {k: oc.get(k) for k in ("thresholds", "layout", "n_windows", "stats", "fired",
                                                               "seconds", "error")},
                      "detectors": {k: (v["value"], v["threshold"]) for k, v in (oc.get("detectors") or {}).items()},
                      "timings": row["timings"], "wall_s": row["_wall"]}, indent=1, default=str))
