"""NT-320: one CPU trial of the 6-hour screen layout with the unsigned head on, all five events.

The layout is ``configs/screens/example_6h.yaml``'s (the shipped defaults, N_FOLDS 2, MAX_SEQUENCE_COUNT 4500, FOLD_INDEX
-2: a 360-window training block of the bundled CSV), one slice, one seed, BATCH_SIZE 64, 6 epochs, the loss weights
calibrated (the trainer's default path), TRAIN_METRICS_EVERY 1 (every step in the epoch means). The census is skipped
(``NT_PREFLIGHT_CENSUS=skip``, as in the test suite): the in-process census of ``LAMBDA_UNSIGNED`` is
``tests/test_unsigned_training.py``'s. The clip rule of example_6h is left out: it fails every default trial (NT-434).

It prints:

1. the trial's row: passed, the reasons, finite, the non-finite gradient steps, the masked steps, the terms' shares;
2. per epoch, the training and validation unsigned loss (the per-horizon BCEs summed, unweighted) and its share;
3. the unsigned term at initialisation against the direction term, on the training block, with the weights the first
   step uses (calibrated) and with the configured ones (LAMBDA_UNSIGNED = LAMBDA_DIR = 1): before the trial's fit, one
   inference-mode forward pass over every training batch gives its loss components, and
   ``contrib_unsigned = lambda_unsigned * sum_h unsigned_h``, ``contrib_dir = lambda_dir_outer * lambda_dir * sum_h
   dir_h`` (``CustomTrainModel._contrib_addends``), batch-weighted over the block; beside it the baseline's own
   expectation (its training BCE, ``UnsignedBaseline.expected_loss``).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["NT_PREFLIGHT_CENSUS"] = "skip"
WT = Path(__file__).resolve().parents[3]
os.chdir(WT)

import neural_trade  # noqa: E402,F401
import tensorflow as tf  # noqa: E402

from neural_trade.core.horizons import predictive_outputs_type  # noqa: E402
from neural_trade.experiments.screen import RESULTS_FILE, ScreenSpec, run_screen  # noqa: E402
from neural_trade.training import custom_model as cm  # noqa: E402
from neural_trade.training import unsigned as tu  # noqa: E402

EVENTS = ["end_k1", "end_k2", "path_k1", "path_k2", "big20"]
STORE = Path("D:/\u0420\u0430\u0437\u043e\u0431\u0440\u0430\u0442\u044c/nt/nt_scratch_1223/nt320/screen_store")
captured = {"init": [], "history": [], "lambdas": [], "expected": []}


def init_contributions(model, ds):
    """Batch-weighted means over ``ds`` of the direction and unsigned addends of ``total`` and their raw sums."""
    keys = list(model.horizon_keys)
    n_h = len(keys)
    acc = {"contrib_dir": 0.0, "contrib_unsigned": 0.0, "dir_raw": 0.0, "unsigned_raw": 0.0}
    n = 0.0
    for batch in ds:
        x, y, lc, ext, labels = batch[0], batch[1], batch[2], batch[3], batch[4]
        outs, unsigned = model._unsigned.split(list(model(x, training=False)), labels)
        heads = predictive_outputs_type(n_h)(*outs)
        c = model.custom_loss(x, y, outs[:3 * n_h], lc, ext, vacuum_overflow=heads.vacuum_overflow, unsigned=unsigned)
        add = model._contrib_addends(c)
        b = float(tf.shape(x)[0])
        acc["contrib_dir"] += b * float(add["contrib_dir"])
        acc["contrib_unsigned"] += b * float(add["contrib_unsigned"])
        acc["dir_raw"] += b * sum(float(getattr(c, f"dir_{h}")) for h in keys)
        acc["unsigned_raw"] += b * sum(float(getattr(c, f"unsigned_{h}")) for h in keys)
        n += b
    return {k: v / n for k, v in acc.items()} | {"windows": n}


_fit = cm.CustomTrainModel.fit


def fit(self, *args, **kwargs):
    ds = args[0] if args else kwargs["x"]
    captured["lambdas"].append({k: float(getattr(self, k)) for k in ("lambda_dir", "lambda_dir_outer",
                                                                      "lambda_unsigned")})
    captured["init"].append(init_contributions(self, ds))
    h = _fit(self, *args, **kwargs)
    captured["history"].append({k: [float(v) for v in vals] for k, vals in h.history.items()})
    return h


_fit_head = tu.fit_unsigned_head


def fit_head(*args, **kwargs):
    baseline = _fit_head(*args, **kwargs)
    if baseline is not None:
        captured["expected"].append(baseline.expected_loss())
    return baseline


cm.CustomTrainModel.fit = fit
tu.fit_unsigned_head = fit_head


def main() -> int:
    t0 = time.perf_counter()
    print("git rev-parse HEAD:", subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                                cwd=WT).stdout.strip())
    spec = ScreenSpec.from_dict({
        "schema_version": 1, "name": "nt320_head_on",
        "description": "NT-320: the unsigned head on the 6-hour layout (example_6h's overrides), all five events",
        "base_config": "../default.yaml",
        "overrides": {"N_FOLDS": 2, "VAL_FRACTION": 0.1, "CAL_FRACTION": 0.1, "MAX_SEQUENCE_COUNT": 4500,
                      "DATA_END_PROTECTED_DAYS": 2.0, "TRAIN_METRICS_EVERY": 1, "FOLD_INDEX": -2, "BATCH_SIZE": 64,
                      "UNSIGNED_TARGETS": EVENTS},
        "slices": ["2025-10-20T00:00:00"], "seeds": [0],
        "run": {"calibrate": True, "epochs": 6},
        "rules": {"finite": True, "max_nonfinite_grad_steps": 0, "min_train_loss_drop": -1.0, "max_term_share": 0.95},
    }, base_dir=WT / "configs" / "screens")
    out_dir = STORE / "screens" / spec.name
    if (out_dir / RESULTS_FILE).exists():
        (out_dir / RESULTS_FILE).unlink()   # this script's own earlier row (a resumed trial would not run again)
    report = run_screen(spec, store=str(STORE))
    print("screen report:", json.dumps(report.to_dict()))
    rows = [json.loads(line) for line in (out_dir / RESULTS_FILE).read_text(encoding="utf-8").splitlines() if line]
    row = rows[-1]
    health = row.get("health") or {}
    print("\n1. the trial's row")
    print("  passed:", row.get("passed"), " reasons:", row.get("reasons"))
    for k in ("finite", "nonfinite_grad_steps", "masked_steps", "val_masked_steps", "train_loss_drop", "epochs_run",
              "clipped_share", "max_term_share"):
        print(f"  {k}: {health.get(k)}")
    print("  loss_term_shares:", json.dumps({k: round(v, 4) for k, v in (health.get("loss_term_shares") or {}).items()}))
    print("  preflight:", json.dumps(row.get("preflight")))
    hist = captured["history"][-1]
    print("\n2. per epoch (training means over every step; validation)")
    print("  epoch      loss  unsigned  val_unsigned  unsigned_h0  unsigned_h1  unsigned_h2  contrib_unsigned"
          "  contrib_dir")
    for e in range(len(hist["loss"])):
        print(f"  {e + 1:>5}  {hist['loss'][e]:8.4f}  {hist['unsigned_loss'][e]:8.4f}  "
              f"{hist['val_unsigned_loss'][e]:12.4f}  {hist['unsigned_h0'][e]:11.4f}  {hist['unsigned_h1'][e]:11.4f}  "
              f"{hist['unsigned_h2'][e]:11.4f}  {hist['contrib_unsigned'][e]:16.4f}  {hist['contrib_dir'][e]:11.4f}")
    first, last = hist["unsigned_loss"][0], hist["unsigned_loss"][-1]
    print(f"  training unsigned loss, epoch 1 -> {len(hist['loss'])}: {first:.4f} -> {last:.4f} "
          f"({'falls' if last < first else 'does not fall'}); monotone: "
          f"{all(b <= a for a, b in zip(hist['unsigned_loss'], hist['unsigned_loss'][1:]))}")
    vf, vl = hist["val_unsigned_loss"][0], hist["val_unsigned_loss"][-1]
    print(f"  validation unsigned loss, epoch 1 -> {len(hist['loss'])}: {vf:.4f} -> {vl:.4f}")
    finite = all(all(map(lambda v: v == v and abs(v) != float("inf"), vals)) for vals in hist.values())
    print("  every logged number finite:", finite)
    init, lam = captured["init"][-1], captured["lambdas"][-1]
    print("\n3. at initialisation, on the training block (%d windows), inference-mode forward" % init["windows"])
    print("  weights the first step uses:", json.dumps({k: round(v, 6) for k, v in lam.items()}))
    print(f"  sum_h dir_h {init['dir_raw']:.6f}; sum_h unsigned_h {init['unsigned_raw']:.6f}; the baseline's own "
          f"expectation (training BCE) {json.dumps({k: round(v, 6) for k, v in captured['expected'][-1].items()})}")
    print(f"  calibrated: contrib_unsigned {init['contrib_unsigned']:.6f}, contrib_dir {init['contrib_dir']:.6f}, "
          f"ratio {init['contrib_unsigned'] / init['contrib_dir']:.4f}")
    cfg_ratio = init["unsigned_raw"] / (lam["lambda_dir_outer"] * init["dir_raw"])
    print(f"  configured (LAMBDA_UNSIGNED = LAMBDA_DIR = 1, lambda_dir_outer {lam['lambda_dir_outer']:g}): ratio "
          f"{cfg_ratio:.4f}")
    print(f"\nseconds {time.perf_counter() - t0:.1f}")
    return 0 if (row.get("passed") and finite and last < first) else 1


if __name__ == "__main__":
    sys.exit(main())
