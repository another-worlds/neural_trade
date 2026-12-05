"""NT-337 diagnostic: the harness tiny cell's val_loss, logged and re-evaluated, with the total rebuilt in float64.

usage: diag_val.py OUT.json [--evals M] [--batch-evals K] [--dgru 0|1] [--dump DIR]

Runs NT-335 round 2's cell (diag.py: the same synthetic bars, the stock tiny profile, control case, fold -2, seed 0,
probe off, DETERMINISTIC_GRU on unless --dgru 0) in this process, through stability.run_harness. CustomTrainModel.fit
is wrapped only to keep a reference to the model and its validation dataset (nothing in the graph changes). Then:

- ``logged``: the epoch rows of metrics.jsonl (loss, val_loss, every val_contrib_*);
- ``val_loss_f64``: val_loss recomputed in float64 from the logged val_contrib_* means (criterion 1). The contrib
  means sum to val_loss up to float32 rounding, so this is the order-free value the two float32 states round from;
- ``evals``: M more evaluate() calls of the same compiled test function on the same validation data, in this process;
- ``batches``: per validation batch, K evaluate() calls on that batch alone (the light accumulators reset first), so
  loss = total * w / w and contrib_* = addend * w / w for that batch (exact when w is a power of 2);
- ``--dump DIR``: Grappler's optimized graphs go to DIR (TF_DUMP_GRAPH_PREFIX, meta_optimizer VLOG 1).
"""
import argparse
import json
import os
import sys
import tempfile
import time

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--evals", type=int, default=0)
ap.add_argument("--batch-evals", type=int, default=0)
ap.add_argument("--dgru", type=int, default=1)
ap.add_argument("--dump", default=None)
ap.add_argument("--trace", type=int, default=0, help="full evaluations whose accumulators are read after each batch")
ap.add_argument("--terms", action="store_true",
                help="per validation batch, the loss terms from a separate function traced with the rewrite off")
ap.add_argument("--logs", type=int, default=0,
                help="full evaluations whose whole returned logs dict is kept (every logged validation key)")
args = ap.parse_args()
if args.dump:          # must be set before TensorFlow loads
    os.makedirs(args.dump, exist_ok=True)
    os.environ["TF_DUMP_GRAPH_PREFIX"] = args.dump
    os.environ["TF_CPP_VMODULE"] = "meta_optimizer=1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import neural_trade  # noqa: F401,E402
from neural_trade.experiments import stability as st  # noqa: E402
from neural_trade.experiments.store import RunStore  # noqa: E402
from neural_trade.metrics.tf_direction import CONTRIB_KEYS  # noqa: E402
from neural_trade.telemetry.epoch_logger import read_metrics  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402

t0 = time.time()
tmp = Path(tempfile.mkdtemp(prefix="nt337_", dir=os.environ.get("DIAG_TMP")))
# NT-335 round 2's bars (diag.py), bit for bit
rng = np.random.default_rng(0)
close = (110_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=3_000)))).astype(np.float32)
rng = np.random.default_rng(1)
c = close.astype(np.float64)
o = np.concatenate([[c[0]], c[:-1]])
sp = np.abs(rng.normal(0.0, 15.0, size=c.shape[0]))
df = pd.DataFrame({"datetime": pd.date_range("2025-10-11 02:30:00", periods=c.shape[0], freq="1min", tz="UTC"),
                   "open": o, "high": np.maximum(o, c) + sp, "low": np.minimum(o, c) - sp, "close": c,
                   "volume": rng.gamma(shape=2.0, scale=20.0, size=c.shape[0])})
csv = tmp / "bars.csv"
df.to_csv(csv, index=False)

CAP = {}
_fit = CustomTrainModel.fit


def _capturing_fit(self, *a, **k):
    CAP["model"], CAP["val"] = self, k.get("validation_data")
    return _fit(self, *a, **k)


CustomTrainModel.fit = _capturing_fit
if args.dgru:
    st.PROFILES["tiny"]["DETERMINISTIC_GRU"] = True
res = st.run_harness(profile="tiny", csv=csv, store=tmp / "s", case_ids=["control"], seeds=[0], probe="off")
(row,) = RunStore(tmp / "s").index.rows(res.scenario)
rows = read_metrics(tmp / "s" / row["run_dir"] / "metrics.jsonl")
keys17 = list(CONTRIB_KEYS[:17])          # the addends of custom_loss's total, in its order (contrib_pnl is 0 here)
out = {"argv": sys.argv[1:], "pid": os.getpid(), "dgru": args.dgru, "logged": [], "evals": [], "batches": []}
for r in rows:
    vc = [float(r[f"val_{k}"]) for k in CONTRIB_KEYS]
    out["logged"].append({"epoch": r.get("epoch"), "loss": r["loss"], "val_loss": r["val_loss"],
                          "val_loss_hex": float(r["val_loss"]).hex(),
                          "val_loss_f64": float(np.sum(np.asarray(vc, dtype=np.float64))),
                          "val_contrib": dict(zip(CONTRIB_KEYS, vc))})

model, val = CAP["model"], CAP["val"]
import tensorflow as tf  # noqa: E402


class _ReadAccumulators(tf.keras.callbacks.Callback):
    """After each validation batch: the loss Mean's (total, count) and the contrib group's [2, 18] state, as float32
    hex. Batch 0 has w = 32, so its loss total / 32 is that batch's objective total exactly and each contrib sum / 32
    that batch's addend exactly. Reading Variables between steps changes nothing in the graph."""

    def __init__(self):
        super().__init__()
        self.rows = []

    def on_test_batch_end(self, batch, logs=None):
        m = self.model
        lt = m._step_means["loss"]
        st_ = m._contrib_means._state.numpy()
        self.rows.append({"batch": int(batch), "loss_total": float(lt.total.numpy()), "loss_count": float(lt.count.numpy()),
                          "contrib_sum": [float(x) for x in st_[0]], "contrib_w": [float(x) for x in st_[1]],
                          "step_totals": {k: float(v.total.numpy()) for k, v in m._step_means.items()}})


for _ in range(args.trace):
    model._reset_light_accumulators()
    cb = _ReadAccumulators()
    loss = float(model.evaluate(val, verbose=0, return_dict=True, callbacks=[cb])["loss"])
    out.setdefault("trace", []).append({"loss": loss, "rows": cb.rows})
for _ in range(args.evals):
    out["evals"].append(float(model.evaluate(val, verbose=0, return_dict=True)["loss"]))
if args.logs:
    import collections

    seen = collections.defaultdict(collections.Counter)
    for _ in range(args.logs):
        model._reset_light_accumulators()
        for k, v in model.evaluate(val, verbose=0, return_dict=True).items():
            seen[k][float(v)] += 1
    out["logs_varying"] = {k: {repr(x): n for x, n in c.items()} for k, c in seen.items() if len(c) > 1}
    out["logs_n_keys"] = len(seen)
if args.terms:
    # A new function, traced after the rewrite is switched off (the option applies to graphs optimized afterwards):
    # every per-term value as the objective computes it, and the lambdas, as float32 hex, per batch.
    tf.config.optimizer.set_experimental_options({"arithmetic_optimization": False})
    names = ["lambda_trend_outer", "lambda_dir_outer", "lambda_dir", "lambda_var", "lambda_nll_outer",
             "lambda_coherence_outer", "lambda_crps", "lambda_soft_ece", "lambda_dir_align_outer"]

    @tf.function
    def _terms(x_window, y_true, last_close, extended_trends):
        y_pred = model(x_window, training=False)[:3 * model.n_horizons]
        c = model.custom_loss(x_window, y_true, y_pred, last_close, extended_trends, vacuum_overflow=None)
        fields = {k: tf.cast(v, tf.float32) for k, v in c._asdict().items()}
        lams = {k: tf.cast(getattr(model, k), tf.float32) for k in names}
        return fields, lams

    for i, batch in enumerate(val):
        fields, lams = _terms(*batch)
        out.setdefault("terms", []).append({"batch": i, "fields": {k: float(v.numpy()) for k, v in fields.items()},
                                            "lambdas": {k: float(v.numpy()) for k, v in lams.items()}})
if args.batch_evals:
    n_batches = sum(1 for _ in val)
    for i in range(n_batches):
        one = val.skip(i).take(1)
        w = int(next(iter(one))[1].shape[0])
        seen = []
        for _ in range(args.batch_evals):
            model._reset_light_accumulators()
            d = model.evaluate(one, verbose=0, return_dict=True)
            seen.append({"loss": float(d["loss"]), "contrib": [float(d[k]) for k in keys17]})
        out["batches"].append({"batch": i, "w": w, "evals": seen})
out["wall_s"] = round(time.time() - t0, 1)
json.dump(out, open(args.out, "w"), indent=1)
lg = out["logged"][-1]
print("val_loss", repr(lg["val_loss"]), lg["val_loss_hex"], "f64", repr(lg["val_loss_f64"]),
      "| evals distinct", sorted(set(out["evals"])), "| wall", out["wall_s"], "s", flush=True)
if args.logs:
    print(f"{args.logs} evaluations x {out['logs_n_keys']} logged keys; keys taking more than one value:",
          out["logs_varying"] or "none", flush=True)
