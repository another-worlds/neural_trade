"""NT-337 criterion 5 (D-018): CPU sec_per_step of one training run, for an interleaved before/after comparison.

usage: timing.py OUT.json {close|default} [--epochs 4] [--seqs 2500]
Run it with PYTHONPATH pointing at the code tree to time (the base's src or the branch's). Trains one cell of the
synthetic bars (the conftest fixture) for --epochs epochs and writes the per-epoch sec_per_step of metrics.jsonl
(the project's measure: the epoch's wall time, validation included, over its training steps):
- close: the harness tiny profile (close-only input: Grappler's arithmetic rewrite on, the path NT-337 changes),
  with MAX_SEQUENCE_COUNT --seqs, DETERMINISTIC_GRU on, probe off, calibration as the harness runs it;
- default: the default network (OHLCV input: the rewrite off, a graph NT-337 leaves op for op), the engine test's
  overrides with MAX_SEQUENCE_COUNT --seqs.
The value of a run is the median of epochs 2..E (epoch 1 pays the trace).
"""
import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("which", choices=["close", "default"])
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--seqs", type=int, default=2500)
ap.add_argument("--rewrite-off", action="store_true",
                help="force Grappler's arithmetic rewrite off for this run (a close-only cell trains as a "
                     "multi-series one does): the option NT-337 reports to the lead, not adopted")
a = ap.parse_args()
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import neural_trade  # noqa: E402
from neural_trade.experiments.store import RunStore  # noqa: E402
from neural_trade.telemetry.epoch_logger import read_metrics  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="nt337t_", dir=os.environ.get("DIAG_TMP")))
rng = np.random.default_rng(0)
close = (110_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=3_000)))).astype(np.float32)
rng = np.random.default_rng(1)
c = close.astype(np.float64)
o = np.concatenate([[c[0]], c[:-1]])
sp = np.abs(rng.normal(0.0, 15.0, size=c.shape[0]))
pd.DataFrame({"datetime": pd.date_range("2025-10-11 02:30:00", periods=c.shape[0], freq="1min", tz="UTC"),
              "open": o, "high": np.maximum(o, c) + sp, "low": np.minimum(o, c) - sp, "close": c,
              "volume": rng.gamma(shape=2.0, scale=20.0, size=c.shape[0])}).to_csv(tmp / "bars.csv", index=False)
if a.rewrite_off:
    import tensorflow as tf

    import neural_trade.training.trainer as _trainer
    import neural_trade.utils.seeding as _seeding

    def _off(config):
        tf.config.optimizer.set_experimental_options({"arithmetic_optimization": False})
        return False

    _seeding.set_arithmetic_rewrite = _off
    _trainer.set_arithmetic_rewrite = _off
t0 = time.time()
if a.which == "close":
    from neural_trade.experiments import stability as st

    st.PROFILES["tiny"].update({"DETERMINISTIC_GRU": True, "EPOCHS": a.epochs, "MAX_SEQUENCE_COUNT": a.seqs})
    res = st.run_harness(profile="tiny", csv=tmp / "bars.csv", store=tmp / "s", case_ids=["control"], seeds=[0],
                         probe="off")
    (row,) = RunStore(tmp / "s").index.rows(res.scenario)
    rows = read_metrics(tmp / "s" / row["run_dir"] / "metrics.jsonl")
else:
    import yaml

    from neural_trade.cli import main

    spec = {"schema_version": 1, "name": "timing", "description": "NT-337 timing",
            "overrides": {"CSV_PATH": str(tmp / "bars.csv"), "MAX_SEQUENCE_COUNT": a.seqs, "EPOCHS": a.epochs,
                          "BATCH_SIZE": 32},
            "variants": {"default": {}}, "folds": [-2], "seeds": [0],
            "strategy": {"name": "calibrated_quantile", "params": {}}, "backtest": {"random_seeds": 5},
            "run": {"calibrate": False, "save_artifacts": False}}
    (tmp / "timing.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    os.chdir(tmp)
    assert main(["scenario", "run", str(tmp / "timing.yaml"), "--store", str(tmp / "runs")]) == 0
    (row,) = RunStore(tmp / "runs").index.rows()
    rows = read_metrics(tmp / "runs" / row["run_dir"] / "metrics.jsonl")
sps = [r.get("sec_per_step") for r in rows]
out = {"which": a.which, "rewrite_off_forced": a.rewrite_off,
       "src": os.path.dirname(os.path.dirname(neural_trade.__file__)), "sec_per_step": sps,
       "n_steps": [r.get("n_steps") for r in rows], "median_2_on": statistics.median(sps[1:]) if len(sps) > 1 else None,
       "loss": [r.get("loss") for r in rows], "val_loss": [r.get("val_loss") for r in rows],
       "chosen_epoch": (min(range(len(rows)), key=lambda e: rows[e].get("val_loss", float("inf"))) + 1) if rows else None,
       "wall_s": round(time.time() - t0, 1)}
json.dump(out, open(a.out, "w"), indent=1)
print(a.which, out["src"], "median sec/step epochs 2..:", out["median_2_on"], "steps", out["n_steps"], flush=True)
