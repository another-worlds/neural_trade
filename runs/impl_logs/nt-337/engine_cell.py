"""NT-337 criterion 4: the engine test's scenario, run once in this process, with what the test compares.

usage: engine_cell.py OUT.json

tests/test_experiment_engine.py::test_a_real_scenario_trains_scores_and_resumes_through_the_cli runs the scenario
`tiny_real` (the default network: OHLCV input, so Grappler's arithmetic rewrite is off; MAX_SEQUENCE_COUNT 1500,
EPOCHS 1, BATCH_SIZE 32, folds -2 and -1, seed 0, calibrate off, artifacts saved) through the CLI twice and compares
the index rows (without ids and clocks) and the scores bitwise. This runs it once through the same CLI on the same
synthetic bars (the conftest fixture), and writes the compared rows and scores plus every cell's metrics.jsonl
(per epoch) to OUT.json, so two runs can be diffed key by key (diff_engine.py).
"""
import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
args = ap.parse_args()
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import neural_trade  # noqa: F401,E402
from neural_trade.cli import main  # noqa: E402
from neural_trade.experiments.store import RunStore  # noqa: E402
from neural_trade.telemetry.epoch_logger import read_metrics  # noqa: E402

VOLATILE = {"run_id", "run_dir", "created_utc", "finished_utc", "wall_s", "sec_per_step"}   # as the test
tmp = Path(tempfile.mkdtemp(prefix="nt337eng_", dir=os.environ.get("DIAG_TMP")))
rng = np.random.default_rng(0)
close = (110_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=3_000)))).astype(np.float32)
rng = np.random.default_rng(1)
c = close.astype(np.float64)
o = np.concatenate([[c[0]], c[:-1]])
sp = np.abs(rng.normal(0.0, 15.0, size=c.shape[0]))
pd.DataFrame({"datetime": pd.date_range("2025-10-11 02:30:00", periods=c.shape[0], freq="1min", tz="UTC"),
              "open": o, "high": np.maximum(o, c) + sp, "low": np.minimum(o, c) - sp, "close": c,
              "volume": rng.gamma(shape=2.0, scale=20.0, size=c.shape[0])}).to_csv(tmp / "bars.csv", index=False)
spec = {"schema_version": 1, "name": "tiny_real", "description": "engine test",
        "overrides": {"CSV_PATH": str(tmp / "bars.csv"), "MAX_SEQUENCE_COUNT": 1500, "EPOCHS": 1, "BATCH_SIZE": 32},
        "variants": {"default": {}}, "folds": [-2, -1], "seeds": [0],
        "strategy": {"name": "calibrated_quantile", "params": {}}, "backtest": {"random_seeds": 5},
        "run": {"calibrate": False, "save_artifacts": True}}
path = tmp / "tiny_real.yaml"
path.write_text(yaml.safe_dump(copy.deepcopy(spec)), encoding="utf-8")
os.chdir(tmp)
assert main(["scenario", "run", str(path), "--store", str(tmp / "runs")]) == 0
store = RunStore(tmp / "runs")
idx = store.index
rows = idx.rows(status="done")
out = {"pid": os.getpid(), "argv": sys.argv[1:],
       "rows": {r["cell_key"]: {k: v for k, v in r.items() if k not in VOLATILE} for r in rows},
       "scores": {r["cell_key"]: idx.scores(r["run_id"]) for r in rows},
       "metrics": {r["cell_key"]: read_metrics(tmp / "runs" / r["run_dir"] / "metrics.jsonl") for r in rows}}
json.dump(out, open(args.out, "w"), indent=1, default=str)
print("done", {k: (v.get("sharpe_net"), v.get("val_loss")) for k, v in out["rows"].items()}, flush=True)
