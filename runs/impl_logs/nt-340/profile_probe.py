"""NT-332: time and RSS of the stability harness's tiny control cell, probe off or on, at a chosen size.

usage: python profile_probe.py <off|on> <max_sequence_count> <epochs> <out_dir> [extra_profile_overrides_json [cprofile]]
Samples RSS every 1 s in a thread (psutil), kills itself above 8 GB, prints one JSON line at the end.
The metrics.jsonl rows carry the per-epoch wall clock via the sampler's timeline of row count.
"""
import cProfile
import json
import os
import pstats
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

mode, nseq, epochs, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
extra = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
use_prof = len(sys.argv) > 6
out.mkdir(parents=True, exist_ok=True)

import neural_trade  # noqa: F401,E402
from neural_trade.experiments import stability as st  # noqa: E402

proc = psutil.Process()
timeline, peak = [], [0.0]
stop = threading.Event()
t0 = time.time()


def sampler():
    while not stop.is_set():
        rss = proc.memory_info().rss / 2**30
        peak[0] = max(peak[0], rss)
        timeline.append((round(time.time() - t0, 1), round(rss, 2)))
        if rss > 8:
            print("RSS over 8 GB, killing", flush=True)
            os._exit(3)
        time.sleep(1)


threading.Thread(target=sampler, daemon=True).start()

# the synthetic bars of tests/conftest.py (synthetic_close + synthetic_bars, copied)
rng = np.random.default_rng(0)
close = (110_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=3_000)))).astype(np.float32).astype(np.float64)
rng = np.random.default_rng(1)
open_ = np.concatenate([[close[0]], close[:-1]])
spread = np.abs(rng.normal(0.0, 15.0, size=close.shape[0]))
bars = pd.DataFrame({"datetime": pd.date_range("2025-10-11 02:30:00", periods=close.shape[0], freq="1min", tz="UTC"),
                     "open": open_, "high": np.maximum(open_, close) + spread, "low": np.minimum(open_, close) - spread,
                     "close": close, "volume": rng.gamma(shape=2.0, scale=20.0, size=close.shape[0])})
csv = out / "bars.csv"
bars.to_csv(csv, index=False)

st.PROFILES["tiny"].update({"DETERMINISTIC_GRU": True, "MAX_SEQUENCE_COUNT": nseq, "EPOCHS": epochs, **extra})
pr = cProfile.Profile() if use_prof else None
t1 = time.time()
if pr:
    pr.enable()
res = st.run_harness(profile="tiny", csv=csv, store=out / "store", case_ids=["control"], seeds=[0], probe=mode)
if pr:
    pr.disable()
wall = time.time() - t1
stop.set()
if pr:
    with open(out / "cprofile.txt", "w") as f:
        pstats.Stats(pr, stream=f).sort_stats("cumulative").print_stats(40)
from neural_trade.experiments.store import RunStore  # noqa: E402
from neural_trade.telemetry.epoch_logger import read_metrics  # noqa: E402
(_row,) = RunStore(out / "store").index.rows(res.scenario)
_rows = read_metrics(out / "store" / _row["run_dir"] / "metrics.jsonl")
json.dump([{k: v for k, v in r.items() if k.startswith("probe_") or k in ("epoch", "loss", "val_loss")} for r in _rows],
          open(out / "probe_values.json", "w"), indent=0)
json.dump(timeline, open(out / "rss_timeline.json", "w"))
print(json.dumps({"extra": extra, "mode": mode, "nseq": nseq, "epochs": epochs, "wall_s": round(wall, 1), "peak_rss_gb": round(peak[0], 2)}))
