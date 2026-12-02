"""usage: diag.py OUT.json MONITOR(0|1) PROBES(comma list, e.g. off,on or off) -- runs harness arms in this process."""
import json, os, sys, tempfile, time
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np, pandas as pd
import neural_trade  # noqa
from pathlib import Path
from neural_trade.experiments import stability as st
from neural_trade.experiments.store import RunStore
from neural_trade.training import monitor as mon
from neural_trade.telemetry.epoch_logger import read_metrics

out, monitor_on, probes = sys.argv[1], sys.argv[2] == "1", sys.argv[3].split(",")
tmp = Path(tempfile.mkdtemp(prefix="diag_", dir=os.environ.get("DIAG_TMP")))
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
if not monitor_on:
    thr = tmp / "thr.yaml"
    txt = mon.THRESHOLDS_FILE.read_text(encoding="utf-8")
    assert "enabled: true" in txt
    thr.write_text(txt.replace("enabled: true", "enabled: false", 1), encoding="utf-8")
    mon.THRESHOLDS_FILE = thr
import tensorflow as tf
if os.environ.get("NT335_NOGRAPPLER"): tf.config.optimizer.set_experimental_options({"disable_meta_optimizer": True})
st.PROFILES["tiny"]["DETERMINISTIC_GRU"] = True
res_all = {}
for i, p in enumerate(probes):
    t = time.time()
    res = st.run_harness(profile="tiny", csv=csv, store=tmp / f"{i}_{p}", case_ids=["control"], seeds=[0], probe=p)
    (row,) = RunStore(tmp / f"{i}_{p}").index.rows(res.scenario)
    rows = read_metrics(tmp / f"{i}_{p}" / row["run_dir"] / "metrics.jsonl")
    res_all[f"{i}_{p}"] = [{k: v for k, v in r.items() if k == "loss" or k.startswith("val_")} for r in rows]
    print(p, "done", round(time.time() - t), "s", flush=True)
json.dump(res_all, open(out, "w"))
