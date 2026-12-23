"""NT-213: rebuild the test-block PredictionFrames of qa-deep's NT-042 variants A, B and C from the stored
predictions (D:/Разобрать/nt/nt_qa/exact/<code>/<V>.npz) and the test targets the data layer gives for the
same MAX_SEQUENCE_COUNT, then call model_analytics.variance_analytics on each (no training).

usage: python nt213_rebuild.py [base|new]
"""
import sys
import traceback
from pathlib import Path

import numpy as np

import neural_trade
from neural_trade.core.config import Config
from neural_trade.data.processor import DataProcessor  # noqa: E402  (path checked below)
from neural_trade.evaluation.frame import PredictionFrame
from neural_trade.visualization import model_analytics as MA

code = sys.argv[1] if len(sys.argv) > 1 else "base"
REPO = Path(neural_trade.__file__).resolve().parents[2]
cfg = Config()
cfg.CSV_PATH = str(REPO / "binance_btcusdt_1min_ccxt.csv")
cfg.MAX_SEQUENCE_COUNT = 2000
cfg.BATCH_SIZE = 64
dp = DataProcessor(cfg)
df, close = dp.load_and_prepare_data()
out = dp.prepare_datasets(df, close)
y_test, last_close = np.asarray(out[9]), np.asarray(out[6])
H = ("h0", "h1", "h2")
for v in "ABC":
    z = np.load(f"D:/Разобрать/nt/nt_qa/exact/{code}/{v}.npz")
    n = len(z["pred/delta/h0"])
    assert len(y_test) == n, (len(y_test), n)
    frame = PredictionFrame(
        y_test, last_close, {h: z[f"cal/delta/{h}"] for h in H}, {h: z[f"pred/direction_prob/{h}"] for h in H},
        {h: z[f"pred/variance/{h}"] for h in H}, float(out[10].scale_[0]), float(out[10].mean_[0]), tuple(cfg.HORIZON_STEPS), "test",
        {h: z[f"cal/direction_prob/{h}"] for h in H}, {h: tuple(z[f"cal/interval/{h}"]) for h in H})
    cov = {h: float(np.mean((y_test[:, i] >= z[f"cal/interval/{h}"][0]) & (y_test[:, i] <= z[f"cal/interval/{h}"][1])))
           for i, h in enumerate(H)}
    print(v, "n", n, "conformal coverage", cov)
    try:
        MA.variance_analytics(frame, cfg)
        print(v, "variance_analytics OK")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
