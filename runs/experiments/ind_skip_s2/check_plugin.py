"""The plug-in against features.py, and inside the real model: CUDA_VISIBLE_DEVICES=-1 python check_plugin.py -> out/check_plugin.json
1. the 19 numbers of 4,000 windows of the Binance file equal features.indicators; 2. the default network built with the plug-in reads 19 skip
features, its other weights are the default's, and its start is the logistic of stage1.py; 3. without the plug-in it reads 8."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import neural_trade  # noqa: E402,F401
import tensorflow as tf  # noqa: E402
from features import indicators  # noqa: E402
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.models.layers.direction_skip import fit_direction_skip  # noqa: E402
from neural_trade.registries import load_all  # noqa: E402
from neural_trade.utils.seeding import seed_everything  # noqa: E402

CSV = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
f0 = json.load(open(HERE.parent / "seriesnet_s1/folds.json", encoding="utf-8"))["A"]["-9"]
a0, n = f0["train"][0], 30000
df = pd.read_csv(CSV, skiprows=range(1, a0 - 200 + 1), nrows=n + 400)
o, h, lo, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
ref = indicators(o, h, lo, c, v)
at = np.arange(200, 200 + n, 7)[:4000]
cfg = Config.from_yaml(HERE.parents[2] / "configs/default.yaml")
cfg.CSV_PATH = CSV
series = tuple(cfg.INPUT_SERIES)
scale, vm = float(np.std(np.diff(c[200:200 + n:15]))), float(v[200:200 + n].mean())
bars = np.stack([df[k].to_numpy(float) for k in series], 1)
win = np.stack([bars[i - 59:i + 1] for i in at])
iv = series.index("volume")
win[:, :, [k for k in range(len(series)) if k != iv]] -= c[at][:, None, None]
win[:, :, [k for k in range(len(series)) if k != iv]] /= scale
win[:, :, iv] /= vm

seed_everything(0)
from neural_trade.models.registry import Models  # noqa: E402
plain = Models.build(cfg.MODEL_NAME, cfg)
out = dict(plain_features=int(plain.get_layer("direction_skip_features").output.shape[-1]))
cfg.PLUGINS_DIR = str(HERE / "plugin")
load_all(cfg, plugins_dir=cfg.PLUGINS_DIR, strict=True)
seed_everything(0)
net = Models.build(cfg.MODEL_NAME, cfg)
out["plugin_features"] = int(net.get_layer("direction_skip_features").output.shape[-1])
ctx = plain.input_shape[-1] - len(series)
X = np.concatenate([win, np.zeros((*win.shape[:2], ctx))], -1).astype(np.float32)
got = tf.keras.Model(net.inputs, net.get_layer("direction_skip_features").output)(X).numpy()
err = np.abs(got - ref[at])
out["largest_error"], out["by_column"] = float(err.max()), err.max(0).round(6).tolist()
same = {w.name: float(np.abs(w.numpy() - u.numpy()).max()) for w, u in zip(sorted(plain.weights, key=lambda q: q.name), sorted(net.weights, key=lambda q: q.name)) if w.shape == u.shape}
out["weights"], out["weights_of_equal_shape_that_differ"] = [len(plain.weights), len(net.weights)], [k for k, d in same.items() if d > 0][:8]
y = np.column_stack([c[at + q] - c[at] for q in (10, 15, 20)])
s = fit_direction_skip(net, cfg, X, y, c[at])
out["fitted_features"], out["kernel"] = len(s["norm_mean"]), list(net.get_layer("direction_h0_skip").kernel.shape)
from stage1 import newton  # noqa: E402
Z = (ref[at] - ref[at].mean(0)) / np.maximum(ref[at].std(0), 1e-3)
p0 = net.predict(X, batch_size=512, verbose=0)
k = [i for i, t in enumerate(net.output_names) if t.startswith("direction_h0")][0]
ok = np.abs(y[:, 0] / c[at]) > cfg.DIR_DEADBAND_BPS * 1e-4
w = newton(Z[ok], (y[ok, 0] > 0).astype(float), float(cfg.DIRECTION_SKIP_L2))
out["start_equals_the_logistic"] = float(np.abs(p0[k].ravel() - 1 / (1 + np.exp(-(Z @ w[:-1] + w[-1])))).max())
json.dump(out, open(HERE / "out/check_plugin.json", "w"), indent=1)
print(json.dumps(out, indent=1))
