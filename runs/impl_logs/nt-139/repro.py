"""Degenerate PredictionFrames through every analytics figure; prints the traceback of each failure."""
import sys
import traceback
import warnings

import numpy as np

import neural_trade  # noqa: F401
from neural_trade.evaluation.frame import PredictionFrame
from neural_trade.visualization import model_analytics as MA

H = ("h0", "h1", "h2")


def frame(n, *, sigma=None, delta=None, y=None, iv="normal", p=None, seed=0):
    rng = np.random.default_rng(seed)
    sig = rng.uniform(60, 240, (n, 3)) if sigma is None else np.broadcast_to(sigma, (n, 3)).astype(float)
    yy = rng.normal(0, 1, (n, 3)) * 150 if y is None else np.broadcast_to(y, (n, 3)).astype(float)
    d = 0.1 * yy if delta is None else np.broadcast_to(delta, (n, 3)).astype(float)
    pp = 1 / (1 + np.exp(-yy / 300)) if p is None else np.broadcast_to(p, (n, 3)).astype(float)
    if iv == "normal":
        ints = {h: (d[:, i] - 1.645 * sig[:, i], d[:, i] + 1.645 * sig[:, i]) for i, h in enumerate(H)}
    elif iv == "full":
        ints = {h: (d[:, i] - 1e9, d[:, i] + 1e9) for i, h in enumerate(H)}
    elif iv == "nan":
        ints = {h: (np.full(n, np.nan), np.full(n, np.nan)) for h in H}
    elif iv == "zero":
        ints = {h: (d[:, i], d[:, i]) for i, h in enumerate(H)}
    else:
        ints = None
    return PredictionFrame(
        y=np.array(yy), last_close=np.full(n, 100_000.0), delta={h: np.array(d[:, i]) for i, h in enumerate(H)},
        direction_prob={h: np.array(pp[:, i]) for i, h in enumerate(H)},
        variance_scaled={h: (np.array(sig[:, i]) / 100.0) ** 2 for i, h in enumerate(H)}, pred_scale=100.0,
        direction_prob_calibrated={h: np.array(pp[:, i]) for i, h in enumerate(H)}, intervals=ints)


CASES = {
    "n3000_full": lambda: frame(3000, iv="full"),
    "n1": lambda: frame(1),
    "n2": lambda: frame(2),
    "n7": lambda: frame(7),
    "const_sigma": lambda: frame(3000, sigma=100.0),
    "sigma_floor": lambda: frame(3000, sigma=1e-9),
    "sigma_zero": lambda: frame(3000, sigma=0.0),
    "const_head": lambda: frame(3000, delta=0.0, p=0.5),
    "zero_width": lambda: frame(3000, iv="zero"),
    "nan_iv": lambda: frame(3000, iv="nan"),
    "no_iv": lambda: frame(3000, iv=None),
    "y_zero": lambda: frame(3000, y=0.0, delta=0.0),
}
FIGS = sys.argv[1:] or ["variance", "direction", "delta", "confidence", "coherence"]
for name, mk in CASES.items():
    for f in FIGS:
        fn = getattr(MA, f + "_analytics")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn(mk(), None)
            print(f"OK   {name:12s} {f}")
        except Exception as ex:  # noqa: BLE001
            tb = traceback.extract_tb(ex.__traceback__)
            last = [fr for fr in tb if "neural_trade" in fr.filename][-1]
            print(f"FAIL {name:12s} {f}: {type(ex).__name__}: {str(ex)[:90]} @ {last.filename.split('neural_trade')[-1]}:{last.lineno}")
