"""NT-369 criterion 3: where the ratio floor binds on the golden run's own data.

The golden 'wide' setup (scripts/golden_run.py WIDE_OVERRIDES: the timed walk-forward fold -2 of the bundled file) on
the shipped defaults: every window of its train / val / cal / test blocks, normalised as the run normalises them, through
the LearnableIndicators layer at its initial periods (meta_adjust 0) with the floor off and on. A cell (window, bar,
channel) "changes" when the two outputs differ at all. Reported per block, per family, per bar position, with the
largest change, and the windows' first one-bar close move (in input units) of the changed windows.

Usage: python golden_binding.py <out.json> [FLOOR]
"""
import json
import sys

import numpy as np

import neural_trade  # noqa: F401
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.data.processor import split_arrays
from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler
from neural_trade.data.variance_context import context_size
from neural_trade.indicators import Indicators, indicator_instances, num_learnable_logits
from neural_trade.models.layers import LearnableIndicators

sys.path.insert(0, "scripts")
from golden_run import WIDE_OVERRIDES  # noqa: E402


def families(cfg):
    out = []
    for name, insts in indicator_instances(cfg).items():
        out += [name] * (len(Indicators.get(name).channels) * len(insts))
    return out + ["close_raw"]


def main(out_path, floor=1e-4):
    base = Config().override(**WIDE_OVERRIDES)
    B = split_arrays(base)
    series = list(base.INPUT_SERIES)
    ts = fit_target_scaler(B["train"]["y"])
    norm = WindowNormalizer.fit(base.WINDOW_NORMALIZER, B["train"]["X_model"], ts, input_series=series,
                                n_context=context_size(base))
    fams = families(base)
    n_series = len(series)
    layers = {}
    for F in (0.0, floor):
        # a deep copy per floor: Config.override mutates in place (a first version of this script built both
        # layers on one object, so both read the last floor and nothing differed)
        layers[F] = LearnableIndicators(base.copy(INDICATOR_RATIO_FLOOR=F))
    n_logits = num_learnable_logits(base)
    ci = series.index("close")
    out = {"floor": floor, "target_scale": float(ts.scale_[0]), "blocks": {}}
    for blk in ("train", "val", "cal", "test"):
        X = norm.transform(B[blk]["X_model"], B[blk]["last_close"])[..., :n_series]
        res = {}
        changed_cells = np.zeros(len(fams), dtype=np.int64)
        max_change = np.zeros(len(fams))
        by_bar = np.zeros(X.shape[1], dtype=np.int64)
        changed_windows = []
        for lo in range(0, X.shape[0], 1024):
            xb = tf.constant(X[lo:lo + 1024])
            meta = tf.zeros([xb.shape[0], n_logits])
            a, b = (layers[F]([xb, meta]).numpy() for F in (0.0, floor))
            d = np.abs(a - b)
            ch = d > 0
            changed_cells += ch.sum(axis=(0, 1))
            max_change = np.maximum(max_change, d.max(axis=(0, 1)))
            by_bar += ch.any(axis=2).sum(axis=0)
            changed_windows += (lo + np.flatnonzero(ch.any(axis=(1, 2)))).tolist()
        per_fam_cells, per_fam_max = {}, {}
        for k, fam in enumerate(fams):
            per_fam_cells[fam] = per_fam_cells.get(fam, 0) + int(changed_cells[k])
            per_fam_max[fam] = max(per_fam_max.get(fam, 0.0), float(max_change[k]))
        first_moves = np.abs(X[changed_windows, 1, ci] - X[changed_windows, 0, ci]) if changed_windows else np.array([])
        res.update(n_windows=int(X.shape[0]), windows_changed=len(changed_windows),
                   cells_changed_per_family=per_fam_cells, max_change_per_family=per_fam_max,
                   windows_with_a_change_by_bar=[int(v) for v in by_bar],
                   first_close_move_of_changed_windows_quantiles=(
                       {q: float(np.quantile(first_moves, q)) for q in (0.0, 0.5, 0.9, 1.0)} if first_moves.size else {}),
                   share_of_cells_changed=float(changed_cells.sum() / (X.shape[0] * X.shape[1] * len(fams))))
        out["blocks"][blk] = res
        print(blk, json.dumps(res)[:1200], flush=True)
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], *(float(v) for v in sys.argv[2:3]))
