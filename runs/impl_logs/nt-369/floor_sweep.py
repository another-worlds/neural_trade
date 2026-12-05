"""NT-369 step 2: choose and bound the ratio floor F (Config.INDICATOR_RATIO_FLOOR).

For each normaliser (window_relative, the default; window_sigma, NT-107) and each F, on the test block's first 3000
windows of the bundled file (qa-deep's set-up: default Config, seed 0, the direction heads' weights redrawn from
N(0, 0.5) with rng 7 so P(up) depends on the input):

* noise: Gaussian noise of std eps on the four OHLC channels of the normalised input (rng 1, as qa-deep) -> the largest
  response of every learnable_indicators channel and of P(up) per horizon;
* level (window_sigma only, qa-deep's qa_maths.py): every raw price x k (k = 3, 0.37) before normalising -> the same
  responses (float32 rounding of the raw prices is the only difference, the graph divides by the window's scale);
* binding: on the clean windows, the cells (window, bar) where F changes a channel against F = 0, per family and per
  bar position, and the largest change.

With --fit-trunk-norm the TrunkInputNorm statistics are measured on the normalised TRAIN windows right after the
model is built, as training does before its first step (fit_trunk_input_norm); without it (qa-deep's probe, the first
run) the trunk norm is the identity and the raw indicator channels reach the GRU. --floors picks the floors.

Usage: python floor_sweep.py <out.json> [--fit-trunk-norm] [--floors 0,1e-4,...]
"""
import argparse
import json

import numpy as np

import neural_trade  # noqa: F401
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.data.processor import split_arrays
from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler
from neural_trade.data.variance_context import context_size
from neural_trade.indicators import Indicators, indicator_instances
from neural_trade.registries.models import Models
from neural_trade.utils.seeding import seed_everything

FLOORS = (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
EPS = (1e-6, 1e-5)
LEVELS = (3.0, 0.37)


def channel_families(config):
    names = []
    for fam_name, insts in indicator_instances(config).items():
        fam = Indicators.get(fam_name)
        for i in range(len(insts)):
            for ch in fam.channels:
                names.append(f"{fam_name}[{i}].{ch.name}")
    names.append("close_raw")
    return names


def build_probe(cfg, train_windows=None):
    tf.keras.backend.clear_session()
    seed_everything(0)
    model = Models.build(cfg.MODEL_NAME, cfg)
    rng = np.random.default_rng(7)
    for i in range(3):
        for nm in (f"direction_h{i}_logit", f"direction_h{i}_skip"):
            ly = model.get_layer(nm)
            ly.set_weights([rng.normal(0, 0.5, size=w.shape).astype(np.float32) for w in ly.get_weights()])
    if train_windows is not None:
        from neural_trade.models.layers.trunk_input_norm import fit_trunk_input_norm
        fit_trunk_input_norm(model, train_windows)
    outs = [model.get_layer("learnable_indicators").output] + [model.get_layer(f"direction_h{i}_clip").output
                                                               for i in range(3)]
    probe = tf.keras.Model(model.inputs, outs)
    fingerprint = float(sum(np.sum(w) for w in model.get_weights()))
    return probe, fingerprint


def run(probe, Xn):
    parts = [[t.numpy() for t in probe(Xn[lo:lo + 1000], training=False)] for lo in range(0, Xn.shape[0], 1000)]
    return [np.concatenate([p[k] for p in parts]) for k in range(len(parts[0]))]


def summarise(a, b, names):
    d = np.abs(a[0] - b[0])
    per_ch = d.max(axis=(0, 1))
    fam_max = {}
    for k, nm in enumerate(names):
        fam = nm.split("[")[0] + "." + nm.split(".")[-1]
        fam_max[fam] = max(fam_max.get(fam, 0.0), float(per_ch[k]))
    order = np.argsort(per_ch)[::-1][:5]
    return {"family_channel_max": fam_max,
            "top5": [{"name": names[k], "maxdiff": float(per_ch[k])} for k in order],
            "pup_maxdiff": [float(np.abs(a[1 + i] - b[1 + i]).max()) for i in range(3)],
            "pup_frac_gt_1e-3": [float((np.abs(a[1 + i] - b[1 + i]) > 1e-3).mean()) for i in range(3)]}


def main(out_path, fit_trunk_norm=False, floors=FLOORS):
    base = Config()
    B = split_arrays(base)
    tr, te = B["train"], B["test"]
    series = list(base.INPUT_SERIES)
    ts = fit_target_scaler(tr["y"])
    Xm, lc = te["X_model"][:3000], te["last_close"][:3000]
    out = {"floors": list(floors), "eps": list(EPS), "levels": list(LEVELS), "fit_trunk_norm": bool(fit_trunk_norm),
           "runs": {}}
    for kind in ("window_relative", "window_sigma"):
        cfg0 = base.override(WINDOW_NORMALIZER=kind)
        kw = dict(horizon_steps=cfg0.HORIZON_STEPS, sigma_floor=cfg0.WINDOW_SIGMA_FLOOR,
                  last_close=tr["last_close"]) if kind == "window_sigma" else {}
        norm = WindowNormalizer.fit(kind, tr["X_model"], ts, input_series=series, n_context=context_size(cfg0), **kw)
        names = channel_families(cfg0)
        Xn = norm.transform(Xm, lc)
        Xtr = norm.transform(tr["X_model"], tr["last_close"]) if fit_trunk_norm else None
        noisy = {}
        for eps in EPS:
            P = Xn.copy()
            P[..., :4] += np.random.default_rng(1).normal(0, eps, size=P[..., :4].shape).astype(np.float32)
            noisy[eps] = P
        levels = {}
        if kind == "window_sigma":
            for k in LEVELS:
                Xr = np.array(Xm, dtype=np.float32, copy=True)
                Xr[..., :4] *= k
                levels[k] = norm.transform(Xr, (np.asarray(lc, dtype=np.float32) * k))
        clean0 = None
        for F in floors:
            cfg = cfg0.override(INDICATOR_RATIO_FLOOR=F)
            probe, fp = build_probe(cfg, Xtr)
            clean = run(probe, Xn)
            rec = {"weights_fingerprint": fp}
            for eps, P in noisy.items():
                rec[f"noise_{eps}"] = summarise(clean, run(probe, P), names)
            for k, Xk in levels.items():
                rec[f"level_x{k}"] = summarise(clean, run(probe, Xk), names)
            if clean0 is None:
                clean0 = clean
            else:
                d = np.abs(clean[0] - clean0[0])                     # [N, L, K]
                changed = d > 0
                fam_cells, fam_max = {}, {}
                for k, nm in enumerate(names):
                    fam = nm.split("[")[0]
                    fam_cells[fam] = fam_cells.get(fam, 0) + int(changed[..., k].sum())
                    fam_max[fam] = max(fam_max.get(fam, 0.0), float(d[..., k].max()))
                any_ch = changed.any(axis=2)                         # [N, L]
                rec["binding_on_clean"] = {
                    "cells_changed_per_family": fam_cells, "max_change_per_family": fam_max,
                    "windows_with_any_change": int(any_ch.any(axis=1).sum()),
                    "cells_with_any_change_by_bar": [int(v) for v in any_ch.sum(axis=0)],
                    "share_of_channel_cells_changed": float(changed.mean()),
                    "pup_max_change": [float(np.abs(clean[1 + i] - clean0[1 + i]).max()) for i in range(3)]}
            out["runs"][f"{kind}/F={F:g}"] = rec
            print(kind, F, json.dumps({k: v for k, v in rec.items() if k != "binding_on_clean"})[:1500], flush=True)
            if "binding_on_clean" in rec:
                print("   binding", json.dumps(rec["binding_on_clean"])[:1500], flush=True)
            json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--fit-trunk-norm", action="store_true")
    ap.add_argument("--floors", default=",".join(f"{f:g}" for f in FLOORS))
    a = ap.parse_args()
    main(a.out, a.fit_trunk_norm, tuple(float(v) for v in a.floors.split(",")))
