"""NT-369 step 1: reproduce qa-deep's sensitivity finding on NT-107 (D:/Разобрать/nt/nt_qa/nt107/qa_sensitivity.py)
and locate it: which family / instance / channel each sensitive `learnable_indicators` channel is, at which window and
bar the jump sits, and what the family's internals are there.

Same set-up as qa-deep's script (default Config, bundled 30-day file, test block's first 3000 windows, seed 0, Gaussian
noise of std eps on the four OHLC channels of the NORMALISED model input, seed 1), on the CPU.

Usage: python repro_sensitivity.py <out.json> [WINDOW_NORMALIZER]
"""
import json
import sys

import numpy as np

import neural_trade  # noqa: F401  (CUDA DLLs, TF env) before tensorflow
import tensorflow as tf

import neural_trade.utils.math as mh
from neural_trade.core.config import Config
from neural_trade.data.processor import split_arrays
from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler
from neural_trade.indicators import Indicators, indicator_instances
from neural_trade.registries.models import Models
from neural_trade.utils.seeding import seed_everything


def channel_names(config):
    names = []
    for fam_name, insts in indicator_instances(config).items():
        fam = Indicators.get(fam_name)
        for i in range(len(insts)):
            for ch in fam.channels:
                names.append(f"{fam_name}[{i}].{ch.name}")
    names.append("close_raw")
    return names


def main(out_path, kind="window_relative"):
    base = Config()
    B = split_arrays(base)
    tr, te = B["train"], B["test"]
    series = list(base.INPUT_SERIES)
    ts = fit_target_scaler(tr["y"])
    Xm, lc = te["X_model"][:3000], te["last_close"][:3000]
    cfg = base.override(WINDOW_NORMALIZER=kind)
    kw = dict(horizon_steps=cfg.HORIZON_STEPS, sigma_floor=cfg.WINDOW_SIGMA_FLOOR, last_close=tr["last_close"]) \
        if kind == "window_sigma" else {}
    from neural_trade.data.variance_context import context_size
    norm = WindowNormalizer.fit(kind, tr["X_model"], ts, input_series=series, n_context=context_size(cfg), **kw)
    tf.keras.backend.clear_session()
    seed_everything(0)
    model = Models.build(cfg.MODEL_NAME, cfg)
    names = channel_names(cfg)
    layer = model.get_layer("learnable_indicators")
    probe = tf.keras.Model(model.inputs, [layer.output, model.get_layer("meta_adjust").output,
                                          layer.input[0]])
    Xn = norm.transform(Xm, lc)
    ci = series.index("close")
    out = {"kind": kind, "target_scale": float(ts.scale_[0]), "n_windows": int(Xn.shape[0]),
           "n_channels": len(names), "channel_names": names, "eps": {}}
    a_ind, a_meta, a_in = [t.numpy() for t in probe(Xn, training=False)]
    # how many windows start flat (the first one-bar close move exactly 0), and how many have an exactly flat bar
    close_n = Xn[..., ci]
    d = np.diff(close_n, axis=1)
    out["windows_first_move_zero"] = int((d[:, 0] == 0).sum())
    out["share_of_zero_one_bar_close_moves"] = float((d == 0).mean())
    run = 0
    longest = np.zeros(d.shape[0], dtype=int)
    for t in range(d.shape[1]):
        run = np.where(d[:, t] == 0, (run if np.ndim(run) else np.zeros(d.shape[0], dtype=int)) + 1, 0)
        longest = np.maximum(longest, run)
    out["longest_flat_close_run_bars_max"] = int(longest.max())
    out["windows_with_flat_close_run_ge_3"] = int((longest >= 3).sum())
    # per-channel training-block spread of the clean channels (the scale a jump is measured against)
    ind_std = a_ind.reshape(-1, a_ind.shape[-1]).std(axis=0)
    for eps in (1e-6, 1e-5, 1e-4):
        P = Xn.copy()
        P[..., :4] += np.random.default_rng(1).normal(0, eps, size=P[..., :4].shape).astype(np.float32)
        b_ind = probe(P, training=False)[0].numpy()
        diff = np.abs(a_ind - b_ind)                        # [N, L, K]
        per_ch = diff.max(axis=(0, 1))
        order = np.argsort(per_ch)[::-1]
        rec = {"top10": [], "n_channels_maxdiff_gt_1": int((per_ch > 1).sum()),
               "n_channels_maxdiff_gt_1pct_of_std": int((per_ch > 0.01 * ind_std).sum())}
        for k in order[:10]:
            n, t = np.unravel_index(np.argmax(diff[..., k]), diff.shape[:2])
            rec["top10"].append({"channel": int(k), "name": names[k], "maxdiff": float(per_ch[k]),
                                 "maxdiff_over_channel_std": float(per_ch[k] / max(ind_std[k], 1e-30)),
                                 "window": int(n), "bar": int(t), "clean": float(a_ind[n, t, k]),
                                 "noisy": float(b_ind[n, t, k]),
                                 "n_cells_gt_1": int((diff[..., k] > 1).sum()),
                                 "close_n_bars_0_to_bar": [float(v) for v in close_n[n, :t + 1][:12]]})
        out["eps"][str(eps)] = rec
        print(eps, json.dumps(rec, indent=1)[:4000], flush=True)
    # the internals of the two channels qa-deep named, at their worst cell at eps 1e-6
    rec = out["eps"]["1e-06"]
    flat = layer._plans(tf.constant(a_meta))
    fams = [f for f, _i, vms in layer._families for _ in vms]
    internals = {}
    P = Xn.copy()
    P[..., :4] += np.random.default_rng(1).normal(0, 1e-6, size=P[..., :4].shape).astype(np.float32)
    for e in rec["top10"][:6]:
        fam_name, rest = e["name"].split("[")
        inst = int(rest.split("]")[0])
        k_plan = [i for i, f in enumerate(fams) if f.name == fam_name][inst]
        alphas = {p: float(v.numpy()[e["window"]]) if np.ndim(v.numpy()) else float(v.numpy())
                  for p, v in flat[k_plan][1].items()}
        info = {"alphas": alphas}
        for tag, X in (("clean", Xn), ("noisy", P)):
            c = tf.constant(X[e["window"]:e["window"] + 1, :, ci])
            if fam_name == "rsi":
                diffs = c[:, 1:] - c[:, :-1]
                z = tf.zeros((1, 1))
                g = tf.concat([z, tf.where(diffs > 0, diffs, tf.zeros_like(diffs))], axis=1)
                lo = tf.concat([z, tf.where(diffs < 0, -diffs, tf.zeros_like(diffs))], axis=1)
                G = mh.ewma_sequence(g, alphas["period"]).numpy()[0]
                L = mh.ewma_sequence(lo, alphas["period"]).numpy()[0]
                t = e["bar"]
                info[tag] = {"G_t": float(G[t]), "L_t": float(L[t]), "rsi_t": float(100 * G[t] / (G[t] + L[t] + 1e-8))}
            elif fam_name == "cci":
                x = X[e["window"]:e["window"] + 1]
                tp = tf.constant((x[..., series.index("high")] + x[..., series.index("low")] + x[..., ci]) / 3.0)
                m = mh.ewma_sequence(tp, alphas["period"])
                md = mh.ewma_sequence(tf.abs(tp - m), alphas["period"]).numpy()[0]
                t = e["bar"]
                num = (tp - m).numpy()[0]
                info[tag] = {"tp_minus_mean_t": float(num[t]), "mean_abs_dev_t": float(md[t]),
                             "cci_t": float(num[t] / (0.015 * md[t] + 1e-8)),
                             "tp_bars_0_to_t": [float(v) for v in tp.numpy()[0, :t + 1][:12]]}
        internals[e["name"]] = info
    out["internals_eps_1e-6"] = internals
    print(json.dumps(internals, indent=1), flush=True)
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:3]))
