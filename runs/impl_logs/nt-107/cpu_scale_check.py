"""NT-107 criterion 1 (CPU, indicative; the A/B decides): does WINDOW_NORMALIZER 'window_sigma' remove the dollar
scale shift that acc_recheck_v1 REPORT C1 found?

On the five capacity_v1 control judgement folds (-96..-92, the long file; the folds and blocks of C1 and of
cpu_recheck/verify-dollar-scale/), per fold:

1. Input scale shift. The std of the close channel over every window position but the last (always 0) on the TEST
   block over the TRAIN block, for today's input ``window_relative`` ((c - last close) / s, s the run's stored target
   scale) and for what the switch's network reads after its in-graph division by the window scale u (repo code:
   ``data.scaling.window_sigma_dollars``, floor 0.05; cross-checked against the graph's ``window_scale`` on fold -92).
   Also the switch's sigma feature on the test block, in training standard deviations (what it carries is the
   volatility in basis points, a real regime difference, not units).
2. Variance dispersion on the test block, E[r^2] / E[v] per horizon (1 = calibrated, above 1 = too narrow):
   * ``stored_head``: the stored control run's own variance head (r = y - its raw delta), C1's 2.2-4.2;
   * ``const_dollar``: one constant variance in dollars fitted on the training block (NLL-optimal: the mean squared
     training residual around the training mean): what a head that cannot see the scale does;
   * ``const_scale_free``: the switch's output structure with a constant head, v = c * u^2, c fitted on the training
     block (NLL-optimal: the mean of (y - mean)^2 / u^2): the starting point of a switch-on variance head that has
     learned nothing but its level. It is NOT a trained switch-on network.
   * ``oracle_matched``: acc_recheck's diagnostic oracle (the stored weights with each block rescaled to training
     magnitude by a hindsight factor), copied from cpu_recheck/verify-dollar-scale/s3_counterfactual_f*.json.
3. The floor: the quantiles of u (target-scaler units) per block and the windows below 0.05.

Nothing here makes a choice (D-020): the test blocks are read only as acc_recheck read them, for a diagnostic.
Usage: PYTHONPATH=<checkout>/src python cpu_scale_check.py OUT_DIR
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from neural_trade.data.scaling import window_sigma_dollars, window_sigma_feature

CSV = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
CELLS = sorted(glob.glob("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/*control__f-9*__s0"))
ORACLE = Path(__file__).resolve().parents[2] / "experiments" / "acc_recheck_v1" / "cpu_recheck" / "verify-dollar-scale"
L, H, FLOOR = 60, (10, 15, 20), 0.05
HB = float(np.mean(H))


def block_bars(pos, ts, b):
    a = int(pos[np.datetime64(b["first_timestamp"])])
    z = int(pos[np.datetime64(b["last_timestamp"])])
    d = np.arange(a, z + 1)
    assert len(d) == b["n"], (len(d), b["n"])
    dt = np.diff(ts[a - L + 1:z + 1 + max(H)]).astype("timedelta64[s]").astype(int)
    assert (dt == 60).all(), "a hole inside the block's windows or targets"
    return d


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent).stdout.strip()
    df = pd.read_csv(CSV, usecols=["timestamp", "close"])
    ts = pd.to_datetime(df["timestamp"]).values
    close = df["close"].to_numpy(np.float64)
    del df
    pos = pd.Series(np.arange(len(ts)), index=ts)
    lines = [head, f"# NT-107 CPU scale check (indicative; the A/B decides) on {len(CELLS)} capacity_v1 control folds"]
    rows = []
    for cell in CELLS:
        meta = json.load(open(os.path.join(cell, "meta.json"), encoding="utf-8"))
        B = meta["blocks"]
        z = np.load(os.path.join(cell, "predictions_oos.npz"))
        s, mu = float(z["pred_scale"]), float(z["pred_mean"])
        blk = {}
        for name in ("train", "test"):
            d = block_bars(pos, ts, B[name])
            W = sliding_window_view(close[d[0] - L + 1:d[-1] + 1], L)          # [N, L] closes ending at d
            y = np.stack([close[d + h] - close[d] for h in H], axis=1)        # dollar targets
            u_d, floored = window_sigma_dollars(W, HB, FLOOR * s)             # the window's own scale, dollars
            x = (W - W[:, -1:]) / s                                           # window_relative close channel
            blk[name] = dict(d=d, W=W, y=y, u=u_d, floored=floored, x=x, xs=x / (u_d / s)[:, None], lc=W[:, -1])
        tr, te = blk["train"], blk["test"]
        assert np.array_equal(z["extra__anchor_bar"], te["d"]) and np.allclose(z["y"], te["y"])
        r = {"fold": B["fold"], "cell": os.path.basename(cell), "target_scale": s, "target_mean": mu,
             "n_train": len(tr["d"]), "n_test": len(te["d"]),
             "k_h1_dollar_std": float(te["y"][:, 1].std() / tr["y"][:, 1].std())}
        std = lambda a: float(a[:, :-1].std())   # noqa: E731  (the last position is 0 by construction)
        r["input_std_ratio_window_relative"] = std(te["x"]) / std(tr["x"])
        r["input_std_ratio_window_sigma"] = std(te["xs"]) / std(tr["xs"])
        r["train_input_std_window_sigma_over_window_relative"] = std(tr["xs"]) / std(tr["x"])
        r["train_mean_u2"] = float(np.mean((tr["u"] / s) ** 2))
        f_tr = window_sigma_feature(tr["W"], tr["lc"], HB, FLOOR * s)
        f_te = window_sigma_feature(te["W"], te["lc"], HB, FLOOR * s)
        r["sigma_feature_test_mean_in_train_sd"] = float((f_te.mean() - f_tr.mean()) / f_tr.std())
        r["u_quantiles"] = {name: {q: float(np.quantile(blk[name]["u"] / s, p)) for q, p in
                                   (("p0.01", 1e-4), ("p0.1", 1e-3), ("p1", 1e-2), ("p50", 0.5), ("p99", 0.99))}
                            for name in ("train", "test")}
        r["n_floored"] = {name: int(blk[name]["floored"].sum()) for name in ("train", "test")}
        disp = {}
        for i, h in enumerate(("h0", "h1", "h2")):
            res_tr, res_te = tr["y"][:, i] - mu, te["y"][:, i] - mu
            v_head = z[f"variance_scaled__{h}"].astype(np.float64) * s ** 2
            r_head = te["y"][:, i] - z[f"delta_raw__{h}"].astype(np.float64)
            c_dollar = float(np.mean(res_tr ** 2))
            c_free = float(np.mean(res_tr ** 2 / tr["u"] ** 2))
            disp[h] = {"stored_head": float(np.mean(r_head ** 2) / np.mean(v_head)),
                       "const_dollar": float(np.mean(res_te ** 2) / c_dollar),
                       "const_scale_free": float(np.mean(res_te ** 2) / np.mean(c_free * te["u"] ** 2)),
                       "const_scale_free_train": float(np.mean(res_tr ** 2) / np.mean(c_free * tr["u"] ** 2)),
                       # mean(r^2 / v): the per-window calibration the NLL sees (1 in-sample for both constants)
                       "mean_z2_stored_head": float(np.mean(r_head ** 2 / v_head)),
                       "mean_z2_const_dollar": float(np.mean(res_te ** 2) / c_dollar),
                       "mean_z2_const_scale_free": float(np.mean(res_te ** 2 / (c_free * te["u"] ** 2)))}
        oracle = ORACLE / f"s3_counterfactual_f{B['fold']}.json"
        if oracle.exists():
            o = json.load(open(oracle, encoding="utf-8"))["test"]
            for h in ("h0", "h1", "h2"):
                disp[h]["oracle_matched (acc_recheck s3)"] = o[f"matched_{h}_Er2_Ev"]
                disp[h]["stored_head (acc_recheck s3)"] = o[f"orig_{h}_Er2_Ev"]
        r["Er2_over_Ev_test"] = disp
        if B["fold"] == -92:   # the graph's own scale on this fold's test windows equals the numpy twin
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
            import neural_trade  # noqa: F401
            import tensorflow as tf

            from neural_trade.models.gru_attention import window_scale
            u_graph = window_scale(tf.constant(te["x"].astype(np.float32)), HB, FLOOR).numpy()[:, 0]
            r["graph_vs_numpy_u_max_rel_diff"] = float(np.max(np.abs(u_graph / (te["u"] / s) - 1.0)))
        rows.append(r)
        lines.append(f"fold {r['fold']}: s ${s:.2f}, k(h1 dollar std test/train) {r['k_h1_dollar_std']:.2f}")
        lines.append(f"  input std test/train: window_relative {r['input_std_ratio_window_relative']:.3f}, "
                     f"window_sigma {r['input_std_ratio_window_sigma']:.3f}; sigma feature on test "
                     f"{r['sigma_feature_test_mean_in_train_sd']:+.2f} train sd")
        lines.append(f"  u (target units) train p0.01 {r['u_quantiles']['train']['p0.01']:.3f} p50 "
                     f"{r['u_quantiles']['train']['p50']:.3f} mean u^2 {r['train_mean_u2']:.2f}; test p0.01 "
                     f"{r['u_quantiles']['test']['p0.01']:.3f} p50 {r['u_quantiles']['test']['p50']:.3f}; windows "
                     f"below the floor {r['n_floored']}; train input std window_sigma / window_relative "
                     f"{r['train_input_std_window_sigma_over_window_relative']:.2f}")
        for h in ("h0", "h1", "h2"):
            e = disp[h]
            lines.append(f"  {h} test E[r^2]/E[v]: stored head {e['stored_head']:.2f}, const dollar "
                         f"{e['const_dollar']:.2f} (train 1), const scale-free {e['const_scale_free']:.2f} (train "
                         f"{e['const_scale_free_train']:.2f})"
                         + (f", acc_recheck oracle {e['oracle_matched (acc_recheck s3)']:.2f}"
                            if "oracle_matched (acc_recheck s3)" in e else "")
                         + f" | test mean z^2: stored head {e['mean_z2_stored_head']:.2f}, const dollar "
                           f"{e['mean_z2_const_dollar']:.2f}, const scale-free {e['mean_z2_const_scale_free']:.2f} "
                           f"(both constants 1 in-sample)")
        if "graph_vs_numpy_u_max_rel_diff" in r:
            lines.append(f"  graph window_scale vs numpy twin: max relative difference "
                         f"{r['graph_vs_numpy_u_max_rel_diff']:.2e}")
    # the reference file (the bundled 30-day Binance BTC/USDT 1-minute bars): u over every window, s the pooled
    # target std of the whole file (the reference runs fit s on a 7-day block: of the same order)
    ref_csv = Path(__file__).resolve().parents[3] / "binance_btcusdt_1min_ccxt.csv"
    ref = None
    if ref_csv.exists():
        c_ref = pd.read_csv(ref_csv)["close"].to_numpy(np.float64)
        d = np.arange(L - 1, len(c_ref) - max(H))
        y_ref = np.stack([c_ref[d + h] - c_ref[d] for h in H], axis=1)
        s_ref = float(y_ref.std())
        u_ref, fl_ref = window_sigma_dollars(sliding_window_view(c_ref, L)[:len(d)], HB, FLOOR * s_ref)
        ref = {"file": ref_csv.name, "n_windows": int(len(d)), "target_scale": s_ref,
               "u_quantiles": {q: float(np.quantile(u_ref / s_ref, p)) for q, p in
                               (("p0.01", 1e-4), ("p0.1", 1e-3), ("p1", 1e-2), ("p50", 0.5), ("p99", 0.99))},
               "mean_u2": float(np.mean((u_ref / s_ref) ** 2)), "n_floored": int(fl_ref.sum())}
        lines.append(f"reference file {ref['file']}: {ref['n_windows']} windows, s ${s_ref:.2f}, u quantiles "
                     f"{ {k: round(v, 3) for k, v in ref['u_quantiles'].items()} }, mean u^2 {ref['mean_u2']:.2f}, "
                     f"windows below the floor {ref['n_floored']}")
    geo = lambda key, h: float(np.exp(np.mean([np.log(r["Er2_over_Ev_test"][h][key]) for r in rows])))  # noqa: E731
    summary = {"head": head, "folds": [r["fold"] for r in rows],
               "input_std_ratio_window_relative": [round(r["input_std_ratio_window_relative"], 3) for r in rows],
               "input_std_ratio_window_sigma": [round(r["input_std_ratio_window_sigma"], 3) for r in rows],
               "Er2_over_Ev_geomean": {h: {k: geo(k, h) for k in ("stored_head", "const_dollar", "const_scale_free",
                                                                   "const_scale_free_train")}
                                       for h in ("h0", "h1", "h2")},
               "mean_z2_geomean": {h: {k: geo(k, h) for k in ("mean_z2_stored_head", "mean_z2_const_dollar",
                                                              "mean_z2_const_scale_free")}
                                   for h in ("h0", "h1", "h2")}}
    lines.append("summary: " + json.dumps(summary, indent=1))
    (out / "cpu_scale_check.json").write_text(json.dumps({"summary": summary, "folds": rows, "reference_file": ref},
                                                         indent=1), encoding="utf-8")
    (out / "cpu_scale_check.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
