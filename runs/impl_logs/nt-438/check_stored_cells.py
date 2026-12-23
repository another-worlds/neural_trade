"""NT-438 criteria 2 and 3 on the stored cells: the branch's ``scale`` and ``har`` against har_anchor_s1's encompass.json.

Run from the worktree (TensorFlow is never imported; the script checks that at the end):

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-438/check_stored_cells.py \
        <checkout with the stored cells> <binance csv> <encompass.json> <out.json>

The cells are the ones encompass.py read: the ``hygiene`` cells of funnel_night_v1 (set A: folds -10..-2 at seed 0 in
``runs/scenarios/funnel_night_v1_screen``; set B': 5 folds x 3 seeds in ``runs/scenarios/funnel_night_v1_confirm``),
read only. Per cell, every forecaster is fitted on the calibration block only and scored on the out-of-sample block:

  net        the network's variance as stored (VARIANCE_CALIBRATION 'none')
  scale      the branch's CalibrationPipeline(variance_calibration='scale'): k_h by CRPS around the SERVED delta
  har        the branch's CalibrationPipeline(variance_calibration='har', conformal_scale='har'): calibration.har
  enc_net_k  encompass.py's net_k, recomputed here with its own code: k by CRPS at mean 0
  enc_har    encompass.py's har, recomputed here with its own code (its context, design, OLS and fit_k)

CRPSS is 1 - CRPS / CRPS(const), const = the Gaussian with the training block's mean and standard deviation of the
price change (the report's const_var, encompass.py's c0). Two ways of scoring:

  mean0   every forecaster's Gaussian centred at 0 (encompass.py's way; the report's way for its har row)
  served  centred at the served delta (the report's way for the network's own row, which VARIANCE_CALIBRATION feeds)

Per study and horizon the cells of a fold are averaged first, then the paired fold differences get a t interval, as in
encompass.py. Checks printed and stored in <out.json>:

  1. the alignment: the CSV's close at each stored decision bar equals the stored last close, and the stored target
     equals close[a + h] - close[a];
  2. the recomputation: the network's 'served' CRPSS equals the stored eval_report_dev.json's (the report's) model
     CRPSS, and the encompass columns reproduce encompass.json;
  3. criterion 3: the branch's har sigma equals encompass.py's har sigma on the same bars;
  4. criterion 2: the branch's scale gain against encompass.json's net_k - net (within 0.0005, or the difference
     explained by the mean the CRPS is taken around);
  5. the conformal intervals with CONFORMAL_SCALE 'har' against the stored 'realized_vol' ones: out-of-sample coverage
     and width (a finding, not a criterion: the HAR scale is fitted on the calibration block, so split conformal's
     guarantee is only approximate).
"""
import glob
import json
import logging
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from scipy.stats import t as student

from neural_trade.calibration.har import at_scale_bound, har_context
from neural_trade.calibration.pipeline import CalibrationPipeline
from neural_trade.metrics.numpy_metrics import gaussian_crps

STUDIES = ("funnel_night_v1_screen", "funnel_night_v1_confirm")
TOL = 0.0005                     # criterion 2's tolerance on the mean h1 CRPSS gain

# ---------------------------------------------------------------- encompass.py's own code, verbatim (the reference)
RVW = (15, 60, 240, 1440)
EPS = 1e-12


def enc_crps(y, s):
    s = np.maximum(s, 1e-12)
    z = y / s
    return s * (z * (2 * ndtr(z) - 1) + 2 * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))


def enc_crps_mu(y, mu, s):
    return enc_crps(y - mu, s)


def enc_fit_k(y, s0):
    f = lambda lk: float(np.mean(enc_crps(y, math.exp(lk) * s0)))  # noqa: E731
    return math.exp(minimize_scalar(f, bounds=(-4, 4), method="bounded", options={"xatol": 1e-6}).x)


def enc_context(close, hour, a, steps):
    r = np.zeros(len(close))
    r[1:] = np.diff(np.log(close))
    S = np.concatenate([[0.0], np.cumsum(r ** 2)])
    out = {f"rv{W}": (S[a + 1] - S[np.maximum(a + 1 - W, 0)]) / np.maximum(np.minimum(W, a), 1) for W in RVW}
    for h in steps:
        out[f"frv{h}"] = S[np.minimum(a + h, len(close) - 1) + 1] - S[a + 1]
    out["hour"] = hour[a]
    return out


def enc_design(ctx):
    X = np.stack([np.log(ctx[f"rv{W}"] + EPS) for W in RVW], axis=1)
    H = np.stack([(ctx["hour"] == k).astype(float) for k in range(1, 24)], axis=1)
    return np.column_stack([np.ones(len(X)), X, H])


def enc_ols(X, z):
    return np.linalg.lstsq(X, z, rcond=None)[0]


# ---------------------------------------------------------------- helpers
def preds_dict(z, keys):
    """The raw-head predictions dict a pipeline fits and applies (the stored raw delta, raw P(up), head variance)."""
    return {"delta": {h: np.asarray(z[f"delta_raw__{h}"], float) for h in keys},
            "direction_prob": {h: np.asarray(z[f"direction_prob__{h}"], float) for h in keys},
            "variance": {h: np.asarray(z[f"variance_scaled__{h}"], float) for h in keys}}


def crpss(y, mu, s, c0):
    return 1.0 - float(np.mean(gaussian_crps(y, mu, s))) / c0


def paired(q, a, b):
    x = (q[a] - q[b]).to_numpy()
    hw = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return dict(mean=float(x.mean()), lo=float(x.mean() - hw), hi=float(x.mean() + hw), pos=int((x > 0).sum()),
                n=len(x), per_fold={int(f): float(v) for f, v in zip(q.index, x)})


def git_head():
    here = Path(__file__).resolve().parent
    try:
        head = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--", "src"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return head, bool(dirty)
    except Exception as exc:  # pragma: no cover - informational only
        return f"unknown ({exc})", None


def main(root, csv, encompass_json, out):
    logging.getLogger("neural_trade").setLevel(logging.ERROR)   # the fits' progress lines; bounds are checked below
    head, dirty = git_head()
    print(f"worktree HEAD {head}; src/ modified against it: {dirty}")
    df = pd.read_csv(csv)
    df["timestamp"] = pd.to_datetime(df["timestamp"])          # parsed once; har_context reads the hour from it
    close = df["close"].to_numpy(float)
    hour = df["timestamp"].dt.hour.to_numpy()
    enc = json.loads(Path(encompass_json).read_text(encoding="utf-8"))["paired"]
    rows, cells, align = [], [], dict(max_rel_close=0.0, max_abs_y=0.0, max_rel_y=0.0)
    sigma_eq = dict(max_rel=0.0, n_exact=0, n=0, max_rel_k=0.0)
    report_eq = dict(max_abs_crpss=0.0, max_rel_c0=0.0, n=0)
    beta_eq = dict(max_abs=0.0)
    bounds = dict(scale=0, har=0, n=0)
    for study in STUDIES:
        for d in sorted(glob.glob(str(Path(root) / "runs/scenarios" / study / "*-hygiene__*"))):
            d = Path(d)
            tag = d.name.split("hygiene__")[1]
            fold, seed = int(tag.split("__")[0][1:]), int(tag.split("__s")[1].split("-")[0])
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            blocks = meta["blocks"]
            cal, oos = np.load(d / "predictions_cal.npz"), np.load(d / "predictions_oos.npz")
            scale = float(cal["pred_scale"])
            steps = [int(x) for x in cal["horizon_steps"]]
            keys = [f"h{i}" for i in range(len(steps))]
            a_c, a_o = (np.asarray(z["extra__anchor_bar"], dtype=np.int64) for z in (cal, oos))
            lc_c, lc_o = (np.asarray(z["last_close"], float) for z in (cal, oos))
            y_c, y_o = (np.asarray(z["y"], float) for z in (cal, oos))
            # 1. alignment of the stored bars with the CSV rows
            for a, lc, y in ((a_c, lc_c, y_c), (a_o, lc_o, y_o)):
                align["max_rel_close"] = max(align["max_rel_close"], float(np.max(np.abs(close[a] - lc) / lc)))
                for i, st in enumerate(steps):
                    dy = np.abs(y[:, i] - (close[a + st] - close[a]))
                    align["max_abs_y"] = max(align["max_abs_y"], float(dy.max()))
                    align["max_rel_y"] = max(align["max_rel_y"], float(np.max(dy / lc)))
            pc, po = preds_dict(cal, keys), preds_dict(oos, keys)
            # the branch: VARIANCE_CALIBRATION 'scale' and 'har' (the latter with CONFORMAL_SCALE 'har')
            p_scale = CalibrationPipeline("none", shrink_delta=True, variance_calibration="scale").fit_from_arrays(
                pc, y_c, lc_c, pred_scale=scale, horizon_steps=steps)
            ctx_c = har_context(df, a_c, steps)
            ctx_o = har_context(df, a_o)
            p_har = CalibrationPipeline("har", shrink_delta=True, variance_calibration="har").fit_from_arrays(
                pc, y_c, lc_c, pred_scale=scale, horizon_steps=steps, har_context=ctx_c)
            v_scale = p_scale.served_variance(po)
            served_har = p_har.apply(po, har_context=ctx_o, last_close=lc_o)
            # encompass.py's own har, on the same bars
            e_ctx_c, e_ctx_o = enc_context(close, hour, a_c, steps), enc_context(close, hour, a_o, steps)
            Xc, Xo = enc_design(e_ctx_c), enc_design(e_ctx_o)
            a0 = blocks["train"]["start"] + 59
            tr = np.arange(a0, a0 + blocks["train"]["n"])
            rep = json.loads((d / "eval_report_dev.json").read_text(encoding="utf-8"))
            cell = dict(study=study[-7:].strip("_"), fold=fold, seed=seed, cell=d.name,
                        k_scale={h: p_scale.variance_scale[h] for h in keys}, k_har=dict(p_har.har.k),
                        delta_scale={h: p_scale.delta_scale[h] for h in keys})
            for i, (h, st) in enumerate(zip(keys, steps)):
                yc, yo = y_c[:, i], y_o[:, i]
                # the served delta: the branch's beta x the stored raw delta; it must be the stored served delta
                beta_stored = float(np.asarray(oos[f"delta_scale__{h}"]).reshape(-1)[0])
                beta_eq["max_abs"] = max(beta_eq["max_abs"], abs(beta_stored - p_scale.delta_scale[h]))
                mu = p_scale.delta_scale[h] * po["delta"][h]
                ytr = close[tr + st] - close[tr]
                c0 = float(np.mean(enc_crps_mu(yo, ytr.mean(), np.full(len(yo), ytr.std()))))
                s_net = np.sqrt(np.maximum(po["variance"][h], 0.0)) * scale
                s_scale = np.sqrt(v_scale[h]) * scale
                s_har = np.sqrt(served_har["variance"][h]) * scale
                # encompass.py's columns, with its own expressions
                nc_i = np.log(cal[f"variance_scaled__{h}"])
                no_i = np.log(oos[f"variance_scaled__{h}"])
                e_s_net_c, e_s_net_o = np.exp(nc_i / 2) * scale, np.exp(no_i / 2) * scale
                e_net_k = enc_fit_k(yc, e_s_net_c) * e_s_net_o
                b = enc_ols(Xc, np.log(e_ctx_c[f"frv{st}"] + EPS))
                e_k = enc_fit_k(yc, np.sqrt(np.exp(Xc @ b)) * lc_c)
                e_har = e_k * np.sqrt(np.exp(Xo @ b)) * lc_o
                # 3. the branch's har sigma against encompass.py's
                rel = np.abs(s_har - e_har) / e_har
                sigma_eq["max_rel"] = max(sigma_eq["max_rel"], float(rel.max()))
                sigma_eq["n_exact"] += int(np.sum(s_har == e_har))
                sigma_eq["n"] += len(s_har)
                sigma_eq["max_rel_k"] = max(sigma_eq["max_rel_k"], abs(p_har.har.k[h] - e_k) / e_k)
                rec = dict(study=cell["study"], fold=fold, seed=seed, h=i, c0=c0)
                for name, s in (("net", s_net), ("scale", s_scale), ("har", s_har)):
                    rec[f"{name}_mean0"] = crpss(yo, 0.0, s, c0)
                    rec[f"{name}_served"] = crpss(yo, mu, s, c0)
                rec["enc_net"] = 1.0 - float(np.mean(enc_crps(yo, e_s_net_o))) / c0
                rec["enc_net_k"] = 1.0 - float(np.mean(enc_crps(yo, e_net_k))) / c0
                rec["enc_har"] = 1.0 - float(np.mean(enc_crps(yo, e_har))) / c0
                # 2. the network's served CRPSS against the stored report's
                rv = rep["model"]["horizons"][h]["variance"]
                c0_rep = rep["baselines"]["const_var"]["horizons"][h]["variance"]["crps"]
                report_eq["max_abs_crpss"] = max(report_eq["max_abs_crpss"], abs(rec["net_served"] - rv["crpss"]))
                report_eq["max_rel_c0"] = max(report_eq["max_rel_c0"], abs(c0 - c0_rep) / c0_rep)
                report_eq["n"] += 1
                # 5. the intervals: CONFORMAL_SCALE 'har' (the branch) against the stored 'realized_vol' ones
                lo_rv, hi_rv = (np.asarray(oos[f"interval_{s}__{h}"], float) for s in ("lo", "hi"))
                lo_h, hi_h = served_har["intervals"][h]
                rec["cov_rv"] = float(np.mean((yo >= lo_rv) & (yo <= hi_rv)))
                rec["width_rv"] = float(np.mean(hi_rv - lo_rv))
                rec["cov_har"] = float(np.mean((yo >= lo_h) & (yo <= hi_h)))
                rec["width_har"] = float(np.mean(hi_h - lo_h))
                rows.append(rec)
            for h in keys:
                bounds["scale"] += int(at_scale_bound(p_scale.variance_scale[h]))
                bounds["har"] += int(at_scale_bound(p_har.har.k[h]))
                bounds["n"] += 1
            cells.append(cell)
            print(f"  {study} f{fold} s{seed}: beta h1 {p_scale.delta_scale['h1']:.4f}, k_scale h1 "
                  f"{p_scale.variance_scale['h1']:.4f}, k_har h1 {p_har.har.k['h1']:.4f}")
    tab = pd.DataFrame(rows)
    res, summary = {}, {}
    print("\n1. alignment of the stored bars with the CSV: max |close[a] - last_close| / last_close "
          f"{align['max_rel_close']:.3g}; max |y - (close[a+h] - close[a])| {align['max_abs_y']:.3g} "
          f"(relative {align['max_rel_y']:.3g})")
    print(f"   the branch's delta shrinkage beta against the stored one: max |diff| {beta_eq['max_abs']:.3g}")
    print(f"   CRPS scales at a bound of their search: scale {bounds['scale']}, har {bounds['har']} of {bounds['n']}")
    print(f"2. the network's 'served' CRPSS against the stored eval_report_dev.json ({report_eq['n']} cell-horizons): "
          f"max |diff| {report_eq['max_abs_crpss']:.3g}; c0 max relative diff {report_eq['max_rel_c0']:.3g}")
    print(f"3. the branch's har sigma against encompass.py's ({sigma_eq['n']} bar-horizons): max relative diff "
          f"{sigma_eq['max_rel']:.3g}, bit-equal {sigma_eq['n_exact']}; k max relative diff {sigma_eq['max_rel_k']:.3g}")
    pairs = (("enc_net_k", "enc_net"), ("enc_har", "enc_net"), ("enc_har", "enc_net_k"),
             ("scale_mean0", "net_mean0"), ("scale_served", "net_served"), ("har_mean0", "net_mean0"),
             ("har_served", "net_served"), ("har_mean0", "scale_mean0"), ("har_served", "scale_served"),
             ("enc_net", "net_mean0"))
    for study, g in tab.groupby("study"):
        for i in sorted(g.h.unique()):
            q = g[g.h == i].groupby("fold").mean(numeric_only=True)
            cols = ["net_mean0", "net_served", "scale_mean0", "scale_served", "har_mean0", "har_served", "enc_net",
                    "enc_net_k", "enc_har"]
            print(f"\n{study} h{i}: {len(q)} folds; mean CRPSS: " + "  ".join(f"{c} {q[c].mean():.6f}" for c in cols))
            print(f"    coverage90 OOS: realized_vol {q['cov_rv'].mean():.4f} (width {q['width_rv'].mean():.2f}), "
                  f"har {q['cov_har'].mean():.4f} (width {q['width_har'].mean():.2f})")
            summary[f"{study}_h{i}"] = {c: float(q[c].mean()) for c in cols + ["cov_rv", "width_rv", "cov_har",
                                                                               "width_har"]}
            for a, b in pairs:
                r = paired(q, a, b)
                res[f"{study}_h{i}_{a}-{b}"] = r
                print(f"    {a:13s} - {b:12s} {r['mean']:+.6f} [{r['lo']:+.6f}, {r['hi']:+.6f}]  folds > 0: "
                      f"{r['pos']}/{r['n']}")
    # 4. criteria 2 and 3 against encompass.json (h1, both sets)
    checks = {}
    print("\nAgainst encompass.json (h1):")
    for study in ("screen", "confirm"):
        e = {k: enc[f"{study}_h1_{k}"]["mean"] for k in ("net_k-net", "har-net", "har-net_k")}
        ours = {
            "reproduced net_k-net (encompass's code)": (res[f"{study}_h1_enc_net_k-enc_net"]["mean"], e["net_k-net"]),
            "reproduced har-net (encompass's code)": (res[f"{study}_h1_enc_har-enc_net"]["mean"], e["har-net"]),
            "branch scale - net, mean 0": (res[f"{study}_h1_scale_mean0-net_mean0"]["mean"], e["net_k-net"]),
            "branch scale - net, around the served delta": (res[f"{study}_h1_scale_served-net_served"]["mean"],
                                                            e["net_k-net"]),
            "branch har - net, mean 0": (res[f"{study}_h1_har_mean0-net_mean0"]["mean"], e["har-net"]),
            "branch har - net, around the served delta": (res[f"{study}_h1_har_served-net_served"]["mean"],
                                                          e["har-net"]),
            "branch har - branch scale, mean 0": (res[f"{study}_h1_har_mean0-scale_mean0"]["mean"], e["har-net_k"]),
        }
        checks[study] = {}
        for name, (mine, target) in ours.items():
            diff = mine - target
            ok = abs(diff) <= TOL
            checks[study][name] = dict(ours=mine, encompass=target, diff=diff, within_tol=ok)
            print(f"  {study:7s} {name:46s} {mine:+.6f} vs {target:+.6f}: diff {diff:+.2e} "
                  f"{'within' if ok else 'OUTSIDE'} {TOL}")
    tf_loaded = "tensorflow" in sys.modules
    print(f"\nTensorFlow imported: {tf_loaded}")
    Path(out).write_text(json.dumps(dict(head=head, src_dirty=dirty, alignment=align, beta=beta_eq, scale_bounds=bounds,
                                         report_recomputation=report_eq, har_sigma=sigma_eq, checks=checks,
                                         summary=summary, paired=res, cells=cells, rows=rows,
                                         tensorflow_imported=tf_loaded), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:5])
