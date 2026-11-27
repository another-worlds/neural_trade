"""Does the network add information to the simple baselines? (CPU, stored predictions)

Per cell: lr13 (fit on the cell's training block) predicted on cal and OOS; network raw P(up) on cal and OOS.
 - cal-block AUC of network and lr13 (skill decay from cal to OOS)
 - stack fitted on the CAL block only: logistic on [logit p_net, logit p_lr13]; OOS AUC vs lr13 alone
 - variance: Poisson stack on cal of [log var_net, log var_har] -> OOS Spearman and CRPS vs HAR alone
 - calibration in the large: mean p_cal vs OOS up-rate; std of p_cal
Usage: python stack.py <out_json> <cell_dir> ...
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import recompute as R  # noqa: E402

from neural_trade.experiments.scorer import load_block  # noqa: E402
from sklearn.linear_model import LogisticRegression, PoissonRegressor  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def run(cdir):
    cdir = Path(cdir)
    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    b = meta["blocks"]
    D = R.load_data(meta["dataset"]["path"])
    close, F13, HR = D["close"], D["feat"]["lr13"], D["feat"]["har"]
    fo, _, xo = load_block(cdir / "predictions_oos.npz")
    fc, _, xc = load_block(cdir / "predictions_cal.npz")
    a_o, a_c = np.asarray(xo["anchor_bar"], int), np.asarray(xc["anchor_bar"], int)
    off = int(a_o[0] - xo["sequence_index"][0])
    a_t = off + np.arange(b["train"]["start"], b["train"]["stop"])
    hs = [int(h) for h in fo.horizon_steps]
    eng = meta.get("engine", {})
    out = {"cell": cdir.name, "variant": eng.get("variant"), "fold": b.get("fold"), "seed": meta.get("seed"), "h": {}}
    rng = np.random.default_rng(3)
    boots = [R.block_boot_idx(len(fo), rng) for _ in range(200)]
    for i, h in enumerate(fo.horizons):
        ytr = close[a_t + hs[i]] - close[a_t]
        lt, mt = R.labels(ytr, close[a_t], 5.0)
        sc = StandardScaler().fit(F13[a_t])
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(F13[a_t])[mt], lt[mt])
        q_c = lr.predict_proba(sc.transform(F13[a_c]))[:, 1]
        q_o = lr.predict_proba(sc.transform(F13[a_o]))[:, 1]
        lc_, mc = R.labels(fc.y[:, i], fc.last_close, 5.0)
        lo_, mo = R.labels(fo.y[:, i], fo.last_close, 5.0)
        pn_c, pn_o = np.asarray(fc.direction_prob[h], float), np.asarray(fo.direction_prob[h], float)
        pcal_o = np.asarray(fo.prob(h), float)
        r = {"auc_net_calblock": R.auc(lc_[mc], pn_c[mc]), "auc_lr13_calblock": R.auc(lc_[mc], q_c[mc]),
             "auc_net_oos": R.auc(lo_[mo], pn_o[mo]), "auc_lr13_oos": R.auc(lo_[mo], q_o[mo]),
             "mean_pcal_oos": float(pcal_o[mo].mean()), "std_pcal_oos": float(pcal_o[mo].std()),
             "std_praw_oos": float(pn_o[mo].std()), "std_lr13_oos": float(q_o[mo].std()),
             "uprate_oos": float(lo_[mo].mean())}
        Zc = np.stack([logit(pn_c), logit(q_c)], 1)
        Zo = np.stack([logit(pn_o), logit(q_o)], 1)
        st = LogisticRegression(C=1.0, max_iter=1000).fit(Zc[mc], lc_[mc])
        s_o = st.predict_proba(Zo)[:, 1]
        r["stack_coef_net_lr13"] = [float(x) for x in st.coef_[0]]
        r["auc_stack_oos"] = R.auc(lo_[mo], s_o[mo])
        r["brier_stack_oos"] = float(np.mean((lo_[mo] - s_o[mo]) ** 2))
        r["brier_lr13_oos"] = float(np.mean((lo_[mo] - q_o[mo]) ** 2))
        d = []
        for idx in boots:
            mm = mo[idx]
            tt = lo_[idx][mm]
            d.append(R.auc(tt, s_o[idx][mm]) - R.auc(tt, q_o[idx][mm]))
        r["se_auc_stack-lr13"] = float(np.nanstd(d))
        # variance stack
        ytr_b2 = (ytr / close[a_t] * 1e4) ** 2
        hsc = StandardScaler().fit(HR[a_t])
        pr = PoissonRegressor(alpha=0.0, max_iter=1000).fit(hsc.transform(HR[a_t]), ytr_b2)
        vh_c = pr.predict(hsc.transform(HR[a_c]))           # bps^2
        vh_o = pr.predict(hsc.transform(HR[a_o]))
        vn_c = fc.sigma(h) ** 2 / (fc.last_close / 1e4) ** 2
        vn_o = fo.sigma(h) ** 2 / (fo.last_close / 1e4) ** 2
        yc_b2 = (fc.y[:, i] / fc.last_close * 1e4) ** 2
        Vc = np.stack([np.log(vn_c), np.log(vh_c)], 1)
        Vo = np.stack([np.log(vn_o), np.log(vh_o)], 1)
        vs = PoissonRegressor(alpha=0.0, max_iter=1000).fit(Vc, yc_b2)
        vst_o = vs.predict(Vo)
        # HAR recalibrated on cal only (same info, scale refit) for a fair comparison
        vh1 = PoissonRegressor(alpha=0.0, max_iter=1000).fit(Vc[:, 1:], yc_b2).predict(Vo[:, 1:])
        y = fo.y[:, i]
        y2 = y ** 2
        sc_o = (fo.last_close / 1e4)
        r["var_stack_coef_net_har"] = [float(x) for x in vs.coef_]
        r["sp_net"] = R.sp(vn_o, y2)
        r["sp_har"] = R.sp(vh_o, y2)
        r["sp_stack"] = R.sp(vst_o, y2)
        r["crps_net"] = float(R.gcrps(y, np.asarray(fo.delta[h]), fo.sigma(h)).mean())
        r["crps_har_calrefit"] = float(R.gcrps(y, 0.0, np.sqrt(vh1) * sc_o).mean())
        r["crps_stack"] = float(R.gcrps(y, 0.0, np.sqrt(vst_o) * sc_o).mean())
        # network sigma rescaled on cal (one scalar) - is the head's only problem its scale?
        k = float(np.mean(yc_b2) / np.mean(vn_c))
        kq = float(np.mean(yc_b2 / vn_c))
        r["net_var_scale_cal_mean_ratio"] = k
        r["net_var_scale_cal_mean_y2_over_v"] = kq
        r["crps_net_rescaled"] = float(R.gcrps(y, 0.0, np.sqrt(vn_o * kq) * sc_o).mean())
        r["cov90_net_rescaled"] = float(np.mean(np.abs(y) <= 1.6449 * np.sqrt(vn_o * kq) * sc_o))
        out["h"][h] = r
    return out


def main():
    outp = Path(sys.argv[1])
    rows = []
    for c in sys.argv[2:]:
        t0 = time.time()
        try:
            rows.append(run(c))
        except Exception as e:
            import traceback
            rows.append({"cell": Path(c).name, "error": repr(e), "tb": traceback.format_exc()})
        print(f"{Path(c).name}: {time.time() - t0:.1f}s", flush=True)
        outp.write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
