"""Hypothesis check (CPU): does a simple direction / variance baseline gain from more (or more recent) training
data than the network's training block? Same OOS blocks as the stored cells.

Usage: python more_data.py <out_json> <cell_dir> [...]   (one cell per distinct fold is enough)
Variants (all end >= 80 bars before the first OOS anchor; every fitted bar is before the OOS block):
  train      : the cell's training block (as the network)
  pre_all    : train + val + cal blocks (everything the cell saw before OOS)
  last30d / last90d / last365d : the 30/90/365 days ending 80 bars before the OOS block
Models: lr13 (StandardScaler + logistic C=1), hgb13 (HistGradientBoosting, small, early-stopped on the last
10% of its own training span), har (Poisson log-link on log RV5/15/59 + log range60).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import recompute as R  # noqa: E402

from neural_trade.experiments.scorer import load_block  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression, PoissonRegressor  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

DAY = 1440


def run(cdir):
    cdir = Path(cdir)
    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    D = R.load_data(meta["dataset"]["path"])
    close, F13, HR = D["close"], D["feat"]["lr13"], D["feat"]["har"]
    fo, _, xo = load_block(cdir / "predictions_oos.npz")
    a_oos = np.asarray(xo["anchor_bar"], int)
    off = int(a_oos[0] - xo["sequence_index"][0])
    b = meta["blocks"]
    hs = [int(h) for h in fo.horizon_steps]
    last_ok = a_oos[0] - 80          # last anchor allowed (its 20-bar target ends 60 bars before OOS)
    spans = {"train": off + np.arange(b["train"]["start"], b["train"]["stop"]),
             "pre_all": off + np.arange(b["train"]["start"], b["cal"]["stop"])}
    for d in (30, 90, 365):
        lo = max(300, last_ok - d * DAY)
        spans[f"last{d}d"] = np.arange(lo, last_ok)
    rng = np.random.default_rng(7)
    boots = [R.block_boot_idx(len(fo), rng) for _ in range(200)]
    out = {"cell": cdir.name, "fold": b.get("fold"), "oos": [b["test"]["first_timestamp"], b["test"]["last_timestamp"]],
           "spans": {k: [str(D["ts"][v[0]]), str(D["ts"][v[-1]]), int(len(v))] for k, v in spans.items()}, "h": {}}
    for i, h in enumerate(fo.horizons):
        y = fo.y[:, i]
        lab, msk = R.labels(y, fo.last_close, 5.0)
        t = lab[msk]
        y2 = y ** 2
        res = {"n_masked": int(msk.sum()), "n_eff_masked": int(msk.sum()) // hs[i],
               "auc_net_cal": R.auc(t, np.asarray(fo.prob(h))[msk])}
        preds = {}
        for name, a in spans.items():
            ok = np.all(np.isfinite(F13[a]), 1) & np.all(np.isfinite(HR[a]), 1)
            a = a[ok]
            ytr = close[a + hs[i]] - close[a]
            lt, mt = R.labels(ytr, close[a], 5.0)
            sc = StandardScaler().fit(F13[a])
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(F13[a])[mt], lt[mt])
            p = lr.predict_proba(sc.transform(F13[a_oos]))[:, 1]
            preds[f"lr13_{name}"] = p
            res[f"auc_lr13_{name}"] = R.auc(t, p[msk])
            res[f"brier_lr13_{name}"] = float(np.mean((t - p[msk]) ** 2))
            if name in ("pre_all", "last90d", "last365d"):
                g = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                   min_samples_leaf=200, l2_regularization=1.0,
                                                   early_stopping=True, validation_fraction=0.1, random_state=0)
                g.fit(F13[a][mt], lt[mt])
                pg = g.predict_proba(F13[a_oos])[:, 1]
                preds[f"hgb13_{name}"] = pg
                res[f"auc_hgb13_{name}"] = R.auc(t, pg[msk])
                res[f"brier_hgb13_{name}"] = float(np.mean((t - pg[msk]) ** 2))
            hsc = StandardScaler().fit(HR[a])
            pr = PoissonRegressor(alpha=0.0, max_iter=1000).fit(hsc.transform(HR[a]), (ytr / close[a] * 1e4) ** 2)
            var = pr.predict(hsc.transform(HR[a_oos])) * (fo.last_close / 1e4) ** 2
            res[f"sp_har_{name}"] = R.sp(var, y2)
            res[f"crps_har_{name}"] = float(R.gcrps(y, 0.0, np.sqrt(var)).mean())
        res["sp_net"] = R.sp(fo.sigma(h) ** 2, y2)
        res["crps_net"] = float(R.gcrps(y, np.asarray(fo.delta[h]), fo.sigma(h)).mean())
        # bootstrap SE of AUC differences vs lr13_train
        se = {}
        for k, p in preds.items():
            if k == "lr13_train":
                continue
            d = []
            for idx in boots:
                mm = msk[idx]
                tt = lab[idx][mm]
                d.append(R.auc(tt, p[idx][mm]) - R.auc(tt, preds["lr13_train"][idx][mm]))
            se[f"{k}-lr13_train"] = float(np.nanstd(d))
        res["boot_se"] = se
        out["h"][h] = res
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
