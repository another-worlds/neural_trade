"""For every capacity_v1 cell and horizon: the raw head's AUC on the CAL block (where the temperature is fit) and
on the OOS block, the temperature-fit status, the Platt slope/intercept on cal with a likelihood-ratio test of the
slope (does the head rank the cal block once an intercept is allowed?), and the cal-vs-OOS up-rate. Also the
paired model-minus-logreg AUC difference over the 5 folds per arm and horizon."""
import glob
import json
import os

import numpy as np
import neural_trade  # noqa: F401
from scipy.stats import chi2, t as tdist
from sklearn.linear_model import LogisticRegression
from neural_trade.evaluation.frame import PredictionFrame
from neural_trade.metrics.direction_labels import direction_labels_np
from neural_trade.metrics.statistics import auc_score
from neural_trade.calibration.temperature_scaling import _fit_temperature_status

ROOT = "D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1"


def nll(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


rows = []
for p in sorted(glob.glob(os.path.join(ROOT, "*__f-*__s0"))):
    if not os.path.exists(os.path.join(p, "predictions_oos.npz")):
        continue
    rep = json.load(open(os.path.join(p, "eval_report_dev.json"), encoding="utf-8"))
    cal = PredictionFrame.load_npz(os.path.join(p, "predictions_cal.npz"))
    oos = PredictionFrame.load_npz(os.path.join(p, "predictions_oos.npz"))
    lc, lo = direction_labels_np(cal.y, cal.last_close, 5.0), direction_labels_np(oos.y, oos.last_close, 5.0)
    for i, h in enumerate(cal.horizons):
        lab, m = lc[h]
        pr = cal.prob(h, False)[m]
        z = np.log(np.clip(pr, 1e-7, 1 - 1e-7) / (1 - np.clip(pr, 1e-7, 1 - 1e-7)))
        T, st = _fit_temperature_status(pr, lab[m])
        y = lab[m]
        lr = LogisticRegression(C=1e8, max_iter=2000).fit(z[:, None], y)
        p1 = lr.predict_proba(z[:, None])[:, 1]
        p0 = np.full(len(y), y.mean())
        # LR statistic deflated by the overlap factor (steps): an approximate n_eff correction
        steps = (10, 15, 20)[i]
        lrstat = 2 * (nll(p0, y) - nll(p1, y)) / steps
        labo, mo = lo[h]
        rows.append({"cell": rep["meta"]["cell_key"], "h": h, "T": T, "status": st,
                     "auc_cal": auc_score(y, pr), "auc_oos": auc_score(labo[mo], oos.prob(h, False)[mo]),
                     "auc_logreg_oos": rep["baselines"]["logreg_lags"]["horizons"][h]["direction"]["auc"],
                     "platt_a": float(lr.coef_[0, 0]), "platt_b": float(lr.intercept_[0]),
                     "lr_p_slope_neff": float(chi2.sf(lrstat, 1)),
                     "up_cal": float(y.mean()), "up_oos": float(labo[mo].mean()),
                     "mean_raw_p_cal": float(pr.mean())})

json.dump(rows, open("tbound_probe.json", "w"), indent=1)
print("cells at a temperature bound:")
for r in rows:
    if r["status"] != "ok":
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
print("all cells: share at bound", np.mean([r["status"] != "ok" for r in rows]), "of", len(rows))
print("\npaired model - logreg_lags AUC over 5 folds (t with 4 df):")
for arm in ("control", "gru_small", "linear_indicators"):
    for h in ("h0", "h1", "h2"):
        d = np.array([r["auc_oos"] - r["auc_logreg_oos"] for r in rows if r["cell"].startswith(arm + "__") and r["h"] == h])
        se = d.std(ddof=1) / np.sqrt(len(d))
        tt = d.mean() / se
        print(f"{arm:18s} {h}: mean diff {d.mean():+.4f} se {se:.4f} t {tt:+.2f} p {2 * tdist.sf(abs(tt), len(d) - 1):.3f} n {len(d)}")
