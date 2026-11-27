"""Same check on the stored loss_prune_v1 control cells (also calibrated by the pre-NT-124 gradient-descent fit)."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calib_check import brier, deadband, fit_platt, fit_T_bounded, fit_T_gd, labels, logit, sig  # noqa: E402

ROOT = "D:/Разобрать/nt/neural_trade/runs/scenarios/loss_prune_v1"
cells = {}
for d in sorted(glob.glob(os.path.join(ROOT, "*control__f-*__s0"))):
    rp = os.path.join(d, "result.json")
    if not (os.path.exists(rp) and os.path.exists(os.path.join(d, "predictions_oos.npz"))):
        continue
    res = json.load(open(rp, encoding="utf-8"))
    if res.get("status") == "done":
        cells[res["cell_key"]] = d
out = {h: {"stored": [], "tb": [], "platt": [], "tgd": []} for h in ["h0", "h1", "h2"]}
for key, d in sorted(cells.items()):
    oos, cal = np.load(os.path.join(d, "predictions_oos.npz")), np.load(os.path.join(d, "predictions_cal.npz"))
    db = deadband(d)
    for i, h in enumerate(["h0", "h1", "h2"]):
        yc, mc = labels(cal["y"][:, i], cal["last_close"], db)
        yo, mo = labels(oos["y"][:, i], oos["last_close"], db)
        zc, zo = logit(cal[f"direction_prob__{h}"][mc]), logit(oos[f"direction_prob__{h}"][mo])
        Tb, Tg = fit_T_bounded(zc, yc[mc]), fit_T_gd(zc, yc[mc])
        a, b = fit_platt(zc, yc[mc])
        out[h]["stored"].append(brier(oos[f"direction_prob_calibrated__{h}"][mo], yo[mo]))
        out[h]["tgd"].append(brier(sig(zo / Tg), yo[mo]))
        out[h]["tb"].append(brier(sig(zo / Tb), yo[mo]))
        out[h]["platt"].append(brier(sig(a * zo + b), yo[mo]))
print("cells:", sorted(cells))
for h, v in out.items():
    print(h, {k: f"{np.mean(x):.4f} (min {np.min(x):.4f}, max {np.max(x):.4f})" for k, x in v.items()})
