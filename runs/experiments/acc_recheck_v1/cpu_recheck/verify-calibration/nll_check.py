"""Is the old gradient-descent T (commit 61014d0) at the NLL optimum on the cal block? Compare cal NLL at
T_gd and at the bounded-search T, and the old fit's last gradient step size."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calib_check import ROOT, deadband, fit_T_bounded, fit_T_gd, labels, logit, nll_z, sig  # noqa: E402

cells = {}
for d in sorted(glob.glob(os.path.join(ROOT, "*__s0"))):
    res = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
    if res.get("status") == "done":
        cells[res["cell_key"]] = d
for key in ["control__f-93__s0", "control__f-96__s0", "gru_small__f-95__s0", "linear_indicators__f-94__s0"]:
    d = cells[key]
    cal = np.load(os.path.join(d, "predictions_cal.npz"))
    db = deadband(d)
    for i, h in enumerate(["h0", "h1"]):
        y, m = labels(cal["y"][:, i], cal["last_close"], db)
        z, yy = logit(cal[f"direction_prob__{h}"][m]), y[m]
        Tg, Tb = fit_T_gd(z, yy), fit_T_bounded(z, yy)
        g = np.mean((sig(z / Tg) - yy) * (-z / Tg ** 2))
        print(key, h, f"T_gd {Tg:.3f} NLL {nll_z(z / Tg, yy):.5f} | T_bnd {Tb:.2f} NLL {nll_z(z / Tb, yy):.5f} | "
              f"NLL(T=inf)=ln2 {np.log(2):.5f} | grad at T_gd {g:+.2e}, step lr*grad {0.05 * g:+.2e} | "
              f"mean z {z.mean():+.3f}")
