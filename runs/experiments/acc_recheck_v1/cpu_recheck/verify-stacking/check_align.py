import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from cells import control_cells  # noqa: E402

D = np.load("D:/Разобрать/nt/acc_scratch/verify-stacking/long_ohlcv.npz")
c = D["c"]
H = (10, 15, 20)
for name, d in control_cells().items():
    res = json.load(open(os.path.join(d, "result.json")))["scores"]
    meta = json.load(open(os.path.join(d, "meta.json")))
    for split in ("cal", "oos"):
        z = np.load(os.path.join(d, f"predictions_{split}.npz"))
        a = z["extra__anchor_bar"]
        lc = z["last_close"]
        ok_lc = np.allclose(c[a], lc)
        ok_y = [np.allclose(c[a + h] - c[a], z["y"][:, i]) for i, h in enumerate(H)]
        contiguous = bool(np.all(np.diff(a) == 1))
        msg = f"{name} {split} n={len(a)} lc_ok={ok_lc} y_ok={ok_y} contig={contiguous} last_anchor_ts={z['extra__anchor_timestamp'][-1]}"
        if split == "oos":
            y1 = z["y"][:, 1]
            ret = y1 / lc
            m = np.abs(ret) > 5e-4
            lab = (ret > 5e-4).astype(int)
            a_raw = roc_auc_score(lab[m], z["direction_prob__h1"][m])
            a_cal = roc_auc_score(lab[m], z["direction_prob_calibrated__h1"][m])
            msg += (f" | AUC raw {a_raw:.5f} cal {a_cal:.5f} result {res['h1/direction/auc']:.5f}"
                    f" logreg_lags {res['baseline/logreg_lags/h1/direction/auc']:.5f}"
                    f" var_spearman {res.get('h1/variance/corr_var_err2_spearman')}")
        print(msg)
    print("   train block", meta["blocks"]["train"]["first_timestamp"], meta["blocks"]["test"]["last_timestamp"])
