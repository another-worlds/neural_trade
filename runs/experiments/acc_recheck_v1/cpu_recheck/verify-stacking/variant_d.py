"""Variant D (the original agent's design, my features): 13-feature logistic fitted on the TRAIN block only,
then a 2-input stack [net logit, base logit] fitted on cal; OOS h0-h2 AUC of stack minus base. Control folds,
plus the other arms when named."""
import os
import sys

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stack as S  # noqa: E402
from cells import cap_cells, lp_cells  # noqa: E402


def tci(x):
    x = np.asarray(x, float)
    m, s = x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
    return f"{m:+.4f} [{m - h:+.4f}, {m + h:+.4f}] (n_pos={int((x > 0).sum())}/{len(x)})"


arms = {"cap_control": cap_cells("control"), "lp_control": lp_cells("control"),
        "cap_gru_small": cap_cells("gru_small"), "cap_linear_indicators": cap_cells("linear_indicators"),
        "lp_ece0": lp_cells("ece0"), "lp_ece0_vol0": lp_cells("ece0_vol0")}
out = {}
for arm, cells in arms.items():
    diffs = {h: [] for h in ("h0", "h1", "h2")}
    for name, d in cells.items():
        zc = np.load(os.path.join(d, "predictions_cal.npz"))
        zo = np.load(os.path.join(d, "predictions_oos.npz"))
        ac, ao = zc["extra__anchor_bar"], zo["extra__anchor_bar"]
        b = json.load(open(os.path.join(d, "meta.json")))["blocks"]
        off = int(ac[0] - zc["extra__sequence_index"][0])
        at = off + np.arange(b["train"]["start"], b["train"]["stop"])
        Ft, Fc, Fo = S.feats13(at), S.feats13(ac), S.feats13(ao)
        for i, hk in enumerate(("h0", "h1", "h2")):
            h = S.HSTEPS[i]
            lt, mt = S.labels(S.C[at + h] - S.C[at], S.C[at])
            labc, mc = S.labels(zc["y"][:, i], zc["last_close"])
            labo, mo = S.labels(zo["y"][:, i], zo["last_close"])
            g = S.fit_lr(Ft[mt], lt[mt])
            bc, bo = g(Fc), g(Fo)
            nc, no = S.logit(zc[f"direction_prob__{hk}"]), S.logit(zo[f"direction_prob__{hk}"])
            st = S.fit_lr(np.column_stack([nc, bc])[mc], labc[mc])
            so = st(np.column_stack([no, bo]))
            diffs[hk].append(roc_auc_score(labo[mo], so[mo]) - roc_auc_score(labo[mo], bo[mo]))
    out[arm] = diffs
    print(arm, " | ".join(f"{hk} {tci(v)}" for hk, v in diffs.items()), flush=True)
ctrl = np.array(out["cap_control"]["h1"] + out["lp_control"]["h1"])
print("10 control folds h1 stack - base(train fit):", tci(ctrl), np.round(ctrl, 4))
