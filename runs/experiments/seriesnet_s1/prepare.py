"""seriesnet_s1: the folds of the stored default-network cells, as decision bars, and what those cells scored.

Set A: funnel_night_v1_screen, folds -10..-2, seed 0 (used by earlier choices of the project). Set B: funnel_night_v1_confirm,
5 folds x 3 seeds (used once, to confirm the hygiene bundle). Both are the `hygiene` cells, today's default network.
Writes folds.json: per set and fold the decision bars [start, n] of train / val / cal / oos, and per cell the mean AUC over
h0..h2 (moves beyond 5 bps), the AUC per horizon and the CRPSS per horizon of the served heads.
Run: python prepare.py <checkout with the stored cells> <binance csv>
"""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent


def crps(y, s):
    s = np.maximum(s, 1e-12)
    z = y / s
    return s * (z * (2 * ndtr(z) - 1) + 2 * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))


if __name__ == "__main__":
    root, csv = sys.argv[1:3]
    close = pd.read_csv(csv, usecols=["close"])["close"].to_numpy(float)
    out = {}
    for tag, study in (("A", "funnel_night_v1_screen"), ("B", "funnel_night_v1_confirm")):
        for d in sorted(glob.glob(str(Path(root) / "runs/scenarios" / study / "*-hygiene__*"))):
            d = Path(d)
            t = d.name.split("hygiene__")[1]
            fold, seed = int(t.split("__")[0][1:]), int(t.split("__s")[1].split("-")[0])
            b = json.loads((d / "meta.json").read_text(encoding="utf-8"))["blocks"]
            cal, oos = np.load(d / "predictions_cal.npz"), np.load(d / "predictions_oos.npz")
            tr0 = b["train"]["start"] + 59
            va0 = b["val"]["start"] + 59
            ca, oo = cal["extra__anchor_bar"], oos["extra__anchor_bar"]
            assert (np.diff(ca) == 1).all() and (np.diff(oo) == 1).all()
            rec = dict(train=[tr0, b["train"]["n"]], val=[va0, b["val"]["n"]], cal=[int(ca[0]), len(ca)], oos=[int(oo[0]), len(oo)])
            f = out.setdefault(tag, {}).setdefault(str(fold), dict(rec, cells={}))
            assert {k: f[k] for k in rec} == rec
            tr = np.arange(tr0, tr0 + b["train"]["n"])
            row = {}
            for i, h in enumerate(cal["horizon_steps"]):
                y = oos["y"][:, i]
                m = np.abs(y / oos["last_close"]) > 5e-4
                ytr = close[tr + h] - close[tr]
                c0 = float(np.mean(crps(y - ytr.mean(), np.full(len(y), ytr.std()))))
                s = np.sqrt(oos[f"variance_scaled__h{i}"]) * float(cal["pred_scale"])
                row[f"auc_h{i}"] = float(roc_auc_score(y[m] > 0, oos[f"direction_prob__h{i}"][m]))
                row[f"crpss_h{i}"] = 1.0 - float(np.mean(crps(y, s))) / c0
            row["auc"] = float(np.mean([row[f"auc_h{i}"] for i in range(3)]))
            f["cells"][str(seed)] = row
    (HERE / "folds.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for tag in out:
        a = np.array([np.mean([[c["auc"], c["crpss_h1"]] for c in f["cells"].values()], axis=0) for f in out[tag].values()])
        print(tag, "folds", list(out[tag]), "| default network: mean AUC %.4f, h1 CRPSS %.4f" % tuple(a.mean(0)))
        print("   ", {k: {b: v[b][0] for b in ("train", "val", "cal", "oos")} for k, v in out[tag].items()})
