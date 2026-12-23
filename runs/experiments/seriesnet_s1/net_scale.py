"""seriesnet_s1, a correction: the stored default-network cells with the SAME one-number sigma scale per horizon, fitted on the calibration
block, that every other size model of this study received. python net_scale.py <checkout with the stored cells> -> out/net_scale.json"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from run_s1 import crps, fit_k

HERE = Path(__file__).resolve().parent
CSV = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"

if __name__ == "__main__":
    close = pd.read_csv(CSV, usecols=["close"])["close"].to_numpy(float)
    F = json.load(open(HERE / "folds.json", encoding="utf-8"))
    old = {t: json.load(open(HERE / f"out/{t.lower()}1.json", encoding="utf-8")) for t in "AB"}
    out = {}
    for tag, study in (("A", "funnel_night_v1_screen"), ("B", "funnel_night_v1_confirm")):
        for d in sorted(glob.glob(str(Path(sys.argv[1]) / "runs/scenarios" / study / "*-hygiene__*"))):
            t = Path(d).name.split("hygiene__")[1]
            fold, seed = t.split("__")[0][1:], t.split("__s")[1].split("-")[0]
            cal, oos = np.load(Path(d) / "predictions_cal.npz"), np.load(Path(d) / "predictions_oos.npz")
            b = F[tag][fold]
            tr = np.arange(b["train"][0], b["train"][0] + b["train"][1])
            raw, fit, ks = [], [], []
            for i, h in enumerate(cal["horizon_steps"]):
                h = int(h)
                y, dtr = oos["y"][:, i], close[tr + h] - close[tr]
                c0 = float(np.mean(crps(y - dtr.mean(), np.full(len(y), dtr.std()))))
                s, sc = (np.sqrt(q[f"variance_scaled__h{i}"]) * float(cal["pred_scale"]) for q in (oos, cal))
                # relative units, as for the other models: sigma over the last close, the scale fitted on returns
                sr, scr = s / oos["last_close"], sc / cal["last_close"]
                k = fit_k(cal["y"][:, i] / cal["last_close"], scr)
                raw.append(1 - float(np.mean(crps(y, s))) / c0)
                fit.append(1 - float(np.mean(crps(y, k * sr * oos["last_close"]))) / c0)
                ks.append(k)
            out.setdefault(f"{tag}{fold}", {})[seed] = dict(raw=raw, fit=fit, k=ks)
    json.dump(out, open(HERE / "out/net_scale.json", "w"), indent=1)
    keys = list(out)
    R, S = (np.array([np.mean([c[w][1] for c in out[k].values()]) for k in keys]) for w in ("raw", "fit"))
    get = lambda n: np.array([old[k[0]][k[1:]]["res"]["var"].get(n, [np.nan] * 3)[1] for k in keys])  # noqa: E731
    print("scales k at 15 minutes:", [round(float(np.mean([c["k"][1] for c in out[k].values()])), 2) for k in keys])
    print(f"default network, h1 CRPSS: as served {R.mean():.4f}, with the scale {S.mean():.4f}  (stored {get('net').mean():.4f})")

    def ci(d):
        d = d[np.isfinite(d)]
        q = student.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
        return f"{d.mean():+.4f} [{d.mean() - q:+.4f}, {d.mean() + q:+.4f}] {int((d > 0).sum())}/{len(d)}"
    for n in ("har_cal", "rv", "V120", "har_train"):
        v = get(n)
        print(f"{n:10s} - network as served {ci(v - R)}   - network with the scale {ci(v - S)}")
    lad = json.load(open(HERE / "out/a_ladder.json", encoding="utf-8"))
    v = np.array([(lad if k[0] == "A" else old["B"])[k[1:]]["res"]["var"]["V120"][1] for k in keys])
    a = np.array([k[0] == "A" for k in keys])
    for lab, w in (("V120, set B (H1 of the SPEC)", ~a), ("V120, set A", a), ("V120, 14 folds pooled", a | ~a)):
        print(f"{lab:30s} level {v[w].mean():.4f}, network {R[w].mean():.4f} as served, {S[w].mean():.4f} scaled;  - as served {ci((v - R)[w])}   - with the scale {ci((v - S)[w])}")
    print("scale alone:", ci(S - R))
