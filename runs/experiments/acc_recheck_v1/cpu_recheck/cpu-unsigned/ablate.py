"""Which HAR-logistic features carry the unsigned skill: RV-only vs calendar-only (dev folds, all horizons)."""
import json
import numpy as np
import unsigned as U

PARTS = {"rv_only": [0, 1, 2, 3], "cal_only": [4, 5, 6], "full": list(range(7))}
res = {}
for fo in U.DEV:
    d = U.cell_dir(fo)
    meta = json.load(open(d / "meta.json", encoding="utf-8"))
    b = meta["blocks"]
    a_t = b["train"]["start"] + U.W + np.arange(b["train"]["n"])
    a_o = b["test"]["start"] + U.W + np.arange(b["test"]["n"])
    for s, h in zip(U.STEPS, U.HN):
        for tn in U.TNAMES:
            T = U.TARG[s][tn]
            for pn, cols in PARTS.items():
                p = U.fit_lr(U.HARX[a_t][:, cols], T[a_t].astype(int))
                res.setdefault((h, tn, pn), []).append(U.auc(T[a_o], p(U.HARX[a_o][:, cols])))
L = []
for h in U.HN:
    for tn in U.TNAMES:
        row = [f"{h} {tn:8s}"]
        for pn in PARTS:
            v = U.tci(res[(h, tn, pn)])
            row.append(f"{pn} {v['mean']:.4f} [{v['lo']:.4f},{v['hi']:.4f}]")
        dv = U.tci(np.array(res[(h, tn, "full")]) - np.array(res[(h, tn, "rv_only")]))
        row.append(f"full-rv_only {dv['mean']:+.4f} [{dv['lo']:+.4f},{dv['hi']:+.4f}]")
        L.append(" | ".join(row))
txt = "\n".join(L)
(U.OUT / "report_ablate.txt").write_text(txt, encoding="utf-8")
print(txt)
