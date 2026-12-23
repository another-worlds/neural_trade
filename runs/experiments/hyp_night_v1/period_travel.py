"""How far do the learned indicator periods move by the served epoch? (stored runs, no training)

Reads indicator_params_history.csv, period_init.json and status.json of the 24 `hygiene` cells of
funnel_night_v1 (today's default network, Binance timed layout) and reports |log(period / start)|:

- at the SERVED epoch (the best-validation epoch, D-011): what a run delivers as "the learned indicators";
- at the LAST TRAINED epoch. The log writes one row per epoch, and in these cells the final row repeats the served
  epoch, because EarlyStopping restores the weights before the callback writes. So the final row must not be read as
  "the end of training"; this script steps back one row when it equals the served row.

Run: C:/Users/Step/miniforge3/envs/nt/python -I period_travel.py <checkout with runs/scenarios> [out.json]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
rows = []
for pat in ("funnel_night_v1_screen", "funnel_night_v1_confirm"):
    for d in sorted(glob.glob(str(ROOT / "runs/scenarios" / pat / "*-hygiene__*"))):
        d = Path(d)
        h = pd.read_csv(d / "indicator_params_history.csv")
        init = json.loads((d / "period_init.json").read_text(encoding="utf-8"))["periods"]
        st = json.loads((d / "status.json").read_text(encoding="utf-8"))
        served = int(st["weights_epoch"])
        cols = [c for c in h.columns if c in init]
        m = h[cols].to_numpy(float)
        p0 = np.array([init[c] for c in cols], float)
        restored = len(m) > served and np.allclose(m[-1], m[served - 1], rtol=1e-6)
        last = len(m) - 2 if restored else len(m) - 1
        ms, me = np.abs(np.log(m[served - 1] / p0)), np.abs(np.log(m[last] / p0))
        rows.append(dict(cell=d.name, study=pat, served=served, last_trained=last + 1, restored_row=bool(restored),
                         n=len(cols), med_served=np.median(ms), p90_served=np.quantile(ms, .9), max_served=ms.max(),
                         med_last=np.median(me), p90_last=np.quantile(me, .9), max_last=me.max(),
                         max_col=cols[int(ms.argmax())]))
df = pd.DataFrame(rows)
print(f"cells {len(df)}; periods per cell {df.n.iloc[0]}; served epoch {df.served.min()}-{df.served.max()} "
      f"(median {df.served.median():.0f}); last trained epoch {df.last_trained.min()}-{df.last_trained.max()}; "
      f"final row is the restored one in {int(df.restored_row.sum())} cells")
summary = {}
for k in ("med_served", "p90_served", "max_served", "med_last", "p90_last", "max_last"):
    summary[k] = dict(mean_factor=float(np.exp(df[k].mean())), most_extreme_cell=float(np.exp(df[k].max())))
    print(f"{k:11s} factor x{summary[k]['mean_factor']:.3f}  (most extreme cell x{summary[k]['most_extreme_cell']:.3f})")
print("the period that moves most, by cell count:")
print(df.max_col.value_counts().head(5).to_string())
if OUT:
    OUT.write_text(json.dumps(dict(cells=len(df), served_epochs=df.served.tolist(), summary=summary,
                                   rows=json.loads(df.to_json(orient="records"))), indent=1), encoding="utf-8")
