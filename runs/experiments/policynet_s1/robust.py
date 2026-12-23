"""policynet_s1: how firm is P3 (products - no products)? Costs, years, halves of the seeds, every penalty, the trading band; from the stored
positions. python robust.py -> out/robust.json"""
import importlib.util
import json
from pathlib import Path

import numpy as np

import data
from engine import pnl

_spec = importlib.util.spec_from_file_location("policy_report", Path(__file__).with_name("report.py"))      # seriesnet_s1 has a report.py too
_rep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rep)
B, H, YEARS, band, daily, diff, ensemble, sh = (getattr(_rep, k) for k in ("B", "H", "YEARS", "band", "daily", "diff", "ensemble", "sh"))

if __name__ == "__main__":
    out = {}
    pos = {a: ensemble(a)[0] for a in ("prod", "learned", "frozen")}
    bars = {a: data.to_bars(H, B, band(p)) for a, p in pos.items()}
    for bps in (0, 5, 10, 20):
        X = {a: daily(pnl(p, B["r"], bps * 1e-4)) for a, p in bars.items()}
        out[f"cost {bps}"] = {f"{a} - {b}": diff(X[a], X[b]) for a, b in (("prod", "learned"), ("prod", "frozen"), ("learned", "frozen"))}
        print(f"cost {bps:2d} bps: Sharpe " + ", ".join(f"{a} {sh(X[a]):.2f}" for a in X) + " | " + "; ".join(f"{k} {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]" for k, v in out[f"cost {bps}"].items()))
    X = {a: pnl(p, B["r"]) for a, p in bars.items()}
    yd = {y: {a: sh(np.bincount((np.flatnonzero(B["year"] == y) - np.flatnonzero(B["year"] == y)[0]) // 96, X[a][B["year"] == y])) for a in X} for y in YEARS}
    out["years"] = {int(y): {a: round(float(v), 2) for a, v in d.items()} for y, d in yd.items()}
    print("Sharpe by year:", out["years"])
    for lab, s in (("seeds 0-3", range(4)), ("seeds 4-7", range(4, 8))):
        d = {a: daily(pnl(data.to_bars(H, B, band(ensemble(a, seeds=s)[0])), B["r"])) for a in ("prod", "learned", "frozen")}
        out[lab] = diff(d["prod"], d["learned"])
        print(lab, {a: round(float(sh(v)), 2) for a, v in d.items()}, "prod - learned", {k: round(v, 2) for k, v in out[lab].items()})
    for l2 in (0.01, 0.05, 0.2):
        d = {a: daily(pnl(data.to_bars(H, B, band(ensemble(a, l2=l2)[0])), B["r"])) for a in ("prod", "learned", "frozen")}
        out[f"penalty {l2}"] = {a: float(sh(v)) for a, v in d.items()}
        print("penalty", l2, {a: round(v, 2) for a, v in out[f"penalty {l2}"].items()})
    for b in (0.0, 0.05, 0.3):
        d = {a: daily(pnl(data.to_bars(H, B, band(pos[a], b)), B["r"])) for a in pos}
        out[f"band {b}"] = {a: float(sh(v)) for a, v in d.items()}
        print("band", b, {a: round(v, 2) for a, v in out[f"band {b}"].items()})
    z = np.load(data.HERE.parent / "slow_money_s1/out_rules_pos.npz")
    m = z["manual search, best 5"].astype(float)
    mix = {"prod": bars["prod"], "manual 5": m, "half and half": 0.5 * bars["prod"] + 0.5 * m}
    d = {k: daily(pnl(p, B["r"])) for k, p in mix.items()}
    out["mix"] = {k: float(sh(v)) for k, v in d.items()}
    out["mix - manual"] = diff(d["half and half"], d["manual 5"])
    print("mix with the manual search:", {k: round(v, 2) for k, v in out["mix"].items()}, "correlation", round(float(np.corrcoef(d["prod"], d["manual 5"])[0, 1]), 2), "mix - manual", {k: round(v, 2) for k, v in out["mix - manual"].items()})
    json.dump(out, open(data.HERE / "out/robust.json", "w"), indent=1)
