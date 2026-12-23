"""The pictures of the money studies: weekly account values and the purchases behind them. No rule and no number is new: every curve is checked
against the figures its study stored. Importing spot_overlay runs that study again (it writes the same spot_overlay.json).
python curves.py -> curves.json"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "slow_money_s1"), str(HERE.parent / "policynet_s1")]
with contextlib.redirect_stdout(io.StringIO()):
    import spot_overlay as S
import data  # noqa: E402
from engine import account, stats  # noqa: E402
from followup import B, H, W, band, ensemble  # noqa: E402

WEEK, COST = 7 * 96, S.COST


def main():
    assert (B["b"] == S.E["b"]).all(), "the two studies use different bars"
    core = S.z["manual search, best 5"].astype(float)
    x = {"hold": account(S.z["buy and hold"].astype(float), B["open"]), "best5": account(core, B["open"]),
         "network": account(data.to_bars(H, B, band(ensemble("prodf")[0])), B["open"]), "frozen": account(data.to_bars(H, B, band(ensemble("frozen")[0])), B["open"])}
    trades = {}
    for name, key in (("next open", "both"), ("worst prices", "both_worst")):
        delay, fill = S.FILLS[name]
        t, p, h, _ = S.walk(delay, fill)
        x[key] = x["best5"] + S.overlay(core, t, p, h, delay, fill)
        trades[key] = [[str(pd.Timestamp(int(S.B["m"][a]), unit="m"))[:10], round(1e4 * float(g - COST), 1), int(n)] for a, g, n in zip(t, p, h)]
    stored = json.load(open(HERE.parent / "slow_money_s1/spot_overlay.json"))
    exact = json.load(open(HERE.parent / "policynet_s1/out/exact.json"))["rows"]
    want = {"hold": exact["buy and hold"]["cost 10"], "network": exact["prodf"]["cost 10"], "frozen": exact["frozen"]["cost 10"], "best5": stored["next open"]["cores"]["manual search, best 5"]["core"],
            "both": stored["next open"]["cores"]["manual search, best 5"]["both"], "both_worst": stored["worst prices"]["cores"]["manual search, best 5"]["both"]}
    out = dict(week=[str(d)[:10] for d in B["t"][W][::WEEK]], curves={}, stats={}, trades=trades)
    for k, v in x.items():
        s = stats(v[W])
        off = max(abs(s[q] - want[k][q]) for q in ("cagr", "sharpe", "max_dd"))
        assert off < 1e-9, (k, off)
        eq = np.cumprod(1.0 + v[W])
        out["curves"][k] = [round(float(e), 4) for e in np.concatenate([[1.0], eq[WEEK - 1::WEEK]])][: len(out["week"])]
        out["stats"][k] = {q: round(s[q], 4) for q in ("cagr", "sharpe", "max_dd", "total")}
        print(f"{k:12s} a year {s['cagr']:+.1%}  Sharpe {s['sharpe']:.2f}  drawdown {s['max_dd']:.0%}  reproduced to {off:.0e}  points {len(out['curves'][k])}")
    json.dump(out, open(HERE / "curves.json", "w"))
    print({k: (len(v), sum(a[1] > 0 for a in v)) for k, v in trades.items()}, "weeks", len(out["week"]), out["week"][0], out["week"][-1])


if __name__ == "__main__":
    main()
