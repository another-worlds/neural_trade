"""An independent recomputation of size_money_s1's D1 and D2: pandas, daily bars, lstsq from scratch every day, no shared code but the bar cache."""
import numpy as np
import pandas as pd
z = np.load("D:/Разобрать/nt/nt_hyp_data/bars15/bitstamp.npz")
t = pd.to_datetime(z["b"] * 900, unit="s")
d = pd.DataFrame(dict(open=z["open"], close=z["close"]), index=t)
r15 = np.log(d["close"]).diff().fillna(0)
rv = (r15 ** 2).resample("1D").sum()
o = d["open"].resample("1D").first()                      # the open of 00:00, where the decision of the evening before is filled
ret = o.shift(-1) / o - 1                                 # what a share chosen for this day earns
L = pd.DataFrame({"a": np.log(rv), "b": np.log(rv.rolling(7).mean()), "c": np.log(rv.rolling(30).mean())}).shift(1)   # known at 00:00
y = np.log(rv)
ok = L.notna().all(axis=1) & (L.index >= "2014-01-02")
days = L.index[(L.index >= "2018-06-01")]
share = {"har": {}, "naive": {}}
for day in days:
    past = ok & (L.index < day)
    X, Y = np.column_stack([np.ones(past.sum()), L[past].to_numpy()]), y[past].to_numpy()
    w, *_ = np.linalg.lstsq(X, Y, rcond=None)
    s2 = ((Y - X @ w) ** 2).sum() / (len(Y) - 4)
    v = np.exp(w[0] + L.loc[day].to_numpy() @ w[1:] + s2 / 2)
    share["har"][day] = min(1, .5 / np.sqrt(v * 365.25))
    share["naive"][day] = min(1, .5 / np.sqrt(np.exp(L.loc[day, "c"]) * 365.25))


def run(q):
    held, w, out = 0.0, 0.0, []                           # held: last target; w: the share after the day's drift
    for day, tgt in q.items():
        fee = 0.0
        if abs(tgt - held) >= .10:
            held = tgt
            fee = 1e-3 * abs(held - w)
            w = held
        g = ret.get(day, np.nan)
        g = g if np.isfinite(g) else 0.0
        out.append((1 + w * g) * (1 - fee) - 1)
        w = w * (1 + g) / (1 + w * g)
    return pd.Series(out, index=list(q))


R = {k: run(q)["2019-01-01":"2025-07-20"] for k, q in share.items()}
R["hold"] = ret["2019-01-01":"2025-07-20"].fillna(0)
sh = {k: x.mean() / x.std(ddof=0) * np.sqrt(365.25) for k, x in R.items()}
print({k: round(v, 3) for k, v in sh.items()}, "D1", round(sh["har"] - sh["hold"], 3), "D2", round(sh["har"] - sh["naive"], 3))
print({k: f"{(1 + x).prod() ** (365.25 / len(x)) - 1:+.1%}" for k, x in R.items()}, len(R["hold"]))
q = pd.Series(share["har"])["2019-01-01":"2025-07-20"]
print("mean share", round(q.mean(), 3))
