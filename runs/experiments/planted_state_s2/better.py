"""planted_state_s2, after its independent check; decides nothing. python better.py -> out/better.json
Is the planted score the best possible one? It steers the next minute only, and the calls are about the next 10 to 20. A logistic on the rule's own parts (the RSI, the state, their product), fitted on each
fold's thirty training days, may read ahead."""
import json

import numpy as np
import pandas as pd
import run as P
from sklearn.linear_model import LogisticRegression

HORIZONS, NAMES = (10, 15, 20), ("signed", "formula", "trees", "start")


def main():
    Q = P.module(P.HERE / "market.py", "planted_market_s2")
    J = json.load(open(P.HERE / "out/S20.json", encoding="utf-8"))
    df = pd.read_csv(Q.SOURCE)
    c0 = np.log(df["close"].to_numpy(float))
    absr = np.abs(c0 - np.concatenate([[np.log(df["open"].iloc[0])], c0[:-1]]))
    z = Q.state(absr)
    _, w, g = Q.draw(absr, z, J["kappa"], np.random.default_rng(J["seed"]).random(len(c0)), J["centre"])
    assert np.abs(w - np.load(P.DATA / "S20_oracle.npy")).max() < 1e-6, "not the planted market"
    T = np.tanh(g / Q.G_RMS[15])
    x = np.column_stack([T, z, T * z])
    c = pd.read_csv(P.DATA / "S20.csv")["close"].to_numpy(float)
    out = {}
    for f in P.CELLS:
        tr, te = P.rows(P.old_cell(f), "train"), P.rows(P.old_cell(f), "test")
        q = {n: [] for n in ("planted score", "its parts, fitted")}
        for h in HORIZONS:
            y, v = c[tr + h] / c[tr] - 1, c[te + h] / c[te] - 1
            a, b = np.abs(y) > 5e-4, np.abs(v) > 5e-4
            m = LogisticRegression(C=10, max_iter=2000).fit(x[tr][a], y[a] > 0)
            q["planted score"].append(auc(v[b] > 0, w[te][b]))
            q["its parts, fitted"].append(auc(v[b] > 0, m.decision_function(x[te][b])))
        out[str(f)] = {n: float(np.mean(s)) for n, s in q.items()}
        print(f, json.dumps(out[str(f)]), flush=True)
    refs = json.load(open(P.HERE / "out/refs.json", encoding="utf-8"))
    assert max(abs(refs[k]["oracle"] - out[k]["planted score"]) for k in out) < 1e-4
    m = {n: float(np.mean([q[n] for q in out.values()])) for n in ("planted score", "its parts, fitted")}
    lead = [q["its parts, fitted"] - q["planted score"] for q in out.values()]
    level = {n: float(np.mean([refs[k][n] for k in out])) for n in NAMES}
    share = {n: [(v - .5) / (m[r] - .5) for r in m] for n, v in level.items()}
    json.dump(dict(folds=out, mean=m, lead=lead, share=share), open(P.HERE / "out/better.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("mean", m, "lead by fold", np.round(lead, 4), "mean", round(float(np.mean(lead)), 4))
    print("share of the edge, against the planted score and against its fitted parts:", {n: np.round(s, 3).tolist() for n, s in share.items()})


def auc(up, s):
    from scipy.stats import rankdata
    r, n = rankdata(s), int(up.sum())
    return float((r[up].sum() - n * (n + 1) / 2) / (n * (len(up) - n)))


if __name__ == "__main__":
    main()
