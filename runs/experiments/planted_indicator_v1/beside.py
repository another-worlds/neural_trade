"""planted_indicator_v1, written after the rules had been read and deciding nothing: python beside.py -> out/beside.{txt,json}
1. the small network of seriesnet_s1 (separate parts, learned products) on the same folds and bars: its stored AUCs, mean of three seeds, minus the default network's;
2. the formula the default network starts its direction from (a logistic on 8 trailing returns, fitted on the same training days): does the rest of the network add to it here, where there is something to add?
3. how much of what is planted the network's calls hold: rank correlation with the planted score, and what is left of it once the textbook indicators are taken out;
4. does the network's window of 60 minutes hide the rule: the planted score computed from the last 59 price changes only."""
import json
import sys

import numpy as np
import pandas as pd

import analyse as A

sys.path.insert(0, str(A.HERE.parent / "ind_skip_s2"))
import later as L  # noqa: E402

TRAIN, H = 43200, (10, 15, 20)
rank = lambda v: pd.Series(v).rank().to_numpy()  # noqa: E731


def corr(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def seen_in_the_window(c, mk, L_=59):
    """The planted score from the last 59 changes (the network's window): the averages start inside the window."""
    x = np.diff(np.log(c), prepend=np.log(c[0]))
    P = dict(X20=(15, 45), X35=(15, 45)).get(mk, (45,))
    g = []
    for p in P:
        a = 2.0 / (p + 1.0)
        e = [ema(v, p) for v in (np.maximum(x, 0), np.maximum(-x, 0))]
        u, d = (v - np.concatenate([np.zeros(L_), v[:-L_]]) * (1 - a) ** L_ for v in e)
        g.append(np.where(u + d > 0, (u - d) / np.where(u + d > 0, u + d, 1), 0))
    return g[0] if len(g) == 1 else np.tanh(g[0] / G_RMS[P[0]]) * np.tanh(g[1] / G_RMS[P[1]])


def without(v, F):
    """What is left of v (ranks) after the columns of F, by least squares."""
    X = np.column_stack([F, np.ones(len(F))])
    y = rank(v)
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def main():
    r = L.module(A.HERE.parent / "other_years_s3/report.py", "other_years_report")
    sys.path.insert(0, str(A.HERE))
    from references import features
    global ema, G_RMS
    from calibrate_kappa import ema
    from planted_market import G_RMS
    out, lines = {}, []
    for (_, mk, f), d in sorted(A.load().items(), key=lambda q: ("X20 X35 R10 N0".split().index(q[0][1]), q[0][2])):
        c = pd.read_csv(f"D:/Разобрать/nt/nt_hyp_data/planted/{mk}.csv", usecols=["close"])["close"].to_numpy(float)
        sc = A.cell_scores(d, mk, f)
        te = np.load(A.HERE / "ref_scores" / f"{mk}_f{f}.npz")["anchor"].astype(int)
        first = int(json.load(open(d / "meta.json", encoding="utf-8"))["blocks"]["train"]["start"]) + 59
        tr = np.arange(first, first + TRAIN)
        x = r.S1.trailing(c)
        mu, sd = x[tr].mean(0), np.maximum(x[tr].std(0), 1e-3)
        for j, h in enumerate(H):
            v = c[tr + h] / c[tr] - 1
            g = np.abs(v) > A.DEADBAND
            w = r.S1.newton(((x[tr] - mu) / sd)[g], (v[g] > 0).astype(float), r.S1.L2)
            sc[f"start__h{j}"] = (x[te] - mu) / sd @ w[:-1]
        for j in range(3):
            sc[f"window__h{j}"] = seen_in_the_window(c, mk)[te]
        F = features(c)[1][te]
        F = (F - F.mean(0)) / F.std(0)
        old = json.load(open(A.HERE.parent / f"seriesnet_s1/out/planted_{mk}.json", encoding="utf-8"))[str(f)]["info"]
        q = {k: A.mean_auc(sc, k) for k in ("net", "start", "oracle", "window", "linear", "boosting")}
        q["small network"] = float(np.mean([a["auc"] for a in old["prod"]]))
        q["small network, seeds"] = [float(np.mean(a["auc"])) for a in old["prod"]]
        for k in ("net", "start", "boosting"):
            q[f"corr {k}, planted"] = float(np.mean([corr(sc[f"{k}__h{j}"], sc[f"oracle__h{j}"]) for j in range(3)]))
            q[f"corr {k}, planted, beyond the textbook"] = float(np.mean([np.corrcoef(without(sc[f"{k}__h{j}"], F), without(sc[f"oracle__h{j}"], F))[0, 1] for j in range(3)]))
        q["corr net, start"] = float(np.mean([corr(sc[f"net__h{j}"], sc[f"start__h{j}"]) for j in range(3)]))
        out[f"{mk} {f}"] = q
        lines.append(f"{mk} fold {f:3}: planted score {q['oracle']:.4f} (from the last 59 changes alone {q['window']:.4f}) | small network with products {q['small network']:.4f} | boosting {q['boosting']:.4f} | default network {q['net']:.4f} | its start {q['start']:.4f} | textbook linear {q['linear']:.4f} || "
                     f"rank correlation with the planted score: network {q['corr net, planted']:+.2f}, start {q['corr start, planted']:+.2f}, boosting {q['corr boosting, planted']:+.2f}; beyond the textbook indicators: {q['corr net, planted, beyond the textbook']:+.2f}, "
                     f"{q['corr start, planted, beyond the textbook']:+.2f}, {q['corr boosting, planted, beyond the textbook']:+.2f}; network with its start {q['corr net, start']:+.2f}")
        print(lines[-1], flush=True)
    for mk in ("X20", "X35", "R10", "N0"):
        v = [q for k, q in out.items() if k.startswith(mk)]
        m = lambda a, b: "%+.4f (%s)" % (np.mean([q[a] - q[b] for q in v]), " ".join(f"{q[a] - q[b]:+.3f}" for q in v))  # noqa: E731, B023
        lines.append(f"{mk}: small network - default network {m('small network', 'net')}; default network - its start {m('net', 'start')}; levels: planted score {np.mean([q['oracle'] for q in v]):.4f}, from the window alone {np.mean([q['window'] for q in v]):.4f}, start {np.mean([q['start'] for q in v]):.4f}, network {np.mean([q['net'] for q in v]):.4f}, small network {np.mean([q['small network'] for q in v]):.4f}")
        print(lines[-1], flush=True)
    (A.HERE / "out").mkdir(exist_ok=True)
    (A.HERE / "out/beside.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    json.dump(out, open(A.HERE / "out/beside.json", "w", encoding="utf-8", newline="\n"), indent=0)


if __name__ == "__main__":
    main()
