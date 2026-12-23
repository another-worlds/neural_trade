"""Written after the results of run.py were read (exploratory): every penalty, promises corrected by their own past, learning the sign, year by year. python beside.py -> out/beside.{json,txt}"""
import importlib.util
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("horizon", HERE / "run.py")
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
np, HS, PEN, YEARS, DAY = m.np, m.HS, m.PEN, m.YEARS, m.DAY


class Sign(m.Fit):
    """The same formula that learns only the sign of the move."""

    def __init__(self, M, i):
        keep, m.answers = m.answers, lambda M, j: np.sign(keep(M, j))
        super().__init__(M, i)
        m.answers = keep


def main():
    t0 = time.time()
    _, r, p = m.R.ME.setup()
    b = m.market(p, "bit")
    n, root = len(b["lc"]), np.sqrt(HS)
    start = {y: int(np.datetime64(f"{y}-01-01T00:00", "m").astype(np.int64)) - int(b["minute"][0]) for y in YEARS} | {2026: n - max(HS) - 1}
    say, line, sign, sline, T = [], [], [], [], []
    for y in YEARS:
        i = np.arange(m.WARM, start[y] - DAY - max(HS) - 1, m.STEP)
        F, G = m.Fit(b, i), Sign(b, i)
        t, before = np.arange(start[y], start[y + 1], m.GRID), np.arange(start[y] - 365 * DAY, start[y], 60)
        T.append(t)
        say.append(F.bps(b, t).astype(np.float32))
        line.append(np.quantile(np.abs(F.bps(b, before)), .9, 0))
        sign.append(G.bps(b, t)[:, :, PEN.index(1.0)].astype(np.float32))
        sline.append(np.quantile(np.abs(G.bps(b, before)[:, :, PEN.index(1.0)]), .9, 0))
        print(y, f"{time.time() - t0:.0f} s", flush=True)
    year = np.concatenate([np.full(len(t), y) for t, y in zip(T, YEARS)])
    t = np.concatenate(T)
    M, S = m.moves(b, t)
    unit, day, rsi = 1e4 * b["u"][t][:, None] * root, b["minute"][t] // DAY, -b["A"][t, m.R.ODD.index("rsi30")].astype(float)
    X, Y = np.concatenate(say), M / unit
    new, cut = year >= 2021, np.clip(Y, -3, 3)
    draws, J, L = m.runs(len(np.unique(day[new]))), {}, []
    old = np.array(json.load(open(HERE / "out/fit.json", encoding="utf-8"))["r2"])

    def tenth(x, bar, j, level=.95):
        w = np.abs(x) > bar
        D = m.daily(day[new], (w * np.sign(x) * M[:, j])[new], w[new].astype(float))
        q = m.summed(D, draws)
        return dict(gross=float(D[:, 0].sum() / D[:, 1].sum()), ci=m.interval(q[:, 0] / np.maximum(q[:, 1], 1), level))

    def auc(x, j):
        d = (day[new] - day[new].min()) // 30
        return float(np.mean([r.auc(1e-4 * M[new, j][d == k], x[new][d == k]) for k in range(d.max())]))

    def acc(z):
        net, pos, turn = m.account(z[new], S[new], m.COST, True)
        D = m.daily(day[new], net, pos * S[new], turn)
        q = 365 * m.summed(D[:, :1] / 1e4, draws)[:, 0] / (30 * draws.shape[1])
        return dict(year=float(365 * D[:, 0].mean() / 1e4), ci=m.interval(q, .95), trips=float(365 * D[:, 2].mean() / 2), gross_trip=float(D[:, 1].sum() / max(D[:, 2].sum() / 2, 1)),
                    years={int(y): float(net[year[new] == y].sum() / 100) for y in YEARS[2:]})

    f = lambda q: f"{q['gross']:+.1f} [{q['ci'][0]:+.1f}, {q['ci'][1]:+.1f}]"  # noqa: E731
    g = lambda q: f"{100 * q['year']:+.0f}% a year [{100 * q['ci'][0]:+.0f}, {100 * q['ci'][1]:+.0f}], {q['trips']:.0f} round trips a year, {q['gross_trip']:+.1f} bps gross each | " + " ".join(f"{y}: {v:+.0f}%" for y, v in q["years"].items())  # noqa: E731
    L.append("A. every penalty: R2 on 2019-20 | correlation since 2021 | strictest tenth, gross bps [95%]")
    J["penalty"] = {}
    for j, h in enumerate(HS):
        for k, e in enumerate(PEN):
            x = X[:, j, k].astype(float)
            c = float(np.corrcoef(x[new] / unit[new, j], cut[new, j])[0, 1])
            q = tenth(x, np.array([line[YEARS.index(y)][j, k] for y in YEARS])[year - YEARS[0]], j)
            J["penalty"][f"{h}, {e}"] = dict(r2_old=float(old[j, k]), corr=c, **q)
        L.append(f"  {h:5} " + " ; ".join(f"{e:g}: {old[j, k]:+.4f} | {J['penalty'][f'{h}, {e}']['corr']:+.3f} | {f(J['penalty'][f'{h}, {e}'])}" for k, e in enumerate(PEN)))
    L.append("   the rule with costs at 10 bps a side, one penalty for all horizons:")
    for k, e in enumerate(PEN):
        J[f"account, penalty {e}"] = q = acc(X[:, :, k])
        L.append(f"     {e:6g}: {g(q)}")
    one = PEN.index(1.0)
    L += ["", "B. what a promise was worth (penalty 1): slope of the outcome on the promise, by year; and the account when every promise is multiplied by its slope on the earlier tested years (between 0 and 1)"]
    slope = lambda w, j, k: float(((X[w, j, k] / unit[w, j]) * cut[w, j]).sum() / ((X[w, j, k] / unit[w, j]) ** 2).sum())  # noqa: E731
    J["slope"] = {}
    for j, h in enumerate(HS):
        J["slope"][h] = [slope(year == y, j, one) for y in YEARS] + [slope(new, j, one)]
        L.append(f"  {h:5} " + " ".join(f"{y}: {v:+.2f}" for y, v in zip((*YEARS, "since 2021"), J["slope"][h])))
    for k, e in enumerate(PEN):
        z = np.stack([X[:, j, k] * np.array([1.0] + [np.clip(slope(year < y, j, k), 0, 1) for y in YEARS[1:]])[year - YEARS[0]] for j in range(len(HS))], 1)
        J[f"account, corrected, penalty {e}"] = q = acc(z)
        L.append(f"     corrected, penalty {e:6g}: {g(q)}")
    L += ["", "C. learning the sign in the place of the size (penalty 1), and the RSI: AUC since 2021 (calls in units of the usual size), strictest tenth in bps [95%]"]
    Q, J["sign"] = np.concatenate(sign), {}
    for j, h in enumerate(HS):
        bar = np.array([sline[YEARS.index(y)][j] for y in YEARS])[year - YEARS[0]]
        J["sign"][h] = q = dict(auc_size=auc(X[:, j, one] / unit[:, j], j), auc_size_bps=auc(X[:, j, one], j), auc_sign=auc(Q[:, j] / unit[:, j], j), auc_rsi=auc(rsi, j), **tenth(Q[:, j].astype(float), bar, j))
        L.append(f"  {h:5} AUC: learns the size {q['auc_size']:.4f} (ranked in bps {q['auc_size_bps']:.4f}), learns the sign {q['auc_sign']:.4f}, RSI 30 {q['auc_rsi']:.4f} | strictest tenth: size {f(J['penalty'][f'{h}, 1.0'])}, sign {f(q)}")
    L += ["", "D. by year (penalty 1): correlation; strictest tenth, gross bps"]
    J["year"] = {}
    for j, h in enumerate(HS):
        x, row = X[:, j, one].astype(float), []
        for y in YEARS:
            w = year == y
            c = np.abs(x[w]) > line[YEARS.index(y)][j, one]
            row.append((float(np.corrcoef(x[w] / unit[w, j], cut[w, j])[0, 1]), float((np.sign(x[w]) * M[w, j])[c].mean())))
        J["year"][h] = row
        L.append(f"  {h:5} " + " ".join(f"{y}: {a:+.3f}, {q:+.1f};" for y, (a, q) in zip(YEARS, row)))
    (HERE / "out/beside.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(J, open(HERE / "out/beside.json", "w", encoding="utf-8", newline="\n"), indent=0)
    print("\n".join(L))


if __name__ == "__main__":
    main()
