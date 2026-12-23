"""prior_s1: see SPEC.md. python run.py -> out/blocks.json; python run.py report -> out/report.{json,txt}"""
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ME, ONE = module(EXP / "memory_s1/run.py", "memory_run"), module(EXP / "one_indicator_s1/run.py", "one_run")
import numpy as np  # noqa: E402

H, OOS, LAY, TRAIN, WARM, YEAR = ME.H, ME.OOS, ME.LAY, ME.TRAIN, ME.WARM, 525600
PERIODS, PEN = (7, 10, 14, 20, 30, 45, 60), (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
CAND = [f"rsi {p}" for p in PERIODS] + ["committee"] + [f"{x}, {n} days, to {pull}, {g:g}" for x in ("W", "M", "L1440") for n in (30, 365) for pull in ("zero", "rsi") for g in PEN]


def ridge(X, y):
    """Least squares of y (+1, -1) on 19 indicators and RSI 14 (last column), for every pull and penalty -> weights [20, 10]."""
    n = len(y)
    A, b, k = X.T @ X / n, X.T @ (y - y.mean()) / n, X.shape[1]
    own = np.zeros(k)
    own[-1] = b[-1] / A[-1, -1]
    assert own[-1] < 0, "RSI does not point against its direction on these training days"
    return np.column_stack([np.linalg.solve(A + g * np.eye(k), b + g * p) for p in (np.zeros(k), own) for g in PEN])


def chunk(job):
    m, blocks = job
    F, r, p = ME.setup()
    a, z = max(0, blocks[0][1] - LAY + TRAIN - YEAR - WARM), blocks[-1][1] + OOS + 60
    q = [p[f"{m}_{k}"][a:z] for k in ("open", "high", "low", "close", "volume")]
    c = q[3]
    text = ONE.textbook(*q)
    r14 = text["rsi"]
    S = dict(W=F.indicators(*q), M=ME.past(*q, ME.periods(F, 60)), L1440=ME.past(*q, ME.periods(F, 1440)))
    S = {k: np.column_stack([x, r14]).astype(np.float32) for k, x in S.items()}
    rs = {n: np.nan_to_num(ONE.RU.rsi(c, n), nan=50.0) for n in PERIODS}
    out = []
    for key, s in blocks:
        s = s - a
        e = s - LAY + TRAIN
        days = {30: np.arange(max(s - LAY, 60), e), 365: np.arange(max(60 if a == 0 else WARM, e - YEAR), e)}
        te = np.arange(s, s + OOS)
        Z = [np.repeat(-rs[n][te][:, None], 3, 1) for n in PERIODS]
        Z.append(np.repeat(-np.mean([(x[te] - x[days[30]].mean()) / x[days[30]].std() for x in text.values()], 0)[:, None], 3, 1))
        for x in ("W", "M", "L1440"):
            for n in (30, 365):
                tr = days[n]
                X = S[x][tr].astype(float)
                mu, sd = X.mean(0), np.maximum(X.std(0), 1e-6)
                X, B, w = (X - mu) / sd, (S[x][te] - mu) / sd, []
                for h in H:
                    v = c[tr + h] / c[tr] - 1
                    g = np.abs(v) > 5e-4
                    w.append(ridge(X[g], np.where(v[g] > 0, 1.0, -1.0)))
                Z += [np.column_stack([B @ w[j][:, i] for j in range(3)]) for i in range(2 * len(PEN))]
        assert len(Z) == len(CAND)
        ret = [[c[te + t + h] / c[te + t] - 1 for h in H] for t in (0, 1)]
        out.append(dict(market=m, block=key, long=len(days[365]), auc=[[float(np.mean([r.auc(ret[t][j], q[:, j]) for j in range(3)])) for q in Z] for t in (0, 1)]))
    return out


def main():
    r = module(EXP / "other_years_s3/report.py", "other_years_report")
    s0 = [q for q in json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    bi, bit = sorted(r.C.blocks()[0], key=lambda q: q[1]), [(k, s0 + k * OOS) for k in range(261)]
    J = [("bin", bi)] + [("bit", bit[i:i + 22]) for i in range(0, 261, 22)]
    t = time.time()
    with ProcessPoolExecutor(3) as ex:
        R = [q for part in ex.map(chunk, J) for q in part]
    json.dump(R, open(HERE / "out/blocks.json", "w", encoding="utf-8", newline="\n"), indent=0)
    print(f"{len(R)} blocks, {time.time() - t:.0f} s")


def report():
    r = module(EXP / "other_years_s3/report.py", "other_years_report")
    R, old = json.load(open(HERE / "out/blocks.json", encoding="utf-8")), {(q["market"], q["block"]): q for q in json.load(open(EXP / "one_indicator_s1/out/blocks.json", encoding="utf-8"))}
    mem = {(q["market"], q["block"]): q for q in json.load(open(EXP / "memory_s1/out/blocks.json", encoding="utf-8"))}
    bit, bi = [q for q in R if q["market"] == "bit"], [q for q in R if q["market"] == "bin"]
    assert [q["block"] for q in bit] == list(range(261)) and len(bi) == 23
    A = {w: np.array([q["auc"] for q in Q]) for w, Q in (("2018-2020", bit[:101]), ("since 2021", bit[101:]), ("23 Binance", bi))}                  # [blocks, move, candidate]
    ref = lambda Q, f: np.array([[np.mean(x) for x in f(q)] for q in Q])  # noqa: E731
    start = {w: ref(Q, lambda q: mem[q["market"], q["block"]]["R8"]) for w, Q in (("2018-2020", bit[:101]), ("since 2021", bit[101:]), ("23 Binance", bi))}
    net, i14 = ref(bi, lambda q: old["bin", q["block"]]["network"]), CAND.index("rsi 14")
    gap = max(abs(q["auc"][t][i14] - (1 - np.mean(old[q["market"], q["block"]]["auc"]["rsi"][t]))) for q in R for t in (0, 1))
    like = [abs(q["auc"][0][CAND.index(f"{x}, 30 days, to zero, 0.0001")] - np.mean(mem[q["market"], q["block"]][x][0])) for q in R for x in ("W", "M")]
    order = np.argsort(-A["2018-2020"][:, 1].mean(0))
    k = int(order[0])
    f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}"  # noqa: E731
    L = [f"RSI 14 against one_indicator_s1: largest difference {gap:.1e}; W and M with RSI 14 added and least squares against memory_s1's logistic: on average {np.mean(like):.4f} apart", f"chosen on 2018-2020 (later move): {CAND[k]}", ""]
    J = dict(chosen=CAND[k], rules={}, levels={}, walk={})
    for name, w, b, base in (("P1", "since 2021", "RSI 14", A["since 2021"][:, :, i14]), ("P2", "23 Binance", "network", net), ("P3", "since 2021", "start", start["since 2021"])):
        d = [(r.ci if "Binance" in w else lambda x: ME.boot(x, .95))(A[w][:, t, k] - base[:, t]) for t in (0, 1)]
        ok = all(q["lo"] > 0 for q in d)
        J["rules"][name] = dict(today=d[0], later=d[1], holds=ok, matters=d[0]["mean"] >= .005)
        L.append(f"{name} chosen - {b}, {w}: today {f(d[0])}; later {f(d[1])} -> {'HOLDS' if ok else 'does not hold'}, {'matters' if d[0]['mean'] >= .005 else 'below +0.005'}")
    d = [r.ci(A["23 Binance"][:, t, k] - A["23 Binance"][:, t, i14]) for t in (0, 1)]
    J["chosen - RSI 14, 23 Binance"] = d
    L += [f"beside: chosen - RSI 14, 23 Binance: today {f(d[0])}; later {f(d[1])}", "", f"{'candidate':34}{'rank on 2018-2020':>18}{'2018-2020 later':>17}{'since 2021 today / later':>27}{'23 Binance today / later':>27}"]
    rank = {int(j): i + 1 for i, j in enumerate(order)}
    row = lambda n, x: f"{n:34}{x[0]:>18}{x[1]:17.4f}{x[2]:19.4f} /{x[3]:.4f}{x[4]:19.4f} /{x[5]:.4f}"  # noqa: E731
    for j in list(order[:12]) + [q for q in range(len(CAND)) if q not in order[:12]]:
        v = [rank[int(j)], *(float(A[w][:, t, j].mean()) for w, t in (("2018-2020", 1), ("since 2021", 0), ("since 2021", 1), ("23 Binance", 0), ("23 Binance", 1)))]
        J["levels"][CAND[j]] = v
        L.append(row(CAND[j], v))
    L.append(row("start (logistic on 8 returns)", ["-", *(float(start[w][:, t].mean()) for w, t in (("2018-2020", 1), ("since 2021", 0), ("since 2021", 1), ("23 Binance", 0), ("23 Binance", 1)))]))
    L.append(row("network", ["-", np.nan, np.nan, np.nan, *net.mean(0)]))
    al = np.array([q["auc"] for q in bit])
    pick = [int(np.argmax(al[:i - 7, 1].mean(0))) for i in range(101, 261)]                       # the scored days of block i - 8 end before the training days of block i begin
    d = [ME.boot(al[np.arange(101, 261), t, pick] - al[101:, t, i14], .95) for t in (0, 1)]
    J["walk"] = dict(today=d[0], later=d[1], picked={CAND[j]: pick.count(j) for j in sorted(set(pick))})
    L += ["", f"chosen afresh for every block, minus RSI 14, since 2021: today {f(d[0])}; later {f(d[1])}; picked {J['walk']['picked']}"]
    (HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(J, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    report() if "report" in sys.argv else main()
