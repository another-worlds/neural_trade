"""delay_s1: see SPEC.md. python run.py prep (once: next opens and volumes); python run.py check (today's start against the stored scores; prints no other score);
python run.py <processes> -> out/bitstamp.json, out/binance.json"""
import ctypes
import functools
import glob
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA, RUNS = Path("D:/Разобрать/nt/nt_hyp_data"), Path("D:/Разобрать/nt/nt_hyp_data/deep/runs")
H, N, DAY, STARTS, STEPS = (10, 15, 20), 14851, 1440, ("close", "open", "+1", "+2", "+5"), 30
PRICE, BACK = [i for i in range(19) if i not in (11, 12, 13, 17, 18)], (1, 5, 10, 15, 20, 30, 59)
MAIN = "D:/Разобрать/nt/neural_trade/runs/scenarios/funnel_night_v1_"
CELLS = {"A": MAIN + "screen/*-hygiene__f{}__s*", "B": MAIN + "confirm/*-hygiene__f{}__s*", "G": "D:/Разобрать/nt/nt_exp_333/runs/scenarios/monitor_v2_noprobe/*-noprobe__f{}__s*"}


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


FR = module(EXP / "freshness_s1/run.py", "freshness_run")            # the logistic and the AUC of the moves beyond 5 bps


def prep():
    P = module(EXP / "deep_history_s1/prep.py", "deep_prep")
    for name in ("bitstamp", "binance"):
        d = P.load(name)[0]
        assert np.array_equal(d["m"].to_numpy(), np.load(DATA / "deep" / name / "minute.npy", mmap_mode="r"))
        (DATA / "delay").mkdir(exist_ok=True)
        np.save(DATA / f"delay/{name}_open.npy", d["open"].to_numpy(float))
        np.save(DATA / f"delay/{name}_vol.npy", d["volume"].to_numpy(np.float32))
        print(name, len(d), "minutes")


@functools.lru_cache(None)
def load(name):
    M = {k: np.load(DATA / "deep" / name / f"{k}.npy", mmap_mode="r") for k in ("ind", "lvar", "ok", "close", "minute")}
    M.update({k: np.load(DATA / f"delay/{name}_{k}.npy", mmap_mode="r") for k in ("open", "vol")})
    M["lc"] = np.log(np.asarray(M["close"], float))
    return M


def rows(M, a, b, k=1):
    i = np.arange(max(a, 1500), b, k)
    return i[M["ok"][i] > 0]


def move(M, i, start, h):
    c = M["close"]
    d = int(start[1:]) if start[0] == "+" else 0
    y = np.asarray(c[i + d + h], float) / np.asarray(M["open"][i + 1] if start == "open" else c[i + d], float) - 1.0
    return y.astype(np.float32).astype(float)                       # as the earlier studies stored their moves: a move of exactly 5 bps falls on the same side


def moves(M, i, start):
    return np.column_stack([move(M, i, start, h) for h in H])


def inputs(M, i, kind):
    if kind == "ret":
        return np.column_stack([M["lc"][i] - M["lc"][i - k] for k in BACK] + [.5 * np.asarray(M["lvar"][i, 2], float)])
    X = np.asarray(M["ind"][i], float)
    return X[:, PRICE] if kind == "price" else X


def fit(M, i, kind, start):
    """A logistic per horizon on the moves from ``start`` beyond 5 bps -> a function rows -> scores [rows, horizons]."""
    X, y = inputs(M, i, kind), moves(M, i, start)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    X, W = np.clip((X - mu) / sd, -4, 4), []
    for j in range(3):
        q = np.abs(y[:, j]) > FR.DB
        W.append(FR.logit(X[q], (y[q, j] > 0).astype(float))[:-1])
    W = np.array(W).T
    return dict(mu=mu, sd=sd, W=W, kind=kind)


def predict(f, M, i):
    return np.clip((inputs(M, i, f["kind"]) - f["mu"]) / f["sd"], -4, 4) @ f["W"]


def aucs(M, i, Z, starts=STARTS):
    """AUC per start and horizon; ``Z`` is a list of score arrays (seeds), whose AUCs are averaged."""
    out = {}
    for s in starts:
        y = moves(M, i, s)
        out[s] = np.mean([[FR.auc(y[:, j], z[:, j]) for j in range(3)] for z in Z], 0).tolist()
    return out


def path(M, i, Z):
    """Mean signed move in bps after a 15-minute forecast: to the next open, the first minute, then each minute; all calls and the most confident 5%."""
    lc, lo, out = M["lc"], np.log(np.asarray(M["open"][i + 1], float)), dict(all=[], top=[])
    P = 1e4 * np.column_stack([lo - lc[i], lc[i + 1] - lo] + [lc[i + k] - lc[i + k - 1] for k in range(2, STEPS + 1)])
    for z in Z:
        e = z[:, 1] - np.median(z[:, 1])
        S, top = P * np.sign(e)[:, None], np.abs(e) >= np.quantile(np.abs(e), .95)
        out["all"].append(S.mean(0))
        out["top"].append(S[top].mean(0))
    return {k: np.mean(v, 0).tolist() for k, v in out.items()}


def month(m):
    M, p = load("bitstamp"), pd.Period(m, "M")
    a, b = (int(x.value // 60_000_000_000) - int(M["minute"][0]) for x in (p.start_time, (p + 1).start_time))
    te, tr = rows(M, a, min(b, len(M["ok"])), 5), rows(M, a - 91 * DAY, a - DAY)
    if len(tr) < .6 * 90 * DAY:
        return m, None
    out = dict(n=len(te), arms={})
    for arm, kind, start in (("price", "price", "close"), ("price, later", "price", "+1"), ("ret", "ret", "close")):
        z = predict(fit(M, tr, kind, start), M, te)
        out["arms"][arm] = dict(auc=aucs(M, te, [z]), path=path(M, te, [z]))
    r, v = np.diff(M["lc"][a - 1:min(b, len(M["lc"]))]), np.asarray(M["vol"][a:min(b, len(M["lc"]))])
    on = (v[1:] > 0) & (v[:-1] > 0)
    out["market"] = dict(cov=float(np.mean(r[1:][on] * r[:-1][on])), corr=float(np.corrcoef(r[1:][on], r[:-1][on])[0, 1]), quiet=float(np.mean(v == 0)))
    return m, out


def years(start):
    """The 19 indicators in one logistic on Bitstamp, 2017 to 2025-07-20, every fifth minute."""
    M = load("bitstamp")
    a = int(pd.Timestamp("2017-01-02").value // 60_000_000_000) - int(M["minute"][0])
    return start, fit(M, rows(M, a, len(M["lc"]) - 260, 5), "ind", start)


def stored(key, s):
    """The stored scores of the default network (its seeds) and of the deep networks on the block, one row per minute s .. s + N."""
    Z = {"network": [], "deep": []}
    for d in sorted(glob.glob(CELLS[key[0]].format(key[1:]))):
        with np.load(Path(d) / "predictions_oos.npz") as q:
            assert int(q["extra__anchor_bar"][0]) == s and len(q["y"]) == N, (key, d)
            Z["network"].append(np.column_stack([q[f"direction_prob__h{j}"].astype(float) for j in range(3)]))
    m0 = int(load("binance")["minute"][0])
    for x in range(3):
        with np.load(RUNS / (f"unseen/dir_net_s{x}__{key}.npz" if key[0] == "G" else f"transfer/pre_dir_net_s{x}__{key}.npz")) as q:
            z, i = np.full((N, 3), np.nan), q["minute"] - m0 - s
            z[i] = q["z"][:, :3]
            Z["deep"].append(z)
    return Z


def binance(a):
    key, s, F, cut = a
    M = load("binance")
    HP = module(EXP / "har_plus_s1/run.py", "har_plus_run")
    day = lambda q: int(np.datetime64(q, "m").astype(np.int64)) - int(M["minute"][0])  # noqa: E731
    assert all(s + N <= day(p) or s >= day(q) for p, q in HP.CLOSED), f"{key} touches a closed block"
    te, Z = rows(M, s, s + N - cut), stored(key, s)
    te = te[~np.isnan(Z["deep"][0][te - s, 0])]
    Z = {k: [z[te - s] for z in v] for k, v in Z.items()}
    if not cut:                                                                                                  # the check: today's metric on today's rows
        return key, {k: aucs(M, te, v, ("close",))["close"] for k, v in Z.items()}
    Z["19 indicators"] = [predict(fit(M, rows(M, s - 103437, s - 80, 2), "ind", "close"), M, te)]
    Z.update({f"years, {k}": [predict(f, M, te)] for k, f in F.items()})
    r, v = np.diff(M["lc"][s - 1:s + N]), np.asarray(M["vol"][s:s + N])
    on = (v[1:] > 0) & (v[:-1] > 0)
    return key, dict(n=len(te), seeds=len(Z["network"]), arms={k: dict(auc=aucs(M, te, z), path=path(M, te, z)) for k, z in Z.items()},
                     market=dict(cov=float(np.mean(r[1:][on] * r[:-1][on])), corr=float(np.corrcoef(r[1:][on], r[:-1][on])[0, 1]), quiet=float(np.mean(v == 0))))


def quiet():
    """Eight efficiency cores of this machine, below normal priority."""
    k = ctypes.windll.kernel32
    k.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    k.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(0x00FF0000))


if __name__ == "__main__":
    sys.path[:0] = [str(EXP / "deep_history_s1"), str(EXP / "seriesnet_s1")]
    quiet()
    if sys.argv[1] == "prep":
        sys.exit(prep())
    J = module(EXP / "har_plus_s1/run.py", "har_plus_run").blocks()[0]
    months, t0 = [str(p) for p in pd.period_range("2018-01", "2025-07", freq="M")], time.time()
    if sys.argv[1] == "check":
        new, worst = json.load(open(EXP / "unseen_days_s2/out/report.json", encoding="utf-8"))["blocks"], {"network": [], "deep": []}
        old = {t + f: r["res"]["dir"]["net"] for t in "AB" for f, r in json.load(open(EXP / f"seriesnet_s1/out/{t.lower()}1.json", encoding="utf-8")).items()}
        for k, s in J:
            got = binance((k, s, {}, 0))[1]
            worst["network"].append(np.abs(np.array(got["network"]) - (new[k]["auc"]["net"] if k[0] == "G" else old[k])).max())
            if k[0] == "G":
                worst["deep"].append(np.abs(np.array(got["deep"]) - np.mean([new[k]["auc"][f"deep s{x}"] for x in range(3)], 0)).max())
        print({k: (len(v), f"largest difference {max(v):.1e}") for k, v in worst.items()})
        assert max(worst["deep"]) < 1e-6 and max(worst["network"]) < 1e-4
        L = json.load(open(EXP / "long_linear_s1/out/d90_365.json", encoding="utf-8"))
        with ProcessPoolExecutor(6, initializer=quiet) as ex:
            R = {m: r["arms"]["price"]["auc"]["close"] for m, r in ex.map(month, months[::7]) if r}
        d = {m: float(np.mean(R[m]) - np.mean(L[m]["price_90"]["auc"][:3])) for m in R}
        print("Bitstamp, every seventh month, against long_linear_s1:", f"largest difference {max(abs(x) for x in d.values()):.4f}, mean {np.mean(list(d.values())):+.4f}", f"{time.time() - t0:.0f} s")
        sys.exit()
    with ProcessPoolExecutor(int(sys.argv[1]), initializer=quiet) as ex:
        F = dict(ex.map(years, ("close", "+1")))
        print(f"the two models of the years: {time.time() - t0:.0f} s", flush=True)
        json.dump(dict(ex.map(binance, [(k, s, F, 10) for k, s in J])), open(HERE / "out/binance.json", "w"))
        print(len(J), f"Binance blocks, {time.time() - t0:.0f} s", flush=True)
        R = {m: r for m, r in ex.map(month, months) if r}
        json.dump(R, open(HERE / "out/bitstamp.json", "w"))
        print(len(R), f"months of Bitstamp, {time.time() - t0:.0f} s", flush=True)
