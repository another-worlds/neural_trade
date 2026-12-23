"""forward_v1: the direction formula and the crash rule of the night of 2026-12-23 on minutes that nobody had when the rules were written. Rules: SPEC.md.

    python forward.py rehearse           the same code on the past: it must give the stored numbers (out/rehearsal.json)
    python forward.py fake               the whole path on invented prices without any signal; writes nothing here
    python forward.py guards             every refusal once, on invented files
    python forward.py verdict NEW.csv    counts the new blocks and crash trades; gives a verdict only at 10 blocks, 20 blocks and 78 trades

NEW.csv: Binance BTC/USDT, one-minute bars, UTC, columns timestamp, open, high, low, close, volume, from 2026-10-12 00:00 or earlier up to the last full day.
A file that is not whole, comes from another source or clock, or differs from the one of an earlier look is refused before any score is computed.
"""
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PRICES = Path("D:/Разобрать/nt/nt_hyp_data/luck/prices.npz")      # both files of history as arrays: Bitstamp to 2025-07-20, Binance 2025-10-01 to 2026-10-12
sys.path.insert(0, str(EXP / "direction_formula_s1"))
import direction_formula as F  # noqa: E402

DAY, OOS, STEP, WARM = F.DAY, 14851, 10, 20000                    # a block of ten days; the formula learns from every tenth minute
LAY, TRAIN, LAGS = 103437, 43200, (1, 5, 10, 15, 20, 30, 59)       # the default network's layout: thirty days of training that begin 103,437 minutes before the block
COLUMNS = ("open", "high", "low", "close", "volume")
minute_of = lambda x: int(np.datetime64(x, "m").astype(np.int64))  # noqa: E731
FIRST = dict(bit=minute_of("2016-12-31T19:00"), bin=minute_of("2025-10-01T00:00"))
NEW = minute_of("2026-10-13T00:00")                               # the first minute after the project's Binance file
LOOKS, TRADES = (10, 20), 78
GAP, HOLES = 600, .05                                             # a longer hole in the new minutes, or a larger share of a judged block missing, means days that were not loaded
NETWORK = .0018                                                   # the most that training added to the network's start on the 38 blocks where both were measured (upper end of 95%, other_years_s3)
PARTS, APART = 10, 3                                              # the rules compare a rise only with the falls that lie at least two whole tenths of the block (2,971 minutes) away
FROZEN = {"direction_formula.py": "e127237d754f85ec856e4284250a6af647708251a0116a5d97823c71e540c57e", "scale.json": "8fd25957486b7daedab6c8e729f29992f332496dd237a52018d9f7cfae11948a",
          "prices": "80a6694cf7ee14f018cd87de888c3a85d2951f2b1359a50f7af9526f6f63a034"}


def auc(move, z):
    """Chance that the higher score belongs to the rise, moves beyond 5 bps, ties counted half."""
    m = np.abs(move) > F.MOVE
    return float((stats.rankdata(z[m])[move[m] > 0].sum() - (n := int((move[m] > 0).sum())) * (n + 1) / 2) / (n * (int(m.sum()) - n)))


def fair(move, z):
    """The AUC over far pairs only (auc_fair_s1). The past of a minute holds the future of the minutes shortly before it, so near pairs flatter a score that bets on a reversal, on any market.
    Equal scores count in the order of time, not half: no RSI on the 254 known blocks changes by more than 3e-7."""
    m = np.abs(move) > F.MOVE
    o = np.argsort(z[m], kind="stable")
    up, part = (move[m] > 0)[o], (np.arange(len(move)) * PARTS // len(move))[m][o]
    falls, won = np.zeros((len(o), PARTS)), np.zeros((PARTS, PARTS))
    falls[np.arange(len(o)), part] = ~up
    np.add.at(won, part[up], np.cumsum(falls, 0)[up])              # tenth of the rise x tenth of the fall
    pairs = np.outer(np.bincount(part[up], minlength=PARTS), np.bincount(part[~up], minlength=PARTS))
    far = np.abs(np.subtract.outer(np.arange(PARTS), np.arange(PARTS))) >= APART
    return float(won[far].sum() / pairs[far].sum())


def at(minute):
    return str(np.datetime64(int(minute), "m")).replace("T", " ")


def read(path, old):
    """New minutes behind the old Binance ones. The last old day must be in the file with the same prices: that proves the source and the clock. A minute given twice must have the same numbers."""
    d = pd.read_csv(path, usecols=["timestamp", *COLUMNS]).dropna()
    d["m"] = pd.to_datetime(d["timestamp"], utc=True).dt.tz_localize(None).to_numpy().astype("datetime64[m]").astype(np.int64)
    d = d.drop_duplicates(["m", *COLUMNS]).set_index("m").sort_index()
    twice = d.index[d.index.duplicated()]
    assert not len(twice), f"{len(twice)} minutes are given twice with different numbers, the first at {at(twice[0])} UTC"
    day = d.reindex(np.arange(NEW - DAY, NEW))
    assert day["close"].notna().all(), "the file must hold the whole of 2026-10-12 (UTC), to compare it with the old file"
    gap = max(np.abs(day[k].to_numpy() / old[k][-DAY:] - 1).max() for k in ("open", "high", "low", "close"))
    assert gap < 1e-6, f"2026-10-12 differs from the old file by {gap:.1e}: another source or another clock"
    d = d.reindex(np.arange(NEW, d.index[-1] + 1))
    missing = d["close"].isna().to_numpy()
    whole(missing)
    last = d["close"].ffill().fillna(old["close"][-1])
    for k in COLUMNS:
        d[k] = d[k].where(~missing, 0.0 if k == "volume" else last)
    return {k: np.concatenate([old[k], d[k].to_numpy(float)]) for k in COLUMNS}, missing


def whole(missing):
    """Refuses new minutes with a hole of more than ten hours, or a block that can be judged (or the thirty days before it from which the network's start learns) with more than 5% missing."""
    ends = np.flatnonzero(np.diff(np.r_[0, missing, 0])).reshape(-1, 2)
    long = [f"{at(NEW + a)} to {at(NEW + b - 1)}" for a, b in ends if b - a > GAP]
    assert not long, f"the file is not whole, no minutes from {'; from '.join(long[:5])} UTC: load these days again"
    for k in range(min((len(missing) - 21) // OOS, LOOKS[1])):
        s = k * OOS
        for a, b, what in ((s, s + OOS, "block"), (s - LAY, s - LAY + TRAIN, "thirty training days of block")):
            share = missing[max(a, 0):max(b, 0)].sum() / (b - a)
            assert share <= HOLES, f"the file is not whole, {share:.0%} of the minutes of the {what} {k + 1} are missing"


def history(new=None):
    """Both files of history, the new minutes behind the Binance one, and the inputs of the formula. Stops when a frozen file is not the one of the registration."""
    for n in ("direction_formula.py", "scale.json"):
        assert hashlib.sha256((EXP / "direction_formula_s1" / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == FROZEN[n], f"{n} has changed since the registration"
    h = hashlib.sha256()
    with np.load(PRICES) as z:
        for k in sorted(z.files):
            h.update(z[k].astype("<f8").tobytes())
        p = {m: {k: z[f"{m}_{k}"].astype(float) for k in COLUMNS} for m in FIRST}
    assert h.hexdigest() == FROZEN["prices"], "the old prices have changed since the registration"
    assert len(p["bin"]["close"]) == NEW - FIRST["bin"] and len(p["bit"]["close"]) == 4497420
    missing = np.zeros(0, bool)
    if new is not None:
        p["bin"], missing = read(new, p["bin"])
    M = {}
    for m, q in p.items():
        minute = FIRST[m] + np.arange(len(q["close"]))
        A, B = F.inputs(*(q[k] for k in COLUMNS), minute)
        M[m] = dict(q, minute=minute, A=A, B=B)
    return M, missing


def logistic(A, y, th, l2=1e-4):
    pen = np.r_[np.full(A.shape[1] - 1, 2 * l2), 0.0]
    for _ in range(25):
        p = 1 / (1 + np.exp(-(A @ th)))
        s = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A / len(y) + np.diag(pen + 1e-12), A.T @ (p - y) / len(y) + pen * th)
        th = th - s
        if np.abs(s).max() < 1e-8:
            return th
    raise RuntimeError("no convergence")


def start_scores(c, s):
    """The logistic on trailing price changes from which the default network's direction starts, trained on the network's own thirty days; one score per horizon."""
    w = min(8000, s - LAY)
    c = c[s - LAY - w: s + OOS + 60]
    d = pd.Series(np.diff(c, prepend=c[0])).rolling(59).std(ddof=0).to_numpy()
    x = np.column_stack([c - np.r_[np.full(k, np.nan), c[:-k]] for k in LAGS] + [np.log(d + 1e-6)])
    tr, te, th, out = np.arange(max(w, 60), w + TRAIN), np.arange(w + LAY, w + LAY + OOS), None, []
    mu, sd = x[tr].mean(0), np.maximum(x[tr].std(0), 1e-3)
    A, B = np.column_stack([(x[tr] - mu) / sd, np.ones(len(tr))]), (x[te] - mu) / sd
    for h in F.HORIZONS:
        v = c[tr + h] / c[tr] - 1
        g = np.abs(v) > F.MOVE
        y = (v[g] > 0).astype(float)
        th = logistic(A[g], y, np.r_[np.zeros(A.shape[1] - 1), np.log(y.mean() / (1 - y.mean()))] if th is None else th)
        out.append(B @ th[:-1])
    return out


def blocks(M, starts):
    """AUC (mean of 10, 15, 20 minutes) of the formula, RSI 30 and the network's start on Binance blocks, over far pairs and over all pairs; [today's move, the move from one minute later]."""
    f, used, out = F.Formula(json.load(open(EXP / "direction_formula_s1/scale.json", encoding="utf-8"))), dict(bit=0, bin=0), []
    rows = {}
    for m, q in M.items():
        i = np.arange(WARM, len(q["close"]) - 20, STEP)
        y = F.answer(q["close"], i)
        k = np.abs(y) > F.MOVE
        rows[m] = i[k], np.sign(y[k]), q["minute"][i[k]]
    b = M["bin"]
    for s in starts:                                               # in the order of time
        now, te = int(b["minute"][s]) - DAY, np.arange(s, s + OOS)
        for m in ("bit", "bin"):
            i, y, when = rows[m]
            e = int(np.searchsorted(when, now - F.WAIT - F.REACH, "right"))
            j = slice(used[m], e)
            if e > used[m]:
                f.learn(M[m]["A"][i[j]], M[m]["B"][i[j]], y[j], when[j], now)
            used[m] = max(e, used[m])
        move = [[F.answer(b["close"], te, h, w) for h in F.HORIZONS] for w in (0, 1)]
        z, rsi, start = f.score(b["A"][te], b["B"][te]), -b["A"][te, F.SIGNED.index("rsi30")].astype(float), start_scores(b["close"], s)
        out.append({n + w: [float(np.mean([a(v[j], q[j]) for j in range(3)])) for v in move] for w, a in (("", fair), (", all pairs", auc)) for n, q in (("formula", [z] * 3), ("RSI 30", [rsi] * 3), ("start", start))})
    return out


def crashes(q, minute, ok):
    """The frozen crash rule: the fall of the last 240 minutes is among the largest 0.1% of all 240-minute moves of the 180 days that ended the day before (every fifth minute);
    buy at the next open, sell 240 minutes later at the open, one position at a time. Returns the signal minutes and the relative gains before costs."""
    lc, o, n = np.log(q["close"]), q["open"], len(q["close"])
    r, day = np.r_[np.zeros(240), lc[240:] - lc[:-240]], (minute - minute[0]) // DAY
    a, first = np.abs(r)[::5], np.searchsorted(day[::5], np.arange(day[-1] + 2))
    limit = np.array([np.quantile(a[first[d - 180]:first[d]], .999) if d >= 180 else np.inf for d in range(day[-1] + 1)])
    t, gain, idx, k = [], [], np.flatnonzero((np.abs(r) >= limit[day]) & (r < 0) & ok), 0
    while k < len(idx) and idx[k] + 241 < n:
        i = idx[k]
        if ok[i + 241]:
            t.append(i)
            gain.append(o[i + 241] / o[i + 1] - 1)
            k = np.searchsorted(idx, i + 241)
        else:
            k += 1
    return np.array(t, int), np.array(gain)


def interval(x, level):
    h = stats.t.ppf(.5 + level / 2, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return dict(mean=float(np.mean(x)), lo=float(np.mean(x) - h), hi=float(np.mean(x) + h), up=int((np.asarray(x) > 0).sum()), n=len(x))


def even(q, least=0.0):
    """D-090: the largest correlation between the blocks at which the lower bound still lies above ``least``, for the weaker of the two moves."""
    z = [((x["mean"] - least) / (x["mean"] - x["lo"])) ** 2 for x in q]
    return min((v - 1) / (v + x["n"] - 1) for v, x in zip(z, q))


def decide(B, gains):
    """The registered looks. Before a look is due only its date is given."""
    G, T = dict(blocks=len(B), trades=len(gains)), [f"{len(B)} new blocks of ten days, {len(gains)} crash purchases"]
    when = lambda n: str(np.datetime64(NEW + n * OOS + 30, "m"))  # noqa: E731
    d = lambda n, z, lv: [interval([q["formula"][t] - q[z][t] for q in B[:n]], lv) for t in (0, 1)]  # noqa: E731
    text = lambda q: "; ".join(f"{w} {x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}], {x['up']} of {x['n']}" for w, x in zip(("today", "one minute later"), q))  # noqa: E731
    if len(B) < LOOKS[0]:
        T.append(f"D1 is due at {LOOKS[0]} blocks, from {when(LOOKS[0])} UTC on; no score is shown before")
    else:
        q = d(LOOKS[0], "start", .95)
        G["D1"] = dict(moves=q, holds=all(x["lo"] > 0 for x in q))
        T.append(f"D1 formula - the network's start, first {LOOKS[0]} blocks: {text(q)} -> {'HOLDS' if G['D1']['holds'] else 'does not hold'}")
        G["levels"] = {n: [float(np.mean([x[n][t] for x in B[:LOOKS[0]]])) for t in (0, 1)] for n in B[0]}
        T.append("   levels: " + "; ".join(f"{n} {v[0]:.4f} and {v[1]:.4f}" for n, v in G["levels"].items()))
        if G["D1"]["holds"]:
            G["D1"] |= dict(break_even_correlation=even(q), above_the_network_too=all(x["lo"] > NETWORK for x in q))
            T.append(f"   it holds as long as the blocks' differences correlate by less than {even(q):.2f}; the lower bounds lie {'' if G['D1']['above_the_network_too'] else 'not '}above {NETWORK:+.4f}, the most that training added to the network's start on the known blocks")
        if not G["D1"]["holds"]:
            T.append("D2 and D3 are not read")
        elif len(B) < LOOKS[1]:
            T.append(f"D2 and D3 are due at {LOOKS[1]} blocks, from {when(LOOKS[1])} UTC on")
        else:
            q, z = d(LOOKS[1], "start", .975), d(LOOKS[1], "RSI 30", .975)
            G["D2"], G["D3"] = dict(moves=q, holds=all(x["lo"] >= .005 for x in q)), dict(moves=z, holds=all(x["lo"] > 0 for x in z))
            T.append(f"D2 formula - the network's start at least +0.005, first {LOOKS[1]} blocks: {text(q)} -> {'HOLDS' if G['D2']['holds'] else 'does not hold'}")
            T.append(f"D3 formula - RSI 30, first {LOOKS[1]} blocks: {text(z)} -> {'HOLDS' if G['D3']['holds'] else 'does not hold'}")
            for n, x, least in (("D2", q, .005), ("D3", z, 0.0)):
                if G[n]["holds"]:
                    G[n]["break_even_correlation"] = even(x, least)
                    T.append(f"   {n} holds as long as the blocks' differences correlate by less than {even(x, least):.2f}")
    if len(gains) < TRADES:
        T.append(f"C1 is due at {TRADES} purchases; no gain is shown before")
    else:
        q = interval(1e4 * np.asarray(gains[:TRADES]) - 20, .95)
        G["C1"] = dict(q, holds=q["lo"] > 0)
        T.append(f"C1 crash purchases after 10 bps a side: {q['mean']:+.0f} bps [{q['lo']:+.0f}, {q['hi']:+.0f}], {q['up']} of {q['n']} -> {'HOLDS' if q['lo'] > 0 else 'does not hold'}")
    return G, T


def fingerprints(b, N):
    """sha256 of the new minutes on which each look that is due rests, up to the last move of its last block."""
    s, out = NEW - FIRST["bin"], {}
    for n in LOOKS:
        if N >= n:
            h = hashlib.sha256()
            for k in COLUMNS:
                h.update(b[k][s:s + n * OOS + 21].astype("<f8").tobytes())
            out[str(n)] = h.hexdigest()
    return out


def same(before, now):
    """An earlier look stays what it was: a later file must hold the same minutes for it."""
    for n, h in before.items():
        assert n in now, f"an earlier file reached the look at {n} blocks, this one does not"
        assert now[n] == h, f"the minutes of the first {n} blocks are not the ones that the earlier look was given"


def verdict(path, out=HERE / "out/verdict.json"):
    M, missing = history(path)
    b = M["bin"]
    first, n = NEW - FIRST["bin"], len(b["close"])
    N = min((n - 21 - first) // OOS, LOOKS[1])
    ok = np.r_[np.ones(first, bool), ~missing]
    t, gain = crashes(b, b["minute"], ok)
    before = json.load(open(out, encoding="utf-8")) if out and Path(out).exists() else {}
    prints = fingerprints(b, N)
    same(before.get("minutes", {}), prints)
    due = N >= LOOKS[0]                                            # nothing is scored before a look is due
    G, T = decide(blocks(M, [first + k * OOS for k in range(N)]) if due else [None] * N, gain[t >= first])
    T.insert(1, f"missing minutes filled with the last price: {int(missing.sum())} of {len(missing)}")
    if "D1" in before:
        moved = max(abs(x[k] - y[k]) for x, y in zip(before["D1"]["moves"], G["D1"]["moves"]) for k in ("mean", "lo", "hi"))
        assert moved < 5e-5, f"the look at {LOOKS[0]} blocks gave other numbers before, by up to {moved:.1e}: the libraries or the script have changed"
    print("\n".join(T))
    if out:
        Path(out).parent.mkdir(exist_ok=True)
        script = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        json.dump(dict(G, missing=int(missing.sum()), last=str(np.datetime64(int(b["minute"][-1]), "m")), file=Path(path).name, minutes=prints, script=script), open(out, "w", encoding="utf-8", newline="\n"), indent=1)
    return G


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def rehearse():
    """The 23 Binance blocks that may be scored, and the crash rule on Bitstamp, against the numbers stored by the studies that found them."""
    t0 = time.time()
    M, _ = history()
    load = lambda f: json.load(open(EXP / f, encoding="utf-8"))  # noqa: E731
    old = [q for q in load("direction_formula_s1/out/blocks.json") if q["market"] == "bin"]
    B = blocks(M, [q["start"] for q in old])
    s = {q["block"]: [float(np.mean(x)) for x in q["R8"]] for q in load("memory_s1/out/blocks.json") if q["market"] == "bin"}
    L = load("length_s1/out/blocks.json")
    r = {q["block"]: [q["auc"][t][L["columns"].index("rsi")] for t in (0, 1)] for q in L["blocks"] if q["market"] == "bin"}
    far = {q["block"]: q["auc"] for q in load("auc_fair_s1/out/formula.json") if q["market"] == "bin"}
    G = {n: float(np.abs(np.array([x[n] for x in B]) - np.array(z)).max()) for n, z in (("formula, all pairs", [q["auc"] for q in old]), ("start, all pairs", [s[q["block"]] for q in old]), ("RSI 30, all pairs", [r[q["block"]] for q in old]),
                                                                                        *((n, [[w[1] for w in far[q["block"]][k]] for q in old]) for n, k in (("formula", "formula"), ("start", "start"), ("RSI 30", "rsi30"))))}
    T = ["largest difference of a block's AUC from the stored studies, 23 Binance blocks, both moves: " + ", ".join(f"{k} {v:.1e}" for k, v in G.items())]
    d = {f"formula - {n}{w}": [interval([x["formula" + w][t] - x[n + w][t] for x in B], .95) for t in (0, 1)] for w in ("", ", all pairs") for n in ("start", "RSI 30")}
    T += [f"{k}: " + "; ".join(f"{x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}], {x['up']} of {x['n']}" for x in v) for k, v in d.items()]
    assert max(G.values()) < 5e-5, T[0]
    sys.path[:0] = [str(EXP / "deep_history_s1"), str(EXP / "tail_reversal_s1")]
    R = module(EXP / "tail_reversal_s1/run.py", "tail_run")
    q = R.market("bitstamp")
    ret, a, limit = R.thresholds(q, 240)
    want = R.trades(q, ret, a, limit[q["day"], R.QS.index(.999)], 240, "long")
    got = crashes(dict(close=q["c"], open=q["o"]), q["m"], q["ok"])
    assert np.array_equal(want[0], got[0]) and np.abs(want[1] - got[1]).max() < 1e-12
    T.append(f"the crash rule on Bitstamp: the same {len(got[0])} purchases as tail_reversal_s1, {1e4 * got[1].mean() - 20:+.0f} bps each after 10 bps a side (rule fixed with hindsight)")
    (HERE / "out").mkdir(exist_ok=True)
    json.dump(dict(largest=G, differences=d, crash=dict(n=len(got[0]), net=float(1e4 * got[1].mean() - 20))), open(HERE / "out/rehearsal.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(T), f"\n{time.time() - t0:.0f} s")


def invented(days=210):
    """The last two old days and, behind them, invented minutes: the sizes of the last old ones with a coin for each direction. Returns the old prices too."""
    with np.load(PRICES) as z:
        p = {k: z[f"bin_{k}"].astype(float) for k in COLUMNS}
    n, g = days * DAY, np.random.default_rng(2026)
    step = np.diff(np.log(p["close"]))[-n:] * g.choice([-1, 1], n)
    c = p["close"][-1] * np.exp(np.cumsum(step))
    o = np.r_[p["close"][-1], c[:-1]]
    wide = (p["high"] / np.maximum(p["open"], p["close"]) - 1)[-n:], (1 - p["low"] / np.minimum(p["open"], p["close"]))[-n:]
    q = dict(open=o, high=np.maximum(o, c) * (1 + wide[0]), low=np.minimum(o, c) * (1 - wide[1]), close=c, volume=p["volume"][-n:])
    m = np.arange(NEW - 2 * DAY, NEW + n)
    return pd.DataFrame(dict(timestamp=m.astype("datetime64[m]").astype("datetime64[s]").astype(str)) | {x: np.r_[p[x][-2 * DAY:], q[x]] for x in COLUMNS}, index=m - NEW), p


def fake(days=(75, 105, 210)):
    """Invented minutes without any signal, a file that grows from no look to the first and to both. The path runs from the file to the verdicts and must find nothing, apart from the 5% of chance."""
    t, _ = invented(days[-1])
    t = t.drop(index=np.arange(9000, 9030) - DAY)                  # half an hour is missing
    with tempfile.TemporaryDirectory() as folder:
        f, out = Path(folder) / "new.csv", Path(folder) / "verdict.json"
        for k in days:
            t[t.index < k * DAY].to_csv(f, index=False)
            print(f"--- {k} invented days")
            verdict(f, out)


def guards():
    """Every refusal once, on invented files that are wrong in one thing; a whole file must pass. Then the looks on made-up blocks with a true lead, against scipy's own intervals."""
    t, old = invented(130)
    i, good, said = t.index.to_numpy(), None, []
    later = pd.Series((i + NEW + 60).astype("datetime64[m]").astype("datetime64[s]").astype(str), index=t.index)
    dear = t.assign(**{k: t[k] * 1.0002 for k in ("open", "high", "low", "close")})
    again = t.loc[[30 * DAY]]
    cases = (("a whole file, forty minutes given twice", pd.concat([t, t.loc[np.arange(40) + 5000]]), None),
             ("the clock an hour off", t.assign(timestamp=later), "another source or another clock"),
             ("prices of a dearer market", dear, "another source or another clock"),
             ("without the last old day", t[i >= 0], "the whole of 2026-10-12"),
             ("a day not loaded", t[(i < 40 * DAY) | (i >= 41 * DAY)], "the file is not whole, no minutes from"),
             ("every second minute from day 20 on", t[(i < 20 * DAY) | (i % 2 == 0)], "are missing"),
             ("a minute given twice with another price", pd.concat([t, again.assign(close=again["close"] * 1.001)]), "given twice with different numbers"))
    with tempfile.TemporaryDirectory() as folder:
        f = Path(folder) / "new.csv"
        for name, d, words in cases:
            d.to_csv(f, index=False)
            try:
                q, missing = read(f, old)
            except AssertionError as e:
                assert words and words in str(e), (name, str(e))
                said.append(f"{name}: refused, \"{e}\"")
            else:
                assert words is None and not missing.any(), f"{name}: was not refused"
                good = q
                said.append(f"{name}: read, nothing missing")
    n = NEW - FIRST["bin"]
    assert all(np.allclose(good[k][n:], t[k].to_numpy()[2 * DAY:], rtol=1e-12, atol=0) for k in COLUMNS)
    first, changed = fingerprints(good, 12), {k: v.copy() for k, v in good.items()}
    same(first, fingerprints(good, 20))
    changed["close"][n + 50 * DAY] *= 1.00001
    after = {k: v.copy() for k, v in good.items()}
    after["close"][n + LOOKS[0] * OOS + 21] *= 1.00001             # the first minute that the look at ten blocks does not use
    same(first, fingerprints(after, 12))
    for name, now in (("one price of the first ten blocks changed", fingerprints(changed, 12)), ("a file shorter than the one already judged", {})):
        try:
            same(first, now)
        except AssertionError as e:
            said.append(f"{name}: refused, \"{e}\"")
        else:
            raise RuntimeError(f"{name}: was not refused")
    g = np.random.default_rng(5)
    x = {k: v + g.normal(0, s, (LOOKS[1], 2)) for k, v, s in (("formula", .55, .008), ("RSI 30", .54, .004), ("start", .53, .008))}
    G, T = decide([{k: v[j].tolist() for k, v in x.items()} for j in range(LOOKS[1])], g.normal(.015, .02, TRADES))
    for rule, other, b, level in (("D1", "start", LOOKS[0], .95), ("D2", "start", LOOKS[1], .975), ("D3", "RSI 30", LOOKS[1], .975)):
        for j in (0, 1):
            d = (x["formula"] - x[other])[:b, j]
            assert np.allclose(stats.t.interval(level, b - 1, d.mean(), stats.sem(d)), [G[rule]["moves"][j][k] for k in ("lo", "hi")], rtol=0, atol=1e-12), rule
    for rule, least in (("D1", 0.0), ("D2", .005), ("D3", 0.0)):   # at the break-even correlation the wider interval ends exactly at the least gain
        q, r = G[rule]["moves"], G[rule]["break_even_correlation"]
        k = q[0]["n"]
        assert abs(min(v["mean"] - (v["mean"] - v["lo"]) * ((1 + (k - 1) * r) / (1 - r)) ** .5 - least for v in q)) < 1e-12 and G[rule]["holds"], rule
    assert G["C1"]["holds"]
    print("\n".join(said + ["made-up blocks with a true lead:"] + T))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["verdict"]:
        verdict(a[1])
    else:
        dict(rehearse=rehearse, fake=fake, guards=guards)[a[0]]()
