"""many_coins_s1, the second look (SPEC_second.md). python second.py <data folder>/second -> out/second.json, out/second.txt; python second.py <folder> report -> the same from the stored forecasts"""
import importlib.util
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # before numpy, as in fast.py
    os.environ.setdefault(_v, "12")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


A = module(HERE / "after.py", "after_run")
F, S = A.F, A.S
CLOSED = [[F.minute(q) for q in p] for p in (("2025-07-21", "2025-10-01"), ("2025-12-17T21:41", "2025-12-28T05:12"), ("2026-06-21T12:59", "2026-07-01T20:30"), ("2026-07-22T11:32", "2026-08-01T19:03"), ("2026-08-22T10:05", "2026-09-01T17:36"))]
F.END = F.minute("2026-09-22T08:30")                                 # the last whole step before the next closed block
F.YEAR = {y: F.minute(f"{y}-01-01") for y in range(2019, 2027)} | {2027: F.END}
F.QUARTERS = [F.minute(f"{y}-{m:02d}-01") for y in range(2019, 2027) for m in (1, 4, 7, 10) if (y, m) <= (2026, 7)] + [F.END]
START = F.minute("2025-10-01")


def prepare(job):
    """fast.py's inputs; an answer or a step that touches a closed minute is not there."""
    coin, d = F.prepare(job)
    t = d["minute"]
    for a, b in CLOSED:
        for j, h in enumerate(F.HS):
            d["move"][(t + 1 + h >= a) & (t + 1 < b), j] = np.nan
        d["step"][(t + 1 + F.STEP >= a) & (t + 1 < b)] = np.nan
    return coin, d


def report(folder):
    plan = {int(y): [n for n, _ in p] for y, p in json.loads((folder / "plan.json").read_text(encoding="utf-8")).items()}
    with np.load(folder / "fast_scores.npz") as z:
        Q = {y: {k: z[f"{y}|{k}"] for k in (*F.FORMS, "move", "step", "unit")} for y in range(2020, 2027)}
    clock = {y: F.YEAR[y] + F.STEP * np.arange(Q[y]["unit"].shape[1]) for y in Q}
    for y, t in clock.items():
        for a, b in CLOSED:
            assert all(np.isnan(Q[y]["move"][:, (t + 1 + h >= a) & (t + 1 < b), j]).all() for j, h in enumerate(F.HS)) and np.isnan(Q[y]["step"][:, (t + 1 + F.STEP >= a) & (t + 1 < b)]).all()
    say, size, bars, slopes = F.promises(plan, Q, clock, range(2021, 2027))
    L, J = [f"coins: 2025 {plan[2025]}; 2026 {plan[2026]}"], {}
    first, n = START // F.DAY, F.END // F.DAY - START // F.DAY + 1
    look = {y: np.nonzero(clock[y] >= START)[0] for y in (2025, 2026)}
    J["days"] = sum(len(np.unique(clock[y][i][np.isfinite(Q[y]["step"][:, i]).any(0)] // F.DAY)) for y, i in look.items())
    L.append(f"{J['days']} days with open minutes")
    # S1
    auc = {f: [] for f in F.FORMS}
    for y in look:
        month = (np.datetime64("1970-01-01T00:00") + clock[y].astype("timedelta64[m]")).astype("datetime64[M]")
        for m in np.unique(month[look[y]]):
            i = np.nonzero(month == m)[0]
            for f in F.FORMS:
                auc[f].append([[F.fair(np.nan_to_num(Q[y]["move"][k, i, j]), Q[y][f][k, i, j]) for j in range(4)] for k in np.argsort([c != "BTC" for c in plan[y]], kind="stable")])
    auc = {f: np.array(v) for f, v in auc.items()}
    for who, pick in (("all eight", lambda v: np.nanmean(v, 1)), ("bitcoin", lambda v: v[:, 0])):
        L.append(f"\nAUC, {who}, {len(auc['alone'])} months, at 15 min, 1 h, 4 h, 24 h | mean of the four; the difference to 'alone'")
        for f in F.FORMS:
            v, w = pick(auc[f]), pick(auc[f]) - pick(auc["alone"])
            q = J[f"AUC, {f}, {who}"] = dict(level=[float(x) for x in np.nanmean(v, 0)] + [float(np.nanmean(v))], diff=[F.student(w[:, j]) for j in range(4)] + [F.student(np.nanmean(w, 1))] if f != "alone" else None)
            L.append(f"  {f:16}" + " | ".join(f" {x:.4f}" for x in q["level"]) + ("" if f == "alone" else "    " + " | ".join(f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]" for d in q["diff"])))
    # S2
    draw, ci = S.draws(n), lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    for g, who in ((1, "all eight"), (0, "bitcoin")):
        L.append(f"\nthe strictest tenth of the calls, {who}: gross bps a call at 15 min, 1 h, 4 h, 24 h [95%]; a round trip costs 20")
        for f in F.FORMS:
            r = []
            for j in range(4):
                num, den, side = np.zeros(n), np.zeros(n), []
                for y, i in look.items():
                    k = [q for q, c in enumerate(plan[y]) if g or c == "BTC"]
                    mv, s = 1e4 * Q[y]["move"][np.ix_(k, i)][:, :, j].astype(float), np.sign(say[f][y][np.ix_(k, i)][:, :, j])
                    w = (size[f][y][np.ix_(k, i)][:, :, j] > bars[f][y][g, i, j]) & np.isfinite(mv)
                    d = np.broadcast_to(clock[y][i] // F.DAY - first, w.shape)
                    num, den = num + np.bincount(d[w], (s * mv)[w], n), den + np.bincount(d[w], minlength=n)
                    side.append((mv[w & (s > 0)], -mv[w & (s < 0)]))
                a, b = (np.concatenate([q[c] for q in side]) for c in (0, 1))
                r.append(dict(gross=float(num.sum() / den.sum()), ci=ci(num[draw].sum(1) / np.maximum(den[draw].sum(1), 1)), calls=int(den.sum()), days=int((den > 0).sum()), buys=float(a.mean()) if len(a) else None, sales=float(b.mean()) if len(b) else None, bought=len(a) / (len(a) + len(b))))
            J[f"tenth, {f}, {who}"] = r
            L.append(f"  {f:16}" + " | ".join(f" {q['gross']:+6.1f} [{q['ci'][0]:+.1f}, {q['ci'][1]:+.1f}]" for q in r) + f" | 24 h: {r[3]['calls']} calls on {r[3]['days']} days, buys {r[3]['buys']:+.0f} ({100 * r[3]['bought']:.0f}%), sales {r[3]['sales']:+.0f}")
    # S3
    for g, who, parts in ((1, "all eight", 8), (0, "bitcoin", 1)):
        rows = {}
        for f in ("hold", *F.FORMS):
            x, trips, inside = np.zeros(n), 0.0, 0.0
            for y, i in look.items():
                for k, c in enumerate(plan[y]):
                    if not g and c != "BTC":
                        continue
                    step = np.nan_to_num(Q[y]["step"][k, i].astype(float))                      # closed days count as nothing earned, for holding too
                    here = np.isfinite(Q[y]["step"][k, i])
                    s = np.where(size[f][y][k, i, 3] > bars[f][y][g, i, 3], np.sign(say[f][y][k, i, 3]), 0.0) if f != "hold" else None
                    p = (np.maximum(A.follow(s, F.HS[3] // F.STEP), 0) if f != "hold" else np.ones(len(i))) * here
                    t = np.abs(np.diff(p, prepend=0.0))
                    t[-1] += p[-1]
                    d = clock[y][i] // F.DAY - first
                    x += (np.bincount(d, p * step, n) - np.bincount(d, t, n) * F.COST / 1e4) / parts
                    trips, inside = trips + t.sum() / 2, inside + p.sum() / parts
            rows[f] = x
            eq, b = np.cumprod(1 + x), S.sharpe(x[draw]) - S.sharpe(rows["hold"][draw])
            q = J[f"account, {f}, {who}"] = dict(sharpe=float(S.sharpe(x)), more=float(S.sharpe(x) - S.sharpe(rows["hold"])), more_ci=ci(b), total=float(eq[-1] - 1), fall=float((1 - eq / np.maximum.accumulate(np.maximum(eq, 1))).max()), trips=float(trips))
            L.append(("\nthe account that follows the strict calls for 24 h, coins or cash, 10 bps a side, " + who + "\n" if f == "hold" else "") + f"  {f:16} {100 * q['total']:+.0f}% in all, Sharpe {q['sharpe']:+.2f}, against holding {q['more']:+.2f} [{q['more_ci'][0]:+.2f}, {q['more_ci'][1]:+.2f}] | deepest fall {100 * q['fall']:.0f}% | {trips:.0f} round trips")
    a, b = J["AUC, a model on top, all eight"]["diff"][4], J["tenth, a model on top, all eight"][3]
    J["rules"] = dict(S1=a["lo"] > 0, S2="pays" if b["ci"][0] > 20 else "earns" if b["ci"][0] > 0 else "not shown", lead_stays=b["gross"] > 20)
    L.append(f"\nS1 {a['mean']:+.4f} [{a['lo']:+.4f}, {a['hi']:+.4f}] -> {'holds' if J['rules']['S1'] else 'does not hold'}; S2 {b['gross']:+.1f} [{b['ci'][0]:+.1f}, {b['ci'][1]:+.1f}] -> {J['rules']['S2']}, the lead {'stays' if J['rules']['lead_stays'] else 'is dropped'}")
    (HERE / "out/second.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    (HERE / "out/second.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    where = Path(sys.argv[1])
    if "report" not in sys.argv:
        F.main(where, job=prepare)
    report(where)
