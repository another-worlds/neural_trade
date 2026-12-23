"""many_coins_s1, after the results (not registered): what stands behind the strictest calls for 4 and 24 hours. python after.py <data folder> -> out/after.json, out/after.txt"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


F, S = module(HERE / "fast.py", "fast_run"), module(HERE / "slow.py", "slow_run")


def follow(sign, wait):
    """The position after every decision: the last strict call, kept for ``wait`` decisions after it."""
    at = np.where(sign != 0, np.arange(len(sign)), -10 ** 9)
    last = np.maximum.accumulate(at)
    return np.where(np.arange(len(sign)) - last < wait, sign[np.maximum(last, 0)], 0.0)


def main(folder):
    folder, years = Path(folder), range(2021, 2026)
    plan = {int(y): [n for n, _ in p] for y, p in json.loads((folder / "plan.json").read_text(encoding="utf-8")).items()}
    with np.load(folder / "fast_scores.npz") as z:
        Q = {y: {k: z[f"{y}|{k}"] for k in (*F.FORMS, "move", "step", "unit")} for y in range(2020, 2026)}
    clock = {y: F.YEAR[y] + F.STEP * np.arange(Q[y]["unit"].shape[1]) for y in Q}
    say, size, bars, slopes = F.promises(plan, Q, clock)
    n = (F.END - F.YEAR[2021]) // F.DAY
    draw, L, J = S.draws(n), [], {}
    year = (np.datetime64("2021-01-01") + np.arange(n)).astype("datetime64[Y]").astype(int) + 1970
    ci = lambda x, q=(2.5, 97.5): [float(v) for v in np.percentile(x, q)]  # noqa: E731
    for j, h in ((2, "4 h"), (3, "24 h")):
        for g, who in ((1, "all eight"), (0, "bitcoin")):
            L.append(f"\n{h}, {who}: gross bps a call [95%] | without the drift of the coin in that year | buys (share), sales | by year | slope of the promise, first and last quarter")
            keep = {}
            for f in F.FORMS:
                num, den, flat, up, by = np.zeros(n), np.zeros(n), np.zeros(n), [], {}
                for y in years:
                    k = [i for i, c in enumerate(plan[y]) if g or c == "BTC"]
                    mv = 1e4 * Q[y]["move"][k, :, j].astype(float)
                    w = (size[f][y][k, :, j] > bars[f][y][g, :, j]) & np.isfinite(mv)
                    s, d = np.sign(say[f][y][k, :, j]), np.broadcast_to((clock[y] - F.YEAR[2021]) // F.DAY, w.shape)
                    drift = np.nanmean(mv, 1, keepdims=True)
                    num += np.bincount(d[w], (s * mv)[w], n)
                    flat += np.bincount(d[w], (s * (mv - drift))[w], n)
                    den += np.bincount(d[w], minlength=n)
                    up.append((mv[w & (s > 0)], mv[w & (s < 0)]))
                    by[y] = (float((s * mv)[w].mean()) if w.any() else 0.0, int(w.sum()))
                a, b = (np.concatenate([q[i] for q in up]) for i in (0, 1))
                keep[f] = num[draw].sum(1) / np.maximum(den[draw].sum(1), 1)
                q = J[f"{f}, {who}, {h}"] = dict(gross=float(num.sum() / den.sum()), ci=ci(keep[f]), flat=float(flat.sum() / den.sum()), flat_ci=ci(flat[draw].sum(1) / np.maximum(den[draw].sum(1), 1)), buys=float(a.mean()), sales=float(-b.mean()), bought=len(a) / (len(a) + len(b)),
                                                 years={y: v for y, v in by.items()}, days=int((den > 0).sum()))
                L.append(f"  {f:16} {q['gross']:+6.1f} [{q['ci'][0]:+.1f}, {q['ci'][1]:+.1f}] | {q['flat']:+6.1f} [{q['flat_ci'][0]:+.1f}, {q['flat_ci'][1]:+.1f}] | {q['buys']:+.1f} ({100 * q['bought']:.0f}%), {q['sales']:+.1f} | "
                         + " ".join(f"{y}: {v:+.0f} ({c})" for y, (v, c) in by.items()) + f" | on {q['days']} days | {slopes[f][0][j]:.2f}, {slopes[f][-1][j]:.2f}")
            d = keep["a model on top"] - keep["alone"]
            J[f"top - alone, {who}, {h}"] = dict(diff=J[f"a model on top, {who}, {h}"]["gross"] - J[f"alone, {who}, {h}"]["gross"], ci=ci(d))
            L.append(f"  a model on top - alone: {J[f'top - alone, {who}, {h}']['diff']:+.1f} [{ci(d)[0]:+.1f}, {ci(d)[1]:+.1f}]")
    # an account that follows the strict calls only: the side of the last one, for as long as its horizon lasts
    for j, h in ((2, "4 h"), (3, "24 h")):
        for g, who, parts in ((1, "all eight", 8), (0, "bitcoin", 1)):
            hold = np.zeros(n)
            for y in years:
                for i, c in enumerate(plan[y]):
                    if g or c == "BTC":
                        ok = np.isfinite(Q[y]["step"][i])
                        hold += np.bincount((clock[y][ok] - F.YEAR[2021]) // F.DAY, Q[y]["step"][i, ok], n) / parts
            H = S.sharpe(hold[draw])
            L.append(f"\nan account that follows the strict calls for {h}, {who}, 10 bps a side; holding has a Sharpe ratio of {S.sharpe(hold):+.2f}")
            for f in F.FORMS:
                for short, w in ((False, "coins or cash"), (True, "with short sales")):
                    x, free, trips, inside = np.zeros(n), np.zeros(n), 0.0, 0.0
                    for y in years:
                        for i, c in enumerate(plan[y]):
                            if not g and c != "BTC":
                                continue
                            ok = np.isfinite(Q[y]["step"][i])
                            s = np.where(size[f][y][i, ok, j] > bars[f][y][g, ok, j], np.sign(say[f][y][i, ok, j]), 0.0)
                            p = follow(s, F.HS[j] // F.STEP)
                            p = p if short else np.maximum(p, 0)
                            t = np.abs(np.diff(p, prepend=0.0))
                            t[-1] += abs(p[-1])
                            d = (clock[y][ok] - F.YEAR[2021]) // F.DAY
                            r = np.bincount(d, p * Q[y]["step"][i, ok], n) / parts
                            free += r
                            x += r - np.bincount(d, t, n) * F.COST / 1e4 / parts
                            trips, inside = trips + t.sum() / 2, inside + np.abs(p).sum() / parts
                    b, eq = S.sharpe(x[draw]), np.cumprod(1 + x)
                    q = J[f"account {h}, {who}, {f}, {w}"] = dict(sharpe=float(S.sharpe(x)), ci=ci(b), free=float(S.sharpe(free)), more=float(S.sharpe(x) - S.sharpe(hold)), more_ci=ci(b - H), year=float(eq[-1] ** (365 / n) - 1), fall=float((1 - eq / np.maximum.accumulate(np.maximum(eq, 1))).max()),
                                                                  trips=float(trips / n * 365), invested=float(inside * F.STEP / F.DAY / n), years={int(v): float(np.prod(1 + x[year == v]) - 1) for v in years}, trade=float(1e4 * free.sum() * parts / max(trips, 1)))
                    L.append(f"  {f:16} {w:16} Sharpe {q['sharpe']:+.2f} [{q['ci'][0]:+.2f}, {q['ci'][1]:+.2f}] (before costs {q['free']:+.2f}), against holding {q['more']:+.2f} [{q['more_ci'][0]:+.2f}, {q['more_ci'][1]:+.2f}] | a year {100 * q['year']:+.0f}% | fall {100 * q['fall']:.0f}% | {q['trips']:.0f} trips a year, {q['trade']:+.0f} bps gross each | "
                             f"invested {100 * q['invested']:.0f}% | " + " ".join(f"{y}: {100 * v:+.0f}%" for y, v in q["years"].items()))
    (HERE / "out/after.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    (HERE / "out/after.txt").write_text("\n".join(L).strip() + "\n", encoding="utf-8")
    print("\n".join(L).strip())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
