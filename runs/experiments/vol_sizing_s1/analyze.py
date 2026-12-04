"""vol_sizing_s1: statistics, noise and the pass rule (README "Metrics", "Noise", "The pass rule").

Reads <scratch>/vs1_arrays.npz and cells.json (run_screen.py), and nulls.json when present. Writes results.json and
tables.txt next to this file. Every number is computed here from the per-bar returns; nothing is typed by hand.
"""
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
SCRATCH = Path(os.environ.get("VS1_SCRATCH", "C:/Users/Step/AppData/Local/Temp/claude/4114ecd83f67b572/"
                                             "574071de-1b33-4e29-8c38-362b67f1e890/scratchpad"))
PPY = 525_600
DAY = 1440
B = 10_000
SEED = 20261204
PASS_RULE_COMMIT = "c346b583"
BLOCKS = [f"A{f}" for f in range(-10, -1)] + [f"B{f}" for f in range(-10, -5)]
SRCS = ("net", "HAR", "EWMA")
BANDS = ("b10", "b25")
COSTS = ("c0", "c10")
MIN = {"S": 0.20, "RE": 0.05, "dRE": 0.02}

Z = np.load(SCRATCH / "vs1_arrays.npz")
CELLS = json.load(open(HERE / "cells.json", encoding="utf-8"))
SEEDS = {b: sorted(c["seed"] for c in CELLS if f"{c['set']}{c['fold']}" == b) for b in BLOCKS}


def series(part_key: str) -> list:
    """[per block] the seed-averaged per-bar array of e.g. 'VT-net|b10_c0|net' or 'CQ-1|c0|net'."""
    out = []
    for b in BLOCKS:
        xs = [Z[f"{b}|s{s}|{part_key}"] for s in SEEDS[b]]
        out.append(np.mean(np.stack(xs, 0), 0))
    return out


def units_of(blocks_arrays):
    """Per-unit (n, S1, S2) of a list of per-block arrays; units = consecutive DAY-bar chunks per block (the last,
    shorter chunk is its own unit). Also returns the block index of each unit."""
    n, s1, s2, blk = [], [], [], []
    for i, x in enumerate(blocks_arrays):
        for j in range(0, len(x), DAY):
            c = x[j:j + DAY]
            n.append(len(c))
            s1.append(float(c.sum()))
            s2.append(float((c * c).sum()))
            blk.append(i)
    return np.array(n, float), np.array(s1), np.array(s2), np.array(blk)


class Pool:
    """Per-unit sums of every series used, the shared bootstrap counts K [B, U] and per-block sums."""

    def __init__(self):
        self.sums = {}
        self.K = None
        self.blk = None

    def add(self, name, arrays):
        n, s1, s2, blk = units_of(arrays)
        if self.blk is None:
            self.blk = blk
            u = len(n)
            rng = np.random.default_rng(SEED)
            idx = rng.integers(0, u, size=(B, u))
            self.K = np.zeros((B, u))
            for r in range(B):
                self.K[r] = np.bincount(idx[r], minlength=u)
        assert len(n) == len(self.blk) and np.array_equal(blk, self.blk), "unit structure differs"
        self.sums[name] = (n, s1, s2)

    def get(self, name, mode):
        """(n, S1, S2) pooled (mode 'point'), per bootstrap draw ('boot'), or per block ('fold')."""
        n, s1, s2 = self.sums[name]
        if mode == "point":
            return n.sum(), s1.sum(), s2.sum()
        if mode == "boot":
            return self.K @ n, self.K @ s1, self.K @ s2
        nb = len(BLOCKS)
        agg = lambda v: np.bincount(self.blk, weights=v, minlength=nb)  # noqa: E731
        return agg(n), agg(s1), agg(s2)


def sd_of(n, s1, s2):
    m = s1 / n
    return np.sqrt(np.maximum(s2 / n - m * m, 0.0))


def sharpe_of(n, s1, s2):
    return (s1 / n) / sd_of(n, s1, s2) * math.sqrt(PPY)


def line(pool, fn, names):
    """Point estimate, bootstrap 95% percentile interval, fold-level values and their 95% t interval of the
    statistic fn(*[(n, S1, S2) per name])."""
    point = float(fn(*[pool.get(x, "point") for x in names]))
    boot = np.asarray(fn(*[pool.get(x, "boot") for x in names]), float)
    fold = np.asarray(fn(*[pool.get(x, "fold") for x in names]), float)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    m, sd = float(fold.mean()), float(fold.std(ddof=1))
    half = float(stats.t.ppf(0.975, len(fold) - 1) * sd / math.sqrt(len(fold)))
    return {"point": point, "boot_lo": float(lo), "boot_hi": float(hi), "boot_sd": float(boot.std()),
            "fold_mean": m, "fold_lo": m - half, "fold_hi": m + half, "fold_values": fold.tolist(),
            "folds_positive": int((fold > 0).sum())}


def verdict(r, min_effect):
    if r["point"] >= min_effect and r["boot_lo"] > 0 and r["fold_lo"] > 0:
        return "PASS"
    if r["boot_hi"] < 0 and r["fold_hi"] < 0:
        return "REVERSED"
    return "not shown"


def d_sharpe(a, b):
    return sharpe_of(*a) - sharpe_of(*b)


def re_minus1(vt_g, bh_g):
    return sd_of(*bh_g) / sd_of(*vt_g) - 1.0


def re_diff(vt1, bh1, vt2, bh2):
    return sd_of(*bh1) / sd_of(*vt1) - sd_of(*bh2) / sd_of(*vt2)


def own_sharpe(a):
    return sharpe_of(*a)


def block_pnl_dd(arrays):
    pnl, dd = [], []
    for x in arrays:
        e = np.concatenate([[1.0], np.cumprod(1.0 + x)])
        pnl.append(float(e[-1] - 1.0))
        peak = np.maximum.accumulate(e)
        dd.append(float(np.max((peak - e) / peak)))
    return np.array(pnl), np.array(dd)


def tci(v):
    v = np.asarray(v, float)
    m, sd = float(v.mean()), float(v.std(ddof=1))
    half = float(stats.t.ppf(0.975, len(v) - 1) * sd / math.sqrt(len(v)))
    return {"mean": m, "lo": m - half, "hi": m + half}


def info_mean(key, field):
    """Mean over blocks of the seed mean of a cells.json field."""
    vals = []
    for b in BLOCKS:
        xs = [c[key][field] for c in CELLS if f"{c['set']}{c['fold']}" == b]
        vals.append(float(np.mean(xs)))
    return float(np.mean(vals)), vals


def main():
    pool = Pool()
    arr = {}
    for bt in BANDS:
        for c in COSTS:
            k = f"{bt}_{c}"
            arr[f"BH1|{k}|net"] = series(f"BH1|{k}|net")
            for s in SRCS:
                for kind in ("net", "gross", "pos"):
                    arr[f"VT-{s}|{k}|{kind}"] = series(f"VT-{s}|{k}|{kind}")
                for kind in ("net", "gross"):
                    arr[f"BHm-{s}|{k}|{kind}"] = series(f"BHm-{s}|{k}|{kind}")
    for name, a in arr.items():
        if not name.endswith("|pos"):
            pool.add("P1|" + name, a)
    pool2 = Pool()
    arr2 = {}
    for c in COSTS:
        for a in ("CQ-1", "CQ-net", "CQ-HAR", "CQm-net", "CQm-HAR", "BH"):
            arr2[f"{a}|{c}|net"] = series(f"{a}|{c}|net")
            pool2.add(f"P2|{a}|{c}|net", arr2[f"{a}|{c}|net"])
    pool2.K = pool.K                                   # the same draw for every arm (README "Noise" (a))
    assert np.array_equal(pool2.blk, pool.blk), "Part 1 and Part 2 day units differ"

    def p1(arm, k, kind):
        return f"P1|{arm}|{k}|{kind}"

    def p2(arm, c):
        return f"P2|{arm}|{c}|net"

    decided, desc = [], []

    def add(lst, id_, desc_, pool_, fn, names, min_key=None):
        r = line(pool_, fn, names)
        r.update(id=id_, comparison=desc_)
        if min_key:
            r["min_effect"] = MIN[min_key]
            r["verdict"] = verdict(r, MIN[min_key])
        lst.append(r)
        return r

    # ---- the 18 decided comparisons (band 0.10)
    for bt, lst in (("b10", decided), ("b25", desc)):
        sfx = "" if bt == "b10" else " [band 0.25]"
        mk = (lambda m: m) if bt == "b10" else (lambda m: None)
        for s in SRCS:
            add(lst, f"H1.{s}.RE{sfx}", f"RE(VT-{s}) - 1", pool, re_minus1,
                [p1(f"VT-{s}", f"{bt}_c0", "gross"), p1(f"BHm-{s}", f"{bt}_c0", "gross")], mk("RE"))
            for c in COSTS:
                add(lst, f"H1.{s}.S{c[1:]}{sfx}", f"Sharpe(VT-{s}) - Sharpe(BHm-{s}), cost {c[1:]} bps", pool, d_sharpe,
                    [p1(f"VT-{s}", f"{bt}_{c}", "net"), p1(f"BHm-{s}", f"{bt}_{c}", "net")], mk("S"))
        add(lst, f"H2.VT.RE{sfx}", "RE(VT-net) - RE(VT-HAR)", pool, re_diff,
            [p1("VT-net", f"{bt}_c0", "gross"), p1("BHm-net", f"{bt}_c0", "gross"),
             p1("VT-HAR", f"{bt}_c0", "gross"), p1("BHm-HAR", f"{bt}_c0", "gross")], mk("dRE"))
        for c in COSTS:
            add(lst, f"H2.VT.S{c[1:]}{sfx}", f"Sharpe(VT-net) - Sharpe(VT-HAR), cost {c[1:]} bps", pool, d_sharpe,
                [p1("VT-net", f"{bt}_{c}", "net"), p1("VT-HAR", f"{bt}_{c}", "net")], mk("S"))
    for c in COSTS:
        add(decided, f"H2.CQ.S{c[1:]}", f"Sharpe(CQ-net) - Sharpe(CQ-HAR), cost {c[1:]} bps", pool2, d_sharpe,
            [p2("CQ-net", c), p2("CQ-HAR", c)], "S")
    for c in COSTS:
        for s in ("net", "HAR"):
            add(decided, f"H3.{s}.S{c[1:]}", f"Sharpe(CQ-{s}) - Sharpe(CQm-{s}), cost {c[1:]} bps", pool2, d_sharpe,
                [p2(f"CQ-{s}", c), p2(f"CQm-{s}", c)], "S")
    order = ["H1.net.RE", "H1.HAR.RE", "H1.EWMA.RE", "H1.net.S0", "H1.HAR.S0", "H1.EWMA.S0", "H1.net.S10", "H1.HAR.S10",
             "H1.EWMA.S10", "H2.VT.RE", "H2.VT.S0", "H2.VT.S10", "H2.CQ.S0", "H2.CQ.S10", "H3.net.S0", "H3.HAR.S0",
             "H3.net.S10", "H3.HAR.S10"]
    decided.sort(key=lambda r: order.index(r["id"]))
    assert [r["id"] for r in decided] == order and len(decided) == 18

    # ---- descriptive lines (not decided)
    for bt in BANDS:
        sfx = "" if bt == "b10" else " [band 0.25]"
        add(desc, f"D.HARvsEWMA.RE{sfx}", "RE(VT-HAR) - RE(VT-EWMA)", pool, re_diff,
            [p1("VT-HAR", f"{bt}_c0", "gross"), p1("BHm-HAR", f"{bt}_c0", "gross"),
             p1("VT-EWMA", f"{bt}_c0", "gross"), p1("BHm-EWMA", f"{bt}_c0", "gross")])
        for c in COSTS:
            add(desc, f"D.HARvsEWMA.S{c[1:]}{sfx}", f"Sharpe(VT-HAR) - Sharpe(VT-EWMA), cost {c[1:]} bps", pool,
                d_sharpe, [p1("VT-HAR", f"{bt}_{c}", "net"), p1("VT-EWMA", f"{bt}_{c}", "net")])
    for c in COSTS:
        for s in ("net", "HAR"):
            add(desc, f"D.CQ-{s}vsCQ-1.S{c[1:]}", f"Sharpe(CQ-{s}) - Sharpe(CQ-1), cost {c[1:]} bps", pool2, d_sharpe,
                [p2(f"CQ-{s}", c), p2("CQ-1", c)])

    # ---- each arm's own numbers
    arms = []
    for bt in BANDS:
        for c in COSTS:
            k = f"{bt}_{c}"
            days = 14610 / DAY
            for a in [f"VT-{s}" for s in SRCS] + [f"BHm-{s}" for s in SRCS] + ["BH1"]:
                r = line(pool, own_sharpe, [p1(a, k, "net")])
                pnl, dd = block_pnl_dd(arr[f"{a}|{k}|net"])
                row = {"part": 1, "arm": a, "band": float(bt[1:]) / 100, "cost_bps": int(c[1:]), "sharpe": r,
                       "pnl_sum": float(pnl.sum()), "pnl_block": tci(pnl), "pnl_blocks": pnl.tolist(),
                       "maxdd_mean": float(dd.mean()), "maxdd_worst": float(dd.max()), "maxdd_blocks": dd.tolist()}
                key = f"{a}|{k}"
                if a.startswith("VT-"):
                    row["mean_exposure"] = float(np.mean(np.concatenate(arr[f"{a}|{k}|pos"])))
                    row["turnover_per_day"] = info_mean(key, "turnover")[0] / days
                    row["rebalances_per_day"] = info_mean(key, "n_rebalances")[0] / days
                    row["cap_share"] = info_mean(key, "cap_share")[0]
                    row["min_target"] = float(min(c_[key]["min_target"] for c_ in CELLS))
                else:
                    row["mean_exposure"] = info_mean(key, "mean_exposure")[0]
                    row["turnover_per_day"] = info_mean(key, "turnover")[0] / days
                arms.append(row)
    for c in COSTS:
        days = 14851 / DAY
        for a in ("CQ-1", "CQ-net", "CQ-HAR", "CQm-net", "CQm-HAR", "BH"):
            r = line(pool2, own_sharpe, [p2(a, c)])
            pnl, dd = block_pnl_dd(arr2[f"{a}|{c}|net"])
            row = {"part": 2, "arm": a, "cost_bps": int(c[1:]), "sharpe": r, "pnl_sum": float(pnl.sum()),
                   "pnl_block": tci(pnl), "pnl_blocks": pnl.tolist(), "maxdd_mean": float(dd.mean()),
                   "maxdd_worst": float(dd.max()), "maxdd_blocks": dd.tolist()}
            if a != "BH":
                key = f"{a}|{c}"
                row["turnover_per_day"] = info_mean(key, "turnover")[0] / days
                row["mean_size"] = info_mean(key, "mean_size")[0]
                if a in ("CQ-1", "CQ-net", "CQ-HAR"):
                    row["trades_per_day"] = info_mean(key, "n_trades")[0] / days
                if a in ("CQ-net", "CQ-HAR"):
                    row["cap_share"] = info_mean(key, "cap_share")[0]
            arms.append(row)

    # ---- paired P&L and drawdown differences (fold-level t), the material line
    pairs = []
    for bt in BANDS:
        for c in COSTS:
            k = f"{bt}_{c}"
            for s in SRCS:
                pv, dv = block_pnl_dd(arr[f"VT-{s}|{k}|net"])
                pb, db = block_pnl_dd(arr[f"BHm-{s}|{k}|net"])
                pairs.append({"pair": f"VT-{s} - BHm-{s}", "band": float(bt[1:]) / 100, "cost_bps": int(c[1:]),
                              "pnl_diff_block": tci(pv - pb), "pnl_diff_sum": float((pv - pb).sum()),
                              "maxdd_diff_block": tci(dv - db), "folds_dd_lower": int((dv < db).sum())})
    for c in COSTS:
        for s in ("net", "HAR"):
            pv, dv = block_pnl_dd(arr2[f"CQ-{s}|{c}|net"])
            pb, db = block_pnl_dd(arr2[f"CQm-{s}|{c}|net"])
            pairs.append({"pair": f"CQ-{s} - CQm-{s}", "cost_bps": int(c[1:]), "pnl_diff_block": tci(pv - pb),
                          "pnl_diff_sum": float((pv - pb).sum()), "maxdd_diff_block": tci(dv - db),
                          "folds_dd_lower": int((dv < db).sum())})

    # ---- nulls (descriptive, cost 0)
    nulls = None
    if (HERE / "nulls.json").exists():
        N = json.load(open(HERE / "nulls.json", encoding="utf-8"))
        nulls = {}
        for a in ("VT-net", "VT-HAR", "VT-EWMA", "CQ-1", "CQ-net", "CQ-HAR"):
            per_block = []
            for b in BLOCKS:
                xs = [r[a]["percentile_sharpe_net"] for r in N if f"{r['set']}{r['fold']}" == b and a in r]
                per_block.append(float(np.mean(xs)))
            v = np.array(per_block)
            nulls[a] = {"percentile_sharpe_by_block": per_block, "mean": tci(v),
                        "blocks_above_p95": int((v >= 95).sum()), "blocks_below_p05": int((v <= 5).sum())}

    seed_spread = seed_spread_b()
    git = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    blocks = []
    for b in BLOCKS:
        c0 = next(c for c in CELLS if f"{c['set']}{c['fold']}" == b)
        blocks.append({"block": b, "seeds": SEEDS[b], "oos_first": c0["oos_first"], "oos_last": c0["oos_last"],
                       "active_first_part1": c0["active_first"], "n_oos": c0["n_oos"],
                       "run_ids": [c["run_id"] for c in CELLS if f"{c['set']}{c['fold']}" == b],
                       "direction_signal": {f"s{c['seed']}": c["direction_signal"] for c in CELLS
                                            if f"{c['set']}{c['fold']}" == b}})
    res = {"pass_rule_commit": PASS_RULE_COMMIT, "code_head": git.stdout.strip(), "bootstrap": {"B": B, "seed": SEED,
           "unit_bars": DAY, "units": int(len(pool.blk))}, "min_effects": MIN, "blocks": blocks,
           "decided": decided, "descriptive": desc, "arms": arms, "pairs": pairs, "nulls": nulls,
           "seed_spread_set_b": seed_spread,
           "checks_all_ok": json.load(open(HERE / "checks.json", encoding="utf-8"))["all_ok"]}
    json.dump(res, open(HERE / "results.json", "w", encoding="utf-8"), indent=1)
    write_tables(res)


def _stat_on(arrays_by_name, fn, names):
    """fn on whole-array (n, S1, S2) of single arrays (one block, one seed)."""
    def nss(x):
        return float(len(x)), float(x.sum()), float((x * x).sum())
    return float(fn(*[nss(arrays_by_name[x]) for x in names]))


def seed_spread_b():
    """Set B, per block and seed (not averaged): the network-dependent decided lines at cost 0, band 0.10; the pooled
    within-block sd across seeds against the sd across the 5 blocks of the seed means (README: the seed spread)."""
    spec = {"H1.net.RE": (re_minus1, ["VT-net|b10_c0|gross", "BHm-net|b10_c0|gross"]),
            "H1.net.S0": (d_sharpe, ["VT-net|b10_c0|net", "BHm-net|b10_c0|net"]),
            "H2.VT.RE": (re_diff, ["VT-net|b10_c0|gross", "BHm-net|b10_c0|gross", "VT-HAR|b10_c0|gross",
                                   "BHm-HAR|b10_c0|gross"]),
            "H2.VT.S0": (d_sharpe, ["VT-net|b10_c0|net", "VT-HAR|b10_c0|net"]),
            "H2.CQ.S0": (d_sharpe, ["CQ-net|c0|net", "CQ-HAR|c0|net"]),
            "H3.net.S0": (d_sharpe, ["CQ-net|c0|net", "CQm-net|c0|net"]),
            "H3.HAR.S0": (d_sharpe, ["CQ-HAR|c0|net", "CQm-HAR|c0|net"])}
    out = {}
    for id_, (fn, names) in spec.items():
        per = {}
        for b in [x for x in BLOCKS if x.startswith("B")]:
            per[b] = [_stat_on({n: Z[f"{b}|s{s}|{n}"] for n in names}, fn, names) for s in SEEDS[b]]
        within = float(np.sqrt(np.mean([np.var(v, ddof=1) for v in per.values()])))
        across = float(np.std([np.mean(v) for v in per.values()], ddof=1))
        out[id_] = {"per_block_seed_values": per, "within_block_seed_sd": within, "across_block_sd_of_seed_means": across}
    return out


def f(x, p=3):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:+.{p}f}"


def write_tables(res):
    L = [f"# vol_sizing_s1 tables (pass rule {res['pass_rule_commit']}; code {res['code_head']}; "
         f"bootstrap B={res['bootstrap']['B']} over {res['bootstrap']['units']} day units; fold t over 14 blocks)", "",
         "## The 18 decided comparisons (band 0.10)", "",
         "| id | comparison | point | 95% day bootstrap | fold mean [95% t] | folds > 0 | min | verdict |",
         "|---|---|---|---|---|---|---|---|"]
    for r in res["decided"]:
        L.append(f"| {r['id']} | {r['comparison']} | {f(r['point'])} | [{f(r['boot_lo'])}, {f(r['boot_hi'])}] | "
                 f"{f(r['fold_mean'])} [{f(r['fold_lo'])}, {f(r['fold_hi'])}] | {r['folds_positive']}/14 | "
                 f"{r['min_effect']:+.2f} | **{r['verdict']}** |")
    L += ["", "## Descriptive lines (not decided)", "",
          "| id | comparison | point | 95% day bootstrap | fold mean [95% t] | folds > 0 |", "|---|---|---|---|---|---|"]
    for r in res["descriptive"]:
        L.append(f"| {r['id']} | {r['comparison']} | {f(r['point'])} | [{f(r['boot_lo'])}, {f(r['boot_hi'])}] | "
                 f"{f(r['fold_mean'])} [{f(r['fold_lo'])}, {f(r['fold_hi'])}] | {r['folds_positive']}/14 |")
    L += ["", "## Arms (pooled net Sharpe with the day bootstrap; P&L = sum of the 14 block returns; drawdown per block)",
          "", "| part | arm | band | cost | Sharpe [95% boot] | P&L sum | P&L per block [95% t] | max DD mean / worst | "
          "exposure or size | turnover/day | rebal. or trades/day | cap share |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def opt(x, fmt):
        return "" if x is None else format(x, fmt)

    for a in res["arms"]:
        s, pb = a["sharpe"], a["pnl_block"]
        exposure = opt(a.get("mean_exposure", a.get("mean_size")), ".3f")
        turnover = opt(a.get("turnover_per_day"), ".3f")
        activity = opt(a.get("rebalances_per_day", a.get("trades_per_day")), ".2f")
        cap = opt(a.get("cap_share"), ".3f")
        L.append(f"| {a['part']} | {a['arm']} | {a.get('band', '')} | {a['cost_bps']} | {s['point']:+.2f} "
                 f"[{s['boot_lo']:+.2f}, {s['boot_hi']:+.2f}] | {100 * a['pnl_sum']:+.2f}% | "
                 f"{100 * pb['mean']:+.2f}% [{100 * pb['lo']:+.2f}, {100 * pb['hi']:+.2f}] | "
                 f"{100 * a['maxdd_mean']:.2f}% / {100 * a['maxdd_worst']:.2f}% | {exposure} | {turnover} | "
                 f"{activity} | {cap} |")
    L += ["", "## Paired P&L and drawdown differences (fold-level t over 14 blocks)", "",
          "| pair | band | cost | P&L diff per block [95% t] | P&L diff sum | max DD diff per block [95% t] | blocks with lower DD |",
          "|---|---|---|---|---|---|---|"]
    for p in res["pairs"]:
        a, d = p["pnl_diff_block"], p["maxdd_diff_block"]
        L.append(f"| {p['pair']} | {p.get('band', '')} | {p['cost_bps']} | {100 * a['mean']:+.3f}% [{100 * a['lo']:+.3f}, "
                 f"{100 * a['hi']:+.3f}] | {100 * p['pnl_diff_sum']:+.2f}% | {100 * d['mean']:+.3f}% [{100 * d['lo']:+.3f}, "
                 f"{100 * d['hi']:+.3f}] | {p['folds_dd_lower']}/14 |")
    if res["nulls"]:
        L += ["", "## Nulls at cost 0 (descriptive): the arm's net-Sharpe percentile in its null, per block", "",
              "| arm | null | mean percentile [95% t] | blocks >= p95 | blocks <= p5 | per block |", "|---|---|---|---|---|---|"]
        for a, v in res["nulls"].items():
            kind = "timing (circular shift)" if a.startswith("VT") else "size-matched random entries"
            m = v["mean"]
            L.append(f"| {a} | {kind} | {m['mean']:.1f} [{m['lo']:.1f}, {m['hi']:.1f}] | {v['blocks_above_p95']} | "
                     f"{v['blocks_below_p05']} | {' '.join(f'{x:.0f}' for x in v['percentile_sharpe_by_block'])} |")
    L += ["", "## Per block: the decided comparisons' fold-level values (blocks " + " ".join(BLOCKS) + ")", ""]
    for r in res["decided"]:
        L.append(f"- {r['id']}: " + " ".join(f"{x:+.3f}" for x in r["fold_values"]))
    L += ["", "## Seed spread on set B (cost 0, band 0.10; per block the values of seeds 0, 1, 2)", "",
          "| id | within-block seed sd | across-block sd of seed means | per block |", "|---|---|---|---|"]
    for id_, v in res["seed_spread_set_b"].items():
        per = "; ".join(f"{b}: " + "/".join(f"{x:+.3f}" for x in xs) for b, xs in v["per_block_seed_values"].items())
        L.append(f"| {id_} | {v['within_block_seed_sd']:.3f} | {v['across_block_sd_of_seed_means']:.3f} | {per} |")
    L += ["", "## Blocks", ""]
    for b in res["blocks"]:
        L.append(f"- {b['block']} seeds {b['seeds']}: OOS {b['oos_first']} .. {b['oos_last']} (Part 1 from "
                 f"{b['active_first_part1']}); D-066 direction_signal {b['direction_signal']}")
    (HERE / "tables.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()
