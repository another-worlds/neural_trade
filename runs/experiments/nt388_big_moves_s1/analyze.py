"""nt388_big_moves_s1: statistics, noise and the pass rule (README "Metrics", "Noise", "The pass rule", "Reported,
not decided").

Reads <scratch>/cells/*.npz (run_screen.py), cells.json, checks.json, checks5.json and nulls.json when present.
Writes results.json and tables.txt next to this file. Every number is computed here from the per-bar returns and
the trade tables; nothing is typed by hand.
"""
import json
import math
import subprocess

import numpy as np
from scipy import stats

import nt388_lib as L

PPY = 525_600
DAY = 1440
B = 10_000
BOOT_SEED = 388
FLIP_SEED = 3881
N_FLIP = 10_000
MIN = {"C1": 20.0, "C2": 0.20}
BLOCKS = L.BLOCKS
PRIMARY = L.tag(L.Q_PRIMARY, L.H_PRIMARY)
GRID = [L.tag(q, h) for h in L.HS for q in L.QS]

CELLS = json.load(open(L.HERE / "cells.json", encoding="utf-8"))
SEEDS = {b: sorted(c["seed"] for c in CELLS if f"{c['set']}{c['fold']}" == b) for b in BLOCKS}
NBARS = {b: next(c["n_oos"] for c in CELLS if f"{c['set']}{c['fold']}" == b) for b in BLOCKS}
UPB = {b: math.ceil(NBARS[b] / DAY) for b in BLOCKS}            # units per block
OFF = dict(zip(BLOCKS, np.cumsum([0] + [UPB[b] for b in BLOCKS])[:-1]))
U = int(sum(UPB.values()))
UBLK = np.concatenate([[i] * UPB[b] for i, b in enumerate(BLOCKS)])
UBARS = np.concatenate([[min(DAY, NBARS[b] - j * DAY) for j in range(UPB[b])] for b in BLOCKS]).astype(float)
DAYS = sum(NBARS.values()) / DAY


def make_K():
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, U, size=(B, U))
    K = np.zeros((B, U))
    for r in range(B):
        K[r] = np.bincount(idx[r], minlength=U)
    return K


K = make_K()


# ------------------------------------------------------------------ loading: per-bar series and trades
def load_all():
    """SER[name] = {"u": [U, 3] (bars, sum, sum of squares) per day unit, "tr": [14] block total returns,
    "dd": [14] block max drawdowns} of the seed-averaged per-bar series; TRD[arm|setting] = [k, 7] trades
    (block, unit, weight, e bps, R bps, side, EOW); SEEDTRD for the per-seed spread."""
    ser, trd, seed_trd, seed_ser = {}, {}, {}, {}
    for i, b in enumerate(BLOCKS):
        files = [np.load(L.SCRATCH / "cells" / f"{b}_s{s}.npz") for s in SEEDS[b]]
        w = 1.0 / len(files)
        names = [k[2:] for k in files[0].files if k.startswith("R|")]
        for nm in names:
            xs = [f["R|" + nm] for f in files]
            x = np.mean(np.stack(xs, 0), 0)
            d = ser.setdefault(nm, {"u": np.zeros((U, 3)), "tr": np.zeros(len(BLOCKS)), "dd": np.zeros(len(BLOCKS))})
            for j in range(UPB[b]):
                c = x[j * DAY:(j + 1) * DAY]
                d["u"][OFF[b] + j] = (len(c), c.sum(), (c * c).sum())
            e = np.concatenate([[1.0], np.cumprod(1.0 + x)])
            d["tr"][i] = e[-1] - 1.0
            peak = np.maximum.accumulate(e)
            d["dd"][i] = np.max((peak - e) / peak)
            if b.startswith("B") and nm.split("|")[0] in ("H-NET", "N-NET") and nm.split("|")[1] == PRIMARY:
                seed_ser[(nm, b)] = [float(_sharpe_arr(xx)) for xx in xs]
        tnames = [k[2:] for k in files[0].files if k.startswith("T|")]
        for nm in tnames:
            rows = []
            for s, f in zip(SEEDS[b], files):
                t = f["T|" + nm]
                if len(t):
                    unit = OFF[b] + (t[:, 0].astype(int) // DAY)
                    rows.append(np.column_stack([np.full(len(t), i), unit, np.full(len(t), w), 1e4 * t[:, 3],
                                                 1e4 * t[:, 4], t[:, 2], t[:, 5]]))
                    if b.startswith("B"):
                        seed_trd[(nm, b, s)] = 1e4 * t[:, 3]
                elif b.startswith("B"):
                    seed_trd[(nm, b, s)] = np.zeros(0)
            if rows:
                trd.setdefault(nm, []).append(np.concatenate(rows, 0))
        for f in files:
            f.close()
    trd = {k: np.concatenate(v, 0) for k, v in trd.items()}
    return ser, trd, seed_trd, seed_ser


def _sharpe_arr(x):
    sd = x.std()
    return x.mean() / sd * math.sqrt(PPY) if sd > 0 else 0.0


# ------------------------------------------------------------------ statistics
def sharpe_of(n, s1, s2):
    n = np.asarray(n, float)
    m = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - m * m, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sd > 0, m / np.where(sd > 0, sd, 1.0) * math.sqrt(PPY), 0.0)
    return out


def views(u):
    """(point, boot, fold) triples (n, S1, S2) of a [U, 3] unit table."""
    point = tuple(u.sum(0))
    boot = tuple(K @ u[:, k] for k in range(3))
    fold = tuple(np.bincount(UBLK, weights=u[:, k], minlength=len(BLOCKS)) for k in range(3))
    return point, boot, fold


def tci(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) < 2:
        return {"mean": float(v.mean()) if len(v) else float("nan"), "lo": float("nan"), "hi": float("nan"), "n": len(v)}
    m, sd = float(v.mean()), float(v.std(ddof=1))
    half = float(stats.t.ppf(0.975, len(v) - 1) * sd / math.sqrt(len(v)))
    return {"mean": m, "lo": m - half, "hi": m + half, "n": len(v)}


def pack(point, boot, fold):
    boot = np.asarray(boot, float)
    fold = np.asarray(fold, float)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    t = tci(fold)
    return {"point": float(point), "boot_lo": float(lo), "boot_hi": float(hi), "fold_mean": t["mean"],
            "fold_lo": t["lo"], "fold_hi": t["hi"], "fold_n": t["n"],
            "fold_values": [float(x) if np.isfinite(x) else None for x in fold],
            "folds_positive": int(np.sum(fold[np.isfinite(fold)] > 0))}


def sharpe_line(ser, names, fn):
    """fn(*[(n, S1, S2) per name]) at the point, per bootstrap draw and per block."""
    vs = [views(ser[nm]["u"]) for nm in names]
    return pack(*(fn(*[v[k] for v in vs]) for k in range(3)))


def d_sharpe(a, b):
    return sharpe_of(*a) - sharpe_of(*b)


def own_sharpe(a):
    return sharpe_of(*a)


def trade_sums(t, col, transform=None):
    """Per unit (weighted sum of the column, weighted count) of a trade table."""
    v = t[:, col] if transform is None else transform(t)
    s = np.bincount(t[:, 1].astype(int), weights=t[:, 2] * v, minlength=U)
    nn = np.bincount(t[:, 1].astype(int), weights=t[:, 2], minlength=U)
    return s, nn


def ratio_line(s, nn):
    """A trade-weighted mean (sum s / sum n) with the day bootstrap and the fold-level t (blocks without a trade out)."""
    point = s.sum() / nn.sum() if nn.sum() > 0 else float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = (K @ s) / (K @ nn)
        sb = np.bincount(UBLK, weights=s, minlength=len(BLOCKS))
        nb = np.bincount(UBLK, weights=nn, minlength=len(BLOCKS))
        fold = np.where(nb > 0, sb / np.where(nb > 0, nb, 1.0), np.nan)
    return pack(point, boot, fold)


def diff_ratio_line(sa, na, sb_, nb_):
    with np.errstate(divide="ignore", invalid="ignore"):
        point = sa.sum() / na.sum() - sb_.sum() / nb_.sum()
        boot = (K @ sa) / (K @ na) - (K @ sb_) / (K @ nb_)
        fa = np.bincount(UBLK, weights=sa, minlength=len(BLOCKS)) / np.bincount(UBLK, weights=na, minlength=len(BLOCKS))
        fb = np.bincount(UBLK, weights=sb_, minlength=len(BLOCKS)) / np.bincount(UBLK, weights=nb_,
                                                                                minlength=len(BLOCKS))
    return pack(point, boot, fa - fb)


def edge_stats(t):
    """E and its decomposition for one trade table (bps)."""
    if t is None or not len(t):
        return None
    out = {}
    out["E"] = ratio_line(*trade_sums(t, 3))
    out["ceiling"] = ratio_line(*trade_sums(t, 4, lambda x: np.abs(x[:, 4])))
    out["long_twin"] = ratio_line(*trade_sums(t, 4))
    out["hit_rate"] = ratio_line(*trade_sums(t, 3, lambda x: (x[:, 3] > 0).astype(float)))
    out["long_share"] = ratio_line(*trade_sums(t, 5, lambda x: (x[:, 5] > 0).astype(float)))
    nn = trade_sums(t, 3)[1]
    boot_tpd = (K @ nn) / ((K @ UBARS) / DAY)
    per_block_days = np.array([NBARS[b] / DAY for b in BLOCKS])
    out["trades_per_day"] = pack(nn.sum() / DAYS, boot_tpd,
                                 np.bincount(UBLK, weights=nn, minlength=len(BLOCKS)) / per_block_days)
    out["n_trades_weighted"] = float(nn.sum())
    out["n_trades_raw"] = int(len(t))
    out["share_eow"] = float(np.sum(t[:, 2] * t[:, 6]) / np.sum(t[:, 2]))
    out["breakeven_cost_per_side_bps"] = out["E"]["point"] / 2.0
    out["e_quantiles_bps"] = {str(p): float(np.quantile(t[:, 3], p)) for p in (0.05, 0.25, 0.5, 0.75, 0.95)}
    return out


def sign_flip(t, E):
    """The share of 10,000 fair-coin side assignments of the arm's own trades with an edge at least E."""
    rng = np.random.default_rng(FLIP_SEED)
    w, e = t[:, 2], t[:, 3]
    ge = 0
    for _ in range(N_FLIP // 1000):
        eps = rng.integers(0, 2, size=(1000, len(e)), dtype=np.int8) * 2 - 1
        draws = (eps * (w * e)[None, :]).sum(1) / w.sum()
        ge += int(np.sum(draws >= E - 1e-12))
    return ge / N_FLIP


def strict(x):
    """A copy with every NaN or infinite float as None (strict JSON)."""
    if isinstance(x, dict):
        return {k: strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def verdict(r, min_effect):
    if r["point"] >= min_effect and r["boot_lo"] > 0 and r["fold_lo"] > 0:
        return "PASS"
    if r["boot_hi"] < 0 and r["fold_hi"] < 0:
        return "REVERSED"
    return "not shown"


def run_info(key, field, agg="mean"):
    """Per block, the seed mean of a cells.json run field; returns (mean over blocks, per block)."""
    vals = []
    for b in BLOCKS:
        xs = [c["runs"][key][field] for c in CELLS if f"{c['set']}{c['fold']}" == b and key in c["runs"]]
        vals.append(float(np.mean(xs)) if xs else float("nan"))
    return float(np.nanmean(vals)), vals


# ------------------------------------------------------------------ main
def main():
    ser, trd, seed_trd, seed_ser = load_all()
    res = {"pass_rule_commit": L.PASS_RULE_COMMIT,
           "code_head": subprocess.run(["git", "-C", str(L.HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                                       text=True).stdout.strip(),
           "bootstrap": {"B": B, "seed": BOOT_SEED, "unit_bars": DAY, "units": U}, "days": DAYS, "min_effects": MIN,
           "checks_all_ok": json.load(open(L.HERE / "checks.json", encoding="utf-8"))["all_ok"],
           "checks5": json.load(open(L.HERE / "checks5.json", encoding="utf-8"))}

    # ---- the 12 decided comparisons
    decided = []
    for arm in L.ARMS:
        es = edge_stats(trd.get(f"{arm}|{PRIMARY}"))
        r = dict(es["E"]) if es else {"point": float("nan"), "boot_lo": float("nan"), "boot_hi": float("nan"),
                                       "fold_lo": float("nan"), "fold_hi": float("nan"), "fold_n": 0}
        r.update(id=f"C1.{arm}", comparison=f"E({arm}), gross edge per round trip, bps", min_effect=MIN["C1"])
        r["verdict"] = verdict(r, MIN["C1"]) if es else "no trades"
        decided.append(r)
        r2 = sharpe_line(ser, [f"{arm}|{PRIMARY}|c10", f"BHf:{arm}|{PRIMARY}|c10"], d_sharpe)
        r2.update(id=f"C2.{arm}", comparison=f"Sharpe({arm}, 10 bps) - Sharpe(BHf, 10 bps)", min_effect=MIN["C2"])
        r2["verdict"] = verdict(r2, MIN["C2"])
        decided.append(r2)
    res["decided"] = decided
    res["leads"] = [a for a in L.ARMS if all(d["verdict"] == "PASS" for d in decided if d["id"].endswith("." + a))]

    # ---- per arm: the edge, its decomposition, Sharpe, P&L, drawdown, exposure, nulls
    nulls = None
    if (L.HERE / "nulls.json").exists():
        nulls = json.load(open(L.HERE / "nulls.json", encoding="utf-8"))
    arms = {}
    for arm in list(L.ARMS) + list(L.EXTRAS):
        t = trd.get(f"{arm}|{PRIMARY}")
        es = edge_stats(t)
        row = {"edge": es}
        if es:
            row["sign_flip_share_ge_E"] = sign_flip(t, es["E"]["point"])
        for c in ("c0", "c10"):
            nm = f"{arm}|{PRIMARY}|{c}"
            row[f"sharpe_{c}"] = sharpe_line(ser, [nm], own_sharpe)
            row[f"pnl_sum_{c}"] = float(ser[nm]["tr"].sum())
            row[f"pnl_block_{c}"] = tci(ser[nm]["tr"])
            row[f"pnl_blocks_{c}"] = ser[nm]["tr"].tolist()
            row[f"maxdd_mean_{c}"] = float(ser[nm]["dd"].mean())
            row[f"maxdd_worst_{c}"] = float(ser[nm]["dd"].max())
            row[f"exposure_{c}"] = run_info(f"{arm}|{PRIMARY}|{c}", "exposure")[0]
            if arm in L.ARMS:
                bn = f"BHf:{arm}|{PRIMARY}|{c}"
                row[f"bhf_sharpe_{c}"] = sharpe_line(ser, [bn], own_sharpe)
                row[f"bhf_pnl_sum_{c}"] = float(ser[bn]["tr"].sum())
                row[f"bhf_maxdd_mean_{c}"] = float(ser[bn]["dd"].mean())
                row[f"bhf_size_{c}"] = run_info(f"BHf:{arm}|{PRIMARY}|{c}", "size")[0]
                row[f"dS_vs_bhf_{c}"] = sharpe_line(ser, [nm, bn], d_sharpe)
                pnl_d = ser[nm]["tr"] - ser[bn]["tr"]
                row[f"pnl_minus_bhf_block_{c}"] = tci(pnl_d)
                if nulls:
                    # A cell without a trade has no null (random_same_frequency returns n_seeds 0 and no
                    # percentiles): that block is left out of the null's lines, and the count is stated.
                    def num(v):
                        return float(v) if v is not None else float("nan")

                    def seed_mean(xs):
                        xs = [x for x in xs if math.isfinite(x)]
                        return float(np.mean(xs)) if xs else float("nan")

                    per_s, per_g, per_r = [], [], []
                    for b in BLOCKS:
                        recs = [r_[f"{arm}|{c}"] for r_ in nulls if f"{r_['set']}{r_['fold']}" == b and f"{arm}|{c}" in r_]
                        per_s.append(seed_mean([num(x.get("percentile_sharpe_net")) for x in recs]))
                        per_g.append(seed_mean([num(x.get("percentile_gross_return")) for x in recs]))
                        per_r.append(seed_mean([num(x.get("random_mean_total_return")) for x in recs]))
                    row[f"null_{c}"] = {"pct_sharpe_by_block": per_s, "pct_sharpe": tci(per_s),
                                        "pct_gross_by_block": per_g, "pct_gross": tci(per_g),
                                        "blocks_without_null": [b for b, v in zip(BLOCKS, per_s) if not math.isfinite(v)],
                                        "random_mean_pnl_sum": float(np.nansum(per_r)),
                                        "blocks_ge_p95_sharpe": int(np.sum(np.array(per_s) >= 95)),
                                        "blocks_le_p05_sharpe": int(np.sum(np.array(per_s) <= 5))}
        arms[arm] = row
    res["arms"] = arms

    # ---- references
    refs = {}
    for nm in ("BH1|ref", "CQ-1|ref"):
        r = {}
        for c in ("c0", "c10"):
            r[f"sharpe_{c}"] = sharpe_line(ser, [f"{nm}|{c}"], own_sharpe)
            r[f"pnl_sum_{c}"] = float(ser[f"{nm}|{c}"]["tr"].sum())
            r[f"pnl_block_{c}"] = tci(ser[f"{nm}|{c}"]["tr"])
            r[f"maxdd_mean_{c}"] = float(ser[f"{nm}|{c}"]["dd"].mean())
            r[f"maxdd_worst_{c}"] = float(ser[f"{nm}|{c}"]["dd"].max())
        refs[nm.split("|")[0]] = r
    refs["CQ-1"]["edge"] = edge_stats(trd["CQ-1|ref"])
    res["references"] = refs

    # ---- paired edge differences (same day draws)
    pairs = []
    for a, b_ in (("H-NET", "H-LONG"), ("H-REV", "H-LONG"), ("H-BRK", "H-LONG"), ("N-NET", "H-NET"),
                  ("R-REV", "H-REV"), ("H-NETm", "H-LONG"), ("H-REVa", "H-LONG"), ("H-NET", "H-NETm"),
                  ("H-REV", "H-REVa")):
        ta, tb = trd.get(f"{a}|{PRIMARY}"), trd.get(f"{b_}|{PRIMARY}")
        if ta is None or tb is None:
            continue
        r = diff_ratio_line(*trade_sums(ta, 3), *trade_sums(tb, 3))
        r.update(id=f"{a} - {b_}")
        pairs.append(r)
    res["edge_pairs"] = pairs

    # ---- the grid (descriptive)
    grid = []
    for arm in L.ARMS:
        for tg in GRID:
            t = trd.get(f"{arm}|{tg}")
            es = edge_stats(t)
            row = {"arm": arm, "setting": tg, "decided": tg == PRIMARY}
            if es:
                row.update(E=es["E"], ceiling=es["ceiling"]["point"], long_twin=es["long_twin"]["point"],
                           trades_per_day=es["trades_per_day"]["point"], hit_rate=es["hit_rate"]["point"],
                           n_trades_weighted=es["n_trades_weighted"])
            for c in ("c0", "c10"):
                nm = f"{arm}|{tg}|{c}"
                s = sharpe_line(ser, [nm], own_sharpe)
                row[f"sharpe_{c}"] = {k: s[k] for k in ("point", "boot_lo", "boot_hi")}
                row[f"pnl_sum_{c}"] = float(ser[nm]["tr"].sum())
                row[f"maxdd_mean_{c}"] = float(ser[nm]["dd"].mean())
            grid.append(row)
    res["grid"] = grid

    # ---- gate rates and lines (from cells.json): realised OOS share of gated bars, mean over blocks
    rates = {}
    for src in ("HAR", "NET", "RV"):
        for q in L.QS:
            qk = f"{src}|q{int(round(q * 1000)):03d}"
            per = []
            for b in BLOCKS:
                per.append(float(np.mean([c["gate_rate_oos"][qk] for c in CELLS if f"{c['set']}{c['fold']}" == b])))
            rates[qk] = {"mean": float(np.mean(per)), "min": float(np.min(per)), "max": float(np.max(per)),
                         "by_block": per}
    res["gate_rates_oos"] = rates

    # ---- seed spread on set B (NET arms, primary): E and the c0 Sharpe per seed
    spread = {}
    for arm in ("H-NET", "N-NET"):
        per_e, per_s = {}, {}
        for b in [x for x in BLOCKS if x.startswith("B")]:
            per_e[b] = [float(np.mean(seed_trd[(f"{arm}|{PRIMARY}", b, s)])) if len(seed_trd[(f"{arm}|{PRIMARY}", b, s)])
                        else float("nan") for s in SEEDS[b]]
            per_s[b] = seed_ser.get((f"{arm}|{PRIMARY}|c0", b))
        spread[arm] = {"E_by_block_seed": per_e, "sharpe_c0_by_block_seed": per_s,
                       "E_within_block_seed_sd": float(np.sqrt(np.nanmean([np.nanvar(v, ddof=1) for v in per_e.values()]))),
                       "E_across_block_sd_of_seed_means": float(np.nanstd([np.nanmean(v) for v in per_e.values()], ddof=1))}
    res["seed_spread_set_b"] = spread
    res["blocks"] = [{"block": b, "seeds": SEEDS[b],
                      "oos_first": next(c["oos_first"] for c in CELLS if f"{c['set']}{c['fold']}" == b),
                      "oos_last": next(c["oos_last"] for c in CELLS if f"{c['set']}{c['fold']}" == b),
                      "run_ids": [c["run_id"] for c in CELLS if f"{c['set']}{c['fold']}" == b],
                      "direction_signal": {f"s{c['seed']}": c["direction_signal"] for c in CELLS
                                           if f"{c['set']}{c['fold']}" == b}} for b in BLOCKS]
    json.dump(strict(res), open(L.HERE / "results.json", "w", encoding="utf-8"), indent=1, allow_nan=False)
    write_tables(res)


def f(x, p=2):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:+.{p}f}"


def write_tables(res):
    T = [f"# nt388_big_moves_s1 tables (pass rule {res['pass_rule_commit']}; code {res['code_head']}; bootstrap "
         f"B={res['bootstrap']['B']} over {res['bootstrap']['units']} day units; fold t over the 14 blocks)", "",
         "## The 12 decided comparisons (q = 5%, H = 15)", "",
         "| id | comparison | point | 95% day bootstrap | fold mean [95% t] (n) | blocks > 0 | min | verdict |",
         "|---|---|---|---|---|---|---|---|"]
    for r in res["decided"]:
        T.append(f"| {r['id']} | {r['comparison']} | {f(r['point'])} | [{f(r['boot_lo'])}, {f(r['boot_hi'])}] | "
                 f"{f(r.get('fold_mean'))} [{f(r['fold_lo'])}, {f(r['fold_hi'])}] ({r.get('fold_n')}) | "
                 f"{r.get('folds_positive')} | {r['min_effect']:+.2f} | **{r['verdict']}** |")
    T += ["", f"Leads (C1 and C2 both pass): {res['leads'] or 'none'}", "",
          "## Per arm: the edge and its decomposition (cost-0 trades; bps per round trip)", "",
          "| arm | E [95% boot] | E fold [95% t] | ceiling | long twin | hit rate | long share | trades/day | "
          "sign-flip P(>=E) | break-even per side |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, a in res["arms"].items():
        e = a["edge"]
        if not e:
            T.append(f"| {arm} | no trades | | | | | | | | |")
            continue
        E = e["E"]
        T.append(f"| {arm} | {f(E['point'])} [{f(E['boot_lo'])}, {f(E['boot_hi'])}] | {f(E['fold_mean'])} "
                 f"[{f(E['fold_lo'])}, {f(E['fold_hi'])}] | {e['ceiling']['point']:.1f} | {f(e['long_twin']['point'])} | "
                 f"{e['hit_rate']['point']:.3f} | {e['long_share']['point']:.3f} | {e['trades_per_day']['point']:.2f} | "
                 f"{a.get('sign_flip_share_ge_E', float('nan')):.4f} | {f(e['breakeven_cost_per_side_bps'])} |")
    ce = res["references"]["CQ-1"]["edge"]
    T.append(f"| CQ-1 (default, own exits) | {f(ce['E']['point'])} [{f(ce['E']['boot_lo'])}, {f(ce['E']['boot_hi'])}] | "
             f"{f(ce['E']['fold_mean'])} [{f(ce['E']['fold_lo'])}, {f(ce['E']['fold_hi'])}] | {ce['ceiling']['point']:.1f}"
             f" | {f(ce['long_twin']['point'])} | {ce['hit_rate']['point']:.3f} | {ce['long_share']['point']:.3f} | "
             f"{ce['trades_per_day']['point']:.2f} | | {f(ce['breakeven_cost_per_side_bps'])} |")
    T += ["", "## The material line: net Sharpe [95% day bootstrap], P&L (sum of 14 block returns; per block [95% t]), "
          "max drawdown per block (mean / worst)", "",
          "| arm | cost | net Sharpe | P&L sum | P&L per block | max DD | exposure | BHf Sharpe | Sharpe - BHf [boot] [fold] "
          "| null pct Sharpe [t] | null pct gross [t] | null mean P&L sum |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, a in res["arms"].items():
        for c in ("c0", "c10"):
            s = a[f"sharpe_{c}"]
            pb = a[f"pnl_block_{c}"]
            line = (f"| {arm} | {c[1:]} | {s['point']:+.2f} [{s['boot_lo']:+.2f}, {s['boot_hi']:+.2f}] | "
                    f"{100 * a[f'pnl_sum_{c}']:+.1f}% | {100 * pb['mean']:+.2f}% [{100 * pb['lo']:+.2f}, {100 * pb['hi']:+.2f}] | "
                    f"{100 * a[f'maxdd_mean_{c}']:.2f}% / {100 * a[f'maxdd_worst_{c}']:.2f}% | {a[f'exposure_{c}']:.3f} | ")
            if f"bhf_sharpe_{c}" in a:
                d = a[f"dS_vs_bhf_{c}"]
                line += (f"{a[f'bhf_sharpe_{c}']['point']:+.2f} | {d['point']:+.2f} [{d['boot_lo']:+.2f}, {d['boot_hi']:+.2f}] "
                         f"[{d['fold_lo']:+.2f}, {d['fold_hi']:+.2f}] | ")
                nu = a.get(f"null_{c}")
                if nu:
                    ps, pg = nu["pct_sharpe"], nu["pct_gross"]
                    miss = f" ({ps['n']} blocks)" if ps["n"] < len(BLOCKS) else ""
                    line += (f"{ps['mean']:.1f} [{ps['lo']:.1f}, {ps['hi']:.1f}]{miss} | {pg['mean']:.1f} "
                             f"[{pg['lo']:.1f}, {pg['hi']:.1f}]{miss} | {100 * nu['random_mean_pnl_sum']:+.1f}% |")
                else:
                    line += " | | |"
            else:
                line += " | | | | |"
            T.append(line)
    for nm, r in res["references"].items():
        for c in ("c0", "c10"):
            s = r[f"sharpe_{c}"]
            pb = r[f"pnl_block_{c}"]
            T.append(f"| {nm} | {c[1:]} | {s['point']:+.2f} [{s['boot_lo']:+.2f}, {s['boot_hi']:+.2f}] | "
                     f"{100 * r[f'pnl_sum_{c}']:+.1f}% | {100 * pb['mean']:+.2f}% [{100 * pb['lo']:+.2f}, {100 * pb['hi']:+.2f}] | "
                     f"{100 * r[f'maxdd_mean_{c}']:.2f}% / {100 * r[f'maxdd_worst_{c}']:.2f}% | | | | | | |")
    T += ["", "## Paired edge differences (bps; same day draws; descriptive)", "",
          "| pair | point | 95% day bootstrap | fold mean [95% t] (n) | blocks > 0 |", "|---|---|---|---|---|"]
    for r in res["edge_pairs"]:
        T.append(f"| {r['id']} | {f(r['point'])} | [{f(r['boot_lo'])}, {f(r['boot_hi'])}] | {f(r['fold_mean'])} "
                 f"[{f(r['fold_lo'])}, {f(r['fold_hi'])}] ({r['fold_n']}) | {r['folds_positive']} |")
    T += ["", "## The grid (descriptive; q = the gate's cal-block share, H = holding bars)", "",
          "| arm | setting | E [95% boot] | E fold [95% t] | ceiling | long twin | trades/day | Sharpe c0 | Sharpe c10 | "
          "P&L c0 | P&L c10 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in res["grid"]:
        if "E" not in g:
            T.append(f"| {g['arm']} | {g['setting']} | no trades | | | | | | | | |")
            continue
        E = g["E"]
        T.append(f"| {g['arm']}{' *' if g['decided'] else ''} | {g['setting']} | {f(E['point'])} [{f(E['boot_lo'])}, "
                 f"{f(E['boot_hi'])}] | {f(E['fold_mean'])} [{f(E['fold_lo'])}, {f(E['fold_hi'])}] | {g['ceiling']:.1f} | "
                 f"{f(g['long_twin'])} | {g['trades_per_day']:.2f} | {g['sharpe_c0']['point']:+.2f} | "
                 f"{g['sharpe_c10']['point']:+.2f} | {100 * g['pnl_sum_c0']:+.1f}% | {100 * g['pnl_sum_c10']:+.1f}% |")
    T += ["", "## Realised OOS share of gated bars (mean over blocks; min..max)", ""]
    for k, v in res["gate_rates_oos"].items():
        T.append(f"- {k}: {100 * v['mean']:.2f}% ({100 * v['min']:.2f}..{100 * v['max']:.2f})")
    T += ["", "## Per block: the decided comparisons' fold-level values (blocks " + " ".join(BLOCKS) + ")", ""]
    for r in res["decided"]:
        T.append(f"- {r['id']}: " + " ".join(f"{x:+.2f}" if x is not None else "n/a" for x in r.get("fold_values", [])))
    T += ["", "## Seed spread on set B (primary; per block the values of seeds 0, 1, 2)", ""]
    for arm, v in res["seed_spread_set_b"].items():
        T.append(f"- {arm}: E within-block seed sd {v['E_within_block_seed_sd']:.2f} bps, across-block sd of seed "
                 f"means {v['E_across_block_sd_of_seed_means']:.2f}; E " + "; ".join(
                     f"{b}: " + "/".join(f"{x:+.1f}" for x in xs) for b, xs in v["E_by_block_seed"].items()))
    T += ["", "## Blocks", ""]
    for b in res["blocks"]:
        T.append(f"- {b['block']} seeds {b['seeds']}: OOS {b['oos_first']} .. {b['oos_last']}; D-066 "
                 f"{b['direction_signal']}")
    T += ["", f"Checks 1-4 all ok: {res['checks_all_ok']}; check 5: "
          + str({k: v for k, v in res['checks5'].items() if k not in ('notes', 'shared_cells')})]
    (L.HERE / "tables.txt").write_text("\n".join(T) + "\n", encoding="utf-8")
    print("\n".join(T[:60]))


if __name__ == "__main__":
    main()
