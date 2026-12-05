"""nt398_hour_holds_s1: statistics, noise and the pass rule (README "Metrics", "Noise", "The pass rule", "Reported,
not decided").

Reads <scratch>/blocks/*.npz (run_screen.py), cells.json, checks.json, checks5.json, nulls.json when present, and
NT-388's results.json (CQ-1, quoted). Writes results.json and tables.txt next to this file. Every number is computed
here from the per-bar returns, the trade tables and the engine's run records; nothing is typed by hand. The bootstrap
and fold-level code follows nt388_big_moves_s1/analyze.py with one cell per block (every trade weighs 1).
"""
import json
import math
import subprocess

import numpy as np
from scipy import stats

import nt398_lib as L

PPY = 525_600
DAY = 1440
B = 10_000
BOOT_SEED = 398
FLIP_SEED = 3981
N_FLIP = 10_000
MIN = {"C1": 20.0, "C2": 0.20}
BLOCKS = L.BLOCKS

CELLS = json.load(open(L.HERE / "cells.json", encoding="utf-8"))
assert [c["block"] for c in CELLS] == BLOCKS
CELL = {c["block"]: c for c in CELLS}
NBARS = {b: CELL[b]["n_oos"] for b in BLOCKS}
UPB = {b: math.ceil(NBARS[b] / DAY) for b in BLOCKS}            # day units per block
OFF = dict(zip(BLOCKS, np.cumsum([0] + [UPB[b] for b in BLOCKS])[:-1]))
U = int(sum(UPB.values()))
UBLK = np.concatenate([[i] * UPB[b] for i, b in enumerate(BLOCKS)])
UBARS = np.concatenate([[min(DAY, NBARS[b] - j * DAY) for j in range(UPB[b])] for b in BLOCKS]).astype(float)
DAYS = sum(NBARS.values()) / DAY
BLOCK_DAYS = np.array([NBARS[b] / DAY for b in BLOCKS])


def make_K():
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, U, size=(B, U))
    K = np.zeros((B, U))
    for r in range(B):
        K[r] = np.bincount(idx[r], minlength=U)
    return K


K = make_K()


# ------------------------------------------------------------------ loading
def load_all():
    """SER[name] = {"u": [U, 3] (bars, sum, sum of squares) per day unit, "tr": [14] block net total returns, "dd":
    [14] block max drawdowns}; TRD[name] = [k, 6] trades (block, unit, e bps, R bps, side, EOW)."""
    ser, trd = {}, {}
    for i, b in enumerate(BLOCKS):
        with np.load(L.SCRATCH / "blocks" / f"{b}.npz") as f:
            for k in f.files:
                if k.startswith("R|"):
                    x = f[k]
                    assert len(x) == NBARS[b], (b, k)
                    d = ser.setdefault(k[2:], {"u": np.zeros((U, 3)), "tr": np.zeros(len(BLOCKS)),
                                                "dd": np.zeros(len(BLOCKS))})
                    for j in range(UPB[b]):
                        c = x[j * DAY:(j + 1) * DAY]
                        d["u"][OFF[b] + j] = (len(c), c.sum(), (c * c).sum())
                    e = np.concatenate([[1.0], np.cumprod(1.0 + x)])
                    d["tr"][i] = e[-1] - 1.0
                    peak = np.maximum.accumulate(e)
                    d["dd"][i] = np.max((peak - e) / peak)
                elif k.startswith("T|"):
                    t = f[k]
                    rows = np.zeros((0, 6))
                    if len(t):
                        unit = OFF[b] + (t[:, 0].astype(int) // DAY)
                        rows = np.column_stack([np.full(len(t), i), unit, 1e4 * t[:, 3], 1e4 * t[:, 4], t[:, 2], t[:, 5]])
                    trd.setdefault(k[2:], []).append(rows)
    trd = {k: np.concatenate(v, 0) for k, v in trd.items()}
    return ser, trd


# ------------------------------------------------------------------ statistics
def sharpe_of(n, s1, s2):
    n = np.asarray(n, float)
    m = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - m * m, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, m / np.where(sd > 0, sd, 1.0) * math.sqrt(PPY), 0.0)


def views(u):
    point = tuple(u.sum(0))
    boot = tuple(K @ u[:, k] for k in range(3))
    fold = tuple(np.bincount(UBLK, weights=u[:, k], minlength=len(BLOCKS)) for k in range(3))
    return point, boot, fold


def tci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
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
    vs = [views(ser[nm]["u"]) for nm in names]
    return pack(*(fn(*[v[k] for v in vs]) for k in range(3)))


def d_sharpe(a, b):
    return sharpe_of(*a) - sharpe_of(*b)


def own_sharpe(a):
    return sharpe_of(*a)


def trade_sums(t, v):
    """Per day unit: (sum of v, trade count) over the trades of t (each trade weighs 1)."""
    u = t[:, 1].astype(int)
    return np.bincount(u, weights=v, minlength=U), np.bincount(u, minlength=U).astype(float)


def ratio_line(s, nn):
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
    e, R, side = t[:, 2], t[:, 3], t[:, 4]
    out = {"E": ratio_line(*trade_sums(t, e)),
           "ceiling": ratio_line(*trade_sums(t, np.abs(R))),
           "long_twin": ratio_line(*trade_sums(t, R)),
           "hit_rate": ratio_line(*trade_sums(t, (e > 0).astype(float))),
           "long_share": ratio_line(*trade_sums(t, (side > 0).astype(float)))}
    for nm, mask in (("E_long_trades", side > 0), ("E_short_trades", side < 0)):
        out[nm] = ratio_line(*trade_sums(t[mask], e[mask])) if mask.any() else None
    nn = trade_sums(t, e)[1]
    out["trades_per_day"] = pack(nn.sum() / DAYS, (K @ nn) / ((K @ UBARS) / DAY),
                                 np.bincount(UBLK, weights=nn, minlength=len(BLOCKS)) / BLOCK_DAYS)
    out["n_trades"] = int(len(t))
    out["share_eow"] = float(np.mean(t[:, 5]))
    out["breakeven_cost_per_side_bps"] = out["E"]["point"] / 2.0
    out["e_quantiles_bps"] = {str(p): float(np.quantile(e, p)) for p in (0.05, 0.25, 0.5, 0.75, 0.95)}
    out["e_sd_bps"] = float(np.std(e, ddof=1)) if len(e) > 1 else float("nan")
    return out


def sign_flip(t, E):
    rng = np.random.default_rng(FLIP_SEED)
    e = t[:, 2]
    ge = 0
    for _ in range(N_FLIP // 1000):
        eps = rng.integers(0, 2, size=(1000, len(e)), dtype=np.int8) * 2 - 1
        draws = (eps * e[None, :]).sum(1) / len(e)
        ge += int(np.sum(draws >= E - 1e-12))
    return ge / N_FLIP


def strict(x):
    if isinstance(x, dict):
        return {k: strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def verdict(r, min_effect):
    if r["point"] >= min_effect and r["boot_lo"] > 0 and r["fold_lo"] > 0:
        return "PASS"
    if r["boot_hi"] < 0 and r["fold_hi"] < 0:
        return "REVERSED"
    return "not shown"


def run_field(key, field):
    """Per block, a cells.json run field; returns (mean over blocks, per block)."""
    vals = [float(CELL[b]["runs"][key][field]) for b in BLOCKS]
    return float(np.mean(vals)), vals


def material(ser, name):
    out = {}
    for c in ("c0", "c10"):
        nm = f"{name}|{c}"
        out[f"sharpe_{c}"] = sharpe_line(ser, [nm], own_sharpe)
        out[f"pnl_sum_{c}"] = float(ser[nm]["tr"].sum())
        out[f"pnl_block_{c}"] = tci(ser[nm]["tr"])
        out[f"pnl_blocks_{c}"] = ser[nm]["tr"].tolist()
        out[f"maxdd_mean_{c}"] = float(ser[nm]["dd"].mean())
        out[f"maxdd_worst_{c}"] = float(ser[nm]["dd"].max())
        # BH-1 has no run record in cells.json (its exposure is 1 by construction)
        out[f"exposure_{c}"] = run_field(nm, "exposure")[0] if nm in CELL[BLOCKS[0]]["runs"] else None
    return out


# ------------------------------------------------------------------ main
def grid_lines():
    """(family, H, setting, name, decided) of every fixed-hold line (README "The grid", the controls, LIN)."""
    lines = []
    for H in L.HOLDS:
        h = L.HL[H]
        for k in L.LOOKS_GRID:
            nm = f"MOM-{h}" if k == L.LOOK[H] else f"MOM-L{k}-{h}"
            lines.append(("MOM", H, f"L{k}", nm, nm in L.DECIDED))
        for q in L.QS_GRID:
            nm = f"MOMG-{h}" if q == L.Q_GATE else f"MOMG-{L.qtag(q)}-{h}"
            lines.append(("MOMG", H, L.qtag(q), nm, nm in L.DECIDED))
        for p in L.PS_GRID:
            nm = f"REV-{h}" if p == L.P_Z else f"REV-{L.ptag(p)}-{h}"
            lines.append(("REV", H, L.ptag(p), nm, nm in L.DECIDED))
        lines += [("LONG", H, "all", f"LONG-{h}", False), ("LONGG", H, L.qtag(L.Q_GATE), f"LONGG-{h}", False),
                  ("LONGZ", H, L.ptag(L.P_Z), f"LONGZ-{h}", False), ("LIN", H, "median", f"LIN-{h}", False)]
    return lines


def main():
    ser, trd = load_all()
    res = {"pass_rule_commit": L.PASS_RULE_COMMIT,
           "code_head": subprocess.run(["git", "-C", str(L.HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                                       text=True).stdout.strip(),
           "bootstrap": {"B": B, "seed": BOOT_SEED, "unit_bars": DAY, "units": U}, "days": DAYS, "min_effects": MIN,
           "checks_all_ok": json.load(open(L.HERE / "checks.json", encoding="utf-8"))["all_ok"],
           "checks5": json.load(open(L.HERE / "checks5.json", encoding="utf-8"))}

    # ---- the 8 decided comparisons
    decided = []
    for arm in L.DECIDED:
        es = edge_stats(trd.get(arm))
        r = dict(es["E"]) if es else {"point": float("nan"), "boot_lo": float("nan"), "boot_hi": float("nan"),
                                       "fold_lo": float("nan"), "fold_hi": float("nan"), "fold_n": 0}
        r.update(id=f"C1.{arm}", comparison=f"E({arm}), gross edge per round trip, bps", min_effect=MIN["C1"])
        r["verdict"] = verdict(r, MIN["C1"]) if es else "no trades"
        decided.append(r)
        r2 = sharpe_line(ser, [f"{arm}|c10", f"BHf:{arm}|c10"], d_sharpe)
        r2.update(id=f"C2.{arm}", comparison=f"Sharpe({arm}, 10 bps) - Sharpe(BHf, 10 bps)", min_effect=MIN["C2"])
        r2["verdict"] = verdict(r2, MIN["C2"])
        decided.append(r2)
    res["decided"] = decided
    res["leads"] = [a for a in L.DECIDED if all(d["verdict"] == "PASS" for d in decided if d["id"].endswith("." + a))]

    # ---- per arm (the six side arms and the six controls): edge, decomposition, material line, BHf, nulls
    nulls = None
    if (L.HERE / "nulls.json").exists():
        nulls = json.load(open(L.HERE / "nulls.json", encoding="utf-8"))["blocks"]
    arms = {}
    for name in list(L.SIDE_ARMS) + list(L.CONTROLS):
        t = trd.get(name)
        es = edge_stats(t)
        row = {"edge": es, "decided": name in L.DECIDED}
        if es and name in L.SIDE_ARMS:
            row["sign_flip_share_ge_E"] = sign_flip(t, es["E"]["point"])
        row.update(material(ser, name))
        for c in ("c0", "c10"):
            nm, bn = f"{name}|{c}", f"BHf:{name}|{c}"
            row[f"bhf_sharpe_{c}"] = sharpe_line(ser, [bn], own_sharpe)
            row[f"bhf_pnl_sum_{c}"] = float(ser[bn]["tr"].sum())
            row[f"bhf_maxdd_mean_{c}"] = float(ser[bn]["dd"].mean())
            row[f"bhf_size_{c}"] = run_field(bn, "size")[0]
            row[f"dS_vs_bhf_{c}"] = sharpe_line(ser, [nm, bn], d_sharpe)
            row[f"pnl_minus_bhf_block_{c}"] = tci(ser[nm]["tr"] - ser[bn]["tr"])
            if nulls:
                def num(v):
                    return float(v) if v is not None else float("nan")

                recs = [r_.get(f"{name}|{c}") for r_ in nulls]
                ps = [num(x.get("percentile_sharpe_net")) if x else float("nan") for x in recs]
                pg = [num(x.get("percentile_gross_return")) if x else float("nan") for x in recs]
                pr = [num(x.get("random_mean_total_return")) if x else float("nan") for x in recs]
                psr = [num(x.get("random_mean_sharpe_net")) if x else float("nan") for x in recs]
                row[f"null_{c}"] = {"pct_sharpe_by_block": ps, "pct_sharpe": tci(ps), "pct_gross_by_block": pg,
                                    "pct_gross": tci(pg),
                                    "blocks_without_null": [b for b, v in zip(BLOCKS, ps) if not math.isfinite(v)],
                                    "random_mean_pnl_sum": float(np.nansum(pr)),
                                    "random_mean_pnl_block": tci(pr), "random_mean_sharpe": tci(psr),
                                    "blocks_ge_p95_sharpe": int(np.sum(np.array(ps) >= 95)),
                                    "blocks_le_p05_sharpe": int(np.sum(np.array(ps) <= 5))}
        arms[name] = row
    res["arms"] = arms

    # ---- labels of the leads (README "The pass rule"; no verdict changes)
    res["lead_labels"] = {}

    # ---- paired edge differences: each side arm minus its control, on the same trades
    pairs = []
    for arm in L.SIDE_ARMS:
        ctl = L.CONTROL_OF[arm]
        ta, tb = trd.get(arm), trd.get(ctl)
        if ta is None or tb is None or not len(ta) or not len(tb):
            continue
        r = diff_ratio_line(*trade_sums(ta, ta[:, 2]), *trade_sums(tb, tb[:, 2]))
        r.update(id=f"{arm} - {ctl}", decided_arm=arm in L.DECIDED,
                 same_entries_all_blocks=all(CELL[b]["shares_entries_with_control"][arm] for b in BLOCKS))
        pairs.append(r)
    res["edge_pairs"] = pairs
    for arm in res["leads"]:
        p = next((x for x in pairs if x["id"].startswith(arm + " ")), None)
        res["lead_labels"][arm] = "drift-explained" if (p is None or p["boot_lo"] <= 0) else "side beats its control"

    # ---- the grid (descriptive), the controls and LIN
    grid = []
    for fam, H, setting, nm, dec in grid_lines():
        t = trd.get(nm)
        es = edge_stats(t)
        row = {"family": fam, "H": H, "setting": setting, "name": nm, "decided": dec}
        if es:
            row.update(E=es["E"], ceiling=es["ceiling"]["point"], long_twin=es["long_twin"]["point"],
                       trades_per_day=es["trades_per_day"]["point"], hit_rate=es["hit_rate"]["point"],
                       long_share=es["long_share"]["point"], n_trades=es["n_trades"])
        for c in ("c0", "c10"):
            s = sharpe_line(ser, [f"{nm}|{c}"], own_sharpe)
            row[f"sharpe_{c}"] = {k: s[k] for k in ("point", "boot_lo", "boot_hi")}
            row[f"pnl_sum_{c}"] = float(ser[f"{nm}|{c}"]["tr"].sum())
            row[f"maxdd_mean_{c}"] = float(ser[f"{nm}|{c}"]["dd"].mean())
        grid.append(row)
    res["grid"] = grid

    # ---- the exposure forms (descriptive): edge per round trip from the engine's gross P&L and traded notional
    expo = []
    for H in L.HOLDS:
        h = L.HL[H]
        for fam in ("MOM", "MOMG", "REV"):
            nm = f"{fam}-X-{h}"
            g = np.array([CELL[b]["runs"][f"{nm}|c0"]["gross_pnl"] for b in BLOCKS])
            tn = np.array([CELL[b]["runs"][f"{nm}|c0"]["traded_notional"] for b in BLOCKS])
            fills = np.array([CELL[b]["runs"][f"{nm}|c0"]["n_trades"] for b in BLOCKS], float)
            with np.errstate(divide="ignore", invalid="ignore"):
                per_block = np.where(tn > 0, g / tn * 2e4, np.nan)
            row = {"name": nm, "family": fam, "H": H,
                   "edge_per_round_trip_bps": float(g.sum() / tn.sum() * 2e4) if tn.sum() > 0 else float("nan"),
                   "edge_fold": tci(per_block), "edge_by_block": per_block.tolist(),
                   "fills_per_day": float(fills.sum() / DAYS),
                   "turnover_per_day": float(tn.sum() / CELL[BLOCKS[0]]["runs"][f"{nm}|c0"]["initial_equity"] / DAYS)}
            row.update(material(ser, nm))
            expo.append(row)
    res["exposure_forms"] = expo

    # ---- references
    refs = {"BH1": material(ser, "BH1")}
    nt388 = json.load(open(L.HERE.parent / "nt388_big_moves_s1" / "results.json", encoding="utf-8"))
    cq = nt388["references"]["CQ-1"]
    refs["CQ-1 (quoted from nt388_big_moves_s1/results.json; 24 cells, seed means on set B)"] = {
        k: cq[k] for k in ("sharpe_c0", "sharpe_c10", "pnl_sum_c0", "pnl_sum_c10", "pnl_block_c0", "pnl_block_c10",
                           "maxdd_mean_c0", "maxdd_mean_c10")}
    res["references"] = refs

    # ---- realised OOS shares of bars under G and Z
    rates = {}
    for k in CELL[BLOCKS[0]]["rates_oos"]:
        per = [CELL[b]["rates_oos"][k] for b in BLOCKS]
        rates[k] = {"mean": float(np.mean(per)), "min": float(np.min(per)), "max": float(np.max(per)), "by_block": per}
    res["rates_oos"] = rates
    res["blocks"] = [{"block": b, "oos_first": CELL[b]["oos_first"], "oos_last": CELL[b]["oos_last"],
                      "run_id": CELL[b]["run_id"], "n_oos": NBARS[b]} for b in BLOCKS]
    json.dump(strict(res), open(L.HERE / "results.json", "w", encoding="utf-8"), indent=1, allow_nan=False)
    write_tables(strict(res))


def f(x, p=2):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:+.{p}f}"


def pct(x, p=2):
    return "n/a" if x is None else f"{100 * x:+.{p}f}%"


def write_tables(res):
    T = [f"# nt398_hour_holds_s1 tables (pass rule {res['pass_rule_commit']}; code {res['code_head']}; bootstrap "
         f"B={res['bootstrap']['B']} over {res['bootstrap']['units']} day units; fold t over the 14 blocks)", "",
         "## The 8 decided comparisons", "",
         "| id | comparison | point | 95% day bootstrap | fold mean [95% t] (n) | blocks > 0 | min | verdict |",
         "|---|---|---|---|---|---|---|---|"]
    for r in res["decided"]:
        T.append(f"| {r['id']} | {r['comparison']} | {f(r['point'])} | [{f(r['boot_lo'])}, {f(r['boot_hi'])}] | "
                 f"{f(r.get('fold_mean'))} [{f(r['fold_lo'])}, {f(r['fold_hi'])}] ({r.get('fold_n')}) | "
                 f"{r.get('folds_positive')} | {r['min_effect']:+.2f} | **{r['verdict']}** |")
    T += ["", f"Leads (C1 and C2 both pass): {res['leads'] or 'none'}; labels: {res['lead_labels'] or 'none'}", "",
          "## Per arm: the edge and its decomposition (cost-0 trades; bps per round trip)", "",
          "| arm | E [95% boot] | E fold [95% t] (n) | ceiling | long twin | hit rate | long share | E long trades | "
          "E short trades | trades/day | sd(e) | sign-flip P(>=E) | break-even per side |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, a in res["arms"].items():
        e = a["edge"]
        if not e:
            T.append(f"| {name} | no trades | | | | | | | | | | | |")
            continue
        E = e["E"]
        el = e["E_long_trades"]["point"] if e["E_long_trades"] else None
        es_ = e["E_short_trades"]["point"] if e["E_short_trades"] else None
        sf = a.get("sign_flip_share_ge_E")
        T.append(f"| {name}{' *' if a['decided'] else ''} | {f(E['point'])} [{f(E['boot_lo'])}, {f(E['boot_hi'])}] | "
                 f"{f(E['fold_mean'])} [{f(E['fold_lo'])}, {f(E['fold_hi'])}] ({E['fold_n']}) | "
                 f"{e['ceiling']['point']:.1f} | {f(e['long_twin']['point'])} | {e['hit_rate']['point']:.3f} | "
                 f"{e['long_share']['point']:.3f} | {f(el)} | {f(es_)} | {e['trades_per_day']['point']:.2f} | "
                 f"{e['e_sd_bps']:.1f} | {'' if sf is None else f'{sf:.4f}'} | {f(e['breakeven_cost_per_side_bps'])} |")
    T += ["", "## The material line: net Sharpe [95% day bootstrap], P&L (sum of 14 block returns; per block [95% t]), "
          "max drawdown per block (mean / worst)", "",
          "| arm | cost | net Sharpe | P&L sum | P&L per block | max DD | exposure | BHf Sharpe | Sharpe - BHf [boot] [fold] "
          "| null pct Sharpe [t] | null pct gross [t] | null mean P&L sum |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, a in res["arms"].items():
        for c in ("c0", "c10"):
            s, pb, d = a[f"sharpe_{c}"], a[f"pnl_block_{c}"], a[f"dS_vs_bhf_{c}"]
            line = (f"| {name}{' *' if a['decided'] else ''} | {c[1:]} | {s['point']:+.2f} [{s['boot_lo']:+.2f}, "
                    f"{s['boot_hi']:+.2f}] | {pct(a[f'pnl_sum_{c}'], 1)} | {pct(pb['mean'])} [{pct(pb['lo'])}, "
                    f"{pct(pb['hi'])}] | {100 * a[f'maxdd_mean_{c}']:.2f}% / {100 * a[f'maxdd_worst_{c}']:.2f}% | "
                    f"{a[f'exposure_{c}']:.3f} | {a[f'bhf_sharpe_{c}']['point']:+.2f} | {d['point']:+.2f} "
                    f"[{d['boot_lo']:+.2f}, {d['boot_hi']:+.2f}] [{f(d['fold_lo'])}, {f(d['fold_hi'])}] | ")
            nu = a.get(f"null_{c}")
            if nu:
                ps, pg = nu["pct_sharpe"], nu["pct_gross"]
                miss = f" ({ps['n']} blocks)" if ps["n"] < len(BLOCKS) else ""
                line += (f"{ps['mean']:.1f} [{f(ps['lo'], 1)}, {f(ps['hi'], 1)}]{miss} | {pg['mean']:.1f} "
                         f"[{f(pg['lo'], 1)}, {f(pg['hi'], 1)}]{miss} | {pct(nu['random_mean_pnl_sum'], 1)} |")
            else:
                line += " | | |"
            T.append(line)
    for nm, r in res["references"].items():
        for c in ("c0", "c10"):
            s, pb = r[f"sharpe_{c}"], r[f"pnl_block_{c}"]
            T.append(f"| {nm} | {c[1:]} | {s['point']:+.2f} [{s['boot_lo']:+.2f}, {s['boot_hi']:+.2f}] | "
                     f"{pct(r[f'pnl_sum_{c}'], 1)} | {pct(pb['mean'])} [{pct(pb['lo'])}, {pct(pb['hi'])}] | "
                     f"{100 * r[f'maxdd_mean_{c}']:.2f}% | | | | | | |")
    T += ["", "## Paired edge differences: each side arm minus its always-long control, same trades (bps; descriptive)",
          "", "| pair | point | 95% day bootstrap | fold mean [95% t] (n) | blocks > 0 | same entries in all blocks |",
          "|---|---|---|---|---|---|"]
    for r in res["edge_pairs"]:
        T.append(f"| {r['id']} | {f(r['point'])} | [{f(r['boot_lo'])}, {f(r['boot_hi'])}] | {f(r['fold_mean'])} "
                 f"[{f(r['fold_lo'])}, {f(r['fold_hi'])}] ({r['fold_n']}) | {r['folds_positive']} | "
                 f"{r['same_entries_all_blocks']} |")
    T += ["", "## The grid, the controls and the linear side model (descriptive; * = decided)", "",
          "| line | H | setting | E [95% boot] | E fold [95% t] (n) | ceiling | long twin | hit rate | trades/day | "
          "Sharpe c0 | Sharpe c10 | P&L c0 | P&L c10 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in res["grid"]:
        if "E" not in g:
            T.append(f"| {g['name']} | {g['H']} | {g['setting']} | no trades | | | | | | | | | |")
            continue
        E = g["E"]
        T.append(f"| {g['name']}{' *' if g['decided'] else ''} | {g['H']} | {g['setting']} | {f(E['point'])} "
                 f"[{f(E['boot_lo'])}, {f(E['boot_hi'])}] | {f(E['fold_mean'])} [{f(E['fold_lo'])}, {f(E['fold_hi'])}] "
                 f"({E['fold_n']}) | {g['ceiling']:.1f} | {f(g['long_twin'])} | {g['hit_rate']:.3f} | "
                 f"{g['trades_per_day']:.2f} | {g['sharpe_c0']['point']:+.2f} | {g['sharpe_c10']['point']:+.2f} | "
                 f"{pct(g['pnl_sum_c0'], 1)} | {pct(g['pnl_sum_c10'], 1)} |")
    T += ["", "## The exposure forms: the side held while unchanged, re-decided every H bars (descriptive)", "",
          "| line | edge per round trip, bps (pooled) | per block mean [95% t] (n) | fills/day | turnover/day | "
          "Sharpe c0 [boot] | Sharpe c10 [boot] | P&L c0 | P&L c10 | max DD c10 mean / worst |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for x in res["exposure_forms"]:
        ef = x["edge_fold"]
        s0, s1 = x["sharpe_c0"], x["sharpe_c10"]
        T.append(f"| {x['name']} | {f(x['edge_per_round_trip_bps'])} | {f(ef['mean'])} [{f(ef['lo'])}, {f(ef['hi'])}] "
                 f"({ef['n']}) | {x['fills_per_day']:.2f} | {x['turnover_per_day']:.2f} | {s0['point']:+.2f} "
                 f"[{s0['boot_lo']:+.2f}, {s0['boot_hi']:+.2f}] | {s1['point']:+.2f} [{s1['boot_lo']:+.2f}, "
                 f"{s1['boot_hi']:+.2f}] | {pct(x['pnl_sum_c0'], 1)} | {pct(x['pnl_sum_c10'], 1)} | "
                 f"{100 * x['maxdd_mean_c10']:.2f}% / {100 * x['maxdd_worst_c10']:.2f}% |")
    T += ["", "## Realised OOS share of bars under G (HAR top 20%) and Z (|z| top 20%) (mean over blocks; min..max)", ""]
    for k, v in res["rates_oos"].items():
        T.append(f"- {k}: {100 * v['mean']:.2f}% ({100 * v['min']:.2f}..{100 * v['max']:.2f}); by block "
                 + " ".join(f"{100 * x:.1f}" for x in v["by_block"]))
    T += ["", "## Per block: the decided comparisons' fold-level values (blocks " + " ".join(BLOCKS) + ")", ""]
    for r in res["decided"]:
        T.append(f"- {r['id']}: " + " ".join(f"{x:+.2f}" if x is not None else "n/a" for x in r.get("fold_values", [])))
    T += ["", "## Per block: P&L of the decided arms and BH-1 at both costs (%)", ""]
    for name in list(L.DECIDED):
        for c in ("c0", "c10"):
            T.append(f"- {name} {c}: " + " ".join(f"{100 * x:+.1f}" for x in res["arms"][name][f"pnl_blocks_{c}"]))
    for c in ("c0", "c10"):
        T.append(f"- BH1 {c}: " + " ".join(f"{100 * x:+.1f}" for x in res["references"]["BH1"][f"pnl_blocks_{c}"]))
    T += ["", "## Blocks", ""]
    for b in res["blocks"]:
        T.append(f"- {b['block']}: OOS {b['oos_first']} .. {b['oos_last']} ({b['n_oos']} bars); cell {b['run_id']}")
    T += ["", f"Checks 1-4 all ok: {res['checks_all_ok']}; check 5: "
          + str({k: v for k, v in res['checks5'].items() if k not in ('notes',)})]
    (L.HERE / "tables.txt").write_text("\n".join(T) + "\n", encoding="utf-8")
    print("\n".join(T[:40]))


if __name__ == "__main__":
    main()
