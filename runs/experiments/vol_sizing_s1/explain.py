"""vol_sizing_s1, EXPLORATORY (README tries log, 2026-12-04 ~17:55): E1-E4, after the verdicts were read.

E1 Part 1 Sharpe(VT-X) - Sharpe(BHm-X) at cost 0 = timing + sizing, where
   sizing = (RE - 1) x Sharpe(BHm-X)  and  timing = Sharpe(VT-X) - RE x Sharpe(BHm-X) = (mean VT - mean BHm) / sd VT.
E2 The volatility-return relation behind the timing term (VT-HAR's decision bars, HAR h2 sigma).
E3 Part 2 risk per unit of size at cost 0.
E4 The E1 split for Part 2 at 10 bps.
Writes explain.json and explain.txt. Nothing here changes a verdict of results.json.
"""
import json
import math

import numpy as np
from scipy import stats

import analyze as A
import vs1_lib as L

K = math.sqrt(A.PPY)


def timing(vt, bh):
    return (vt[1] / vt[0] - bh[1] / bh[0]) / A.sd_of(*vt) * K


def sizing(vt, bh):
    return (A.sd_of(*bh) / A.sd_of(*vt) - 1.0) * A.sharpe_of(*bh)


def risk_ratio(arm, ref):
    """sd(ref) / sd(arm): above 1 when the arm carries less risk than the reference."""
    return A.sd_of(*ref) / A.sd_of(*arm)


def fmt(r):
    return (f"{r['point']:+.3f}  boot [{r['boot_lo']:+.3f}, {r['boot_hi']:+.3f}]  fold {r['fold_mean']:+.3f} "
            f"[{r['fold_lo']:+.3f}, {r['fold_hi']:+.3f}]  ({r['folds_positive']}/14 > 0)")


def main():
    pool, pool2 = A.Pool(), A.Pool()
    for s in A.SRCS:
        for arm in (f"VT-{s}", f"BHm-{s}"):
            pool.add(f"{arm}|c0", A.series(f"{arm}|b10_c0|net"))
    for c in ("c0", "c10"):
        for arm in ("CQ-net", "CQ-HAR", "CQm-net", "CQm-HAR"):
            pool2.add(f"{arm}|{c}", A.series(f"{arm}|{c}|net"))
    pool2.K = pool.K
    out, txt = {}, ["# vol_sizing_s1 explain.py (EXPLORATORY; no verdict)", ""]

    txt.append("## E1: Part 1, cost 0, band 0.10: Sharpe(VT-X) - Sharpe(BHm-X) = timing + sizing")
    for s in A.SRCS:
        names = [f"VT-{s}|c0", f"BHm-{s}|c0"]
        t, z = A.line(pool, timing, names), A.line(pool, sizing, names)
        out[f"E1.{s}"] = {"timing": t, "sizing": z}
        txt += [f"- {s}: timing {fmt(t)}", f"  {' ' * len(s)}  sizing {fmt(z)}"]

    txt += ["", "## E3: Part 2, cost 0: risk ratios (above 1 = less risk)"]
    for s in ("net", "HAR"):
        r = A.line(pool2, risk_ratio, [f"CQ-{s}|c0", f"CQm-{s}|c0"])
        out[f"E3.{s}.sd_CQm_over_CQ"] = r
        txt.append(f"- sd(CQm-{s}) / sd(CQ-{s}): {fmt(r)}")
    sizes = {s: A.info_mean(f"CQ-{s}|c0", "mean_size")[0] for s in ("net", "HAR")}
    r = A.line(pool2, lambda net, har: (A.sd_of(*net) / sizes["net"]) / (A.sd_of(*har) / sizes["HAR"]),
               ["CQ-net|c0", "CQ-HAR|c0"])
    out["E3.sd_per_size_net_over_HAR"] = r
    out["E3.mean_sizes"] = sizes
    txt.append(f"- [sd(CQ-net) / mean size {sizes['net']:.3f}] / [sd(CQ-HAR) / mean size {sizes['HAR']:.3f}]: {fmt(r)}")

    txt += ["", "## E4: Part 2, 10 bps: the same split (mean term + risk term)"]
    for arm, ref in (("CQ-net", "CQm-net"), ("CQ-HAR", "CQm-HAR"), ("CQ-net", "CQ-HAR")):
        names = [f"{arm}|c10", f"{ref}|c10"]
        t, z = A.line(pool2, timing, names), A.line(pool2, sizing, names)
        out[f"E4.{arm}-{ref}"] = {"mean_term": t, "risk_term": z}
        txt += [f"- {arm} - {ref}: mean term {fmt(t)}", f"  {' ' * len(arm + ref)}    risk term {fmt(z)}"]

    # E2: the volatility-return relation at VT-HAR's decision bars
    mk = L.Market()
    zs, fw, ws, blk = [], [], [], []
    per_block_corr = []
    for c in [x for x in L.CELLS if x[3] == 0]:
        cell = L.load_cell(c, mk)
        cal_h, oos_h = cell.har_signals()
        s_star = L.cal_median(cal_h.sigma[:, 2], cal_h.close)
        sh = oos_h.sigma[:, 2] / oos_h.close
        n = len(sh)
        t = np.arange(L.FIRST_FILL - 1, n - 60, L.DECIDE_EVERY)
        fwd = 1e4 * np.log(cell.bars.close[t + 60] / cell.bars.open[t + 1])
        z = np.log(sh[t] / s_star)
        w = np.minimum(1.0, s_star / sh[t])
        zs.append(z), fw.append(fwd), ws.append(w), blk.append(np.full(len(t), cell.block, dtype=object))
        per_block_corr.append(float(stats.pearsonr(w, fwd)[0]))
    z, fwd, w = np.concatenate(zs), np.concatenate(fw), np.concatenate(ws)
    q = np.quantile(z, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(z, q)
    rows = []
    for k in range(5):
        x = fwd[bins == k]
        rows.append({"quintile": k + 1, "n": int(len(x)), "z_mean": float(z[bins == k].mean()),
                     "target_mean": float(w[bins == k].mean()), "fwd_mean_bps": float(x.mean()),
                     "fwd_se_bps": float(x.std(ddof=1) / math.sqrt(len(x))), "abs_fwd_mean_bps": float(np.abs(x).mean())})
    top_bottom = fwd[bins == 4].mean() - fwd[bins == 0].mean()
    se_tb = math.sqrt(fwd[bins == 4].var(ddof=1) / (bins == 4).sum() + fwd[bins == 0].var(ddof=1) / (bins == 0).sum())
    pc = np.array(per_block_corr)
    out["E2"] = {"quintiles": rows, "top_minus_bottom_bps": float(top_bottom), "top_minus_bottom_se_bps": float(se_tb),
                 "corr_target_fwd_by_block": per_block_corr, "corr_mean": A.tci(pc),
                 "pooled_corr_target_fwd": float(stats.pearsonr(w, fwd)[0]), "n_decisions": int(len(z))}
    txt += ["", "## E2: VT-HAR's decision bars: the next 60 bars' BTC return (open t+1 to close t+60, bps) by quintile "
            "of log(sigma_hat / sigma*)", "", "| quintile | n | mean log(sigma_hat/sigma*) | mean target | mean return, bps "
            "[+-1 se] | mean abs return, bps |", "|---|---|---|---|---|---|"]
    for r in rows:
        txt.append(f"| {r['quintile']} | {r['n']} | {r['z_mean']:+.3f} | {r['target_mean']:.3f} | {r['fwd_mean_bps']:+.2f} "
                   f"[{r['fwd_se_bps']:.2f}] | {r['abs_fwd_mean_bps']:.1f} |")
    cm = out["E2"]["corr_mean"]
    txt += [f"- top minus bottom quintile: {top_bottom:+.2f} bps (se {se_tb:.2f})",
            f"- corr(target, next-60-bar return) per block: mean {cm['mean']:+.4f} [{cm['lo']:+.4f}, {cm['hi']:+.4f}] "
            f"(t over 14 blocks); pooled {out['E2']['pooled_corr_target_fwd']:+.4f}; "
            f"{int((pc < 0).sum())}/14 blocks negative"]
    # E5: the default strategy's break-even round-trip cost at cost 0, pooled over the 24 cells
    be = {}
    for c in L.CELLS:
        cell = L.load_cell(c, mk)
        arms = {"CQ-1": L.cq_default(cell, 0.0)[0]}
        for name, (sc, so) in {"CQ-net": (cell.signals.cal.sigma[:, 1], cell.signals.oos.sigma[:, 1]),
                               "CQ-HAR": (cell.har_cal[:, 1], cell.har_oos[:, 1])}.items():
            arms[name] = L.cq_sized(cell, so, L.cal_median(sc, cell.signals.cal.close), 0.0)[0]
        for name, r in arms.items():
            g, nt = be.setdefault(name, [[], []])
            g.append(r.summary["gross_pnl"])
            nt.append(r.summary["traded_notional"])
    out["E5"] = {}
    txt += ["", "## E5: break-even round-trip cost at cost 0 (gross P&L / traded notional x 2e4), pooled over 24 cells"]
    for name, (g, nt) in be.items():
        g, nt = np.array(g), np.array(nt)
        v = float(g.sum() / nt.sum() * 2e4)
        per = g / nt * 2e4
        out["E5"][name] = {"breakeven_round_trip_bps": v, "per_cell_bps": per.tolist(), "cells_positive": int((per > 0).sum())}
        txt.append(f"- {name}: {v:+.3f} bps per round trip ({int((per > 0).sum())}/24 cells above 0; per-cell range "
                   f"{per.min():+.2f} .. {per.max():+.2f})")
    json.dump(out, open(A.HERE / "explain.json", "w", encoding="utf-8"), indent=1)
    (A.HERE / "explain.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
