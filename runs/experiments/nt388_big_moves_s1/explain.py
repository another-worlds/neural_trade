"""nt388_big_moves_s1, EXPLORATORY (README tries log, 2026-12-04 ~18:48), after the verdicts were read: X1-X3.

X1 Why BHf's pooled Sharpe sits above BH-1's: per block, H-LONG's BHf size f_b against BTC's block return. BH-1's
   per-day sums scaled by f_b per block (sum x f_b, sum of squares x f_b^2) give the pooled Sharpe of a buy-and-hold
   whose exposure follows f_b; at one common f the Sharpe is BH-1's own (Sharpe does not depend on the scale).
X2 How broad H-LONG's edge is: per-block E and each block's share of the pooled edge, E without the two largest
   contributions, and BTC's unconditional 15-bar drift over all OOS bars (15 x BH-1's mean per-bar return).
X3 The grid's N-NET lines at q = 1% (H = 15 and H = 60): weighted trades, E and the long twin per block, E without
   the largest contribution; how many grid lines clear both lower bounds above 0.
Writes explain.json and explain.txt next to this file. Nothing here changes a verdict of results.json.
"""
import json
import math

import numpy as np
from scipy import stats

import analyze as A
import nt388_lib as L

BL = A.BLOCKS


def per_block(t, col):
    s = np.bincount(t[:, 0].astype(int), weights=t[:, 2] * t[:, col], minlength=len(BL))
    n = np.bincount(t[:, 0].astype(int), weights=t[:, 2], minlength=len(BL))
    return s, n


def main():
    res = json.load(open(L.HERE / "results.json", encoding="utf-8"))
    ser, trd, _, _ = A.load_all()
    out, txt = {}, ["# nt388_big_moves_s1 explain.py (EXPLORATORY; no verdict)", ""]
    pr = A.PRIMARY

    # ---- X1
    f_b = np.array(A.run_info(f"BHf:H-LONG|{pr}|c0", "size")[1])
    bh = ser["BH1|ref|c0"]
    u = bh["u"].copy()
    fu = f_b[A.UBLK]
    scaled = (u[:, 0].sum(), (fu * u[:, 1]).sum(), (fu ** 2 * u[:, 2]).sum())
    s_scaled = float(A.sharpe_of(*scaled))
    s_bh1 = float(A.sharpe_of(*u.sum(0)))
    s_bhf = float(A.sharpe_of(*ser[f"BHf:H-LONG|{pr}|c0"]["u"].sum(0)))
    r_p = float(stats.pearsonr(f_b, bh["tr"])[0])
    r_s = float(stats.spearmanr(f_b, bh["tr"]).correlation)
    out["X1"] = {"f_by_block": f_b.tolist(), "bh1_return_by_block": bh["tr"].tolist(), "sharpe_bh1": s_bh1,
                 "sharpe_bhf_pooled": s_bhf, "sharpe_bh1_scaled_by_f_b": s_scaled, "pearson_f_vs_bh_return": r_p,
                 "spearman_f_vs_bh_return": r_s}
    txt += ["## X1: BHf against BH-1 (H-LONG's BHf, cost 0)",
            f"- pooled Sharpe: BH-1 {s_bh1:+.2f}; BHf {s_bhf:+.2f}; BH-1's per-day sums scaled by f_b per block "
            f"{s_scaled:+.2f} (a common f gives BH-1's {s_bh1:+.2f})",
            f"- f_b across blocks: {f_b.min():.4f} .. {f_b.max():.4f}; correlation of f_b with BTC's block return: "
            f"Pearson {r_p:+.2f}, Spearman {r_s:+.2f} (14 blocks)",
            "- per block (f_b, BTC return): " + "; ".join(f"{b} {f:.3f} {100 * r:+.1f}%" for b, f, r in
                                                          zip(BL, f_b, bh["tr"])), ""]

    # ---- X2
    t = trd[f"H-LONG|{pr}"]
    s_b, n_b = per_block(t, 3)
    e_b = np.where(n_b > 0, s_b / np.where(n_b > 0, n_b, 1), np.nan)
    share = s_b / s_b.sum()
    top2 = np.argsort(-s_b)[:2]
    keep = np.ones(len(BL), bool)
    keep[top2] = False
    e_drop2 = float(s_b[keep].sum() / n_b[keep].sum())
    bar_mean = bh["u"][:, 1].sum() / bh["u"][:, 0].sum()
    drift15 = 15 * bar_mean * 1e4
    drift15_b = [15 * 1e4 * np.sum(bh["u"][A.UBLK == i, 1]) / np.sum(bh["u"][A.UBLK == i, 0]) for i in range(len(BL))]
    out["X2"] = {"E_by_block": e_b.tolist(), "trades_by_block": n_b.tolist(), "contribution_share": share.tolist(),
                 "top2_blocks": [BL[i] for i in top2], "E_without_top2": e_drop2, "E_pooled": float(s_b.sum() / n_b.sum()),
                 "btc_drift_15bar_bps": float(drift15), "btc_drift_15bar_bps_by_block": [float(x) for x in drift15_b]}
    txt += ["## X2: how broad H-LONG's edge is (q = 5%, H = 15)",
            f"- E pooled {s_b.sum() / n_b.sum():+.2f} bps; without the two largest contributions "
            f"({', '.join(BL[i] for i in top2)}): {e_drop2:+.2f} bps; blocks with E > 0: {int(np.sum(e_b > 0))}/14",
            f"- BTC's unconditional drift over 15 bars on all OOS bars of the 14 blocks: {drift15:+.3f} bps "
            "(15 x BH-1's mean per-bar return)",
            "- per block (E bps, weighted trades, share of the pooled edge, BTC's 15-bar drift bps): "
            + "; ".join(f"{b} {e:+.1f} {n:.0f} {100 * sh:+.0f}% {d:+.2f}" for b, e, n, sh, d in
                        zip(BL, e_b, n_b, share, drift15_b)), ""]

    # ---- X3
    out["X3"] = {}
    for tg in (L.tag(0.01, 15), L.tag(0.01, 60)):
        t = trd.get(f"N-NET|{tg}")
        s_b, n_b = per_block(t, 3)
        sr_b, _ = per_block(t, 4)
        e_b = np.where(n_b > 0, s_b / np.where(n_b > 0, n_b, 1), np.nan)
        top = int(np.argmax(s_b))
        keep = np.ones(len(BL), bool)
        keep[top] = False
        e_drop = float(s_b[keep].sum() / n_b[keep].sum())
        g = next(x for x in res["grid"] if x["arm"] == "N-NET" and x["setting"] == tg)
        out["X3"][tg] = {"E_by_block": [None if not math.isfinite(x) else float(x) for x in e_b],
                         "trades_by_block": n_b.tolist(), "blocks_with_trades": int(np.sum(n_b > 0)),
                         "largest_block": BL[top], "E_without_largest": e_drop, "E": g["E"]["point"],
                         "long_twin": g["long_twin"], "trades_total_weighted": float(n_b.sum())}
        txt += [f"## X3: N-NET at {tg}",
                f"- E {g['E']['point']:+.2f} bps [boot {g['E']['boot_lo']:+.2f}, {g['E']['boot_hi']:+.2f}; fold "
                f"{g['E']['fold_lo']:+.2f}, {g['E']['fold_hi']:+.2f} over {g['E']['fold_n']} blocks]; long twin "
                f"{g['long_twin']:+.2f}; weighted trades {n_b.sum():.0f} on {int(np.sum(n_b > 0))} blocks",
                f"- without the largest contribution ({BL[top]}): E {e_drop:+.2f} bps",
                "- per block (E bps, weighted trades): " + "; ".join(
                    f"{b} {'n/a' if not math.isfinite(e) else f'{e:+.1f}'} {n:.1f}" for b, e, n in zip(BL, e_b, n_b)), ""]
    both = [(g["arm"], g["setting"]) for g in res["grid"] if "E" in g and g["E"]["boot_lo"] > 0 and
            g["E"]["fold_lo"] is not None and g["E"]["fold_lo"] > 0]
    both_nd = [x for x in both if x[1] != A.PRIMARY]
    ge20 = [(g["arm"], g["setting"], g["E"]["point"]) for g in res["grid"] if "E" in g and g["E"]["point"] >= 20]
    out["X3"]["grid_lines_both_lower_bounds_above_0"] = both
    out["X3"]["non_decided_lines_both_above_0"] = both_nd
    out["X3"]["grid_lines_with_point_E_ge_20"] = ge20
    txt += ["## X3: the grid's count",
            f"- grid lines with both lower bounds of E above 0: {len(both)} of {len(res['grid'])} "
            f"({', '.join(f'{a} {s}' for a, s in both)}); of the 42 non-decided lines: {len(both_nd)}",
            f"- grid lines with a point E of at least 20 bps: {len(ge20)}", ""]
    json.dump(out, open(L.HERE / "explain.json", "w", encoding="utf-8"), indent=1)
    (L.HERE / "explain.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
