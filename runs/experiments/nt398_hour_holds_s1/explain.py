"""nt398_hour_holds_s1: exploratory checks after the verdicts (README "Tries log"; they change no verdict).

X1. The two descriptive 4-hour lines whose point edge is near +-20 bps: MOMG-q05-4h (the trailing-24h sign in the top
    5% of HAR-predicted volatility) and REV-p95-4h (against the largest 5% of trailing-24h moves). Per block: trades,
    E, the long twin (the same trades taken long) and BTC's block return; E without the block that contributes most;
    the share of E that the long twin explains.
X2. How many of the 22 descriptive fixed-hold lines clear both lower bounds, have both upper bounds below 0, or a point
    edge of at least 20 bps (with the count expected by chance as the caveat).
Reads results.json and <scratch>/blocks/*.npz; writes explain.json and explain.txt next to this file.
"""
import json

import numpy as np

import nt398_lib as L

RES = json.load(open(L.HERE / "results.json", encoding="utf-8"))


def block_trades(name):
    out = {}
    for b in L.BLOCKS:
        with np.load(L.SCRATCH / "blocks" / f"{b}.npz") as f:
            t = f[f"T|{name}"]
        out[b] = (1e4 * t[:, 3], 1e4 * t[:, 4], t[:, 2]) if len(t) else (np.zeros(0), np.zeros(0), np.zeros(0))
    return out


def x1(name):
    tr = block_trades(name)
    bh = dict(zip(L.BLOCKS, RES["references"]["BH1"]["pnl_blocks_c0"]))
    rows, all_e, all_r = [], [], []
    for b in L.BLOCKS:
        e, r, s = tr[b]
        all_e.append(e)
        all_r.append(r)
        rows.append({"block": b, "trades": int(len(e)), "E": float(e.mean()) if len(e) else None,
                     "sum_e": float(e.sum()), "long_twin": float(r.mean()) if len(r) else None,
                     "long_share": float(np.mean(s > 0)) if len(s) else None, "btc_block_return": float(bh[b])})
    e_all, r_all = np.concatenate(all_e), np.concatenate(all_r)
    E = float(e_all.mean())
    top = max(rows, key=lambda x: abs(x["sum_e"]))
    rest = [x for x in rows if x["block"] != top["block"]]
    e_wo = sum(x["sum_e"] for x in rest) / max(1, sum(x["trades"] for x in rest))
    return {"line": name, "E": E, "n_trades": int(len(e_all)), "long_twin": float(r_all.mean()),
            "side_minus_long_twin": E - float(r_all.mean()), "largest_block": top["block"],
            "largest_block_share_of_sum_e": top["sum_e"] / float(e_all.sum()) if e_all.sum() != 0 else None,
            "E_without_largest_block": e_wo, "blocks": rows}


def x2():
    lines = [g for g in RES["grid"] if not g["decided"] and "E" in g]
    both_lo = [g["name"] for g in lines if g["E"]["boot_lo"] > 0 and g["E"]["fold_lo"] > 0]
    both_hi = [g["name"] for g in lines if g["E"]["boot_hi"] < 0 and g["E"]["fold_hi"] < 0]
    ge20 = [g["name"] for g in lines if g["E"]["point"] >= 20]
    return {"n_descriptive_lines": len(lines), "both_lower_bounds_above_0": both_lo,
            "both_upper_bounds_below_0": both_hi, "point_at_least_20": ge20,
            "expected_by_chance_each_side_if_independent": 0.025 * len(lines)}


def main():
    out = {"X1": [x1("MOMG-q05-4h"), x1("REV-p95-4h")], "X2": x2()}
    json.dump(out, open(L.HERE / "explain.json", "w", encoding="utf-8"), indent=1)
    T = ["# nt398_hour_holds_s1 exploratory checks (after the verdicts; no verdict changes)", ""]
    for x in out["X1"]:
        T.append(f"## X1 {x['line']}: E {x['E']:+.2f} bps on {x['n_trades']} trades; long twin {x['long_twin']:+.2f}; "
                 f"side minus long twin {x['side_minus_long_twin']:+.2f}; largest block {x['largest_block']} "
                 f"({100 * x['largest_block_share_of_sum_e']:.0f}% of the summed edge); E without it "
                 f"{x['E_without_largest_block']:+.2f}")
        T.append("")
        T.append("| block | trades | E | long twin | long share | BTC block return |")
        T.append("|---|---|---|---|---|---|")
        for r in x["blocks"]:
            fmt = (lambda v: "n/a" if v is None else f"{v:+.1f}")
            ls = "n/a" if r["long_share"] is None else f"{r['long_share']:.2f}"
            T.append(f"| {r['block']} | {r['trades']} | {fmt(r['E'])} | {fmt(r['long_twin'])} | {ls} | "
                     f"{100 * r['btc_block_return']:+.1f}% |")
        T.append("")
    x = out["X2"]
    T += [f"## X2: of the {x['n_descriptive_lines']} descriptive fixed-hold lines",
          f"- both lower bounds above 0: {x['both_lower_bounds_above_0'] or 'none'}",
          f"- both upper bounds below 0: {x['both_upper_bounds_below_0'] or 'none'}",
          f"- point edge at least 20 bps: {x['point_at_least_20'] or 'none'}",
          f"- expected by chance on each side if the lines were independent: about "
          f"{x['expected_by_chance_each_side_if_independent']:.2f} (they are not: they share trades and blocks)"]
    (L.HERE / "explain.txt").write_text("\n".join(T) + "\n", encoding="utf-8")
    print("\n".join(T))


if __name__ == "__main__":
    main()
