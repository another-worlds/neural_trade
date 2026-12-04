"""vol_sizing_s1: run every arm on every cell (README "Part 1", "Part 2", "Costs").

    python run_screen.py            # the arms -> <scratch>/vs1_arrays.npz (per-bar returns) + cells.json (light)
    python run_screen.py --nulls    # the cost-0 nulls (descriptive) -> nulls.json

The per-bar arrays are heavy (about 200 MB) and stay outside the repository (VS1_SCRATCH, default the session
scratchpad on C:, since D: has under 5 GB free); cells.json, nulls.json and the analysis outputs are committed.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import vs1_lib as L
from neural_trade.strategy.backtest import circular_shift_null, random_same_frequency, run_backtest
from neural_trade.strategy.strategies import Strategies

SCRATCH = Path(os.environ.get("VS1_SCRATCH", "C:/Users/Step/AppData/Local/Temp/claude/4114ecd83f67b572/"
                                             "574071de-1b33-4e29-8c38-362b67f1e890/scratchpad"))
F = L.FIRST_FILL


def tag(cost):
    return f"c{int(cost)}"


def part1(cell, arrays, info, key):
    srcs = {"net": (cell.signals.cal, cell.signals.oos, "model"),
            "HAR": (*cell.har_signals(), "model"),
            "EWMA": (cell.signals.cal, cell.signals.oos, "ewma")}
    for band in L.BANDS:
        for cost in L.COSTS:
            bt = f"b{int(round(band * 100)):02d}_{tag(cost)}"
            r1 = L.bh1(cell.signals.oos, cell.bars, band, cost)
            n1, g1 = L.bar_returns(r1)
            arrays[f"{key}|BH1|{bt}|net"] = n1[F:]
            info[f"BH1|{bt}"] = {"turnover": r1.summary["turnover"], "mean_exposure": float(np.mean(r1.position[F:]))}
            for name, (cal_s, oos_s, src) in srcs.items():
                r_vt, r_bh, w_bar, s_star = L.vt_pair(cal_s, oos_s, cell.bars, src, band, cost)
                nv, gv = L.bar_returns(r_vt)
                nb, gb = L.bar_returns(r_bh)
                arrays[f"{key}|VT-{name}|{bt}|net"] = nv[F:]
                arrays[f"{key}|VT-{name}|{bt}|gross"] = gv[F:]
                arrays[f"{key}|VT-{name}|{bt}|pos"] = r_vt.position[F:]
                arrays[f"{key}|BHm-{name}|{bt}|net"] = nb[F:]
                arrays[f"{key}|BHm-{name}|{bt}|gross"] = gb[F:]
                tg = [d["target"] for d in r_vt.targets if d["target"] is not None]
                info[f"VT-{name}|{bt}"] = {
                    "sigma_star": s_star, "w_bar": w_bar, "n_rebalances": r_vt.summary["n_rebalances"],
                    "turnover": r_vt.summary["turnover"], "cost_drag": r_vt.summary["cost_drag"],
                    "cap_share": float(np.mean(np.asarray(tg) >= 1.0 - 1e-12)) if tg else float("nan"),
                    "min_target": float(np.min(tg)) if tg else float("nan")}
                info[f"BHm-{name}|{bt}"] = {"turnover": r_bh.summary["turnover"],
                                            "n_rebalances": r_bh.summary["n_rebalances"],
                                            "mean_exposure": float(np.mean(r_bh.position[F:]))}


def trades_of(r):
    return [(t.entry_bar, t.exit_bar, t.side) for t in r.trades]


def part2(cell, arrays, info, key):
    close_c = cell.signals.cal.close
    size_src = {"net": (cell.signals.cal.sigma[:, 1], cell.signals.oos.sigma[:, 1]),
                "HAR": (cell.har_cal[:, 1], cell.har_oos[:, 1])}
    for cost in L.COSTS:
        t = tag(cost)
        r1, _, cfg = L.cq_default(cell, cost)
        arrays[f"{key}|CQ-1|{t}|net"] = L.bar_returns(r1)[0]
        ref = trades_of(r1)
        info[f"CQ-1|{t}"] = {"n_trades": r1.summary["n_trades"], "turnover": r1.summary["turnover"],
                             "mean_size": 1.0, "sharpe_net": r1.summary["sharpe_net"]}
        bh = run_backtest(cell.signals.oos, cell.bars, Strategies.build("buy_and_hold"), cfg)
        arrays[f"{key}|BH|{t}|net"] = L.bar_returns(bh)[0]
        for name, (sc, so) in size_src.items():
            s_star = L.cal_median(sc, close_c)
            rx, _, _ = L.cq_sized(cell, so, s_star, cost)
            m_size = L.mean_entry_size(rx)
            rm, _, _ = L.cq_sized(cell, so, s_star, cost, fixed=m_size)
            assert trades_of(rx) == ref and trades_of(rm) == ref, f"{key} {name}: the sized arm traded other bars"
            sizes = np.asarray([d["size"] for d in rx.decisions], float)
            arrays[f"{key}|CQ-{name}|{t}|net"] = L.bar_returns(rx)[0]
            arrays[f"{key}|CQm-{name}|{t}|net"] = L.bar_returns(rm)[0]
            info[f"CQ-{name}|{t}"] = {"sigma_star": s_star, "mean_size": m_size, "n_trades": rx.summary["n_trades"],
                                      "turnover": rx.summary["turnover"],
                                      "cap_share": float(np.mean(sizes >= 1.0 - 1e-12)) if len(sizes) else float("nan"),
                                      "min_size": float(np.min(sizes)) if len(sizes) else float("nan")}
            info[f"CQm-{name}|{t}"] = {"mean_size": m_size, "turnover": rm.summary["turnover"]}


def run_arms():
    mk = L.Market()
    arrays, cells = {}, []
    t0 = time.time()
    for c in L.CELLS:
        cell = L.load_cell(c, mk)
        key = f"{cell.block}|s{cell.seed}"
        info = {"cell": key, "set": cell.set, "fold": cell.fold, "seed": cell.seed, "run_id": cell.run_id,
                "oos_first": str(mk.TS.iloc[cell.a_oos[0]]), "oos_last": str(mk.TS.iloc[cell.a_oos[-1]]),
                "n_oos": int(len(cell.a_oos)), "active_first": str(mk.TS.iloc[cell.a_oos[F]]),
                "direction_signal": cell.frame.meta.get("direction_signal")}
        part1(cell, arrays, info, key)
        part2(cell, arrays, info, key)
        cells.append(info)
        print(f"{key} done ({time.time() - t0:.0f} s)", flush=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCRATCH / "vs1_arrays.npz", **arrays)
    json.dump(cells, open(L.HERE / "cells.json", "w", encoding="utf-8"), indent=1, default=str)
    print("arrays:", len(arrays), "->", SCRATCH / "vs1_arrays.npz")


def run_nulls():
    """Cost 0 only (README: the null percentiles are descriptive, at the default cost). Part 1 at band 0.10: the
    circular-shift timing null of each VT arm (HAR and EWMA are seed-independent: seed 0 only); Part 2: the
    size-matched random null of CQ-1, CQ-net and CQ-HAR. 100 draws each."""
    mk = L.Market()
    out = []
    t0 = time.time()
    for c in L.CELLS:
        cell = L.load_cell(c, mk)
        key = f"{cell.block}|s{cell.seed}"
        cfg0 = L.bt_config(0.0)
        rec = {"cell": key, "fold": cell.fold, "set": cell.set, "seed": cell.seed}
        srcs = {"net": (cell.signals.cal, cell.signals.oos, "model"),
                "HAR": (*cell.har_signals(), "model"),
                "EWMA": (cell.signals.cal, cell.signals.oos, "ewma")}
        for name, (cal_s, oos_s, src) in srcs.items():
            if name != "net" and cell.seed != 0:
                continue
            r_vt, _, _, _ = L.vt_pair(cal_s, oos_s, cell.bars, src, 0.10, 0.0)
            nul = circular_shift_null(oos_s, cell.bars, r_vt, cfg0, seeds=100)
            rec[f"VT-{name}"] = {k: nul[k] for k in ("percentile_sharpe_net", "percentile_total_return",
                                                     "random_mean_sharpe_net", "random_mean_total_return",
                                                     "random_p05_total_return", "random_p95_total_return")}
            rec[f"VT-{name}"]["sharpe_net"] = r_vt.summary["sharpe_net"]
        size_src = {"net": (cell.signals.cal.sigma[:, 1], cell.signals.oos.sigma[:, 1]),
                    "HAR": (cell.har_cal[:, 1], cell.har_oos[:, 1])}
        arms = {"CQ-1": L.cq_default(cell, 0.0)[0]}
        for name, (sc, so) in size_src.items():
            arms[f"CQ-{name}"] = L.cq_sized(cell, so, L.cal_median(sc, cell.signals.cal.close), 0.0)[0]
        for name, r in arms.items():
            nul = random_same_frequency(cell.signals.oos, cell.bars, r, cfg0, seeds=100)
            rec[name] = {k: nul.get(k) for k in ("percentile_sharpe_net", "percentile_total_return",
                                                 "random_mean_sharpe_net", "random_mean_total_return",
                                                 "random_p05_total_return", "random_p95_total_return", "size_frac",
                                                 "trade_rate", "hold_bars")}
            rec[name]["sharpe_net"] = r.summary["sharpe_net"]
        out.append(rec)
        print(f"{key} nulls done ({time.time() - t0:.0f} s)", flush=True)
    json.dump(out, open(L.HERE / "nulls.json", "w", encoding="utf-8"), indent=1, default=str)


if __name__ == "__main__":
    run_nulls() if "--nulls" in sys.argv else run_arms()
