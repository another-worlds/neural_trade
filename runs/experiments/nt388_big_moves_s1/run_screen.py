"""nt388_big_moves_s1: run every arm, the grid and the references on every cell (README "The arms", "References",
"Reported, not decided"), then check 5 (the engine).

    python run_screen.py            # -> <scratch>/cells/<block>_s<seed>.npz per cell: the per-bar net returns of
                                    #    every arm and setting at both costs, BHf, BH-1 and CQ-1 (keys
                                    #    "R|<series>|c<cost>") and every trade table at cost 0 ("T|<arm>|<setting>");
                                    #    cells.json (light) and checks5.json next to this file
    python run_screen.py --nulls    # the random-entry nulls of the 6 arms at both costs -> nulls.json

The heavy files stay outside the repository (NT388_SCRATCH, default D:/Разобрать/nt/nt388_scratch).
"""
import json
import sys
import time

import numpy as np

import nt388_lib as L

V = L.V
PRIMARY = L.tag(L.Q_PRIMARY, L.H_PRIMARY)


def same_trades(t0, t1):
    return t0.shape == t1.shape and bool(np.array_equal(t0[:, [0, 1, 2]], t1[:, [0, 1, 2]]))


def max_dd(x):
    e = np.concatenate([[1.0], np.cumprod(1.0 + x)])
    peak = np.maximum.accumulate(e)
    return float(np.max((peak - e) / peak))


def _bh1():
    from neural_trade.strategy.strategies import Strategies

    return Strategies.build("buy_and_hold")


def run_cell(c, m, chk):
    cs = L.cell_signals(c, m)
    cell = cs.cell
    key = f"{cell.block}|s{cell.seed}"
    n = len(cell.a_oos)
    store = {}
    info = {"cell": key, "set": cell.set, "fold": cell.fold, "seed": cell.seed, "run_id": cell.run_id,
            "oos_first": str(m.TS.iloc[cell.a_oos[0]]), "oos_last": str(m.TS.iloc[cell.a_oos[-1]]), "n_oos": n,
            "direction_signal": cell.frame.meta.get("direction_signal"), "lines": cs.lines, "tau": {},
            "gate_rate_oos": {}, "runs": {}}
    for src in ("HAR", "NET", "RV"):
        for q in L.QS:
            qk = f"{src}|q{int(round(q * 1000)):03d}"
            info["tau"][qk] = cs.tau(src, q)
            info["gate_rate_oos"][qk] = float(cs.gate(src, q).mean())
    combos = [(a, q, h) for a in L.ARMS for q in L.QS for h in L.HS] + [(a, L.Q_PRIMARY, L.H_PRIMARY) for a in L.EXTRAS]
    for arm, q, h in combos:
        tg = L.tag(q, h)
        tabs = {}
        for cost in L.COSTS:
            ct = L.ctag(cost)
            r = L.run_arm(cs, arm, q, h, cost)
            x = L.net_returns(r)
            tabs[ct] = L.trade_table(r)
            store[f"R|{arm}|{tg}|{ct}"] = x
            info["runs"][f"{arm}|{tg}|{ct}"] = {"n_trades": int(r.summary["n_trades"]),
                                                "total_return": float(np.prod(1 + x) - 1),
                                                "sharpe_net": float(r.summary["sharpe_net"]), "max_drawdown": max_dd(x),
                                                "exposure": L.exposure(r)}
            if tg == PRIMARY and arm in L.ARMS:
                f = L.exposure(r)
                rb = L.run_bhf(cs, f, cost)
                store[f"R|BHf:{arm}|{tg}|{ct}"] = L.net_returns(rb)
                info["runs"][f"BHf:{arm}|{tg}|{ct}"] = {"size": f, "exposure": L.exposure(rb),
                                                         "sharpe_net": float(rb.summary["sharpe_net"])}
        store[f"T|{arm}|{tg}"] = tabs["c0"]
        # ---- check 5 (a) and (b)
        t0 = tabs["c0"]
        non_eow = t0[t0[:, 5] == 0]
        chk["hold_exact"] &= bool(np.all(non_eow[:, 1] - non_eow[:, 0] == h))
        if not same_trades(tabs["c0"], tabs["c10"]):
            chk["same_at_both_costs"] = False
            chk["notes"].append(f"{key} {arm} {tg}: trades differ between costs")
    # ---- references at both costs
    for cost in L.COSTS:
        ct = L.ctag(cost)
        rb1 = L.run_backtest(cell.signals.oos, cell.bars, _bh1(), L.bt_config(cost))
        store[f"R|BH1|ref|{ct}"] = L.net_returns(rb1)
        rq, _, _ = V.cq_default(cell, cost)
        store[f"R|CQ-1|ref|{ct}"] = L.net_returns(rq)
        info["runs"][f"CQ-1|ref|{ct}"] = {"n_trades": int(rq.summary["n_trades"]),
                                          "sharpe_net": float(rq.summary["sharpe_net"])}
        if cost == 0.0:
            store["T|CQ-1|ref"] = L.trade_table(rq)
    # ---- check 5 (c): H-LONG, H-NETm and H-REVa share entries where both side rules give a side
    tl = store[f"T|H-LONG|{PRIMARY}"]
    dec = tl[:, 0].astype(int) - 1                      # decided at the close before the entry bar
    defined = bool(np.all(cs.side["NETm"][dec] != 0) and np.all(cs.side["REVa"][dec] != 0))
    shared = all(np.array_equal(store[f"T|{a}|{PRIMARY}"][:, 0], tl[:, 0]) for a in L.EXTRAS)
    if defined:
        chk["shared_entries"] &= shared
        chk["shared_cells"].append(key)
    else:
        chk["notes"].append(f"{key}: a side rule gives no side at an H-LONG entry; shared entries not required "
                            f"(they {'do' if shared else 'do not'} coincide)")
    out_dir = L.SCRATCH / "cells"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{cell.block}_s{cell.seed}.npz", **store)
    return info, {k: v for k, v in store.items() if k.startswith("T|")}


def run_arms():
    t0 = time.time()
    m = L.Market388()
    cells, trade_tabs = [], {}
    chk = {"hold_exact": True, "same_at_both_costs": True, "shared_entries": True, "shared_cells": [], "notes": []}
    for c in L.CELLS:
        info, tabs = run_cell(c, m, chk)
        cells.append(info)
        trade_tabs[info["cell"]] = tabs
        print(f"{info['cell']} done ({time.time() - t0:.0f} s)", flush=True)
    # check 5 (d), informational: the seed-independent arms trade the same on the three seeds of a set B block
    same_seed = True
    for b in [x for x in L.BLOCKS if x.startswith("B")]:
        for arm in [a for a in L.ARMS if a not in L.SEED_DEPENDENT]:
            for tg in [L.tag(q, h) for q in L.QS for h in L.HS]:
                tabs = [trade_tabs[f"{b}|s{s}"][f"T|{arm}|{tg}"] for s in (0, 1, 2)]
                same_seed &= all(same_trades(tabs[0], t) for t in tabs[1:])
    chk["seed_independent_arms_equal_across_seeds"] = bool(same_seed)
    chk["all_ok"] = bool(chk["hold_exact"] and chk["same_at_both_costs"] and chk["shared_entries"])
    json.dump(cells, open(L.HERE / "cells.json", "w", encoding="utf-8"), indent=1, default=str)
    json.dump(chk, open(L.HERE / "checks5.json", "w", encoding="utf-8"), indent=1)
    print("check 5:", {k: v for k, v in chk.items() if k not in ("notes", "shared_cells")},
          "| cells with shared entries:", len(chk["shared_cells"]), "| notes:", len(chk["notes"]))
    for note in chk["notes"]:
        print("  -", note)
    print(f"-> {L.SCRATCH / 'cells'} ({time.time() - t0:.0f} s)")
    if not chk["all_ok"]:
        sys.exit(1)


# ------------------------------------------------------------------ the random-entry nulls (descriptive)
_M = None


def _init():
    global _M
    _M = L.Market388()


def _null_cell(c):
    from neural_trade.strategy.backtest import random_same_frequency

    cs = L.cell_signals(c, _M)
    cell = cs.cell
    rec = {"cell": f"{cell.block}|s{cell.seed}", "set": cell.set, "fold": cell.fold, "seed": cell.seed}
    for arm in L.ARMS:
        if arm not in L.SEED_DEPENDENT and cell.seed != 0:
            continue
        for cost in L.COSTS:
            cfg = L.bt_config(cost)
            r = L.run_arm(cs, arm, L.Q_PRIMARY, L.H_PRIMARY, cost)
            nul = random_same_frequency(cell.signals.oos, cell.bars, r, cfg, seeds=100)
            d = {k: nul.get(k) for k in ("n_seeds", "trade_rate", "hold_bars", "size_frac", "random_mean_total_return",
                                         "random_mean_sharpe_net", "random_p05_total_return", "random_p95_total_return",
                                         "random_mean_gross_return", "percentile_total_return", "percentile_sharpe_net",
                                         "percentile_gross_return")}
            d.update(sharpe_net=float(r.summary["sharpe_net"]), total_return=float(r.summary["total_return"]),
                     gross_return=float(r.summary["gross_pnl"]) / float(cfg.initial_equity),
                     n_trades=int(r.summary["n_trades"]))
            rec[f"{arm}|{L.ctag(cost)}"] = d
    return rec


def peak_memory_gb():
    """The process's peak working set (Windows, psutil), or None."""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2 ** 30, 2)
    except Exception:
        return None


def run_nulls():
    """One process (RUNBOOK "Traps on this machine": one light process at a time, after the 2026-12-04 18:50
    incident; the first, 3-worker run was killed after 3 cells). Resumable: each cell's record is appended to
    <scratch>/nulls_partial.jsonl and a restart skips the cells already there."""
    t0 = time.time()
    _init()
    part = L.SCRATCH / "nulls_partial.jsonl"
    done = {}
    if part.exists():
        for line in part.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["cell"]] = rec
    with open(part, "a", encoding="utf-8") as fh:
        for c in L.CELLS:
            key = f"{c[0]}{c[2]}|s{c[3]}"
            if key in done:
                continue
            rec = _null_cell(c)
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            done[key] = rec
            print(f"{key} nulls done ({time.time() - t0:.0f} s, peak {peak_memory_gb()} GB)", flush=True)
    out = [done[f"{c[0]}{c[2]}|s{c[3]}"] for c in L.CELLS]
    json.dump(out, open(L.HERE / "nulls.json", "w", encoding="utf-8"), indent=1, default=str)
    print(f"nulls.json written ({time.time() - t0:.0f} s, peak {peak_memory_gb()} GB)")


if __name__ == "__main__":
    run_nulls() if "--nulls" in sys.argv else run_arms()
