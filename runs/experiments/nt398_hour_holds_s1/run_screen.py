"""nt398_hour_holds_s1: run every line on every block (README "The arms", "References", "Reported, not decided"),
then check 5 (the engine).

    python run_screen.py            # -> <scratch>/blocks/<block>.npz per block: the per-bar net returns of every
                                    #    line at both costs ("R|<name>|c<cost>"), BHf of the side arms and controls
                                    #    ("R|BHf:<name>|c<cost>"), BH-1 ("R|BH1|c<cost>"), and every discrete line's
                                    #    cost-0 trade table ("T|<name>"); cells.json and checks5.json next to this file
    python run_screen.py --nulls    # the random-entry nulls of the six side arms and the six controls at both costs
                                    #    -> nulls.json (one resumable process)

The heavy files stay outside the repository (NT398_SCRATCH, default D:/Разобрать/nt/nt398_scratch).
"""
import json
import sys
import time

import numpy as np

import nt398_lib as L


def max_dd(x):
    e = np.concatenate([[1.0], np.cumprod(1.0 + x)])
    peak = np.maximum.accumulate(e)
    return float(np.max((peak - e) / peak))


def same_trades(t0, t1):
    return t0.shape == t1.shape and bool(np.array_equal(t0[:, [0, 1, 2]], t1[:, [0, 1, 2]]))


def expected_entries(cond, hold, n):
    """The entry bars of an arm that enters at every flat bar t <= n - 2 with cond[t] (run_backtest's timing: entry at
    t + 1, time exit at the open of e + hold, flat and deciding again at that bar), and the number of flat decision
    bars skipped because cond was False there."""
    out, skipped, t = [], 0, 0
    while t <= n - 2:
        if cond[t]:
            e = t + 1
            out.append(e)
            if e + hold > n - 1:
                break
            t = e + hold
        else:
            skipped += 1
            t += 1
    return np.asarray(out, int), skipped


def peak_memory_gb():
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2 ** 30, 2)
    except Exception:
        return None


def run_block(c, m, chk):
    bs = L.block_signals(c, m)
    bk = bs.block
    n = len(bk.a_oos)
    store, tabs = {}, {}
    info = {"block": bk.key, "set": bk.set, "fold": bk.fold, "seed": bk.seed, "run_id": bk.run_id,
            "oos_first": str(m.TS.iloc[bk.a_oos[0]]), "oos_last": str(m.TS.iloc[bk.a_oos[-1]]), "n_oos": n,
            "har_tau": {L.qtag(q): v for q, v in bs.tau.items()},
            "absz_thr": {f"H{H}|{L.ptag(p)}": v for (H, p), v in bs.zthr.items()},
            "lin_cal_median": {str(H): v for H, v in bs.lin_median.items()}, "rates_oos": bs.rates, "runs": {},
            "shares_entries_with_control": {}}
    for name, spec in bs.arms.items():
        per_cost = {}
        for cost in L.COSTS:
            ct = L.ctag(cost)
            r = L.run_arm(bs, name, cost)
            x = L.net_returns(r)
            store[f"R|{name}|{ct}"] = x
            rec = {"total_return": float(np.prod(1.0 + x) - 1.0), "sharpe_net": float(r.summary["sharpe_net"]),
                   "max_drawdown": max_dd(x), "exposure": L.exposure(r), "n_trades": int(r.summary["n_trades"]),
                   "gross_pnl": float(r.summary["gross_pnl"]), "traded_notional": float(r.summary["traded_notional"]),
                   "initial_equity": float(r.config.initial_equity)}
            if spec["kind"] == "exposure":
                rec["breakeven_cost_bps"] = float(r.summary["breakeven_cost_bps"])
            else:
                per_cost[ct] = L.trade_table(r)
            info["runs"][f"{name}|{ct}"] = rec
            if name in L.SIDE_ARMS or name in L.CONTROLS:
                f = L.exposure(r)
                rb = L.run_bhf(bs, f, cost)
                store[f"R|BHf:{name}|{ct}"] = L.net_returns(rb)
                info["runs"][f"BHf:{name}|{ct}"] = {"size": f, "exposure": L.exposure(rb),
                                                    "sharpe_net": float(rb.summary["sharpe_net"])}
        if spec["kind"] == "discrete":
            t0 = per_cost["c0"]
            store[f"T|{name}"] = t0
            tabs[name] = t0
            # ---- check 5 (a) and (b)
            non_eow = t0[t0[:, 5] == 0]
            if not bool(np.all(non_eow[:, 1] - non_eow[:, 0] == spec["H"])):
                chk["hold_exact"] = False
                chk["notes"].append(f"{bk.key} {name}: a non-EOW trade does not hold {spec['H']} bars")
            if not same_trades(per_cost["c0"], per_cost["c10"]):
                chk["same_at_both_costs"] = False
                chk["notes"].append(f"{bk.key} {name}: trades differ between costs")
    for cost in L.COSTS:
        ct = L.ctag(cost)
        store[f"R|BH1|{ct}"] = L.net_returns(L.run_bh1(bs, cost))
    # ---- check 5 (c): a side arm and its control share entries where the side is not 0 at any control entry
    for arm in L.SIDE_ARMS:
        ctl = L.CONTROL_OF[arm]
        tc, ta = tabs[ctl], tabs[arm]
        dec = tc[:, 0].astype(int) - 1                     # decided at the close before the entry bar
        defined = bool(np.all(bs.arms[arm]["side"][dec] != 0))
        shared = bool(ta.shape == tc.shape and np.array_equal(ta[:, :2], tc[:, :2]))
        info["shares_entries_with_control"][arm] = shared
        if defined:
            if not shared:
                chk["shared_entries"] = False
                chk["notes"].append(f"{bk.key} {arm}: entries differ from {ctl}'s although the side is defined")
        else:
            chk["notes"].append(f"{bk.key} {arm}: the side is 0 at {int(np.sum(bs.arms[arm]['side'][dec] == 0))} "
                                f"of {ctl}'s entries; shared entries not required (they "
                                f"{'do' if shared else 'do not'} coincide)")
    # ---- check 5 (d): MOM, its grid lines and LIN enter at every flat bar where their side is not 0
    for name, spec in bs.arms.items():
        if spec["family"] in ("MOM", "LIN"):
            exp, skipped = expected_entries(spec["side"] != 0, spec["H"], n)
            if not np.array_equal(tabs[name][:, 0].astype(int), exp):
                chk["every_flat_bar"] = False
                chk["notes"].append(f"{bk.key} {name}: entries are not at every flat bar")
            if skipped:
                chk["zero_side_flat_bars"][f"{bk.key}|{name}"] = skipped
    out_dir = L.SCRATCH / "blocks"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{bk.key}.npz", **store)
    return info


def run_arms():
    t0 = time.time()
    m = L.Market398()
    cells = []
    chk = {"hold_exact": True, "same_at_both_costs": True, "shared_entries": True, "every_flat_bar": True,
           "zero_side_flat_bars": {}, "notes": []}
    for c in L.CELLS0:
        info = run_block(c, m, chk)
        cells.append(info)
        print(f"{info['block']} done ({time.time() - t0:.0f} s, peak {peak_memory_gb()} GB)", flush=True)
    chk["all_ok"] = bool(chk["hold_exact"] and chk["same_at_both_costs"] and chk["shared_entries"]
                         and chk["every_flat_bar"])
    chk["seconds"] = round(time.time() - t0, 1)
    chk["peak_memory_gb"] = peak_memory_gb()
    json.dump(cells, open(L.HERE / "cells.json", "w", encoding="utf-8"), indent=1, default=str)
    json.dump(chk, open(L.HERE / "checks5.json", "w", encoding="utf-8"), indent=1)
    print("check 5:", {k: v for k, v in chk.items() if k not in ("notes",)})
    for note in chk["notes"]:
        print("  -", note)
    print(f"-> {L.SCRATCH / 'blocks'} ({time.time() - t0:.0f} s)")
    if not chk["all_ok"]:
        sys.exit(1)


# ------------------------------------------------------------------ the random-entry nulls (descriptive)
NULL_KEYS = ("n_seeds", "trade_rate", "hold_bars", "size_frac", "random_mean_total_return", "random_mean_sharpe_net",
             "random_p05_total_return", "random_p95_total_return", "random_mean_gross_return",
             "percentile_total_return", "percentile_sharpe_net", "percentile_gross_return")


N_SEEDS = 100


def null_params(bk, result):
    """random_same_frequency's matching (strategy.backtest, unchanged): the trade rate over the flat bars, the mean
    holding time (rounded, at least 1) and the mean entry size."""
    from neural_trade.strategy.backtest import _mean_fill_size

    n_tr = result.summary["n_trades"]
    if n_tr == 0:
        return None
    hold = max(1, int(round(result.summary["avg_hold_bars"])) or 1)
    flat_bars = max(1, len(bk.bars) - int(result.summary["exposure"] * len(bk.bars)))
    return (min(1.0, n_tr / flat_bars), hold, _mean_fill_size(result))


def null_draws(bk, params, cfg):
    """The 100 RandomSignal backtests of random_same_frequency (seeds 0..99) for the matched parameters."""
    from neural_trade.strategy.backtest import run_backtest
    from neural_trade.strategy.strategies import RandomSignal

    rate, hold, size = params
    init = float(cfg.initial_equity)
    rets, sharpes, grosses = [], [], []
    for seed in range(N_SEEDS):
        r = run_backtest(bk.signals.oos, bk.bars, RandomSignal(trade_rate=rate, hold_bars=hold, seed=seed,
                                                                size_frac=size), cfg)
        rets.append(r.summary["total_return"])
        sharpes.append(r.summary["sharpe_net"])
        grosses.append(r.summary["gross_pnl"] / init)
    return np.array(rets), np.array(sharpes), np.array(grosses)


def null_summary(result, params, draws, cfg):
    """The keys random_same_frequency returns, from the draws, for ``result``."""
    if params is None:
        return {"n_seeds": 0, "percentile_total_return": float("nan"), "percentile_sharpe_net": float("nan")}
    rets, sharpes, grosses = draws
    gross = result.summary.get("gross_pnl", 0.0) / float(cfg.initial_equity)
    return {"n_seeds": N_SEEDS, "trade_rate": params[0], "hold_bars": params[1], "size_frac": params[2],
            "random_mean_total_return": float(rets.mean()), "random_mean_sharpe_net": float(sharpes.mean()),
            "random_p05_total_return": float(np.percentile(rets, 5)),
            "random_p95_total_return": float(np.percentile(rets, 95)),
            "random_mean_gross_return": float(grosses.mean()),
            "percentile_total_return": float(100.0 * np.mean(rets < result.summary["total_return"])),
            "percentile_sharpe_net": float(100.0 * np.mean(sharpes < result.summary["sharpe_net"])),
            "percentile_gross_return": float(100.0 * np.mean(grosses < gross))}


def _null_block(c, m, verify=False):
    """Each side arm's null at both costs; its control is scored on the same draws when their matched parameters are
    equal (the same rate, hold and size give the same 100 random runs), and gets its own draws otherwise. With
    ``verify``, every side arm's summary at cost 0 is compared with strategy.backtest.random_same_frequency itself."""
    from neural_trade.strategy.backtest import random_same_frequency

    bs = L.block_signals(c, m)
    bk = bs.block
    rec = {"block": bk.key, "set": bk.set, "fold": bk.fold, "verified_against_library": [], "controls_own_draws": []}
    for arm in L.SIDE_ARMS:
        ctl = L.CONTROL_OF[arm]
        for cost in L.COSTS:
            cfg = L.bt_config(cost)
            ra, rc = L.run_arm(bs, arm, cost), L.run_arm(bs, ctl, cost)
            pa, pc = null_params(bk, ra), null_params(bk, rc)
            da = null_draws(bk, pa, cfg) if pa is not None else None
            if pc == pa:
                dc = da
            else:
                dc = null_draws(bk, pc, cfg) if pc is not None else None
                rec["controls_own_draws"].append(f"{ctl}|{L.ctag(cost)}")
            for name, r, p, d in ((arm, ra, pa, da), (ctl, rc, pc, dc)):
                s = null_summary(r, p, d, cfg)
                s.update(sharpe_net=float(r.summary["sharpe_net"]), total_return=float(r.summary["total_return"]),
                         gross_return=float(r.summary["gross_pnl"]) / float(cfg.initial_equity),
                         n_trades=int(r.summary["n_trades"]))
                rec[f"{name}|{L.ctag(cost)}"] = s
            if verify and cost == 0.0:
                lib = random_same_frequency(bk.signals.oos, bk.bars, ra, cfg, seeds=N_SEEDS)
                mine = rec[f"{arm}|c0"]
                same = all((lib.get(k) == mine.get(k)) or (isinstance(lib.get(k), float) and isinstance(mine.get(k), float)
                                                           and abs(lib[k] - mine[k]) <= 1e-12)
                           for k in NULL_KEYS)
                rec["verified_against_library"].append({"arm": arm, "equal": bool(same)})
                if not same:
                    raise SystemExit(f"null reimplementation differs from random_same_frequency on {bk.key} {arm}")
    return rec


def run_nulls():
    """One process (RUNBOOK "Traps on this machine"). Resumable: each block's record is appended to
    <scratch>/nulls_partial.jsonl and a restart skips the blocks already there. On the first block every side arm's
    cost-0 null is also computed by strategy.backtest.random_same_frequency and must equal this file's draws."""
    t0 = time.time()
    m = L.Market398()
    part = L.SCRATCH / "nulls_partial.jsonl"
    part.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if part.exists():
        for line in part.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["block"]] = rec
    with open(part, "a", encoding="utf-8") as fh:
        for c in L.CELLS0:
            key = f"{c[0]}{c[2]}"
            if key in done:
                continue
            rec = _null_block(c, m, verify=(key == L.BLOCKS[0]))
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            done[key] = rec
            print(f"{key} nulls done ({time.time() - t0:.0f} s, peak {peak_memory_gb()} GB)", flush=True)
    out = {"seconds_this_run": round(time.time() - t0, 1), "peak_memory_gb": peak_memory_gb(),
           "blocks": [done[f"{c[0]}{c[2]}"] for c in L.CELLS0]}
    json.dump(out, open(L.HERE / "nulls.json", "w", encoding="utf-8"), indent=1, default=str)
    print(f"nulls.json written ({time.time() - t0:.0f} s, peak {peak_memory_gb()} GB)")


if __name__ == "__main__":
    run_nulls() if "--nulls" in sys.argv else run_arms()
