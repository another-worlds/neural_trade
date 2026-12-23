"""NT-081 batch (NT-081, NT-145, NT-146, NT-150, NT-149): every registered strategy, before and after each item.

    python reference_backtests.py record <out.pkl>            # on the branch base, then after each item
    python reference_backtests.py compare <before.pkl> <after.pkl>

Cases: every registered strategy (discrete and exposure engine) at 0, 10 and 13 bps per side
(c0; c10 = fee 10; c13 = fee 10 + half-spread 1 + slippage 2), through ``backtest`` (the baselines included,
5 random seeds), on
* synthetic frames (seeded, as tests/test_backtest.py builds them; NT-016's script), in the default stop
  mode (high_low, sl_first) and in the two other modes (close, tp_first) that NT-150 changes;
* stored predictions of real runs, read-only from the main checkout: three reference-layout cells
  (reference_default, the bundled 30-day file) and two Binance timed-layout cells (funnel_night_v1_confirm),
  in the default stop mode.

Recorded exactly (arrays as float64, compared bit for bit): decisions, targets, the engine's trace, the trades
(``info`` included), the equity, gross equity, position and target paths, every summary key and every
baseline key. ``compare`` prints, per case group (source x strategy x cost x mode), which parts differ, with
the largest absolute difference of each differing number.
"""
from __future__ import annotations

import pickle
import sys
from collections import defaultdict
from dataclasses import asdict

import numpy as np

from neural_trade.evaluation.frame import HORIZONS, PredictionFrame
from neural_trade.experiments.scorer import BlockSignals, load_block
from neural_trade.strategy import BacktestConfig, Bars, SignalFrame, Strategies, backtest, build_strategy, var_scale_from

RUNS = "D:/Разобрать/nt/neural_trade/runs/scenarios/"
REAL = {
    "ref_f-1": "reference_default/20260929T093835Z-82a848f-fe691920-default__f-1__s0",
    "ref_f-2": "reference_default/20260929T092747Z-82a848f-40c92d2b-default__f-2__s0",
    "ref_f-3": "reference_default/20260929T091815Z-82a848f-dc68ab72-default__f-3__s0",
    "bin_ctl_f-10": "funnel_night_v1_confirm/20261201T184026Z-006d0d20-514b1470-control__f-10__s0-ea9dd3",
    "bin_hyg_f-8": "funnel_night_v1_confirm/20261201T204941Z-006d0d20-7fe61ec0-hygiene__f-8__s0-ea9dd3",
}
COSTS = {"c0": {}, "c10": {"fee_bps": 10.0}, "c13": {"fee_bps": 10.0, "half_spread_bps": 1.0, "slippage_bps": 2.0}}
MODES = {"hl": {}, "close": {"tp_sl_on": "close"}, "tpfirst": {"same_bar_tiebreak": "tp_first"}}
LOOSE = {"enhanced_multi_horizon": {"min_agreement": 0.0, "min_signal_strength": 0.0, "min_confidence": 0.0},
         "liberal": {"min_agreement": 0.0, "min_signal_strength": 0.0, "min_confidence": 0.0,
                     "require_direction_alignment": False}}


def _frame(n, seed, informative=True):
    rng = np.random.default_rng(seed)
    close = 100_000 + np.cumsum(rng.normal(0, 40, n + 20))
    lc = close[:n]
    y = np.stack([close[h:n + h] - lc for h in (10, 15, 20)], 1)
    noise = rng.normal(0, 60, (n, 3))
    delta = (y * 0.6 + noise) if informative else noise
    prob = 1 / (1 + np.exp(-delta / 40))
    var = rng.uniform(0.2, 1.5, (n, 3))
    f = PredictionFrame(y, lc, {h: delta[:, i] for i, h in enumerate(HORIZONS)},
                        {h: prob[:, i] for i, h in enumerate(HORIZONS)},
                        {h: var[:, i] for i, h in enumerate(HORIZONS)}, 250.0)
    return f, Bars.from_close(lc)


def _cfg(cost, mode, bar_minutes=1.0):
    return BacktestConfig(random_seeds=5, bar_minutes=bar_minutes, **COSTS[cost], **MODES[mode])


def sources():
    for seed in (3, 9, 21):
        f, bars = _frame(900, seed)
        vs = var_scale_from(f)
        yield f"syn{seed}", SignalFrame.build(f, vs), SignalFrame.build(_frame(900, seed + 100)[0], vs), bars, 1.0, \
            tuple(MODES)
    for key, rel in REAL.items():
        frame, bars, extra = load_block(RUNS + rel + "/predictions_oos.npz")
        cal, _, _ = load_block(RUNS + rel + "/predictions_cal.npz")
        sig = BlockSignals.build(cal, frame)
        yield key, sig.oos, sig.cal, bars, float(extra["bar_minutes"]), ("hl",)


def cases():
    for src, s, cal, bars, bm, modes in sources():
        for name in sorted(Strategies.list_names()):
            variants = {"default": {}}
            if name in LOOSE and src.startswith("syn"):
                variants["loose"] = LOOSE[name]
            for vname, params in variants.items():
                for cost in COSTS:
                    for mode in modes:
                        yield f"{src}|{name}|{vname}|{cost}|{mode}", s, bars, build_strategy(name, params, calibration=cal), \
                            _cfg(cost, mode, bm)


def snapshot(res):
    return {"decisions": res.decisions, "targets": res.targets, "trace": res._trace,
            "trades": [asdict(t) for t in res.trades],
            "equity": np.asarray(res.equity), "equity_gross": np.asarray(res.equity_gross),
            "position": np.asarray(res.position),
            "target_path": None if res.target_path is None else np.asarray(res.target_path),
            "summary": dict(res.summary), "baselines": {k: dict(v) for k, v in res.baselines.items()}}


def record(path):
    out = {}
    for key, s, bars, strat, cfg in cases():
        out[key] = snapshot(backtest(s, bars, strat, cfg))
    with open(path, "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    n_tr = sum(len(v["trades"]) for v in out.values())
    print(f"recorded {len(out)} cases, {n_tr} trades -> {path}")


def _same(a, b):
    """Exact equality, NaN equal to NaN, arrays bit for bit."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if a is None or b is None:
            return a is b
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (a != a and b != b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _maxdiff(a, b):
    try:
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.shape != b.shape:
            return float("inf")
        d = np.abs(a - b)
        d = d[np.isfinite(d)]
        return float(d.max()) if len(d) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def compare(before_path, after_path):
    before = pickle.load(open(before_path, "rb"))
    after = pickle.load(open(after_path, "rb"))
    groups = defaultdict(lambda: defaultdict(list))     # (src kind, strategy, cost, mode) -> part -> diffs
    totals = defaultdict(int)
    if set(before) != set(after):
        print(f"case sets differ: {sorted(set(before) ^ set(after))[:20]}")
    new_keys = set()
    for key in sorted(set(before) & set(after)):
        src, name, vname, cost, mode = key.split("|")
        kind = "syn" if src.startswith("syn") else ("ref" if src.startswith("ref") else "bin")
        g = (kind, name, cost, mode)
        totals[g] += 1
        b, a = before[key], after[key]
        for part in ("decisions", "targets", "trace", "trades"):
            if not _same(b[part], a[part]):
                groups[g][part].append(float(len(a[part]) - len(b[part])))
        for part in ("equity", "equity_gross", "position", "target_path"):
            if not _same(b[part], a[part]):
                groups[g][part].append(_maxdiff(b[part], a[part]))
        for k, v in b["summary"].items():
            if not _same(v, a["summary"].get(k)):
                groups[g][f"summary.{k}"].append(_maxdiff(v, a["summary"].get(k)))
        new_keys |= set(a["summary"]) - set(b["summary"])
        for bname, sb in b["baselines"].items():
            sa = a["baselines"].get(bname, {})
            for k, v in sb.items():
                if not _same(v, sa.get(k)):
                    groups[g][f"baselines.{bname}.{k}"].append(_maxdiff(v, sa.get(k)))
    n = len(before)
    print(f"compared {n} cases ({len(Strategies.list_names())} registered strategies); new summary keys after: "
          f"{sorted(new_keys)}")
    changed = {g: parts for g, parts in groups.items() if parts}
    if not changed:
        print("IDENTICAL: every decision, target, trace, trade, path, summary and baseline value is unchanged")
        return 0
    print(f"groups with a difference: {len(changed)} of {len(totals)}  (group = source kind | strategy | cost | mode)")
    for g in sorted(changed):
        print(f"  {'|'.join(g)}  ({totals[g]} cases)")
        for part, diffs in sorted(changed[g].items()):
            what = "max change of the count" if part in ("decisions", "targets", "trace", "trades") else "max |diff|"
            print(f"      {part}: {len(diffs)} cases, {what} {np.nanmax(np.abs(diffs)) if diffs else 0:.3g}")
    unchanged = sorted('|'.join(g) for g in totals if g not in changed)
    print(f"groups unchanged: {len(unchanged)}")
    return 1


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2])
    else:
        sys.exit(compare(sys.argv[2], sys.argv[3]))
