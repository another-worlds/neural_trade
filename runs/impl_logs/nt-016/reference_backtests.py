"""NT-016 / NT-409: every registered strategy's decisions, trades, P&L and summary, before and after.

    python reference_backtests.py record <out.json>     # on the base commit
    python reference_backtests.py compare <before.json> <after.json>

Each case is one registered strategy on one synthetic frame (seeded, as tests/test_backtest.py builds them) at
one cost profile, run through ``backtest`` (the baselines included). Recorded exactly (floats by repr):
the decisions, the trades without ``info``, each trade's ``info`` without the new key ``tier``, the equity and
gross equity paths, the position path, every summary key and every baseline key. ``compare`` requires every
value recorded before to be identical after (new summary keys are allowed and listed; nothing else may differ).
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict

import numpy as np

from neural_trade.evaluation.frame import HORIZONS, PredictionFrame
from neural_trade.strategy import BacktestConfig, Bars, SignalFrame, Strategies, backtest, build_strategy, var_scale_from

NEW_KEYS = {"avg_win", "avg_loss", "expectancy", "n_long", "gross_long", "net_long", "n_short", "gross_short",
            "net_short"}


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


def _r(x):
    """A JSON-safe exact value: floats by repr (nan / inf included), arrays as lists of those."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _r(v) for k, v in x.items()}
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return repr(float(x))
    return x


# Extra knobs that make the multi-horizon strategies enter on every tier (the defaults rarely reach "high").
LOOSE = {"enhanced_multi_horizon": {"min_agreement": 0.0, "min_signal_strength": 0.0, "min_confidence": 0.0},
         "liberal": {"min_agreement": 0.0, "min_signal_strength": 0.0, "min_confidence": 0.0,
                     "require_direction_alignment": False}}
COSTS = {"zero": BacktestConfig(random_seeds=5),
         "priced": BacktestConfig(fee_bps=10.0, half_spread_bps=1.0, slippage_bps=2.0, random_seeds=5)}


def cases():
    for seed in (3, 9, 21):
        f, bars = _frame(900, seed)
        vs = var_scale_from(f)
        cal = SignalFrame.build(_frame(900, seed + 100)[0], vs)
        s = SignalFrame.build(f, vs)
        for name in sorted(Strategies.list_names()):
            variants = {"default": {}}
            if name in LOOSE:
                variants["loose"] = LOOSE[name]
            for vname, params in variants.items():
                for cname, cfg in COSTS.items():
                    yield f"{name}|{vname}|seed{seed}|{cname}", s, bars, build_strategy(name, params, calibration=cal), cfg


def record(path):
    out = {}
    for key, s, bars, strat, cfg in cases():
        res = backtest(s, bars, strat, cfg)
        trades = []
        for t in res.trades:
            row = asdict(t)
            info = row.pop("info")
            trades.append({**_r(row), "info": _r({k: v for k, v in info.items() if k != "tier"}),
                           "tier": info.get("tier")})
        out[key] = {"decisions": _r(res.decisions), "targets": _r(res.targets), "trades": trades,
                    "equity": _r(res.equity), "equity_gross": _r(res.equity_gross), "position": _r(res.position),
                    "summary": _r(res.summary), "baselines": _r(res.baselines)}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, sort_keys=True)
    n_tr = sum(len(v["trades"]) for v in out.values())
    print(f"recorded {len(out)} cases, {n_tr} trades -> {path}")


def compare(before_path, after_path):
    before = json.load(open(before_path, encoding="utf-8"))
    after = json.load(open(after_path, encoding="utf-8"))
    bad, new_keys, tiers = [], set(), {}
    if set(before) != set(after):
        bad.append(f"case sets differ: {sorted(set(before) ^ set(after))}")
    for key in sorted(set(before) & set(after)):
        b, a = before[key], after[key]
        for part in ("decisions", "targets", "equity", "equity_gross", "position"):
            if b[part] != a[part]:
                bad.append(f"{key}: {part} differs")
        tb = [{k: v for k, v in t.items() if k != "tier"} for t in b["trades"]]
        ta = [{k: v for k, v in t.items() if k != "tier"} for t in a["trades"]]
        if tb != ta:
            bad.append(f"{key}: trades differ")
        for t in a["trades"]:
            if t["tier"] is not None:
                tiers.setdefault(key.split("|")[0], {}).setdefault(t["tier"], 0)
                tiers[key.split("|")[0]][t["tier"]] += 1
        for k, v in b["summary"].items():
            if a["summary"].get(k) != v:
                bad.append(f"{key}: summary[{k}] {v} -> {a['summary'].get(k)}")
        new_keys |= set(a["summary"]) - set(b["summary"])
        for name, sb in b["baselines"].items():
            sa = a["baselines"].get(name, {})
            for k, v in sb.items():
                if sa.get(k) != v:
                    bad.append(f"{key}: baselines[{name}][{k}] {v} -> {sa.get(k)}")
    n_tr = sum(len(v["trades"]) for v in before.values())
    print(f"compared {len(before)} cases ({n_tr} trades, {len(Strategies.list_names())} registered strategies)")
    print(f"new summary keys after: {sorted(new_keys)}")
    print(f"entry tiers recorded after: {json.dumps(tiers, sort_keys=True)}")
    if bad:
        print(f"DIFFERENCES: {len(bad)}")
        for line in bad[:50]:
            print("  " + line)
        return 1
    print("IDENTICAL: every decision, target, trade, equity path, position, summary value and baseline value "
          "recorded before is unchanged")
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2])
    else:
        sys.exit(compare(sys.argv[2], sys.argv[3]))
