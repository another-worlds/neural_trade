"""Every registered strategy's backtest is bit-identical to a stored fixture (NT-149: the faster loop must not move a
single bit). The fixture ``tests/data/nt149_backtest_digests.json`` was written by the batch's own code before the
speed commit (``runs/impl_logs/nt-081/make_nt149_fixture.py``): per case a SHA-256 of every decision, target, trace
entry, trade, equity / gross equity / position / target path, summary value and baseline value, floats as hex.

The digests hold on the platform that wrote them only: numpy's exp, log and ndtri may differ in the last bit between
platforms, and the synthetic signals go through them (a Linux run differed in 24 of 116 cases, CI run 51203312799).
Elsewhere the comparison is skipped; the look-ahead probe below runs everywhere."""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from neural_trade.evaluation.frame import HORIZONS, PredictionFrame
from neural_trade.strategy import (BacktestConfig, Bars, SignalFrame, Strategies, assert_no_lookahead, backtest,
                                   build_strategy, var_scale_from)

FIXTURE = Path(__file__).resolve().parent / "data" / "nt149_backtest_digests.json"
COSTS = {"c0": {}, "c13": {"fee_bps": 10.0, "half_spread_bps": 1.0, "slippage_bps": 2.0}}
MODES = {"hl": {}, "close": {"tp_sl_on": "close"}, "tpfirst": {"same_bar_tiebreak": "tp_first"}}
LEVELS = ("threshold_spike", "enhanced_multi_horizon", "liberal", "calibrated_quantile")
LOOSE = {"enhanced_multi_horizon": {"min_agreement": 0.0, "min_signal_strength": 0.0, "min_confidence": 0.0},
         "liberal": {"min_agreement": 0.0, "min_signal_strength": 0.0, "min_confidence": 0.0,
                     "require_direction_alignment": False}}


def _frame(n, seed):
    rng = np.random.default_rng(seed)
    close = 100_000 + np.cumsum(rng.normal(0, 40, n + 20))
    lc = close[:n]
    y = np.stack([close[h:n + h] - lc for h in (10, 15, 20)], 1)
    delta = y * 0.6 + rng.normal(0, 60, (n, 3))
    prob = 1 / (1 + np.exp(-delta / 40))
    var = rng.uniform(0.2, 1.5, (n, 3))
    f = PredictionFrame(y, lc, {h: delta[:, i] for i, h in enumerate(HORIZONS)},
                        {h: prob[:, i] for i, h in enumerate(HORIZONS)},
                        {h: var[:, i] for i, h in enumerate(HORIZONS)}, 250.0)
    o = np.concatenate([lc[:1], lc[:-1]]) + rng.normal(0, 15, n)          # opens off the last close: real gaps
    wick = np.abs(rng.normal(0, 25, (n, 2)))
    return f, Bars(o, np.maximum(o, lc) + wick[:, 0], np.minimum(o, lc) - wick[:, 1], lc)


def _canon(x):
    """A JSON-safe exact value: floats as hex (NaN and infinities included), arrays element by element."""
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, np.ndarray):
        return [_canon(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x).hex()
    return x


def digest(res) -> str:
    doc = {"decisions": res.decisions, "targets": res.targets, "trace": res._trace,
           "trades": [asdict(t) for t in res.trades], "equity": res.equity, "equity_gross": res.equity_gross,
           "position": res.position, "target_path": res.target_path, "summary": res.summary,
           "baselines": res.baselines, "mode": res.mode}
    return hashlib.sha256(json.dumps(_canon(doc), sort_keys=True).encode()).hexdigest()


def cases():
    """(key, signals, bars, strategy factory, config) for every registered strategy, both engines, two costs."""
    for seed in (3, 9):
        f, bars = _frame(700, seed)
        vs = var_scale_from(f)
        s = SignalFrame.build(f, vs)
        cal = SignalFrame.build(_frame(700, seed + 100)[0], vs)
        for name in sorted(Strategies.list_names()):
            for vname, params in (("default", {}), ("loose", LOOSE.get(name))):
                if params is None:
                    continue
                for cost, cfg in COSTS.items():
                    for mode in (MODES if name in LEVELS else ("hl",)):
                        yield (f"{name}|{vname}|seed{seed}|{cost}|{mode}", s, bars,
                               (lambda n=name, p=params, c=cal: build_strategy(n, p, calibration=c)),
                               BacktestConfig(random_seeds=4, **cfg, **MODES[mode]))


def compute():
    return {key: digest(backtest(s, bars, make(), cfg)) for key, s, bars, make, cfg in cases()}


def test_every_registered_strategy_is_bit_identical_to_the_fixture():
    stored = json.loads(FIXTURE.read_text(encoding="utf-8"))
    if platform.system() != stored["platform"]:
        pytest.skip(f"the digests were written on {stored['platform']}; bit equality across platforms is not defined")
    now = compute()
    assert set(now) == set(stored["digests"])
    assert set(stored["strategies"]) == set(Strategies.list_names())
    differ = sorted(k for k in now if now[k] != stored["digests"][k])
    assert differ == [], f"{len(differ)} of {len(now)} cases differ, first: {differ[:5]}"


@pytest.mark.parametrize("name", sorted(Strategies.list_names()))
def test_no_lookahead_at_a_cost(name):
    f, bars = _frame(500, 4)
    vs = var_scale_from(f)
    cal = SignalFrame.build(_frame(500, 104)[0], vs)
    assert_no_lookahead(f, bars, lambda: build_strategy(name, calibration=cal), var_scale=vs,
                        config=BacktestConfig(**COSTS["c13"]))
