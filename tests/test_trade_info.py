"""NT-016 and NT-409: the trades frame (info columns, the decision-bar context), the entry tiers of the
multi-horizon strategies, the per-trade summary figures, and what the gross figures mean at a cost."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import ClassVar, Dict, Optional

import numpy as np
import pytest

from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.evaluation.frame import HORIZONS, PredictionFrame
from neural_trade.notebook.backtest_ui import trade_stats
from neural_trade.strategy import (BacktestConfig, Bars, Order, SignalFrame, Strategy, backtest, build_strategy,
                                   run_backtest, var_scale_from)
from neural_trade.strategy.backtest import BacktestResult
from neural_trade.strategy.performance import TRADE_STAT_KEYS
from neural_trade.strategy.strategies import ExposureStrategy, LiberalStrategy

PRICED = BacktestConfig(fee_bps=10.0, random_seeds=0)


def _frame(n=600, seed=0):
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
    return f, Bars.from_close(lc)


def _signals(seed=0, n=600):
    f, bars = _frame(n, seed)
    return SignalFrame.build(f, var_scale_from(f)), bars


@dataclass
class Scripted(Strategy):
    name: ClassVar[str] = "scripted"
    orders: Optional[Dict[int, Order]] = None

    def decide(self, s, t):
        return (self.orders or {}).get(t)


def _old_trade_stats(trades):
    """The notebook's trade_stats before NT-016, kept verbatim as the independent reference."""
    net = np.array([t.net_pnl for t in trades], dtype=float)
    gross = np.array([t.gross_pnl for t in trades], dtype=float)
    side = np.array([t.side for t in trades], dtype=object)
    nan = float("nan")
    out = {"avg_win": float(net[net > 0].mean()) if (net > 0).any() else nan,
           "avg_loss": float(net[net <= 0].mean()) if (net <= 0).any() else nan,
           "expectancy": float(net.mean()) if len(net) else nan}
    for s in ("long", "short"):
        m = side == s.upper()
        out.update({f"n_{s}": int(m.sum()), f"gross_{s}": float(gross[m].sum()), f"net_{s}": float(net[m].sum())})
    return out


def _same(a, b):
    return (np.isnan(a) and np.isnan(b)) if isinstance(a, float) and np.isnan(a) else a == b


# ------------------------------------------------------------------ (1) the trades frame
def test_trades_frame_has_info_columns_and_the_decision_bar():
    s, bars = _signals(1)
    res = run_backtest(s, bars, build_strategy("enhanced_multi_horizon"), PRICED)
    assert res.trades
    df = res.trades_frame()
    assert list(df.columns[:len(BacktestResult.TRADE_COLUMNS)]) == list(BacktestResult.TRADE_COLUMNS)
    assert {"info_tp1_offset", "info_confidence", "info_tier"} <= set(df.columns)
    for i, t in enumerate(res.trades):
        for k, v in t.info.items():
            assert df[f"info_{k}"].iloc[i] == v
    # the decision bar is where the strategy placed the order: the engine's own decision records
    assert df["decision_bar"].tolist() == [t.entry_bar - 1 for t in res.trades]
    decided = {d["bar"] for d in res.decisions}
    assert set(df["decision_bar"]) <= decided
    np.testing.assert_allclose(df["net_pnl"], [t.net_pnl for t in res.trades])


def test_info_keys_missing_on_some_trades_are_nan():
    s, bars = _signals(2, n=60)
    strat = Scripted(orders={5: Order("LONG", max_hold=3, info={"a": 1.5}),
                             20: Order("SHORT", max_hold=3, info={"b": "x"})})
    df = run_backtest(s, bars, strat).trades_frame()
    assert list(df.columns[-2:]) == ["info_a", "info_b"]
    assert df["info_a"].iloc[0] == 1.5 and np.isnan(df["info_a"].iloc[1])
    assert df["info_b"].iloc[1] == "x"


def test_signals_join_reads_the_decision_bar_not_the_fill_bar():
    s, bars = _signals(3, n=80)
    # make every joined feature differ between each decision bar and its fill bar
    for name in ("weighted_direction", "strength", "avg_confidence", "agreement"):
        getattr(s, name)[:] = np.arange(len(s), dtype=float) / 1000.0 + 0.1
    s.delta[:, s.primary] = np.arange(len(s)) * 10.0
    s.sigma[:, s.primary] = np.arange(len(s)) * 3.0 + 1.0
    strat = Scripted(orders={10: Order("LONG", max_hold=4), 30: Order("SHORT", max_hold=4)})
    res = run_backtest(s, bars, strat)
    df = res.trades_frame(signals=s)
    assert df["decision_bar"].tolist() == [10, 30] and df["entry_bar"].tolist() == [11, 31]
    for i, d in enumerate((10, 30)):
        for name in ("weighted_direction", "strength", "avg_confidence", "agreement"):
            assert df[name].iloc[i] == getattr(s, name)[d] != getattr(s, name)[d + 1]
        assert df["delta_h1"].iloc[i] == s.delta[d, s.primary] != s.delta[d + 1, s.primary]
        assert df["sigma_h1"].iloc[i] == s.sigma[d, s.primary] != s.sigma[d + 1, s.primary]
    # conviction: the trade's side x (weighted direction - 0.5), at the decision bar
    assert df["conviction"].tolist() == pytest.approx([s.weighted_direction[10] - 0.5, 0.5 - s.weighted_direction[30]])


def test_signals_join_names_the_primary_horizon_and_refuses_other_bars():
    s, bars = _signals(4, n=60)
    res = run_backtest(s, bars, Scripted(orders={5: Order("LONG", max_hold=3)}))
    s2 = dataclasses.replace(s, primary=2)
    assert {"delta_h2", "sigma_h2"} <= set(res.trades_frame(signals=s2).columns)
    short, _ = _signals(4, n=50)
    with pytest.raises(ValueError, match="not the backtest's bars"):
        res.trades_frame(signals=short)


def test_a_backtest_without_trades_gives_the_documented_columns():
    s, bars = _signals(5, n=60)
    res = run_backtest(s, bars, build_strategy("always_flat"))
    df = res.trades_frame()
    assert len(df) == 0 and list(df.columns) == list(BacktestResult.TRADE_COLUMNS)
    df = res.trades_frame(signals=s)
    assert len(df) == 0
    assert list(df.columns) == list(BacktestResult.TRADE_COLUMNS) + list(BacktestResult.SIGNAL_COLUMNS) + [
        "delta_h1", "sigma_h1"]


# ------------------------------------------------------------------ (2) entry tiers
def test_enhanced_multi_horizon_tiers_follow_their_thresholds():
    s, _ = _signals(6)
    strat = build_strategy("enhanced_multi_horizon")
    base = strat.base_entry_threshold
    seen = set()
    for conf, strength, tier, thr in ((0.8, 0.6, "high", base - 0.05), (0.6, 0.4, "standard", base),
                                      (0.8, 0.4, "standard", base), (0.4, 0.9, "low", base + 0.07)):
        s.avg_confidence[0], s.strength[0] = conf, strength
        assert strat._tier(s, 0) == (tier, pytest.approx(thr)) and strat._threshold(s, 0) == pytest.approx(thr)
        seen.add(tier)
    assert seen == {"high", "standard", "low"}


@pytest.mark.parametrize("name, allowed", [("enhanced_multi_horizon", {"high", "standard", "low"}),
                                           ("liberal", {"high", "standard"})])
def test_every_multi_horizon_entry_records_its_tier(name, allowed):
    loose = {"min_agreement": 0.0, "min_signal_strength": 0.0, "min_confidence": 0.0}
    tiers = []
    for seed in (7, 8, 9):
        s, _ = _signals(seed)
        strat = build_strategy(name, loose)
        for t in range(len(s)):
            o = strat.decide(s, t)
            if o is not None:
                tiers.append(o.info["tier"])
                conf, strength, agree = s.avg_confidence[t], s.strength[t], s.agreement[t]
                if name == "liberal":
                    high = conf >= 0.6 and strength >= 0.2 and agree >= 0.5
                else:
                    high = conf > 0.7 and strength > 0.5
                assert (o.info["tier"] == "high") == high, (t, o.info)
    assert tiers and set(tiers) <= allowed
    assert len(set(tiers)) >= 2      # every tier, the rarer "high" of enhanced included, is pinned by its own test above


def test_liberal_has_no_low_tier_knob():
    assert "low_quality_threshold_increase" not in {f.name for f in dataclasses.fields(LiberalStrategy)}
    with pytest.raises(InvalidConfigurationError, match="low_quality_threshold_increase"):
        build_strategy("liberal", {"low_quality_threshold_increase": 0.1})


def test_the_removed_low_tier_knob_is_named_as_removed_not_matched_to_the_opposite_knob():
    with pytest.raises(InvalidConfigurationError) as err:
        build_strategy("liberal", {"low_quality_threshold_increase": 0.1})
    msg = str(err.value)
    assert "removed" in msg and "NT-016" in msg
    assert "high_quality_threshold_reduction" not in msg       # it lowers the threshold; the removed knob raised it
    # a typo still gets its suggestion
    with pytest.raises(InvalidConfigurationError, match="did you mean 'min_confidence'"):
        build_strategy("liberal", {"min_confidense": 0.1})


# NT-129: liberal's three minimum gates at the default parameters. At bar T every other condition passes with
# room to spare (aligned, consensus up, weighted direction 0.9 above the 0.35 line), so only the gate under test
# decides; the other two quality numbers sit at 0.5.
T = 50
GATES = [("strength", "min_signal_strength", 0.10), ("avg_confidence", "min_confidence", 0.10),
         ("agreement", "min_agreement", 0.40)]


def _liberal_bar(field, value):
    s, _ = _signals(12)
    s.direction_aligned[T], s.consensus[T], s.weighted_direction[T] = True, 1, 0.9
    s.strength[T] = s.avg_confidence[T] = s.agreement[T] = 0.5
    getattr(s, field)[T] = value
    return LiberalStrategy().decide(s, T)


@pytest.mark.parametrize("field, knob, default", GATES)
def test_liberal_refuses_just_below_each_minimum_gate_and_trades_at_and_above_it(field, knob, default):
    assert getattr(LiberalStrategy(), knob) == default                 # the defaults the pins are for
    assert _liberal_bar(field, default - 1e-6) is None                 # just below: refused
    for ok in (default, default + 1e-6):                               # at the line (>=) and just above: trades
        order = _liberal_bar(field, ok)
        assert order is not None and order.side == "LONG" and order.info["tier"] == "standard"


def test_liberal_with_every_gate_at_its_line_still_trades_and_one_below_refuses():
    s, _ = _signals(12)
    s.direction_aligned[T], s.consensus[T], s.weighted_direction[T] = True, 1, 0.9
    s.strength[T], s.avg_confidence[T], s.agreement[T] = 0.10, 0.10, 0.40
    assert LiberalStrategy().decide(s, T) is not None
    s.agreement[T] = 0.40 - 1e-6
    assert LiberalStrategy().decide(s, T) is None


# ------------------------------------------------------------------ (3) per-trade summary figures
def test_summary_has_the_nine_per_trade_keys_equal_to_the_old_trade_stats():
    s, bars = _signals(10, n=900)
    res = backtest(s, bars, build_strategy("liberal"), BacktestConfig(fee_bps=5.0, random_seeds=0))
    assert sum(t.side == "LONG" for t in res.trades) > 0 and sum(t.side == "SHORT" for t in res.trades) > 0
    ref = _old_trade_stats(res.trades)
    assert list(ref) == list(TRADE_STAT_KEYS)
    for k in TRADE_STAT_KEYS:
        assert _same(res.summary[k], ref[k]), k
        assert _same(trade_stats(res)[k], ref[k]), k
    assert res.summary["n_long"] + res.summary["n_short"] == res.summary["n_trades"]
    assert res.summary["net_long"] + res.summary["net_short"] == pytest.approx(res.summary["net_pnl"], rel=1e-12)
    # the baselines' run summaries carry them too: buy-and-hold is one long trade
    assert res.baselines["buy_and_hold"]["n_long"] == 1 and res.baselines["buy_and_hold"]["n_short"] == 0
    assert np.isnan(res.baselines["always_flat"]["expectancy"]) and res.baselines["always_flat"]["n_long"] == 0


def test_exposure_mode_reports_the_per_trade_figures_as_nan():
    @dataclass
    class Half(ExposureStrategy):
        name: ClassVar[str] = "half"
        decide_every: int = 10
        band: float = 0.0

        def target(self, s, t, current):
            return 0.5 if (t // 50) % 2 else -0.5

    s, bars = _signals(11, n=400)
    res = run_backtest(s, bars, Half())
    assert res.mode == "exposure" and res.summary["n_rebalances"] > 0
    for k in TRADE_STAT_KEYS:
        assert np.isnan(res.summary[k]) and np.isnan(trade_stats(res)[k]), k


# ------------------------------------------------------------------ NT-409: gross at a cost
def test_gross_equals_net_at_cost_zero_and_the_trades_gross_is_net_sized_at_a_fee():
    s, bars = _signals(12, n=900)
    strat = lambda: build_strategy("liberal")  # noqa: E731
    zero = run_backtest(s, bars, strat(), BacktestConfig())
    fee = run_backtest(s, bars, strat(), BacktestConfig(fee_bps=10.0))
    assert zero.summary["n_trades"] > 10
    # at cost 0 every gross figure is the net one
    np.testing.assert_array_equal(zero.equity_gross, zero.equity)
    assert zero.summary["sharpe_gross"] == zero.summary["sharpe_net"]
    assert zero.summary["gross_pnl"] == zero.summary["net_pnl"]
    assert zero.summary["gross_long"] == zero.summary["net_long"]
    # at a fee the same trades are taken, but on positions sized on the net equity: the trades' gross figures are
    # the fee added back on that path, not the cost-0 result
    assert [(t.side, t.entry_bar, t.exit_bar) for t in fee.trades] == [(t.side, t.entry_bar, t.exit_bar)
                                                                       for t in zero.trades]
    assert fee.summary["gross_pnl"] == pytest.approx(fee.summary["net_pnl"] + fee.summary["costs_paid"], rel=1e-9)
    assert fee.summary["gross_pnl"] != pytest.approx(zero.summary["gross_pnl"], rel=1e-6)
    # the gross book is the same decisions at zero cost (NT-145): the cost-0 run's
    assert fee.summary["sharpe_gross"] == pytest.approx(zero.summary["sharpe_net"], rel=1e-12)
    assert fee.summary["gross_return"] == pytest.approx(zero.summary["total_return"], rel=1e-12)
    np.testing.assert_allclose(fee.equity_gross, zero.equity, rtol=1e-12)
    # per-trade ratios and signs do not depend on the size
    assert fee.summary["gross_edge_per_trade_bps"] == pytest.approx(zero.summary["gross_edge_per_trade_bps"],
                                                                    rel=1e-9)
    assert fee.summary["hit_rate_gross"] == zero.summary["hit_rate_gross"]
