"""Backtest engine and strategies (plan C5): hand-computed P&L after costs, stop/target on the bar's
high/low, next-open fills, look-ahead self-test for every registered strategy, causal features."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import ClassVar, Dict, Optional

import numpy as np
import pandas as pd
import pytest

from neural_trade.core.config import Config
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.data.windowing import make_sequences_with_extended_trends, sequence_anchor_bars
from neural_trade.evaluation.frame import HORIZONS, PredictionFrame
from neural_trade.strategy import (BacktestConfig, Bars, Order, SignalFrame, Strategies, Strategy,
                                   assert_no_lookahead, backtest, build_strategy, run_backtest, var_scale_from)

COST = 13e-4  # 10 fee + 1 half-spread + 2 slippage bps per side
# BacktestConfig's own default cost is 0 (D-044); PRICED pins the hand-computed cost arithmetic
# below at the pre-D-044 profile these tests were written against.
PRICED = BacktestConfig(fee_bps=10.0, half_spread_bps=1.0, slippage_bps=2.0)


def _frame(n=400, seed=0, informative=True):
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


@dataclass
class Scripted(Strategy):
    """Places given orders at given bars (test helper)."""

    name: ClassVar[str] = "scripted"
    orders: Optional[Dict[int, Order]] = None

    def decide(self, s, t):
        return (self.orders or {}).get(t)


def _signals(n):
    f, _ = _frame(n)
    return SignalFrame.build(f, 1.0)


def test_long_pnl_after_costs_matches_hand_computation():
    o = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    bars = Bars(o, o + 0.5, o - 0.5, o + 0.25)
    strat = Scripted(orders={0: Order("LONG", 1.0, max_hold=2)})
    res = run_backtest(_signals(6), bars, strat, PRICED)
    (tr,) = res.trades
    assert (tr.entry_bar, tr.exit_bar, tr.exit_reason) == (1, 3, "TIME")  # decided at close 0, filled at open 1
    qty = 10_000 / 101.0
    gross = qty * (103.0 - 101.0)
    costs = 10_000 * COST + qty * 103.0 * COST
    assert tr.gross_pnl == pytest.approx(gross, rel=1e-9)
    assert tr.costs == pytest.approx(costs, rel=1e-9)
    assert res.equity[-1] == pytest.approx(10_000 + gross - costs, rel=1e-9)
    assert tr.entry_price == pytest.approx(101.0 * (1 + 3e-4), rel=1e-12)  # adverse spread + slippage
    assert res.summary["fees_paid"] == pytest.approx(10_000 * 1e-3 + qty * 103.0 * 1e-3, rel=1e-9)
    assert res.equity_gross[-1] == pytest.approx(10_000 + gross, rel=1e-9)


def test_short_pnl_after_costs():
    o = np.array([100.0, 100.0, 98.0, 97.0, 96.0])
    bars = Bars(o, o + 0.1, o - 0.1, o)
    res = run_backtest(_signals(5), bars, Scripted(orders={0: Order("SHORT", 0.5, max_hold=1)}), PRICED)
    (tr,) = res.trades
    qty = 5_000 / 100.0
    assert (tr.entry_bar, tr.exit_bar) == (1, 2)
    assert tr.net_pnl == pytest.approx(qty * 2.0 - 5_000 * COST - qty * 98.0 * COST, rel=1e-9)


@pytest.mark.parametrize("tiebreak, reason, price", [("sl_first", "SL", 99.0), ("tp_first", "TP", 102.0)])
def test_stop_and_target_on_high_low_with_tiebreak(tiebreak, reason, price):
    o = np.array([100.0, 100.0, 100.5, 100.5, 100.5])
    h = np.array([100.0, 100.2, 102.5, 100.6, 100.6])   # bar 2 touches both levels
    lo = np.array([100.0, 99.8, 98.5, 100.4, 100.4])
    bars = Bars(o, h, lo, o)
    order = Order("LONG", 1.0, tp=2.0, sl=-1.0, tp_is_offset=True, max_hold=10)
    res = run_backtest(_signals(5), bars, Scripted(orders={0: order}),
                       replace(PRICED, same_bar_tiebreak=tiebreak))
    (tr,) = res.trades
    assert tr.exit_reason == reason and tr.exit_bar == 2
    assert tr.exit_price == pytest.approx(price * (1 - 3e-4), rel=1e-12)


def test_gap_through_stop_fills_at_the_open():
    o = np.array([100.0, 100.0, 95.0, 95.0])
    bars = Bars(o, o + 0.1, o - 0.1, o)
    res = run_backtest(_signals(4), bars, Scripted(orders={0: Order("LONG", 1.0, sl=99.0, max_hold=10)}), PRICED)
    (tr,) = res.trades
    assert tr.exit_reason == "SL" and tr.exit_price == pytest.approx(95.0 * (1 - 3e-4))


def test_close_only_tp_sl_ignores_wicks():
    o = np.array([100.0, 100.0, 100.0, 100.0])
    bars = Bars(o, o + 5, o - 5, o)
    res = run_backtest(_signals(4), bars, Scripted(orders={0: Order("LONG", 1.0, tp=103, sl=97, max_hold=10)}),
                       BacktestConfig(tp_sl_on="close"))
    assert res.trades[0].exit_reason == "EOW"


# ------------------------------------------------------------------ NT-129: the short side, by hand
def _short_bar2(o2, h2, lo2, cfg=PRICED):
    """A SHORT decided at bar 0 with offset levels tp -5, sl +2, filled at bar 1's open 100 (levels 95 and 102);
    bar 2 is the tested bar. Bars 3-4 are flat at 100."""
    o = np.array([100.0, 100.0, o2, 100.0, 100.0])
    bars = Bars(o, np.array([100.0, 100.0, h2, 100.0, 100.0]), np.array([100.0, 100.0, lo2, 100.0, 100.0]), o)
    order = Order("SHORT", 1.0, tp=-5.0, sl=2.0, tp_is_offset=True, max_hold=10)
    (tr,) = run_backtest(_signals(5), bars, Scripted(orders={0: order}), cfg).trades
    return tr


def test_a_short_stop_inside_the_bar_exits_at_the_level_with_adverse_fills():
    # bar 2 opens 101 (between the levels) and its high 102.5 reaches the stop at 100 + 2 = 102.
    tr = _short_bar2(101.0, 102.5, 100.5)
    assert (tr.side, tr.tp, tr.sl) == ("SHORT", 95.0, 102.0)          # offsets from the fill: 100 - 5, 100 + 2
    assert (tr.exit_reason, tr.exit_bar) == ("SL", 2)
    # a short sells at the mid less spread + slippage (3 bps) and buys back at the mid plus them
    assert tr.entry_price == pytest.approx(100.0 * (1 - 3e-4), rel=1e-12)
    assert tr.exit_price == pytest.approx(102.0 * (1 + 3e-4), rel=1e-12)
    # qty 10000 / 100 = 100; gross -1 x 100 x (102 - 100) = -200; costs 13 bps on 10000 and on 100 x 102 = 10200
    assert tr.gross_pnl == pytest.approx(-200.0, rel=1e-12)
    assert tr.costs == pytest.approx(13.0 + 13.26, rel=1e-12)
    assert tr.net_pnl == pytest.approx(-226.26, rel=1e-12)


def test_a_short_take_profit_inside_the_bar_exits_at_the_level():
    # bar 2 opens 99 and its low 94.5 reaches the target 95: exit at 95, gross 100 x 5 = 500
    tr = _short_bar2(99.0, 99.5, 94.5)
    assert (tr.exit_reason, tr.exit_bar) == ("TP", 2)
    assert tr.exit_price == pytest.approx(95.0 * (1 + 3e-4), rel=1e-12)
    assert tr.gross_pnl == pytest.approx(500.0, rel=1e-12)
    assert tr.costs == pytest.approx(13.0 + 100 * 95.0 * 13e-4, rel=1e-12)          # 13 + 12.35


def test_a_short_gap_through_the_stop_fills_at_the_open_not_at_the_stop():
    # bar 2 opens 104, above the stop 102 (NT-150: the open is the bar's first price): exit at 104, worse than 102
    tr = _short_bar2(104.0, 104.5, 103.5)
    assert (tr.exit_reason, tr.exit_bar) == ("SL", 2)
    assert tr.exit_price == pytest.approx(104.0 * (1 + 3e-4), rel=1e-12)
    assert tr.gross_pnl == pytest.approx(-400.0, rel=1e-12)
    assert tr.costs == pytest.approx(13.0 + 100 * 104.0 * 13e-4, rel=1e-12)         # 13 + 13.52


def test_a_short_gap_through_the_take_profit_fills_at_the_open_better_than_the_level():
    # bar 2 opens 93, below the target 95, and then its high 103 touches the stop: the open decides, TP at 93
    for tiebreak in ("sl_first", "tp_first"):
        tr = _short_bar2(93.0, 103.0, 92.0, replace(PRICED, same_bar_tiebreak=tiebreak))
        assert (tr.exit_reason, tr.exit_price) == ("TP", pytest.approx(93.0 * (1 + 3e-4), rel=1e-12))
        assert tr.gross_pnl == pytest.approx(700.0, rel=1e-12)


def test_a_short_bar_that_opens_exactly_at_a_level_exits_there_whatever_the_tiebreak():
    # opens exactly at the stop 102 and its low 94 reaches the target too: the open is the bar's first price and
    # is at the stop (>=), so SL at 102 even when the tiebreak favours the target
    tr = _short_bar2(102.0, 103.0, 94.0, replace(PRICED, same_bar_tiebreak="tp_first"))
    assert (tr.exit_reason, tr.exit_price) == ("SL", pytest.approx(102.0 * (1 + 3e-4), rel=1e-12))
    # opens exactly at the target 95 and its high 103 reaches the stop: TP at 95 even when the stop goes first
    tr = _short_bar2(95.0, 103.0, 94.0, replace(PRICED, same_bar_tiebreak="sl_first"))
    assert (tr.exit_reason, tr.exit_price) == ("TP", pytest.approx(95.0 * (1 + 3e-4), rel=1e-12))


@pytest.mark.parametrize("tiebreak, reason, level", [("sl_first", "SL", 102.0), ("tp_first", "TP", 95.0)])
def test_a_short_bar_that_touches_both_levels_follows_the_tiebreak(tiebreak, reason, level):
    tr = _short_bar2(100.0, 103.0, 94.0, replace(PRICED, same_bar_tiebreak=tiebreak))
    assert (tr.exit_reason, tr.exit_price) == (reason, pytest.approx(level * (1 + 3e-4), rel=1e-12))
    assert tr.gross_pnl == pytest.approx(-100.0 * (level - 100.0), rel=1e-12)


@dataclass
class _Oracle(Strategy):
    """Reads the bars it will trade (a test helper, deliberately look-ahead): from close-only bars a position
    decided at t fills at open t + 1 = close t and, held ``hold`` bars, exits at close t + hold, so the side
    of the sign of close[t + hold] - close[t] wins every trade; ``sign`` = -1 takes the losing side."""

    name: ClassVar[str] = "oracle"
    close: Optional[np.ndarray] = None
    hold: int = 5
    sign: int = 1

    def decide(self, s, t):
        if t + self.hold >= len(self.close):
            return None
        up = self.close[t + self.hold] > self.close[t]
        return Order("LONG" if up == (self.sign > 0) else "SHORT", max_hold=self.hold)


def test_the_null_percentile_is_high_for_a_better_strategy_and_low_for_a_worse_one():
    from neural_trade.strategy.backtest import random_same_frequency

    f, bars = _frame(300, seed=2)
    s = SignalFrame.build(f, 1.0)
    pct = {}
    for sign in (1, -1):
        res = run_backtest(s, bars, _Oracle(close=bars.close, sign=sign))
        assert res.summary["n_trades"] > 40
        null = random_same_frequency(s, bars, res, seeds=10)
        pct[sign] = (null["percentile_total_return"], null["percentile_sharpe_net"], null["percentile_gross_return"])
    # every trade of the oracle wins and every trade of its mirror loses; the random entries at the same rate
    # win about half: the oracle beats all 10 seeds (percentile = the share strictly below it = 100), the mirror
    # none (0)
    assert pct[1] == (100.0, 100.0, 100.0)
    assert pct[-1] == (0.0, 0.0, 0.0)


def test_the_null_percentile_counts_only_seeds_strictly_below():
    from neural_trade.strategy.backtest import random_same_frequency

    # a constant price: the strategy and every random seed return exactly 0, so no seed is strictly below it
    bars = Bars.from_close(np.full(60, 100.0))
    s = _signals(60)
    res = run_backtest(s, bars, Scripted(orders={5: Order("LONG", max_hold=5), 20: Order("SHORT", max_hold=5)}))
    null = random_same_frequency(s, bars, res, seeds=5)
    assert (null["percentile_total_return"], null["percentile_sharpe_net"], null["percentile_gross_return"]) == (
        0.0, 0.0, 0.0)


def test_end_of_window_marks_open_position_and_buy_and_hold():
    f, bars = _frame(200)
    res = run_backtest(SignalFrame.build(f, 1.0), bars, build_strategy("buy_and_hold"), PRICED)
    (tr,) = res.trades
    assert tr.exit_reason == "EOW" and tr.exit_bar == 199 and tr.entry_bar == 1
    qty = 10_000 / bars.open[1]
    expect = qty * (bars.close[-1] - bars.open[1]) - 10_000 * COST - qty * bars.close[-1] * COST
    assert res.equity[-1] - 10_000 == pytest.approx(expect, rel=1e-9)
    assert res.summary["exposure"] == pytest.approx(199 / 200)


def test_always_flat_has_flat_equity():
    f, bars = _frame(100)
    res = run_backtest(SignalFrame.build(f, 1.0), bars, build_strategy("always_flat"))
    assert res.summary["n_trades"] == 0 and np.all(res.equity == 10_000) and res.summary["sharpe_net"] == 0


def test_no_order_on_the_last_bar():
    res = run_backtest(_signals(3), Bars.from_close([1.0, 2.0, 3.0]), Scripted(orders={2: Order("LONG")}))
    assert res.trades == [] and res.decisions == []


@pytest.mark.parametrize("name", sorted(Strategies.list_names()))
def test_no_lookahead_all_strategies(name):
    f, bars = _frame(500, seed=3)
    vs = var_scale_from(f)
    cal = SignalFrame.build(_frame(500, seed=11)[0], vs)   # calibration-block signals (another sample)
    assert_no_lookahead(f, bars, lambda: build_strategy(name, calibration=cal), var_scale=vs)   # the default probes


def test_lookahead_probe_catches_a_peeking_strategy():
    @dataclass
    class Peek(Strategy):
        name: ClassVar[str] = "peek"

        def decide(self, s, t):
            return Order("LONG", max_hold=2) if t + 5 < len(s) and s.close[t + 5] > s.close[t] else None

    f, bars = _frame(300, seed=4)
    with pytest.raises(AssertionError, match="look-ahead"):
        assert_no_lookahead(f, bars, Peek, var_scale=1.0, probes=(100,))


def _one_bar_peek(where):
    """A strategy that reads bar t + 1 (and nothing further) in ``decide``, ``exit_signal`` or its TP level."""
    @dataclass
    class Peek(Strategy):
        name: ClassVar[str] = f"peek_{where}"

        def decide(self, s, t):
            if t + 1 >= len(s):
                return None
            if where == "decide":
                return Order("LONG", max_hold=5) if s.close[t + 1] > s.close[t] else None
            if t % 7:
                return None
            # the TP level sits one bar's move above the NEXT close; the order itself is unconditional
            return Order("LONG", tp=float(s.close[t + 1]) + 1000.0, max_hold=5) if where == "tp" else Order("LONG", max_hold=5)

        def exit_signal(self, s, t, side, held, entry_price, order):
            return "PEEK" if where == "exit" and t + 1 < len(s) and s.close[t + 1] < s.close[t] else None

    return Peek


@pytest.mark.parametrize("where", ["decide", "exit", "tp"])
def test_default_probes_catch_a_one_bar_peek(where):
    f, bars = _frame(500, seed=4)
    with pytest.raises(AssertionError, match="look-ahead"):
        assert_no_lookahead(f, bars, _one_bar_peek(where), var_scale=1.0)


def test_a_causal_strategy_with_levels_passes_the_default_probes():
    @dataclass
    class Causal(_one_bar_peek("tp")):
        def decide(self, s, t):
            return Order("LONG", tp=float(s.close[t]) + 50.0, sl=float(s.close[t]) - 50.0, max_hold=5) if t % 7 == 0 else None

        def exit_signal(self, s, t, side, held, entry_price, order):
            return "X" if s.close[t] < s.close[t - 1] else None

    f, bars = _frame(500, seed=4)
    assert_no_lookahead(f, bars, Causal, var_scale=1.0)


def _sparse_peek(where, peek_at=(5, 9)):
    """QA's case of NT-123 (NT-170): an order at every flat bar, held 20 bars, so the exit requests outnumber
    the orders about 20 to 1; only the ``peek_at``-th orders (counted from 1) read bar t + 1, in their TP level
    (``where`` = "tp") or in their ``info`` (``where`` = "info", metadata the engine never reads)."""
    @dataclass
    class SparsePeek(Strategy):
        name: ClassVar[str] = f"sparse_peek_{where}"

        def __post_init__(self):
            self.n_orders = 0

        def decide(self, s, t):
            if t + 1 >= len(s):
                return None
            self.n_orders += 1
            peek = self.n_orders in peek_at
            tp = float(s.close[t + 1] if peek and where == "tp" else s.close[t]) + 1000.0
            info = {"next": float(s.close[t + 1])} if peek and where == "info" else {"next": None}
            return Order("LONG", tp=tp, max_hold=20, info=info)

        def exit_signal(self, s, t, side, held, entry_price, order):
            return None

    return SparsePeek


@pytest.mark.parametrize("where", ["tp", "info"])
def test_default_probes_catch_a_peek_confined_to_a_few_orders(where):
    f, bars = _frame(500, seed=4)
    base = run_backtest(SignalFrame.build(f, 1.0), bars, _sparse_peek(where)())
    exits = sum(r["kind"] == "exit" for r in base._trace)
    assert len(base.decisions) >= 20 and exits > 10 * len(base.decisions)    # the orders are the sparse kind
    with pytest.raises(AssertionError, match="look-ahead: exit requests or order levels"):
        assert_no_lookahead(f, bars, _sparse_peek(where), var_scale=1.0)


def test_the_default_probes_hold_every_order_bar_and_a_spread_of_the_other_asked_bars():
    from neural_trade.strategy.backtest import _default_probes

    f, bars = _frame(500, seed=4)
    base = run_backtest(SignalFrame.build(f, 1.0), bars, _sparse_peek("tp", peek_at=())())
    probes = _default_probes(base, 500, 24)
    orders = {d["bar"] for d in base.decisions if d["bar"] < 499}
    assert orders <= set(probes)
    assert len(set(probes) - orders) >= 24          # the 24 spread picks among the exit requests, plus the grid


@pytest.mark.parametrize("field", ["tp", "sl", "size", "info"])
def test_a_nan_in_an_order_is_not_a_false_look_ahead(field):
    """A NaN level, size or info value made afresh at every call compares unequal under dict ``==`` (NaN != NaN
    unless it is the same object); the guard compares NaN as equal to NaN (NT-170)."""
    @dataclass
    class NanOrders(Strategy):
        name: ClassVar[str] = f"nan_{field}"

        def decide(self, s, t):
            if t % 9:
                return None
            nan = float(s.close[t]) * float("nan")          # a new NaN object at every call
            kw = {"tp": {"tp": nan}, "sl": {"sl": nan}, "size": {"size_frac": nan},
                  "info": {"info": {"x": nan}}}[field]
            return Order("LONG", **{"size_frac": 1.0, "max_hold": 5, **kw})

    f, bars = _frame(300, seed=5)
    assert_no_lookahead(f, bars, NanOrders, var_scale=1.0)


def test_the_trace_records_each_orders_info():
    f, bars = _frame(300, seed=6)
    res = run_backtest(SignalFrame.build(f, 1.0), bars, build_strategy("liberal"))
    orders = [r for r in res._trace if r["kind"] == "order"]
    assert orders and all(set(r["info"]) == {"tp1_offset", "tier"} for r in orders)


def test_trace_leaves_public_results_alone():
    f, bars = _frame(300, seed=6)
    res = run_backtest(SignalFrame.build(f, 1.0), bars, build_strategy("liberal"))
    assert res._trace and all(set(d) == {"bar", "side", "size", "reason"} for d in res.decisions)
    assert "_trace" not in repr(res) and "_trace" not in res.to_dict()


def test_trailing_features_are_causal():
    f, _ = _frame(300, seed=5)
    full = SignalFrame.build(f, 0.8)
    t = 150
    cut = PredictionFrame(f.y[:t + 1], f.last_close[:t + 1], {h: v[:t + 1] for h, v in f.delta.items()},
                          {h: v[:t + 1] for h, v in f.direction_prob.items()},
                          {h: v[:t + 1] for h, v in f.variance_scaled.items()}, f.pred_scale)
    part = SignalFrame.build(cut, 0.8)
    for name in ("weighted_direction", "strength", "agreement", "var_spike", "volatility", "consensus"):
        np.testing.assert_array_equal(getattr(full, name)[:t + 1], getattr(part, name))


def test_var_spike_uses_trailing_not_centred_mean():
    n = 100
    var = np.full((n, 3), 0.5)
    var[60, 1] = 5.0  # a spike at 60 must not flag bars before it
    f = PredictionFrame(np.zeros((n, 3)), np.full(n, 1e5), {h: np.zeros(n) for h in HORIZONS},
                        {h: np.full(n, 0.5) for h in HORIZONS}, {h: var[:, i] for i, h in enumerate(HORIZONS)}, 250.0)
    s = SignalFrame.build(f, 0.5)
    assert s.var_spike[60] and not s.var_spike[:60].any()


def test_enhanced_stop_is_sigma_dollars_not_half_the_price():
    f, bars = _frame(400, seed=6)
    s = SignalFrame.build(f, var_scale_from(f))
    strat = build_strategy("enhanced_multi_horizon", {"min_agreement": 0.0, "min_signal_strength": 0.0,
                                                      "min_confidence": 0.0})
    orders = [(t, strat.decide(s, t)) for t in range(len(s))]
    orders = [(t, o) for t, o in orders if o is not None]
    assert orders
    for t, o in orders:
        sign = 1 if o.side == "LONG" else -1
        assert o.tp_is_offset and o.sl == pytest.approx(-sign * 1.5 * s.volatility[t])
        assert abs(o.sl) < 0.05 * s.close[t]  # the notebook's stop sat at ~-50% of the price


def test_multi_horizon_strategies_trade_only_with_the_consensus():
    f, bars = _frame(600, seed=7)
    s = SignalFrame.build(f, var_scale_from(f))
    for name in ("enhanced_multi_horizon", "liberal"):
        strat = build_strategy(name, {"min_agreement": 0.0})
        for t in range(len(s)):
            o = strat.decide(s, t)
            if o is not None:
                assert s.consensus[t] == (1 if o.side == "LONG" else -1), (name, t)


def test_threshold_agreement_counts_the_trade_side():
    f, _ = _frame(300, seed=8)
    s = SignalFrame.build(f, var_scale_from(f))
    strat = build_strategy("threshold_spike", {"min_confidence": 0.0, "warmup_bars": 0})
    for t in range(len(s)):
        o = strat.decide(s, t)
        if o is not None:
            assert s.agreeing_horizons(1 if o.side == "LONG" else -1)[t] >= 2


def test_informative_signals_trade_and_rank_against_random():
    f, bars = _frame(800, seed=9)
    s = SignalFrame.build(f, var_scale_from(f))
    res = backtest(s, bars, build_strategy("enhanced_multi_horizon"), BacktestConfig(random_seeds=20))
    assert res.summary["n_trades"] > 0
    rnd = res.baselines["random_same_freq"]
    assert rnd["n_seeds"] == 20 and 0 <= rnd["percentile_total_return"] <= 100
    assert set(res.baselines) == {"buy_and_hold", "always_flat", "random_same_freq"}
    assert res.baselines["always_flat"]["n_trades"] == 0
    assert len(res.trades_frame()) == res.summary["n_trades"]


def test_params_reject_unknown_knobs_and_load_yaml(tmp_path):
    with pytest.raises(InvalidConfigurationError, match="min_agreement"):
        build_strategy("enhanced_multi_horizon", {"min_agrement": 0.3})
    p = tmp_path / "s.yaml"
    p.write_text("strategy: liberal\nparams:\n  min_agreement: 0.3\nbacktest:\n  fee_bps: 5\n", encoding="utf-8")
    from neural_trade.strategy import from_file

    strat, cfg = from_file(p)
    assert strat.min_agreement == 0.3 and cfg.fee_bps == 5


def test_backtest_config_rejects_close_fill():
    with pytest.raises(ValueError, match="look-ahead"):
        BacktestConfig(fill="close")


# ------------------------------------------------------------------ NT-040: annualisation follows the bar size
def test_periods_per_year_is_one_function_of_bar_size_and_a_named_calendar():
    from neural_trade.strategy.performance import MINUTES_PER_YEAR, periods_per_year

    assert periods_per_year(1.0) == MINUTES_PER_YEAR == 525_600          # the default calendar, 1-minute bars
    assert periods_per_year(5.0) == round(MINUTES_PER_YEAR / 5)          # a market with sessions can add one
    with pytest.raises(ValueError, match="calendar"):
        periods_per_year(1.0, calendar="nyse")


def test_backtest_config_periods_per_year_follows_bar_minutes():
    assert BacktestConfig().periods_per_year == 525_600                  # bar_minutes defaults to 1
    assert BacktestConfig(bar_minutes=5.0).periods_per_year == round(525_600 / 5)


def test_resample_minutes_5_annualised_sharpe_equals_the_per_bar_sharpe_times_sqrt_scaling():
    """The literal acceptance check (NT-040 (2)): at RESAMPLE_MINUTES = 5, the annualised Sharpe
    equals the per-bar Sharpe (periods_per_year=1) x sqrt(525,600 / 5)."""
    from neural_trade.strategy.performance import periods_per_year, sharpe

    rng = np.random.default_rng(7)
    r = rng.normal(0.0002, 0.01, 2000)
    per_bar = sharpe(r, periods_per_year=1)
    five_minute = sharpe(r, periods_per_year=periods_per_year(5.0))
    assert five_minute == pytest.approx(per_bar * math.sqrt(525_600 / 5), rel=1e-9)


def test_resample_minutes_5_scales_annualised_sharpe_by_sqrt_of_the_period_ratio():
    """Every live path's BacktestConfig.periods_per_year must give the same k-minute-bar Sharpe as
    the 1-minute Sharpe x sqrt(525,600 / k) (NT-040 acceptance 2): run the SAME engine on the SAME
    per-bar returns at bar_minutes=1 and bar_minutes=5 and compare the engine's own summary."""
    f, bars = _frame(600, seed=3)
    vs = var_scale_from(f)
    signals = SignalFrame.build(f, vs)
    strat = build_strategy("liberal")
    one = backtest(signals, bars, strat, BacktestConfig(bar_minutes=1.0), baselines=False)
    five = backtest(signals, bars, strat, BacktestConfig(bar_minutes=5.0), baselines=False)
    assert one.summary["n_trades"] == five.summary["n_trades"] and one.summary["n_trades"] > 0
    k = 5.0
    expected = one.summary["sharpe_net"] * math.sqrt(525_600 / k / 525_600)
    assert five.summary["sharpe_net"] == pytest.approx(expected, rel=1e-9)
    assert five.summary["sortino"] == pytest.approx(one.summary["sortino"] * math.sqrt((525_600 / k) / 525_600),
                                                     rel=1e-9)


def test_backtest_gate_sets_bar_minutes_from_the_run_overrides(tmp_path, synthetic_bars):
    """NT-040 (1): scripts/backtest_gate.py is frozen (D-023) but must not leave BacktestConfig at
    its 1-minute default when the gate run's own RESAMPLE_MINUTES differs. No training needed: the
    stored predictions are built straight from split_arrays, as the gate run format stores them."""
    import importlib.util
    import json as json_mod
    from pathlib import Path

    from neural_trade.data.processor import split_arrays

    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    overrides = {"MAX_SEQUENCE_COUNT": 1500, "RESAMPLE_MINUTES": 5}
    cfg = Config().override(CSV_PATH=str(csv), **overrides)
    blocks = split_arrays(cfg)
    rng = np.random.default_rng(0)

    def _npz(path, block):
        y = np.asarray(block["y"], float)
        arrays = {"y": y, "last_close": np.asarray(block["last_close"], float).reshape(-1)}
        for i, h in enumerate(HORIZONS):
            signal = y[:, i] + rng.normal(0.0, 3.0, len(y))
            arrays[f"delta_{h}"] = 0.1 * signal
            arrays[f"direction_prob_{h}"] = 1 / (1 + np.exp(-0.5 * np.clip(signal, -30, 30)))
            arrays[f"variance_{h}"] = 1.0 + 0.2 * rng.random(len(y))
        np.savez_compressed(path, **arrays)

    run = tmp_path / "gate_run"
    run.mkdir()
    _npz(run / "predictions_test.npz", blocks["test"])
    _npz(run / "predictions_cal.npz", blocks["cal"])
    (run / "meta.json").write_text(json_mod.dumps({"overrides": overrides}), encoding="utf-8")
    (run / "analytics.json").write_text(json_mod.dumps({"pred_scale": 100.0, "pred_mean": 0.0}), encoding="utf-8")

    spec = importlib.util.spec_from_file_location("backtest_gate", Path(__file__).resolve().parent.parent /
                                                   "scripts" / "backtest_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rc = mod.main([str(run), "--csv", str(csv), "--random-seeds", "5"])
    assert rc is None or rc == 0
    out = json_mod.loads((run / "backtest.json").read_text(encoding="utf-8"))
    bar_minutes = {row["config"]["bar_minutes"] for row in out["strategies"].values()}
    assert bar_minutes == {5.0}


def test_anchor_bars_match_windowing_and_bars_from_frame():
    cfg = Config().override(LOOKBACK=20, EXTENDED_TREND_PERIODS=[30, 30, 30], HORIZON_STEPS=[2, 3, 5], MAX_SEQUENCE_COUNT=50)
    rng = np.random.default_rng(0)
    close = (1000 + np.cumsum(rng.normal(0, 1, 200))).astype("float32")
    X, y, lc, _ = make_sequences_with_extended_trends(cfg, close, cfg.LOOKBACK)
    n_total = X.shape[0]
    anchors = sequence_anchor_bars(cfg, len(close), n_total)[-50:]
    np.testing.assert_array_equal(close[anchors], lc[-50:])
    df = pd.DataFrame({"Open": close - 0.1, "High": close + 1, "Low": close - 1, "Close": close})
    bars = Bars.from_frame(df, anchors)
    assert np.allclose(bars.close, lc[-50:]) and np.allclose(bars.high - bars.close, 1.0, atol=1e-4)
    with pytest.raises(ValueError, match="consecutive"):
        Bars.from_frame(df, anchors[::2])


def test_calibrated_quantile_thresholds_come_from_the_calibration_block():
    from neural_trade.strategy import QuantileSignalStrategy

    f, bars = _frame(800, seed=12)
    vs = var_scale_from(f)
    cal = SignalFrame.build(_frame(800, seed=13)[0], vs)
    with pytest.raises(InvalidConfigurationError, match="calibration"):
        build_strategy("calibrated_quantile")
    strat = build_strategy("calibrated_quantile", {"entry_quantile": 0.8}, calibration=cal)
    assert strat.long_above == pytest.approx(np.quantile(cal.weighted_direction, 0.8))
    assert strat.short_below == pytest.approx(np.quantile(cal.weighted_direction, 0.2))
    table = {str(q): float(np.quantile(cal.weighted_direction, q)) for q in (0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95)}
    same = QuantileSignalStrategy.from_calibration(table, 0.8)
    assert (same.long_above, same.short_below, same.median) == pytest.approx(
        (strat.long_above, strat.short_below, strat.median))
    with pytest.raises(ValueError, match="lacks"):
        QuantileSignalStrategy.from_calibration(table, 0.75)
    s = SignalFrame.build(f, vs)
    res = run_backtest(s, bars, strat)
    assert res.summary["n_trades"] > 0
    for d in res.decisions:
        w = s.weighted_direction[d["bar"]]
        assert (w > strat.long_above) if d["side"] == "LONG" else (w < strat.short_below)
    assert Strategies.default == "calibrated_quantile"


@pytest.mark.parametrize("name", ["liberal", "enhanced_multi_horizon"])
def test_zero_predicted_move_does_not_put_the_stop_at_the_entry(name):
    """With served deltas shrunk to ~0, the stop / take-profit distances fall back to a floor in
    predicted sigmas instead of sitting at the entry price (which stopped every trade out at once)."""
    f, bars = _frame(600, seed=21)
    for h in HORIZONS:
        f.delta[h] = np.where(np.arange(len(f)) % 2 == 0, 1e-9, -1e-9)   # tiny, sign alternating
    s = SignalFrame.build(f, var_scale_from(f))
    strat = build_strategy(name, {"min_agreement": 0.0, "min_signal_strength": 0.0, "min_confidence": 0.0,
                                  "require_direction_alignment": False})
    orders = [(t, o) for t in range(len(s)) if (o := strat.decide(s, t)) is not None]
    assert orders
    for t, o in orders:
        assert abs(o.tp) >= 0.5 * s.sigma[t, 1] * 0.99
        if name == "liberal":
            assert abs(o.sl) >= 0.25 * s.sigma[t, 1] * 0.99


# ------------------------------------------------------------------ NT-113: no silent annualisation defaults
def test_backtest_config_has_no_minutes_per_year_field():
    """minutes_per_year is removed (NT-113 (1)): BacktestConfig.periods_per_year is the one function of
    bar_minutes and a named calendar (performance.periods_per_year); there is no second, unused knob."""
    import dataclasses

    assert "minutes_per_year" not in {f.name for f in dataclasses.fields(BacktestConfig)}


def test_build_backtest_config_refuses_minutes_per_year_naming_periods_per_year_and_the_calendar():
    """A caller that still sets backtest.minutes_per_year (CLI --params, the notebook explorer's costs,
    a strategy-study entry) gets a clear error naming periods_per_year and the calendar, not a silent
    no-op and not a generic 'unknown parameter' message (NT-113 (1))."""
    from neural_trade.strategy import build_backtest_config

    with pytest.raises(InvalidConfigurationError, match="periods_per_year") as exc:
        build_backtest_config({"minutes_per_year": 525_600})
    assert "calendar" in str(exc.value)


def test_scenario_backtest_refuses_minutes_per_year_naming_periods_per_year_and_the_calendar():
    """The scenario spec's own engine-owned-field check (RESERVED_BACKTEST) gives the same clear
    reason before build_backtest_config is even reached (NT-113 (1))."""
    from neural_trade.experiments.scenario import RESERVED_BACKTEST

    assert "periods_per_year" in RESERVED_BACKTEST["minutes_per_year"]
    assert "calendar" in RESERVED_BACKTEST["minutes_per_year"]


def test_stored_backtest_json_with_minutes_per_year_stays_readable(tmp_path):
    """A backtest.json written before NT-113 carries "config": {..., "minutes_per_year": 525600, ...}.
    Nothing reconstructs a BacktestConfig from a stored file (it is read as a plain dict), so the
    extra key must not break a reader (NT-113 (1))."""
    import json

    from neural_trade.experiments.scorer import engine_markdown

    old = {"strategy": "always_flat", "summary": {"sharpe_net": 0.0}, "baselines": {},
          "config": {"fill": "next_open", "fee_bps": 0.0, "half_spread_bps": 0.0, "slippage_bps": 0.0,
                     "tp_sl_on": "high_low", "same_bar_tiebreak": "sl_first", "max_hold": 30,
                     "mark_to_market_at_end": True, "initial_equity": 10_000.0, "bar_minutes": 1.0,
                     "minutes_per_year": 525_600, "random_seeds": 100}}
    path = tmp_path / "backtest.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["config"]["minutes_per_year"] == 525_600          # the stored key is still there, still readable
    md = engine_markdown(type("R", (), {"meta": {}, "split": "test"})(), loaded)
    assert "periods per year" in md and "525600" in md.replace(",", "")


def test_fit_and_backtest_has_no_bar_minutes_default():
    """fit_and_backtest(bar_minutes=...) has no default (NT-113 (2)): a caller that forgets it gets a
    TypeError, not a silent 1-minute assumption."""
    import inspect

    from neural_trade.experiments.scorer import fit_and_backtest

    sig = inspect.signature(fit_and_backtest)
    assert sig.parameters["bar_minutes"].default is inspect.Parameter.empty
    with pytest.raises(TypeError, match="bar_minutes"):
        fit_and_backtest(None, None)


def test_the_perturbed_frame_carries_the_raw_heads_perturbed_after_t_and_the_guard_does_not_warn(caplog):
    """NT-179 (QA of NT-033): `_perturb_after` used to drop meta['delta_raw'], so every probe compared coherence
    flags on the raw heads (base run) against the served delta (perturbed run) and logged the D-051 warning."""
    import logging

    import importlib

    bt = importlib.import_module("neural_trade.strategy.backtest")   # `strategy.backtest` is also a function

    frame, bars = _frame(300, seed=5)
    rng = np.random.default_rng(0)
    frame.meta["delta_raw"] = {h: frame.delta[h] * 3.0 for h in HORIZONS}
    t = 100
    f2, _ = bt._perturb_after(frame, bars, t, rng)
    for h in HORIZONS:
        raw2 = f2.meta["delta_raw"][h]
        assert np.array_equal(raw2[: t + 1], frame.meta["delta_raw"][h][: t + 1])   # up to t: untouched
        assert not np.allclose(raw2[t + 1:], frame.meta["delta_raw"][h][t + 1:])    # after t: perturbed
    assert "delta_raw" in frame.meta and frame.meta["delta_raw"] is not f2.meta["delta_raw"]  # the base is not mutated

    with caplog.at_level(logging.WARNING, logger="neural_trade"):
        caplog.clear()
        vs = var_scale_from(frame)
        cal = SignalFrame.build(_frame(300, seed=11)[0], vs)
        bt.assert_no_lookahead(frame, bars, lambda: build_strategy("calibrated_quantile", calibration=cal),
                               var_scale=vs, n_probes=4)
    assert not [r for r in caplog.records if "contrary to D-051" in r.getMessage()]
