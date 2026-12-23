"""NT-468 and NT-057: the backtest's leftovers and the random null's size and labels.

NT-468: a stored summary without the zero-cost book gives NaN at a cost (not the net-sized measure without a
word); the null's strategy-side gross is the zero-cost book; the explorer names its two gross measures apart; a
hold cap must be a whole number; a cap only shortens an order's holding time; an exposure strategy is not
reported as "0 trades".
NT-057: one mean-size definition (the null's own), a random_signal label with its size, and no random null for a
baseline's own row in the comparison figure.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
from dataclasses import dataclass
from typing import ClassVar, Dict, Optional

import numpy as np
import pytest

from neural_trade.evaluation.frame import HORIZONS, PredictionFrame
from neural_trade.strategy import (BacktestConfig, Bars, Order, RandomSignal, SignalFrame, Strategy, backtest,
                                   build_strategy, random_same_frequency, run_backtest, var_scale_from)
from neural_trade.strategy.backtest import DEFAULT_MAX_HOLD, _mean_fill_size, before_costs_return

COSTLY = BacktestConfig(fee_bps=25.0, half_spread_bps=2.0, slippage_bps=3.0, random_seeds=30)


def _frame(n, seed, informative=False):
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
    name: ClassVar[str] = "scripted"
    orders: Optional[Dict[int, Order]] = None

    def decide(self, s, t):
        return (self.orders or {}).get(t)


# ------------------------------------------------------------------ (1) a stored summary without gross_return
class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def test_before_costs_return_without_the_zero_cost_book_is_nan_at_a_cost():
    old = {"gross_pnl": 250.0, "total_return": 0.01}            # a summary stored before NT-145
    log, handler = logging.getLogger("neural_trade.strategy.backtest"), _Records()
    log.addHandler(handler)
    try:
        got = before_costs_return(old, COSTLY)
    finally:
        log.removeHandler(handler)
    assert math.isnan(got)
    (msg,) = handler.messages
    assert "gross_return" in msg and "net-sized" in msg and "3000 bps" not in msg and "30 bps" in msg
    # at zero cost the two books are one: the trades' P&L over the initial equity, as before
    assert before_costs_return(old, BacktestConfig()) == 250.0 / 10_000
    # a summary with the zero-cost book gives it
    assert before_costs_return({**old, "gross_return": 0.03}, COSTLY) == 0.03


# ------------------------------------------------------------------ (2) the null's strategy-side gross
def test_the_nulls_gross_percentile_ranks_the_zero_cost_book_of_both_sides():
    """At a cost the strategy's gross is the zero-cost book of its decisions (a run at cost 0), the same measure
    as each seed's; the net-sized gross P&L (with costs added back) is another number."""
    f, bars = _frame(900, seed=21)
    sig = SignalFrame.build(f, var_scale_from(f))
    strat = build_strategy("enhanced_multi_horizon", {"min_agreement": 0.0, "min_signal_strength": 0.0})
    res = run_backtest(sig, bars, strat, COSTLY)
    null = random_same_frequency(sig, bars, res, COSTLY)
    zero = dataclasses.replace(COSTLY, fee_bps=0.0, half_spread_bps=0.0, slippage_bps=0.0)
    own = run_backtest(sig, bars, build_strategy("enhanced_multi_horizon", {"min_agreement": 0.0,
                                                                           "min_signal_strength": 0.0}), zero)
    seeds = np.array([run_backtest(sig, bars, RandomSignal(trade_rate=null["trade_rate"], hold_bars=null["hold_bars"],
                                                           seed=k, size_frac=null["size_frac"]), zero)
                      .summary["total_return"] for k in range(COSTLY.random_seeds)])
    assert res.summary["gross_return"] == pytest.approx(own.summary["total_return"], abs=1e-12)
    assert null["random_mean_gross_return"] == pytest.approx(seeds.mean(), abs=1e-12)
    assert null["percentile_gross_return"] == 100.0 * np.mean(seeds < own.summary["total_return"])
    # the net-sized measure ranks differently here, so the test tells the two apart
    net_sized = res.summary["gross_pnl"] / COSTLY.initial_equity
    assert 100.0 * np.mean(seeds < net_sized) != null["percentile_gross_return"]


# ------------------------------------------------------------------ (3) the explorer's two gross measures
def test_the_explorer_names_its_two_gross_measures_apart():
    from neural_trade.notebook.backtest_ui import _METRIC_ROWS

    labels = {col: label for col, label, _ in _METRIC_ROWS}
    assert labels["gross_return"] == "return at zero cost (same decisions)"
    assert labels["gross_pnl"] == "trades' P&L with costs added back ($)"
    assert "before costs" not in labels["gross_return"] and "before costs" not in labels["gross_pnl"]


# ------------------------------------------------------------------ (4) a hold cap that is not a whole number
@pytest.mark.parametrize("cap", [30.5, "30", float("nan"), float("inf"), 0, -3, True])
def test_a_hold_cap_that_is_not_a_whole_number_of_bars_is_refused(cap):
    with pytest.raises(ValueError, match="max_hold"):
        BacktestConfig(max_hold=cap)


def test_the_explorers_hold_cap_field_passes_the_value_on_unchanged():
    from neural_trade.notebook.backtest_ui import hold_cap
    from neural_trade.strategy import build_backtest_config

    assert [hold_cap(v) for v in (0, 0.0, None, "", "  ")] == [None] * 5
    assert hold_cap(30) == 30 and BacktestConfig(max_hold=hold_cap(30.0)).max_hold == 30
    assert hold_cap(30.7) == 30.7                     # not cut to 30 ...
    with pytest.raises(ValueError, match="whole number"):
        build_backtest_config({"max_hold": hold_cap(30.7)})          # ... so the config refuses it


# ------------------------------------------------------------------ (5) a cap only shortens
def test_a_longer_cap_keeps_an_orders_default_holding_time():
    assert DEFAULT_MAX_HOLD == 30
    assert BacktestConfig().holding_bars(None) == 30
    assert BacktestConfig(max_hold=100).holding_bars(None) == 30     # was 100: a cap that lengthened
    assert BacktestConfig(max_hold=10).holding_bars(None) == 10
    assert BacktestConfig(max_hold=100).holding_bars(50) == 50 and BacktestConfig(max_hold=10).holding_bars(50) == 10
    o = np.full(120, 100.0)
    bars = Bars(o, o + 0.1, o - 0.1, o)
    sig = SignalFrame.build(_frame(120, seed=1)[0], 1.0)
    for cap, held in ((None, 30), (100, 30), (12, 12)):
        res = run_backtest(sig, bars, Scripted(orders={0: Order("LONG", 1.0)}), BacktestConfig(max_hold=cap))
        (tr,) = res.trades
        assert (tr.exit_reason, tr.exit_bar - tr.entry_bar) == ("TIME", held), cap


# ------------------------------------------------------------------ (6) an exposure strategy is not "0 trades"
@pytest.fixture(scope="module")
def exposure_run():
    f, bars = _frame(1500, seed=4, informative=True)
    cal_f, _ = _frame(900, seed=5, informative=True)
    vs = var_scale_from(cal_f)
    sig, cal = SignalFrame.build(f, vs), SignalFrame.build(cal_f, vs)
    res = backtest(sig, bars, build_strategy("vol_target", {"sigma_source": "ewma", "band": 0.0, "decide_every": 30},
                                             calibration=cal), BacktestConfig(random_seeds=5))
    assert res.mode == "exposure" and res.summary["n_rebalances"] > 0 and not res.trades
    assert res.summary["exposure"] > 0.2
    return res, bars, sig


def test_the_per_trade_view_of_an_exposure_strategy_counts_rebalances(exposure_run):
    from neural_trade.visualization.trade_analytics import trade_analytics_figure

    res, bars, _ = exposure_run
    fig = trade_analytics_figure(res, bars)
    n = sum(d["reason"] != "EOW" for d in res.decisions)                   # the close-out is not a rebalance
    assert n == res.summary["n_rebalances"]
    title = fig.layout.title.text
    assert "0 trades" not in title and f"{n} rebalances" in title and "in a position" in title
    assert "none became a trade" not in fig.layout.annotations[0].text and "exposure strategy" in \
        fig.layout.annotations[0].text


def test_the_dashboard_of_an_exposure_strategy_counts_rebalances(exposure_run):
    from neural_trade.visualization.trading_dashboard import trading_dashboard_figure

    res, bars, sig = exposure_run
    for start, end in ((None, None), (200, 900)):
        fig = trading_dashboard_figure(res, bars, sig, start=start, end=end)
        text = fig.layout.title.text
        assert "0 trades" not in text and "trades entered" not in text and "rebalance" in text, (start, end)
        lo, hi = start or 0, end or len(bars)
        fills = sum(lo <= d["fill_bar"] < hi and d["reason"] != "EOW" for d in res.decisions)
        assert f"{fills} rebalance" in text
        panels = json.dumps(fig.layout.to_plotly_json(), default=str)      # the panel titles are legend titles
        assert "no trades in this view" not in panels and "an exposure strategy: rebalances" in panels


# ------------------------------------------------------------------ NT-057: one size, the label, baselines
def _result_with(res, sizes):
    return dataclasses.replace(res, decisions=[{"bar": i, "side": "LONG", "size": s, "reason": "x"}
                                               for i, s in enumerate(sizes)])


@pytest.fixture(scope="module")
def discrete_run():
    f, bars = _frame(600, seed=8, informative=True)
    sig = SignalFrame.build(f, 1.0)
    res = backtest(sig, bars, build_strategy("enhanced_multi_horizon", {"min_agreement": 0.0}),
                   BacktestConfig(random_seeds=5))
    assert res.summary["n_trades"] > 5
    return res, bars, sig


def test_the_comparison_reads_the_nulls_own_mean_size(discrete_run):
    """A null stored without its size is kept only for a full-size strategy, by the null's own size: orders of
    size 0 open nothing and sizes are clipped to 1 (``_mean_fill_size``), not an unclipped mean of every order."""
    from neural_trade.visualization.trade_analytics import _usable_null

    res, _, _ = discrete_run
    null = {k: v for k, v in res.baselines["random_same_freq"].items() if k != "size_frac"}
    for sizes in ([1.0, 0.0, 1.0], [1.5, 1.0]):           # opened size 1.0 (the unclipped mean: 0.67, 1.25)
        r = _result_with(res, sizes)
        assert _mean_fill_size(r) == 1.0
        assert _usable_null(r, null) is null
    assert _usable_null(_result_with(res, [0.5, 0.5]), null) is None


def test_a_random_signal_label_names_its_size(discrete_run):
    from neural_trade.visualization.trade_analytics import _default_label

    f, bars = _frame(600, seed=8)
    res = run_backtest(SignalFrame.build(f, 1.0), bars, RandomSignal(trade_rate=0.05, hold_bars=5, size_frac=0.4))
    label = _default_label("random_signal", res)
    assert "size 0.40" in label and "not matched" in label


def test_a_baselines_own_random_null_is_not_drawn(discrete_run):
    """buy-and-hold's matched null trades at rate 1: "beats 100% of random" says nothing, so the row has none."""
    from neural_trade.visualization.trade_analytics import strategy_comparison_figure

    res, bars, sig = discrete_run
    bh = backtest(sig, bars, build_strategy("buy_and_hold"), BacktestConfig(random_seeds=5))
    assert bh.baselines["random_same_freq"]["n_seeds"] == 5          # the engine still computes it
    fig = strategy_comparison_figure({"enhanced_multi_horizon": res, "buy_and_hold": bh}, bars)
    diamonds = [t for t in fig.data if getattr(t.marker, "symbol", None) == "diamond-open"]
    assert len(diamonds) == 1 and len(diamonds[0].x) == 1               # the model strategy's only
    ticks = list(fig.layout.yaxis2.ticktext)
    (bh_tick,) = [t for t in ticks if t.startswith("buy_and_hold")]
    (model_tick,) = [t for t in ticks if t.startswith("enhanced_multi_horizon")]
    assert "of random" not in bh_tick and "beats" in model_tick
    assert not [t for t in diamonds[0].text if t.startswith("buy_and_hold")]


def test_the_comparison_row_of_an_exposure_strategy_counts_rebalances(exposure_run, discrete_run):
    from neural_trade.visualization.trade_analytics import strategy_comparison_figure

    vt, _, _ = exposure_run
    res, bars, _ = discrete_run
    fig = strategy_comparison_figure({"vol_target": vt, "enhanced_multi_horizon": res}, None)
    ticks = list(fig.layout.yaxis2.ticktext)
    (vt_tick,) = [t for t in ticks if t.startswith("vol_target")]
    (model_tick,) = [t for t in ticks if t.startswith("enhanced_multi_horizon")]
    assert f"{vt.summary['n_trades']} rebalances" in vt_tick and "trade" not in vt_tick
    assert f"{res.summary['n_trades']} trades" in model_tick
    (vt_null,) = [t for d in fig.data if getattr(d.marker, "symbol", None) == "diamond-open" for t in d.text
                  if t.startswith("vol_target")]
    assert "shifted in time" in vt_null and "entries/flat bar" not in vt_null      # the timing null, not entries
    assert "its own rebalances shifted in time" in fig.layout.title.text
