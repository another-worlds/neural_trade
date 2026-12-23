"""The backtest engine's books, holding cap and stop fills (NT-145, NT-146, NT-150): the gross book of a discrete
strategy is the same decisions at zero cost; ``BacktestConfig.max_hold`` caps every order's holding time; stop and
take-profit fills follow the bar's price order, and close-mode exits fill at the next open."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Dict, Optional

import numpy as np
import pytest

from neural_trade.evaluation.frame import HORIZONS, PredictionFrame
from neural_trade.strategy import (BacktestConfig, Bars, Order, SignalFrame, Strategy, backtest, build_strategy,
                                   from_file, run_backtest, var_scale_from)
from neural_trade.strategy.backtest import DEFAULT_MAX_HOLD

ROOT = Path(__file__).resolve().parents[1]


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


def _signals(n):
    return SignalFrame.build(_frame(n)[0], 1.0)


@dataclass
class Scripted(Strategy):
    name: ClassVar[str] = "scripted_rules"
    orders: Optional[Dict[int, Order]] = None

    def decide(self, s, t):
        return (self.orders or {}).get(t)


def _built(name, f, vs):
    cal = SignalFrame.build(_frame(600, seed=11)[0], vs)
    return build_strategy(name, calibration=cal)


# ------------------------------------------------------------------ NT-145: the gross book
@pytest.mark.parametrize("name", ["calibrated_quantile", "enhanced_multi_horizon", "threshold_spike", "ta_rsi",
                                  "edge_over_cost", "buy_and_hold"])
def test_the_gross_book_is_the_same_decisions_at_zero_cost(name):
    f, bars = _frame(900, seed=4)
    vs = var_scale_from(f)
    s = SignalFrame.build(f, vs)
    zero = run_backtest(s, bars, _built(name, f, vs))
    assert zero.summary["gross_return"] == zero.summary["total_return"]
    assert zero.summary["sharpe_gross"] == zero.summary["sharpe_net"]
    assert np.array_equal(zero.equity_gross, zero.equity)
    for fee in (13.0, 30.0):
        cfg = BacktestConfig(fee_bps=fee * 0.7, half_spread_bps=fee * 0.1, slippage_bps=fee * 0.2)
        priced = run_backtest(s, bars, _built(name, f, vs), cfg)
        assert priced.summary["gross_return"] == pytest.approx(zero.summary["total_return"], rel=1e-12, abs=1e-15)
        assert priced.summary["sharpe_gross"] == pytest.approx(zero.summary["sharpe_net"], rel=1e-12, abs=1e-15)
        np.testing.assert_allclose(priced.equity_gross, zero.equity, rtol=1e-12)
        # the net side and the trades are the cost's own: unchanged decisions, the trades' gross P&L net-sized
        assert [(t.entry_bar, t.exit_bar, t.exit_reason) for t in priced.trades] == \
            [(t.entry_bar, t.exit_bar, t.exit_reason) for t in zero.trades]
        assert priced.summary["n_trades"] == zero.summary["n_trades"]
        assert priced.summary["gross_pnl"] == pytest.approx(sum(t.gross_pnl for t in priced.trades), rel=1e-12)


def test_exposure_gross_book_stays_the_costs_added_back():
    f, bars = _frame(700, seed=5)
    vs = var_scale_from(f)
    s = SignalFrame.build(f, vs)
    cfg = BacktestConfig(fee_bps=10.0, half_spread_bps=1.0, slippage_bps=2.0)
    res = run_backtest(s, bars, _built("vol_target", f, vs), cfg)
    assert res.mode == "exposure"
    assert res.summary["gross_return"] == pytest.approx(res.equity_gross[-1] / 10_000 - 1, rel=1e-12)
    assert res.equity_gross[-1] - res.equity[-1] == pytest.approx(res.summary["costs_paid"], rel=1e-9)


@pytest.mark.parametrize("name", ["calibrated_quantile", "vol_target"])
def test_the_dashboard_counts_the_costs_paid_in_its_view(name):
    # the gross book no longer differs from the net one by the costs alone (NT-145): the dashboard sums them
    from neural_trade.visualization.trading_dashboard import _costs_paid

    f, bars = _frame(700, seed=9)
    vs = var_scale_from(f)
    cfg = BacktestConfig(fee_bps=10.0, half_spread_bps=1.0, slippage_bps=2.0)
    res = run_backtest(SignalFrame.build(f, vs), bars, _built(name, f, vs), cfg)
    n = len(res.position)
    assert _costs_paid(res, 0, n) == pytest.approx(res.summary["costs_paid"], rel=1e-12)
    assert _costs_paid(res, 0, n // 2) + _costs_paid(res, n // 2, n) == pytest.approx(res.summary["costs_paid"], rel=1e-12)
    assert 0 < _costs_paid(res, 0, n // 2) < res.summary["costs_paid"]


def test_the_dashboard_says_the_zero_cost_book_is_not_net_plus_costs_and_only_at_a_cost():
    from neural_trade.visualization.trading_dashboard import trading_dashboard_figure

    f, bars = _frame(700, seed=9)
    vs = var_scale_from(f)
    s = SignalFrame.build(f, vs)
    note = "not net + costs"
    for cfg, priced in ((BacktestConfig(random_seeds=0), False),
                        (BacktestConfig(random_seeds=0, fee_bps=10.0, half_spread_bps=1.0, slippage_bps=2.0), True)):
        res = backtest(s, bars, _built("calibrated_quantile", f, vs), cfg)
        whole = trading_dashboard_figure(res, bars, s).layout.title.text
        window = trading_dashboard_figure(res, bars, s, start=200, end=500).layout.title.text
        assert (note in whole) == priced and (note in window) == priced          # the window's whole-block line
        assert ("zero-cost book's" in window) == priced                          # at cost 0 the two books are one


COST10 = {"fee_bps": 7.0, "half_spread_bps": 1.0, "slippage_bps": 2.0}       # 10 bps per side


def _old_null_gross(s, bars, res, cfg):
    """The null's gross keys as they were computed before (the trades' P&L over the initial equity)."""
    from neural_trade.strategy.strategies import RandomSignal

    null = res.baselines["random_same_freq"]
    init = cfg.initial_equity
    grosses = np.array([run_backtest(s, bars, RandomSignal(trade_rate=null["trade_rate"], hold_bars=null["hold_bars"],
                                                           seed=k, size_frac=null["size_frac"]), cfg).summary["gross_pnl"]
                        / init for k in range(null["n_seeds"])])
    return float(grosses.mean()), float(100.0 * np.mean(grosses < res.summary["gross_pnl"] / init))


@pytest.mark.parametrize("name", ["calibrated_quantile", "enhanced_multi_horizon"])
def test_at_zero_cost_the_null_and_the_scorer_keep_their_gross_numbers_to_the_bit(name):
    from neural_trade.experiments.scorer import strategy_only_scores

    f, bars = _frame(900, seed=4)
    vs = var_scale_from(f)
    s = SignalFrame.build(f, vs)
    cfg = BacktestConfig(random_seeds=6)
    res = backtest(s, bars, _built(name, f, vs), cfg)
    null = res.baselines["random_same_freq"]
    assert null["n_seeds"] == 6
    mean, pct = _old_null_gross(s, bars, res, cfg)
    assert null["random_mean_gross_return"] == mean and null["percentile_gross_return"] == pct
    scores = strategy_only_scores(res)
    assert scores["backtest/random_same_freq/random_mean_gross_return"] == mean
    assert scores["backtest/random_same_freq/percentile_gross_return"] == pct


def test_at_a_cost_every_view_shows_the_zero_cost_book_as_one_number():
    from neural_trade.experiments.scorer import strategy_only_scores
    from neural_trade.notebook.backtest_ui import BacktestExplorer
    from neural_trade.strategy.backtest import before_costs_return
    from neural_trade.visualization.trade_analytics import strategy_comparison_figure

    f, bars = _frame(900, seed=4)
    vs = var_scale_from(f)
    s = SignalFrame.build(f, vs)
    cfg = BacktestConfig(random_seeds=6, **COST10)
    res = backtest(s, bars, _built("edge_over_cost", f, vs), cfg)
    zero = run_backtest(s, bars, _built("edge_over_cost", f, vs))
    g = res.summary["gross_return"]
    assert res.summary["n_trades"] > 10 and g == zero.summary["total_return"]
    assert abs(g - res.summary["gross_pnl"] / cfg.initial_equity) > 1e-4      # the old net-sized number differs here
    assert before_costs_return(res.summary, cfg) == g
    assert BacktestExplorer.summary_frame(None, res).loc[res.strategy, "gross_return"] == g          # the explorer's row
    assert strategy_only_scores(res)["backtest/gross_return"] == g                                    # the scorer
    fig = strategy_comparison_figure({res.strategy: res})                                             # the trade view
    bar = next(tr for tr in fig.data if tr.name == "before costs")
    assert list(bar.x) == [100 * g]
    # the null ranks the zero-cost books of its seeds against the strategy's
    from neural_trade.strategy.strategies import RandomSignal

    null = res.baselines["random_same_freq"]
    grosses = np.array([run_backtest(s, bars, RandomSignal(trade_rate=null["trade_rate"], hold_bars=null["hold_bars"],
                                                           seed=k, size_frac=null["size_frac"]), cfg).summary
                        ["gross_return"] for k in range(6)])
    assert null["random_mean_gross_return"] == float(grosses.mean())
    assert null["percentile_gross_return"] == float(100.0 * np.mean(grosses < g))


# ------------------------------------------------------------------ NT-146: the holding cap
def test_a_config_max_hold_caps_every_order():
    f, bars = _frame(900, seed=6)
    vs = var_scale_from(f)
    s = SignalFrame.build(f, vs)
    for name in ("calibrated_quantile", "enhanced_multi_horizon", "ta_ma_cross", "buy_and_hold", "edge_over_cost"):
        res = run_backtest(s, bars, _built(name, f, vs), BacktestConfig(max_hold=2))
        assert res.trades, name
        assert all(t.bars_held <= 2 for t in res.trades if t.exit_reason != "EOW"), name
        assert any(t.exit_reason == "TIME" and t.bars_held == 2 for t in res.trades), name


def test_no_cap_by_default_and_orders_without_a_holding_time_keep_30_bars():
    assert BacktestConfig().max_hold is None and DEFAULT_MAX_HOLD == 30
    bars = Bars.from_close(np.linspace(100.0, 101.0, 80))
    plain = run_backtest(_signals(80), bars, Scripted(orders={0: Order("LONG")}))
    assert plain.trades[0].bars_held == 30 and plain.trades[0].exit_reason == "TIME"
    capped = run_backtest(_signals(80), bars, Scripted(orders={0: Order("LONG")}), BacktestConfig(max_hold=7))
    assert capped.trades[0].bars_held == 7
    longer = run_backtest(_signals(80), bars, Scripted(orders={0: Order("LONG", max_hold=50)}), BacktestConfig(max_hold=60))
    assert longer.trades[0].bars_held == 50                     # the cap is min(order, cap)


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_max_hold_must_be_none_or_a_positive_whole_number(bad):
    with pytest.raises(ValueError, match="max_hold"):
        BacktestConfig(max_hold=bad)


def test_shipped_strategy_files_give_the_same_results_as_without_a_cap():
    # every shipped strategy file and study spec under configs/ with a backtest max_hold: the cap it sets
    # never binds on the strategy it names (NT-146), so its results equal the uncapped run
    f, bars = _frame(900, seed=7)
    vs = var_scale_from(f)
    s = SignalFrame.build(f, vs)
    files = sorted((ROOT / "configs" / "strategies").glob("*.yaml"))
    assert files
    for path in files:
        strat, cfg = from_file(path)
        a = run_backtest(s, bars, strat, cfg)
        b = run_backtest(s, bars, strat, replace(cfg, max_hold=None))
        assert np.array_equal(a.equity, b.equity) and a.trades == b.trades, path.name
        assert repr(a.summary) == repr(b.summary), path.name


def _backtest_max_holds(node, where=""):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "backtest" and isinstance(v, dict) and "max_hold" in v:
                yield where
            yield from _backtest_max_holds(v, f"{where}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _backtest_max_holds(v, f"{where}[{i}]")


def test_no_study_or_scenario_spec_sets_a_backtest_max_hold():
    # outside configs/strategies (tested above), a spec's backtest.max_hold would now cap: none sets one
    import yaml

    found = []
    for path in sorted((ROOT / "configs").rglob("*.yaml")):
        if path.parent.name == "strategies":
            continue
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError:
            continue
        found += [f"{path.relative_to(ROOT)}{w}" for w in _backtest_max_holds(doc)]
    assert found == []


def test_a_stored_result_from_before_the_cap_does_not_start_capping():
    # a stored result written before NT-146 records max_hold: 30 as the fallback, never a cap
    old = {"fill": "next_open", "fee_bps": 0.0, "half_spread_bps": 0.0, "slippage_bps": 0.0, "tp_sl_on": "high_low",
           "same_bar_tiebreak": "sl_first", "max_hold": 30, "mark_to_market_at_end": True, "initial_equity": 10_000.0,
           "bar_minutes": 1.0, "random_seeds": 100}
    assert BacktestConfig.from_record(old).max_hold is None
    new = BacktestConfig(max_hold=12, fee_bps=3.0)
    rec = new.record()
    assert rec["max_hold_caps"] is True and BacktestConfig.from_record(rec) == new
    assert BacktestConfig.from_record(BacktestConfig().record()) == BacktestConfig()
    f, bars = _frame(300, seed=8)
    res = backtest(SignalFrame.build(f, 1.0), bars, build_strategy("buy_and_hold"), BacktestConfig(random_seeds=2))
    assert res.to_dict()["config"]["max_hold_caps"] is True


def test_a_set_cap_does_not_cap_the_buy_and_hold_baseline():
    f, bars = _frame(900, seed=4)
    vs = var_scale_from(f)
    s = SignalFrame.build(f, vs)
    capped = backtest(s, bars, _built("calibrated_quantile", f, vs), BacktestConfig(max_hold=5, random_seeds=0))
    free = backtest(s, bars, _built("calibrated_quantile", f, vs), BacktestConfig(random_seeds=0))
    bh = capped.baselines["buy_and_hold"]
    assert repr(bh) == repr(free.baselines["buy_and_hold"]) and bh["n_trades"] == 1     # NaN-safe equality
    held = run_backtest(s, bars, build_strategy("buy_and_hold"), BacktestConfig(max_hold=5)).summary["avg_hold_bars"]
    assert held <= 5 < bh["avg_hold_bars"]                    # run as a strategy, buy-and-hold is capped
    assert capped.summary["n_trades"] != free.summary["n_trades"]                   # the strategy itself is capped


def test_the_explorer_hold_cap_field_maps_0_and_empty_to_no_cap():
    from neural_trade.notebook.backtest_ui import hold_cap

    assert hold_cap(0) is None and hold_cap(None) is None and hold_cap("") is None
    assert hold_cap(15) == 15 and BacktestConfig(max_hold=hold_cap(0)).max_hold is None


# ------------------------------------------------------------------ NT-150: the bar's price order
def _one_bar(o, h, lo, c, side, tp, sl, cfg):
    """A position entered at bar 1's open (100) with absolute levels; bar 2 is the tested bar."""
    opens = np.array([100.0, 100.0, o, 100.0, 100.0])
    bars = Bars(opens, np.array([100.0, 100.0, h, 100.0, 100.0]), np.array([100.0, 100.0, lo, 100.0, 100.0]),
                np.array([100.0, 100.0, c, 100.0, 100.0]))
    res = run_backtest(_signals(5), bars, Scripted(orders={0: Order(side, 1.0, tp=tp, sl=sl, max_hold=10)}), cfg)
    return res.trades[0]


@pytest.mark.parametrize("tiebreak", ["sl_first", "tp_first"])
def test_an_open_beyond_the_take_profit_exits_there_at_the_open(tiebreak):
    cfg = BacktestConfig(same_bar_tiebreak=tiebreak)
    long_ = _one_bar(103.0, 103.5, 96.0, 97.0, "LONG", tp=102.0, sl=98.0, cfg=cfg)    # opens above TP, then the stop
    assert (long_.exit_reason, long_.exit_bar, long_.exit_price) == ("TP", 2, 103.0)
    short = _one_bar(97.0, 104.0, 96.5, 103.0, "SHORT", tp=98.0, sl=102.0, cfg=cfg)   # opens below TP, then the stop
    assert (short.exit_reason, short.exit_bar, short.exit_price) == ("TP", 2, 97.0)


@pytest.mark.parametrize("tiebreak", ["sl_first", "tp_first"])
def test_an_open_beyond_the_stop_exits_there_at_the_open(tiebreak):
    cfg = BacktestConfig(same_bar_tiebreak=tiebreak)
    long_ = _one_bar(97.0, 103.0, 96.5, 102.5, "LONG", tp=102.0, sl=98.0, cfg=cfg)     # opens below SL, then the TP
    assert (long_.exit_reason, long_.exit_price) == ("SL", 97.0)
    short = _one_bar(103.0, 103.5, 97.0, 97.5, "SHORT", tp=98.0, sl=102.0, cfg=cfg)
    assert (short.exit_reason, short.exit_price) == ("SL", 103.0)


@pytest.mark.parametrize("tiebreak, reason, price", [("sl_first", "SL", 98.0), ("tp_first", "TP", 102.0)])
def test_between_the_levels_the_tiebreak_still_decides(tiebreak, reason, price):
    tr = _one_bar(100.0, 103.0, 97.0, 100.0, "LONG", tp=102.0, sl=98.0, cfg=BacktestConfig(same_bar_tiebreak=tiebreak))
    assert (tr.exit_reason, tr.exit_price) == (reason, price)


@pytest.mark.parametrize("side, close, reason", [("LONG", 97.5, "SL"), ("LONG", 102.5, "TP"),
                                                 ("SHORT", 102.5, "SL"), ("SHORT", 97.5, "TP")])
def test_close_mode_exits_at_the_next_open(side, close, reason):
    tp, sl = (102.0, 98.0) if side == "LONG" else (98.0, 102.0)
    tr = _one_bar(100.0, 104.0, 96.0, close, side, tp=tp, sl=sl, cfg=BacktestConfig(tp_sl_on="close"))
    assert (tr.exit_reason, tr.exit_bar, tr.exit_price) == (reason, 3, 100.0)       # bar 3's open


def test_close_mode_ignores_wicks_and_asks_no_exit_after_a_level():
    tr = _one_bar(100.0, 104.0, 96.0, 100.0, "LONG", tp=102.0, sl=98.0, cfg=BacktestConfig(tp_sl_on="close"))
    assert tr.exit_reason == "EOW"


@pytest.mark.parametrize("mode", [{}, {"tp_sl_on": "close"}, {"same_bar_tiebreak": "tp_first"}])
@pytest.mark.parametrize("name", ["threshold_spike", "enhanced_multi_horizon", "liberal", "calibrated_quantile"])
def test_strategies_with_levels_pass_the_lookahead_probe_in_every_stop_mode(name, mode):
    from neural_trade.strategy import assert_no_lookahead

    f, bars = _frame(500, seed=3)
    vs = var_scale_from(f)
    cal = SignalFrame.build(_frame(500, seed=11)[0], vs)
    assert_no_lookahead(f, bars, lambda: build_strategy(name, calibration=cal), var_scale=vs,
                        config=BacktestConfig(**mode))
