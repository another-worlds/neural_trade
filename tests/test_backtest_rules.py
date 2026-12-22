"""The backtest engine's books, holding cap and stop fills (NT-145, NT-146, NT-150): the gross book of a discrete
strategy is the same decisions at zero cost; ``BacktestConfig.max_hold`` caps every order's holding time; stop and
take-profit fills follow the bar's price order, and close-mode exits fill at the next open."""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Dict, Optional

import numpy as np
import pytest

from neural_trade.evaluation.frame import HORIZONS, PredictionFrame
from neural_trade.strategy import (BacktestConfig, Bars, Order, SignalFrame, Strategy, build_strategy, run_backtest,
                                   var_scale_from)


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
