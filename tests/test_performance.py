"""Hand-computed pins of the equity-curve and per-trade statistics in ``strategy/performance.py`` (NT-129).

Every expected number below is worked out in the comment beside it from the short input series, never copied
from the functions' output. The leaderboard ranks on ``sharpe_net`` (NT-031), so a silent change of any of
these definitions moves every board."""
from __future__ import annotations

import math

import numpy as np
import pytest

from neural_trade.strategy.performance import (max_drawdown, profit_factor, sharpe, sortino, summarize,
                                               trade_statistics, traded_notional)
from neural_trade.strategy.trades import Trade

# r = [0.01, -0.01, 0.02, 0.0]: mean 0.005; deviations 0.005, -0.015, 0.015, -0.005; squares 25, 225, 225, 25
# (x 1e-6), sum 500e-6. Population variance (ddof 0) 125e-6, sd sqrt(125e-6) = 0.0111803.
R = [0.01, -0.01, 0.02, 0.0]


def test_sharpe_is_the_annualised_mean_over_the_population_sd():
    # per bar 0.005 / sqrt(125e-6) = 1 / sqrt(5); annualised at 4 bars a year: x sqrt(4) = 2 / sqrt(5) = 0.894427.
    # (ddof 1 would give 0.005 / sqrt(500e-6 / 3) x 2 = 0.774597.)
    assert sharpe(R, periods_per_year=4) == pytest.approx(2 / math.sqrt(5), rel=1e-12)
    assert sharpe(R, periods_per_year=4) == pytest.approx(0.8944271910, rel=1e-9)
    # one bar a year: no annualisation, the per-bar ratio
    assert sharpe(R, periods_per_year=1) == pytest.approx(0.4472135955, rel=1e-9)


@pytest.mark.parametrize("flat", [[0.0, 0.0, 0.0], [], [0.01], [0.5, 0.5]])
def test_sharpe_is_zero_when_the_returns_do_not_vary(flat):
    # a series whose float sd is exactly 0 (no return, no bar, one bar, an exactly representable constant):
    # the ratio is undefined and reported as 0
    assert sharpe(flat, periods_per_year=525_600) == 0.0


@pytest.mark.xfail(strict=True, reason="NT-129 finding, not fixed here: a constant non-zero return such as 0.003 "
                   "has a float sd of 4.3e-19, not 0, so sharpe() returns 6.9e15 per bar (x sqrt(ppy)) instead of "
                   "the documented 0 when flat. Reported to the lead; the pin flips when the rule is fixed.")
def test_sharpe_of_a_constant_gain_is_zero():
    assert sharpe([0.003, 0.003, 0.003], periods_per_year=525_600) == 0.0


def test_sharpe_sign_follows_the_mean():
    assert sharpe([-x for x in R], periods_per_year=4) == pytest.approx(-2 / math.sqrt(5), rel=1e-12)


def test_sortino_divides_by_the_root_mean_square_of_the_downside_over_all_bars():
    # downside = sqrt(mean(min(r, 0)^2)) over ALL four bars = sqrt((0 + 1e-4 + 0 + 0) / 4) = sqrt(2.5e-5) = 0.005;
    # mean 0.005 / 0.005 = 1 per bar, x sqrt(4) = 2.0. (Averaging over the one negative bar only gives 0.01 and 1.0;
    # the population sd of the negatives would be 0.)
    assert sortino(R, periods_per_year=4) == pytest.approx(2.0, rel=1e-12)
    # [-0.02, 0.01, 0.01, 0.0]: mean 0; downside sqrt(4e-4 / 4) = 0.01 -> 0
    assert sortino([-0.02, 0.01, 0.01, 0.0], periods_per_year=4) == pytest.approx(0.0, abs=1e-12)
    # [-0.01, -0.03]: mean -0.02; downside sqrt((1e-4 + 9e-4) / 2) = sqrt(5e-4) = 0.0223607 -> -0.894427 per bar
    assert sortino([-0.01, -0.03], periods_per_year=1) == pytest.approx(-0.02 / math.sqrt(5e-4), rel=1e-12)


@pytest.mark.parametrize("no_downside", [[0.01, 0.02], [0.0, 0.0], []])
def test_sortino_is_zero_without_a_losing_bar(no_downside):
    assert sortino(no_downside, periods_per_year=4) == 0.0


def test_max_drawdown_is_the_largest_fall_from_the_running_peak_as_a_fraction_of_that_peak():
    # [100, 80, 120, 90, 130]: running peak 100, 100, 120, 120, 130; falls 0, 20/100 = 0.2, 0, 30/120 = 0.25, 0.
    # The deepest fall is from the later peak 120 (not from the first value 100: 10/100) and is measured on the
    # peak (30/120 = 0.25), not on the trough (30/90 = 0.333).
    assert max_drawdown([100.0, 80.0, 120.0, 90.0, 130.0]) == pytest.approx(0.25, rel=1e-12)
    # [100, 120, 90, 110, 60, 80]: from 120 to 60 = 0.5
    assert max_drawdown([100.0, 120.0, 90.0, 110.0, 60.0, 80.0]) == pytest.approx(0.5, rel=1e-12)
    # a drawdown at the very first step: 100 -> 75 = 0.25
    assert max_drawdown([100.0, 75.0]) == pytest.approx(0.25, rel=1e-12)


@pytest.mark.parametrize("never_falls", [[100.0, 100.0, 101.0, 150.0], [7.0], []])
def test_max_drawdown_is_zero_when_the_equity_never_falls(never_falls):
    assert max_drawdown(never_falls) == 0.0


def test_profit_factor_is_gains_over_losses_and_ignores_zero_trades():
    # gains 3 + 2 = 5, losses 1 + 2 = 3; the 0 trade adds to neither: 5 / 3
    assert profit_factor([3.0, -1.0, 2.0, -2.0, 0.0]) == pytest.approx(5 / 3, rel=1e-12)
    assert profit_factor([-1.0, -4.0]) == 0.0                     # no gain: 0 / 5
    assert profit_factor([1.0, 2.0]) == math.inf                  # no loss, some gain
    assert math.isnan(profit_factor([0.0, 0.0]))                  # neither
    assert math.isnan(profit_factor([]))
    assert profit_factor(iter([2.0, -1.0])) == pytest.approx(2.0)  # any iterable


# Four hand-made trades on an initial equity of 10,000. net = gross - costs, bars_held = exit - entry.
#   T1 LONG  bars 1 -> 4  notional 1000  gross  30  costs 2  net  28  held 3
#   T2 SHORT bars 5 -> 7  notional 2000  gross -10  costs 4  net -14  held 2
#   T3 LONG  bars 8 -> 9  notional  500  gross   3  costs 3  net   0  held 1   (net exactly 0)
#   T4 SHORT bars 10 -> 14 notional 1500 gross   9  costs 1  net   8  held 4
TRADES = [Trade("LONG", 1, 4, 100.0, 103.0, 1000.0, 30.0, 2.0, "TIME"),
          Trade("SHORT", 5, 7, 100.0, 100.5, 2000.0, -10.0, 4.0, "SL"),
          Trade("LONG", 8, 9, 100.0, 100.6, 500.0, 3.0, 3.0, "TP"),
          Trade("SHORT", 10, 14, 100.0, 99.4, 1500.0, 9.0, 1.0, "REV")]
EQUITY = np.array([10_000.0, 10_028.0, 10_014.0, 10_014.0, 10_022.0])


def test_trade_statistics_count_a_zero_net_trade_as_a_loss():
    st = trade_statistics(TRADES)
    # winners (net > 0): 28 and 8 -> avg_win 18. Losers (net <= 0): -14 and the 0 of T3 -> avg_loss -7 (with
    # "net < 0" it would be -14, and T3 would sit in neither average).
    assert st["avg_win"] == pytest.approx(18.0, rel=1e-12)
    assert st["avg_loss"] == pytest.approx(-7.0, rel=1e-12)
    assert st["expectancy"] == pytest.approx((28 - 14 + 0 + 8) / 4, rel=1e-12)       # 5.5
    # long: T1, T3 -> gross 33, net 28; short: T2, T4 -> gross -1, net -6
    assert (st["n_long"], st["gross_long"], st["net_long"]) == (2, pytest.approx(33.0), pytest.approx(28.0))
    assert (st["n_short"], st["gross_short"], st["net_short"]) == (2, pytest.approx(-1.0), pytest.approx(-6.0))


def test_trade_statistics_of_a_single_zero_trade_and_of_no_trade():
    zero = [Trade("LONG", 0, 1, 100.0, 100.0, 1000.0, 2.0, 2.0, "TIME")]   # net 2 - 2 = 0
    st = trade_statistics(zero)
    assert math.isnan(st["avg_win"]) and st["avg_loss"] == 0.0 and st["expectancy"] == 0.0
    none = trade_statistics([])
    assert all(math.isnan(none[k]) for k in ("avg_win", "avg_loss", "expectancy"))
    assert (none["n_long"], none["gross_long"], none["net_short"]) == (0, 0.0, 0.0)


def test_traded_notional_adds_both_sides_of_every_trade():
    # entry notional + exit notional (= entry notional + side x gross): T1 2000 + 30, T2 4000 + 10 (short: -(-10)),
    # T3 1000 + 3, T4 3000 - 9 -> 2030 + 4010 + 1003 + 2991 = 10034
    assert traded_notional(TRADES) == pytest.approx(10_034.0, rel=1e-12)


def test_summarize_pins_every_trade_and_equity_figure():
    net_r = np.array([0.0028, -0.0014, 0.0, 0.0008])
    out = summarize(EQUITY, net_r, net_r * 2, TRADES, fees_paid=7.5, exposure=0.4, periods_per_year=1)
    assert out["n_trades"] == 4
    assert out["total_return"] == pytest.approx(22 / 10_000, rel=1e-12)              # 10022 / 10000 - 1
    assert out["max_drawdown"] == pytest.approx(14 / 10_028, rel=1e-12)              # 10028 -> 10014
    assert out["hit_rate"] == pytest.approx(0.5)            # net > 0: T1, T4 of 4 (T3's 0 is not a hit)
    assert out["hit_rate_gross"] == pytest.approx(0.75)     # gross > 0: T1, T3, T4
    assert out["profit_factor"] == pytest.approx(36 / 14, rel=1e-12)                 # (28 + 8) / 14
    assert out["avg_hold_bars"] == pytest.approx(2.5)        # (3 + 2 + 1 + 4) / 4
    # turnover: both sides of every entry notional over the initial equity: 2 x (1000+2000+500+1500) / 10000
    assert out["turnover"] == pytest.approx(1.0, rel=1e-12)
    assert out["traded_notional"] == pytest.approx(10_034.0, rel=1e-12)
    # break-even round trip: gross 30 - 10 + 3 + 9 = 32 over 10034, x 1e4 x 2 = 63.78 bps
    assert out["breakeven_cost_bps"] == pytest.approx(32 / 10_034 * 2e4, rel=1e-12)
    # mean of gross / notional: (0.03 - 0.005 + 0.006 + 0.006) / 4 = 0.00925 -> 92.5 bps
    assert out["gross_edge_per_trade_bps"] == pytest.approx(92.5, rel=1e-12)
    assert out["avg_win"] == pytest.approx(18.0) and out["avg_loss"] == pytest.approx(-7.0)
    assert (out["fees_paid"], out["exposure"]) == (7.5, 0.4)
    # Sharpe of net_r: mean 0.00055; deviations 0.00225, -0.00195, -0.00055, 0.00025; squares 5.0625, 3.8025,
    # 0.3025, 0.0625 (x 1e-6), sum 9.23e-6, population variance 2.3075e-6
    assert out["sharpe_net"] == pytest.approx(0.00055 / math.sqrt(2.3075e-6), rel=1e-9)
    assert out["sharpe_gross"] == pytest.approx(0.00055 / math.sqrt(2.3075e-6), rel=1e-9)   # x 2 cancels
    # Sortino of net_r: downside sqrt(0.0014^2 / 4) = 0.0007 -> 0.00055 / 0.0007
    assert out["sortino"] == pytest.approx(0.00055 / 0.0007, rel=1e-9)


def test_summarize_without_trades():
    flat = np.full(4, 10_000.0)
    out = summarize(flat, np.zeros(3), np.zeros(3), [], fees_paid=0.0, exposure=0.0, periods_per_year=1)
    assert (out["n_trades"], out["total_return"], out["max_drawdown"], out["avg_hold_bars"], out["turnover"]) == (
        0, 0.0, 0.0, 0.0, 0.0)
    assert math.isnan(out["hit_rate"]) and math.isnan(out["hit_rate_gross"]) and math.isnan(out["profit_factor"])
    assert math.isnan(out["breakeven_cost_bps"]) and math.isnan(out["gross_edge_per_trade_bps"])
