"""An honest bar-by-bar backtest engine.

Timing: a strategy decides at bar t's CLOSE from signals that use predictions <= t; the order
fills at bar t+1's OPEN. The notebooks filled at the signal bar's own close, which is a price
nobody could trade at once the signal is known.

Per bar t the engine
1. at the open: fills a pending exit, then a pending entry (a gap through a stop fills at the
   open, not at the stop);
2. intrabar: checks stop-loss and take-profit in the bar's price order (NT-150): an open at or beyond a level
   exits there at the open; otherwise the bar's LOW/HIGH (the notebooks only saw closes) decide at the level,
   and when both are touched in one bar the stop is assumed first (``sl_first``). With ``tp_sl_on="close"``
   a level seen at the close exits at the next bar's open, like a strategy's exit;
3. at the close: a position held its holding time (the order's ``max_hold``, capped by
   ``BacktestConfig.max_hold`` when that is set) or flagged by ``exit_signal`` gets a pending exit; a flat book asks ``decide`` for a pending entry; equity is marked to the close.

Costs per side, on the mid notional: fee ``fee_bps`` + ``half_spread_bps`` + ``slippage_bps``
(0 by default, D-044: no trading costs assumed; set them explicitly to backtest at a cost). Fills
are the mid moved adversely by spread + slippage;
gross P&L is on mids, net = gross - costs. An open position is closed at the last close
(``EOW``) when ``mark_to_market_at_end``. Positions are sized on the NET equity. The gross book
(``equity_gross``, ``sharpe_gross``, ``gross_return``) is the book of the same decisions at zero cost: the
same entries and exits, each sized on that book's own equity, so it equals a zero-cost backtest (NT-145).
The trades' ``gross_pnl`` (and the summary's ``gross_pnl``, ``gross_long``, ``gross_short``, break-even cost)
stay on the net-sized positions, the costs added back on the net path (NT-409; ``performance.summarize``).

Exposure mode (NT-077; docs/research/2026-09-29-strategy-architectures/README.md section 5.1):
``run_backtest`` hands an ``ExposureStrategy`` to ``run_exposure_backtest``, which holds a signed
QUANTITY (so the exposure drifts with the price), decides a target exposure at the close every
``decide_every`` bars and rebalances at the next open only when the target leaves the no-trade band.
Same timing, same cost fields, no stops. Its random baseline is a circular-shift timing null
(``circular_shift_null``) instead of the size-matched random entries of discrete strategies.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import numbers
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, ClassVar, Dict, List, Mapping, Optional, Sequence

import numpy as np

from neural_trade.evaluation.frame import PredictionFrame
from neural_trade.core.horizons import horizon_keys
from neural_trade.strategy.performance import TRADE_STAT_KEYS, breakeven_cost_bps, periods_per_year, summarize
from neural_trade.strategy.signals import SignalFrame
from neural_trade.strategy.strategies import ExposureStrategy, RandomSignal, Strategies, Strategy
from neural_trade.strategy.trades import Order, Trade

logger = logging.getLogger(__name__)


DEFAULT_MAX_HOLD = 30       # bars an order without its own max_hold is held (a shorter cap shortens it, NT-468;
                            # before NT-146: the config's max_hold)


@dataclass
class BacktestConfig:
    fill: str = "next_open"
    fee_bps: float = 0.0
    half_spread_bps: float = 0.0
    slippage_bps: float = 0.0
    tp_sl_on: str = "high_low"          # or "close"
    same_bar_tiebreak: str = "sl_first"  # or "tp_first"
    # A cap on every order's holding time in bars (NT-146): None (the default) leaves each strategy its own
    # ``Order.max_hold``; a number caps it, min(order, cap). An order without a holding time is held
    # ``DEFAULT_MAX_HOLD`` bars, or the cap when that is shorter (NT-468). A cap must be a whole number >= 1.
    max_hold: Optional[int] = None
    mark_to_market_at_end: bool = True
    initial_equity: float = 10_000.0
    bar_minutes: float = 1.0
    random_seeds: int = 100

    def __post_init__(self):
        if self.fill != "next_open":
            raise ValueError("only fill='next_open' is supported (a same-bar close fill is look-ahead)")
        if self.tp_sl_on not in ("high_low", "close"):
            raise ValueError(f"tp_sl_on must be 'high_low' or 'close', got {self.tp_sl_on!r}")
        if self.same_bar_tiebreak not in ("sl_first", "tp_first"):
            raise ValueError(f"same_bar_tiebreak must be 'sl_first' or 'tp_first', got {self.same_bar_tiebreak!r}")
        if self.max_hold is not None:
            m = self.max_hold
            if (isinstance(m, (bool, np.bool_)) or not isinstance(m, numbers.Real) or not math.isfinite(m)
                    or int(m) != m or m < 1):
                raise ValueError(f"max_hold must be None (no cap) or a whole number of bars >= 1, got {m!r}")
            self.max_hold = int(m)

    def holding_bars(self, order_max_hold: Optional[int]) -> int:
        """The bars an order is held at most: the order's own ``max_hold`` (``DEFAULT_MAX_HOLD`` when it has
        none), capped by ``max_hold`` when that is set. A cap only shortens: an order without its own holding
        time keeps ``DEFAULT_MAX_HOLD`` under a longer cap (NT-468)."""
        own = int(order_max_hold) if order_max_hold is not None else DEFAULT_MAX_HOLD
        return own if self.max_hold is None else min(own, self.max_hold)

    @classmethod
    def from_record(cls, record: Dict[str, Any]) -> "BacktestConfig":
        """The config a stored result records (``BacktestResult.to_dict()["config"]``). A record written before
        NT-146 has no ``max_hold_caps`` flag: its ``max_hold`` was only the fallback for orders without a
        holding time (every shipped strategy sets one), never a cap, so it is read as None (no cap)."""
        known = {f.name for f in dataclasses.fields(cls)}
        values = {k: v for k, v in dict(record).items() if k in known}
        if not record.get("max_hold_caps", False):
            values["max_hold"] = None
        return cls(**values)

    def record(self) -> Dict[str, Any]:
        """This config as a stored result records it (``from_record`` reads it back): the fields, and
        ``max_hold_caps`` = True, which marks ``max_hold`` as a cap (NT-146)."""
        return {**asdict(self), "max_hold_caps": True}

    @property
    def slip_rate(self) -> float:
        return (self.half_spread_bps + self.slippage_bps) / 1e4

    @property
    def fee_rate(self) -> float:
        return self.fee_bps / 1e4

    @property
    def periods_per_year(self) -> int:
        """Bars per year at ``bar_minutes``, from ``performance.periods_per_year`` (the one function
        of the bar size and a named calendar; the 24/7 default gives ``minutes_per_year``)."""
        return periods_per_year(self.bar_minutes)


@dataclass
class Bars:
    """OHLC of each sample's decision bar (bar t = the last input bar of sample t)."""

    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    # breaks[t] is True when bar t is not followed by the next bar in time (a hole in the data lies between the
    # decision bars t and t + 1, NT-041): the discrete engine closes a position at bar t's close and enters
    # nothing there instead of filling across the hole. None = no break.
    breaks: Optional[np.ndarray] = None

    def __post_init__(self):
        for k in ("open", "high", "low", "close"):
            setattr(self, k, np.asarray(getattr(self, k), dtype=float).reshape(-1))
        if not (len(self.open) == len(self.high) == len(self.low) == len(self.close)):
            raise ValueError("open/high/low/close must have equal lengths")
        if self.breaks is not None:
            self.breaks = np.asarray(self.breaks, dtype=bool).reshape(-1)
            if len(self.breaks) != len(self.close):
                raise ValueError("breaks must have one entry per bar")
            if not self.breaks.any():
                self.breaks = None

    def __len__(self):
        return len(self.close)

    @classmethod
    def from_close(cls, close) -> "Bars":
        """Close-only bars: open = previous close, high/low = max/min(open, close)."""
        c = np.asarray(close, dtype=float).reshape(-1)
        o = np.concatenate([c[:1], c[:-1]])
        return cls(o, np.maximum(o, c), np.minimum(o, c), c)

    @classmethod
    def from_frame(cls, df, anchor_bars) -> "Bars":
        """Bars of a standardised OHLCV frame (Open/High/Low/Close columns) at the anchor rows.

        Anchors move forward one bar at a time (WINDOW_STEP = 1): the engine fills at bar t+1's open. Where an
        anchor jumps forward (the windows a hole spans were dropped, GAP_POLICY "drop") the bars before and
        after the jump are not neighbours: ``breaks`` marks it and the engine does not trade across it.
        """
        idx = np.asarray(anchor_bars, dtype=int)
        steps = np.diff(idx) if len(idx) > 1 else np.zeros(0, dtype=int)
        if len(steps) and (np.any(steps < 1) or np.median(steps) != 1):
            raise ValueError("anchor bars must be consecutive (WINDOW_STEP=1) for next-open fills; only isolated "
                             "jumps (a hole's dropped windows) are allowed")
        breaks = np.r_[steps != 1, False] if len(steps) else None
        cols = {c.lower(): c for c in df.columns}
        close = df[cols["close"]].to_numpy(float)[idx]
        get = lambda name: df[cols[name]].to_numpy(float)[idx] if name in cols else close  # noqa: E731
        return cls(get("open"), get("high"), get("low"), close, breaks)

    def slice(self, stop: int) -> "Bars":
        return Bars(self.open[:stop], self.high[:stop], self.low[:stop], self.close[:stop],
                    None if self.breaks is None else self.breaks[:stop])


@dataclass
class _Position:
    sign: int
    qty: float
    entry_mid: float
    entry_fill: float
    entry_bar: int
    tp: Optional[float]
    sl: Optional[float]
    max_hold: int
    order: Order
    entry_costs: float
    entry_fee: float
    gross_qty: float                    # the same position in the zero-cost book (NT-145)


@dataclass
class BacktestResult:
    strategy: str
    equity: np.ndarray                  # [N + 1]: initial, then marked at each bar's close
    # [N + 1] before costs. Discrete mode: the book of the same decisions at zero cost, equal to a zero-cost
    # backtest (NT-145). Exposure mode: the costs added back on the net path, whose rebalances depend on the
    # costs, so at a nonzero cost it is NOT a zero-cost backtest (NT-409)
    equity_gross: np.ndarray
    trades: List[Trade]
    decisions: List[Dict[str, Any]]     # every order placed: bar, side, size, reason
    position: np.ndarray                # [N] signed exposure (units of equity) held over each bar
    summary: Dict[str, float]
    config: BacktestConfig
    baselines: Dict[str, Dict[str, float]] = field(default_factory=dict)
    # Exposure mode only (run_exposure_backtest): mode "exposure"; the target exposure in force over
    # each bar (after that bar's open fill); every target evaluated at a decision bar.
    mode: str = "discrete"
    target_path: Optional[np.ndarray] = None
    targets: List[Dict[str, Any]] = field(default_factory=list)
    # Private: what the strategy was asked and answered at each bar (exit requests, each order's
    # tp/sl/max_hold); only ``assert_no_lookahead`` reads it. Not part of equality or repr.
    _trace: List[Dict[str, Any]] = field(default_factory=list, repr=False, compare=False)

    # The columns of ``trades_frame`` before its ``info_<key>`` and signal columns (NT-016).
    TRADE_COLUMNS: ClassVar[tuple] = ("side", "decision_bar", "entry_bar", "exit_bar", "entry_price", "exit_price",
                                      "notional", "gross_pnl", "costs", "exit_reason", "tp", "sl", "entry_reason",
                                      "net_pnl", "bars_held", "return_pct")
    SIGNAL_COLUMNS: ClassVar[tuple] = ("conviction", "weighted_direction", "strength", "avg_confidence", "agreement")

    def trades_frame(self, signals: Optional[SignalFrame] = None):
        """One row per trade: ``TRADE_COLUMNS``, then one ``info_<key>`` column per key of any trade's
        ``Trade.info`` (the entry order's info: ``info_tp1_offset``, ``info_confidence``, ``info_tier`` ...;
        NaN where a trade lacks the key), in order of first appearance.

        ``decision_bar`` is the bar at whose close the strategy placed the entry order: ``entry_bar - 1``,
        because the engine fills every entry at the next bar's open (``run_backtest``). ``gross_pnl`` at a
        nonzero cost is on the net-sized position, not a cost-0 result (NT-409); the summary's ``gross_return``
        is the zero-cost book (NT-145).

        ``signals``: the SignalFrame the backtest traded on. Its decision-bar context is joined, read at
        ``decision_bar`` (never at the fill bar, which the strategy had not seen): ``conviction`` (the trade's
        side x (weighted_direction - 0.5), as in ``trade_analytics_figure``), ``weighted_direction``,
        ``strength``, ``avg_confidence``, ``agreement``, and ``delta_<h>`` and ``sigma_<h>`` of the primary
        horizon ``h`` (``delta_h1`` and ``sigma_h1`` at three horizons; $). A backtest without trades gives an
        empty frame with the same columns."""
        import pandas as pd

        rows, info_keys = [], []
        for t in self.trades:
            row = asdict(t)
            info = row.pop("info", None) or {}
            row.update(decision_bar=t.entry_bar - 1, net_pnl=t.net_pnl, bars_held=t.bars_held, return_pct=t.return_pct)
            for k, v in info.items():
                if k not in info_keys:
                    info_keys.append(k)
                row[f"info_{k}"] = v
            rows.append(row)
        columns = list(self.TRADE_COLUMNS) + [f"info_{k}" for k in info_keys]
        df = pd.DataFrame(rows, columns=columns)
        if signals is not None:
            if len(signals) != len(self.position):
                raise ValueError(f"signals ({len(signals)}) are not the backtest's bars ({len(self.position)})")
            d = df["decision_bar"].to_numpy(int)
            sign = np.where(df["side"].to_numpy(object) == "LONG", 1.0, -1.0)
            p = signals.primary
            key = horizon_keys(np.asarray(signals.p).shape[1])[p]
            wdir = np.asarray(signals.weighted_direction, float)[d]
            df["conviction"] = sign * (wdir - 0.5)
            df["weighted_direction"] = wdir
            for name in ("strength", "avg_confidence", "agreement"):
                df[name] = np.asarray(getattr(signals, name), float)[d]
            df[f"delta_{key}"] = np.asarray(signals.delta, float)[d, p]
            df[f"sigma_{key}"] = np.asarray(signals.sigma, float)[d, p]
        return df

    def to_dict(self) -> Dict[str, Any]:
        return {"strategy": self.strategy, "summary": self.summary, "baselines": self.baselines,
                "config": self.config.record()}


def _level(value, is_offset, base):
    if value is None:
        return None
    return float(base + value) if is_offset else float(value)


def _close_stop(pos: "_Position", c: float, tiebreak: str) -> Optional[str]:
    """Close mode: "SL" / "TP" when the close is at or beyond that level (both: ``tiebreak``), else None."""
    up = pos.sign > 0
    sl = pos.sl is not None and (c <= pos.sl if up else c >= pos.sl)
    tp = pos.tp is not None and (c >= pos.tp if up else c <= pos.tp)
    if sl and tp:
        return "TP" if tiebreak == "tp_first" else "SL"
    return "SL" if sl else ("TP" if tp else None)


def run_backtest(signals: SignalFrame, bars: Bars, strategy: Strategy,
                 config: Optional[BacktestConfig] = None) -> BacktestResult:
    """Simulate ``strategy`` over the aligned ``signals`` and ``bars`` (same length). An
    ``ExposureStrategy`` goes to ``run_exposure_backtest``."""
    if isinstance(strategy, ExposureStrategy):
        return run_exposure_backtest(signals, bars, strategy, config)
    cfg = config or BacktestConfig()
    n = len(bars)
    if len(signals) != n:
        raise ValueError(f"signals ({len(signals)}) and bars ({n}) must be aligned")
    slip, fee = cfg.slip_rate, cfg.fee_rate
    equity_cash = cfg.initial_equity         # realised equity (net of all costs paid so far)
    gross_cash = cfg.initial_equity
    # The loop reads Python floats and appends to lists (NT-149): indexing a numpy array per bar costs more than the
    # arithmetic. Python and numpy float64 arithmetic are the same IEEE operations, so the results are bit-identical.
    opens, highs, lows, closes = bars.open.tolist(), bars.high.tolist(), bars.low.tolist(), bars.close.tolist()
    breaks = bars.breaks.tolist() if bars.breaks is not None else None
    equity = [cfg.initial_equity]          # initial, then marked at each bar's close
    equity_gross = [cfg.initial_equity]
    position = [0.0] * n
    trades: List[Trade] = []
    decisions: List[Dict[str, Any]] = []
    trace: List[Dict[str, Any]] = []
    pos: Optional[_Position] = None
    pending_entry: Optional[Order] = None
    pending_exit: Optional[str] = None
    warmup = int(strategy.warmup())
    fees_paid = 0.0
    # loop invariants (NT-149)
    decide, exit_signal = strategy.decide, strategy.exit_signal
    high_low, close_mode = cfg.tp_sl_on == "high_low", cfg.tp_sl_on == "close"
    tp_first, mark_end, last = cfg.same_bar_tiebreak == "tp_first", cfg.mark_to_market_at_end, n - 1
    # the held position's products, as the expressions below group them: (sign x qty), (sign x qty) x entry mid and
    # (sign x gross qty), set at each entry
    sq = sq_mid = sgq = 0.0

    def close_position(t, mid, reason):
        nonlocal pos, equity_cash, gross_cash, fees_paid
        exit_fill = mid * (1 - pos.sign * slip)
        exit_fee = fee * pos.qty * mid
        exit_costs = pos.qty * mid * slip + exit_fee
        gross = pos.sign * pos.qty * (mid - pos.entry_mid)
        equity_cash += gross - exit_costs
        gross_cash += pos.sign * pos.gross_qty * (mid - pos.entry_mid)
        fees_paid += exit_fee
        trades.append(Trade(side="LONG" if pos.sign > 0 else "SHORT", entry_bar=pos.entry_bar, exit_bar=t,
                            entry_price=pos.entry_fill, exit_price=exit_fill, notional=pos.qty * pos.entry_mid,
                            gross_pnl=gross, costs=pos.entry_costs + exit_costs, exit_reason=reason,
                            tp=pos.tp, sl=pos.sl, entry_reason=pos.order.reason, info=dict(pos.order.info)))
        pos = None

    for t in range(n):
        o, h, lo, c = opens[t], highs[t], lows[t], closes[t]
        # 1. at the open
        if pending_exit is not None and pos is not None:
            close_position(t, o, pending_exit)
        pending_exit = None
        if pending_entry is not None and pos is None:
            order = pending_entry
            sign = 1 if order.side == "LONG" else -1
            frac = min(max(float(order.size_frac), 0.0), 1.0)     # np.clip's value, NaN included, without its cost
            notional = frac * equity_cash
            if notional > 0:
                qty = notional / o
                entry_fee = fee * notional
                costs = notional * slip + entry_fee
                equity_cash -= costs
                fees_paid += entry_fee
                pos = _Position(sign, qty, o, o * (1 + sign * slip), t,
                                _level(order.tp, order.tp_is_offset, o), _level(order.sl, order.tp_is_offset, o),
                                cfg.holding_bars(order.max_hold),
                                order, costs, entry_fee, frac * gross_cash / o)
                sq, sgq = sign * qty, sign * pos.gross_qty
                sq_mid = sq * o
        pending_entry = None
        # 2. intrabar stop-loss / take-profit (high_low mode), in the bar's price order (NT-150): the open is the
        # bar's first price, so an open at or beyond a level exits there at the open; only between the levels
        # does the bar's path decide, and when its high and low touch both, ``same_bar_tiebreak`` does.
        if pos is not None and high_low:
            up = pos.sign > 0
            if pos.sl is not None and (o <= pos.sl if up else o >= pos.sl):
                close_position(t, o, "SL")          # a gap through the stop fills at the open, worse than the stop
            elif pos.tp is not None and (o >= pos.tp if up else o <= pos.tp):
                # a gap through the take-profit fills at the open, better than the level. In the default mode this
                # differs from the old rule only on a bar that opens beyond the take-profit and then touches the
                # stop: none in 252 backtests of 35 stored cells (runs/impl_logs/nt-081/nt150_count.txt)
                close_position(t, o, "TP")
            else:
                if up:
                    sl_hit = pos.sl is not None and lo <= pos.sl
                    tp_hit = pos.tp is not None and h >= pos.tp
                else:
                    sl_hit = pos.sl is not None and h >= pos.sl
                    tp_hit = pos.tp is not None and lo <= pos.tp
                if sl_hit and tp_hit:
                    tp_hit = tp_first
                    sl_hit = not tp_hit
                if sl_hit:
                    close_position(t, min(pos.sl, o) if up else max(pos.sl, o), "SL")
                elif tp_hit:
                    close_position(t, max(pos.tp, o) if up else min(pos.tp, o), "TP")
        # 3. at the close
        broken = breaks is not None and breaks[t]          # a hole follows this bar: no fill across it
        if pos is not None:
            position[t] = sq_mid / max(equity_cash, 1e-12)
            held = t - pos.entry_bar + 1
            stop = _close_stop(pos, c, cfg.same_bar_tiebreak) if close_mode else None
            if broken:
                pending_exit = None
                close_position(t, c, "EOW")
            elif stop is not None:
                pending_exit = stop                 # close mode: a level seen at the close fills at the next open
            elif held >= pos.max_hold:
                pending_exit = "TIME"
            else:
                pending_exit = exit_signal(signals, t, "LONG" if pos.sign > 0 else "SHORT", held, pos.entry_mid,
                                           pos.order)
                trace.append({"bar": t, "kind": "exit", "request": pending_exit})
        elif t >= warmup and t < last and not broken:
            pending_entry = decide(signals, t)
            if pending_entry is not None:
                decisions.append({"bar": t, "side": pending_entry.side, "size": pending_entry.size_frac,
                                  "reason": pending_entry.reason})
                o_ = pending_entry
                trace.append({"bar": t, "kind": "order", "tp": o_.tp, "sl": o_.sl, "tp_is_offset": o_.tp_is_offset,
                              "max_hold": o_.max_hold, "info": dict(o_.info)})
        if t == last and pos is not None and mark_end:
            close_position(t, c, "EOW")
        if pos is not None:
            move = c - pos.entry_mid
            equity.append(equity_cash + sq * move)
            equity_gross.append(gross_cash + sgq * move)
        else:
            equity.append(equity_cash + 0.0)
            equity_gross.append(gross_cash + 0.0)

    equity, equity_gross = np.array(equity, dtype=float), np.array(equity_gross, dtype=float)
    position = np.array(position, dtype=float)
    net_ret = np.diff(equity) / equity[:-1]
    gross_ret = np.diff(equity_gross) / equity_gross[:-1]
    summary = summarize(equity, net_ret, gross_ret, trades, fees_paid, float(np.mean(position != 0)) if n else 0.0,
                        cfg.periods_per_year)
    summary["gross_return"] = float(equity_gross[-1] / equity_gross[0] - 1.0)
    summary["costs_paid"] = float(sum(t.costs for t in trades))
    summary["gross_pnl"] = float(sum(t.gross_pnl for t in trades))
    summary["net_pnl"] = float(sum(t.net_pnl for t in trades))
    return BacktestResult(getattr(strategy, "name", type(strategy).__name__), equity, equity_gross, trades,
                          decisions, position, summary, cfg, _trace=trace)


# ------------------------------------------------------------------ exposure mode
def run_exposure_backtest(signals: SignalFrame, bars: Bars, strategy: ExposureStrategy,
                          config: Optional[BacktestConfig] = None) -> BacktestResult:
    """Simulate a target-exposure strategy over the aligned ``signals`` and ``bars``.

    Per bar t:

    1. at the open: a queued target is filled. The fill is the mid moved adversely by half-spread +
       slippage and the fee is charged on the traded notional (``BacktestConfig``'s cost fields, as in the
       discrete engine). The traded quantity is the one after which the exposure, marked at that open's mid
       on the equity left after the fill's own costs, equals the target exactly (NT-081; at zero cost the
       notional is |target - held exposure| x the equity at that open). So a full target never holds more
       than ``max_abs_exposure`` after costs, and a long at 1.0 never borrows. The book then holds a signed
       QUANTITY, so its exposure drifts with the price;
    2. at the close: equity is marked (cash + quantity x close) and ``position[t]`` is the drifted
       exposure quantity x close / equity. When t % decide_every == 0, t >= warmup and t < n - 1, the
       strategy's ``target(s, t, current)`` (current = ``position[t]``) is clipped to
       +-max_abs_exposure; if |target - current| > band it is queued for bar t + 1's open (with
       ``trade_to_band_edge``: current + sign(d) x (|d| - band), d = target - current). No stops;
    3. at the last close, with ``mark_to_market_at_end``, the book is closed out (costed like a fill).

    Returns a ``BacktestResult`` with ``mode`` = "exposure", ``trades`` = [], ``decisions`` = one
    record per fill {bar (the decision bar, as in the discrete engine), fill_bar (bar + 1; the last bar
    for the close-out), from, to, notional, costs, reason ("target", "band_edge", or "EOW" for the
    close-out), side ("LONG" for a buy, "SHORT" for a sell, so order markers work), fill (the price)}, ``targets`` = every target
    evaluated {bar, current, target (None when not finite: no decision), queued (the queued exposure
    or None)}, and ``target_path`` (the target in force over each bar). The summary has every key
    ``summarize`` gives, with ``n_trades`` = ``n_rebalances`` (the strategy's fills, the close-out
    excluded), so an activity floor reads one column for both modes; plus ``mean_abs_exposure``,
    ``traded_notional`` ($, close-out included), ``turnover`` (traded_notional / initial equity),
    ``cost_drag`` (costs / initial equity), ``breakeven_cost_bps`` (gross P&L / traded notional x 1e4
    x 2, a round trip) and ``gross_edge_per_trade_bps`` (a round trip of notional counts as one trade,
    so it equals ``breakeven_cost_bps``). ``avg_hold_bars`` is the mean number of bars from a fill to
    the next fill or the block's end; ``exposure`` the share of bars with a nonzero position. The per-trade
    figures ``performance.TRADE_STAT_KEYS`` (avg win / loss, expectancy, the long / short split) are NaN:
    a rebalance is not a round trip. ``gross_pnl``, ``gross_return`` and the gross equity at a nonzero cost
    are the costs added back on the net path, whose rebalances depend on the costs too (NT-409), so unlike the
    discrete engine's gross book (NT-145) they are not a zero-cost backtest.
    """
    if bars.breaks is not None:
        raise ValueError("exposure mode does not trade across a hole in the data (the block's bars have a break): "
                         "use a discrete strategy, or GAP_POLICY 'refuse' / a block without a hole")
    cfg = config or BacktestConfig()
    n = len(bars)
    if len(signals) != n:
        raise ValueError(f"signals ({len(signals)}) and bars ({n}) must be aligned")
    slip, fee = cfg.slip_rate, cfg.fee_rate
    rate = slip + fee                        # costs per unit of traded notional
    init = float(cfg.initial_equity)
    every = max(1, int(strategy.decide_every))
    band, cap = float(strategy.band), abs(float(strategy.max_abs_exposure))
    to_edge = bool(strategy.trade_to_band_edge)
    warmup = int(strategy.warmup())
    cash = gross_cash = init
    qty = 0.0
    held_target = 0.0
    opens, closes = bars.open.tolist(), bars.close.tolist()        # Python floats in the loop (NT-149)
    equity = [init]
    equity_gross = [init]
    position = np.zeros(n)
    target_path = np.zeros(n)
    decisions: List[Dict[str, Any]] = []
    targets: List[Dict[str, Any]] = []
    pending: Optional[tuple] = None
    tot = {"notional": 0.0, "costs": 0.0, "fees": 0.0}

    def fill(t, mid, to, decided_at, reason) -> bool:
        nonlocal cash, gross_cash, qty
        eq = cash + qty * mid
        if not (eq > 0 and mid > 0):
            return False
        new_qty = to * eq / mid
        if rate > 0.0 and new_qty != qty:
            # Exact target after costs (NT-081). With E = eq, the held notional Q0 = qty x mid and k = rate, the new
            # notional Q must equal to x (E - k |Q - Q0|), the equity left after this fill's own costs. With
            # s = sign(to x E - Q0) (buy +1, sell -1), Q - Q0 = (to x E - Q0) / (1 + s x to x k): an increase of a
            # long or of a short trades a little less than to x E - Q0, a decrease a little more. At the cap
            # (to = +-max_abs_exposure) the book then holds exactly the cap, and a long at 1.0 holds cash 0 (never
            # borrows). At k = 0 this is skipped, so a zero-cost run is bit-identical to before.
            denom = 1.0 + math.copysign(1.0, new_qty - qty) * to * rate
            if not denom > 0.0:
                raise ValueError(f"a cost of {rate:.4g} per unit of notional cannot reach exposure {to}")
            new_qty = qty + (new_qty - qty) / denom
        dq = new_qty - qty
        notional = abs(dq) * mid
        fee_paid = fee * notional
        costs = notional * slip + fee_paid
        frm = qty * mid / eq
        cash -= dq * mid + costs
        gross_cash -= dq * mid
        tot["notional"] += notional
        tot["costs"] += costs
        tot["fees"] += fee_paid
        decisions.append({"bar": decided_at, "fill_bar": t, "from": float(frm), "to": float(to),
                          "notional": float(notional), "costs": float(costs), "reason": reason,
                          "side": "LONG" if dq > 0 else "SHORT", "fill": float(mid * (1 + np.sign(dq) * slip))})
        qty = new_qty
        return True

    for t in range(n):
        o, c = opens[t], closes[t]
        if pending is not None:
            to, decided_at, reason = pending
            if fill(t, o, to, decided_at, reason):
                held_target = to
            pending = None
        target_path[t] = held_target
        eq_close = cash + qty * c
        current = qty * c / eq_close if eq_close > 0 else 0.0
        position[t] = current
        if t >= warmup and t < n - 1 and t % every == 0:
            raw = strategy.target(signals, t, current)
            rec = {"bar": t, "current": float(current), "target": None, "queued": None}
            if raw is not None and math.isfinite(raw):
                tgt = min(cap, max(-cap, float(raw)))
                rec["target"] = tgt
                d = tgt - current
                if abs(d) > band:
                    to = current + math.copysign(abs(d) - band, d) if to_edge else tgt
                    pending = (float(to), t, "band_edge" if to_edge else "target")
                    rec["queued"] = float(to)
            targets.append(rec)
        if t == n - 1 and cfg.mark_to_market_at_end and qty != 0.0:
            fill(t, c, 0.0, t, "EOW")
        equity.append(cash + qty * c)
        equity_gross.append(gross_cash + qty * c)

    equity, equity_gross = np.array(equity, dtype=float), np.array(equity_gross, dtype=float)
    net_ret = np.diff(equity) / equity[:-1]
    gross_ret = np.diff(equity_gross) / equity_gross[:-1]
    summary = summarize(equity, net_ret, gross_ret, [], tot["fees"], float(np.mean(position != 0)) if n else 0.0,
                        cfg.periods_per_year)
    fills = [d["fill_bar"] for d in decisions if d["reason"] != "EOW"]
    gross_pnl = float(equity_gross[-1] - init)
    be = breakeven_cost_bps(gross_pnl, tot["notional"])
    summary.update(
        n_trades=len(fills), n_rebalances=len(fills),
        avg_hold_bars=float(np.mean(np.diff(fills + [n]))) if fills else 0.0,
        mean_abs_exposure=float(np.mean(np.abs(position))) if n else 0.0,
        traded_notional=float(tot["notional"]), turnover=float(tot["notional"] / init),
        cost_drag=float(tot["costs"] / init), breakeven_cost_bps=be, gross_edge_per_trade_bps=be,
        costs_paid=float(tot["costs"]), gross_pnl=gross_pnl, net_pnl=float(equity[-1] - init),
        gross_return=float(equity_gross[-1] / equity_gross[0] - 1.0))
    # The per-trade figures (NT-016) have no meaning without round trips: n/a, not the zeros of an empty list.
    summary.update({k: float("nan") for k in TRADE_STAT_KEYS})
    return BacktestResult(getattr(strategy, "name", type(strategy).__name__), equity, equity_gross, [], decisions,
                          position, summary, cfg, mode="exposure", target_path=target_path, targets=targets)


def fill_events(result: BacktestResult) -> np.ndarray:
    """[N] the exposure each of the strategy's fills traded to, at its fill bar; NaN on bars without a
    fill (the end-of-block close-out is not the strategy's and is left out)."""
    events = np.full(len(result.position), np.nan)
    for d in result.decisions:
        if d.get("reason") != "EOW":
            events[d["fill_bar"]] = d["to"]
    return events


@dataclass
class _ReplayFills(ExposureStrategy):
    """Replays a schedule of fills (the timing null): at decision bar t it queues ``events[t + 1]``
    when that is finite, so every fill lands on its scheduled bar (a fill scheduled at bar 0 cannot be
    decided and is dropped). On a bar without an event it makes no decision (NaN, NT-081): answering the
    held exposure would be clipped to the cap and re-traded whenever the drift took it past the cap."""

    name: ClassVar[str] = "timing_null"
    events: Optional[np.ndarray] = None
    decide_every: int = 1
    band: float = 0.0

    def target(self, s, t, current):
        return float(self.events[t + 1])


TIMING_NULL_SEED = 0
TIMING_NULL_MARGIN = 720          # shifts stay at least min(720, n // 4) bars away from 0 and n


def circular_shift_null(signals: SignalFrame, bars: Bars, result: BacktestResult,
                        config: Optional[BacktestConfig] = None, seeds: Optional[int] = None) -> Dict[str, float]:
    """Where an exposure strategy ranks among copies of its own timing shifted in time.

    The strategy's own exposure path, as its schedule of fills (``fill_events``: the exposure each
    rebalance traded to, at its fill bar), is shifted circularly by ``seeds`` offsets (default: the
    config's ``random_seeds``) drawn by ``np.random.default_rng(TIMING_NULL_SEED)`` from [m, n - m],
    m = min(720, n // 4). Each shifted schedule is re-traded and re-costed by ``run_exposure_backtest``
    on the shifted path's own exposure changes (the notional at each shifted fill is |to - the drifted
    exposure then| x the equity then); the strategy itself is never called. The same targets, the same
    number of rebalances, random timing. Unshifted, the replay reproduces the strategy's equity.

    Returns the keys of ``random_same_frequency`` (``n_seeds``, ``random_mean_total_return``,
    ``random_mean_sharpe_net``, ``random_p05_total_return``, ``random_p95_total_return``,
    ``random_mean_gross_return``, ``percentile_total_return``, ``percentile_sharpe_net``,
    ``percentile_gross_return``; the gross keys from each shifted path's own ``before_costs_return``) plus
    ``null`` = "circular_shift", ``shift_min`` and ``shift_max``.
    Without rebalances, seeds or room to shift: ``n_seeds`` = 0 and NaN percentiles.
    """
    cfg = config or result.config
    k = int(seeds if seeds is not None else cfg.random_seeds)
    n = len(bars)
    m = min(TIMING_NULL_MARGIN, n // 4)
    if result.mode != "exposure" or k <= 0 or n < 2 or not result.summary.get("n_rebalances", 0):
        return {"n_seeds": 0, "null": "circular_shift", "percentile_total_return": float("nan"),
                "percentile_sharpe_net": float("nan")}
    shifts = np.random.default_rng(TIMING_NULL_SEED).integers(m, n - m + 1, size=k)
    events = fill_events(result)
    rets, sharpes, grosses = [], [], []
    for shift in shifts:
        r = run_exposure_backtest(signals, bars, _ReplayFills(events=np.roll(events, int(shift))), cfg)
        rets.append(r.summary["total_return"])
        sharpes.append(r.summary["sharpe_net"])
        grosses.append(before_costs_return(r.summary, cfg))
    rets, sharpes, grosses = np.array(rets), np.array(sharpes), np.array(grosses)
    gross = before_costs_return(result.summary, cfg)
    return {
        "n_seeds": k, "null": "circular_shift", "shift_min": m, "shift_max": n - m,
        "random_mean_total_return": float(rets.mean()), "random_mean_sharpe_net": float(sharpes.mean()),
        "random_p05_total_return": float(np.percentile(rets, 5)), "random_p95_total_return": float(np.percentile(rets, 95)),
        "random_mean_gross_return": float(grosses.mean()),
        "percentile_total_return": float(100.0 * np.mean(rets < result.summary["total_return"])),
        "percentile_sharpe_net": float(100.0 * np.mean(sharpes < result.summary["sharpe_net"])),
        "percentile_gross_return": float(100.0 * np.mean(grosses < gross)),
    }


# ------------------------------------------------------------------ baselines
def before_costs_return(summary: Mapping[str, Any], config: BacktestConfig) -> float:
    """The before-costs return every view and null shows for one run (NT-145): the summary's ``gross_return``, which for
    a discrete strategy is the book of the same decisions at zero cost and for an exposure strategy its rebalances
    with the costs added back. At zero cost both books are the net book, and this returns the trades' P&L over the
    initial equity, the number the views showed before NT-145, to the bit. At a cost, a summary without
    ``gross_return`` (stored before NT-145) gives NaN, with a warning that says why (NT-468)."""
    if config.slip_rate + config.fee_rate == 0.0:
        return summary.get("gross_pnl", 0.0) / float(config.initial_equity)
    if "gross_return" not in summary:
        # a summary stored before NT-145 at a cost: its only gross measure is the net-sized trades' P&L, another
        # number than the zero-cost book every other view shows, so none is given (NT-468)
        logger.warning("before-costs return not available: the summary at %.4g bps per side has no gross_return "
                       "(stored before NT-145); its gross_pnl is on the net-sized positions, not the zero-cost book",
                       1e4 * (config.slip_rate + config.fee_rate))
        return float("nan")
    return float(summary["gross_return"])


def _mean_fill_size(result: BacktestResult) -> float:
    """The mean size of the positions ``result`` opened (defined in ``random_same_frequency``);
    1.0 when no order opened one."""
    sizes = np.clip([float(d.get("size", 1.0)) for d in result.decisions], 0.0, 1.0)
    sizes = sizes[sizes > 0]
    return float(sizes.mean()) if len(sizes) else 1.0


def random_same_frequency(signals: SignalFrame, bars: Bars, result: BacktestResult,
                          config: Optional[BacktestConfig] = None, seeds: Optional[int] = None) -> Dict[str, float]:
    """Where the strategy ranks among random entries with its trade rate, holding time AND mean
    position size: ``RandomSignal`` with seeds 0..seeds-1 (default: the config's ``random_seeds``),
    so the same call gives the same numbers.

    Matched to ``result``: the entry rate is its trade count over its flat bars, the holding time its
    mean holding time (rounded, at least 1 bar), and ``size_frac`` its mean position size: the
    arithmetic mean, over the orders the strategy placed (``result.decisions``, one per entry; bars
    where ``decide`` returned None do not count), of each order's ``size_frac`` clipped to [0, 1] as
    the engine clips it at the fill, leaving out orders whose clipped size is 0 (they open no
    position). Every order counts once, whatever its holding time. After costs a return is mostly
    cost x size x trade count, so a null trading at full size while the strategy sizes down pays more
    costs and would make the strategy look skilled when it is not.

    Returns ``n_seeds``, ``trade_rate``, ``hold_bars``, ``size_frac``; over the seeds the mean, 5th and
    95th percentile of the net total return, the mean net Sharpe and the mean gross return
    (``before_costs_return`` of each seed's own run: since NT-145 the zero-cost book of that seed's decisions, the
    same measure as the strategy's, so the percentile compares like with like. A stored report written before
    NT-145 at a nonzero cost holds the net-sized measure, the trades' ``gross_pnl`` over the initial equity, in
    ``random_mean_gross_return`` and ``percentile_gross_return``; at zero cost the two are the same number, to the
    bit); and the strategy's
    percentile among the seeds (the share of
    seeds strictly below it, in %) by net return, net Sharpe and gross return. Without trades or
    seeds only ``n_seeds`` = 0 and NaN percentiles of net return and net Sharpe.

    An exposure-mode ``result`` (``result.mode == "exposure"``) gets the circular-shift timing null
    (``circular_shift_null``), with the same keys, instead.
    """
    if result.mode == "exposure":
        return circular_shift_null(signals, bars, result, config, seeds)
    cfg = config or result.config
    k = int(seeds if seeds is not None else cfg.random_seeds)
    n_tr = result.summary["n_trades"]
    if n_tr == 0 or k <= 0:
        return {"n_seeds": 0, "percentile_total_return": float("nan"), "percentile_sharpe_net": float("nan")}
    hold = max(1, int(round(result.summary["avg_hold_bars"])) or 1)
    flat_bars = max(1, len(bars) - int(result.summary["exposure"] * len(bars)))
    rate = min(1.0, n_tr / flat_bars)
    size = _mean_fill_size(result)
    rets, sharpes, grosses = [], [], []
    for seed in range(k):
        r = run_backtest(signals, bars, RandomSignal(trade_rate=rate, hold_bars=hold, seed=seed, size_frac=size), cfg)
        rets.append(r.summary["total_return"])
        sharpes.append(r.summary["sharpe_net"])
        grosses.append(before_costs_return(r.summary, cfg))
    rets, sharpes, grosses = np.array(rets), np.array(sharpes), np.array(grosses)
    gross = before_costs_return(result.summary, cfg)
    return {
        "n_seeds": k, "trade_rate": rate, "hold_bars": hold, "size_frac": size,
        "random_mean_total_return": float(rets.mean()), "random_mean_sharpe_net": float(sharpes.mean()),
        "random_p05_total_return": float(np.percentile(rets, 5)), "random_p95_total_return": float(np.percentile(rets, 95)),
        "random_mean_gross_return": float(grosses.mean()),
        "percentile_total_return": float(100.0 * np.mean(rets < result.summary["total_return"])),
        "percentile_sharpe_net": float(100.0 * np.mean(sharpes < result.summary["sharpe_net"])),
        "percentile_gross_return": float(100.0 * np.mean(grosses < gross)),
    }


def backtest(signals: SignalFrame, bars: Bars, strategy: Strategy, config: Optional[BacktestConfig] = None,
             baselines: bool = True) -> BacktestResult:
    """``run_backtest`` plus the baselines every report carries: buy-and-hold, always-flat, and
    random entries with the strategy's trade rate, holding time and mean size
    (``random_same_frequency``, ``config.random_seeds`` seeds); for an ``ExposureStrategy`` the
    random baseline under the same key is the circular-shift timing null (``circular_shift_null``)."""
    cfg = config or BacktestConfig()
    res = run_backtest(signals, bars, strategy, cfg)
    if baselines:
        # the baselines hold whatever ``max_hold`` caps: buy-and-hold holds to the end of the block (NT-146)
        uncapped = dataclasses.replace(cfg, max_hold=None)
        for name in ("buy_and_hold", "always_flat"):
            res.baselines[name] = run_backtest(signals, bars, Strategies.build(name), uncapped).summary
        res.baselines["random_same_freq"] = random_same_frequency(signals, bars, res, cfg)
    return res


def backtest_frame(frame: PredictionFrame, bars: Bars, strategy: Strategy, *, var_scale: float,
                   config: Optional[BacktestConfig] = None, calibrated: bool = True, baselines: bool = True,
                   lambdas=None) -> BacktestResult:
    """Build signals from a PredictionFrame (``var_scale`` from the CAL split) and backtest."""
    signals = SignalFrame.build(frame, var_scale, lambdas=lambdas, calibrated=calibrated)
    return backtest(signals, bars, strategy, config, baselines)


# ------------------------------------------------------------------ look-ahead self-test
def _perturb_after(frame: PredictionFrame, bars: Bars, t: int, rng) -> tuple:
    n = len(frame)
    tail = slice(t + 1, n)

    def jitter(a, scale):
        a = np.array(a, dtype=float, copy=True)
        a[tail] = a[tail] + rng.normal(0, scale, a[tail].shape)
        return a

    delta = {h: jitter(frame.delta[h], 500.0) for h in frame.horizons}
    prob = {h: np.clip(jitter(frame.direction_prob[h], 0.3), 0, 1) for h in frame.horizons}
    var = {h: np.abs(jitter(frame.variance_scaled[h], 1.0)) for h in frame.horizons}
    cal = None
    if frame.direction_prob_calibrated is not None:
        cal = {h: np.clip(jitter(frame.direction_prob_calibrated[h], 0.3), 0, 1) for h in frame.horizons}
    lc = jitter(frame.last_close, 300.0)
    # the raw heads (D-051 coherence flags) are predictions too: carry them, perturbed after t (NT-179)
    meta = dict(frame.meta or {})
    raw = meta.get("delta_raw")
    if isinstance(raw, dict) and all(h in raw for h in frame.horizons):
        meta["delta_raw"] = {h: jitter(raw[h], 500.0) for h in frame.horizons}
    f2 = PredictionFrame(frame.y, lc, delta, prob, var, frame.pred_scale, frame.pred_mean, frame.horizon_steps,
                         frame.split, cal, meta=meta)
    b2 = Bars(jitter(bars.open, 300.0), jitter(bars.high, 300.0), jitter(bars.low, 300.0), jitter(bars.close, 300.0), bars.breaks)
    return f2, b2


def _default_probes(base: BacktestResult, n: int, count: int) -> List[int]:
    """Probe bars for the self-test. A one-bar peek at bar t' reads a bar that differs only when the
    probe is t' itself, so the probes are every bar where an order was placed (``decisions``: each entry
    order, or each exposure fill's decision bar; a peek confined to a few orders among many exit requests is
    caught at its own bar, NT-170), up to ``count`` bars spread over the other bars where the strategy was
    asked something (exit requests, evaluated targets), and a uniform grid of 4. The last bar is never a
    probe (nothing after it can change)."""
    orders = {int(d["bar"]) for d in base.decisions}
    asked = sorted(({int(r["bar"]) for r in base._trace} | {int(d["bar"]) for d in base.targets}) - orders)
    asked = [t for t in asked if t < n - 1]
    picks = [asked[int(i)] for i in np.linspace(0, len(asked) - 1, min(count, len(asked)))] if asked else []
    grid = [int(i) for i in np.linspace(n // 8, n - 2, 4)] if n > 8 else []
    return sorted({t for t in orders if t < n - 1} | set(picks) | set(grid))


def _same(a, b) -> bool:
    """Equality of two traced values with NaN equal to NaN (NT-170): a NaN level, size or info value made afresh
    on each run is a new float object, and dict ``==`` calls two distinct NaN objects different. Recurses
    through dicts, lists and tuples; numpy arrays compare element-wise."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        try:
            return bool(np.array_equal(a, b, equal_nan=True))
        except TypeError:                   # non-numeric arrays have no NaN
            return bool(np.array_equal(a, b))
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)) and a != a and b != b:
        return True
    return bool(a == b)


def _upto(records: List[Dict[str, Any]], t: int, key: str = "bar") -> List[Dict[str, Any]]:
    return [r for r in records if r[key] <= t]


def assert_no_lookahead(frame: PredictionFrame, bars: Bars, make_strategy: Callable[[], Strategy], *,
                        var_scale: float, probes: Sequence[int] = (), config: Optional[BacktestConfig] = None,
                        seed: int = 0, n_probes: int = 24) -> None:
    """Perturb every prediction and bar AFTER t; everything the strategy was asked and answered up to
    t must be unchanged. Raises AssertionError naming the first differing bar. Compared, per probe t:

    * the ``decisions`` (bar, side, size, reason) with bar <= t;
    * the trace of the engine's questions to the strategy at bars <= t: every ``exit_signal`` answer,
      and each order's ``tp``, ``sl``, ``tp_is_offset``, ``max_hold`` and ``info`` (the ``decisions`` dicts
      carry none of these; ``info`` is compared although the engine never reads it, because a strategy's
      ``exit_signal`` may, and a peek there is a peek in what the trades frame reports);
    * the equity up to the mark at bar t's close.

    Decisions, trace and targets are compared with NaN equal to NaN (``_same``), so a NaN level or size is
    not a false alarm (NT-170).

    Exposure strategies: their fills up to bar t (``decisions`` with ``fill_bar`` <= t) and every
    target evaluated at a decision bar <= t (``targets``) must be unchanged; ``SignalFrame.build``
    rebuilds the EWMA sigma from the perturbed closes.

    Without ``probes``, the probes are every bar where an order was placed, up to ``n_probes`` more of the
    bars the base run asked the strategy about, and a grid of 4 (see ``_default_probes``); a one-bar peek is
    caught only at its own bar, so a peek in an exit request between the spread picks can still be missed."""
    cfg = config or BacktestConfig()
    rng = np.random.default_rng(seed)
    n = len(frame)
    base = run_backtest(SignalFrame.build(frame, var_scale), bars, make_strategy(), cfg)
    probes = list(probes) or _default_probes(base, n, n_probes)
    for t in probes:
        f2, b2 = _perturb_after(frame, bars, t, rng)
        other = run_backtest(SignalFrame.build(f2, var_scale), b2, make_strategy(), cfg)
        at = "fill_bar" if base.mode == "exposure" else "bar"   # an exposure record carries its fill (open t + 1)
        if not _same(_upto(base.decisions, t, at), _upto(other.decisions, t, at)):
            raise AssertionError(f"look-ahead: decisions up to bar {t} changed when data after {t} changed")
        if not _same(_upto(base._trace, t), _upto(other._trace, t)):
            raise AssertionError(f"look-ahead: exit requests or order levels up to bar {t} changed when data "
                                 f"after {t} changed")
        if not _same(_upto(base.targets, t), _upto(other.targets, t)):
            raise AssertionError(f"look-ahead: targets up to bar {t} changed when data after {t} changed")
        # equity[t + 1] is the mark at bar t's close
        if not np.allclose(base.equity[: t + 2], other.equity[: t + 2], rtol=0, atol=1e-9):
            first = int(np.argmax(~np.isclose(base.equity[: t + 2], other.equity[: t + 2], rtol=0, atol=1e-9)))
            raise AssertionError(f"look-ahead: equity at bar {first - 1} changed when data after {t} changed")

