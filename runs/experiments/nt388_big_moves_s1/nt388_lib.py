"""nt388_big_moves_s1 shared code: signals, gates, sides, the arms' strategies (CPU only; reads stored cells only).

The pass rule and every definition are in README.md (committed alone first, 2b3ec030). Run every script with
CUDA_VISIBLE_DEVICES=-1, PYTHONIOENCODING=utf-8 and PYTHONPATH=<this worktree>/src, from this folder.

Reuses vol_sizing_s1's library (``vs1_lib``: the 24 cells, the cell loader, the CSV and its sha256, CQ-1) and
acc_recheck_v1's unsigned-target code (``cpu_recheck/cpu-unsigned/unsigned.py``: roll_mean, the HAR features, fit_lr),
copied verbatim below where marked.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Dict, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vol_sizing_s1"))
import vs1_lib as V  # noqa: E402  (imports neural_trade first: CUDA DLL path; nothing here touches the GPU)

from neural_trade.strategy.backtest import BacktestConfig, run_backtest  # noqa: E402
from neural_trade.strategy.strategies import Strategy  # noqa: E402
from neural_trade.strategy.trades import Order  # noqa: E402

SCRATCH = Path(os.environ.get("NT388_SCRATCH", "D:/Разобрать/nt/nt388_scratch"))
PASS_RULE_COMMIT = "2b3ec030"
W = V.W                        # anchor = window start + 59
STEP = 15                      # big20's horizon (h1) and the trailing move of REV, the breakout band's scale
BIG = 20e-4                    # big20: |c[a+15] / c[a] - 1| > 20 bps
Q_PRIMARY, H_PRIMARY = 0.05, 15
QS = (0.10, 0.05, 0.02, 0.01)
HS = (15, 60)
COSTS = (0.0, 10.0)
NET_ENTRY_Q = 0.9              # calibrated_quantile's lines (D-009)
REV_Q = 0.8                    # |z| at least its cal 0.8 quantile
BRK_K = 1.0                    # band = 1 sigma over 15 bars
WATCH = 15
ARMS = ("H-LONG", "H-NET", "H-REV", "H-BRK", "N-NET", "R-REV")
EXTRAS = ("H-NETm", "H-REVa")  # descriptive, primary setting only
GATE_OF = {"H-LONG": "HAR", "H-NET": "HAR", "H-REV": "HAR", "H-BRK": "HAR", "N-NET": "NET", "R-REV": "RV",
           "H-NETm": "HAR", "H-REVa": "HAR"}
SIDE_OF = {"H-LONG": "LONG", "H-NET": "NET", "H-REV": "REV", "H-BRK": "BRK", "N-NET": "NET", "R-REV": "REV",
           "H-NETm": "NETm", "H-REVa": "REVa"}
SEED_DEPENDENT = {"H-NET", "N-NET", "H-NETm"}
CELLS = V.CELLS
BLOCKS = [f"A{f}" for f in range(-10, -1)] + [f"B{f}" for f in range(-10, -5)]


def tag(q: float, h: int) -> str:
    return f"q{int(round(q * 1000)):03d}_H{h}"


def ctag(cost: float) -> str:
    return f"c{int(cost)}"


# ------------------------------------------------------------------ acc_recheck_v1 unsigned.py, verbatim parts
def roll_mean(x, k):
    """unsigned.py lines 53-57."""
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[k - 1:] = (cs[k:] - cs[:-k]) / k
    return out


def price_features(C: np.ndarray, hour: np.ndarray, dow: np.ndarray) -> Dict[str, np.ndarray]:
    """unsigned.py lines 49-66 (RV_k, HARX, the trailing 15-bar log move) plus z = r15 / (sqrt(RV_60) sqrt(15)).
    Row i reads closes 0..i only (cumulative sums and backward differences)."""
    lc = np.log(C)
    r1 = np.concatenate([[0.0], np.diff(lc)])
    RV = {k: roll_mean(r1 ** 2, k) for k in (15, 60, 240, 1440)}
    HARX = np.column_stack([np.log(RV[k] + 1e-14) for k in (15, 60, 240, 1440)]
                           + [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), (dow >= 5).astype(float)])
    r15 = lc - np.concatenate([np.full(STEP, np.nan), lc[:-STEP]])
    with np.errstate(divide="ignore", invalid="ignore"):
        z = r15 / (np.sqrt(RV[60]) * math.sqrt(STEP))
    return {"RV": RV, "HARX": HARX, "r15": r15, "z": z, "r1": r1}


def fit_lr(X, y):
    """unsigned.py lines 116-120 (C = 1, max_iter 3000; decision function on the standardised features)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    ok = np.all(np.isfinite(X), 1)
    sc = StandardScaler().fit(X[ok])
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[ok]), y[ok])
    return lambda Z: lr.decision_function(sc.transform(np.nan_to_num(Z)))


class Market388:
    """The Binance bars (vs1_lib.Market: the CSV, its closes and timestamps) and this screen's price features."""

    def __init__(self):
        self.mk = V.Market()
        self.C = self.mk.C
        self.TS = self.mk.TS
        self.hour = self.TS.dt.hour.to_numpy()
        self.dow = self.TS.dt.dayofweek.to_numpy()
        self.F = price_features(self.C, self.hour, self.dow)

    def har_fit(self, train_block):
        """big20 on the training-block anchors (unsigned.py lines 152-164 with s = 15, target big20)."""
        a_t = train_block["start"] + W + np.arange(train_block["n"])
        y = (np.abs(self.C[a_t + STEP] / self.C[a_t] - 1.0) > BIG).astype(int)
        return fit_lr(self.F["HARX"][a_t], y), a_t


# ------------------------------------------------------------------ one cell's signals
@dataclass
class CellSignals:
    cell: object                      # vs1_lib.Cell
    har: object                       # the fitted HAR score function
    a_train: np.ndarray
    score_oos: Dict[str, np.ndarray]  # gate source -> [n]
    score_cal: Dict[str, np.ndarray]
    side: Dict[str, np.ndarray]       # side rule -> [n] in {-1, 0, +1} (BRK has none: it is stateful)
    lines: Dict[str, float]           # every cal-block line used
    band: np.ndarray                  # BRK's band per bar (return units)

    def tau(self, src: str, q: float) -> float:
        s = self.score_cal[src]
        return float(np.quantile(s[np.isfinite(s)], 1.0 - q))

    def gate(self, src: str, q: float) -> np.ndarray:
        s = self.score_oos[src]
        return np.isfinite(s) & (s >= self.tau(src, q))


def cell_signals(c, m: Market388) -> CellSignals:
    cell = V.load_cell(c, m.mk)
    har, a_train = m.har_fit(cell.meta["blocks"]["train"])
    a_o, a_c = cell.a_oos, cell.a_cal
    F = m.F
    score_oos = {"HAR": har(F["HARX"][a_o]),
                 "NET": np.asarray(cell.frame.sigma("h1"), float) / np.asarray(cell.frame.last_close, float),
                 "RV": F["RV"][60][a_o]}
    score_cal = {"HAR": har(F["HARX"][a_c]),
                 "NET": np.asarray(cell.cal_frame.sigma("h1"), float) / np.asarray(cell.cal_frame.last_close, float),
                 "RV": F["RV"][60][a_c]}
    w_o = np.asarray(cell.signals.oos.weighted_direction, float)
    w_c = np.asarray(cell.signals.cal.weighted_direction, float)
    hi, lo, med = (float(np.quantile(w_c, x)) for x in (NET_ENTRY_Q, 1.0 - NET_ENTRY_Q, 0.5))
    z_o, z_c = F["z"][a_o], F["z"][a_c]
    zc = np.abs(z_c[np.isfinite(z_c)])
    z_thr = float(np.quantile(zc, REV_Q))
    side = {"LONG": np.ones(len(a_o), int),
            "NET": np.where(w_o > hi, 1, np.where(w_o < lo, -1, 0)),
            "NETm": np.where(w_o > med, 1, np.where(w_o < med, -1, 0)),
            "REV": np.where(np.isfinite(z_o) & (np.abs(z_o) >= z_thr), -np.sign(np.nan_to_num(z_o)), 0).astype(int),
            "REVa": (-np.sign(np.nan_to_num(z_o))).astype(int)}
    band = BRK_K * np.sqrt(F["RV"][60][a_o]) * math.sqrt(STEP)
    lines = {"net_hi": hi, "net_lo": lo, "net_median": med, "rev_abs_z": z_thr}
    return CellSignals(cell, har, a_train, score_oos, score_cal, side, lines, band)


# ------------------------------------------------------------------ strategies
@dataclass
class GatedTimeExit(Strategy):
    """Enter at bar t's close when the gate holds and the side is not 0; time exit after ``hold`` bars."""

    name: ClassVar[str] = "nt388_gated"
    gate: Optional[np.ndarray] = None
    side: Optional[np.ndarray] = None
    hold: int = H_PRIMARY

    def decide(self, s, t):
        if self.gate[t]:
            sd = int(self.side[t])
            if sd != 0:
                return Order("LONG" if sd > 0 else "SHORT", 1.0, reason="gated", max_hold=self.hold)
        return None


@dataclass
class BreakoutWatch(Strategy):
    """BRK (README "Side"): a gated flat bar arms a watch; the first close beyond +-band within WATCH bars enters."""

    name: ClassVar[str] = "nt388_breakout"
    gate: Optional[np.ndarray] = None
    close: Optional[np.ndarray] = None
    band: Optional[np.ndarray] = None
    hold: int = H_PRIMARY
    watch: int = WATCH

    def __post_init__(self):
        self._armed = None            # (t0, c0, b0)

    def decide(self, s, t):
        if self._armed is not None:
            t0, c0, b0 = self._armed
            if t - t0 <= self.watch:
                move = self.close[t] / c0 - 1.0
                if move >= b0:
                    self._armed = None
                    return Order("LONG", 1.0, reason="breakout", max_hold=self.hold)
                if move <= -b0:
                    self._armed = None
                    return Order("SHORT", 1.0, reason="breakout", max_hold=self.hold)
            if t - t0 >= self.watch:
                self._armed = None
        if self._armed is None and self.gate[t]:
            b = float(self.band[t])
            if math.isfinite(b) and b > 0:
                self._armed = (t, float(self.close[t]), b)
        return None


@dataclass
class SizedBuyAndHold(Strategy):
    """Buy-and-hold at size f (BHf): decided at bar 0, filled at bar 1's open, held to the block's end."""

    name: ClassVar[str] = "nt388_bh_sized"
    size: float = 1.0

    def decide(self, s, t):
        return Order("LONG", float(self.size), reason="buy_and_hold", max_hold=10 ** 9) if t == 0 else None


def make_strategy(cs: CellSignals, arm: str, q: float, hold: int) -> Strategy:
    gate = cs.gate(GATE_OF[arm], q)
    rule = SIDE_OF[arm]
    if rule == "BRK":
        return BreakoutWatch(gate=gate, close=np.asarray(cs.cell.bars.close, float), band=cs.band, hold=hold)
    return GatedTimeExit(gate=gate, side=cs.side[rule], hold=hold)


def bt_config(fee_bps: float) -> BacktestConfig:
    return BacktestConfig(fee_bps=float(fee_bps), bar_minutes=1.0)


def run_arm(cs: CellSignals, arm: str, q: float, hold: int, fee_bps: float):
    return run_backtest(cs.cell.signals.oos, cs.cell.bars, make_strategy(cs, arm, q, hold), bt_config(fee_bps))


def run_bhf(cs: CellSignals, size: float, fee_bps: float):
    return run_backtest(cs.cell.signals.oos, cs.cell.bars, SizedBuyAndHold(size=size), bt_config(fee_bps))


def trade_table(result) -> np.ndarray:
    """[k, 6]: entry bar, exit bar, side (+1/-1), e = gross P&L / entry notional, R = the long return over the trade
    (e x side), EOW flag."""
    rows = []
    for t in result.trades:
        sd = 1.0 if t.side == "LONG" else -1.0
        e = t.gross_pnl / t.notional if t.notional > 0 else float("nan")
        rows.append((t.entry_bar, t.exit_bar, sd, e, e * sd, 1.0 if t.exit_reason == "EOW" else 0.0))
    return np.asarray(rows, float).reshape(-1, 6)


def net_returns(result) -> np.ndarray:
    return V.bar_returns(result)[0]


def exposure(result) -> float:
    return float(np.mean(np.abs(np.asarray(result.position, float))))
