"""vol_sizing_s1 shared code: the cells, HAR, the arms (CPU only; reads the stored cells, never writes there).

The pass rule and every definition are in README.md (committed alone first, c346b583). Run every script with
CUDA_VISIBLE_DEVICES=-1, PYTHONIOENCODING=utf-8 and PYTHONPATH=<this worktree>/src.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import neural_trade  # noqa: F401  (CUDA DLL path; nothing here touches the GPU)
from neural_trade.experiments.scorer import BlockSignals, load_block
from neural_trade.strategy.backtest import BacktestConfig, run_backtest, run_exposure_backtest
from neural_trade.strategy.params import build_backtest_config, build_strategy
from neural_trade.strategy.signals import EWMA_WARMUP
from neural_trade.strategy.strategies import ExposureStrategy, QuantileSignalStrategy
from neural_trade.strategy.variance_strategies import VolTargetStrategy

HERE = Path(__file__).resolve().parent
MAIN = Path("D:/Разобрать/nt/neural_trade")
CSV = Path("D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv")
CSV_SHA256 = "b2b2809957c746d25e73711fe1ae6c03890467e2f048d21833a9803d090a1bba"
W = 59                       # anchor = window start + 59 (60-bar window)
DECIDE_EVERY = 60            # vol_target's cadence (NT-077)
BANDS = (0.10, 0.25)         # primary, secondary (research note 2026-09-29 section 3, shortlist 1)
COSTS = (0.0, 10.0)          # fee bps per side: D-044's 0 and the 10 bps sensitivity line
FIRST_FILL = EWMA_WARMUP + 1  # 241: the first decision is at bar 240, filled at bar 241's open

# (set, scenario, fold, seed, run id): the hygiene arm (the D-073 bundle) of funnel_night_v1, README "Data".
CELLS = [
    ("A", "funnel_night_v1_screen", -10, 0, "20261201T175919Z-006d0d20-6c1f435d-hygiene__f-10__s0-7613b1"),
    ("A", "funnel_night_v1_screen", -9, 0, "20261201T180348Z-006d0d20-243bd07e-hygiene__f-9__s0-7613b1"),
    ("A", "funnel_night_v1_screen", -8, 0, "20261201T180816Z-006d0d20-414b0390-hygiene__f-8__s0-7613b1"),
    ("A", "funnel_night_v1_screen", -7, 0, "20261201T181243Z-006d0d20-5baaf598-hygiene__f-7__s0-7613b1"),
    ("A", "funnel_night_v1_screen", -6, 0, "20261201T181729Z-006d0d20-fd0a0406-hygiene__f-6__s0-7613b1"),
    ("A", "funnel_night_v1_screen", -5, 0, "20261201T182155Z-006d0d20-b19716fd-hygiene__f-5__s0-7613b1"),
    ("A", "funnel_night_v1_screen", -4, 0, "20261201T182622Z-006d0d20-d99ca4ae-hygiene__f-4__s0-7613b1"),
    ("A", "funnel_night_v1_screen", -3, 0, "20261201T183050Z-006d0d20-d7b8fbeb-hygiene__f-3__s0-7613b1"),
    ("A", "funnel_night_v1_screen", -2, 0, "20261201T183518Z-006d0d20-5c44e35f-hygiene__f-2__s0-7613b1"),
    ("B", "funnel_night_v1_confirm", -10, 0, "20261201T200823Z-006d0d20-3884bc80-hygiene__f-10__s0-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -10, 1, "20261201T201516Z-006d0d20-7ea10afb-hygiene__f-10__s1-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -10, 2, "20261201T202318Z-006d0d20-6d01c55e-hygiene__f-10__s2-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -9, 0, "20261201T203028Z-006d0d20-92b3b2fd-hygiene__f-9__s0-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -9, 1, "20261201T203647Z-006d0d20-9d5c4c5a-hygiene__f-9__s1-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -9, 2, "20261201T204206Z-006d0d20-97ddf2e5-hygiene__f-9__s2-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -8, 0, "20261201T204941Z-006d0d20-7fe61ec0-hygiene__f-8__s0-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -8, 1, "20261201T205726Z-006d0d20-854bd776-hygiene__f-8__s1-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -8, 2, "20261201T210234Z-006d0d20-1e78a0fd-hygiene__f-8__s2-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -7, 0, "20261201T210853Z-006d0d20-879413db-hygiene__f-7__s0-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -7, 1, "20261201T211356Z-006d0d20-f4449142-hygiene__f-7__s1-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -7, 2, "20261201T212031Z-006d0d20-15cf82d8-hygiene__f-7__s2-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -6, 0, "20261201T212736Z-006d0d20-1ec626e3-hygiene__f-6__s0-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -6, 1, "20261201T213237Z-006d0d20-9c3fbf4e-hygiene__f-6__s1-ea9dd3"),
    ("B", "funnel_night_v1_confirm", -6, 2, "20261201T213909Z-006d0d20-28d400d3-hygiene__f-6__s2-ea9dd3"),
]


def block_key(c) -> str:
    """One OOS block per (set, fold): 'A-10' .. 'B-6' (14 blocks)."""
    return f"{c[0]}{c[2]}"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ HAR: acc_recheck_v1 analyze_binance.py verbatim
def roll_mean(x, k):
    """analyze_binance.py lines 39-43."""
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[k - 1:] = (cs[k:] - cs[:-k]) / k
    return out


class Market:
    """The Binance bars and HAR's features (analyze_binance.py lines 31-36, 60-61, 76-83)."""

    def __init__(self):
        df = pd.read_csv(CSV)
        self.C = df["close"].to_numpy(float)
        self.TS = pd.to_datetime(df["timestamp"])
        lc_ = np.log(self.C)
        r1 = np.concatenate([[0.0], np.diff(lc_)])
        r2 = r1 ** 2
        rv = {k: roll_mean(r2, k) for k in (15, 60, 240, 1440)}
        self.HARF = np.stack([np.log(rv[k] + 1e-12) for k in (15, 60, 240, 1440)], 1)
        self.HOUR = self.TS.dt.hour.to_numpy()

    def har_design(self, a):
        hd = np.zeros((len(a), 24))
        hd[np.arange(len(a)), self.HOUR[a]] = 1.0
        return np.concatenate([self.HARF[a], hd], 1)

    def har_fit(self, train_block, step):
        """Least squares of log(y^2 + 1) on the training-block anchors, Duan smearing (baselines_setB.py
        har_sigma; analyze_binance.py lines 227-233). Returns (coef, smear)."""
        a_t = train_block["start"] + W + np.arange(train_block["n"])
        X_t = self.har_design(a_t)
        y_t = self.C[a_t + step] - self.C[a_t]
        ok = np.all(np.isfinite(X_t), 1)
        ly = np.log(y_t ** 2 + 1.0)
        coef, *_ = np.linalg.lstsq(X_t[ok], ly[ok], rcond=None)
        smear = float(np.mean(np.exp(ly[ok] - X_t[ok] @ coef)))
        return coef, smear

    def har_sigma(self, anchors, coef, smear):
        """HAR sigma in $ at the anchors."""
        return np.sqrt(np.exp(np.nan_to_num(self.har_design(np.asarray(anchors, int))) @ coef) * smear)


# ------------------------------------------------------------------ one cell
@dataclass
class Cell:
    set: str
    scenario: str
    fold: int
    seed: int
    run_id: str
    path: Path
    meta: dict
    scores: dict
    frame: object          # OOS PredictionFrame
    cal_frame: object
    bars: object           # OOS Bars
    a_oos: np.ndarray      # anchor bars (CSV rows)
    a_cal: np.ndarray
    signals: BlockSignals  # var_scale, cal and OOS SignalFrames as the scorer builds them
    har_oos: np.ndarray    # [N, 3] HAR sigma in $ per horizon
    har_cal: np.ndarray

    @property
    def block(self) -> str:
        return f"{self.set}{self.fold}"

    def har_signals(self):
        """(cal, oos) SignalFrames whose sigma is HAR's (everything else unchanged): VT-HAR reads only sigma."""
        cal = replace(self.signals.cal, sigma=self.har_cal, sigma_ret=None, mu_gauss=None)
        oos = replace(self.signals.oos, sigma=self.har_oos, sigma_ret=None, mu_gauss=None)
        return cal, oos


def load_cell(c, market: Market) -> Cell:
    set_, scen, fold, seed, run_id = c
    d = MAIN / "runs/scenarios" / scen / run_id
    meta = json.load(open(d / "meta.json", encoding="utf-8"))
    res = json.load(open(d / "result.json", encoding="utf-8"))
    f, bars, xo = load_block(d / "predictions_oos.npz")
    fc, _, xc = load_block(d / "predictions_cal.npz")
    a_o = np.asarray(xo["anchor_bar"], int)
    a_c = np.asarray(xc["anchor_bar"], int)
    steps = [int(x) for x in f.horizon_steps]
    har_o, har_c = [], []
    for s in steps:
        coef, smear = market.har_fit(meta["blocks"]["train"], s)
        har_o.append(market.har_sigma(a_o, coef, smear))
        har_c.append(market.har_sigma(a_c, coef, smear))
    return Cell(set_, scen, fold, seed, run_id, d, meta, res["scores"], f, fc, bars, a_o, a_c,
                BlockSignals.build(fc, f), np.stack(har_o, 1), np.stack(har_c, 1))


# ------------------------------------------------------------------ arms
@dataclass
class ConstTarget(ExposureStrategy):
    """Buy-and-hold at a constant exposure, through the exposure engine (same warmup, cadence and band as VT)."""

    level: float = 1.0
    decide_every: int = DECIDE_EVERY
    band: float = 0.10

    def warmup(self) -> int:
        return EWMA_WARMUP

    def target(self, s, t, current):
        return float(self.level)


@dataclass
class SizedQuantile(QuantileSignalStrategy):
    """calibrated_quantile with the entry's size set at the decision bar (README "Part 2"): either a constant
    ``fixed_size`` or min(1, sigma_star / size_sigma[t]). Entries, exits and stops are unchanged."""

    size_sigma: Optional[np.ndarray] = None
    sigma_star: float = float("nan")
    fixed_size: Optional[float] = None

    def decide(self, s, t):
        o = super().decide(s, t)
        if o is None:
            return None
        if self.fixed_size is not None:
            o.size_frac = float(self.fixed_size)
        else:
            sh = float(self.size_sigma[t])
            ok = np.isfinite(sh) and sh > 0 and np.isfinite(self.sigma_star)
            o.size_frac = float(min(1.0, self.sigma_star / sh)) if ok else 1.0
        return o


def bt_config(fee_bps: float) -> BacktestConfig:
    return BacktestConfig(fee_bps=float(fee_bps), bar_minutes=1.0)


def cal_median(sigma_d: np.ndarray, close: np.ndarray) -> float:
    """The median of sigma_hat = sigma / close over the finite bars (variance_strategies._cal_quantile at 0.5)."""
    x = np.asarray(sigma_d, float) / np.asarray(close, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, 0.5))


def vt_pair(cal_sig, oos_sig, bars, source: str, band: float, fee_bps: float):
    """VT-X and its matched buy-and-hold BHm-X (README "Part 1"). ``source`` is the SignalFrame sigma source
    ('model' on the network's or HAR's frame, 'ewma' for the twin). Returns (vt result, bhm result, w_bar)."""
    cfg = bt_config(fee_bps)
    vt = VolTargetStrategy.from_calibration(cal_sig, decide_every=DECIDE_EVERY, band=band, sigma_source=source,
                                            horizon=-1)
    r_vt = run_exposure_backtest(oos_sig, bars, vt, cfg)
    fills = [d["fill_bar"] for d in r_vt.decisions if d["reason"] != "EOW"]
    assert fills and fills[0] == FIRST_FILL, ("first VT fill", fills[:1])
    w_bar = float(np.mean(r_vt.position[FIRST_FILL:]))
    r_bh = run_exposure_backtest(oos_sig, bars, ConstTarget(level=w_bar, band=band), cfg)
    fills_bh = [d["fill_bar"] for d in r_bh.decisions if d["reason"] != "EOW"]
    assert fills_bh and fills_bh[0] == FIRST_FILL, ("first BH fill", fills_bh[:1])
    return r_vt, r_bh, w_bar, float(vt.sigma_star)


def bh1(oos_sig, bars, band: float, fee_bps: float):
    return run_exposure_backtest(oos_sig, bars, ConstTarget(level=1.0, band=band), bt_config(fee_bps))


def cq_default(cell: Cell, fee_bps: float):
    """CQ-1 exactly as experiments.scorer.fit_and_backtest builds it (without its baselines)."""
    strat = build_strategy("calibrated_quantile", {}, calibration=cell.signals.cal)
    cfg = build_backtest_config({"bar_minutes": 1.0}, cost_profile={**cell.meta["setup"]["cost_profile"],
                                                                     "fee_bps": float(fee_bps)})
    return run_backtest(cell.signals.oos, cell.bars, strat, cfg), strat, cfg


def cq_sized(cell: Cell, size_sigma_d: np.ndarray, sigma_star: float, fee_bps: float, fixed: Optional[float] = None):
    """CQ-X (size min(1, sigma*/sigma_hat)) or, with ``fixed``, CQm-X (a constant size)."""
    strat = SizedQuantile.from_calibration(cell.signals.cal, size_sigma=np.asarray(size_sigma_d) / cell.signals.oos.close,
                                           sigma_star=sigma_star, fixed_size=fixed)
    cfg = build_backtest_config({"bar_minutes": 1.0}, cost_profile={**cell.meta["setup"]["cost_profile"],
                                                                     "fee_bps": float(fee_bps)})
    return run_backtest(cell.signals.oos, cell.bars, strat, cfg), strat, cfg


def mean_entry_size(result) -> float:
    s = np.clip([float(d.get("size", 1.0)) for d in result.decisions], 0.0, 1.0)
    s = s[s > 0]
    return float(s.mean()) if len(s) else float("nan")


def bar_returns(result):
    """(net, gross) per-bar returns: equity[t + 1] / equity[t] - 1 for bar t."""
    e, g = np.asarray(result.equity, float), np.asarray(result.equity_gross, float)
    return e[1:] / e[:-1] - 1.0, g[1:] / g[:-1] - 1.0
