"""nt398_hour_holds_s1 shared code: the data cut at the last dev OOS anchor, the price features, the side rules and the
arms (CPU only; the stored cells are read only for their blocks, bars and CQ-1).

The pass rule and every definition are in README.md (committed alone first, 1f962e30). Run every script with
CUDA_VISIBLE_DEVICES=-1, PYTHONIOENCODING=utf-8 and PYTHONPATH=<this worktree>/src, from this folder.

Reuses NT-388's library (``nt388_lib``: price_features, fit_lr, GatedTimeExit, SizedBuyAndHold, trade_table) and,
through it, vol_sizing_s1's (``vs1_lib``: the cells, the CSV path and its sha256, CQ-1, bar_returns).
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Dict, Optional

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nt388_big_moves_s1"))
import nt388_lib as L388  # noqa: E402  (imports vs1_lib, which imports neural_trade first; nothing here uses the GPU)

from neural_trade.experiments.scorer import BlockSignals, load_block  # noqa: E402
from neural_trade.strategy.backtest import BacktestConfig, run_backtest, run_exposure_backtest  # noqa: E402
from neural_trade.strategy.strategies import ExposureStrategy, Strategies  # noqa: E402

V = L388.V
SCRATCH = Path(os.environ.get("NT398_SCRATCH", "D:/Разобрать/nt/nt398_scratch"))
PASS_RULE_COMMIT = "1f962e30"
W = V.W                                   # anchor = window start + 59
HOLDS = (60, 240)
HL = {60: "1h", 240: "4h"}
LOOK = {60: 240, 240: 1440}               # one trailing-return lookback per hold (README "Signals")
LOOKS_GRID = (60, 240, 1440)
Q_GATE, QS_GRID = 0.20, (0.50, 0.20, 0.05)
P_Z, PS_GRID = 0.80, (0.50, 0.80, 0.95)
COSTS = (0.0, 10.0)
EXPO_BAND = 0.5
DECIDED = ("MOM-1h", "MOMG-1h", "REV-1h", "MOM-4h")
SIDE_ARMS = ("MOM-1h", "MOMG-1h", "REV-1h", "MOM-4h", "MOMG-4h", "REV-4h")
CONTROL_OF = {f"{fam}-{h}": f"{ctl}-{h}" for fam, ctl in (("MOM", "LONG"), ("MOMG", "LONGG"), ("REV", "LONGZ"))
              for h in ("1h", "4h")}
CONTROLS = tuple(CONTROL_OF[a] for a in SIDE_ARMS)
CELLS0 = [c for c in V.CELLS if c[3] == 0]       # one cell per block: every arm reads prices only
BLOCKS = [f"{c[0]}{c[2]}" for c in CELLS0]       # A-10 .. A-2, B-10 .. B-6


def ctag(cost: float) -> str:
    return f"c{int(cost)}"


def qtag(q: float) -> str:
    return f"q{int(round(q * 100)):02d}"


def ptag(p: float) -> str:
    return f"p{int(round(p * 100)):02d}"


def cell_dir(c) -> Path:
    return V.MAIN / "runs/scenarios" / c[1] / c[4]


def cell_meta(c) -> dict:
    return json.load(open(cell_dir(c) / "meta.json", encoding="utf-8"))


def last_dev_anchor_row() -> int:
    """The CSV row of the last OOS anchor of the 14 blocks (A-2's, 2026-09-22 08:37): nothing after it is read."""
    return max(int(m["blocks"]["test"]["start"]) + W + int(m["blocks"]["test"]["n"]) - 1
               for m in (cell_meta(c) for c in CELLS0))


def lagged(x: np.ndarray, k: int) -> np.ndarray:
    return np.concatenate([np.full(k, np.nan), x[:-k]])


def features(C: np.ndarray, hour: np.ndarray, dow: np.ndarray) -> dict:
    """Every price feature of README "Signals" from closes, hours and weekdays; row i reads rows 0..i only
    (cumulative sums and backward differences). Keys: F (NT-388's price_features: RV_k, HARX, r1), r and z (dicts by
    lookback k in 15, 60, 240, 1440) and LINX (the linear side model's inputs)."""
    F = L388.price_features(C, hour, dow)
    RV = F["RV"]
    lc = np.log(C)
    r = {k: lc - lagged(lc, k) for k in (15, 60, 240, 1440)}
    with np.errstate(divide="ignore", invalid="ignore"):
        z = {k: r[k] / (np.sqrt(RV[1440]) * math.sqrt(k)) for k in (15, 60, 240, 1440)}
        # the linear side model's inputs (README "Reported, not decided"); +1e-14 as in NT-388's HAR inputs
        linx = np.column_stack([z[15], z[60], z[240], z[1440],
                                np.log((RV[60] + 1e-14) / (RV[1440] + 1e-14)), np.log(RV[1440] + 1e-14),
                                np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), (dow >= 5).astype(float)])
    return {"F": F, "r": r, "z": z, "LINX": linx}


class Market398:
    """The Binance bars up to the last dev OOS anchor (README "Data": the CSV is cut there before any feature is
    computed, so no lockbox row is ever parsed) and this screen's price features. Row i reads rows 0..i only."""

    def __init__(self, last_row: Optional[int] = None):
        self.last_row = int(last_dev_anchor_row() if last_row is None else last_row)
        df = pd.read_csv(V.CSV, usecols=["timestamp", "open", "close"], nrows=self.last_row + 1)
        assert len(df) == self.last_row + 1
        self.C = df["close"].to_numpy(float)
        self.O = df["open"].to_numpy(float)
        self.TS = pd.to_datetime(df["timestamp"])
        self.hour = self.TS.dt.hour.to_numpy()
        self.dow = self.TS.dt.dayofweek.to_numpy()
        fe = features(self.C, self.hour, self.dow)
        self.F, self.r, self.z, self.LINX = fe["F"], fe["r"], fe["z"], fe["LINX"]
        self.RV = self.F["RV"]

    def har_fit(self, train_block):
        """NT-388's HAR logistic: big20 on the training-block anchors (nt388_lib.Market388.har_fit)."""
        a_t = train_block["start"] + W + np.arange(train_block["n"])
        y = (np.abs(self.C[a_t + L388.STEP] / self.C[a_t] - 1.0) > L388.BIG).astype(int)
        return L388.fit_lr(self.F["HARX"][a_t], y), a_t

    def lin_fit(self, train_block, hold: int):
        """The linear side model: 1{c[a+H] > c[a]} on LINX at the training-block anchors whose label ends inside the
        block (a + H at most its last anchor)."""
        a_all = train_block["start"] + W + np.arange(train_block["n"])
        a_t = a_all[a_all + hold <= a_all[-1]]
        y = (self.C[a_t + hold] > self.C[a_t]).astype(int)
        return L388.fit_lr(self.LINX[a_t], y), a_t


# ------------------------------------------------------------------ one block
@dataclass
class Block:
    key: str
    set: str
    fold: int
    seed: int
    run_id: str
    meta: dict
    scores: dict
    frame: object
    bars: object
    a_oos: np.ndarray
    a_cal: np.ndarray
    signals: BlockSignals          # CQ-1 reads it (vs1_lib.cq_default); the arms pass it to the engine unread


def load_cell0(c) -> Block:
    d = cell_dir(c)
    meta = json.load(open(d / "meta.json", encoding="utf-8"))
    res = json.load(open(d / "result.json", encoding="utf-8"))
    f, bars, xo = load_block(d / "predictions_oos.npz")
    fc, _, xc = load_block(d / "predictions_cal.npz")
    return Block(f"{c[0]}{c[2]}", c[0], c[2], c[3], c[4], meta, res["scores"], f, bars,
                 np.asarray(xo["anchor_bar"], int), np.asarray(xc["anchor_bar"], int), BlockSignals.build(fc, f))


@dataclass
class BlockSignals398:
    block: Block
    har: object
    a_train: np.ndarray
    har_oos: np.ndarray
    har_cal: np.ndarray
    tau: Dict[float, float]                 # q -> the HAR score's cal (1 - q) quantile
    zthr: Dict[tuple, float]                # (H, p) -> the cal p quantile of |z_L(H)|
    lin: Dict[int, object]                  # H -> fitted decision function
    lin_median: Dict[int, float]
    arms: Dict[str, dict]                   # name -> {"kind", "H", "gate", "side", "family", "setting"}
    rates: Dict[str, float]                 # realised OOS share of bars under G and Z


def sgn(x: np.ndarray) -> np.ndarray:
    return np.sign(np.nan_to_num(np.asarray(x, float))).astype(int)


def block_signals(c, m: Market398) -> BlockSignals398:
    bk = load_cell0(c)
    b = bk.meta["blocks"]
    a_o, a_c = bk.a_oos, bk.a_cal
    assert a_o[-1] <= m.last_row
    n = len(a_o)
    har, a_train = m.har_fit(b["train"])
    har_o, har_c = har(m.F["HARX"][a_o]), har(m.F["HARX"][a_c])
    tau = {q: float(np.quantile(har_c[np.isfinite(har_c)], 1.0 - q)) for q in QS_GRID}
    gate = {q: np.isfinite(har_o) & (har_o >= tau[q]) for q in QS_GRID}
    ones = np.ones(n, bool)
    long_side = np.ones(n, int)
    arms, zthr, lin, lin_med, rates = {}, {}, {}, {}, {}
    for H in HOLDS:
        h = HL[H]
        L = LOOK[H]
        side_mom = {k: sgn(m.r[k][a_o]) for k in LOOKS_GRID}
        z_o, z_c = m.z[L][a_o], m.z[L][a_c]
        zc = np.abs(z_c[np.isfinite(z_c)])
        filt = {}
        for p in PS_GRID:
            zthr[(H, p)] = float(np.quantile(zc, p))
            filt[p] = np.isfinite(z_o) & (np.abs(z_o) >= zthr[(H, p)])
        # MOM: the lookback grid (the primary lookback is the decided / primary arm)
        for k in LOOKS_GRID:
            nm = f"MOM-{h}" if k == L else f"MOM-L{k}-{h}"
            arms[nm] = {"kind": "discrete", "H": H, "gate": ones, "side": side_mom[k], "family": "MOM",
                        "setting": f"L{k}"}
        # MOMG and REV: the level grids (the primary levels are the arms)
        for q in QS_GRID:
            nm = f"MOMG-{h}" if q == Q_GATE else f"MOMG-{qtag(q)}-{h}"
            arms[nm] = {"kind": "discrete", "H": H, "gate": gate[q], "side": side_mom[L], "family": "MOMG",
                        "setting": qtag(q)}
        for p in PS_GRID:
            nm = f"REV-{h}" if p == P_Z else f"REV-{ptag(p)}-{h}"
            arms[nm] = {"kind": "discrete", "H": H, "gate": filt[p], "side": -side_mom[L], "family": "REV",
                        "setting": ptag(p)}
        # the always-long controls: the same gate or filter, side always long
        arms[f"LONG-{h}"] = {"kind": "discrete", "H": H, "gate": ones, "side": long_side, "family": "LONG",
                             "setting": "all"}
        arms[f"LONGG-{h}"] = {"kind": "discrete", "H": H, "gate": gate[Q_GATE], "side": long_side, "family": "LONGG",
                              "setting": qtag(Q_GATE)}
        arms[f"LONGZ-{h}"] = {"kind": "discrete", "H": H, "gate": filt[P_Z], "side": long_side, "family": "LONGZ",
                              "setting": ptag(P_Z)}
        # the linear side model (median split on the cal block)
        fn, _ = m.lin_fit(b["train"], H)
        s_o, s_c = fn(m.LINX[a_o]), fn(m.LINX[a_c])
        med = float(np.median(s_c))
        lin[H], lin_med[H] = fn, med
        arms[f"LIN-{h}"] = {"kind": "discrete", "H": H, "gate": ones,
                            "side": np.where(s_o > med, 1, np.where(s_o < med, -1, 0)).astype(int),
                            "family": "LIN", "setting": "median"}
        # the exposure forms of the three primary side rules
        for fam in ("MOM", "MOMG", "REV"):
            base = arms[f"{fam}-{h}"]
            arms[f"{fam}-X-{h}"] = {"kind": "exposure", "H": H, "gate": base["gate"], "side": base["side"],
                                    "family": f"{fam}-X", "setting": "held"}
        rates[f"Z|{h}"] = float(filt[P_Z].mean())
    rates["G"] = float(gate[Q_GATE].mean())
    return BlockSignals398(bk, har, a_train, har_o, har_c, tau, zthr, lin, lin_med, arms, rates)


# ------------------------------------------------------------------ engine
@dataclass
class SideExposure(ExposureStrategy):
    """The exposure form (README "Reported, not decided"): at every bar t with t % H == 0 the target is the arm's
    side when its entry condition holds at t, else 0; band 0.5, so a change of target trades and drift does not."""

    name: ClassVar[str] = "nt398_side_exposure"
    gate: Optional[np.ndarray] = None
    side: Optional[np.ndarray] = None
    decide_every: int = 60
    band: float = EXPO_BAND

    def target(self, s, t, current):
        return float(self.side[t]) if self.gate[t] else 0.0


def bt_config(fee_bps: float) -> BacktestConfig:
    return BacktestConfig(fee_bps=float(fee_bps), bar_minutes=1.0)


def run_arm(bs: BlockSignals398, name: str, fee_bps: float):
    spec = bs.arms[name]
    bk = bs.block
    if spec["kind"] == "exposure":
        strat = SideExposure(gate=spec["gate"], side=spec["side"], decide_every=spec["H"], band=EXPO_BAND)
        return run_exposure_backtest(bk.signals.oos, bk.bars, strat, bt_config(fee_bps))
    strat = L388.GatedTimeExit(gate=spec["gate"], side=spec["side"], hold=spec["H"])
    return run_backtest(bk.signals.oos, bk.bars, strat, bt_config(fee_bps))


def run_bhf(bs: BlockSignals398, size: float, fee_bps: float):
    return run_backtest(bs.block.signals.oos, bs.block.bars, L388.SizedBuyAndHold(size=size), bt_config(fee_bps))


def run_bh1(bs: BlockSignals398, fee_bps: float):
    return run_backtest(bs.block.signals.oos, bs.block.bars, Strategies.build("buy_and_hold"), bt_config(fee_bps))


trade_table = L388.trade_table          # [k, 6]: entry bar, exit bar, side, e, R (= e x side), EOW flag


def net_returns(result) -> np.ndarray:
    return V.bar_returns(result)[0]


def exposure(result) -> float:
    return float(np.mean(np.abs(np.asarray(result.position, float))))
