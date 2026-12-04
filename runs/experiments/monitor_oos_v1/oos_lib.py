"""monitor_oos_v1 (NT-370): helpers shared by calibrate_v4.py and oos_eval.py (SPEC.md in this folder).

CPU only. Every detector value comes from the monitor's own code (``neural_trade.training.monitor.MonitorCore``) and
``scripts/calibrate_monitor.py``'s functions, as the live callback and the earlier calibrations used them.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent            # runs/experiments/monitor_oos_v1
WT = HERE.parents[2]                              # the worktree root
sys.path.insert(0, str(WT / "scripts"))

import neural_trade  # noqa: E402,F401  (CUDA DLL path before TensorFlow)
import calibrate_monitor as cm  # noqa: E402
from neural_trade.training.monitor import (  # noqa: E402
    ALL_DETECTORS, EPOCH_DETECTORS, STEP_DETECTORS, HardAlarmError, MonitorCore, Thresholds)

MAIN_RUNS = Path("D:/Разобрать/nt/neural_trade/runs")
ALPHA = 0.05
ALPHA_HARD = 0.01
HARD = ("loss_growth", "divergence")
RANK = ("gap_growth", "val_far_below_baseline")
#: the first FOLD_STARTS entry of each stored grid (SPEC appendix A) and of the held-out grids (appendix B)
GRIDS = {"2025-10-17T09:15:00": "B", "2025-10-27T16:46:00": "A", "2025-11-07T00:17:00": "B'",
         "2025-10-22T13:01:00": "H1", "2025-11-01T20:32:00": "H2"}
CELL_RX = re.compile(r"__f(-?\d+)__s(\d+)")
#: SPEC appendix A: v4's calibration cells (relative to the main checkout's runs/)
CALIBRATION = [f"scenarios/monitor_v2_noprobe/{c}" for c in (
    "20261203T153645Z-31e4106a-f4bc6c8b-noprobe__f-10__s0-97af37",
    "20261203T154130Z-31e4106a-bfba2ee2-noprobe__f-10__s1-97af37",
    "20261203T154649Z-31e4106a-8484763a-noprobe__f-6__s0-97af37",
    "20261203T155105Z-31e4106a-dd291e17-noprobe__f-6__s1-97af37",
    "20261203T155530Z-31e4106a-0a39d67e-noprobe__f-2__s0-97af37",
    "20261203T155948Z-31e4106a-f2645811-noprobe__f-2__s1-97af37",
    "20261203T160407Z-31e4106a-5250c572-noprobe__f-8__s0-97af37",
    "20261203T160824Z-31e4106a-400017b4-noprobe__f-8__s1-97af37",
    "20261203T161318Z-31e4106a-7a34af50-noprobe__f-4__s0-97af37",
    "20261203T161726Z-31e4106a-ae7dfa82-noprobe__f-4__s1-97af37",
    "20261203T162216Z-31e4106a-558990a2-noprobe__f-9__s0-97af37",
    "20261203T162707Z-31e4106a-c061878f-noprobe__f-9__s1-97af37",
    "20261203T163218Z-31e4106a-840c6dc1-noprobe__f-5__s0-97af37",
    "20261203T163618Z-31e4106a-9ba20c65-noprobe__f-5__s1-97af37",
    "20261203T164148Z-31e4106a-4bcf8a8a-noprobe__f-3__s0-97af37",
    "20261203T164749Z-31e4106a-35208446-noprobe__f-3__s1-97af37",
    "20261203T165245Z-31e4106a-44385b2a-noprobe__f-7__s0-97af37",
    "20261203T165754Z-31e4106a-13c074ce-noprobe__f-7__s1-97af37")] + \
    [f"scenarios/funnel_night_v1_screen/{c}" for c in (
        "20261201T175919Z-006d0d20-6c1f435d-hygiene__f-10__s0-7613b1",
        "20261201T180348Z-006d0d20-243bd07e-hygiene__f-9__s0-7613b1",
        "20261201T180816Z-006d0d20-414b0390-hygiene__f-8__s0-7613b1",
        "20261201T181243Z-006d0d20-5baaf598-hygiene__f-7__s0-7613b1",
        "20261201T181729Z-006d0d20-fd0a0406-hygiene__f-6__s0-7613b1",
        "20261201T182155Z-006d0d20-b19716fd-hygiene__f-5__s0-7613b1",
        "20261201T182622Z-006d0d20-d99ca4ae-hygiene__f-4__s0-7613b1",
        "20261201T183050Z-006d0d20-d7b8fbeb-hygiene__f-3__s0-7613b1",
        "20261201T183518Z-006d0d20-5c44e35f-hygiene__f-2__s0-7613b1")] + \
    [f"scenarios/funnel_night_v1_confirm/{c}" for c in (
        "20261201T200823Z-006d0d20-3884bc80-hygiene__f-10__s0-ea9dd3",
        "20261201T201516Z-006d0d20-7ea10afb-hygiene__f-10__s1-ea9dd3",
        "20261201T202318Z-006d0d20-6d01c55e-hygiene__f-10__s2-ea9dd3",
        "20261201T203028Z-006d0d20-92b3b2fd-hygiene__f-9__s0-ea9dd3",
        "20261201T203647Z-006d0d20-9d5c4c5a-hygiene__f-9__s1-ea9dd3",
        "20261201T204206Z-006d0d20-97ddf2e5-hygiene__f-9__s2-ea9dd3",
        "20261201T204941Z-006d0d20-7fe61ec0-hygiene__f-8__s0-ea9dd3",
        "20261201T205726Z-006d0d20-854bd776-hygiene__f-8__s1-ea9dd3",
        "20261201T210234Z-006d0d20-1e78a0fd-hygiene__f-8__s2-ea9dd3",
        "20261201T210853Z-006d0d20-879413db-hygiene__f-7__s0-ea9dd3",
        "20261201T211356Z-006d0d20-f4449142-hygiene__f-7__s1-ea9dd3",
        "20261201T212031Z-006d0d20-15cf82d8-hygiene__f-7__s2-ea9dd3",
        "20261201T212736Z-006d0d20-1ec626e3-hygiene__f-6__s0-ea9dd3",
        "20261201T213237Z-006d0d20-9c3fbf4e-hygiene__f-6__s1-ea9dd3",
        "20261201T213909Z-006d0d20-28d400d3-hygiene__f-6__s2-ea9dd3")]
#: SPEC "The held-out cells": the six scenarios, in this worktree's store
HELD_OUT_SCENARIOS = ("monitor_oos_v1_bt_h1", "monitor_oos_v1_bt_h2", "monitor_oos_v1_ref_s11",
                      "monitor_oos_v1_ref_s12", "monitor_oos_v1_ref_s13", "monitor_oos_v1_ref_s14")
BUNDLE = {"DIRECTION_SKIP_INIT": "logistic", "DIRECTION_SKIP_STANDARDIZE": True, "DIRECTION_DEEP_ZERO_INIT": True,
          "VARIANCE_CONTEXT": True, "TRUNK_INPUT_NORM": "standardize", "LAMBDA_EXTENDED_TREND": 0.0}


def jsonl(path: Path) -> List[Dict[str, Any]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fold_seed(cell: Path) -> Tuple[int, int]:
    m = CELL_RX.search(cell.name)
    if not m:
        raise SystemExit(f"no fold and seed in the cell name {cell.name}")
    return int(m.group(1)), int(m.group(2))


def window_of(cell: Path) -> Dict[str, Any]:
    """The cell's fold window: (grid, fold) on the Binance timed layout (period p = fold + 10); ('tscv', fold) on the
    reference layout (its folds share one file)."""
    cfg = cm.stored_config(cell)
    fold = int(cfg.FOLD_INDEX)
    starts = getattr(cfg, "FOLD_STARTS", None)
    if starts:
        grid = GRIDS.get(str(starts[0]))
        if grid is None:
            raise SystemExit(f"{cell.name}: unknown fold-start grid {starts[0]}")
        return {"window": f"{grid}:{fold}", "grid": grid, "fold": fold, "period": fold + 10,
                "start": str(starts[fold])}
    return {"window": f"tscv:{fold}", "grid": "tscv", "fold": fold, "period": None, "start": None}


def network_is_bundle(cell: Path) -> bool:
    cfg = cm.stored_config(cell)
    return cfg is not None and all(getattr(cfg, k, None) == v for k, v in BUNDLE.items())


def merged_rows(cell: Path) -> List[Dict[str, Any]]:
    """The row the live monitor built at each epoch end: metrics.jsonl's row plus that epoch's probe.jsonl statistics."""
    rows = cm.read_rows(cell / "metrics.jsonl")
    probe = {int(p["epoch"]): dict(p.get("stats") or {}) for p in jsonl(cell / "probe.jsonl")}
    out = []
    for r in rows:
        rr = dict(r)
        rr.update(probe.get(int(r.get("epoch", -1)), {}))
        out.append(rr)
    return out


def replay(cell: Path, th: Thresholds, *, mode: str = "soft") -> MonitorCore:
    """Replay a cell through MonitorCore as the live callback fed it (SPEC "Analysis" 2): each epoch's steps.jsonl
    windows, then the epoch row (metrics.jsonl merged with probe.jsonl), in the layout the run's stored config is on
    for ``th``. Soft mode records every alarm and never stops; "on" mode ends at a hard alarm, as a live run would."""
    core = MonitorCore(th, cm.run_context(cell, thresholds=th), mode=mode)
    by_epoch: Dict[int, List[Dict[str, Any]]] = {}
    for s in jsonl(cell / "steps.jsonl"):
        by_epoch.setdefault(int(s["epoch"]), []).append(s)
    batches = 0
    try:
        for r in merged_rows(cell):
            for s in by_epoch.get(int(r.get("epoch", -1)), []):
                if s.get("loss") is not None:
                    core.observe_window_loss(int(s["step"]), float(s["loss"]))
            batches += int(r.get("n_steps") or 0)
            core.step = batches              # the live callback sets the batch count before each epoch's detectors
            core.observe_epoch(r)
    except HardAlarmError:
        pass
    return core


def evaluated(core: MonitorCore, name: str) -> bool:
    return bool(core.values.get(name)) or bool(core.step_values.get(name)) or name in core.fired


def worst(core: MonitorCore, name: str) -> Optional[float]:
    """The run statistic: the worst value the detector computed (epoch values, or step ratios for a step detector)."""
    from neural_trade.training.monitor import ALL_DETECTORS as AD
    v = core.step_values.get(name) if name in STEP_DETECTORS else core.values.get(name)
    if not v:
        return None
    return float(max(v)) if AD[name].op == "gt" else float(min(v))


def clopper_pearson(k: int, n: int, a: float = 0.05) -> Tuple[Optional[float], Optional[float]]:
    from scipy.stats import beta
    if n == 0:
        return None, None
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def binom_p(y: int, m: int, alpha: float) -> float:
    """P(Binomial(m, alpha) >= y): the one-sided test of 'rate <= alpha' (SPEC "Analysis" 4)."""
    from scipy.stats import binom
    return 1.0 if y <= 0 else float(binom.sf(y - 1, m, alpha))


def betabin_tail(y: int, m: int, a: float, b: float) -> float:
    from scipy.stats import betabinom
    return 1.0 if y <= 0 else float(betabinom.sf(y - 1, m, a, b))


def rw_threshold(window_values: Dict[str, float], op: str, structural: Optional[float], alpha: float = ALPHA):
    """SPEC rule R_W: with W windows (each holding its most extreme run statistic), k = floor(alpha (W + 1)) - 1; the
    threshold is the (k + 1)-th most extreme window value, then the stricter of it and the structural bound, rounded
    outward. Returns a record; k < 0 means no rank threshold reaches alpha (the most extreme window is reported)."""
    vals = sorted(window_values.values(), reverse=(op == "gt"))
    w = len(vals)
    k = math.floor(alpha * (w + 1)) - 1
    order = vals[max(k, 0)] if vals else None
    thr = order
    if structural is not None and order is not None:
        thr = max(order, structural) if op == "gt" else min(order, structural)
    return {"W": w, "k": k, "order_statistic": order, "structural": structural,
            "binds": None if order is None else ("structural bound" if thr == structural and thr != order
                                                 else "order statistic"),
            "threshold": None if thr is None else cm.round_outward(thr, op),
            "expected_rate_at_most": (max(k, 0) + 1) / (w + 1) if w else None, "reaches_alpha": k >= 0}


def beta_range(k: int, w: int, lo: float = 0.05, hi: float = 0.95) -> Tuple[float, float]:
    from scipy.stats import beta
    k = max(k, 0)
    return float(beta.ppf(lo, k + 1, w - k)), float(beta.ppf(hi, k + 1, w - k))


def anova_icc(groups: Dict[str, List[float]]) -> Dict[str, Any]:
    """One-way random-effects ANOVA (method of moments, unbalanced): the share of variance between groups."""
    ys = [y for g in groups.values() for y in g]
    n, g = len(ys), len(groups)
    if g < 2 or n <= g:
        return {"n": n, "groups": g, "icc": None}
    grand = sum(ys) / n
    ssb = sum(len(v) * (sum(v) / len(v) - grand) ** 2 for v in groups.values())
    ssw = sum((y - sum(v) / len(v)) ** 2 for v in groups.values() for y in v)
    msb, msw = ssb / (g - 1), ssw / (n - g)
    n0 = (n - sum(len(v) ** 2 for v in groups.values()) / n) / (g - 1)
    sb2 = max(0.0, (msb - msw) / n0)
    return {"n": n, "groups": g, "msb": msb, "msw": msw, "n0": n0, "sigma2_between": sb2, "sigma2_within": msw,
            "icc": sb2 / (sb2 + msw) if (sb2 + msw) > 0 else None}


def lognormal_bound(values: List[float], q: float = 0.95) -> Optional[float]:
    """Information only (SPEC): the one-sided q prediction bound of a new value from a log-normal fit (iid assumed)."""
    from scipy.stats import t
    xs = [math.log(v) for v in values if v and v > 0]
    n = len(xs)
    if n < 3:
        return None
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    return float(math.exp(mu + t.ppf(q, n - 1) * sd * math.sqrt(1 + 1 / n)))
