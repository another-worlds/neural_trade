"""monitor_v5 (NT-356): helpers shared by calibrate_v5.py and oos_eval.py (SPEC.md in this folder). CPU only.

Every detector value comes from the monitor's own code (``neural_trade.training.monitor.MonitorCore``) and
``scripts/calibrate_monitor.py``'s functions, as the live callback and the earlier calibrations use them. The replay is
NT-370's (``runs/experiments/monitor_oos_v1/oos_lib.py``): each epoch's ``steps.jsonl`` windows, then the epoch row
(``metrics.jsonl`` merged with that epoch's ``probe.jsonl`` statistics), in the layout the run's stored config is on.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent            # runs/experiments/monitor_v5
WT = HERE.parents[2]                              # the worktree root
sys.path.insert(0, str(WT / "scripts"))

import neural_trade  # noqa: E402,F401  (CUDA DLL path before TensorFlow)
import calibrate_monitor as cm  # noqa: E402
from neural_trade.training.monitor import (  # noqa: E402
    EPOCH_DETECTORS, STEP_DETECTORS, HardAlarmError, MonitorCore, Thresholds, load_thresholds)

STORE = WT / "runs" / "scenarios"
MAIN_RUNS = Path("D:/Разобрать/nt/neural_trade/runs")
TSV = HERE / "cells_wall.tsv"
ALPHA = 0.05
ALPHA_HARD = 0.01
HARD = ("loss_growth", "divergence")
GRAD = ("grad_share_low", "grad_share_high")
#: SPEC "Structural bounds": the stricter of the rank statistic and these (lt: the smaller; gt: the larger)
BOUND = {"grad_share_low": 0.01, "grad_share_high": 0.5}
CORE = ("point", "dir", "crps", "nll")
TERMS = ("point", "trend", "dir", "dir_align", "nll", "crps", "soft_ece", "vol", "inter_reg", "t_perp", "casimir", "hd",
         "ife", "vac_overflow", "vac", "pnl", "coherence")
GROUPS = ("trunk", "head", "indicator")
LAYOUT = "binance_timed"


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


def tsv_rows() -> List[Dict[str, str]]:
    with open(TSV, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def cells_of(phase: str) -> Dict[str, Dict[str, Any]]:
    """{item id: record} for the phase's items whose latest launch is done; record: the TSV row and the cell path."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in tsv_rows():
        if r["phase"] != phase:
            continue
        if r["status"] == "done":
            out[r["item"]] = {"row": r, "cell": STORE / r["scenario"] / r["cell_dir"]}
    return out


def launches_of(phase: str) -> List[Dict[str, str]]:
    return [r for r in tsv_rows() if r["phase"] == phase]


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
            core.step = batches
            core.observe_epoch(r)
    except HardAlarmError:
        pass
    return core


def epoch_values(cell: Path, th: Thresholds, name: str) -> List[Tuple[int, float]]:
    """(epoch, value) at every epoch where the epoch detector ``name`` was evaluated, in order."""
    from neural_trade.training.monitor import EPOCH_DETECTORS as ED
    core = MonitorCore(th, cm.run_context(cell, thresholds=th), mode="soft")
    spec = th.spec(name, layout=core.layout)
    out = []
    hist: List[Dict[str, Any]] = []
    for r in merged_rows(cell):
        hist.append(r)
        res = ED[name].fn(hist, spec.get("params") or {}, core.ctx)
        if res is None or isinstance(res, str):
            continue
        v = res[0]
        if v is not None and math.isfinite(v):
            out.append((int(r.get("epoch", len(hist) - 1)), float(v)))
    return out


def evaluated(core: MonitorCore, name: str) -> bool:
    return bool(core.values.get(name)) or bool(core.step_values.get(name)) or name in core.fired


def worst(core: MonitorCore, name: str) -> Optional[float]:
    from neural_trade.training.monitor import ALL_DETECTORS as AD
    v = core.step_values.get(name) if name in STEP_DETECTORS else core.values.get(name)
    if not v:
        return None
    return float(max(v)) if AD[name].op == "gt" else float(min(v))


def op_of(name: str) -> str:
    from neural_trade.training.monitor import ALL_DETECTORS as AD
    return AD[name].op


def health(cell: Path, *, probe: bool = True, protocol_epochs: int = 14) -> Tuple[bool, List[str]]:
    """SPEC "Healthy": (healthy, reasons it is not)."""
    why: List[str] = []
    res = json.loads((cell / "result.json").read_text(encoding="utf-8")) if (cell / "result.json").exists() else {}
    if res.get("status") != "done":
        why.append(f"result.json status {res.get('status')}")
    rows = cm.read_rows(cell / "metrics.jsonl") if (cell / "metrics.jsonl").exists() else []
    if not cm.is_healthy(rows):
        why.append("calibrate_monitor.is_healthy is False")
    st = json.loads((cell / "status.json").read_text(encoding="utf-8")) if (cell / "status.json").exists() else {}
    ep = int(st.get("epochs_completed") or 0)
    src = str(st.get("weights_source") or "")
    if not (ep >= protocol_epochs or "EarlyStopping" in src or "stopped at epoch" in src):
        why.append(f"not trained to its protocol's end: {ep} epochs, weights_source {src!r}")
    mon = json.loads((cell / "monitor.json").read_text(encoding="utf-8")) if (cell / "monitor.json").exists() else {}
    if mon.get("thresholds") != "v2" or mon.get("mode") != "soft":
        why.append(f"monitor.json thresholds {mon.get('thresholds')} mode {mon.get('mode')}")
    for f in ("steps.jsonl", "probe.jsonl"):
        if not (cell / f).exists():
            why.append(f"no {f}")
        elif any(r.get("nonfinite") for r in jsonl(cell / f)):
            why.append(f"{f} records a non-finite value")
    if probe:
        if not rows or not any(k.startswith("probe_grad_share_") and k.endswith("_trunk") for k in rows[0]):
            why.append("no probe_grad_share_*_trunk in metrics.jsonl")
    return not why, why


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


def beta_range(k: int, w: int, lo: float = 0.05, hi: float = 0.95) -> Tuple[float, float]:
    from scipy.stats import beta
    k = max(k, 0)
    return float(beta.ppf(lo, k + 1, w - k)), float(beta.ppf(hi, k + 1, w - k))


def rw_rule(window_values: Dict[str, float], name: str) -> Dict[str, Any]:
    """SPEC "The rule": R_W with the structural bound, rounded outward."""
    op = op_of(name)
    vals = sorted(window_values.values(), reverse=(op == "gt"))
    w = len(vals)
    k = math.floor(ALPHA * (w + 1)) - 1
    order = vals[max(k, 0)] if vals else None
    bound = BOUND[name]
    thr = None if order is None else (max(order, bound) if op == "gt" else min(order, bound))
    lo, hi = beta_range(k, w) if w else (None, None)
    return {"detector": name, "op": op, "W": w, "k": k, "reaches_alpha": k >= 0, "order_statistic": order,
            "structural_bound": bound,
            "binds": None if thr is None else ("structural bound" if thr == bound and thr != order else "order statistic"),
            "threshold_unrounded": thr, "threshold": None if thr is None else cm.round_outward(thr, op),
            "stated_budget": (max(k, 0) + 1) / (w + 1) if w else None, "beta_5_95": [lo, hi],
            "most_extreme_window": None if not vals else [kk for kk, v in window_values.items() if v == vals[0]]}


def weights_sha(path: Path) -> str:
    """sha256 over the sorted datasets of a weights.h5 (the array bytes; NT-312's method), first 16 hex."""
    import h5py
    import numpy as np
    h = hashlib.sha256()
    names: List[str] = []
    with h5py.File(path, "r") as f:
        f.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
        for n in sorted(names):
            h.update(n.encode("utf-8"))
            h.update(np.ascontiguousarray(f[n][()]).tobytes())
    return h.hexdigest()[:16]


__all__ = ["ALPHA", "ALPHA_HARD", "BOUND", "CORE", "EPOCH_DETECTORS", "GRAD", "GROUPS", "HARD", "HERE", "LAYOUT",
           "MAIN_RUNS", "STEP_DETECTORS", "STORE", "TERMS", "WT", "betabin_tail", "beta_range", "binom_p",
           "cells_of", "clopper_pearson", "cm", "epoch_values", "evaluated", "health", "jsonl", "launches_of",
           "lf_sha256", "load_thresholds", "merged_rows", "op_of", "replay", "rw_rule", "tsv_rows", "weights_sha",
           "worst"]
