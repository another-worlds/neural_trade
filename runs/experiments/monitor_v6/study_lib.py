"""monitor_v6 (NT-421): helpers shared by calibrate_v6.py and analyze_v6.py (SPEC.md and SPEC_addendum_1.md here). CPU.

Adapted from runs/experiments/monitor_v5/study_lib.py (NT-356). Every detector value comes from the monitor's own code
(``neural_trade.training.monitor.MonitorCore``, with NT-426's gate) and ``scripts/calibrate_monitor.py``'s functions,
as the live callback and the earlier calibrations use them. The replay is NT-370's and NT-356's: for each epoch, that
epoch's ``steps.jsonl`` windows, then the epoch row (``metrics.jsonl`` merged with that epoch's ``probe.jsonl``
statistics), in the layout the run's stored config is on. ``core.step`` is the cumulative ``n_steps``.

It imports TensorFlow (through ``neural_trade``): it counts toward the machine's two TensorFlow agents.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent            # runs/experiments/monitor_v6
WT = HERE.parents[2]                              # the worktree root
sys.path.insert(0, str(WT / "scripts"))
sys.path.insert(0, str(HERE))

import neural_trade  # noqa: E402,F401  (CUDA DLL path before TensorFlow)
import calibrate_monitor as cm  # noqa: E402
from neural_trade.training.monitor import (  # noqa: E402
    EPOCH_DETECTORS, STEP_DETECTORS, HardAlarmError, MonitorCore, Thresholds, load_thresholds)

import nt356_shares as J  # noqa: E402  (the SPEC's "JSON code": no TensorFlow)

STORE = WT / "runs" / "scenarios"
V5_DIR = WT / "runs" / "experiments" / "monitor_v5"
V5 = WT / "configs" / "monitor_thresholds_v5.yaml"
V6 = WT / "configs" / "monitor_thresholds_v6.yaml"
V6_REL = "configs/monitor_thresholds_v6.yaml"
TSV = HERE / "cells_wall.tsv"
ALPHA = 0.05
GRAD = ("grad_share_low", "grad_share_high")
MIN_LR_SUM = 0.125                                # SPEC "The gate value"
#: SPEC "Thresholds": the stricter of the rank statistic and these (lt: the smaller; gt: the larger)
BOUND = {"grad_share_low": 0.01, "grad_share_high": 0.5}
CORE = ("point", "dir", "crps", "nll")
LAYOUT = "binance_timed"
ALL = tuple(EPOCH_DETECTORS) + tuple(STEP_DETECTORS)
#: NT-356's scenario of each grid's calibration and held-out cells
SCEN_OF_GRID = {"B": "monitor_v5_cal_b", "A": "monitor_v5_cal_a", "H1": "monitor_v5_ho_h1", "H2": "monitor_v5_ho_h2"}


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


def rel_close(a, b, rel: float) -> bool:
    """None equals only None; otherwise |a - b| <= rel * max(|a|, |b|) (so 0 equals only 0)."""
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    return abs(a - b) <= rel * max(abs(a), abs(b))


def rel_diff(a, b) -> Optional[float]:
    if a is None or b is None:
        return None if (a is None and b is None) else float("inf")
    a, b = float(a), float(b)
    m = max(abs(a), abs(b))
    return 0.0 if m == 0 else abs(a - b) / m


# ----------------------------------------------------------------------------------------------- thresholds
def draft_v6(th5: Thresholds) -> Thresholds:
    """v5 with ``min_lr_sum`` 0.125 in both grad_share detectors' params (Order 4 (b)), in memory."""
    d = copy.deepcopy(th5.data)
    for name in GRAD:
        p = dict(d["detectors"][name].get("params") or {})
        p["min_lr_sum"] = MIN_LR_SUM
        d["detectors"][name]["params"] = p
    return Thresholds(data=d, sha256="draft_v6_in_memory")


# ----------------------------------------------------------------------------------------------- replay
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


def replay_alarms(cell: Path, th: Thresholds, *, mode: str = "soft") -> List[Dict[str, Any]]:
    """The replay's alarm records, as alarms.jsonl would hold them (in memory: ``AlarmLog(None)``)."""
    core = replay(cell, th, mode=mode)
    return [json.loads(a.to_json()) for a in core.log.alarms]


def alarm_key(a: Dict[str, Any]) -> Tuple:
    """SPEC analysis 3: an alarm line compared by detector, severity, epoch, step and value."""
    return (a.get("detector"), a.get("severity"), int(a.get("epoch") or 0), int(a.get("step") or 0), a.get("value"))


def epoch_values(cell: Path, th: Thresholds, name: str) -> List[Tuple[int, float, str]]:
    """(epoch index, value, detail) at every epoch where the epoch detector ``name`` was evaluated, in order."""
    core = MonitorCore(th, cm.run_context(cell, thresholds=th), mode="soft")
    spec = th.spec(name, layout=core.layout)
    out = []
    hist: List[Dict[str, Any]] = []
    for r in merged_rows(cell):
        hist.append(r)
        res = EPOCH_DETECTORS[name].fn(hist, spec.get("params") or {}, core.ctx)
        if res is None or isinstance(res, str):
            continue
        v = res[0]
        if v is not None and math.isfinite(v):
            out.append((int(r.get("epoch", len(hist) - 1)), float(v), str(res[1])))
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


def term_of(detail: str) -> Optional[str]:
    """The term named in a grad_share detail ("gradient share of 'dir' in the trunk group")."""
    a = detail.find("'")
    b = detail.find("'", a + 1)
    return detail[a + 1:b] if a >= 0 and b > a else None


# ----------------------------------------------------------------------------------------------- the JSON code
def json_records(cell: Path) -> List[Dict[str, Any]]:
    """nt356_shares.py's epoch records of a cell (the SPEC's "JSON code": gate, clock, shares)."""
    rows = J.read_jsonl(cell / "metrics.jsonl")
    facts = J.config_facts(cell)
    return J.epoch_records(rows, MIN_LR_SUM, facts["probe_every"])


def judged_indices_json(cell: Path, name: str) -> List[int]:
    return [r["index"] for r in json_records(cell) if isinstance(r.get(f"{name}_gated"), list)]


# ----------------------------------------------------------------------------------------------- health
def health(cell: Path, *, v6_sha: str, protocol_epochs: int = 14) -> Tuple[bool, List[str]]:
    """SPEC "Healthy" (stress and held-out cells): (healthy, the reasons it is not)."""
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
    if mon.get("thresholds_sha256") != v6_sha or mon.get("mode") != "soft":
        why.append(f"monitor.json thresholds_sha256 {mon.get('thresholds_sha256')} mode {mon.get('mode')}")
    for f in ("steps.jsonl", "probe.jsonl"):
        if not (cell / f).exists():
            why.append(f"no {f}")
        elif any(r.get("nonfinite") for r in jsonl(cell / f)):
            why.append(f"{f} records a non-finite value")
    if not rows or not any(k.startswith("probe_grad_share_") and k.endswith("_trunk") for k in rows[0]):
        why.append("no probe_grad_share_*_trunk in metrics.jsonl")
    elif not any(isinstance(r.get("grad_share_low_gated"), list) or isinstance(r.get("grad_share_high_gated"), list)
                 for r in json_records(cell)):
        why.append("no epoch judged under v6 (no probe at a clock of at least 0.125)")
    return not why, why


# ----------------------------------------------------------------------------------------------- statistics
def clopper_pearson(k: int, n: int, a: float = 0.05) -> Tuple[Optional[float], Optional[float]]:
    from scipy.stats import beta
    if n == 0:
        return None, None
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def binom_p(y: int, m: int, alpha: float = ALPHA) -> float:
    """P(Binomial(m, alpha) >= y): the one-sided test of 'rate <= alpha' (SPEC analysis 6)."""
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
    """SPEC "Thresholds": R_W with the structural bound, rounded outward."""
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


# ----------------------------------------------------------------------------------------------- the TSV
def tsv_rows() -> List[Dict[str, str]]:
    if not TSV.exists():
        return []
    with open(TSV, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def done_cells() -> Dict[str, Dict[str, Any]]:
    """{item id: record} for the items whose latest launch is done; record: the TSV row and the cell path."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in tsv_rows():
        if r["status"] == "done":
            out[r["item"]] = {"row": r, "cell": STORE / r["scenario"] / r["cell_dir"]}
    return out


__all__ = ["ALL", "ALPHA", "BOUND", "CORE", "EPOCH_DETECTORS", "GRAD", "HERE", "LAYOUT", "MIN_LR_SUM", "STEP_DETECTORS",
           "STORE", "V5", "V5_DIR", "V6", "V6_REL", "WT", "alarm_key", "betabin_tail", "beta_range", "binom_p",
           "clopper_pearson", "cm",
           "done_cells", "draft_v6", "epoch_values", "evaluated", "health", "json_records", "jsonl",
           "judged_indices_json", "lf_sha256", "load_thresholds", "merged_rows", "op_of", "rel_close", "rel_diff",
           "replay", "replay_alarms", "rw_rule", "term_of", "tsv_rows", "worst"]
