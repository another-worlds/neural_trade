"""NT-421 (monitor_v6): the trunk gradient shares of NT-356's stored cells, with and without the clock gate.

Pure Python (json, re, math, statistics, decimal): no TensorFlow and no ``neural_trade`` import, so it runs beside
the machine's two TensorFlow agents.

What it mirrors. For one epoch row, ``grad_share_low`` and ``grad_share_high`` in ``src/neural_trade/training/
monitor.py`` (``_num``, ``_grad_shares``, ``_core_terms``, ``_grad_share_low``, ``_grad_share_high``) at the params of
v5, plus the gate of SPEC.md "The gate item": an epoch is judged only when it holds a probe and the main optimizer's
summed LR before it, c_e = sum over the earlier rows of ``lr_used`` x ``n_steps``, is at least ``min_lr_sum`` (0.125).

Its functions are the "JSON code" of SPEC.md: Order 4(c) checks the merged monitor code against ``nt356_shares.json``
to a relative 1e-9, and analysis 3 audits each new cell's judged epochs with ``epoch_records``.

Output, beside this file:
- ``nt356_shares.json``: per cell and per epoch, the shares, the clock, the probe steps, v5's and the gated values, and
  the window statistics, all at full precision;
- ``nt356_shares.txt``: the SPEC's tables ("What is known" 2 and 4, "The gate value", "Expected values").

Run (from any directory):
    PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1 C:/Users/Step/miniforge3/envs/nt/python \
        runs/experiments/monitor_v6/nt356_shares.py
"""
from __future__ import annotations

import json
import math
import re
import statistics
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                      # runs/experiments/monitor_v6 -> runs/experiments -> runs -> the checkout
SCENARIOS_DIR = ROOT / "runs" / "scenarios"

MIN_LR_SUM = 0.125                          # SPEC "The gate value"
GROUP = "trunk"                             # v5's params: group trunk
CORE_TERMS = ("point", "dir", "crps", "nll")  # v5's grad_share_low params: core_terms
CORE_WEIGHT = {"point": "lambda_point", "dir": "lambda_dir", "crps": "lambda_crps", "nll": "lambda_nll_outer"}
BOUND_LOW, BOUND_HIGH = 0.01, 0.5           # NT-356 "Structural bounds"

# NT-356's scenarios (runs/scenarios/<name>), each with the role its cells play here.
SCENARIOS = (
    ("monitor_v5_cal_b", "v5_calibration"),
    ("monitor_v5_cal_a", "v5_calibration"),
    ("monitor_v5_ho_h1", "v5_heldout"),
    ("monitor_v5_ho_h2", "v5_heldout"),
    ("monitor_v5_pilot", "pilot"),
    ("monitor_v5_inject", "inject"),
)
V6_CALIBRATION_ROLES = ("v5_calibration", "v5_heldout")   # SPEC "Calibration set": W = 15
# The first training block of fold -10 of each grid (SPEC appendix); a cell's grid is read from its config.yaml.
GRID_OF_FIRST_START = {
    "2025-10-17T09:15:00": "B",
    "2025-10-22T13:01:00": "H1",
    "2025-10-27T16:46:00": "A",
    "2025-11-01T20:32:00": "H2",
    "2025-11-07T00:17:00": "B'",
}
PC_TWIN = "monitor_v5_inject/20261208T163837Z-e316be94-9d6ac961-dir_x0001__f-10__s0-f9d3f4"


# ----------------------------------------------------------------------------------------- the monitor's maths
def num(v) -> float | None:
    """``monitor._num``: a finite float, else None."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def grad_shares(row: dict, group: str = GROUP) -> dict:
    """``monitor._grad_shares``: {term: share} of the row's finite ``probe_grad_share_<term>_<group>`` keys."""
    pre, suf = "probe_grad_share_", "_" + group
    return {k[len(pre):-len(group) - 1]: num(v) for k, v in row.items()
            if k.startswith(pre) and k.endswith(suf) and num(v) is not None}


def core_terms(row: dict, terms=CORE_TERMS) -> list:
    """``monitor._core_terms``: the core terms whose weight in the row is finite and above 0."""
    out = []
    for t in terms:
        lam = num(row.get(CORE_WEIGHT.get(t, f"lambda_{t}")))
        if lam is not None and lam > 0:
            out.append(t)
    return out


def clock_before(rows: list, i: int) -> float | None:
    """c_e of SPEC "The gate item" point 2: the sum over rows[:i] of lr_used x n_steps (the main optimizer's summed LR
    before epoch row i). None when an earlier row lacks a finite ``lr_used`` or ``n_steps`` (the gate then skips)."""
    c = 0.0
    for r in rows[:i]:
        lr, n = num(r.get("lr_used")), num(r.get("n_steps"))
        if lr is None or n is None:
            return None
        c += lr * n
    return c


def evaluate(rows: list, i: int, detector: str, min_lr_sum: float = 0.0):
    """One detector on epoch row i, as the monitor's history h = rows[:i + 1] gives it.

    Returns "skip" (Skip), None (not evaluated) or (value, term). ``min_lr_sum`` 0 is today's code (v1-v5); above 0 it
    is the gate of SPEC "The gate item": the existing checks first, then the clock, then today's evaluation."""
    row = rows[i]
    sh = grad_shares(row)
    if not sh:
        return "skip"                                   # no probe_grad_share_* (PROBE_GRADIENTS off)
    if sum(sh.values()) < 0.5:
        return None                                     # no probe step fell in this epoch
    if min_lr_sum > 0:
        c = clock_before(rows, i)
        if c is None:
            return "skip"
        if c < min_lr_sum:
            return None
    if detector == "grad_share_low":
        core = [t for t in core_terms(row) if t in sh]
        if not core:
            return None
        t = min(core, key=lambda x: sh[x])
        return sh[t], t
    if detector == "grad_share_high":
        t = max(sh, key=lambda x: sh[x])
        return sh[t], t
    raise ValueError(detector)


def round_out(x: float, op: str, digits: int = 4) -> float:
    """Round outward (away from firing) to ``digits`` significant digits: down for 'lt', up for 'gt'."""
    d = Decimal(repr(float(x)))
    if d == 0:
        return 0.0
    q = Decimal(1).scaleb(d.adjusted() - (digits - 1))
    return float(d.quantize(q, rounding=ROUND_FLOOR if op == "lt" else ROUND_CEILING))


def r_w(stats: list, op: str, bound: float) -> dict:
    """NT-370's rule R_W with NT-356's structural bound: k = floor(0.05 (W + 1)) - 1, the (k+1)-th most extreme window
    statistic (the most extreme when k < 0), the stricter of it and the bound, rounded outward."""
    w = len(stats)
    k = math.floor(0.05 * (w + 1)) - 1
    order = sorted(stats) if op == "lt" else sorted(stats, reverse=True)
    stat = order[max(k, 0)]
    stricter = min(stat, bound) if op == "lt" else max(stat, bound)
    return {"W": w, "k": k, "statistic": stat, "bound": bound, "bound_binds": stricter == bound,
            "threshold": round_out(stricter, op), "stated_budget": (max(k, 0) + 1) / (w + 1)}


# ----------------------------------------------------------------------------------------- reading the cells
def read_jsonl(path: Path) -> list:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def is_healthy(rows: list) -> bool:
    """``scripts/calibrate_monitor.is_healthy`` (mirrored: that module is not imported here)."""
    if not rows or "grad_norm_max_main" not in rows[0]:
        return False
    for r in rows:
        for k in ("loss", "val_loss"):
            v = r.get(k)
            if v is None or not math.isfinite(float(v)):
                return False
        if (r.get("nonfinite_grad_steps") or 0) > 0:
            return False
        if any(v for k, v in r.items() if k.startswith(("masked_", "val_masked_")) and isinstance(v, (int, float))):
            return False
    return True


def config_facts(cell: Path) -> dict:
    """Grid, fold, seed, PROBE_EVERY and LR from the cell's stored config.yaml (regular expressions; no YAML parser)."""
    text = (cell / "config.yaml").read_text(encoding="utf-8")

    def one(rx, cast=str):
        m = re.search(rx, text, flags=re.M)
        return cast(m.group(1)) if m else None

    first = one(r"^FOLD_STARTS: \['([^']+)'")
    return {"grid": GRID_OF_FIRST_START.get(first), "fold": one(r"^FOLD_INDEX: (-?\d+)", int),
            "seed": one(r"^SEED: (\d+)", int), "probe_gradients": one(r"^PROBE_GRADIENTS: (\w+)") == "true",
            "probe_every": one(r"^PROBE_EVERY: (\d+)", int), "lr": one(r"^LR: ([0-9.eE+-]+)", float),
            "epochs_max": one(r"^EPOCHS: (\d+)", int)}


def epoch_records(rows: list, min_lr_sum: float = MIN_LR_SUM, probe_every: int | None = None) -> list:
    """Per epoch row: steps, LR, clock, whether it is probed and judged, and v5's and the gated values."""
    out, start = [], 0
    for i, r in enumerate(rows):
        n = int(num(r.get("n_steps")) or 0)
        lr = num(r.get("lr_used"))
        c = clock_before(rows, i)
        sh = grad_shares(r)
        rec = {"index": i, "epoch": r.get("epoch"), "start_step": start, "end_step": start + n, "n_steps": n,
               "lr_used": lr, "clock_start": c, "probed": bool(sh) and sum(sh.values()) >= 0.5}
        for det in ("grad_share_low", "grad_share_high"):
            v5 = evaluate(rows, i, det, 0.0)
            g = evaluate(rows, i, det, min_lr_sum)
            rec[f"{det}_v5"] = list(v5) if isinstance(v5, tuple) else v5
            rec[f"{det}_gated"] = list(g) if isinstance(g, tuple) else g
        if probe_every:
            steps = list(range(((start // probe_every) + 1) * probe_every, start + n + 1, probe_every))
            rec["probe_steps"] = steps
            rec["probe_clocks"] = ([c + lr * (k - start) for k in steps] if c is not None and lr is not None else None)
        rec["shares"] = sh if rec["probed"] else {}
        out.append(rec)
        start += n
    return out


def window_statistics(recs: list, which: str) -> dict:
    """A cell's statistic: its worst evaluated epoch ('v5' = ungated, 'gated' = judged epochs only)."""
    out = {}
    for det, pick in (("grad_share_low", min), ("grad_share_high", max)):
        vals = [(r[f"{det}_{which}"][0], r["index"], r[f"{det}_{which}"][1]) for r in recs
                if isinstance(r[f"{det}_{which}"], list)]
        worst = pick(vals) if vals else None
        out[det] = {"value": worst[0] if worst else None, "index": worst[1] if worst else None,
                    "term": worst[2] if worst else None, "evaluated_indices": [v[1] for v in vals]}
    return out


def load_cells() -> list:
    cells = []
    for scen, role in SCENARIOS:
        for cell in sorted((SCENARIOS_DIR / scen).glob("2026*")):
            m = cell / "metrics.jsonl"
            res = cell / "result.json"
            status = json.loads(res.read_text(encoding="utf-8")).get("status") if res.exists() else None
            if not m.exists() or status != "done":
                cells.append({"id": f"{scen}/{cell.name}", "role": role, "status": status, "done": False})
                continue
            rows = read_jsonl(m)
            facts = config_facts(cell)
            recs = epoch_records(rows, MIN_LR_SUM, facts["probe_every"])
            cells.append({"id": f"{scen}/{cell.name}", "role": role, "status": status, "done": True,
                          "window": f"{facts['grid']}:{facts['fold']}", **facts, "n_epochs": len(rows),
                          "healthy": is_healthy(rows), "epochs": recs,
                          "statistics_v5": window_statistics(recs, "v5"),
                          "statistics_gated": window_statistics(recs, "gated")})
    return cells


# ----------------------------------------------------------------------------------------- the tables
def main() -> None:
    cells = load_cells()
    cal = [c for c in cells if c["done"] and c["role"] in V6_CALIBRATION_ROLES]
    assert len(cal) == 15 and all(c["healthy"] for c in cal), "NT-356's 15 healthy probe-on cells not found"
    assert all(c["probe_gradients"] and c["probe_every"] == 50 and c["lr"] == 0.001 for c in cal)
    lines = []
    p = lines.append
    p("NT-421 monitor_v6: NT-356's stored cells read as JSON (nt356_shares.py; no TensorFlow).")
    p(f"Gate min_lr_sum = {MIN_LR_SUM}; group '{GROUP}'; core terms {list(CORE_TERMS)}.")
    p("")
    p("Cells (done = result.json status done):")
    for c in cells:
        if not c["done"]:
            p(f"  {c['id']}: not done (status {c['status']}); left out")
            continue
        probe = f"probe on, PE {c['probe_every']}" if c["probe_gradients"] else "probe off"
        p(f"  {c['window']:7s} seed {c['seed']:2d} {c['role']:15s} epochs {c['n_epochs']:2d} healthy {c['healthy']} "
          f"{probe:17s} {c['id']}")
    p("")

    # What is known 2: v5's statistic and where it comes from
    p("1. Ungated (v5's evaluation), per cell of the 15: the smallest core share and the largest share, with the "
      "epoch index, the probe step and the term.")
    n_step50 = 0
    for c in cal:
        lo, hi = c["statistics_v5"]["grad_share_low"], c["statistics_v5"]["grad_share_high"]
        lo_step = c["epochs"][lo["index"]]["probe_steps"]
        hi_step = c["epochs"][hi["index"]]["probe_steps"]
        n_step50 += int(lo_step == [50] and lo["term"] == "dir")
        p(f"  {c['window']:7s} low {lo['value']:.7f} ({lo['term']}, index {lo['index']}, step {lo_step}) | "
          f"high {hi['value']:.4f} ({hi['term']}, index {hi['index']}, step {hi_step})")
    p(f"  cells whose smallest core share is dir's at step 50: {n_step50} of {len(cal)}")
    v5_cal = [c for c in cal if c["role"] == "v5_calibration"]
    v5_low = min(c["statistics_v5"]["grad_share_low"]["value"] for c in v5_cal)
    v5_high = max(c["statistics_v5"]["grad_share_high"]["value"] for c in v5_cal)
    rw5_low = r_w([c["statistics_v5"]["grad_share_low"]["value"] for c in v5_cal], "lt", BOUND_LOW)
    rw5_high = r_w([c["statistics_v5"]["grad_share_high"]["value"] for c in v5_cal], "gt", BOUND_HIGH)
    p(f"  v5's rule on its 12 calibration cells (a check of this code against v5's file): low statistic {v5_low:.7f} "
      f"-> threshold {rw5_low['threshold']} (v5: 0.003635); high statistic {v5_high:.4f} -> {rw5_high['threshold']} "
      f"(v5: 0.5)")
    p("")

    # What is known 2: dir's share by probe step
    p("2. dir's trunk share at each probe (15 cells, PROBE_EVERY 50); the clock c is the summed LR at the probe.")
    by_step: dict = {}
    for c in cal:
        for e in c["epochs"]:
            if not e["probed"]:
                continue
            assert len(e["probe_steps"]) == 1, "PROBE_EVERY 50 at 43 steps per epoch: one probe per probed epoch"
            by_step.setdefault(e["probe_steps"][0], []).append(
                (e["shares"].get("dir", 0.0), e["probe_clocks"][0], c["window"]))
    p("  step | n | c | dir median | min (window) | max (window)")
    for k in sorted(by_step):
        v = by_step[k]
        d = [x[0] for x in v]
        cl = [x[1] for x in v]
        lo, hi = min(v), max(v)
        p(f"  {k} | {len(v)} | {min(cl):.4f}-{max(cl):.4f} | {statistics.median(d):.4f} | {lo[0]:.4f} ({lo[2]}) | "
          f"{hi[0]:.4f} ({hi[2]})")
    p("")

    # What is known 4: the high side's two phases
    p("3. The largest shares of any term: the five largest at epochs before the gate opens (clock < 0.125), and the "
      "five largest at judged epochs.")
    early, late = [], []
    for c in cal:
        for e in c["epochs"]:
            v = e["grad_share_high_v5"]
            if not isinstance(v, list):
                continue
            item = (v[0], v[1], e["index"], e["probe_steps"], c["window"])
            (late if isinstance(e["grad_share_high_gated"], list) else early).append(item)
    for lab, lst in (("before the gate", early), ("judged", late)):
        lst.sort(reverse=True)
        p(f"  {lab}: " + "; ".join(f"{x[0]:.4f} {x[1]} (index {x[2]}, step {x[3]}, {x[4]})" for x in lst[:5]))
    p("")

    # The gate value: where it opens; the narrowest windows at c = 0.125
    p("4. The gate on the stored cells: the first judged index per cell, and the clock there.")
    firsts = {}
    for c in cal:
        j = c["statistics_gated"]["grad_share_low"]["evaluated_indices"]
        e0 = c["epochs"][j[0]]
        firsts[c["window"]] = (j[0], e0["clock_start"], e0["probe_clocks"][0])
    for w, (i0, cs, cp) in firsts.items():
        p(f"  {w:7s} first judged index {i0}: clock at its start {cs:.6f}, at its probe {cp:.4f}")
    p("  The narrowest windows at c = 0.125, geometric between the probes at c = 0.10 and c = 0.15 (not measured):")
    for c in cal:
        d = {e["probe_steps"][0]: e["shares"].get("dir", 0.0) for e in c["epochs"] if e["probed"]}
        if 100 in d and 150 in d:
            c1, c2 = 0.10, 0.15
            s = math.exp(math.log(d[100]) + (math.log(d[150]) - math.log(d[100])) * (0.125 - c1) / (c2 - c1))
            if s < 0.035:
                p(f"    {c['window']:7s} dir {d[100]:.4f} at c 0.10, {d[150]:.4f} at c 0.15 -> about {s:.4f} at 0.125")
    p("")

    # Expected values: the gated statistics and R_W
    p("5. The gated window statistics (judged epochs only) and R_W with the structural bounds (W = 15).")
    p("  window | judged epochs | gated low (index, term) | gated high (index, term) | v5 low | v5 high")
    for c in cal:
        gl, gh = c["statistics_gated"]["grad_share_low"], c["statistics_gated"]["grad_share_high"]
        vl, vh = c["statistics_v5"]["grad_share_low"], c["statistics_v5"]["grad_share_high"]
        p(f"  {c['window']:7s} | {gl['evaluated_indices']} | {gl['value']:.5f} ({gl['index']}, {gl['term']}) | "
          f"{gh['value']:.4f} ({gh['index']}, {gh['term']}) | {vl['value']:.5f} | {vh['value']:.4f}")
    lows = sorted((c["statistics_gated"]["grad_share_low"]["value"], c["window"]) for c in cal)
    highs = sorted(((c["statistics_gated"]["grad_share_high"]["value"], c["window"]) for c in cal), reverse=True)
    rw_low = r_w([x[0] for x in lows], "lt", BOUND_LOW)
    rw_high = r_w([x[0] for x in highs], "gt", BOUND_HIGH)
    n_judged = sorted({len(c["statistics_gated"]["grad_share_low"]["evaluated_indices"]) for c in cal})
    p(f"  grad_share_low: worst {lows[0][0]:.5f} ({lows[0][1]}), second {lows[1][0]:.5f} ({lows[1][1]}), median "
      f"{statistics.median(x[0] for x in lows):.4f}, least extreme {lows[-1][0]:.4f} ({lows[-1][1]})")
    p(f"  grad_share_high: worst {highs[0][0]:.4f} ({highs[0][1]}), second {highs[1][0]:.4f} ({highs[1][1]}), median "
      f"{statistics.median(x[0] for x in highs):.4f}, least extreme {highs[-1][0]:.4f} ({highs[-1][1]})")
    p(f"  judged epochs per cell: {n_judged}")
    for det, rw in (("grad_share_low", rw_low), ("grad_share_high", rw_high)):
        p(f"  {det}: W {rw['W']}, k {rw['k']}, statistic {rw['statistic']:.6g}, bound {rw['bound']} "
          f"(binds: {rw['bound_binds']}), expected threshold {rw['threshold']}, stated budget {rw['stated_budget']:.4f}")
    fires = [c["window"] for c in cal
             if c["statistics_gated"]["grad_share_low"]["value"] < rw_low["threshold"]
             or c["statistics_gated"]["grad_share_high"]["value"] > rw_high["threshold"]]
    p(f"  in sample (analysis 2's expectation): cells on which v6 would fire: {fires or 'none'}")
    p("")

    # The positive control's twin
    twin = next(c for c in cells if c["id"] == PC_TWIN)
    p(f"6. The PC's twin ({PC_TWIN}; 3 epochs, LAMBDA_DIR_OUTER 0.001):")
    for e in twin["epochs"]:
        p(f"  index {e['index']}: probe steps {e['probe_steps']}, clock at start {e['clock_start']:.4f}, "
          f"v5 low {e['grad_share_low_v5']}, gated low {e['grad_share_low_gated']}")
    last = twin["epochs"][-1]
    c3 = last["clock_start"] + last["lr_used"] * last["n_steps"]
    p(f"  the PC's index 3 (EPOCHS 4) starts at clock {c3:.6f} if the LR stays 1e-3 (PATIENCE 3: the earliest "
      f"halving takes effect at index 4), so the gate opens there: alarm epoch 4, step {last['end_step'] + 43}.")

    out = {"min_lr_sum": MIN_LR_SUM, "group": GROUP, "core_terms": list(CORE_TERMS),
           "bounds": {"grad_share_low": BOUND_LOW, "grad_share_high": BOUND_HIGH},
           "r_w_gated": {"grad_share_low": rw_low, "grad_share_high": rw_high},
           "r_w_v5_check": {"grad_share_low": rw5_low, "grad_share_high": rw5_high},
           "calibration_windows": [c["window"] for c in cal], "cells": cells}
    (HERE / "nt356_shares.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    (HERE / "nt356_shares.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
