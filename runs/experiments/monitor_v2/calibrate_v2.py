"""monitor_v2 (NT-333): the training monitor's thresholds v2, by v1's code, on the SPEC's healthy cells.

CPU only, no training. Every rule is ``scripts/calibrate_monitor.py``'s own function, called unchanged; this driver
only chooses the runs and feeds the script the values it cannot read itself (runs/experiments/monitor_v2/SPEC.md,
"Calibration", "Replay against the file", "Diagnostics"):

1. The healthy list: the cells under ``--cells`` whose result.json says done, whose metrics.jsonl passes
   ``calibrate_monitor.is_healthy``, and whose monitor wrote monitor.json (v1's sha256), steps.jsonl and probe.jsonl
   with no non-finite value.
2. Their probe and step values in the script's ``--tiny-json`` format: every probe.jsonl line's statistics (what the live
   monitor evaluated) and the step ratios got by replaying steps.jsonl's window losses through ``MonitorCore`` with the
   recording thresholds ``calibrate_monitor.tiny_runs`` uses.
3. The calibration, as the script's ``main()`` does it on a directory: ``replay``, ``run_statistic``, ``derive``,
   ``tiny_rule``, ``build_yaml``. When the list is every metrics.jsonl under one scenario directory, the CLI runs too
   and its file must equal this one byte for byte.
4. The v2 file: build_yaml's output with its header naming v2. Only comment lines and ``version`` change, each
   substitution is checked, and the ``detectors:`` block must stay byte-identical. The target must not exist yet.
5. Replays and diagnostics: every detector in sample (merged rows and steps), the script's ``verify_file``; v1's replay
   against the live alarms.jsonl; the held-out funnel cells; the stored runs; leave one fold out; the bare order
   statistic of the output-probe detectors; the probe's cost.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/experiments/monitor_v2/calibrate_v2.py \\
        --cells runs/scenarios/monitor_v2 --out runs/experiments/monitor_v2/calibration \\
        --write-yaml configs/monitor_thresholds_v2.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent            # runs/experiments/monitor_v2
WT = HERE.parents[2]                              # the checkout root
sys.path.insert(0, str(WT / "scripts"))
import calibrate_monitor as cm  # noqa: E402
from neural_trade.training.monitor import (  # noqa: E402
    ALL_DETECTORS, EPOCH_DETECTORS, STEP_DETECTORS, HardAlarmError, MonitorCore, Thresholds, load_thresholds)

V1 = WT / "configs" / "monitor_thresholds_v1.yaml"
V1_SHA = "98abc36410c1e44ac0445a632d16ec663fde154340aaff3214fd2d5552d6cd5a"
MAIN_RUNS = Path("D:/Разобрать/nt/neural_trade/runs")
PROBE_DETECTORS = ("p_up_constant", "sigma_collapse", "sigma_explode", "gru_saturation")
#: the SPEC's appendix: the 24 stored hygiene cells of funnel_night_v1 (held out)
HELD_OUT = [
    "funnel_night_v1_screen/20261201T175919Z-006d0d20-6c1f435d-hygiene__f-10__s0-7613b1",
    "funnel_night_v1_screen/20261201T180348Z-006d0d20-243bd07e-hygiene__f-9__s0-7613b1",
    "funnel_night_v1_screen/20261201T180816Z-006d0d20-414b0390-hygiene__f-8__s0-7613b1",
    "funnel_night_v1_screen/20261201T181243Z-006d0d20-5baaf598-hygiene__f-7__s0-7613b1",
    "funnel_night_v1_screen/20261201T181729Z-006d0d20-fd0a0406-hygiene__f-6__s0-7613b1",
    "funnel_night_v1_screen/20261201T182155Z-006d0d20-b19716fd-hygiene__f-5__s0-7613b1",
    "funnel_night_v1_screen/20261201T182622Z-006d0d20-d99ca4ae-hygiene__f-4__s0-7613b1",
    "funnel_night_v1_screen/20261201T183050Z-006d0d20-d7b8fbeb-hygiene__f-3__s0-7613b1",
    "funnel_night_v1_screen/20261201T183518Z-006d0d20-5c44e35f-hygiene__f-2__s0-7613b1",
    "funnel_night_v1_confirm/20261201T200823Z-006d0d20-3884bc80-hygiene__f-10__s0-ea9dd3",
    "funnel_night_v1_confirm/20261201T201516Z-006d0d20-7ea10afb-hygiene__f-10__s1-ea9dd3",
    "funnel_night_v1_confirm/20261201T202318Z-006d0d20-6d01c55e-hygiene__f-10__s2-ea9dd3",
    "funnel_night_v1_confirm/20261201T203028Z-006d0d20-92b3b2fd-hygiene__f-9__s0-ea9dd3",
    "funnel_night_v1_confirm/20261201T203647Z-006d0d20-9d5c4c5a-hygiene__f-9__s1-ea9dd3",
    "funnel_night_v1_confirm/20261201T204206Z-006d0d20-97ddf2e5-hygiene__f-9__s2-ea9dd3",
    "funnel_night_v1_confirm/20261201T204941Z-006d0d20-7fe61ec0-hygiene__f-8__s0-ea9dd3",
    "funnel_night_v1_confirm/20261201T205726Z-006d0d20-854bd776-hygiene__f-8__s1-ea9dd3",
    "funnel_night_v1_confirm/20261201T210234Z-006d0d20-1e78a0fd-hygiene__f-8__s2-ea9dd3",
    "funnel_night_v1_confirm/20261201T210853Z-006d0d20-879413db-hygiene__f-7__s0-ea9dd3",
    "funnel_night_v1_confirm/20261201T211356Z-006d0d20-f4449142-hygiene__f-7__s1-ea9dd3",
    "funnel_night_v1_confirm/20261201T212031Z-006d0d20-15cf82d8-hygiene__f-7__s2-ea9dd3",
    "funnel_night_v1_confirm/20261201T212736Z-006d0d20-1ec626e3-hygiene__f-6__s0-ea9dd3",
    "funnel_night_v1_confirm/20261201T213237Z-006d0d20-9c3fbf4e-hygiene__f-6__s1-ea9dd3",
    "funnel_night_v1_confirm/20261201T213909Z-006d0d20-28d400d3-hygiene__f-6__s2-ea9dd3",
]
CELL_RX = re.compile(r"__f(-?\d+)__s(\d+)")


# ------------------------------------------------------------------------------------------------ reading a cell
def jsonl(path: Path) -> List[Dict[str, Any]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def fold_seed(cell: Path) -> Tuple[int, int]:
    m = CELL_RX.search(cell.name)
    if not m:
        raise SystemExit(f"no fold and seed in the cell name {cell.name}")
    return int(m.group(1)), int(m.group(2))


def cell_dirs(roots: List[Path]) -> List[Path]:
    return sorted({p.parent for r in roots for p in r.glob("*/metrics.jsonl")} |
                  {p.parent for r in roots for p in r.glob("*/result.json")}, key=lambda p: p.name)


def health(cell: Path) -> List[str]:
    """The SPEC's rule: the reasons a cell is NOT healthy ([] = healthy)."""
    why = []
    res = cell / "result.json"
    if not res.exists():
        why.append("no result.json")
    else:
        st = json.loads(res.read_text(encoding="utf-8")).get("status")
        if st != "done":
            why.append(f"result.json status {st!r}")
    m = cell / "metrics.jsonl"
    if not m.exists() or not cm.is_healthy(cm.read_rows(m)):
        why.append("metrics.jsonl fails calibrate_monitor.is_healthy")
    mon = cell / "monitor.json"
    if not mon.exists():
        why.append("no monitor.json")
    else:
        sha = json.loads(mon.read_text(encoding="utf-8")).get("thresholds_sha256")
        if sha != V1_SHA:
            why.append(f"the live monitor ran thresholds {sha}, not v1")
    for name in ("steps.jsonl", "probe.jsonl"):
        p = cell / name
        if not p.exists():
            why.append(f"no {name}")
        elif any("nonfinite" in r for r in jsonl(p)):
            why.append(f"{name} records a non-finite value")
    return why


def recording_thresholds() -> Thresholds:
    """calibrate_monitor.tiny_runs' recording thresholds: the step detectors never fire, v1's step params."""
    det = {n: {"severity": "soft", "threshold": 0.0, "params": {}} for n in EPOCH_DETECTORS}
    det["loss_spike"] = {"severity": "soft", "threshold": 1e18, "params": {"window": 20, "min_points": 8}}
    det["divergence"] = {"severity": "hard", "threshold": 1e18, "params": {"warmup_windows": 5, "consecutive": 3}}
    return Thresholds(data={"enabled": True, "every_steps": 10, "probe_samples": 256, "detectors": det},
                      sha256="recording")


def step_ratios(cell: Path) -> Dict[str, List[float]]:
    core = MonitorCore(recording_thresholds(), {})
    for s in jsonl(cell / "steps.jsonl"):
        if s.get("loss") is not None:
            core.observe_window_loss(int(s["step"]), float(s["loss"]))
    return core.step_values


def probe_step_record(cell: Path) -> Dict[str, Any]:
    """One record in calibrate_monitor's --tiny-json format, from a real cell's monitor files."""
    probe = jsonl(cell / "probe.jsonl")
    return {"kind": "monitor_v2", "run": cell.name, "epochs": len(probe),
            "probe_per_epoch": [dict(p.get("stats") or {}) for p in probe], "step_values": step_ratios(cell)}


def merged_rows(cell: Path) -> List[Dict[str, Any]]:
    """The row the live monitor built at each epoch end: metrics.jsonl's row plus that epoch's probe.jsonl statistics."""
    rows = cm.read_rows(cell / "metrics.jsonl")
    pfile = cell / "probe.jsonl"
    probe = {int(p["epoch"]): dict(p.get("stats") or {}) for p in jsonl(pfile)} if pfile.exists() else {}
    out = []
    for r in rows:
        rr = dict(r)
        rr.update(probe.get(int(r.get("epoch", -1)), {}))
        out.append(rr)
    return out


def replay_full(cell: Path, th: Thresholds, *, steps: bool = True, probe: bool = True) -> MonitorCore:
    """Replay a cell through MonitorCore as the live callback fed it: each epoch's step windows, then its epoch row.
    A hard alarm ends the replay, as it ends a live run (``core.fired`` records it)."""
    core = MonitorCore(th, cm.run_context(cell))
    rows = merged_rows(cell) if probe else cm.read_rows(cell / "metrics.jsonl")
    by_epoch: Dict[int, List[Dict[str, Any]]] = {}
    if steps and (cell / "steps.jsonl").exists():
        for s in jsonl(cell / "steps.jsonl"):
            by_epoch.setdefault(int(s["epoch"]), []).append(s)
    batches = 0
    try:
        for r in rows:
            for s in by_epoch.get(int(r.get("epoch", -1)), []):
                if s.get("loss") is not None:
                    core.observe_window_loss(int(s["step"]), float(s["loss"]))
            batches += int(r.get("n_steps") or 0)
            core.step = batches              # the live callback sets the batch count before each epoch's detectors
            core.observe_epoch(r)
    except HardAlarmError:
        pass
    return core


# ------------------------------------------------------------------------------------------------ calibration
def calibrate(cells: List[Path], n_excluded: int):
    """calibrate_monitor.main()'s loop on an explicit list (the same functions, the same records)."""
    pool: Dict[str, List[float]] = {}
    n_runs = {"control_like": 0, "hygiene": 0, "unhealthy_or_without_health_fields": n_excluded}
    table = []
    for d in cells:
        rows = cm.read_rows(d / "metrics.jsonl")
        pop = cm.population_of(d)
        values = cm.replay(rows, cm.run_context(d))
        n_runs[pop] += 1
        rec = {"run": d.name, "population": pop, "epochs": len(rows)}
        for name in values:
            st = cm.run_statistic(values, name)
            if st is not None:
                pool.setdefault(name, []).append(st)
                rec[name] = st
        table.append(rec)
    n_runs["calibration"] = n_runs["control_like"] + n_runs["hygiene"]
    return pool, table, n_runs, cm.derive(pool)


def header_edits(n_cells: int, n_folds: int, n_seeds: int, probe_on: bool,
                 scenarios: List[str]) -> List[Tuple[str, str, int]]:
    """(old, new, expected count) on build_yaml's text; comment lines and `version` only."""
    probe_txt = "the gradient probe on (PROBE_EVERY 50)" if probe_on else "the gradient probe off (it failed on the GPU)"
    where = " and ".join(f"runs/scenarios/{s}" for s in scenarios)
    return [
        ("# Training-monitor thresholds, v1 (NT-327, D-074). FROZEN: calibrated once by scripts/calibrate_monitor.py\n",
         "# Training-monitor thresholds, v2 (NT-333, D-074). FROZEN: calibrated once by scripts/calibrate_monitor.py's\n"
         "# rules (driver: runs/experiments/monitor_v2/calibrate_v2.py; SPEC: runs/experiments/monitor_v2/SPEC.md)\n", 1),
        ("# and never tuned afterwards (D-064). A change is a new file, v2, named by whatever study uses it.\n",
         "# and never tuned afterwards (D-064). v1 is unchanged. A change is a new file, v3, named by whatever study uses it.\n",
         1),
        (None, f"# Calibration: the {n_cells} healthy cells of {where}: the default network since NT-323 (D-073),\n"
               f"# {probe_txt}, Binance timed layout (train 30 days, batch 1024,\n"
               f"# 43 steps per epoch), {n_folds} dev folds x {n_seeds} seeds.\n", 1),
        ("# detector fires on none of them. Tiny-training rules: scripts/calibrate_monitor.py --tiny.\n",
         "# detector fires on none of them. tiny_rule's detectors (output probe, steps) read these cells' probe.jsonl and\n"
         "# steps.jsonl (10-batch windows), not tiny CPU trainings.\n", 1),
        ("healthy tiny value", "healthy cell value", 4),
        ("healthy single-step window ratio", "healthy 10-batch window ratio", 1),
        ("structural: no stored run carries the gradient probe (PROBE_GRADIENTS was off)",
         "structural: no calibration cell carries the gradient probe", 0 if probe_on else 2),
        ("\nversion: 1\n", "\nversion: 2\n", 1),
    ]


def make_v2_text(raw: str, edits) -> Tuple[str, List[Dict[str, Any]]]:
    text, log = raw, []
    lines = raw.splitlines(keepends=True)
    for old, new, count in edits:
        if old is None:     # the "Calibration:" line: build_yaml's text names stored runs
            hits = [ln for ln in lines if ln.startswith("# Calibration: all ")]
            if len(hits) != 1:
                raise SystemExit(f"expected one '# Calibration: all ' line, found {len(hits)}")
            old = hits[0]
        n = text.count(old)
        if n != count:
            raise SystemExit(f"header edit: {old!r} occurs {n} times, expected {count}")
        text = text.replace(old, new)
        log.append({"old": old, "new": new, "count": n})
    a, b = raw.split("\ndetectors:\n", 1)[1], text.split("\ndetectors:\n", 1)[1]
    if a != b:
        raise SystemExit("the detectors block changed under the header edits")
    return text, log


# ------------------------------------------------------------------------------------------------ replays
def fired_counts(cores: Dict[str, MonitorCore], names) -> Dict[str, Dict[str, Any]]:
    out = {}
    for name in names:
        ev = [k for k, c in cores.items() if name in c.values or name in c.fired or c.step_values.get(name)]
        fi = [k for k in ev if name in cores[k].fired]
        out[name] = {"evaluated": len(ev), "fired": len(fi), "cells_fired": fi}
    return out


def clopper_pearson(k: int, n: int, a: float = 0.05) -> Tuple[Optional[float], Optional[float]]:
    from scipy.stats import beta
    if n == 0:
        return None, None
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def live_alarms(cell: Path) -> List[Dict[str, Any]]:
    p = cell / "alarms.jsonl"
    return jsonl(p) if p.exists() else []


def compare_live(cell: Path, core: MonitorCore) -> Dict[str, Any]:
    """v1's replay against the cell's live alarms.jsonl: per detector, the written records (at most
    max_alarms_per_detector, skipped records once) must agree in severity, epoch, step and value."""
    live = live_alarms(cell)
    cap = core.th.max_alarms_per_detector
    rep, seen = [], {}
    for a in core.log.alarms:
        seen[a.detector] = seen.get(a.detector, 0) + 1
        if a.severity == "skipped" or seen[a.detector] <= cap:
            rep.append(a)
    key = lambda d, s, e, st: (d, s, int(e), int(st))  # noqa: E731
    lv = sorted((key(a["detector"], a["severity"], a["epoch"], a["step"]), a.get("value")) for a in live)
    rp = sorted((key(a.detector, a.severity, a.epoch, a.step), a.value) for a in rep)
    same = len(lv) == len(rp) and all(
        x[0] == y[0] and ((x[1] is None and y[1] is None) or
                          (x[1] is not None and y[1] is not None and math.isclose(x[1], y[1], rel_tol=1e-12, abs_tol=0)))
        for x, y in zip(lv, rp))
    return {"cell": cell.name, "live_records": len(lv), "replay_records": len(rp), "equal": same,
            "live_fired": sorted({a["detector"] for a in live if a["severity"] in ("soft", "hard")}),
            "replay_fired": sorted(core.fired)}


# ------------------------------------------------------------------------------------------------ diagnostics
def lofo(cells: List[Path], records: Dict[str, Dict[str, Any]], v2: Thresholds, tmp: Path) -> Dict[str, Any]:
    """Leave one fold out: thresholds from the other folds' cells by the same functions, fires on the fold's cells."""
    folds = sorted({fold_seed(c)[0] for c in cells})
    cores: Dict[str, MonitorCore] = {}
    per_fold = {}
    for f in folds:
        train = [c for c in cells if fold_seed(c)[0] != f]
        test = [c for c in cells if fold_seed(c)[0] == f]
        _, _, n_runs, derived = calibrate(train, 0)
        tiny = cm.tiny_rule([records[c.name] for c in train])
        y = tmp / f"lofo_f{f}.yaml"
        cm.build_yaml(derived, tiny, n_runs, y)
        th = load_thresholds(y)
        thr = {n: th.spec(n).get("threshold") for n in ALL_DETECTORS}
        per_fold[str(f)] = {"train_cells": len(train), "test_cells": [c.name for c in test], "thresholds": thr}
        for c in test:
            cores[c.name] = replay_full(c, th)
    return {"folds": per_fold, "counts": fired_counts(cores, ALL_DETECTORS)}


def probe_order_statistic(cells: List[Path]) -> Dict[str, Any]:
    """Information: the bare soft rule (derive) on the output-probe detectors, from merged rows."""
    pool: Dict[str, List[float]] = {}
    for c in cells:
        values = cm.replay(merged_rows(c), cm.run_context(c))
        for name in PROBE_DETECTORS:
            st = cm.run_statistic(values, name)
            if st is not None:
                pool.setdefault(name, []).append(st)
    d = cm.derive(pool)
    return {n: {k: v for k, v in d[n].items()} | {"rounded": None if d[n]["threshold"] is None else
                                                    cm.round_outward(d[n]["threshold"], d[n]["op"])}
            for n in PROBE_DETECTORS}


def probe_cost(cells: List[Path], held: List[Path]) -> Dict[str, Any]:
    def epochs(c):
        rows = cm.read_rows(c / "metrics.jsonl")
        out = []
        for i, r in enumerate(rows):
            sh = sum(v for k, v in r.items() if k.startswith("probe_grad_share_") and k.endswith("_trunk")
                     and isinstance(v, (int, float)))
            out.append((i + 1, float(r.get("epoch_seconds") or float("nan")), sh >= 0.5, r.get("n_steps")))
        return out
    on, off, first = [], [], []
    for c in cells:
        ep = epochs(c)
        probed = [e for e in ep if e[2]]
        if probed:
            first.append(probed[0][1])
            on += [e[1] for e in probed[1:]]
        off += [e[1] for e in ep if not e[2] and e[0] > 1]
    held_off = [e[1] for c in held for e in epochs(c) if e[0] > 1]
    med = lambda v: statistics.median(v) if v else None  # noqa: E731
    return {"epoch_seconds_median": {"probe_epoch_after_the_first": med(on), "unprobed_epoch_after_epoch_1": med(off),
                                     "first_probe_epoch": med(first), "held_out_probe_off_after_epoch_1": med(held_off)},
            "n": {"probe_epochs": len(on), "unprobed_epochs": len(off), "first_probe_epochs": len(first),
                  "held_out_epochs": len(held_off)}}


# ------------------------------------------------------------------------------------------------ main
def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cells", nargs="+", required=True, help="scenario directories holding the SPEC's cells")
    ap.add_argument("--out", required=True)
    ap.add_argument("--write-yaml", required=True, help="the v2 file; refused if it exists (written once)")
    ap.add_argument("--skip-stored", action="store_true", help="skip the stored-run replay (information only)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = Path(args.write_yaml)
    if target.exists():
        raise SystemExit(f"{target} exists: the thresholds file is written once")
    roots = [Path(r) for r in args.cells]

    # 1. the healthy list
    all_cells = cell_dirs(roots)
    excluded = {c.name: health(c) for c in all_cells}
    healthy = [c for c in all_cells if not excluded[c.name]]
    excluded = {k: v for k, v in excluded.items() if v}
    folds = sorted({fold_seed(c)[0] for c in healthy})
    seeds = sorted({fold_seed(c)[1] for c in healthy})
    probe_on = all(any(k.startswith("probe_grad_share_") for k in cm.read_rows(c / "metrics.jsonl")[-1])
                   for c in healthy)
    (out / "healthy.json").write_text(json.dumps({"healthy": [c.name for c in healthy], "excluded": excluded,
                                                  "folds": folds, "seeds": seeds, "probe_on": probe_on}, indent=1),
                                      encoding="utf-8")
    print(f"healthy {len(healthy)} of {len(all_cells)}; folds {folds}; seeds {seeds}; probe on {probe_on}")
    if not healthy:
        raise SystemExit("no healthy cell")

    # 2. probe and step values in the --tiny-json format
    records = {c.name: probe_step_record(c) for c in healthy}
    tiny_json = out / "probe_step_values.json"
    tiny_json.write_text(json.dumps(list(records.values()), indent=1), encoding="utf-8")

    # 3. the calibration (the script's functions)
    pool, table, n_runs, derived = calibrate(healthy, len(excluded))
    (out / "calibration_run_statistics.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    (out / "calibration_thresholds.json").write_text(json.dumps(
        {"alpha": cm.ALPHA, "hard_margin": cm.HARD_MARGIN, "n_runs": n_runs, "derived": derived}, indent=1),
        encoding="utf-8")
    tiny = cm.tiny_rule(list(records.values()))
    (out / "calibration_tiny_thresholds.json").write_text(json.dumps(tiny, indent=1), encoding="utf-8")
    raw_yaml = out / "thresholds_v2_raw.yaml"
    cm.build_yaml(derived, tiny, n_runs, raw_yaml)
    raw = raw_yaml.read_text(encoding="utf-8").replace("\r\n", "\n")

    # the CLI on the scenario directory, when the list is every metrics.jsonl under it
    cli = {"ran": False}
    if len(roots) == 1 and not excluded:
        cdir = out / "cli_check"
        cdir.mkdir(exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable, str(WT / "scripts" / "calibrate_monitor.py"), "--runs", str(roots[0]),
                            "--out", str(cdir), "--tiny-json", str(tiny_json), "--write-yaml",
                            str(cdir / "thresholds_cli.yaml")], env=env, capture_output=True, text=True,
                           encoding="utf-8")
        (cdir / "cli_stdout.txt").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr[-4000:], encoding="utf-8")
        cli_text = (cdir / "thresholds_cli.yaml").read_text(encoding="utf-8").replace("\r\n", "\n") \
            if (cdir / "thresholds_cli.yaml").exists() else None
        cli = {"ran": True, "exit": r.returncode, "identical_to_driver": cli_text == raw}
        if cli_text != raw:
            raise SystemExit("the CLI's thresholds file differs from the driver's: see " + str(cdir))
    print("CLI check:", cli)

    # 4. the v2 file
    text, edits = make_v2_text(raw, header_edits(len(healthy), len(folds), len(seeds), probe_on,
                                                 [r.name for r in roots]))
    target.write_bytes(text.encode("utf-8"))
    sha = lf_sha256(target)
    (out / "header_edits.json").write_text(json.dumps(edits, indent=1), encoding="utf-8")
    print("v2 written:", target, "sha256", sha)
    v2 = load_thresholds(target)
    v1 = load_thresholds(V1)
    assert v2.sha256 == sha and v1.sha256 == V1_SHA

    # 5a. in sample, every detector, plus the script's verify_file
    cores2 = {c.name: replay_full(c, v2) for c in healthy}
    in_sample = fired_counts(cores2, ALL_DETECTORS)
    if len(roots) == 1 and not excluded:
        (out / "verify_v2").mkdir(exist_ok=True)
        cm.verify_file(target, roots[0], out / "verify_v2")
    soft_limit = {n: math.floor(cm.ALPHA * in_sample[n]["evaluated"]) for n in ALL_DETECTORS}
    bad = [n for n in ALL_DETECTORS if (v2.spec(n).get("severity") == "hard" and in_sample[n]["fired"] > 0) or
           (v2.spec(n).get("severity") != "hard" and in_sample[n]["fired"] > soft_limit[n])]
    (out / "replay_in_sample.json").write_text(json.dumps(
        {"thresholds_sha256": sha, "counts": in_sample, "soft_limit": soft_limit, "violations": bad}, indent=1),
        encoding="utf-8")
    print("in-sample violations:", bad)
    if bad:
        raise SystemExit("in-sample replay violates the rule: the derivation is wrong (SPEC: stop, no file)")

    # 5b. v1 on the new cells: the live alarms and the replay's agreement with them
    cores1 = {c.name: replay_full(c, v1) for c in healthy}
    live_cmp = [compare_live(c, cores1[c.name]) for c in healthy]
    live_counts = {n: {"evaluated": in_sample[n]["evaluated"],
                       "fired_live": sum(1 for x in live_cmp if n in x["live_fired"])} for n in ALL_DETECTORS}
    (out / "v1_live_vs_replay.json").write_text(json.dumps(
        {"all_equal": all(x["equal"] for x in live_cmp), "cells": live_cmp, "v1_live_counts": live_counts,
         "v1_replay_counts": fired_counts(cores1, ALL_DETECTORS)}, indent=1), encoding="utf-8")
    print("v1 replay reproduces the live alarms:", all(x["equal"] for x in live_cmp))

    # 5c. held out: the 24 funnel cells, epoch detectors from metrics.jsonl
    held = [MAIN_RUNS / "scenarios" / h for h in HELD_OUT]
    held_ok = [h for h in held if (h / "metrics.jsonl").exists() and cm.is_healthy(cm.read_rows(h / "metrics.jsonl"))]
    ho = {}
    for label, th in (("v2", v2), ("v1", v1)):
        cores = {h.name: replay_full(h, th, steps=False, probe=False) for h in held_ok}
        cnt = fired_counts(cores, EPOCH_DETECTORS)
        for n, c in cnt.items():
            c["ci95"] = clopper_pearson(c["fired"], c["evaluated"])
        ho[label] = cnt
    (out / "held_out.json").write_text(json.dumps({"cells": len(held_ok), "of": len(held), "counts": ho}, indent=1),
                                       encoding="utf-8")

    # 5d. information: every healthy stored run, by population (the script's verify_file)
    if not args.skip_stored:
        for sub, th_path in (("stored_v2", target), ("stored_v1", V1)):
            (out / sub).mkdir(exist_ok=True)
            cm.verify_file(th_path, MAIN_RUNS, out / sub)

    # 6. diagnostics
    with tempfile.TemporaryDirectory() as td:
        lo = lofo(healthy, records, v2, Path(td))
    for n, c in lo["counts"].items():
        c["rate"] = c["fired"] / c["evaluated"] if c["evaluated"] else None
        c["flag_over_10pct"] = bool(c["rate"] is not None and c["rate"] > 0.10)
    (out / "lofo.json").write_text(json.dumps(lo, indent=1), encoding="utf-8")
    pos = probe_order_statistic(healthy)
    (out / "probe_order_statistic.json").write_text(json.dumps(pos, indent=1), encoding="utf-8")
    pc = probe_cost(healthy, held_ok)
    (out / "probe_cost.json").write_text(json.dumps(pc, indent=1), encoding="utf-8")

    # the summary table
    stats = {}
    for n in ALL_DETECTORS:
        if n in derived and derived[n].get("threshold") is not None:
            stats[n] = (derived[n]["min"], derived[n]["median"], derived[n]["max"], derived[n]["n_runs"], "runs")
        elif n in tiny:
            stats[n] = (tiny[n]["observed"][0], None, tiny[n]["observed"][1], tiny[n]["n"], "values")
        else:
            stats[n] = (None, None, None, 0, "-")
    fmt = lambda x: "-" if x is None else ("%.4g" % x)  # noqa: E731
    L = [f"v2 sha256 {sha}; v1 sha256 {V1_SHA}", f"healthy cells {len(healthy)} (folds {folds}, seeds {seeds}); "
         f"excluded {len(excluded)}", "",
         "| detector | sev | op | v1 | v2 | healthy min | median | max | n | v2 in sample | v1 live (new cells) | "
         "held out v2 | held out v1 | LOFO v2 |", "|" + "---|" * 14]
    for n in ALL_DETECTORS:
        s2, s1 = v2.spec(n), v1.spec(n)
        mn, md, mx, nn, unit = stats[n]
        ins, liv = in_sample[n], live_counts[n]
        h2, h1 = ho["v2"].get(n), ho["v1"].get(n)
        lc = lo["counts"][n]
        cell = lambda c: "n/a" if not c or not c["evaluated"] else f"{c['fired']}/{c['evaluated']}"  # noqa: E731
        L.append(f"| {n} | {s2.get('severity')} | {s2.get('op')} | {s1.get('threshold'):g} | {s2.get('threshold'):g} | "
                 f"{fmt(mn)} | {fmt(md)} | {fmt(mx)} | {nn} {unit} | {cell(ins)} | "
                 f"{liv['fired_live']}/{liv['evaluated'] or len(healthy)} | {cell(h2)} | {cell(h1)} | {cell(lc)} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
