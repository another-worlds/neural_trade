"""NT-357: v3 against its rule, its false-alarm counts per layout, and the injected overfit (CPU, no training).

Every rule is ``scripts/calibrate_monitor.py``'s own function (``layout_runs``, ``per_run_worst``, ``layout_rule``,
``run_context``, ``replay``, ``is_healthy``); this driver chooses the runs (runs/impl_logs/nt-357/target.txt) and
compares:

1. The file: v3 is v2 plus ``layout_thresholds`` on gap_growth and val_far_below_baseline (every other entry, the
   cadence and the switches equal); each such detector's top-level threshold is the largest of its layout values.
2. The rule: per layout, the calibration runs' per-run worst values give the thresholds the file holds (reference:
   every healthy stored run on the layout in this checkout; binance_timed: NT-333's 18 cells, each of which must be
   on that layout).
3. The false alarms (criterion 2), replayed with each run's layout as the live callback finds it: per detector, the runs
   that evaluate it and the runs on which it fires at any epoch; the target is at most floor(0.05 n) on the 18 cells
   (steps and probe statistics included, as calibrate_v2.py replayed them) and on every healthy stored reference run.
   Information beside it: every healthy Binance timed run, the 24 held-out funnel cells, every other healthy stored
   run (no listed layout: v3 must fire exactly where v2 does), and v2 on the reference runs.
4. The injected overfits (criterion 1): each run under ``--injected``, replayed with v3 and with v2; its live alarms;
   and the same trajectory cut where the default early stopping (EARLY 6) would have stopped it.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-357/calibrate_v3.py \\
        --out runs/impl_logs/nt-357/calibration --injected runs/impl_logs/nt-357/inject
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent            # runs/impl_logs/nt-357
WT = HERE.parents[2]                              # the checkout root
sys.path.insert(0, str(WT / "scripts"))
import calibrate_monitor as cm  # noqa: E402
from neural_trade.training.monitor import (  # noqa: E402
    ALL_DETECTORS, EPOCH_DETECTORS, HardAlarmError, MonitorCore, Thresholds, load_thresholds)

V3_SHA = "4c9987b31555d55334ec36a4c502b426d1d60dd32ee893f5ec96cc309c1db34d"
OVERFIT = ("gap_growth", "val_far_below_baseline")
RUNS = WT / "runs"
CELLS_ROOT = RUNS / "scenarios" / "monitor_v2_noprobe"
CELLS_LIST = RUNS / "experiments" / "monitor_v2" / "calibration" / "healthy.json"
DEFAULT_EARLY = 6
HELD_OUT_SCENARIOS = ("funnel_night_v1_screen", "funnel_night_v1_confirm")
#: the reference layout's calibration runs, frozen at the first run of this driver (see calibration_runs)
REFERENCE_LIST = HERE / "calibration" / "reference_runs.json"


def jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rel(p: Path) -> str:
    return str(p.relative_to(RUNS)).replace("\\", "/")


# ------------------------------------------------------------------------------------------------ 1. the file
def check_file(v2: Thresholds, v3: Thresholds) -> Dict[str, Any]:
    problems = []
    for key in ("enabled", "every_steps", "probe_samples", "max_alarms_per_detector"):
        if v2.data.get(key) != v3.data.get(key):
            problems.append(f"{key}: v2 {v2.data.get(key)!r}, v3 {v3.data.get(key)!r}")
    with_layouts = []
    for n in ALL_DETECTORS:
        s2, s3 = v2.spec(n), v3.spec(n)
        by = s3.pop("layout_thresholds", None)
        if s2 != s3:
            problems.append(f"{n}: the entry differs from v2's apart from layout_thresholds")
        if by:
            with_layouts.append(n)
            top = max(by.values()) if s3["op"] == "gt" else min(by.values())
            if s3["threshold"] != top:
                problems.append(f"{n}: top-level threshold {s3['threshold']} is not the outermost layout value {top}")
            if set(by) - set(v3.layouts):
                problems.append(f"{n}: layout_thresholds name layouts the file does not define: {set(by) - set(v3.layouts)}")
    if sorted(with_layouts) != sorted(OVERFIT):
        problems.append(f"layout thresholds on {with_layouts}, expected {list(OVERFIT)}")
    return {"v2_sha256": v2.sha256, "v3_sha256": v3.sha256, "v3_version": v3.version, "layouts": list(v3.layouts),
            "detectors_with_layout_thresholds": with_layouts, "problems": problems}


# ------------------------------------------------------------------------------------------------ 2. the rule
def calibration_runs(v3: Thresholds) -> Dict[str, List[Path]]:
    """The two layouts' calibration runs, and every healthy stored run by layout with the injected runs left out.

    reference: the healthy stored runs on the layout at the pre-registration (target.txt), frozen in
    ``REFERENCE_LIST`` the first time this runs; a later stored run on the layout (an injected one, a new notebook
    run) does not join it, and a listed run that is gone or no longer on the layout is a problem. binance_timed: the
    18 cells of v2's calibration list."""
    by_layout = {lay: [r for r in runs if not injected_run(r)] for lay, runs in cm.layout_runs(RUNS, v3).items()}
    names = json.loads(CELLS_LIST.read_text(encoding="utf-8"))["healthy"]
    cells = [CELLS_ROOT / n for n in names]
    if not REFERENCE_LIST.is_file():
        REFERENCE_LIST.parent.mkdir(parents=True, exist_ok=True)
        REFERENCE_LIST.write_text(json.dumps({"layout": "reference", "rule": "every healthy stored run on the layout "
                                              "at the pre-registration (runs/impl_logs/nt-357/target.txt), injected "
                                              "runs excluded", "runs": [rel(r) for r in by_layout.get("reference", [])]},
                                             indent=1), encoding="utf-8")
    ref = [RUNS / r for r in json.loads(REFERENCE_LIST.read_text(encoding="utf-8"))["runs"]]
    return {"reference": ref, "binance_timed": cells}, by_layout


def injected_run(run: Path) -> bool:
    """A run that carries an injected defect (its meta.json tags say so): never a healthy calibration run."""
    try:
        tags = json.loads((run / "meta.json").read_text(encoding="utf-8")).get("tags") or []
    except (OSError, ValueError):
        return False
    return "injected-overfit" in tags


def check_rule(v3: Thresholds, cal: Dict[str, List[Path]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"layouts": {}, "problems": []}
    for lay, runs in cal.items():
        gone = [rel(r) for r in runs if not (r / "metrics.jsonl").is_file()]
        if gone:
            out["problems"].append(f"{lay}: calibration runs missing: {gone}")
            runs = [r for r in runs if (r / "metrics.jsonl").is_file()]
        off = [rel(r) for r in runs if cm.run_context(r, thresholds=v3).get("layout") != lay
               or not cm.is_healthy(cm.read_rows(r / "metrics.jsonl")) or injected_run(r)]
        if off:
            out["problems"].append(f"{lay}: calibration runs not healthy runs on the layout: {off}")
        rule = cm.layout_rule(cm.per_run_worst(runs))
        for n, r in rule.items():
            want = v3.spec(n, layout=lay)["threshold"]
            r["file"] = want
            r["equal"] = r["threshold"] == want
            if not r["equal"]:
                out["problems"].append(f"{lay} {n}: the rule gives {r['threshold']}, the file holds {want}")
        out["layouts"][lay] = {"runs": len(runs), "rule": rule}
    return out


# ------------------------------------------------------------------------------------------------ 3. replays
def replay_epochs(run: Path, th: Thresholds, rows: Optional[List[Dict[str, Any]]] = None) -> MonitorCore:
    """The epoch rows of metrics.jsonl through MonitorCore with the run's context and layout (a hard alarm ends it)."""
    core = MonitorCore(th, cm.run_context(run, thresholds=th))
    try:
        for r in (cm.read_rows(run / "metrics.jsonl") if rows is None else rows):
            core.observe_epoch(r)
    except HardAlarmError:
        pass
    return core


def replay_full(run: Path, th: Thresholds) -> MonitorCore:
    """As the live callback fed it: each epoch's window losses (steps.jsonl), then the epoch row with that epoch's
    probe statistics (probe.jsonl); calibrate_v2.py's replay_full with the layout in the context."""
    probe = {int(p["epoch"]): dict(p.get("stats") or {}) for p in jsonl(run / "probe.jsonl")}
    steps: Dict[int, List[Dict[str, Any]]] = {}
    for s in jsonl(run / "steps.jsonl"):
        steps.setdefault(int(s["epoch"]), []).append(s)
    core = MonitorCore(th, cm.run_context(run, thresholds=th))
    batches = 0
    try:
        for r in cm.read_rows(run / "metrics.jsonl"):
            e = int(r.get("epoch", -1))
            for s in steps.get(e, []):
                if s.get("loss") is not None:
                    core.observe_window_loss(int(s["step"]), float(s["loss"]))
            batches += int(r.get("n_steps") or 0)
            core.step = batches
            core.observe_epoch({**r, **probe.get(e, {})})
    except HardAlarmError:
        pass
    return core


def counts(cores: Dict[str, MonitorCore], names) -> Dict[str, Dict[str, Any]]:
    out = {}
    for n in names:
        ev = [k for k, c in cores.items() if c.values.get(n) or c.step_values.get(n) or n in c.fired]
        fi = [k for k in ev if n in cores[k].fired]
        out[n] = {"evaluated": len(ev), "fired": len(fi), "limit": int(math.floor(cm.ALPHA * len(ev))),
                  "runs_fired": fi}
    return out


def false_alarms(v2: Thresholds, v3: Thresholds, cal, by_layout) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    cells = cal["binance_timed"]
    res["binance_timed_18_cells_v3"] = counts({rel(c): replay_full(c, v3) for c in cells}, ALL_DETECTORS)
    ref = cal["reference"]
    res["reference_all_healthy_v3"] = counts({rel(r): replay_epochs(r, v3) for r in ref}, EPOCH_DETECTORS)
    res["reference_all_healthy_v2"] = counts({rel(r): replay_epochs(r, v2) for r in ref}, EPOCH_DETECTORS)
    res["binance_timed_all_healthy_v3"] = counts({rel(r): replay_epochs(r, v3)
                                                  for r in by_layout.get("binance_timed", [])}, OVERFIT)
    held = [r for r in by_layout.get("binance_timed", []) if r.parent.name in HELD_OUT_SCENARIOS
            and "hygiene" in r.name]
    res["binance_timed_held_out_funnel_hygiene_v3"] = counts({rel(r): replay_epochs(r, v3) for r in held}, OVERFIT)
    # every other healthy stored run: no listed layout, so v3 must fire exactly where v2 does
    listed = {p for runs in by_layout.values() for p in runs}
    other = [p.parent for p in sorted(RUNS.rglob("metrics.jsonl"))
             if p.parent not in listed and not injected_run(p.parent) and cm.is_healthy(cm.read_rows(p))]
    res["reference_healthy_now_not_in_the_list"] = [rel(r) for r in by_layout.get("reference", [])
                                                    if r not in set(ref)]
    diff = []
    for r in other:
        c2, c3 = replay_epochs(r, v2), replay_epochs(r, v3)
        if c3.layout is not None or sorted(c2.fired.items()) != sorted(c3.fired.items()):
            diff.append({"run": rel(r), "layout": c3.layout, "v2": c2.fired, "v3": c3.fired})
    res["other_layouts"] = {"runs": len(other), "v3_differs_from_v2": diff}
    return res


# ------------------------------------------------------------------------------------------------ 4. injected runs
def early_stop_epochs(val_losses: List[float], patience: int) -> int:
    """How many epochs Keras's EarlyStopping (val_loss, min_delta 0) with this patience would have run."""
    best, wait = float("inf"), 0
    for i, v in enumerate(val_losses):
        if v < best:
            best, wait = v, 0
        else:
            wait += 1
            if wait >= patience:
                return i + 1
    return len(val_losses)


def injected(root: Path, v2: Thresholds, v3: Thresholds) -> List[Dict[str, Any]]:
    out = []
    for run in sorted(p.parent for p in root.rglob("metrics.jsonl")):
        rows = cm.read_rows(run / "metrics.jsonl")
        rec: Dict[str, Any] = {"run": rel(run), "epochs": len(rows), "healthy": cm.is_healthy(rows),
                               "injection": json.loads((run / "injection.json").read_text(encoding="utf-8"))
                               if (run / "injection.json").is_file() else None,
                               "monitor_json": json.loads((run / "monitor.json").read_text(encoding="utf-8"))
                               if (run / "monitor.json").is_file() else None}
        live = [a for a in jsonl(run / "alarms.jsonl") if a.get("severity") in ("soft", "hard")]
        rec["live_alarms"] = [{k: a.get(k) for k in ("detector", "severity", "epoch", "value", "threshold", "detail")}
                              for a in live]
        for label, th in (("v3", v3), ("v2", v2)):
            core = replay_epochs(run, th)
            first = {n: min((a.epoch for a in core.log.alarms if a.detector == n and a.severity in ("soft", "hard")),
                            default=None) for n in OVERFIT}
            rec[label] = {"layout": core.layout, "fired": core.fired,
                          "thresholds": {n: th.spec(n, layout=core.layout)["threshold"] for n in OVERFIT},
                          "worst": {n: max(core.values[n]) if core.values.get(n) else None for n in OVERFIT},
                          "first_firing_epoch": first}
        n_es = early_stop_epochs([float(r["val_loss"]) for r in rows], DEFAULT_EARLY)
        cut = replay_epochs(run, v3, rows[:n_es])
        rec["default_early_stop"] = {"epochs": n_es, "best_epoch": min(range(len(rows)), key=lambda i: rows[i]["val_loss"]) + 1
                                     if rows else None, "fired_v3": cut.fired,
                                     "worst_v3": {n: max(cut.values[n]) if cut.values.get(n) else None for n in OVERFIT}}
        rec["per_epoch"] = [{"epoch": i + 1, "loss": r.get("loss"), "val_loss": r.get("val_loss")} for i, r in enumerate(rows)]
        core3 = replay_epochs(run, v3)
        rec["values_v3"] = {n: core3.values.get(n, []) for n in OVERFIT}
        live_set = {a["detector"] for a in live}
        rec["live_equals_replay_v3"] = sorted(live_set) == sorted(core3.fired)
        out.append(rec)
    return out


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--injected", default=None, help="the parent directory of the injected runs")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    v2, v3 = load_thresholds("v2"), load_thresholds("v3")
    assert v3.sha256 == V3_SHA == lf_sha256(WT / "configs" / "monitor_thresholds_v3.yaml"), v3.sha256
    (HERE / "thresholds_v3.sha256").write_text(f"{V3_SHA}  configs/monitor_thresholds_v3.yaml (LF-normalised)\n",
                                               encoding="utf-8")

    f = check_file(v2, v3)
    (out / "file_check.json").write_text(json.dumps(f, indent=1), encoding="utf-8")
    print("file check problems:", f["problems"])

    cal, by_layout = calibration_runs(v3)
    rule = check_rule(v3, cal)
    (out / "rule_check.json").write_text(json.dumps(rule, indent=1), encoding="utf-8")
    print("rule check problems:", rule["problems"])

    fa = false_alarms(v2, v3, cal, by_layout)
    (out / "false_alarms.json").write_text(json.dumps(fa, indent=1), encoding="utf-8")
    # the target (target.txt): the two overfitting detectors, whose thresholds v3 changes, on the 18 cells and on every
    # healthy stored reference run; every other detector is v2's entry (its rates there are information below)
    viol = []
    for key in ("binance_timed_18_cells_v3", "reference_all_healthy_v3"):
        for n in OVERFIT:
            c = fa[key][n]
            if c["fired"] > c["limit"]:
                viol.append((key, n, c["fired"], c["evaluated"]))
    print("false-alarm target violations:", viol)
    print("other layouts: v3 differs from v2 on", len(fa["other_layouts"]["v3_differs_from_v2"]), "of",
          fa["other_layouts"]["runs"])

    inj = injected(Path(args.injected).resolve(), v2, v3) if args.injected else []
    (out / "injected.json").write_text(json.dumps(inj, indent=1), encoding="utf-8")

    def cell(c):
        return f"{c['fired']}/{c['evaluated']} (limit {c['limit']})"
    L = [f"v3 sha256 {v3.sha256}; v2 sha256 {v2.sha256}", f"file check problems: {f['problems']}",
         f"rule check problems: {rule['problems']}", f"false-alarm target violations: {viol}", "",
         "Per-layout rule (structural bound; order statistic; n; k; threshold; file):"]
    for lay, d in rule["layouts"].items():
        for n, r in d["rule"].items():
            q = "-" if r["order_statistic"] is None else "%.4g" % r["order_statistic"]
            L.append(f"  {lay} {n}: {r['structural']:g}; {q}; n={r['n_runs']}; k={r['k']}; "
                     f"{r['threshold']:g} ({r['binds']} binds); file {r['file']:g}")
    L += ["", "False alarms (fired / evaluated; limit floor(0.05 n)):"]
    for key in ("binance_timed_18_cells_v3", "reference_all_healthy_v3", "reference_all_healthy_v2",
                "binance_timed_all_healthy_v3", "binance_timed_held_out_funnel_hygiene_v3"):
        L.append(f"  {key}: " + "; ".join(f"{n} {cell(fa[key][n])}" for n in OVERFIT))
    L.append(f"  other layouts: {fa['other_layouts']['runs']} healthy runs, v3 differs from v2 on "
             f"{len(fa['other_layouts']['v3_differs_from_v2'])}")
    L.append("  every detector, information (v3 = v2 for all but the two above): "
             + "; ".join(f"{key}: " + ", ".join(f"{n} {c['fired']}/{c['evaluated']}" for n, c in fa[key].items()
                                               if c["fired"])
                         for key in ("binance_timed_18_cells_v3", "reference_all_healthy_v3")))
    for r in inj:
        L += ["", f"Injected: {r['run']} ({r['epochs']} epochs, healthy {r['healthy']}): {r['injection']}",
              f"  v3 layout {r['v3']['layout']}, thresholds {r['v3']['thresholds']}, fired {r['v3']['fired']}, "
              f"worst {r['v3']['worst']}, first firing epoch {r['v3']['first_firing_epoch']}",
              f"  v2 fired {r['v2']['fired']}, worst {r['v2']['worst']}",
              f"  live alarms {[(a['detector'], a['epoch'], a['value']) for a in r['live_alarms']]}; "
              f"live equals the v3 replay: {r['live_equals_replay_v3']}",
              f"  default early stopping (EARLY {DEFAULT_EARLY}) would have run {r['default_early_stop']['epochs']} "
              f"epochs (best epoch {r['default_early_stop']['best_epoch']}): v3 fired {r['default_early_stop']['fired_v3']}, "
              f"worst {r['default_early_stop']['worst_v3']}"]
    (out / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 1 if (f["problems"] or rule["problems"] or viol) else 0


if __name__ == "__main__":
    sys.exit(main())
