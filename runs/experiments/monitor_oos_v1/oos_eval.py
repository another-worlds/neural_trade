"""monitor_oos_v1 (NT-370): the held-out cells against v2, v3 and v4 (SPEC "Analysis"; CPU only, after the GPU cells).

1. The held-out healthy list (SPEC "Populations" and "The held-out cells"): result.json done; metrics.jsonl passes
   ``calibrate_monitor.is_healthy``; the default network; on its scenario's layout; monitor.json with v2's sha256 and
   mode soft; steps.jsonl and probe.jsonl present with no non-finite record. An alarm never excludes a cell.
2. Replay every healthy cell in soft mode for v2, v3 and v4, in the layout its stored config is on.
3. Live check: v2's replay reproduces each cell's alarms.jsonl.
4. Per (file, layout, detector): m, y, y/m, Clopper-Pearson 95%, p = P(Binomial(m, alpha) >= y) with alpha 0.05 (soft)
   or 0.01 (hard); within budget iff p >= 0.05, else over budget (the rate restated as y/m with its interval). Reference:
   the folds with a fire beside it.
5. Information: the beta-binomial tails of the two rank detectors on binance_timed, the margins (each detector's held-out
   worst values against each file's threshold), the share of cells with any soft alarm, p_up_collapsed's minima.
6. The SPEC's recommendation rule for the trainer's default.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/experiments/monitor_oos_v1/oos_eval.py \\
        --store runs --out runs/experiments/monitor_oos_v1/oos
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oos_lib as L  # noqa: E402
from oos_lib import cm  # noqa: E402
from neural_trade.training.monitor import ALL_DETECTORS, FROZEN_SHA256, load_thresholds  # noqa: E402

LAYOUT_OF = {"monitor_oos_v1_bt_h1": "binance_timed", "monitor_oos_v1_bt_h2": "binance_timed",
             "monitor_oos_v1_ref_s11": "reference", "monitor_oos_v1_ref_s12": "reference",
             "monitor_oos_v1_ref_s13": "reference", "monitor_oos_v1_ref_s14": "reference"}
FILES = ("v2", "v3", "v4")
#: the predictive distributions of the two rank detectors on binance_timed (SPEC "Analysis" 6): (a, b) of BetaBin(m, a, b)
PREDICTIVE = {"v2": {"runs": (1, 18), "windows": (1, 9)}, "v3": {"runs": (1, 18), "windows": (1, 9)},
              "v4": {"runs": (1, 42), "windows": (1, 23)}}


def health(cell: Path, layout: str, v3) -> List[str]:
    why = []
    res = cell / "result.json"
    if not res.exists():
        why.append("no result.json")
    elif json.loads(res.read_text(encoding="utf-8")).get("status") != "done":
        why.append("result.json not done")
    m = cell / "metrics.jsonl"
    if not m.exists() or not cm.is_healthy(cm.read_rows(m)):
        why.append("metrics.jsonl fails is_healthy")
    if not L.network_is_bundle(cell):
        why.append("not the default network")
    if cm.run_context(cell, thresholds=v3).get("layout") != layout:
        why.append(f"not on the {layout} layout")
    mon = cell / "monitor.json"
    if not mon.exists():
        why.append("no monitor.json")
    else:
        j = json.loads(mon.read_text(encoding="utf-8"))
        if j.get("thresholds_sha256") != FROZEN_SHA256["v2"]:
            why.append(f"live thresholds {j.get('thresholds_sha256')} are not v2")
        if j.get("mode") != "soft":
            why.append(f"live mode {j.get('mode')!r}, not soft")
    for name in ("steps.jsonl", "probe.jsonl"):
        p = cell / name
        if not p.exists():
            why.append(f"no {name}")
        elif any("nonfinite" in r for r in L.jsonl(p)):
            why.append(f"{name} records a non-finite value")
    return why


def compare_live(cell: Path, core) -> Dict[str, Any]:
    """v2's soft replay against the cell's live alarms.jsonl: the records written (at most max_alarms_per_detector per
    detector; a skipped record once) must agree in detector, severity, epoch, step and value."""
    live = L.jsonl(cell / "alarms.jsonl")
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
                          (x[1] is not None and y[1] is not None and math.isclose(x[1], y[1], rel_tol=1e-9, abs_tol=0)))
        for x, y in zip(lv, rp))
    return {"cell": cell.name, "live_records": len(lv), "replay_records": len(rp), "equal": same,
            "live_fired": sorted({a["detector"] for a in live if a["severity"] in ("soft", "hard")}),
            "replay_fired": sorted(core.fired)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--store", required=True, help="the run store holding the held-out scenarios")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    store = Path(args.store)
    v4_path = L.WT / "configs" / "monitor_thresholds_v4.yaml"
    v4_sha = (HERE / "thresholds_v4.sha256").read_text(encoding="utf-8").split()[0]
    th = {"v2": load_thresholds("v2"), "v3": load_thresholds("v3"), "v4": load_thresholds(v4_path)}
    assert th["v2"].sha256 == FROZEN_SHA256["v2"] and th["v3"].sha256 == FROZEN_SHA256["v3"]
    if th["v4"].sha256 != v4_sha:
        raise SystemExit(f"v4's bytes are not the frozen ones: {th['v4'].sha256} != {v4_sha}")

    # 1. the held-out cells
    cells: List[Dict[str, Any]] = []
    for scen, layout in LAYOUT_OF.items():
        root = store / "scenarios" / scen
        dirs = sorted({p.parent for p in root.glob("*/result.json")} | {p.parent for p in root.glob("*/metrics.jsonl")},
                      key=lambda p: p.name) if root.exists() else []
        for d in dirs:
            why = health(d, layout, th["v3"])
            rec = {"scenario": scen, "layout": layout, "run_id": d.name, "path": str(d), "unhealthy": why}
            if not why:
                rec.update(L.window_of(d))
                rec["seed"] = L.fold_seed(d)[1]
            cells.append(rec)
    healthy = [c for c in cells if not c["unhealthy"]]
    (out / "held_out_cells.json").write_text(json.dumps(cells, indent=1), encoding="utf-8")
    print(f"held-out cells: {len(cells)}, healthy {len(healthy)}; unhealthy: "
          f"{[(c['run_id'], c['unhealthy']) for c in cells if c['unhealthy']]}")

    # 2-3. replay and the live check
    cores = {f: {} for f in FILES}
    for c in healthy:
        d = Path(c["path"])
        for f in FILES:
            cores[f][c["run_id"]] = L.replay(d, th[f], mode="soft")
    live = [compare_live(Path(c["path"]), cores["v2"][c["run_id"]]) for c in healthy]
    unverified = sorted({n for x in live if not x["equal"] for n in set(x["live_fired"]) ^ set(x["replay_fired"])})
    (out / "live_vs_replay_v2.json").write_text(json.dumps(
        {"all_equal": all(x["equal"] for x in live), "cells": live, "unverified_detectors": unverified}, indent=1),
        encoding="utf-8")
    print("v2 replay reproduces the live alarms:", all(x["equal"] for x in live), "unverified:", unverified)

    # 4-5. the tests and the information
    results: Dict[str, Any] = {}
    lines = []
    for f in FILES:
        for layout in ("binance_timed", "reference"):
            sel = [c for c in healthy if c["layout"] == layout]
            for name, info in ALL_DETECTORS.items():
                ev = [c for c in sel if L.evaluated(cores[f][c["run_id"]], name)]
                fi = [c for c in ev if name in cores[f][c["run_id"]].fired]
                m, y = len(ev), len(fi)
                alpha = L.ALPHA_HARD if name in L.HARD else L.ALPHA
                p = L.binom_p(y, m, alpha) if m else None
                thr = th[f].spec(name, layout=layout if th[f].layouts else None).get("threshold")
                worsts = [L.worst(cores[f][c["run_id"]], name) for c in ev]
                worsts = [w for w in worsts if w is not None]
                rec = {"file": f, "layout": layout, "detector": name, "severity": th[f].spec(name).get("severity"),
                       "op": info.op, "threshold": thr, "alpha": alpha, "m": m, "y": y,
                       "rate": y / m if m else None, "ci95": L.clopper_pearson(y, m),
                       "p_binomial": p, "verdict": None if not m else ("within budget" if p >= 0.05 else "over budget"),
                       "cells_fired": [c["run_id"] for c in fi],
                       "folds_with_fire": sorted({c["fold"] for c in fi}),
                       "folds_evaluated": sorted({c["fold"] for c in ev}),
                       "worst_min": min(worsts) if worsts else None,
                       "worst_median": statistics.median(worsts) if worsts else None,
                       "worst_max": max(worsts) if worsts else None}
                if layout == "binance_timed" and name in L.RANK and m:
                    rec["predictive_tail"] = {k: L.betabin_tail(y, m, a, b) for k, (a, b) in PREDICTIVE[f].items()}
                results[f"{f}|{layout}|{name}"] = rec
        for layout in ("binance_timed", "reference"):
            sel = [c for c in healthy if c["layout"] == layout]
            anyf = [c for c in sel if any(cores[f][c["run_id"]].fired)]
            results[f"{f}|{layout}|any_alarm"] = {"cells": len(sel), "with_any_alarm": len(anyf),
                                                 "ci95": L.clopper_pearson(len(anyf), len(sel)),
                                                 "cells_fired": {c["run_id"]: sorted(cores[f][c["run_id"]].fired)
                                                                 for c in anyf}}
    # the recommendation rule
    over = {f: sorted(f"{r['detector']}@{r['layout']}" for r in results.values()
                      if r.get("file") == f and r.get("verdict") == "over budget") for f in FILES}
    clean = [f for f in FILES if not over[f]]
    rec_file = clean[-1] if clean else sorted(FILES, key=lambda f: (len(over[f]), -FILES.index(f)))[0]
    results["recommendation"] = {"over_budget_pairs": over, "recommended": rec_file,
                                 "rule": "the newest file with no over-budget (detector, layout) pair; else the fewest, "
                                         "ties to the newer"}
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    # the summary
    by_layout = {lay: [c for c in healthy if c["layout"] == lay] for lay in ("binance_timed", "reference")}
    lines += [f"held-out healthy cells: binance_timed {len(by_layout['binance_timed'])}, reference "
              f"{len(by_layout['reference'])} (of {len(cells)} run); v4 sha256 {th['v4'].sha256}",
              f"v2's replay reproduces the live alarms on every cell: {all(x['equal'] for x in live)}", ""]
    fmt = lambda x: "-" if x is None else ("%.4g" % x)  # noqa: E731
    for layout in ("binance_timed", "reference"):
        lines += [f"## {layout}", "", "| detector | sev | alpha | v2 thr | v2 y/m | v3 thr | v3 y/m | v4 thr | v4 y/m | "
                  "95% CI (v4) | p (v4) | verdict v2 / v3 / v4 | held-out worst min-median-max |", "|" + "---|" * 13]
        for name in ALL_DETECTORS:
            r2, r3, r4 = (results[f"{f}|{layout}|{name}"] for f in FILES)
            frac = lambda r: "n/a" if not r["m"] else f"{r['y']}/{r['m']}"  # noqa: E731
            ci = "-" if not r4["m"] else f"{100 * r4['ci95'][0]:.1f}-{100 * r4['ci95'][1]:.1f}%"
            verd = " / ".join("n/a" if r["verdict"] is None else ("ok" if r["verdict"] == "within budget" else "OVER")
                              for r in (r2, r3, r4))
            lines.append(f"| {name} | {r4['severity']} | {r4['alpha']:g} | {fmt(r2['threshold'])} | {frac(r2)} | "
                         f"{fmt(r3['threshold'])} | {frac(r3)} | {fmt(r4['threshold'])} | {frac(r4)} | {ci} | "
                         f"{fmt(r4['p_binomial'])} | {verd} | {fmt(r4['worst_min'])}-{fmt(r4['worst_median'])}-"
                         f"{fmt(r4['worst_max'])} |")
        for f in FILES:
            a = results[f"{f}|{layout}|any_alarm"]
            lines.append(f"\n{f}: cells with any alarm {a['with_any_alarm']}/{a['cells']}: {a['cells_fired']}")
        lines.append("")
    for f in FILES:
        for name in L.RANK:
            r = results[f"{f}|binance_timed|{name}"]
            if r.get("predictive_tail"):
                lines.append(f"- predictive tail {f} {name}: y={r['y']} of m={r['m']}: "
                             + ", ".join(f"{k} {v:.3f}" for k, v in r["predictive_tail"].items()))
    lines += ["", f"over-budget pairs: {over}", f"recommended by the SPEC's rule: {rec_file}"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
