"""monitor_oos_v1 (NT-370): v4 = v3 with the Binance timed overfitting thresholds set by the SPEC's rule R_W.

CPU only, no training, run BEFORE any held-out cell is read (SPEC "v4"). Steps:

1. The 42 calibration cells (SPEC appendix A, the main checkout's runs/): each must be healthy (result.json done,
   ``calibrate_monitor.is_healthy``) and the default network on the Binance timed layout (v3's layout match).
2. Each cell's run statistic per epoch detector (``calibrate_monitor.replay`` / ``run_statistic``, as v1-v3), its window
   (grid, fold) and period; each window's statistic (the most extreme over its runs).
3. R_W for gap_growth and val_far_below_baseline (structural bounds: ``calibrate_monitor.LAYOUT_STRUCTURAL``).
4. The v4 text: a new header, then v3's body with exactly three substitutions (``version``, the two binance_timed
   layout_thresholds); the body is checked against v3's byte for byte with the substitutions reversed.
5. In sample, before writing: v4 replayed on the 42 cells (soft mode; probe and step files where the cell has them)
   fires no detector on any cell. A failure stops here and no file is written.
6. Write v4 (refused if it exists), its sha256 (LF bytes), and the calibration outputs; information: leave one window
   out, leave one period out, the variance shares, R_W on every other epoch detector, the log-normal bound.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/experiments/monitor_oos_v1/calibrate_v4.py \\
        --out runs/experiments/monitor_oos_v1/calibration --write-yaml configs/monitor_thresholds_v4.yaml
"""
from __future__ import annotations

import argparse
import hashlib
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
from neural_trade.training.monitor import (  # noqa: E402
    ALL_DETECTORS, EPOCH_DETECTORS, Thresholds, load_thresholds)
import yaml  # noqa: E402

V3 = L.WT / "configs" / "monitor_thresholds_v3.yaml"
V3_SHA = "4c9987b31555d55334ec36a4c502b426d1d60dd32ee893f5ec96cc309c1db34d"
LAYOUT = "binance_timed"


def body_substitutions(v3_body: str, new: Dict[str, float]) -> List[tuple]:
    old_g = '    layout_thresholds: {"reference": 0.5, "binance_timed": 1.868}\n'
    old_v = '    layout_thresholds: {"reference": 0.25, "binance_timed": 0.5401}\n'
    return [("version: 3\n", "version: 4\n", 1),
            (old_g, '    layout_thresholds: {"reference": 0.5, "binance_timed": %s}\n' % fmt(new["gap_growth"]), 1),
            (old_v, '    layout_thresholds: {"reference": 0.25, "binance_timed": %s}\n'
             % fmt(new["val_far_below_baseline"]), 1)]


def fmt(x: float) -> str:
    return "%g" % x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--write-yaml", required=True, help="the v4 file; refused if it exists (written once)")
    ap.add_argument("--sha-out", default=str(HERE / "thresholds_v4.sha256"), help="where the sha256 record goes")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = Path(args.write_yaml)
    if target.exists():
        raise SystemExit(f"{target} exists: the thresholds file is written once")
    v3 = load_thresholds(V3)
    if v3.sha256 != V3_SHA:
        raise SystemExit(f"v3's bytes changed: {v3.sha256}")

    # 1. the calibration cells
    cells = [L.MAIN_RUNS / c for c in L.CALIBRATION]
    bad = {}
    for c in cells:
        why = []
        res = c / "result.json"
        if not res.exists() or json.loads(res.read_text(encoding="utf-8")).get("status") != "done":
            why.append("result.json not done")
        if not cm.is_healthy(cm.read_rows(c / "metrics.jsonl")):
            why.append("not is_healthy")
        if not L.network_is_bundle(c):
            why.append("not the default network")
        if cm.run_context(c, thresholds=v3).get("layout") != LAYOUT:
            why.append("not on the binance_timed layout")
        if why:
            bad[c.name] = why
    if bad:
        raise SystemExit(f"calibration cells fail the SPEC's rule: {bad}")
    print(f"calibration cells: {len(cells)}, all healthy, default network, binance_timed")

    # 2. run statistics, windows, periods
    table: List[Dict[str, Any]] = []
    for c in cells:
        values = cm.replay(cm.read_rows(c / "metrics.jsonl"), cm.run_context(c))
        rec = {"run": c.name, **L.window_of(c), "seed": L.fold_seed(c)[1]}
        for name in EPOCH_DETECTORS:
            st = cm.run_statistic(values, name)
            if st is not None:
                rec[name] = st
        table.append(rec)
    windows = sorted({r["window"] for r in table})
    periods = sorted({r["period"] for r in table})
    print(f"windows {len(windows)}, periods {len(periods)}")
    (out / "calibration_run_statistics.json").write_text(json.dumps(table, indent=1), encoding="utf-8")

    def window_values(name, rows):
        op = EPOCH_DETECTORS[name].op
        by: Dict[str, List[float]] = {}
        for r in rows:
            if name in r:
                by.setdefault(r["window"], []).append(r[name])
        return {w: (max(v) if op == "gt" else min(v)) for w, v in by.items()}

    # 3. R_W for the two rank detectors
    rw = {}
    for name in L.RANK:
        wv = window_values(name, table)
        rec = L.rw_threshold(wv, EPOCH_DETECTORS[name].op, cm.LAYOUT_STRUCTURAL[name])
        rec["beta_5_95"] = L.beta_range(rec["k"], rec["W"])
        runs = [r[name] for r in table if name in r]
        rec.update({"n_runs": len(runs), "run_min": min(runs), "run_median": statistics.median(runs),
                    "run_max": max(runs), "window_values": wv,
                    "v3_binance_timed": v3.spec(name, layout=LAYOUT)["threshold"],
                    "runs_beyond_v3": sum(1 for x in runs if x > v3.spec(name, layout=LAYOUT)["threshold"]),
                    "lognormal_95_bound_runs_iid": L.lognormal_bound(runs)})
        rw[name] = rec
        print(f"{name}: W={rec['W']} k={rec['k']} order {rec['order_statistic']:.6g} -> threshold {rec['threshold']:g} "
              f"(v3 {rec['v3_binance_timed']:g}; {rec['runs_beyond_v3']} of {len(runs)} runs beyond v3)")
    new = {n: rw[n]["threshold"] for n in L.RANK}

    # 4. the v4 text
    raw3 = V3.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    head3, body3 = raw3.split("\nversion: 3\n", 1)
    body3 = "version: 3\n" + body3
    body4 = body3
    for old, new_s, count in body_substitutions(body3, new):
        n = body4.count(old)
        if n != count:
            raise SystemExit(f"v3 body: {old!r} occurs {n} times, expected {count}")
        body4 = body4.replace(old, new_s)
    back = body4
    for old, new_s, _ in body_substitutions(body3, new):
        back = back.replace(new_s, old)
    if back != body3:
        raise SystemExit("the v4 body does not reverse to v3's")
    g, v = rw["gap_growth"], rw["val_far_below_baseline"]
    header = [
        "# Training-monitor thresholds, v4 (NT-370, D-074). FROZEN: written once by the rule below and never tuned afterwards",
        "# (D-064). v1, v2 and v3 are unchanged. A change is a new file, v5, named by whatever study uses it.",
        "# Pre-registration: runs/experiments/monitor_oos_v1/SPEC.md (committed alone before this file); driver:",
        "# runs/experiments/monitor_oos_v1/calibrate_v4.py; outputs: runs/experiments/monitor_oos_v1/calibration/.",
        "# What v4 changes in v3: the binance_timed layout_thresholds of gap_growth and val_far_below_baseline, set by the",
        "# SPEC's rule R_W, and version. Every other line below this header is v3's, byte for byte: the layouts, every other",
        "# detector, the reference values, and the top-level thresholds that a run on no listed layout uses.",
        "# Rule R_W (rank thresholds over fold windows): a run's statistic is its worst epoch; a window's (one training",
        "# block) is the most extreme over its runs; with W windows, k = floor(0.05 (W + 1)) - 1, and the threshold is the",
        "# (k + 1)-th most extreme window statistic, then the larger of it and the structural bound (gap_growth 0.5;",
        "# val_far_below_baseline 0.25 nats), rounded outward to 4 significant digits. On a new run on a new window the",
        "# expected false-alarm rate is at most (k + 1)/(W + 1), whatever the correlation of runs within a window (windows",
        "# exchangeable; windows of one year of data overlap, so that is an assumption).",
        "# Calibration (binance_timed): the 42 healthy cells of the default network (D-073) on 23 windows: NT-333's 18",
        "# (runs/scenarios/monitor_v2_noprobe: grid B, 9 windows x 2 seeds) and funnel_night_v1's 24 hygiene cells",
        "# (funnel_night_v1_screen: grid A, 9 windows x 1 seed; funnel_night_v1_confirm: grid B', 5 windows x 3 seeds).",
        "#   binance_timed gap_growth: W=%d, k=%d; window statistic %.6g (runs: median %.4g, max %.6g); threshold %g;"
        % (g["W"], g["k"], g["order_statistic"], g["run_median"], g["run_max"], g["threshold"]),
        "#     expected rate at most %d/%d = %.3f (Beta(%d, %d) 5%%-95%%: %.4f-%.4f). v3: %g."
        % (max(g["k"], 0) + 1, g["W"] + 1, g["expected_rate_at_most"], max(g["k"], 0) + 1, g["W"] - max(g["k"], 0),
           g["beta_5_95"][0], g["beta_5_95"][1], g["v3_binance_timed"]),
        "#   binance_timed val_far_below_baseline: W=%d, k=%d; window statistic %.6g (runs: median %.4g, max %.6g);"
        % (v["W"], v["k"], v["order_statistic"], v["run_median"], v["run_max"]),
        "#     threshold %g; expected rate at most %d/%d = %.3f (Beta(%d, %d) 5%%-95%%: %.4f-%.4f). v3: %g."
        % (v["threshold"], max(v["k"], 0) + 1, v["W"] + 1, v["expected_rate_at_most"], max(v["k"], 0) + 1,
           v["W"] - max(v["k"], 0), v["beta_5_95"][0], v["beta_5_95"][1], v["v3_binance_timed"]),
        "# The other detectors' rules: configs/monitor_thresholds_v2.yaml's and configs/monitor_thresholds_v3.yaml's headers.",
        "",
    ]
    text = "\n".join(header) + "\n" + body4
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    v4 = Thresholds(data=yaml.safe_load(text), sha256=sha, path=str(target.resolve()), version=None)

    # the file's structure against v3
    if v4.layouts != v3.layouts:
        raise SystemExit("v4's layouts differ from v3's")
    for name in ALL_DETECTORS:
        a, b = dict(v3.spec(name)), dict(v4.spec(name))
        if name in L.RANK:
            a["layout_thresholds"] = dict(a["layout_thresholds"], binance_timed=new[name])
        if a != b:
            raise SystemExit(f"{name}: v4's entry differs from v3's beyond the SPEC's change: {a} vs {b}")
    if v4.data.get("version") != 4:
        raise SystemExit("version is not 4")

    # 5. in sample: v4 replayed on the 42 cells fires nothing
    fired = {}
    for c in cells:
        core = L.replay(c, v4, mode="soft")
        if core.fired:
            fired[c.name] = sorted(core.fired)
    (out / "replay_in_sample_v4.json").write_text(json.dumps(
        {"thresholds_sha256": sha, "cells": len(cells), "fired": fired,
         "cells_with_probe_and_steps": sum(1 for c in cells if (c / "probe.jsonl").exists() and
                                           (c / "steps.jsonl").exists())}, indent=1), encoding="utf-8")
    if fired:
        raise SystemExit(f"v4 fires in sample, the derivation is wrong (SPEC: no file): {fired}")
    print("in sample: v4 fires no detector on any of the 42 cells")

    # 6. write the file and its record
    target.write_bytes(text.encode("utf-8"))
    sha_file = L.lf_sha256(target)
    if sha_file != sha:
        raise SystemExit("the written file's sha256 differs from the checked text's")
    reload = load_thresholds(target)
    assert reload.sha256 == sha and reload.layouts == v3.layouts
    Path(args.sha_out).write_text(f"{sha}  configs/monitor_thresholds_v4.yaml\n", encoding="utf-8")
    print("v4 written:", target, "sha256", sha)

    # information: leave one window out, leave one period out, variance shares, R_W on the other detectors
    info: Dict[str, Any] = {"lowo": {}, "lopo": {}, "variance": {}, "other_detectors": {}}
    for name in L.RANK:
        op = EPOCH_DETECTORS[name].op
        for key, label in (("window", "lowo"), ("period", "lopo")):
            groups = sorted({r[key] for r in table})
            fires, n, per = 0, 0, {}
            for gv in groups:
                train = [r for r in table if r[key] != gv and name in r]
                test = [r for r in table if r[key] == gv and name in r]
                thr = L.rw_threshold(window_values(name, train), op, cm.LAYOUT_STRUCTURAL[name])["threshold"]
                f = sum(1 for r in test if r[name] > thr)
                fires, n = fires + f, n + len(test)
                per[str(gv)] = {"threshold": thr, "runs": len(test), "fired": f}
            info[label][name] = {"fired": fires, "runs": n, "rate": fires / n if n else None,
                                 "ci95": L.clopper_pearson(fires, n), "per_group": per}
        for key in ("window", "period"):
            groups: Dict[str, List[float]] = {}
            for r in table:
                if name in r:
                    groups.setdefault(str(r[key]), []).append(r[name])
            info["variance"].setdefault(name, {})[key] = L.anova_icc(groups)
            info["variance"][name][key + "_log"] = L.anova_icc({k: [math.log(x) for x in vs if x > 0]
                                                                  for k, vs in groups.items()})
    for name, det in EPOCH_DETECTORS.items():
        if name in L.RANK or name.startswith("grad_share"):
            continue
        wv = window_values(name, table)
        if not wv:
            info["other_detectors"][name] = {"evaluated": 0}
            continue
        if name in cm.HARD_DETECTORS:          # v1's hard rule (derive): 1.5 x the worst, then the structural bound
            vals = [r[name] for r in table if name in r]
            raw = max(vals) * cm.HARD_MARGIN if det.op == "gt" else min(vals) / cm.HARD_MARGIN
            s = cm.STRUCTURAL.get(name)
            if s is not None:
                raw = max(raw, s) if det.op == "gt" else min(raw, s)
            rec = {"rule": "hard: 1.5 x the worst, stricter of that and the structural bound",
                   "threshold": cm.round_outward(raw, det.op)}
        else:
            rec = L.rw_threshold(wv, det.op, cm.STRUCTURAL.get(name))
        rec["v3_binance_timed"] = v3.spec(name, layout=LAYOUT)["threshold"]
        rec["would_change"] = rec["threshold"] != rec["v3_binance_timed"]
        info["other_detectors"][name] = rec
    (out / "calibration_v4.json").write_text(json.dumps({"rule": "R_W", "alpha": L.ALPHA, "rank": rw,
                                                         "v4_sha256": sha, **info}, indent=1, default=str),
                                             encoding="utf-8")
    lines = [f"v4 sha256 {sha}", f"calibration: {len(cells)} cells, {len(windows)} windows, {len(periods)} periods", "",
             "| detector | W | k | window statistic | threshold v4 | v3 | runs beyond v3 | expected rate at most | "
             "Beta 5%-95% | LOWO | LOPO | ICC window | ICC period |", "|" + "---|" * 13]
    for name in L.RANK:
        r = rw[name]
        lw, lp = info["lowo"][name], info["lopo"][name]
        iw, ip = info["variance"][name]["window"]["icc"], info["variance"][name]["period"]["icc"]
        lines.append(f"| {name} | {r['W']} | {r['k']} | {r['order_statistic']:.6g} | {r['threshold']:g} | "
                     f"{r['v3_binance_timed']:g} | {r['runs_beyond_v3']}/{r['n_runs']} | {r['expected_rate_at_most']:.3f} | "
                     f"{r['beta_5_95'][0]:.4f}-{r['beta_5_95'][1]:.4f} | {lw['fired']}/{lw['runs']} | "
                     f"{lp['fired']}/{lp['runs']} | {iw if iw is None else round(iw, 3)} | "
                     f"{ip if ip is None else round(ip, 3)} |")
    lines += ["", "Other epoch detectors under R_W on the 42 cells (information): would any change?", ""]
    for name, rec in info["other_detectors"].items():
        if rec.get("evaluated") == 0:
            lines.append(f"- {name}: not evaluated")
        else:
            lines.append(f"- {name}: R_W {rec['threshold']} vs v3 {rec['v3_binance_timed']}: "
                         f"{'CHANGES' if rec['would_change'] else 'same'}")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
