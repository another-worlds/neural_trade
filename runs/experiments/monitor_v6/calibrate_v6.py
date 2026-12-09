"""monitor_v6 (NT-421): the CPU calibration of SPEC.md "Order" 4 (a)-(f), with SPEC_addendum_1.md. Writes v6 once.

(a) Regression. v5 replayed with the merged code (NT-426) on NT-356's 15 healthy probe-on cells gives every detector's
    worst value as NT-356 recorded it, to a relative 1e-12: the 12 calibration cells of
    monitor_v5/calibration/cell_statistics.json (and their grad_share evaluated epochs) and the 3 held-out cells of
    monitor_v5/oos/results.json. A difference stops the script (exit 1) before any file is written.
(b) The gated replay. A draft (v5 plus min_lr_sum 0.125 in both grad_share detectors' params, in memory) replayed
    through MonitorCore on the 15 cells (soft): each cell's judged epochs and its worst judged value per detector.
(c) The cross-check. The judged epochs, every judged epoch's value and term, and each window statistic must equal
    nt356_shares.json's to a relative 1e-9; the judged epochs must also equal the JSON code's run now
    (nt356_shares.epoch_records). A mismatch stops the script (exit 1): the code differs from the SPEC.
(d) R_W with the structural bounds on the 15 gated window statistics (W = 15, k = -1), rounded outward; checked
    against nt356_shares.json's r_w_gated.
(e) v6 from v5's text: a new header, version 6, the two params lines with min_lr_sum 0.125, the two binance_timed
    layout thresholds set by (d). Each substitution is counted, and the parsed file must equal v5 apart from them.
(f) In sample (SPEC analysis 2): v6, loaded from the file, replayed (soft) on the 15 cells. grad_share_low and
    grad_share_high must fire on none, else the file is removed and the script exits 1. Every other detector's fires
    are counted as information (they are v2's).

Outputs: configs/monitor_thresholds_v6.yaml (refused if it exists: D-064), thresholds_v6.sha256, and calibration/
(regression_v5.json, cell_statistics.json, thresholds.json, replay_in_sample_v6.json, summary.txt).

Run (Git Bash, from any directory; it imports TensorFlow, so it is one of the machine's two TensorFlow agents):
    PYTHONPATH=<worktree>/src PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1 \
        C:/Users/Step/miniforge3/envs/nt/python runs/experiments/monitor_v6/calibrate_v6.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time

import yaml

import study_lib as L

OUT = L.HERE / "calibration"
SPEC_SHA = "b9e799e8"
ADDENDUM_SHA = "8b2315f7"
REL_REGRESSION = 1e-12
REL_CROSS = 1e-9
V5_LOW = ('  grad_share_low:\n    severity: soft\n    op: lt\n    threshold: 0.0001\n'
          '    params: {"group": "trunk", "core_terms": ["point", "dir", "crps", "nll"]}\n'
          '    layout_thresholds: {"binance_timed": 0.003635}\n')
V5_HIGH = ('  grad_share_high:\n    severity: soft\n    op: gt\n    threshold: 0.95\n    params: {"group": "trunk"}\n'
           '    layout_thresholds: {"binance_timed": 0.5}\n')
V6_LOW_PARAMS = '    params: {"group": "trunk", "core_terms": ["point", "dir", "crps", "nll"], "min_lr_sum": 0.125}\n'
V6_HIGH_PARAMS = '    params: {"group": "trunk", "min_lr_sum": 0.125}\n'


def yaml_number(x: float) -> str:
    s = repr(float(x))
    if "e" in s and "." not in s.split("e")[0]:
        a, b = s.split("e")
        s = f"{a}.0e{b}"
    assert float(yaml.safe_load(f"v: {s}")["v"]) == float(x), (s, x)
    return s


def the_cells():
    """NT-356's 15 healthy probe-on cells (SPEC "Calibration set"), with NT-356's recorded statistics."""
    cal = json.loads((L.V5_DIR / "calibration" / "cell_statistics.json").read_text(encoding="utf-8"))
    oos = json.loads((L.V5_DIR / "oos" / "results.json").read_text(encoding="utf-8"))
    cells = []
    for rec in cal:
        grid = rec["window"].split(":")[0]
        scen = L.SCEN_OF_GRID[grid]
        cells.append({"item": rec["item"], "window": rec["window"], "scenario": scen, "cell_name": rec["cell"],
                      "path": L.STORE / scen / rec["cell"], "role": "v5_calibration",
                      "recorded_worst": rec["worst"], "recorded_epochs": rec["evaluated_epochs"]})
    assert set(oos["held_out"]["healthy"]) == {"H:H1:-10", "H:H1:-6", "H:H2:-8"}, oos["held_out"]["healthy"]
    for rec in oos["held_out"]["per_cell"]:
        grid = rec["window"].split(":")[0]
        scen = L.SCEN_OF_GRID[grid]
        cells.append({"item": rec["item"], "window": rec["window"], "scenario": scen, "cell_name": rec["cell"],
                      "path": L.STORE / scen / rec["cell"], "role": "v5_heldout",
                      "recorded_worst": {n: (v or {}).get("worst") for n, v in rec["v5"].items()},
                      "recorded_epochs": None})
    windows = [c["window"] for c in cells]
    assert len(cells) == 15 and len(set(windows)) == 15, windows
    for c in cells:
        assert (c["path"] / "metrics.jsonl").exists(), c["path"]
    return cells


def header(rules, cells, window_vals) -> str:
    def folds(grid):
        return ", ".join(str(f) for f in sorted((int(c["window"].split(":")[1]) for c in cells
                                                 if c["window"].split(":")[0] == grid), reverse=True))

    def line(name):
        r = rules[name]
        vals = sorted(window_vals[name].values())
        lo, hi = r["beta_5_95"]
        bind = "binds" if r["binds"] == "structural bound" else "does not bind"
        v5 = {"grad_share_low": "0.003635", "grad_share_high": "0.5"}[name]
        return [f"#   binance_timed {name}: W={r['W']}, k={r['k']}; judged-epoch window statistics min {vals[0]:.4g}, "
                f"median {statistics.median(vals):.4g},",
                f"#     max {vals[-1]:.4g}; order statistic {r['order_statistic']:.6g}; bound {r['structural_bound']:g} "
                f"({bind}); threshold {r['threshold']:g};",
                f"#     stated budget at most {r['stated_budget']:.4f} (Beta(1, {r['W']}) 5%-95%: {lo:.4f}-{hi:.4f}). "
                f"v5: {v5}."]

    h = [
        "# Training-monitor thresholds, v6 (NT-421, D-074). FROZEN: written once by the rule below and never tuned",
        "# afterwards (D-064). v1-v5 are unchanged. A change is a new file, v7, named by whatever study uses it.",
        f"# Pre-registration: runs/experiments/monitor_v6/SPEC.md ({SPEC_SHA}, committed alone before any GPU time) and",
        f"# SPEC_addendum_1.md ({ADDENDUM_SHA}, the merged gate, committed alone before the calibration); driver:",
        "# runs/experiments/monitor_v6/calibrate_v6.py; outputs: runs/experiments/monitor_v6/calibration/.",
        "# What v6 changes in v5: the param min_lr_sum 0.125 on grad_share_low and grad_share_high (NT-426's gate in",
        "# training/monitor.py: an epoch is judged only when the main optimizer's summed learning rate before it, the sum",
        "# over the earlier epoch rows of lr_used x n_steps, is at least 0.125: 125 steps at LR 1e-3), their",
        "# binance_timed thresholds set by the rule below on the judged epochs, and the version. Every other line below",
        "# this header is v5's, byte for byte. The params are global: the gate applies on every layout, and off",
        "# binance_timed the two thresholds stay v2's placeholders (1e-4, 0.95).",
        "# Population: probe-on runs (PROBE_GRADIENTS true, PROBE_EVERY 50, main LR 1e-3) of the default network",
        "# (D-073) on the Binance timed layout, fast path (no DETERMINISTIC_GRU). The detectors read the trunk group's",
        "# per-term gradient-norm shares.",
        "# Rule (SPEC \"Thresholds\", NT-356's R_W on judged epochs only): a run's statistic is its worst judged epoch;",
        "# one cell per window (grid, fold); with W windows, k = floor(0.05 (W + 1)) - 1; the threshold is the",
        "# (k + 1)-th most extreme window statistic (the most extreme when k < 0), then the stricter of it and the",
        "# structural bound (grad_share_low: the smaller of it and 0.01; grad_share_high: the larger of it and 0.5),",
        "# rounded outward to 4 significant digits. Stated budget on a new run on a new window: at most",
        "# (max(k, 0) + 1)/(W + 1), windows exchangeable.",
        "# Calibration (binance_timed): NT-356's 15 healthy probe-on cells, one per window:",
        f"#   grid B folds {folds('B')}: runs/scenarios/monitor_v5_cal_b, seed 0;",
        f"#   grid A folds {folds('A')}: runs/scenarios/monitor_v5_cal_a, seed 0;",
        f"#   grid H1 folds {folds('H1')}: runs/scenarios/monitor_v5_ho_h1, seed 11; grid H2 fold {folds('H2')}:",
        "#   runs/scenarios/monitor_v5_ho_h2, seed 12.",
    ]
    for n in L.GRAD:
        h += line(n)
    h.append("# The other detectors' rules: configs/monitor_thresholds_v2.yaml's header.")
    return "\n".join(h) + "\n"


def main() -> int:
    t_start = time.time()
    if L.V6.exists():
        print(f"{L.V6} exists: v6 is written once (D-064)", file=sys.stderr)
        return 2
    OUT.mkdir(exist_ok=True)
    th5 = L.load_thresholds(str(L.V5))
    assert th5.sha256 == L.lf_sha256(L.V5)
    cells = the_cells()
    names = list(L.ALL)

    # ---------------------------------------------------------------------------------------- (a) regression
    reg, reg_bad = [], []
    for c in cells:
        core = L.replay(c["path"], th5)
        assert core.layout == L.LAYOUT, (c["item"], core.layout)
        rec = {"item": c["item"], "window": c["window"], "cell": c["cell_name"], "compared": 0, "max_rel": 0.0,
               "differ": []}
        for n in names:
            if n not in c["recorded_worst"]:
                continue
            a, b = L.worst(core, n), c["recorded_worst"][n]
            d = L.rel_diff(a, b)                      # None when both are None (not evaluated, as recorded)
            rec["compared"] += 1
            rec["max_rel"] = max(rec["max_rel"], 0.0 if d is None else d)
            if not L.rel_close(a, b, REL_REGRESSION):
                rec["differ"].append([n, a, b])
        if c["recorded_epochs"] is not None:
            for n in L.GRAD:
                now = [(e, v) for e, v, _ in L.epoch_values(c["path"], th5, n)]
                was = [(int(e), float(v)) for e, v in c["recorded_epochs"][n]]
                ok = len(now) == len(was) and all(e1 == e2 and L.rel_close(v1, v2, REL_REGRESSION)
                                                  for (e1, v1), (e2, v2) in zip(now, was))
                rec["compared"] += len(was)
                if not ok:
                    rec["differ"].append([f"{n} evaluated epochs", now, was])
        reg.append(rec)
        reg_bad += [(c["item"], d) for d in rec["differ"]]
    (OUT / "regression_v5.json").write_text(json.dumps({"rel_tolerance": REL_REGRESSION, "cells": reg,
                                                        "differences": reg_bad}, indent=1),
                                            encoding="utf-8", newline="\n")
    print(f"(a) regression: {len(cells)} cells, {sum(r['compared'] for r in reg)} values compared, max relative "
          f"difference {max(r['max_rel'] for r in reg):.3g}; differences: {len(reg_bad)}")
    if reg_bad:
        print(f"REGRESSION FAILURE, the study stops: {reg_bad}", file=sys.stderr)
        return 1

    # ---------------------------------------------------------------------------------------- (b) gated replay
    draft = L.draft_v6(th5)
    stats, window_vals = [], {n: {} for n in L.GRAD}
    for c in cells:
        core = L.replay(c["path"], draft)
        recs = {r["index"]: r for r in L.json_records(c["path"])}
        rec = {"item": c["item"], "window": c["window"], "cell": f"{c['scenario']}/{c['cell_name']}", "judged": {},
               "worst_gated": {}, "worst_v5": {}}
        core5 = L.replay(c["path"], th5)
        for n in L.GRAD:
            ev = L.epoch_values(c["path"], draft, n)
            rec["judged"][n] = [{"index": e, "value": v, "term": L.term_of(d), "clock_start": recs[e]["clock_start"],
                                 "probe_steps": recs[e].get("probe_steps")} for e, v, d in ev]
            w = L.worst(core, n)
            vals = [v for _, v, _ in ev]
            assert vals and w == (min(vals) if L.op_of(n) == "lt" else max(vals)), (c["item"], n, w, vals)
            rec["worst_gated"][n] = w
            rec["worst_v5"][n] = L.worst(core5, n)
            window_vals[n][c["window"]] = w
        stats.append(rec)

    # ---------------------------------------------------------------------------------------- (c) cross-check
    shares = json.loads((L.HERE / "nt356_shares.json").read_text(encoding="utf-8"))
    by_id = {x["id"]: x for x in shares["cells"]}
    cross_bad, n_cross, max_cross = [], 0, 0.0
    for rec, c in zip(stats, cells):
        js = by_id[rec["cell"]]
        assert js["window"] == c["window"] and js["healthy"], rec["cell"]
        ep_js = {e["index"]: e for e in js["epochs"]}
        now_json = L.json_records(c["path"])
        for n in L.GRAD:
            got_idx = [j["index"] for j in rec["judged"][n]]
            want_idx = js["statistics_gated"][n]["evaluated_indices"]
            json_now = [r["index"] for r in now_json if isinstance(r.get(f"{n}_gated"), list)]
            if got_idx != want_idx or got_idx != json_now:
                cross_bad.append([rec["cell"], n, "judged epochs", got_idx, want_idx, json_now])
                continue
            for j in rec["judged"][n]:
                v_js, t_js = ep_js[j["index"]][f"{n}_gated"]
                d = L.rel_diff(j["value"], v_js)
                n_cross += 1
                max_cross = max(max_cross, d)
                if d > REL_CROSS or j["term"] != t_js:
                    cross_bad.append([rec["cell"], n, j["index"], j["value"], j["term"], v_js, t_js])
            sw = js["statistics_gated"][n]
            d = L.rel_diff(rec["worst_gated"][n], sw["value"])
            n_cross += 1
            max_cross = max(max_cross, d)
            if d > REL_CROSS:
                cross_bad.append([rec["cell"], n, "window statistic", rec["worst_gated"][n], sw["value"]])
    print(f"(c) cross-check against nt356_shares.json: {n_cross} values, max relative difference {max_cross:.3g}; "
          f"mismatches: {len(cross_bad)}")
    if cross_bad:
        (OUT / "cell_statistics.json").write_text(json.dumps(stats, indent=1), encoding="utf-8", newline="\n")
        print(f"CROSS-CHECK FAILURE, the study stops: {cross_bad}", file=sys.stderr)
        return 1

    # ---------------------------------------------------------------------------------------- (d) R_W
    rules = {n: L.rw_rule(window_vals[n], n) for n in L.GRAD}
    for n in L.GRAD:
        r, want = rules[n], shares["r_w_gated"][n]
        assert r["W"] == want["W"] == 15 and r["k"] == want["k"] == -1, (n, r, want)
        assert L.rel_close(r["order_statistic"], want["statistic"], REL_CROSS), (n, r, want)
        assert r["threshold"] == want["threshold"], (n, r["threshold"], want["threshold"])
    print("(d) R_W: " + "; ".join(f"{n} statistic {rules[n]['order_statistic']:.6g} -> threshold "
                                  f"{rules[n]['threshold']:g} ({rules[n]['binds']})" for n in L.GRAD))

    # ---------------------------------------------------------------------------------------- (e) v6
    t5 = L.V5.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    body = t5[t5.index("version: 5\n"):]
    assert body.count("version: 5\n") == 1
    body = body.replace("version: 5\n", "version: 6\n", 1)
    v6_low = V5_LOW.replace(V5_LOW.split("\n")[4] + "\n", V6_LOW_PARAMS, 1).replace(
        '{"binance_timed": 0.003635}', '{"binance_timed": ' + yaml_number(rules["grad_share_low"]["threshold"]) + "}", 1)
    v6_high = V5_HIGH.replace(V5_HIGH.split("\n")[4] + "\n", V6_HIGH_PARAMS, 1).replace(
        '{"binance_timed": 0.5}', '{"binance_timed": ' + yaml_number(rules["grad_share_high"]["threshold"]) + "}", 1)
    assert v6_low != V5_LOW and v6_high != V5_HIGH
    for old, new in ((V5_LOW, v6_low), (V5_HIGH, v6_high)):
        assert body.count(old) == 1, old
        body = body.replace(old, new, 1)
    text = header(rules, cells, window_vals) + "\n" + body
    try:
        sha, th6, diff = write_and_check(text, t5, rules, th5, v6_low, v6_high)
    except Exception:
        L.V6.unlink(missing_ok=True)     # a failed check leaves no file
        raise

    # ---------------------------------------------------------------------------------------- (f) in sample
    return in_sample(cells, names, th6, sha, rules, window_vals, reg, stats, diff, n_cross, max_cross, t_start)



def write_and_check(text, t5, rules, th5, v6_low, v6_high):
    """(e): the parsed text against v5, then the file, then its load. Returns (sha256 of the LF bytes, Thresholds,
    the non-comment lines of v6 not in v5). The caller removes the file if anything here fails."""
    d5, d6 = yaml.safe_load(t5), yaml.safe_load(text)
    assert d6["version"] == 6 and d5["version"] == 5
    for k in set(d5) | set(d6):
        if k not in ("version", "detectors"):
            assert d5.get(k) == d6.get(k), k
    assert list(d5["detectors"]) == list(d6["detectors"])
    for name, spec in d5["detectors"].items():
        s5, s6 = dict(spec), dict(d6["detectors"][name])
        if name in L.GRAD:
            p5, p6 = dict(s5.pop("params")), dict(s6.pop("params"))
            assert p6 == dict(p5, min_lr_sum=0.125), (name, p6)
            assert s6.pop("layout_thresholds") == {"binance_timed": rules[name]["threshold"]}, name
            s5.pop("layout_thresholds")
        assert s5 == s6, name
    diff = [ln for ln in text.split("\n") if ln and not ln.startswith("#") and ln not in t5.split("\n")]
    # version, the two params lines, and each layout_thresholds line whose value changed (a line equal to v5's is not
    # new); nothing else
    must = {"version: 6", V6_LOW_PARAMS.rstrip("\n"), V6_HIGH_PARAMS.rstrip("\n")}
    may = {v6_low.split("\n")[5], v6_high.split("\n")[5]}
    assert must <= set(diff) <= must | may and len(diff) == len(set(diff)), diff

    L.V6.write_bytes(text.encode("utf-8"))
    th6 = L.load_thresholds(str(L.V6))
    sha = L.lf_sha256(L.V6)
    assert th6.sha256 == sha
    assert th6.data == d6
    for name in L.GRAD:
        g = th6.spec(name)["params"]["min_lr_sum"]
        assert isinstance(g, float) and g == 0.125, (name, g)
        assert th6.spec(name, layout=L.LAYOUT)["threshold"] == rules[name]["threshold"]
        assert th6.spec(name)["threshold"] == th5.spec(name)["threshold"]
    return sha, th6, diff


def in_sample(cells, names, th6, sha, rules, window_vals, reg, stats, diff, n_cross, max_cross, t_start) -> int:
    """(f): v6 replayed (soft) on the 15 cells; then the outputs. A grad_share fire removes the file (exit 1)."""
    replay6, bad = [], []
    for c in cells:
        core = L.replay(c["path"], th6)
        assert core.layout == L.LAYOUT, (c["item"], core.layout)
        fired = sorted(core.fired)
        replay6.append({"item": c["item"], "window": c["window"], "fired": fired,
                        "evaluated": [n for n in names if L.evaluated(core, n)],
                        "worst_grad": {n: L.worst(core, n) for n in L.GRAD}})
        bad += [(c["item"], n) for n in L.GRAD if n in fired]
    counts = {n: {"fired": sum(n in r["fired"] for r in replay6), "evaluated": sum(n in r["evaluated"] for r in replay6)}
              for n in names}
    out = {"spec": SPEC_SHA, "addendum": ADDENDUM_SHA, "v6": L.V6_REL, "sha256_lf": sha, "min_lr_sum": L.MIN_LR_SUM,
           "rules": rules, "window_values": window_vals,
           "cells": [{k: c[k] for k in ("item", "window", "scenario", "cell_name", "role")} for c in cells],
           "in_sample_v6": counts, "in_sample_grad_fires": bad, "non_comment_lines_not_in_v5": diff,
           "regression_v5_max_rel": max(r["max_rel"] for r in reg), "cross_check_max_rel": max_cross,
           "cross_check_values": n_cross, "cpu_seconds_wall": round(time.time() - t_start, 1)}
    (OUT / "thresholds.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    (OUT / "cell_statistics.json").write_text(json.dumps(stats, indent=1), encoding="utf-8", newline="\n")
    (OUT / "replay_in_sample_v6.json").write_text(json.dumps(replay6, indent=1), encoding="utf-8", newline="\n")
    if bad:
        L.V6.unlink()
        print(f"IN-SAMPLE FAILURE, no file: {bad}", file=sys.stderr)
        return 1
    (L.HERE / "thresholds_v6.sha256").write_text(f"{sha}  {L.V6_REL}\n", encoding="utf-8", newline="\n")

    s = [f"monitor_v6 calibration (SPEC {SPEC_SHA}, addendum {ADDENDUM_SHA})", "",
         f"(a) v5 regression on the 15 cells: {sum(r['compared'] for r in reg)} values, max relative difference "
         f"{max(r['max_rel'] for r in reg):.3g} (tolerance {REL_REGRESSION:g}); differences 0.",
         f"(c) cross-check with nt356_shares.json: {n_cross} values, max relative difference {max_cross:.3g} "
         f"(tolerance {REL_CROSS:g}); mismatches 0; judged epochs equal the JSON code's on every cell.",
         f"v6 sha256 (LF): {sha}", "",
         "detector | W | k | order statistic | bound | binds | threshold | stated budget | Beta 5%-95%"]
    for n in L.GRAD:
        r = rules[n]
        s.append(f"{n} | {r['W']} | {r['k']} | {r['order_statistic']:.6g} | {r['structural_bound']:g} | {r['binds']} | "
                 f"{r['threshold']:g} | {r['stated_budget']:.4f} | {r['beta_5_95'][0]:.4f}-{r['beta_5_95'][1]:.4f}")
    s += ["", "Per cell: judged epoch indices, worst judged value (term, index, clock), and v5's worst (ungated):"]
    for rec in stats:
        for n in L.GRAD:
            j = rec["judged"][n]
            w = [x for x in j if x["value"] == rec["worst_gated"][n]][0]
            s.append(f"  {rec['window']:7s} {n:15s} judged {[x['index'] for x in j]} worst {w['value']:.5g} "
                     f"({w['term']}, index {w['index']}, clock {w['clock_start']:.4f}); v5 {rec['worst_v5'][n]:.5g}")
    s += ["", "(f) In sample, v6 (soft replay): fired / evaluated cells per detector:"]
    s += [f"  {n}: {c['fired']}/{c['evaluated']}" for n, c in counts.items()]
    s += ["", f"Non-comment lines of v6 not in v5: {diff}", f"wall: {out['cpu_seconds_wall']} s"]
    (OUT / "summary.txt").write_text("\n".join(s) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
