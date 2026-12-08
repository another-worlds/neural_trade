"""monitor_v5 (NT-356): calibrate grad_share_low/high on the healthy calibration cells and write v5 (SPEC "The rule",
"v5", "Analysis" 1-2). CPU only. Run once, after the last calibration cell has ended; it refuses when v5 exists.

1. The calibration cells: every phase C item whose latest launch is done (cells_wall.tsv). No phase C item may still be
   pending a launch or a re-run. Health by the SPEC's rule (study_lib.health); every cell must be on v3's binance_timed
   layout.
2. Each healthy cell is replayed through MonitorCore with v2 (soft); a detector's cell statistic is its worst evaluated
   epoch. One cell per window, so the window statistic is the cell's.
3. R_W with the structural bounds (study_lib.rw_rule), rounded outward.
4. v5 from v2's text: a new header, version 5, a layouts block holding v3's binance_timed entry (and no other layout),
   and layout_thresholds {"binance_timed": x} on grad_share_low and grad_share_high. Every substitution is counted, and
   the parsed file must equal v2 except those keys.
5. In sample: v5 replayed (soft) on every healthy calibration cell; grad_share_low and grad_share_high must fire on
   none, else the file is removed and the script exits 1 (the derivation is wrong). Every other detector's fires are
   counted as information.

Outputs: configs/monitor_thresholds_v5.yaml, thresholds_v5.sha256, calibration/*.json and summary.md.
Run: PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python calibrate_v5.py
"""
from __future__ import annotations

import json
import statistics
import sys

import yaml

import study_lib as L

V2 = L.WT / "configs" / "monitor_thresholds_v2.yaml"
V3 = L.WT / "configs" / "monitor_thresholds_v3.yaml"
V5 = L.WT / "configs" / "monitor_thresholds_v5.yaml"
OUT = L.HERE / "calibration"
SPEC_SHA = "71a9fec7"
ORDER = json.loads((L.HERE / "order.json").read_text(encoding="utf-8"))
LOW_BLOCK = ('  grad_share_low:\n    severity: soft\n    op: lt\n    threshold: 0.0001\n'
             '    params: {"group": "trunk", "core_terms": ["point", "dir", "crps", "nll"]}\n')
HIGH_BLOCK = '  grad_share_high:\n    severity: soft\n    op: gt\n    threshold: 0.95\n    params: {"group": "trunk"}\n'
LAYOUT_DOC = ("# A layout is the Config keys that fix the data, its blocks, the window, the horizons, the batch and the "
              "shuffling.\n")


def yaml_number(x: float) -> str:
    s = repr(float(x))
    if "e" in s and "." not in s.split("e")[0]:
        a, b = s.split("e")
        s = f"{a}.0e{b}"
    assert float(yaml.safe_load(f"v: {s}")["v"]) == float(x), (s, x)
    return s


def v3_binance_block() -> str:
    """v3's layouts comment, 'layouts:' and its binance_timed entry, byte for byte (LF)."""
    t = V3.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    i = t.index(LAYOUT_DOC)
    j = t.index("layouts:\n", i)
    comment = t[i:j]
    b0 = t.index("  binance_timed:", j)
    lines = t[b0:].split("\n")
    entry = [lines[0]]
    for ln in lines[1:]:
        if ln.startswith("    "):
            entry.append(ln)
        else:
            break
    block = comment + "layouts:\n" + "\n".join(entry) + "\n"
    parsed = yaml.safe_load(block)["layouts"]
    assert list(parsed) == ["binance_timed"], list(parsed)
    assert parsed["binance_timed"] == yaml.safe_load(t)["layouts"]["binance_timed"]
    return block


def header(rules, cells, window_vals) -> str:
    def line(name):
        r = rules[name]
        v = sorted(window_vals[name].values())
        b = "binds" if r["binds"] == "structural bound" else "does not bind"
        lo, hi = r["beta_5_95"]
        return (f"#   binance_timed {name}: W={r['W']}, k={r['k']}; window statistics min {v[0]:.4g}, median "
                f"{statistics.median(v):.4g},\n#     max {v[-1]:.4g}; order statistic {r['order_statistic']:.6g}; "
                f"bound {r['structural_bound']:g} ({b}); threshold {r['threshold']:g};\n#     stated budget at most "
                f"{r['stated_budget']:.3f} (Beta({max(r['k'], 0) + 1}, {r['W'] - max(r['k'], 0)}) 5%-95%: "
                f"{lo:.4f}-{hi:.4f}). v2: {'0.0001' if name == 'grad_share_low' else '0.95'}.")
    grids = sorted({c.split(":")[0] for c in cells})
    scen = {"B": "monitor_v5_cal_b", "A": "monitor_v5_cal_a", "B'": "monitor_v5_cal_bp"}
    used = []
    for g in ("B", "A", "B'"):
        folds = sorted((int(c.split(":")[1]) for c in cells if c.split(":")[0] == g), reverse=True)
        if folds:
            used.append(f"#   grid {g} folds {', '.join(str(f) for f in folds)}: runs/scenarios/{scen[g]}, seed 0;")
    used[-1] = used[-1][:-1] + "."
    return "\n".join([
        "# Training-monitor thresholds, v5 (NT-356, D-074). FROZEN: written once by the rule below and never tuned",
        "# afterwards (D-064). v1-v4 are unchanged. A change is a new file, v6, named by whatever study uses it.",
        f"# Pre-registration: runs/experiments/monitor_v5/SPEC.md ({SPEC_SHA}, committed alone before any GPU time);",
        "# driver: runs/experiments/monitor_v5/calibrate_v5.py; outputs: runs/experiments/monitor_v5/calibration/.",
        "# What v5 changes in v2: a layouts block holding v3's binance_timed entry (no other layout), and per-layout",
        "# thresholds of grad_share_low and grad_share_high on that layout; version. Every other line below this header",
        "# is v2's, byte for byte: every other detector, and grad_share_*'s top-level thresholds (v1's structural",
        "# placeholders), which a run on no listed layout uses. v3's and v4's per-layout overfitting values are not in v5",
        "# (D-083: they stay opt-in).",
        "# Population: probe-on runs (PROBE_GRADIENTS true, PROBE_EVERY 50) of the default network (D-073) on the Binance",
        "# timed layout, fast path (no DETERMINISTIC_GRU). The detectors read the trunk group's per-term gradient-norm",
        "# shares (training/monitor.py).",
        "# Rule (SPEC \"The rule\", NT-370's R_W): a run's statistic is its worst evaluated epoch; one cell per window",
        "# (grid, fold); with W windows, k = floor(0.05 (W + 1)) - 1; the threshold is the (k + 1)-th most extreme window",
        "# statistic (the most extreme when k < 0), then the stricter of it and the structural bound (grad_share_low: the",
        "# smaller of it and 0.01; grad_share_high: the larger of it and 0.5), rounded outward to 4 significant digits.",
        "# Stated budget on a new run on a new window: at most (max(k, 0) + 1)/(W + 1), windows exchangeable.",
        f"# Calibration (binance_timed): {len(cells)} healthy probe-on cells, one per window, on grids "
        f"{', '.join(grids)}:",
        *used,
        line("grad_share_low"),
        line("grad_share_high"),
        "# The other detectors' rules: configs/monitor_thresholds_v2.yaml's header.",
        ""])


def main() -> int:
    if V5.exists():
        print(f"{V5} exists: v5 is written once (D-064)", file=sys.stderr)
        return 2
    OUT.mkdir(exist_ok=True)
    c_ids = [x["id"] for x in ORDER if x["phase"] == "C"]
    launched = {r["item"] for r in L.tsv_rows()}
    done = L.cells_of("C")
    # every launched C item must be closed: done, or failed (a finding or two machine failures)
    for xid in c_ids:
        ls = [r for r in L.tsv_rows() if r["item"] == xid]
        if ls and ls[-1]["status"] != "done" and ls[-1]["infra"] == "1" and sum(r["infra"] == "1" for r in ls) < 2:
            raise SystemExit(f"{xid} waits for its re-run")
    th2 = L.load_thresholds("v2")
    th3 = L.load_thresholds("v3")
    healthy, unhealthy, stats, window_vals = [], [], [], {n: {} for n in L.GRAD}
    for xid in c_ids:
        if xid not in done:
            if xid in launched:
                unhealthy.append({"item": xid, "why": ["no done launch"]})
            continue
        cell = done[xid]["cell"]
        ok, why = L.health(cell)
        lay = L.cm.run_context(cell, thresholds=th3).get("layout")
        if lay != L.LAYOUT:
            ok, why = False, why + [f"layout {lay}, not {L.LAYOUT}"]
        if not ok:
            unhealthy.append({"item": xid, "cell": cell.name, "why": why})
            continue
        core = L.replay(cell, th2)
        w = xid.split(":", 1)[1]
        rec = {"item": xid, "window": w, "cell": cell.name, "worst": {}, "evaluated_epochs": {}}
        for name in list(L.EPOCH_DETECTORS) + list(L.STEP_DETECTORS):
            rec["worst"][name] = L.worst(core, name)
        for name in L.GRAD:
            ev = L.epoch_values(cell, th2, name)
            rec["evaluated_epochs"][name] = ev
            if ev:
                window_vals[name][w] = rec["worst"][name]
        healthy.append({"item": xid, "window": w, "cell": cell.name})
        stats.append(rec)
    rules = {n: L.rw_rule(window_vals[n], n) for n in L.GRAD}
    for n in L.GRAD:
        if rules[n]["threshold"] is None:
            raise SystemExit(f"{n}: no calibration value")

    # --- v5 from v2's text
    t2 = V2.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    body_at = t2.index("version: 2\n")
    body = t2[body_at:]
    assert body.count("version: 2\n") == 1
    body = body.replace("version: 2\n", "version: 5\n", 1)
    anchor = "max_alarms_per_detector: 5   # alarms.jsonl lines per detector per run (later ones only count)\n\ndetectors:\n"
    assert body.count(anchor) == 1
    body = body.replace(anchor, anchor.replace("\ndetectors:\n", "\n" + v3_binance_block() + "\ndetectors:\n"), 1)
    for block, name in ((LOW_BLOCK, "grad_share_low"), (HIGH_BLOCK, "grad_share_high")):
        assert body.count(block) == 1, name
        body = body.replace(block, block + f'    layout_thresholds: {{"binance_timed": '
                                           f'{yaml_number(rules[name]["threshold"])}}}\n', 1)
    text = header(rules, [h["window"] for h in healthy], window_vals) + "\n" + body
    V5.write_bytes(text.encode("utf-8"))

    # --- the parsed file equals v2 except the version, the layouts and the two layout_thresholds
    d2, d5 = yaml.safe_load(t2), yaml.safe_load(text)
    assert d5["version"] == 5 and d2["version"] == 2
    assert d5["layouts"] == {"binance_timed": yaml.safe_load(V3.read_text(encoding="utf-8"))["layouts"]["binance_timed"]}
    for k in set(d2) | set(d5):
        if k not in ("version", "layouts", "detectors"):
            assert d2.get(k) == d5.get(k), k
    assert list(d2["detectors"]) == list(d5["detectors"])
    for name, spec in d2["detectors"].items():
        s5 = dict(d5["detectors"][name])
        lt = s5.pop("layout_thresholds", None)
        assert s5 == spec, name
        if name in L.GRAD:
            assert lt == {"binance_timed": rules[name]["threshold"]}, (name, lt)
        else:
            assert lt is None, name
    th5 = L.load_thresholds(V5)
    for name in L.GRAD:
        assert th5.spec(name, layout=L.LAYOUT)["threshold"] == rules[name]["threshold"]
        assert th5.spec(name)["threshold"] == th2.spec(name)["threshold"]
    diff = [ln for ln in text.split("\n") if ln and not ln.startswith("#") and ln not in t2.split("\n")]
    sha = L.lf_sha256(V5)

    # --- in sample: v5 on the calibration cells
    replay5 = []
    bad = []
    for h in healthy:
        cell = done[h["item"]]["cell"]
        core = L.replay(cell, th5)
        assert core.layout == L.LAYOUT, (h["item"], core.layout)
        fired = sorted(core.fired)
        replay5.append({"item": h["item"], "fired": fired,
                        "evaluated": [n for n in list(L.EPOCH_DETECTORS) + list(L.STEP_DETECTORS)
                                      if L.evaluated(core, n)]})
        bad += [(h["item"], n) for n in L.GRAD if n in fired]
    counts = {}
    for n in list(L.EPOCH_DETECTORS) + list(L.STEP_DETECTORS):
        m = sum(n in r["evaluated"] for r in replay5)
        y = sum(n in r["fired"] for r in replay5)
        counts[n] = {"fired": y, "evaluated": m}
    out = {"spec": SPEC_SHA, "v5": "configs/monitor_thresholds_v5.yaml", "sha256_lf": sha,
           "rules": rules, "window_values": window_vals, "healthy": healthy, "unhealthy": unhealthy,
           "in_sample_v5": counts, "in_sample_grad_fires": bad, "non_comment_lines_not_in_v2": diff}
    (OUT / "thresholds.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    (OUT / "cell_statistics.json").write_text(json.dumps(stats, indent=1), encoding="utf-8", newline="\n")
    (OUT / "replay_in_sample_v5.json").write_text(json.dumps(replay5, indent=1), encoding="utf-8", newline="\n")
    if bad:
        V5.unlink()
        print(f"IN-SAMPLE FAILURE, no file: {bad}", file=sys.stderr)
        return 1
    (L.HERE / "thresholds_v5.sha256").write_text(f"{sha}  configs/monitor_thresholds_v5.yaml\n", encoding="utf-8",
                                                 newline="\n")
    md = [f"# monitor_v5 calibration (SPEC {SPEC_SHA})", "",
          f"- healthy calibration cells: {len(healthy)}; unhealthy or not done: {len(unhealthy)} {unhealthy}",
          f"- v5 sha256 (LF): {sha}", "",
          "| detector | W | k | order statistic | bound | binds | threshold | stated budget | Beta 5%-95% |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n in L.GRAD:
        r = rules[n]
        md.append(f"| {n} | {r['W']} | {r['k']} | {r['order_statistic']:.6g} | {r['structural_bound']:g} | {r['binds']} "
                  f"| {r['threshold']:g} | {r['stated_budget']:.4f} | {r['beta_5_95'][0]:.4f}-{r['beta_5_95'][1]:.4f} |")
    md += ["", "In sample, v5 (soft replay): fired / evaluated cells per detector:", ""]
    md += [f"- {n}: {c['fired']}/{c['evaluated']}" for n, c in counts.items()]
    md += ["", "Window statistics:", ""]
    for n in L.GRAD:
        md.append(f"- {n}: " + ", ".join(f"{w} {v:.5g}" for w, v in sorted(window_vals[n].items(), key=lambda kv: kv[1])))
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))
    print("non-comment lines of v5 not in v2:", diff)
    return 0


if __name__ == "__main__":
    sys.exit(main())
