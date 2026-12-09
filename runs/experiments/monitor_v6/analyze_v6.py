"""monitor_v6 (NT-421): the analysis of SPEC.md "Analysis and pass rules" 3-9 on the GPU cells (1-2 are calibrate_v6's).

It refuses to run (exit 2) unless v6 is committed with the recorded sha256 (thresholds_v6.sha256, commit 2bbd8084, and
unchanged in HEAD) and every new cell's monitor.json names that sha256, so every number is read under a file frozen
before the cell existed. It reads metrics.jsonl, probe.jsonl, steps.jsonl, alarms.jsonl, monitor.json, status.json,
env.json and config.yaml, and from result.json only status and the timings: never an OOS score, a prediction or a
test block.

- 3. Live check: v6 replayed (soft) on every new done cell reproduces its alarms.jsonl line for line (detector,
     severity, epoch, step; value to a relative 1e-9), skipped lines included; the judged epochs from the replay equal
     the JSON code's (nt356_shares.py). A mismatch marks the cell's v6 numbers "unverified".
- 4. The positive control: live grad_share_low at alarm epoch 4, step 172, none at epochs 1-3; v5 replayed on it.
- 5. Stress: v6 (live and replayed) fires neither grad_share detector; v5's transient (replayed; fires, epochs, clocks;
     ungated per probed epoch the smallest core share and the largest share); dir's trunk share at matched clocks
     against the twin (descriptive).
- 6. Held out: per grad_share detector, m healthy cells that evaluate it, y live fires, p = P(Bin(m, 0.05) >= y), the
     Clopper-Pearson 95% interval, the predictive tail under BetaBin(m, 1, 15), each cell's worst judged value, and
     every other v6 detector's fires (v2's values).
- 7. CPU weight scaling at the judged epochs of the 15 calibration cells and the healthy held-out cells, beside v5's.
- 8. v5 replayed on the healthy held-out cells, alone and pooled with NT-356's 3.
- 9. GPU time and the machine: the occupancy, the walls, each cell's gpu_regime, the probe's cost at PROBE_EVERY 10.

Outputs: analysis/results.json and analysis/tables.txt.
Run (Git Bash): PYTHONPATH=<worktree>/src PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1 python analyze_v6.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import subprocess
import sys

import study_lib as L
from neural_trade.utils.gpu_regime import describe as regime_describe

OUT = L.HERE / "analysis"
V6_SHA = "7d35a7685266ae1bb95264a107bc96fada7e2544419156228b7fcbecc9eef622"
V6_COMMIT = "2bbd8084"
ORDER = json.loads((L.HERE / "order.json").read_text(encoding="utf-8"))
BY_ID = {x["id"]: x for x in ORDER}
TWIN = {"PC": "monitor_v5_inject/20261208T163837Z-e316be94-9d6ac961-dir_x0001__f-10__s0-f9d3f4",
        "S1": "monitor_v5_cal_a/20261208T165320Z-e316be94-2c8c3548-probe__f-6__s0-547763",
        "S2": "monitor_v5_cal_a/20261208T183313Z-e316be94-5759274c-probe__f-10__s0-547763",
        "S3": "monitor_v5_cal_a/20261208T180602Z-e316be94-766956c2-probe__f-3__s0-547763",
        "S4": "monitor_v5_cal_a/20261208T172033Z-e316be94-ca1be091-probe__f-8__s0-547763"}
TAU6, THETA6 = 0.01, 0.5
TAU5, THETA5 = 0.003635, 0.5
REL = 1e-9


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=L.WT, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def guard(cells) -> None:
    recorded = (L.HERE / "thresholds_v6.sha256").read_text(encoding="utf-8").split()[0]
    blob = subprocess.run(["git", "show", f"{V6_COMMIT}:configs/monitor_thresholds_v6.yaml"], cwd=L.WT,
                          capture_output=True).stdout
    committed = hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest()
    unchanged = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", L.V6_REL], cwd=L.WT) == 0
    if not (recorded == V6_SHA == committed == L.lf_sha256(L.V6)) or not unchanged:
        raise SystemExit(f"v6 is not the committed file with the recorded sha256: recorded {recorded}, committed "
                         f"{committed}, on disk {L.lf_sha256(L.V6)}, unchanged in HEAD {unchanged}")
    bad = []
    for c in cells:
        mon = json.loads((c["path"] / "monitor.json").read_text(encoding="utf-8")) \
            if (c["path"] / "monitor.json").exists() else {}
        if mon.get("thresholds_sha256") != V6_SHA:
            bad.append((c["id"], mon.get("thresholds_sha256")))
    if bad:
        raise SystemExit(f"cells whose monitor.json does not name v6's sha256: {bad}")


def rows_tsv():
    with open(L.TSV, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def new_cells():
    """The done launch of each item (one per item), in launch order, with its order.json record."""
    out = []
    for r in rows_tsv():
        if r["status"] == "done":
            x = BY_ID[r["item"]]
            out.append({**x, "row": r, "path": L.STORE / r["scenario"] / r["cell_dir"]})
    return out


def fires(alarms, name):
    return [a for a in alarms if a.get("detector") == name and a.get("severity") in ("soft", "hard")]


def live_check(c, th6):
    live = L.jsonl(c["path"] / "alarms.jsonl")
    rep = L.replay_alarms(c["path"], th6)
    same = len(live) == len(rep)
    max_rel = 0.0
    if same:
        for a, b in zip(live, rep):
            ka, kb = L.alarm_key(a)[:4], L.alarm_key(b)[:4]
            if ka != kb:
                same = False
                break
            d = L.rel_diff(a.get("value"), b.get("value"))
            if d is not None:
                max_rel = max(max_rel, d)
                if d > REL:
                    same = False
    audit = {}
    for n in L.GRAD:
        rep_idx = [e for e, _, _ in L.epoch_values(c["path"], th6, n)]
        audit[n] = {"replay": rep_idx, "json": L.judged_indices_json(c["path"], n)}
    audit_ok = all(v["replay"] == v["json"] for v in audit.values())
    return {"live_lines": len(live), "replay_lines": len(rep), "equal": same, "max_rel_value": max_rel,
            "judged_audit": audit, "audit_equal": audit_ok, "verified": same and audit_ok,
            "live_fired": sorted({a["detector"] for a in live if a.get("severity") in ("soft", "hard")}),
            "replay_fired": sorted({a["detector"] for a in rep if a.get("severity") in ("soft", "hard")}),
            "live_skipped": sorted({a["detector"] for a in live if a.get("severity") == "skipped"})}, live


def grad_detail(path, th, name, recs):
    """Per evaluated epoch under ``th``: index, value, term, clock_start; the worst; the evaluated indices."""
    ev = L.epoch_values(path, th, name)
    pts = [{"index": e, "value": v, "term": L.term_of(d), "clock_start": recs[e]["clock_start"],
            "probe_steps": recs[e].get("probe_steps")} for e, v, d in ev]
    if not pts:
        return {"evaluated": [], "worst": None}
    pick = min if L.op_of(name) == "lt" else max
    w = pick(pts, key=lambda p: p["value"])
    return {"evaluated": pts, "worst": w}


def v5_fires(detail, name, thr):
    op = L.op_of(name)
    return [p for p in detail["evaluated"] if (p["value"] < thr if op == "lt" else p["value"] > thr)]


def ungated(recs):
    out = []
    for r in recs:
        if not r["probed"]:
            continue
        lo, hi = r["grad_share_low_v5"], r["grad_share_high_v5"]
        out.append({"index": r["index"], "clock_start": r["clock_start"], "probe_steps": r.get("probe_steps"),
                    "probe_clocks": r.get("probe_clocks"), "lr_used": r["lr_used"],
                    "min_core": lo if isinstance(lo, list) else None, "max_any": hi if isinstance(hi, list) else None})
    return out


def dir_share_by_step(path):
    """{probe step: (dir trunk share of the epoch holding it, epoch index, lr_used, number of probes in the epoch,
    the mean clock of the epoch's probes)}. The share is the epoch's mean over its probes (metrics.jsonl logs no
    per-probe share): at PROBE_EVERY 10 an epoch holds 4-5 probes, at 50 one."""
    rows = L.merged_rows(path)
    recs = L.json_records(path)
    out = {}
    for r, rec in zip(rows, recs):
        if not rec["probed"]:
            continue
        v = r.get("probe_grad_share_dir_trunk")
        clocks = rec.get("probe_clocks") or []
        cmean = statistics.fmean(clocks) if clocks else None
        csq = statistics.fmean([x * x for x in clocks]) if clocks else None
        for k in rec.get("probe_steps") or []:
            out[k] = (None if v is None else float(v), rec["index"], rec["lr_used"], len(rec["probe_steps"]), cmean,
                      csq)
    return out


def matched_clocks(c):
    """SPEC analysis 5, "The clock, descriptive": dir's trunk share against the twin's."""
    lab = c["label"]
    twin = L.STORE / TWIN[lab]
    mine, theirs = dir_share_by_step(c["path"]), dir_share_by_step(twin)
    lr0_mine = L.json_records(c["path"])[0]["lr_used"]
    lr0_twin = L.json_records(twin)[0]["lr_used"]
    pairs = []
    if c["kind"] == "lr":
        plan = [(100, 50), (200, 100), (300, 150), (400, 200)]
    else:
        plan = [(50, 50), (100, 100), (150, 150), (200, 200)]
    for k_mine, k_twin in plan:
        a, b = mine.get(k_mine), theirs.get(k_twin)
        row = {"step": k_mine, "twin_step": k_twin, "share": a[0] if a else None, "epoch": a[1] if a else None,
               "probes_in_epoch": a[3] if a else None, "clock_mean": a[4] if a else None,
               "twin_share": b[0] if b else None, "twin_epoch": b[1] if b else None,
               "twin_clock_mean": b[4] if b else None}
        halved = (a is not None and a[2] < lr0_mine) or (b is not None and b[2] < lr0_twin)
        row["lr_halved"] = halved
        row["ratio"] = (a[0] / b[0]) if (a and b and a[0] is not None and b[0] and not halved) else None
        # SPEC "What is known" 3's model (the share grows as the square of the clock): the ratio it expects from the
        # two epochs' probe clocks alone (an epoch's share is the mean over its probes). Descriptive, not a pass rule.
        row["c2_model_ratio"] = (a[5] / b[5]) if (a and b and a[5] and b[5] and not halved) else None
        # The alternative for the LR cells: the share as a function of the step count alone. It expects the twin's own
        # share at this cell's step over the twin's share at the matched clock (None once the twin has halved its LR).
        b2 = theirs.get(k_mine) if c["kind"] == "lr" else None
        row["steps_model_ratio"] = (b2[0] / b[0]) if (b2 and b and b2[0] is not None and b[0] and not halved
                                                      and not b2[2] < lr0_twin) else None
        pairs.append(row)
    return pairs


def epoch_seconds_median(path, start=1):
    rows = L.cm.read_rows(path / "metrics.jsonl")
    vals = [float(r["epoch_seconds"]) for r in rows[start:] if r.get("epoch_seconds") is not None]
    return statistics.median(vals) if vals else None


def weight_scaling(path, gate: bool, tau: float, theta: float):
    """SPEC analysis 7 for one cell: per core term, the most lenient factor of grad_share_low (max over epochs of
    tau (1 - s) / (s (1 - tau))) and grad_share_high (min over epochs of theta (1 - s) / (s (1 - theta)))."""
    rows = L.merged_rows(path)
    recs = L.json_records(path)
    out = {}
    for t in L.CORE:
        lows, highs = [], []
        for r, rec in zip(rows, recs):
            judged = isinstance(rec["grad_share_low_gated"], list) if gate else isinstance(rec["grad_share_low_v5"], list)
            if not judged:
                continue
            s = r.get(f"probe_grad_share_{t}_trunk")
            if s is None or not (0 < float(s) < 1):
                continue
            s = float(s)
            lows.append(tau * (1 - s) / (s * (1 - tau)))
            highs.append(theta * (1 - s) / (s * (1 - theta)))
        out[t] = {"low_factor": max(lows) if lows else None, "high_factor": min(highs) if highs else None,
                  "epochs": len(lows)}
    return out


def summary_stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "median": statistics.median(vals), "min": min(vals), "max": max(vals)}


def main() -> int:
    cells = new_cells()
    guard(cells)
    th6 = L.load_thresholds(str(L.V6))
    th5 = L.load_thresholds(str(L.V5))
    assert th6.sha256 == V6_SHA
    OUT.mkdir(exist_ok=True)
    res = {"v6_sha256": V6_SHA, "v6_commit": V6_COMMIT, "head": git("rev-parse", "HEAD"), "cells": {}}

    per = {}
    for c in cells:
        recs = {r["index"]: r for r in L.json_records(c["path"])}
        lc, live = live_check(c, th6)
        healthy, why = L.health(c["path"], v6_sha=V6_SHA, protocol_epochs=14) if c["kind"] != "pc" else (None, [])
        env = json.loads((c["path"] / "env.json").read_text(encoding="utf-8")) if (c["path"] / "env.json").exists() \
            else {}
        resj = json.loads((c["path"] / "result.json").read_text(encoding="utf-8"))
        st = json.loads((c["path"] / "status.json").read_text(encoding="utf-8"))
        rec = {"id": c["id"], "label": c["label"], "kind": c["kind"], "window": c["window"], "cell": c["row"]["cell_dir"],
               "scenario": c["scenario"], "healthy": healthy, "why_not": why, "live_check": lc,
               "epochs": len(recs), "weights_source": st.get("weights_source"),
               "timings": {k: resj.get(k) for k in ("train_s", "score_s", "wall_s")},
               "process_wall_s": float(c["row"]["wall_s"]), "gpu_regime": regime_describe(env.get("gpu_regime")),
               "live_alarms": [[a.get("detector"), a.get("severity"), a.get("epoch"), a.get("step"), a.get("value")]
                               for a in live],
               "v6": {}, "v5": {}}
        for n in L.GRAD:
            d6 = grad_detail(c["path"], th6, n, recs)
            rec["v6"][n] = {"evaluated_indices": [p["index"] for p in d6["evaluated"]], "worst": d6["worst"],
                            "live_fires": [(a.get("epoch"), a.get("step"), a.get("value")) for a in fires(live, n)],
                            "fired": bool(fires(live, n))}
            d5 = grad_detail(c["path"], th5, n, recs)
            thr5 = th5.spec(n, layout=L.LAYOUT)["threshold"]
            f5 = v5_fires(d5, n, thr5)
            rec["v5"][n] = {"threshold": thr5, "fired": bool(f5),
                            "fires": [{"index": p["index"], "clock_start": p["clock_start"], "value": p["value"],
                                       "term": p["term"]} for p in f5],
                            "worst": d5["worst"]}
        rec["v6_other_fired"] = sorted(set(lc["live_fired"]) - set(L.GRAD))
        core6 = L.replay(c["path"], th6)
        rec["v6_other_evaluated"] = sorted(n for n in L.ALL if n not in L.GRAD and L.evaluated(core6, n))
        if c["kind"] in ("pe10", "lr", "pc"):
            rec["ungated"] = ungated(L.json_records(c["path"]))
        if c["kind"] in ("pe10", "lr"):
            rec["matched_clocks"] = matched_clocks(c)
            rec["epoch_seconds_median_from_1"] = epoch_seconds_median(c["path"])
            rec["twin_epoch_seconds_median_from_1"] = epoch_seconds_median(L.STORE / TWIN[c["label"]])
        if c["kind"] == "pc":
            gl = fires(live, "grad_share_low")
            early = [a for a in gl if int(a.get("epoch") or 0) <= 3]
            at3 = [a for a in gl if int(a.get("epoch") or 0) == 4 and int(a.get("step") or 0) == 172]
            rec["pc_pass"] = bool(at3) and not early
            twin = L.STORE / TWIN["PC"]
            trecs = {r["index"]: r for r in L.json_records(twin)}
            rec["twin_v5_grad_share_low_fires"] = [
                {"index": p["index"], "value": p["value"]}
                for p in v5_fires(grad_detail(twin, th5, "grad_share_low", trecs), "grad_share_low", TAU5)]
        per[c["id"]] = rec
    res["cells"] = per

    # ---- 6 and 8: held out
    ho = [r for r in per.values() if r["kind"] == "heldout"]
    ho_ok = [r for r in ho if r["healthy"]]
    v5_prior = json.loads((L.V5_DIR / "oos" / "results.json").read_text(encoding="utf-8"))["held_out"]["per_cell"]
    held = {"healthy": [r["id"] for r in ho_ok], "unhealthy": [(r["id"], r["why_not"]) for r in ho if not r["healthy"]],
            "unverified": [r["id"] for r in ho_ok if not r["live_check"]["verified"]], "v6": {}, "v5": {},
            "v6_other": {}}
    for n in L.GRAD:
        ev = [r for r in ho_ok if r["v6"][n]["evaluated_indices"]]
        m, y = len(ev), sum(r["v6"][n]["fired"] for r in ev)
        lo, hi = L.clopper_pearson(y, m)
        held["v6"][n] = {"m": m, "y": y, "p": L.binom_p(y, m) if m else None, "cp95": [lo, hi],
                         "verdict": None if not m else ("within budget" if L.binom_p(y, m) >= 0.05 else "over budget"),
                         "betabin_tail_1_15": L.betabin_tail(y, m, 1, 15) if m else None,
                         "worst": {r["id"]: r["v6"][n]["worst"] for r in ev}}
        ev5 = [r for r in ho_ok if r["v5"][n]["worst"] is not None]
        m5, y5 = len(ev5), sum(r["v5"][n]["fired"] for r in ev5)
        prior = [p for p in v5_prior if p["v5"].get(n, {}).get("evaluated")]
        y_prior = sum(bool(p["v5"][n]["fired"]) for p in prior)
        lo5, hi5 = L.clopper_pearson(y5, m5)
        lop, hip = L.clopper_pearson(y5 + y_prior, m5 + len(prior))
        held["v5"][n] = {"m": m5, "y": y5, "p": L.binom_p(y5, m5) if m5 else None, "cp95": [lo5, hi5],
                         "pooled_m": m5 + len(prior), "pooled_y": y5 + y_prior,
                         "pooled_p": L.binom_p(y5 + y_prior, m5 + len(prior)), "pooled_cp95": [lop, hip]}
    for n in L.ALL:
        if n in L.GRAD:
            continue
        held["v6_other"][n] = {"fired": sum(n in r["v6_other_fired"] for r in ho_ok),
                               "evaluated": sum(n in r["v6_other_evaluated"] for r in ho_ok)}
    res["held_out"] = held

    # ---- 5: stress
    res["stress"] = {r["label"]: {"window": r["window"], "kind": r["kind"], "healthy": r["healthy"],
                                  "why_not": r["why_not"], "verified": r["live_check"]["verified"],
                                  "v6_fired": {n: r["v6"][n]["fired"] for n in L.GRAD},
                                  "v6_fired_replay": {n: n in r["live_check"]["replay_fired"] for n in L.GRAD},
                                  "v6_worst": {n: r["v6"][n]["worst"] for n in L.GRAD},
                                  "v5": r["v5"]} for r in per.values() if r["kind"] in ("pe10", "lr")}
    # SPEC analysis 5: "v6, live and replayed. Pass: neither grad_share detector fires on any stress cell."
    res["stress_pass"] = all(not any(v["v6_fired"].values()) and not any(v["v6_fired_replay"].values())
                             for v in res["stress"].values())

    # ---- 7: weight scaling on the 15 calibration cells and the healthy held-out cells
    cal = json.loads((L.HERE / "calibration" / "thresholds.json").read_text(encoding="utf-8"))["cells"]
    paths = [(c["window"], L.STORE / c["scenario"] / c["cell_name"]) for c in cal] + \
            [(r["window"], L.STORE / r["scenario"] / r["cell"]) for r in ho_ok]
    ws6 = {w: weight_scaling(p, True, TAU6, THETA6) for w, p in paths}
    ws5 = {w: weight_scaling(p, False, TAU5, THETA5) for w, p in paths}
    table = {}
    fails = []
    for t in L.CORE:
        table[t] = {"v6_low": summary_stats([ws6[w][t]["low_factor"] for w in ws6]),
                    "v6_high": summary_stats([ws6[w][t]["high_factor"] for w in ws6]),
                    "v5_low": summary_stats([ws5[w][t]["low_factor"] for w in ws5]),
                    "v5_high": summary_stats([ws5[w][t]["high_factor"] for w in ws5])}
        for w in ws6:
            lf, hf = ws6[w][t]["low_factor"], ws6[w][t]["high_factor"]
            if lf is None or not (0.001 < lf):
                fails.append((w, t, "grad_share_low at c = 0.001", lf))
            if hf is None or not (1000 > hf):
                fails.append((w, t, "grad_share_high at c = 1000", hf))
    res["weight_scaling"] = {"cells": len(ws6), "table": table, "pass": not fails, "fails": fails, "per_cell_v6": ws6}

    # ---- 9: GPU time
    tsv = rows_tsv()
    spans = sorted((float(r["t_start"]), float(r["t_end"])) for r in tsv)
    occ, cur = 0.0, None
    for a, b in spans:
        if cur is None or a > cur[1]:
            occ += (cur[1] - cur[0]) if cur else 0.0
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    occ += (cur[1] - cur[0]) if cur else 0.0
    res["gpu"] = {"occupancy_s": occ, "sum_of_walls_s": sum(float(r["wall_s"]) for r in tsv), "launches": len(tsv),
                  "statuses": {s: sum(r["status"] == s for r in tsv) for s in sorted({r["status"] for r in tsv})},
                  "not_launched": [x["id"] for x in ORDER if not any(r["item"] == x["id"] for r in tsv)]}
    res["pc"] = {r["id"]: {"pass": r.get("pc_pass"), "live": r["v6"]["grad_share_low"]["live_fires"],
                           "verified": r["live_check"]["verified"],
                           "v5_on_pc": r["v5"]["grad_share_low"]["fires"],
                           "twin_v5": r.get("twin_v5_grad_share_low_fires")} for r in per.values() if r["kind"] == "pc"}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")

    # ---- the text tables
    t = [f"monitor_v6 analysis (v6 {V6_SHA[:12]}..., commit {V6_COMMIT}; HEAD {res['head'][:8]})", ""]
    t.append("Cells (launch order): id | healthy | live check | v6 grad_share fires | v5 grad_share fires | epochs | wall s")
    for r in per.values():
        lc = r["live_check"]
        t.append(f"  {r['id']:12s} | {r['healthy']} | {'verified' if lc['verified'] else 'UNVERIFIED'} "
                 f"({lc['live_lines']} lines) | low {r['v6']['grad_share_low']['fired']}, high "
                 f"{r['v6']['grad_share_high']['fired']} | low {r['v5']['grad_share_low']['fired']}, high "
                 f"{r['v5']['grad_share_high']['fired']} | {r['epochs']} | {r['process_wall_s']:.0f}")
    t += ["", "PC (analysis 4):"]
    for k, v in res["pc"].items():
        t.append(f"  {k}: pass {v['pass']}; live grad_share_low (epoch, step, value) {v['live']}; v5 replayed on the "
                 f"PC fires at indices {[f['index'] for f in v['v5_on_pc']]}; the twin under v5 at "
                 f"{[f['index'] for f in v['twin_v5']]}")
    t += ["", "Stress (analysis 5): v6 fires; v5 (replayed) fires with index and clock"]
    for k, v in res["stress"].items():
        t.append(f"  {k} {v['window']} {v['kind']}: healthy {v['healthy']} {v['why_not']}; v6 {v['v6_fired']}; v5 low "
                 f"{[(f['index'], round(f['clock_start'], 4), round(f['value'], 6)) for f in v['v5']['grad_share_low']['fires']]}"
                 f"; v5 high {[(f['index'], round(f['clock_start'], 4), round(f['value'], 4), f['term']) for f in v['v5']['grad_share_high']['fires']]}")
    for r in per.values():
        if r["kind"] in ("pe10", "lr"):
            t.append(f"  {r['label']} matched clocks (step: epoch-mean dir share, mean probe clock; twin step: twin share, "
                     f"twin clock; ratio; LR halved):")
            for p in r["matched_clocks"]:
                t.append(f"    {p['step']}: {p['share']} (epoch {p['epoch']}, {p['probes_in_epoch']} probes, clock "
                         f"{p['clock_mean']}) | twin {p['twin_step']}: {p['twin_share']} (clock {p['twin_clock_mean']}) "
                         f"| ratio {p['ratio']} (c^2 model {p['c2_model_ratio']}, steps model "
                         f"{p['steps_model_ratio']}) | halved {p['lr_halved']}")
            t.append(f"    median epoch seconds from index 1: {r['epoch_seconds_median_from_1']} against the twin's "
                     f"{r['twin_epoch_seconds_median_from_1']}")
    t += ["", "Held out (analysis 6):", f"  healthy {len(held['healthy'])}, unhealthy {held['unhealthy']}, "
          f"unverified {held['unverified']}"]
    for n in L.GRAD:
        h = held["v6"][n]
        t.append(f"  v6 {n}: y/m {h['y']}/{h['m']}, p {h['p']}, CP95 {h['cp95']}, {h['verdict']}, BetaBin(1,15) tail "
                 f"{h['betabin_tail_1_15']}")
        for cid, w in h["worst"].items():
            t.append(f"    {cid}: worst {w['value']:.5g} ({w['term']}, index {w['index']}, clock "
                     f"{w['clock_start']:.4f})" if w else f"    {cid}: none")
        h5 = held["v5"][n]
        t.append(f"  v5 {n} (analysis 8): y/m {h5['y']}/{h5['m']}, p {h5['p']}, CP95 {h5['cp95']}; pooled with "
                 f"NT-356's 3: {h5['pooled_y']}/{h5['pooled_m']}, p {h5['pooled_p']}, CP95 {h5['pooled_cp95']}")
    t.append("  other v6 detectors (fired/evaluated): " + ", ".join(
        f"{n} {v['fired']}/{v['evaluated']}" for n, v in held["v6_other"].items()))
    t += ["", f"Weight scaling (analysis 7), {res['weight_scaling']['cells']} cells; pass "
              f"{res['weight_scaling']['pass']} {res['weight_scaling']['fails']}"]
    for term, v in table.items():
        t.append(f"  {term}: v6 low {v['v6_low']}; v6 high {v['v6_high']}; v5 low {v['v5_low']}; v5 high {v['v5_high']}")
    t += ["", f"GPU (analysis 9): occupancy {occ:.0f} s, sum of walls {res['gpu']['sum_of_walls_s']:.0f} s, launches "
              f"{len(tsv)}, statuses {res['gpu']['statuses']}; not launched {res['gpu']['not_launched']}"]
    for r in per.values():
        t.append(f"  {r['id']}: {r['gpu_regime']}")
    (OUT / "tables.txt").write_text("\n".join(t) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(t))
    return 0


if __name__ == "__main__":
    sys.exit(main())
