"""monitor_v5 (NT-356): every analysis after v5 is frozen (SPEC "Analysis" 2-9). CPU only.

It refuses to run unless configs/monitor_thresholds_v5.yaml is committed and its LF sha256 equals thresholds_v5.sha256:
no held-out cell is read before v5 is frozen.

1. Held out (criterion 3): each detector of v5 on the healthy phase H cells; y fires of m evaluated; p = P(Bin(m,
   alpha) >= y), alpha 0.05 soft / 0.01 hard; within budget if p >= 0.05, else the rate restated as y/m; Clopper-Pearson
   95%; the predictive tail under R_W for grad_share_*; each cell's margin; v2 beside v5.
2. Live check: v2's soft replay reproduces every done cell's alarms.jsonl (NT-370's compare_live).
3. Injected defects: phase I cells under v5 (pass rule); the exact CPU weight scaling on the healthy C and H cells.
4. The pilot: same_training and the weights hashes; det_off against NT-312's D runs; the probe's cost.
5. The paired comparison with the stored probe-off twins (sets criterion 4's label).
6. Criterion 4's tables; the fast-path probe cost; GPU time.

Outputs: oos/*.json, oos/summary.md, criterion4.json, criterion4.md.
Run: PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python oos_eval.py
"""
from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import study_lib as L
from neural_trade.experiments.stability import NOT_TRAINING_KEYS, same_training

V5 = L.WT / "configs" / "monitor_thresholds_v5.yaml"
OUT = L.HERE / "oos"
CAL = json.loads((L.HERE / "calibration" / "thresholds.json").read_text(encoding="utf-8"))
TWIN_SCEN = {"B": ("monitor_v2_noprobe", "noprobe", 0), "A": ("funnel_night_v1_screen", "hygiene", 0),
             "B'": ("funnel_night_v1_confirm", "hygiene", 0), "H1": ("monitor_oos_v1_bt_h1", "default", 11),
             "H2": ("monitor_oos_v1_bt_h2", "default", 12)}
GRID_START = {"2025-10-17T09:15:00": "B", "2025-10-27T16:46:00": "A", "2025-11-07T00:17:00": "B'",
              "2025-10-22T13:01:00": "H1", "2025-11-01T20:32:00": "H2"}
BUNDLE = {"DIRECTION_SKIP_INIT": "logistic", "DIRECTION_SKIP_STANDARDIZE": True, "DIRECTION_DEEP_ZERO_INIT": True,
          "VARIANCE_CONTEXT": True, "TRUNK_INPUT_NORM": "standardize", "LAMBDA_EXTENDED_TREND": 0.0}
NT312 = L.MAIN_RUNS / "experiments" / "nt312_determinism"
ALL = list(L.STEP_DETECTORS) + list(L.EPOCH_DETECTORS)


def frozen_check() -> str:
    want = (L.HERE / "thresholds_v5.sha256").read_text(encoding="utf-8").split()[0]
    got = L.lf_sha256(V5)
    if got != want:
        raise SystemExit(f"v5's sha256 {got} differs from thresholds_v5.sha256 {want}")
    log = subprocess.run(["git", "log", "--format=%H %cI", "--", "configs/monitor_thresholds_v5.yaml"], cwd=L.WT,
                         capture_output=True, text=True).stdout.strip()
    if not log:
        raise SystemExit("configs/monitor_thresholds_v5.yaml is not committed")
    diff = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "configs/monitor_thresholds_v5.yaml"], cwd=L.WT)
    if diff.returncode != 0:
        raise SystemExit("configs/monitor_thresholds_v5.yaml differs from its commit")
    return log.splitlines()[-1]


def compare_live(cell: Path, core) -> Dict[str, Any]:
    """NT-370's compare_live: v2's soft replay against the cell's live alarms.jsonl (detector, severity, epoch, step,
    value)."""
    live = L.jsonl(cell / "alarms.jsonl")
    cap = core.th.max_alarms_per_detector
    rep, seen = [], {}
    for a in core.log.alarms:
        seen[a.detector] = seen.get(a.detector, 0) + 1
        if a.severity == "skipped" or seen[a.detector] <= cap:
            rep.append(a)

    def key(d, s, e, st):
        return d, s, int(e), int(st)
    lv = sorted((key(a["detector"], a["severity"], a["epoch"], a["step"]), a.get("value")) for a in live)
    rp = sorted((key(a.detector, a.severity, a.epoch, a.step), a.value) for a in rep)
    same = len(lv) == len(rp) and all(
        x[0] == y[0] and ((x[1] is None and y[1] is None) or
                          (x[1] is not None and y[1] is not None and math.isclose(x[1], y[1], rel_tol=1e-9, abs_tol=0)))
        for x, y in zip(lv, rp))
    return {"cell": cell.name, "live_records": len(lv), "replay_records": len(rp), "equal": same,
            "live_fired": sorted({a["detector"] for a in live if a["severity"] in ("soft", "hard")}),
            "replay_fired": sorted(core.fired)}


def judge(y: int, m: int, alpha: float) -> Dict[str, Any]:
    p = L.binom_p(y, m, alpha)
    lo, hi = L.clopper_pearson(y, m)
    return {"y": y, "m": m, "alpha": alpha, "p": p, "verdict": None if m == 0 else ("within" if p >= 0.05 else "over"),
            "cp95": [lo, hi]}


def shares(row: Dict[str, Any], group: str) -> Dict[str, float]:
    return {t: float(row.get(f"probe_grad_share_{t}_{group}") or 0.0) for t in L.TERMS}


def held_out(th2, th5) -> Dict[str, Any]:
    cells = L.cells_of("H")
    launched = sorted({r["item"] for r in L.launches_of("H")})
    healthy, unhealthy, per_cell = [], [], []
    for xid in launched:
        if xid not in cells:
            unhealthy.append({"item": xid, "why": ["no done launch"]})
            continue
        cell = cells[xid]["cell"]
        ok, why = L.health(cell)
        core5 = L.replay(cell, th5)
        if core5.layout != L.LAYOUT:
            ok, why = False, why + [f"layout {core5.layout}"]
        if not ok:
            unhealthy.append({"item": xid, "cell": cell.name, "why": why})
            continue
        core2 = L.replay(cell, th2)
        healthy.append(xid)
        per_cell.append({"item": xid, "window": xid.split(":", 1)[1], "cell": cell.name,
                         "v5": {n: {"evaluated": L.evaluated(core5, n), "fired": n in core5.fired,
                                    "worst": L.worst(core5, n)} for n in ALL},
                         "v2": {n: {"evaluated": L.evaluated(core2, n), "fired": n in core2.fired} for n in ALL}})
    table = {}
    for n in ALL:
        alpha = L.ALPHA_HARD if n in L.HARD else L.ALPHA
        rec = {}
        for f in ("v5", "v2"):
            m = sum(c[f][n]["evaluated"] for c in per_cell)
            y = sum(c[f][n]["evaluated"] and c[f][n]["fired"] for c in per_cell)
            rec[f] = judge(y, m, alpha)
        if n in L.GRAD:
            r = CAL["rules"][n]
            k = max(r["k"], 0)
            rec["predictive_tail_v5"] = L.betabin_tail(rec["v5"]["y"], rec["v5"]["m"], k + 1, r["W"] - k)
            rec["threshold_v5"] = r["threshold"]
            rec["margins"] = {c["window"]: c["v5"][n]["worst"] for c in per_cell}
        table[n] = rec
    return {"healthy": healthy, "unhealthy": unhealthy, "per_cell": per_cell, "table": table}


def live_check(th2) -> List[Dict[str, Any]]:
    out = []
    for phase in ("P", "I", "C", "H"):
        for xid, rec in L.cells_of(phase).items():
            core = L.replay(rec["cell"], th2)
            r = compare_live(rec["cell"], core)
            r["item"] = xid
            out.append(r)
    return out


def injected(th5) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    want = {"I:nll_x1000": "grad_share_high", "I:dir_x0001": "grad_share_low"}
    for xid, rec in L.cells_of("I").items():
        cell = rec["cell"]
        core = L.replay(cell, th5)
        name = want[xid]
        out[xid] = {"cell": cell.name, "layout": core.layout, "expected": name, "fired": sorted(core.fired),
                    "pass": name in core.fired,
                    "values": {n: L.epoch_values(cell, th5, n) for n in L.GRAD},
                    "health": L.health(cell, protocol_epochs=3)[1]}
    for xid in want:
        out.setdefault(xid, {"pass": None, "why": "no done launch"})
    return out


def scaling(th5, items: List[str]) -> Dict[str, Any]:
    """SPEC "Analysis" 5, CPU: the weight factor c at which each detector fires, exact at each probed step."""
    tau = th5.spec("grad_share_low", layout=L.LAYOUT)["threshold"]
    theta = th5.spec("grad_share_high", layout=L.LAYOUT)["threshold"]
    by_term: Dict[str, Dict[str, List[float]]] = {t: {"low": [], "high": []} for t in L.TERMS}
    fails = []
    cells = {**L.cells_of("C"), **L.cells_of("H")}
    for xid in items:
        cell = cells[xid]["cell"]
        rows = L.cm.read_rows(cell / "metrics.jsonl")
        low_run: Dict[str, float] = {}
        high_run: Dict[str, float] = {}
        for r in rows:
            sh = shares(r, "trunk")
            if sum(sh.values()) < 0.5:
                continue
            for t, s in sh.items():
                if s <= 0:
                    continue
                if t in L.CORE:
                    c_low = tau * (1 - s) / (s * (1 - tau))
                    low_run[t] = max(low_run.get(t, 0.0), c_low)
                c_high = theta * (1 - s) / (s * (1 - theta))
                high_run[t] = min(high_run.get(t, math.inf), c_high)
        for t in L.CORE:
            if t not in low_run:
                fails.append((xid, t, "no share"))
                continue
            if low_run[t] < 0.001:
                fails.append((xid, t, f"low fires only below c = {low_run[t]:.3g}"))
            if high_run[t] > 1000:
                fails.append((xid, t, f"high fires only above c = {high_run[t]:.3g}"))
        for t in L.TERMS:
            if t in low_run:
                by_term[t]["low"].append(low_run[t])
            if t in high_run:
                by_term[t]["high"].append(high_run[t])

    def summ(v):
        return None if not v else {"n": len(v), "median": statistics.median(v), "min": min(v), "max": max(v)}
    return {"tau": tau, "theta": theta, "pass": not fails, "fails": fails,
            "terms": {t: {"low": summ(d["low"]), "high": summ(d["high"])} for t, d in by_term.items()
                      if d["low"] or d["high"]}}


def pilot() -> Dict[str, Any]:
    cells = L.cells_of("P")
    if set(cells) != {"P:det_off", "P:det_on"}:
        return {"outcome": None, "why": f"pilot cells done: {sorted(cells)}"}
    off, on = cells["P:det_off"]["cell"], cells["P:det_on"]["cell"]
    r_off, r_on = L.cm.read_rows(off / "metrics.jsonl"), L.cm.read_rows(on / "metrics.jsonl")
    same, diff = same_training(r_off, r_on)
    w_off, w_on = [L.weights_sha(c / "weights.h5") if (c / "weights.h5").exists() else None for c in (off, on)]
    s_off = json.loads((off / "status.json").read_text(encoding="utf-8"))
    s_on = json.loads((on / "status.json").read_text(encoding="utf-8"))
    secs = [{"epoch": a.get("epoch"), "off_s": a.get("epoch_seconds"), "on_s": b.get("epoch_seconds"),
             "probed": sum(shares(b, "trunk").values()) >= 0.5} for a, b in zip(r_off, r_on)]
    walls = {r["item"]: float(r["wall_s"]) for r in L.launches_of("P") if r["status"] == "done"}
    w_eq = w_off is not None and w_off == w_on
    out = {"same_training": same, "first_difference": diff, "weights_sha": {"det_off": w_off, "det_on": w_on},
           "weights_equal": w_eq, "outcome": "identical" if (same and w_eq) else "differs",
           "health": {"det_off": L.health(off, probe=False, protocol_epochs=3)[1],
                      "det_on": L.health(on, protocol_epochs=3)[1]},
           "epoch_seconds": secs, "sec_per_step": {"det_off": s_off.get("sec_per_step"),
                                                   "det_on": s_on.get("sec_per_step")}, "walls": walls,
           "cells": {"det_off": off.name, "det_on": on.name}}
    # information: det_off against NT-312's deterministic runs D1-D3 (code 1211d6bd), common numeric keys
    nt312 = []
    for d in sorted(NT312.glob("store_D*/scenarios/*/*noprobe_det__f-10__s0*")):
        rows = L.cm.read_rows(d / "metrics.jsonl")
        n_eq, n_ne, first = 0, 0, []
        for a, b in zip(r_off, rows):
            for k in sorted(set(a) & set(b)):
                if k in NOT_TRAINING_KEYS or k.startswith("probe_") or not isinstance(a[k], (int, float)) \
                        or isinstance(a[k], bool):
                    continue
                if float(a[k]) == float(b[k]) or (math.isnan(float(a[k])) and math.isnan(float(b[k]))):
                    n_eq += 1
                else:
                    n_ne += 1
                    if len(first) < 5:
                        first.append((a.get("epoch"), k, a[k], b[k]))
        nt312.append({"run": d.name, "epochs_compared": min(len(r_off), len(rows)), "equal_values": n_eq,
                      "different_values": n_ne, "first_differences": first})
    out["vs_nt312_D"] = nt312
    return out


def twin_of(item: Dict[str, Any]) -> Optional[Path]:
    grid, fold = item["window"].split(":")
    scen, variant, seed = TWIN_SCEN[grid]
    best = None
    for d in sorted((L.MAIN_RUNS / "scenarios" / scen).glob(f"*-{variant}__f{fold}__s{seed}-*")):
        res = d / "result.json"
        if not res.exists() or json.loads(res.read_text(encoding="utf-8")).get("status") != "done":
            continue
        cfg = L.cm.stored_config(d)
        if cfg is None or any(getattr(cfg, k, None) != v for k, v in BUNDLE.items()):
            continue
        if bool(getattr(cfg, "PROBE_GRADIENTS", False)) or GRID_START.get(str(cfg.FOLD_STARTS[0])) != grid:
            continue
        best = d                                        # sorted by run id: the latest done cell wins
    return best


def paired() -> Dict[str, Any]:
    from scipy.stats import binomtest, wilcoxon
    order = {x["id"]: x for x in json.loads((L.HERE / "order.json").read_text(encoding="utf-8"))}
    pairs = []
    for phase in ("C", "H"):
        for xid, rec in L.cells_of(phase).items():
            ok, _ = L.health(rec["cell"])
            if not ok:
                continue
            tw = twin_of(order[xid])
            if tw is None:
                continue

            def stats(d):
                st = json.loads((d / "status.json").read_text(encoding="utf-8"))
                rows = L.cm.read_rows(d / "metrics.jsonl")
                e1 = next((r for r in rows if int(r.get("epoch", -1)) == 1), {})
                return {"served_val_loss": st.get("weights_val_loss"), "epoch1_val_loss": e1.get("val_loss"),
                        "served_epoch": st.get("weights_epoch")}
            a, b = stats(rec["cell"]), stats(tw)
            pairs.append({"item": xid, "cell": rec["cell"].name, "twin": f"{tw.parent.name}/{tw.name}", "probe_on": a,
                          "twin_off": b, "diff": {k: (None if a[k] is None or b[k] is None else a[k] - b[k])
                                                  for k in a}})
    res: Dict[str, Any] = {"n_pairs": len(pairs), "pairs": pairs, "tests": {}}
    for k in ("served_val_loss", "epoch1_val_loss"):
        d = [p["diff"][k] for p in pairs if p["diff"][k] is not None]
        if len(d) >= 6 and any(x != 0 for x in d):
            w = wilcoxon(d, alternative="two-sided")
            res["tests"][k] = {"n": len(d), "p": float(w.pvalue), "median_diff": statistics.median(d),
                               "min": min(d), "max": max(d), "median_abs": statistics.median([abs(x) for x in d])}
        else:
            res["tests"][k] = {"n": len(d), "p": None, "why": "fewer than 6 pairs or all zero"}
    d = [p["diff"]["served_epoch"] for p in pairs if p["diff"]["served_epoch"] is not None]
    nz = [x for x in d if x != 0]
    res["tests"]["served_epoch"] = {"n": len(d), "nonzero": len(nz), "positive": sum(x > 0 for x in nz),
                                    "p": float(binomtest(sum(x > 0 for x in nz), len(nz), 0.5).pvalue) if nz else 1.0}
    ps = [t.get("p") for t in res["tests"].values() if t.get("p") is not None]
    differ = any(p < 0.05 for p in ps)
    res["label"] = ("probe-on runs; they differ from the probe-off twins (the probe or the code since the twins)"
                    if differ else "probe-on runs; no difference from the probe-off twins was detected")
    res["nt312_fast_path_served_val_loss_range"] = [6.529294490814209, 6.533414363861084]
    return res


def criterion4(items: List[str]) -> Dict[str, Any]:
    cells = {**L.cells_of("C"), **L.cells_of("H")}
    per_epoch: Dict[str, Dict[int, List[float]]] = {}
    per_cell: Dict[str, List[float]] = {}

    def add(key, ep, v, cell_vals):
        per_epoch.setdefault(key, {}).setdefault(ep, []).append(v)
        cell_vals.setdefault(key, []).append(v)
    for xid in items:
        rows = L.cm.read_rows(cells[xid]["cell"] / "metrics.jsonl")
        cv: Dict[str, List[float]] = {}
        for r in rows:
            ep = int(r.get("epoch", -1))
            for g in L.GROUPS:
                sh = shares(r, g)
                if sum(sh.values()) < 0.5:
                    continue
                for t in L.TERMS:
                    add(f"share/{g}/{t}", ep, sh[t], cv)
                    c = r.get(f"probe_cos_{t}_{g}")
                    if c is not None:
                        add(f"cos/{g}/{t}", ep, float(c), cv)
            vs = {t: float(r.get(f"probe_value_share_{t}") or 0.0) for t in L.TERMS}
            if sum(vs.values()) >= 0.5:
                for t in L.TERMS:
                    add(f"value/{t}", ep, vs[t], cv)
        for key, v in cv.items():
            per_cell.setdefault(key, []).append(statistics.median(v))

    def s(v):
        return {"n": len(v), "median": statistics.median(v), "min": min(v), "max": max(v)}
    return {"cells": items, "per_epoch": {k: {str(e): s(v) for e, v in sorted(d.items())} for k, d in per_epoch.items()},
            "pooled": {k: s(v) for k, v in per_cell.items()}}


def criterion4_md(c4: Dict[str, Any], label: str) -> str:
    lines = [f"# monitor_v5: criterion 4, per-term gradient shares and cosines ({label})", "",
             f"{len(c4['cells'])} healthy probe-on cells (phases C and H), the default network, Binance timed layout, "
             "fast path, PROBE_EVERY 50. Each cell's value per term is its median over its probed epochs; the table "
             "gives the median and range of those over cells. A share is the term's gradient norm over the sum of the "
             "17 terms' norms in the group; the cosine is with the group's total gradient; the value share is the "
             "term's |value| over the sum, at the same probed step.", ""]
    for g in L.GROUPS:
        lines += [f"## Group {g}", "", "| term | grad share median (range) | cosine median (range) | value share median "
                  "(range) |", "|---|---|---|---|"]
        for t in L.TERMS:
            a = c4["pooled"].get(f"share/{g}/{t}")
            b = c4["pooled"].get(f"cos/{g}/{t}")
            v = c4["pooled"].get(f"value/{t}")
            if a is None or a["max"] <= 0:
                continue
            f = lambda x: "-" if x is None else f"{x['median']:.4f} ({x['min']:.4f} to {x['max']:.4f})"  # noqa: E731
            lines.append(f"| {t} | {f(a)} | {f(b)} | {f(v)} |")
        lines.append("")
    lines += ["## Per epoch, trunk group, core terms (median and range over cells)", "",
              "| term | epoch | n | grad share | cosine |", "|---|---|---|---|---|"]
    for t in L.CORE:
        sh = c4["per_epoch"].get(f"share/trunk/{t}", {})
        co = c4["per_epoch"].get(f"cos/trunk/{t}", {})
        for e, a in sh.items():
            b = co.get(e)
            lines.append(f"| {t} | {e} | {a['n']} | {a['median']:.4f} ({a['min']:.4f} to {a['max']:.4f}) | "
                         + ("-" if b is None else f"{b['median']:.3f} ({b['min']:.3f} to {b['max']:.3f})") + " |")
    return "\n".join(lines) + "\n"


def probe_cost_fast(items: List[str]) -> Dict[str, Any]:
    cells = {**L.cells_of("C"), **L.cells_of("H")}
    kinds = {r["item"]: r["kind"] for r in L.tsv_rows() if r["status"] == "done"}
    diffs = {"pair": [], "single": []}
    for xid in items:
        rows = L.cm.read_rows(cells[xid]["cell"] / "metrics.jsonl")
        pr = [float(r["epoch_seconds"]) for r in rows if int(r["epoch"]) >= 1 and sum(shares(r, "trunk").values()) >= 0.5]
        un = [float(r["epoch_seconds"]) for r in rows if int(r["epoch"]) >= 1 and sum(shares(r, "trunk").values()) < 0.5]
        if pr and un:
            diffs["pair" if kinds.get(xid) == "pair" else "single"].append(statistics.median(pr) - statistics.median(un))
    return {k: (None if not v else {"n": len(v), "median_s": statistics.median(v), "min": min(v), "max": max(v)})
            for k, v in diffs.items()}


def gpu_time() -> Dict[str, Any]:
    rows = L.tsv_rows()
    spans: Dict[str, List[float]] = {}
    for r in rows:
        a, b = float(r["t_start"]), float(r["t_end"])
        lo, hi = spans.get(r["group"], [a, b])
        spans[r["group"]] = [min(lo, a), max(hi, b)]
    occ = sum(hi - lo for lo, hi in spans.values())
    by_phase: Dict[str, float] = {}
    for g, (lo, hi) in spans.items():
        ph = sorted({r["phase"] for r in rows if r["group"] == g})
        by_phase["+".join(ph)] = by_phase.get("+".join(ph), 0.0) + hi - lo
    return {"occupancy_s": occ, "sum_of_walls_s": sum(float(r["wall_s"]) for r in rows), "launches": len(rows),
            "groups": len(spans), "by_phase_occupancy_s": by_phase,
            "pair_groups": len({r["group"] for r in rows if r["kind"] == "pair"}),
            "statuses": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}}


def main() -> int:
    frozen = frozen_check()
    OUT.mkdir(exist_ok=True)
    th2, th5 = L.load_thresholds("v2"), L.load_thresholds(V5)
    ho = held_out(th2, th5)
    lc = live_check(th2)
    inj = injected(th5)
    cal_items = [h["item"] for h in CAL["healthy"]]
    fast = cal_items + ho["healthy"]
    sc = scaling(th5, fast)
    pil = pilot()
    pr = paired()
    c4 = criterion4(fast)
    cost = probe_cost_fast(fast)
    gt = gpu_time()
    res = {"v5_commit": frozen, "held_out": ho, "live_check": lc, "injected_gpu": inj, "injected_cpu": sc,
           "pilot": pil, "paired": pr, "probe_cost_fast": cost, "gpu_time": gt}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    (L.HERE / "criterion4.json").write_text(json.dumps(c4, indent=1), encoding="utf-8", newline="\n")
    (L.HERE / "criterion4.md").write_text(criterion4_md(c4, pr["label"]), encoding="utf-8", newline="\n")

    md = [f"# monitor_v5 held-out and other analyses (v5 committed: {frozen})", ""]
    md += [f"- held-out healthy cells: {len(ho['healthy'])}; unhealthy: {ho['unhealthy']}", "",
           "| detector | alpha | v5 y/m | p | verdict | CP 95% | v2 y/m |", "|---|---|---|---|---|---|---|"]
    for n, r in ho["table"].items():
        a, b = r["v5"], r["v2"]
        cp = "-" if a["cp95"][0] is None else f"{a['cp95'][0]:.3f}-{a['cp95'][1]:.3f}"
        md.append(f"| {n} | {a['alpha']:g} | {a['y']}/{a['m']} | {a['p']:.3f} | {a['verdict']} | {cp} | "
                  f"{b['y']}/{b['m']} |")
    for n in L.GRAD:
        r = ho["table"][n]
        md.append(f"- {n}: threshold {r['threshold_v5']}; predictive tail {r['predictive_tail_v5']:.3f}; margins "
                  + ", ".join(f"{w} {v:.4g}" for w, v in sorted(r["margins"].items(), key=lambda kv: kv[1])))
    md += ["", f"- live check: {sum(x['equal'] for x in lc)} of {len(lc)} cells reproduce alarms.jsonl; differing: "
           f"{[x['item'] for x in lc if not x['equal']]}",
           "- injected (GPU): " + "; ".join(f"{k} pass {v.get('pass')} fired {v.get('fired')}" for k, v in inj.items()),
           f"- injected (CPU scaling): pass {sc['pass']}; fails {sc['fails'][:10]}",
           f"- pilot: {pil.get('outcome')} ({pil.get('first_difference')}); weights {pil.get('weights_sha')}",
           f"- paired comparison: {pr['n_pairs']} pairs; {pr['tests']}; label: {pr['label']}",
           f"- probe cost, fast path (probed minus unprobed epoch seconds per cell): {cost}",
           f"- GPU time: {gt}"]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
