"""lr_range_v3: an independent re-derivation of every sweep's status, edges and the band, from the recorded curves and
the SPEC's text (runs/experiments/lr_range_v3/SPEC.md sections 3-5), not from the package code. No TensorFlow.

The curve is the recorded ``eval_loss`` column (the graph-mode evaluation; an eager recomputation would differ by up
to 2.4e-6 relative, qa-deep on NT-407, so the curve is taken as recorded). The smoothing is computed here again in
float64 in the SPEC's order (``A_k = 0.9 A_{k-1} + 0.1 E_k``, ``s_k = A_k / (1 - 0.9^(k+1))``), so the comparison
with the package's numbers is exact. The frozen-group check cannot be read from a curve: it is taken from each
summary (``frozen_group_unchanged``), and the main sweep's ``ind_logit_move`` column, which must be exactly 0 at every
step, is checked as independent evidence for the frozen indicator group.

    python runs/experiments/lr_range_v3/check_band.py runs/experiments/lr_range_v3/runs/* \
        --band configs/lr_bands_v2.yaml --out runs/experiments/lr_range_v3/check_band.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

LR_LO, LR_HI, SPD = 1e-6, 1.0, 20          # SPEC section 0: v2's schedule, unchanged
BETA, RISE = 0.9, 3.0                       # the moving average and the divergence rule
START_STEPS, MIN_DESCENT, MIN_REBOUND = 2, 0.01, 0.01
LOWER_DIV, UPPER_DIV = 10.0, 3.0
ALPHA, MIN_TESTS, MARGIN = 0.025, 6, 1.5    # SPEC section 5
TODAY = {"main": 1e-3, "indicator": 1e-3 * 5.0}   # configs/default.yaml: LR, LR x INDICATOR_LR_MULT


def fnum(x: str):
    return None if x == "" else float(x)


def read_curve(run_dir: Path):
    with open(run_dir / "lr_range_curve.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for g in ("main", "indicator"):
        r = [x for x in rows if x["group"] == g]
        out[g] = {"step": [int(x["step"]) for x in r], "lr": [float(x["lr"]) for x in r],
                  "loss": [fnum(x["loss"]) for x in r], "eval": [fnum(x["eval_loss"]) for x in r],
                  "masked_eval": [int(float(x["masked_eval"])) for x in r],
                  "masked_train": [int(float(x["masked_train"])) for x in r],
                  "ind_logit_move": [float(x["ind_logit_move"]) for x in r],
                  "smoothed_recorded": [fnum(x["smoothed"]) for x in r],
                  "lr_main": [float(x["lr_main"]) for x in r], "lr_indicator": [float(x["lr_indicator"]) for x in r],
                  "grad_norm_main": [float(x["grad_norm_main"]) for x in r],
                  "grad_norm_indicator": [float(x["grad_norm_indicator"]) for x in r]}
    return out


def schedule():
    k_max = int(round(SPD * math.log10(LR_HI / LR_LO)))
    return [LR_LO * 10.0 ** (k / SPD) for k in range(k_max + 1)]


def analyse(c, frozen_moved: bool):
    """SPEC section 3 from the curve ``c`` of one sweep."""
    lrs = schedule()
    K = len(lrs) - 1
    A, best, s = 0.0, None, []
    k_div, why = None, None
    for k, (L, E, m) in enumerate(zip(c["loss"], c["eval"], c["masked_eval"])):
        sk = None
        if E is not None and math.isfinite(E):
            A = BETA * A + (1.0 - BETA) * E
            sk = A / (1.0 - BETA ** (k + 1))
        s.append(sk)
        if L is None or not math.isfinite(L):
            k_div, why = k, "non_finite_train"
        elif sk is None:
            k_div, why = k, "non_finite"
        elif k >= 1 and m > 0:
            k_div, why = k, "masked"
        elif k >= 1 and best is not None and sk > best + RISE * abs(best):
            k_div, why = k, "rise"
        if k_div is not None:
            break
        best = sk if best is None else min(best, sk)
    steps_run = len(s)
    end = k_div if k_div is not None else steps_run
    finite = [(v, k) for k, v in enumerate(s[:end]) if v is not None]
    out = {"steps": steps_run, "k_diverge": k_div, "diverged_on": why,
           "lr_diverge": lrs[k_div] if k_div is not None else None, "smoothed": s}
    if finite:
        s_min, k_min = min(finite, key=lambda t: (t[0], t[1]))
        scale = max(abs(s[0]), 1e-12)
        later = [v for v in s[k_min + 1:end] if v is not None]
        out.update(k_min=k_min, lr_at_min=lrs[k_min], descent=(s[0] - s_min) / scale,
                   rebound=(max(later) - s_min) / scale if later else 0.0)
    else:
        k_min = None
        out.update(k_min=None, lr_at_min=None, descent=None, rebound=None)
    if frozen_moved:
        st = "frozen_moved"
    elif c["masked_eval"][0] > 0:
        st = "masked_at_start"
    elif k_div is not None and k_div <= START_STEPS:
        st = "diverged_at_start"
    elif out["descent"] is None or out["descent"] < MIN_DESCENT:
        st = "no_descent"
    elif k_div is None and k_min == K:
        st = "min_at_end"
    elif k_div is None and out["rebound"] < MIN_REBOUND:
        st = "plateau"
    else:
        st = "ok"
    out["status"] = st
    # section 4: the edges of one test
    lower = upper = lower_k = upper_k = None
    censored = False
    if st not in ("diverged_at_start", "masked_at_start", "frozen_moved"):
        if st == "ok":
            lower, lower_k = lrs[k_min] / LOWER_DIV, k_min
        if k_div is None:
            upper, censored = lrs[-1] / UPPER_DIV, True
        else:
            upper, upper_k = lrs[k_div] / UPPER_DIV, k_div
    out.update(lower=lower, lower_k=lower_k, upper=upper, upper_k=upper_k, upper_censored=censored)
    return out


def order_j(n: int):
    if n < MIN_TESTS:
        return None
    best, cdf = None, 0
    for j in range(1, n + 1):
        cdf += math.comb(n, j - 1)
        if Fraction(cdf, 2 ** n) > Fraction(str(ALPHA)):
            break
        best = j
    return best


def gmedian(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else math.sqrt(v[n // 2 - 1] * v[n // 2])


def bounds(records):
    """SPEC section 5, one group."""
    n = len(records)
    j = order_j(n)
    lows = sorted((-math.inf if r["lower"] is None else r["lower"], r["lower_k"]) for r in records)
    ups = sorted(((math.inf if (r["upper"] is None or r["upper_censored"]) else r["upper"]), r["upper_k"])
                 for r in records)[::-1]
    out = {"n": n, "j": j, "level": float(Fraction(sum(math.comb(n, i) for i in range(j)), 2 ** n)) if j else None,
           "lower_edge_bound": None, "lower_edge_bound_k": None, "upper_edge_bound": None, "upper_edge_bound_k": None}
    if j:
        if math.isfinite(lows[j - 1][0]):
            out["lower_edge_bound"], out["lower_edge_bound_k"] = lows[j - 1]
        if math.isfinite(ups[j - 1][0]):
            out["upper_edge_bound"], out["upper_edge_bound_k"] = ups[j - 1]
    lw = [r["lower"] for r in records if r["lower"] is not None]
    up = [(r["upper"], r["upper_censored"]) for r in records if r["upper"] is not None]
    out["lower_median"] = gmedian(lw) if lw and len(lw) >= n / 2 else None
    out["upper_median"] = (gmedian([u for u, _ in up]) if up and len(up) >= n / 2
                           and sum(1 for _, c in up if c) < len(up) / 2 else None)
    out["status_counts"] = {}
    for r in records:
        out["status_counts"][r["status"]] = out["status_counts"].get(r["status"], 0) + 1
    return out


def rule(group: str, b: dict):
    """SPEC section 5: today's configured LR against the bounds; distances in grid steps."""
    lr = TODAY[group]
    res = {"lr": lr}
    if b["lower_edge_bound"] is not None:
        d = SPD * math.log10(b["lower_edge_bound"] / lr)
        res.update(steps_below_lower_bound=d, too_low=d > MARGIN)
    else:
        res.update(steps_below_lower_bound=None, too_low=False)
    if b["upper_edge_bound"] is not None:
        d = SPD * math.log10(lr / b["upper_edge_bound"])
        res.update(steps_above_upper_bound=d, too_high=d > MARGIN)
    else:
        res.update(steps_above_upper_bound=None, too_high=False)
    return res


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return a == b
    return float(a) == float(b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--band", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--frozen-def", choices=["package", "spec"], default="package",
                    help="package: frozen_moved when the summary's frozen_group_unchanged is false (the code's check, "
                         "which also compares every model.non_trainable_weights entry, metric counters included); "
                         "spec: frozen_moved only when a variable of the frozen group itself changed (SPEC section 2: "
                         "'every variable of the frozen group must equal its value at the sweep's start')")
    args = ap.parse_args(argv)
    dirs = sorted({Path(p) for d in args.run_dirs for p in glob.glob(d) if (Path(p) / "lr_range.json").exists()})
    mismatches, per_test = [], []
    lrs = schedule()
    recs = {"main": [], "indicator": []}
    for d in dirs:
        summ = json.loads((d / "lr_range.json").read_text(encoding="utf-8"))
        curves = read_curve(d)
        t = {"run": summ["run_id"], "slice": summ["layout"]["DATA_END"], "seed": summ["seed"], "groups": {}}
        for g in ("main", "indicator"):
            c, sg = curves[g], summ["groups"][g]
            # the schedule, the frozen group's LR and the recorded smoothing
            for k, lr in enumerate(c["lr"]):
                if lr != lrs[k]:
                    mismatches.append(f"{d.name} {g} lr[{k}] {lr!r} != {lrs[k]!r}")
            frozen_col = c["lr_indicator"] if g == "main" else c["lr_main"]
            if any(v != 0.0 for v in frozen_col):
                mismatches.append(f"{d.name} {g}: the frozen group's LR column is not 0.0 everywhere")
            if g == "main" and any(v != 0.0 for v in c["ind_logit_move"]):
                mismatches.append(f"{d.name} main: ind_logit_move is not exactly 0 at every step")
            fc = sg.get("frozen_check") or {}
            if args.frozen_def == "package":
                moved = not sg.get("frozen_group_unchanged", True)
            else:
                moved = int(fc.get("n_changed", 0)) > 0 or float(fc.get("max_abs_change", 0.0)) != 0.0
            a = analyse(c, frozen_moved=moved)
            for k, (x, y) in enumerate(zip(a["smoothed"], c["smoothed_recorded"])):
                if not same(x, y):
                    mismatches.append(f"{d.name} {g} smoothed[{k}] {x!r} != recorded {y!r}")
            band = sg.get("band") or {}
            checks = {"steps": (a["steps"], sg.get("steps")), "k_diverge": (a["k_diverge"], sg.get("k_diverge")),
                      "diverged_on": (a["diverged_on"], sg.get("diverged_on")),
                      "lr_diverge": (a["lr_diverge"], sg.get("lr_diverge")), "k_min": (a["k_min"], sg.get("k_min")),
                      "lr_at_min": (a["lr_at_min"], sg.get("lr_at_min")), "descent": (a["descent"], sg.get("descent")),
                      "rebound": (a["rebound"], sg.get("rebound")), "status": (a["status"], sg.get("status")),
                      "band.lower": (a["lower"], band.get("lower")), "band.lower_k": (a["lower_k"], band.get("lower_k")),
                      "band.upper": (a["upper"], band.get("upper")), "band.upper_k": (a["upper_k"], band.get("upper_k")),
                      "band.upper_censored": (a["upper_censored"], bool(band.get("upper_censored")))}
            for key, (x, y) in checks.items():
                if not same(x, y):
                    mismatches.append(f"{d.name} {g} {key}: re-derived {x!r} != recorded {y!r}")
            flat = None
            if g == "indicator" and c["eval"][0]:
                e0 = c["eval"][0]
                flat = max(abs(e / e0 - 1.0) for e in c["eval"][:41] if e is not None)
            t["groups"][g] = {"status": a["status"], "k_min": a["k_min"], "lr_at_min": a["lr_at_min"],
                              "k_diverge": a["k_diverge"], "diverged_on": a["diverged_on"], "descent": a["descent"],
                              "rebound": a["rebound"], "lower": a["lower"], "upper": a["upper"],
                              "upper_censored": a["upper_censored"], "masked_eval_max": max(c["masked_eval"]),
                              "masked_train_max": max(c["masked_train"]), "flat_start_max_rel": flat,
                              "eval_first": c["eval"][0], "frozen_group_unchanged": sg.get("frozen_group_unchanged"),
                              "frozen_group_vars_changed": fc.get("n_changed"),
                              "non_trainable_changed": fc.get("non_trainable_changed"),
                              "guard_zeroed_steps": [k for k, (gm, gi) in enumerate(zip(c["grad_norm_main"],
                                                                                        c["grad_norm_indicator"]))
                                                     if gm == 0.0 and gi == 0.0]}
            recs[g].append({"status": a["status"], "lower": a["lower"], "lower_k": a["lower_k"], "upper": a["upper"],
                            "upper_k": a["upper_k"], "upper_censored": a["upper_censored"]})
        per_test.append(t)
    agg = {g: bounds(recs[g]) for g in ("main", "indicator")}
    verdict = {g: rule(g, agg[g]) for g in ("main", "indicator")}
    band_cmp = None
    if args.band:
        import yaml

        doc = yaml.safe_load(Path(args.band).read_text(encoding="utf-8"))
        entry = doc["bands"][0]
        band_cmp = {"n_tests": entry.get("n_tests"), "rule": doc.get("rule")}
        if entry.get("n_tests") != len(dirs):
            mismatches.append(f"band n_tests {entry.get('n_tests')} != {len(dirs)} run directories")
        for g in ("main", "indicator"):
            bg = entry[g]
            for key in ("j", "level", "lower_edge_bound", "lower_edge_bound_k", "upper_edge_bound", "upper_edge_bound_k",
                        "lower_median", "upper_median"):
                if not same(agg[g][key], bg.get(key)):
                    mismatches.append(f"band {g} {key}: re-derived {agg[g][key]!r} != file {bg.get(key)!r}")
            counts = {k: v for k, v in (bg.get("status_counts") or {}).items() if v}
            if counts != agg[g]["status_counts"]:
                mismatches.append(f"band {g} status_counts: re-derived {agg[g]['status_counts']} != file {counts}")
            if any(k in bg for k in ("lower", "upper")):
                mismatches.append(f"band {g}: the group carries a 'lower' or 'upper' key (SPEC section 6 forbids it)")
        rb = doc.get("rule") or {}
        if rb != {"kind": "order_statistic", "alpha": ALPHA, "margin_steps": MARGIN, "steps_per_decade": SPD}:
            mismatches.append(f"band rule block {rb}")
    result = {"frozen_def": args.frozen_def, "n_run_dirs": len(dirs), "tests": per_test, "aggregate": agg,
              "today_against_bounds": verdict, "band_file": band_cmp, "mismatches": mismatches}
    text = json.dumps(result, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    for t in per_test:
        print(t["slice"], "s%s" % t["seed"], " | ".join(
            f"{g} {v['status']} k_min={v['k_min']} k_div={v['k_diverge']} lower={v['lower']} upper={v['upper']}"
            f"{' (c)' if v['upper_censored'] else ''} descent={v['descent']:.4f} rebound={v['rebound']}"
            if v["descent"] is not None else f"{g} {v['status']}" for g, v in t["groups"].items()))
    for g in ("main", "indicator"):
        a = agg[g]
        print(g, {k: a[k] for k in ("n", "j", "level", "lower_edge_bound", "lower_edge_bound_k", "upper_edge_bound",
                                    "upper_edge_bound_k", "lower_median", "upper_median", "status_counts")})
        print("  today:", verdict[g])
    print("MISMATCHES", len(mismatches))
    for m in mismatches[:40]:
        print("  ", m)
    return 0 if not mismatches else 1


if __name__ == "__main__":
    sys.exit(main())
