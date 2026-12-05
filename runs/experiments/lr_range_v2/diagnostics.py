"""Post-hoc diagnostics of lr_range_v2's curves, for the lead's review of the band (NT-329). NOT a SPEC rule: nothing here
changes the band, which SPEC section 4 alone decides (configs/lr_bands_v1.yaml). Descriptive only, from the curves the
tests wrote (``lr_range_curve.csv``), the 9 band tests in ``runs/`` and the 3 runs of slice 2021-05-19 seed 0 (test 1
and its two timing-only re-runs in ``timing_runs/``).

- the noise of the band edges: the per-test edges, by slice; the order-statistic interval of the median over the 9
  tests (distribution-free for independent tests; the 9 share 3 slices, so the real uncertainty is wider);
- the run-to-run spread: the same slice, seed, code and config three times (cuDNN GRU, the fast default path);
- where each minimum sits: steps from the top of the sweep, and how far the smoothed loss rose from its minimum to the
  sweep's last step;
- the main sweep's curve near the configured LR (1e-3, step 60), and the first LR above the minimum where the smoothed
  loss is 25% above it (a descriptive harm onset; the SPEC's divergence rule is 300% above);
- the indicator sweep's descent reached by the configured indicator LR (5e-3, about step 74), where the main group has
  trained 74 steps at 1e-3.

    $PY runs/experiments/lr_range_v2/diagnostics.py [--json runs/experiments/lr_range_v2/diagnostics.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from math import comb
from pathlib import Path

WT = Path(__file__).resolve().parents[3]
STUDY = WT / "runs" / "experiments" / "lr_range_v2"
LR_LO, SPD, BETA, K = 1e-6, 20, 0.9, 120


def lr_at(k: int) -> float:
    return LR_LO * 10.0 ** (k / SPD)


def smooth(losses):
    a, out = 0.0, []
    for k, x in enumerate(losses):
        a = BETA * a + (1 - BETA) * x
        out.append(a / (1 - BETA ** (k + 1)))
    return out


def order_stat_interval(values, lo_rank: int, hi_rank: int):
    """[x(lo_rank), x(hi_rank)] (1-based) and its coverage for the median of n independent draws."""
    v, n = sorted(values), len(values)
    below = sum(comb(n, j) for j in range(lo_rank)) / 2 ** n            # P(Bin(n, 1/2) <= lo_rank - 1)
    return [v[lo_rank - 1], v[hi_rank - 1]], 1 - 2 * below


def read_test(rd: Path) -> dict:
    s = json.loads((rd / "lr_range.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(rd / "lr_range_curve.csv", encoding="utf-8")))
    out = {"run_id": rd.name, "data_end": s["layout"]["DATA_END"], "seed": s["seed"], "groups": {}}
    for g in ("main", "indicator"):
        gr = [r for r in rows if r["group"] == g]
        losses = [float(r["loss"]) for r in gr]
        sm = smooth(losses)
        summ = s["groups"][g]
        k_min, k_div = summ["k_min"], summ["k_diverge"]
        last = (k_div - 1) if k_div is not None else len(sm) - 1        # the last step before the divergence
        d = {"status": summ["status"], "k_min": k_min, "lr_at_min": summ["lr_at_min"], "k_diverge": k_div,
             "lr_diverge": summ["lr_diverge"], "lower": summ["band"]["lower"], "upper": summ["band"]["upper"],
             "upper_censored": summ["band"]["upper_censored"], "steps_from_top": K - k_min,
             "decades_from_top": round((K - k_min) / SPD, 2), "s0": sm[0], "s_min": sm[k_min], "s_last": sm[last],
             "rise_min_to_last": (sm[last] - sm[k_min]) / abs(sm[k_min])}
        if g == "main":
            k_cfg = 60                                                    # lr_at(60) = 1e-3, the configured main LR
            d["s_at_configured"] = sm[k_cfg] if k_cfg < len(sm) else None
            d["s_at_configured_over_min"] = d["s_at_configured"] / sm[k_min] if d["s_at_configured"] else None
            onset = next((k for k in range(k_min + 1, last + 1) if sm[k] >= 1.25 * sm[k_min]), None)
            d["k_rise25"], d["lr_rise25"] = onset, (lr_at(onset) if onset is not None else None)
            d["max_rise_before_divergence"] = (max(sm[k_min:last + 1]) - sm[k_min]) / abs(sm[k_min])
        else:
            k_cfg = round(SPD * math.log10(0.005 / LR_LO))               # 74: lr_at(74) = 5.01e-3 ~ the configured
            d["k_configured"], d["lr_at_k_configured"] = k_cfg, lr_at(k_cfg)
            d["descent_fraction_by_configured"] = (sm[0] - sm[k_cfg]) / (sm[0] - sm[k_min])
        out["groups"][g] = d
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    band = sorted((STUDY / "runs").iterdir())
    timing = sorted((STUDY / "timing_runs").iterdir())
    tests = [read_test(rd) for rd in band if (rd / "lr_range.json").exists()]
    reruns = [read_test(rd) for rd in timing if (rd / "lr_range.json").exists()]
    res: dict = {"tests": tests, "reruns_of_test1": reruns}
    for g in ("main", "indicator"):
        lowers = [t["groups"][g]["lower"] for t in tests if t["groups"][g]["lower"] is not None]
        n = len(lowers)
        r = {"n_lower": n, "lowers_sorted": sorted(lowers)}
        if n == 9:
            r["median_interval_x2_x8"], r["coverage_x2_x8"] = order_stat_interval(lowers, 2, 8)
        elif n == 7:
            r["median_interval_x2_x6"], r["coverage_x2_x6"] = order_stat_interval(lowers, 2, 6)
            r["median_interval_x1_x7"], r["coverage_x1_x7"] = order_stat_interval(lowers, 1, 7)
        by_slice: dict = {}
        for t in tests:
            by_slice.setdefault(t["data_end"], []).append(t["groups"][g]["lr_at_min"])
        r["lr_at_min_by_slice"] = by_slice
        if g == "main":
            r["n_lower_above_1e-3"] = sum(x > 1e-3 for x in lowers)
            r["n_lower_at_or_below_1e-3"] = sum(x <= 1e-3 for x in lowers)
        r["steps_from_top"] = [t["groups"][g]["steps_from_top"] for t in tests]
        r["rise_min_to_last"] = [round(t["groups"][g]["rise_min_to_last"], 4) for t in tests]
        res[g] = r
    # the same slice, seed, code and config three times: test 1 and its two re-runs
    trio = [t for t in tests if str(t["data_end"]).startswith("2021-05-19") and t["seed"] == 0] + reruns
    res["run_to_run_2021_s0"] = {g: {"lr_at_min": [t["groups"][g]["lr_at_min"] for t in trio],
                                     "k_min": [t["groups"][g]["k_min"] for t in trio],
                                     "lr_diverge": [t["groups"][g]["lr_diverge"] for t in trio],
                                     "lower": [t["groups"][g]["lower"] for t in trio]}
                                 for g in ("main", "indicator")}
    text = json.dumps(res, indent=2, default=str)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
    # a compact table
    print(f"{'test':<34} {'grp':<5} {'status':<10} {'k_min':>5} {'lr_at_min':>10} {'k_div':>5} {'lr_div':>9} "
          f"{'top-k':>5} {'rise':>7} extra")
    for t in tests + reruns:
        for g in ("main", "indicator"):
            d = t["groups"][g]
            extra = (f"s@1e-3/s_min {d['s_at_configured_over_min']:.3f}, rise25 at {d['lr_rise25']}, "
                     f"max rise {d['max_rise_before_divergence']:.3f}" if g == "main" else
                     f"descent by 5e-3: {d['descent_fraction_by_configured']:.3f}")
            print(f"{t['run_id'][17:]:<34} {g[:5]:<5} {d['status']:<10} {d['k_min']:>5} {d['lr_at_min']:>10.4g} "
                  f"{str(d['k_diverge']):>5} {str(round(d['lr_diverge'], 4) if d['lr_diverge'] else None):>9} "
                  f"{d['steps_from_top']:>5} {d['rise_min_to_last']:>7.3f} {extra}")
    for g in ("main", "indicator"):
        print(g, json.dumps({k: v for k, v in res[g].items() if k not in ("steps_from_top", "rise_min_to_last")},
                            default=str))
    print("run-to-run 2021 s0:", json.dumps(res["run_to_run_2021_s0"], default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
