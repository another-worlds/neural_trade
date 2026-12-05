"""An independent re-derivation of lr_range_v2's numbers (NT-329 criterion 3) from the raw curves.

It re-implements SPEC sections 2-4 (runs/experiments/lr_range_v2/SPEC.md) from the SPEC's text, without
``neural_trade.experiments.lr_range``: the schedule, the bias-corrected moving average, the divergence rule, the lowest
smoothed loss, the status, each sweep's band and the aggregate band. It reads every test's ``lr_range_curve.csv`` and
compares each sweep with its ``lr_range.json`` and the aggregate with ``configs/lr_bands_v1.yaml``. It then places
today's configured LRs against the aggregate band: the values each test recorded at run time (``lr_range.json``
``configured`` and the run's ``config.yaml``), and ``configs/default.yaml`` loaded as a default run loads it.

    $PY runs/experiments/lr_range_v2/check_band.py [--runs runs/experiments/lr_range_v2/runs] [--json out.json]

CPU only, no TensorFlow (it imports ``neural_trade.core.config`` to load the default config).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import yaml

WT = Path(__file__).resolve().parents[3]
# SPEC sections 2-4, typed from the SPEC's text (not imported from the code)
LR_LO, LR_HI, SPD, BETA, RISE, MIN_DESCENT, START_STEPS, LOWER_DIV, UPPER_DIV = 1e-6, 1.0, 20, 0.9, 3.0, 0.01, 2, 10.0, 3.0
GROUPS = ("main", "indicator")


def schedule() -> list[float]:
    k_max = round(SPD * math.log10(LR_HI / LR_LO))
    return [LR_LO * 10.0 ** (k / SPD) for k in range(k_max + 1)]


def analyse(losses: list[float], lrs: list[float]) -> dict:
    """SPEC section 3 on the losses of the steps that ran."""
    a, s, best, k_div = 0.0, [], None, None
    for k, loss in enumerate(losses):
        if not math.isfinite(loss):
            s.append(None)
            k_div = k
            break
        a = BETA * a + (1 - BETA) * loss
        sk = a / (1 - BETA ** (k + 1))
        s.append(sk)
        if k >= 1 and sk > best + RISE * abs(best):
            k_div = k
            break
        best = sk if best is None else min(best, sk)
    end = k_div if k_div is not None else len(s)
    pts = [(v, k) for k, v in enumerate(s[:end]) if v is not None]
    v_min, k_min = min(pts) if pts else (None, None)          # (value, index): the first index wins a tie
    descent = (s[0] - v_min) / max(abs(s[0]), 1e-12) if pts else None
    if k_div is not None and k_div <= START_STEPS:
        status = "diverged_at_start"
    elif descent is None or descent < MIN_DESCENT:
        status = "no_descent"
    elif k_div is None and k_min == len(lrs) - 1:
        status = "min_at_end"
    else:
        status = "ok"
    lr_div = lrs[k_div] if k_div is not None else None
    if status == "diverged_at_start":
        band = {"lower": None, "lower_censored": False, "upper": None, "upper_censored": False}
    else:
        band = {"lower": lrs[k_min] / LOWER_DIV if status == "ok" else None, "lower_censored": status == "min_at_end",
                "upper": (lr_div if lr_div is not None else lrs[-1]) / UPPER_DIV, "upper_censored": lr_div is None}
    return {"status": status, "steps": len(losses), "k_min": k_min, "lr_at_min": lrs[k_min] if k_min is not None else None,
            "smoothed_min": v_min, "descent": descent, "k_diverge": k_div, "lr_diverge": lr_div, "band": band,
            "stopped_at_divergence": (k_div is None and len(losses) == len(lrs)) or (k_div == len(losses) - 1)}


def median(values: list[float], *, geometric_even: bool = True) -> float:
    v = sorted(values)
    n = len(v)
    if n % 2:
        return v[n // 2]
    lo, hi = v[n // 2 - 1], v[n // 2]
    return math.sqrt(lo * hi) if geometric_even else (lo + hi) / 2


def round_sig(x: float | None, up: bool, digits: int = 3) -> float | None:
    if x is None:
        return None
    q = 10.0 ** (math.floor(math.log10(x)) - (digits - 1))
    m = math.ceil(x / q - 1e-9) if up else math.floor(x / q + 1e-9)
    return float(f"{m * q:.{digits}g}")


def aggregate(bands: list[dict]) -> dict:
    """SPEC section 4 over the tests of one configuration."""
    n = len(bands)
    lowers = [b["lower"] for b in bands if b["lower"] is not None]
    uppers = [(b["upper"], b["upper_censored"]) for b in bands if b["upper"] is not None]
    n_cens = sum(c for _, c in uppers)
    out = {"n_tests": n, "n_lower": len(lowers), "n_upper": len(uppers), "n_upper_censored": n_cens,
           "lower": None, "lower_censored": False, "upper": None, "upper_censored": False,
           "lower_raw_median_geometric": None, "lower_raw_median_arithmetic": None, "upper_raw_median": None}
    if lowers and len(lowers) >= n / 2:
        out["lower_raw_median_geometric"] = median(lowers)
        out["lower_raw_median_arithmetic"] = median(lowers, geometric_even=False)
        out["lower"] = round_sig(median(lowers), up=False)
    else:
        out["lower_censored"] = True
    if uppers and len(uppers) >= n / 2:
        if n_cens >= len(uppers) / 2:
            out["upper_censored"] = True
        else:
            out["upper_raw_median"] = median([u for u, _ in uppers])
            out["upper"] = round_sig(out["upper_raw_median"], up=True)
    return out


def close(a, b, rel=1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(float(a) - float(b)) <= rel * max(abs(float(a)), abs(float(b))) + 1e-15


def position(value: float, band: dict) -> tuple[str, float | None]:
    lo, hi = band.get("lower"), band.get("upper")
    if lo is not None and value < lo:
        return "below", lo / value
    if hi is not None and value > hi:
        return "above", value / hi
    return "inside", None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/experiments/lr_range_v2/runs")
    ap.add_argument("--band-file", default="configs/lr_bands_v1.yaml")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    lrs = schedule()
    runs = sorted(p for p in (WT / args.runs).iterdir() if (p / "lr_range.json").exists())
    mismatches, tests = [], []
    for rd in runs:
        summ = json.loads((rd / "lr_range.json").read_text(encoding="utf-8"))
        cfg = yaml.safe_load((rd / "config.yaml").read_text(encoding="utf-8"))
        sw = summ["sweep"]
        for key, val in (("lr_lo", LR_LO), ("lr_hi", LR_HI), ("steps_per_decade", SPD), ("beta", BETA),
                         ("diverge_rise", RISE), ("min_descent", MIN_DESCENT), ("lower_divisor", LOWER_DIV),
                         ("upper_divisor", UPPER_DIV)):
            if not close(sw[key], val):
                mismatches.append(f"{rd.name}: sweep {key} {sw[key]} != SPEC {val}")
        rows = list(csv.DictReader(open(rd / "lr_range_curve.csv", encoding="utf-8")))
        t = {"run_id": rd.name, "data_end": summ["layout"]["DATA_END"], "seed": summ["seed"],
             "n_train": summ["layout"]["n_train"], "batch": summ["layout"]["batch"], "identity": summ["identity"],
             "configured": summ["configured"],
             "config_yaml": {"LR": cfg.get("LR"), "INDICATOR_LR_MULT": cfg.get("INDICATOR_LR_MULT"),
                             "BATCH_SIZE": cfg.get("BATCH_SIZE"), "GRAD_CLIP_NORM": cfg.get("GRAD_CLIP_NORM"),
                             "DETERMINISTIC_GRU": cfg.get("DETERMINISTIC_GRU"), "OPTIMIZER_NAME": cfg.get("OPTIMIZER_NAME"),
                             "INDICATOR_OPTIMIZER_NAME": cfg.get("INDICATOR_OPTIMIZER_NAME"),
                             "SEEDED_STOCHASTIC_LAYERS": cfg.get("SEEDED_STOCHASTIC_LAYERS")},
             "groups": {}}
        for g in GROUPS:
            gr = [r for r in rows if r["group"] == g]
            if not gr:
                t["groups"][g] = {"status": "not_run"}
                continue
            steps = [int(r["step"]) for r in gr]
            if steps != list(range(len(gr))):
                mismatches.append(f"{rd.name} {g}: steps not 0..{len(gr) - 1}")
            for r in gr:
                if not close(float(r["lr"]), lrs[int(r["step"])], 1e-12):
                    mismatches.append(f"{rd.name} {g} step {r['step']}: lr {r['lr']} != schedule {lrs[int(r['step'])]}")
                    break
            fixed = "lr_indicator" if g == "main" else "lr_main"
            fixed_vals = {float(r[fixed]) for r in gr}
            want = summ["configured"]["lr_indicator" if g == "main" else "lr_main"]
            if len(fixed_vals) != 1 or not close(fixed_vals.pop(), want):
                mismatches.append(f"{rd.name} {g}: the fixed LR ({fixed}) is not the configured {want}")
            losses = [float(r["loss"]) if r["loss"] not in ("", "nan", "inf", "-inf") else float("nan") for r in gr]
            mine = analyse(losses, lrs)
            theirs = summ["groups"][g]
            for key in ("status", "steps", "k_min", "lr_at_min", "k_diverge", "lr_diverge"):
                if not close(mine[key], theirs.get(key)):
                    mismatches.append(f"{rd.name} {g}: {key} mine {mine[key]} vs lr_range.json {theirs.get(key)}")
            for key in ("lower", "lower_censored", "upper", "upper_censored"):
                if not close(mine["band"][key], theirs["band"].get(key)):
                    mismatches.append(f"{rd.name} {g}: band {key} mine {mine['band'][key]} vs {theirs['band'].get(key)}")
            if not mine["stopped_at_divergence"]:
                mismatches.append(f"{rd.name} {g}: the sweep did not stop at its divergence step")
            t["groups"][g] = {**mine, "lr_steepest": theirs.get("lr_steepest"), "diverged_on": theirs.get("diverged_on"),
                              "loss_first": losses[0], "seconds": theirs.get("seconds"),
                              "sec_per_step": theirs.get("sec_per_step")}
        tests.append(t)
    idents = sorted({t["identity"] for t in tests})
    agg = {g: aggregate([t["groups"][g]["band"] for t in tests if t["groups"][g].get("status") != "not_run"])
           for g in GROUPS}
    out = {"n_tests": len(tests), "identities": idents, "tests": tests, "aggregate": agg, "mismatches": mismatches}
    # the band file, when written
    bf = WT / args.band_file
    doc = yaml.safe_load(bf.read_text(encoding="utf-8")) if bf.exists() else None
    if doc and doc.get("status") == "measured":
        entry = next((b for b in doc["bands"] if b.get("identity") in idents), None)
        out["band_file"] = {"status": doc.get("status"), "spec_sha256": doc.get("spec_sha256"),
                            "entry_identity": entry.get("identity") if entry else None}
        if entry:
            for g in GROUPS:
                for key in ("lower", "lower_censored", "upper", "upper_censored", "n_tests", "n_lower", "n_upper",
                            "n_upper_censored"):
                    if not close(agg[g][key], entry[g].get(key)):
                        mismatches.append(f"band file {g} {key}: {entry[g].get(key)} vs mine {agg[g][key]}")
            if sorted(entry.get("runs") or []) != sorted(t["run_id"] for t in tests):
                mismatches.append("band file runs differ from the tests read")
    else:
        out["band_file"] = {"status": doc.get("status") if doc else "missing"}
    # today's configured LRs, as each test recorded them at run time, and configs/default.yaml as a default run loads it
    rec_main = sorted({t["configured"]["lr_main"] for t in tests})
    rec_ind = sorted({t["configured"]["lr_indicator"] for t in tests})
    rec_mult = sorted({t["configured"]["INDICATOR_LR_MULT"] for t in tests})
    sys.path.insert(0, str(WT / "src"))
    from neural_trade.cli import _load_config        # the default run's loader

    dcfg = _load_config(str(WT / "configs" / "default.yaml"), {})
    d_main, d_mult = float(dcfg.LR), float(dcfg.INDICATOR_LR_MULT)
    out["configured"] = {"recorded_lr_main": rec_main, "recorded_lr_indicator": rec_ind,
                         "recorded_INDICATOR_LR_MULT": rec_mult, "default_yaml_LR": d_main,
                         "default_yaml_INDICATOR_LR_MULT": d_mult, "default_yaml_lr_indicator": d_main * d_mult}
    out["positions"] = {}
    for g, value in (("main", d_main), ("indicator", d_main * d_mult)):
        side, factor = position(value, agg[g])
        out["positions"][g] = {"value": value, "band": [agg[g]["lower"], agg[g]["upper"]],
                               "lower_censored": agg[g]["lower_censored"], "upper_censored": agg[g]["upper_censored"],
                               "position": side, "factor": factor,
                               "ratio_to_lower": (agg[g]["lower"] / value) if agg[g]["lower"] else None,
                               "ratio_to_upper": (value / agg[g]["upper"]) if agg[g]["upper"] else None}
    try:
        from neural_trade.training.preflight import check_lr_band, lr_band_identity, lr_bands_path

        rec, findings = check_lr_band(dcfg.to_dict())
        out["default_run_lr_band"] = {"file": str(lr_bands_path()), "identity": lr_band_identity(dcfg.to_dict()),
                                      "record": rec, "findings": [f.__dict__ if hasattr(f, "__dict__") else str(f)
                                                                  for f in findings]}
    except Exception as exc:   # report, never hide
        out["default_run_lr_band"] = {"error": repr(exc)}
    text = json.dumps(out, indent=2, default=str)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_tests", "identities", "aggregate", "configured", "positions", "band_file",
                                          "mismatches")}, indent=2, default=str))
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
