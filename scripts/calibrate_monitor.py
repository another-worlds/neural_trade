"""Calibrate the training monitor's thresholds on stored runs (NT-327, D-074; D-064's rule: calibrate once, freeze).

What it does (CPU only, no training):

1. Finds every stored ``metrics.jsonl`` that carries NT-037's health fields and replays it, epoch by epoch,
   through the monitor's epoch detectors (``neural_trade.training.monitor``: the very code a live run uses).
   A run is HEALTHY when every logged loss is finite and no non-finite step or masked loss term was ever counted
   (NT-036's counters). No stored run is known to be broken, so "healthy" means "nothing known wrong": a weak
   model is healthy here.
2. Splits the healthy runs into the CALIBRATION set (the earlier scenarios: acc_recheck_*, capacity_v1*, the NT-074
   and NT-114 checks) and the HOLDOUT (funnel_night_v1_*: later, with the hygiene bundle, so a threshold has to
   survive a change of default).
3. Derives each epoch detector's threshold from the calibration set ONLY, by one rule fixed here in advance: a
   run's statistic is the worst value over its epochs (largest for ``gt`` detectors, smallest for ``lt``);
   a SOFT threshold is the order statistic of that statistic over the calibration runs that leaves at most
   floor(ALPHA n) of them beyond it (so at most ALPHA of them fire it); a HARD threshold is HARD_MARGIN times the worst value seen on the calibration set (it fires on
   none of them). A detector with no stored values (it needs the output probe or the gradient probe) gets no
   threshold here; see ``--tiny`` and the thresholds file.
4. Writes, under ``--out``: the per-run statistics, the derived thresholds, every detector's false-alarm rate
   (the share of healthy runs that fire it at least once) on the calibration set and on the holdout, and a table.

    PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 python scripts/calibrate_monitor.py \\
        --runs <runs dir> --out runs/impl_logs/nt-327/calibration
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ALPHA = 0.05            # the stated false-alarm rate of a soft detector on healthy calibration runs
HARD_MARGIN = 1.5       # a hard threshold is this factor beyond the worst calibration value
CALIBRATION_SETS = ("acc_recheck_", "capacity_v1", "nt074_gpu_check", "nt114_gpu_check", "nt114_cpu_check")
HOLDOUT_SETS = ("funnel_night_v1_",)
HARD_DETECTORS = ("loss_growth",)
#: The structural bound of a detector: the point beyond which the phenomenon the detector is named for is plainly
#: present, whatever the healthy runs did. The threshold is the STRICTER of the rule's value and this bound
#: (a gt detector takes the larger, an lt detector the smaller), so a detector whose healthy statistic is
#: degenerate (always 0) does not fire on the first nonzero value. Fixed here before any threshold was derived.
STRUCTURAL = {
    "loss_flat": 0.01,              # the train loss improved by under 1% in 3 epochs
    "loss_growth": 2.0,             # the epoch train loss is more than double its best earlier epoch
    "oscillation_clipped": 0.25,    # e.g. half the steps clipped and half the loss moves reversing
    "value_share_low": 0.01,        # a core term is under 1% of the weighted loss
    "value_share_high": 0.80,       # one term is over 80% of it
    "p_up_collapsed": 0.02,         # the minority call is under 2% of the validation windows
    "periods_at_bounds": 0.25,      # a quarter of the learned periods sit at a bound
    "lambda_at_clamp": 0.50,        # half of the core loss weights sit at the calibration clamp
    "gap_growth": 0.50,             # the relative train-validation gap grew by 0.5 over 3 epochs
}
#: no stored run carries the gradient probe: structural thresholds
FIXED = {"grad_share_low": 1e-4, "grad_share_high": 0.95}
STEP_FLOORS = {"loss_spike": 4.0, "divergence": 20.0}


def read_rows(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def is_healthy(rows: List[Dict[str, Any]]) -> bool:
    if not rows or "grad_norm_max_main" not in rows[0]:
        return False
    for r in rows:
        for k in ("loss", "val_loss"):
            v = r.get(k)
            if v is None or not math.isfinite(float(v)):
                return False
        if (r.get("nonfinite_grad_steps") or 0) > 0:
            return False
        if any(v for k, v in r.items() if k.startswith(("masked_", "val_masked_")) and isinstance(v, (int, float))):
            return False
    return True


def run_context(run_dir: Path) -> Dict[str, float]:
    from neural_trade.core.config import Config

    try:
        cfg = Config.from_yaml(run_dir / "config.yaml")
    except Exception:
        cfg = Config()
    return {"period_lo": float(cfg.MOMENTUM_CLIP_MIN), "period_hi": float(cfg.momentum_clip_max),
            "lam_lo": float(cfg.CALIB_LAMBDA_MIN), "lam_hi": float(cfg.CALIB_LAMBDA_MAX)}


def replay_thresholds():
    from neural_trade.training.monitor import EPOCH_DETECTORS, Thresholds

    det = {n: {"severity": "soft", "threshold": 0.0, "params": {}} for n in EPOCH_DETECTORS}
    return Thresholds(data={"enabled": True, "detectors": det}, sha256="replay")


def replay(rows, ctx) -> Dict[str, List[float]]:
    from neural_trade.training.monitor import MonitorCore

    core = MonitorCore(replay_thresholds(), ctx)
    for r in rows:
        core.observe_epoch(r)
    return core.values


def scenario_of(path: Path, runs_root: Path) -> str:
    rel = path.relative_to(runs_root).parts
    return rel[1] if len(rel) > 1 and rel[0] in ("scenarios", "experiments") else rel[0]


def op_of(name: str) -> str:
    from neural_trade.training.monitor import EPOCH_DETECTORS

    return EPOCH_DETECTORS[name].op


def run_statistic(values: Dict[str, List[float]], name: str) -> Optional[float]:
    v = values.get(name)
    if not v:
        return None
    return max(v) if op_of(name) == "gt" else min(v)


def derive(stats_c: Dict[str, List[float]]) -> Dict[str, Dict[str, Any]]:
    from neural_trade.training.monitor import EPOCH_DETECTORS

    out: Dict[str, Dict[str, Any]] = {}
    for name in EPOCH_DETECTORS:
        v = np.array(stats_c.get(name, []), dtype=float)
        if len(v) == 0:
            out[name] = {"threshold": None, "n_runs": 0, "rule": "no stored values", "op": op_of(name)}
            continue
        op = op_of(name)
        if name in HARD_DETECTORS:
            thr = float(v.max() * HARD_MARGIN) if op == "gt" else float(v.min() / HARD_MARGIN)
            rule = f"hard: {HARD_MARGIN} x the {'largest' if op == 'gt' else 'smallest'} calibration value"
        else:
            # the order statistic that leaves at most floor(ALPHA * n) calibration runs beyond it (a plain
            # quantile interpolates and, with ties, fired on 6% of 66 runs at ALPHA = 5%)
            k = int(math.floor(ALPHA * len(v)))
            srt = np.sort(v)
            thr = float(srt[len(v) - 1 - k] if op == "gt" else srt[k])
            rule = (f"soft: the order statistic with at most floor({ALPHA:g} n) = {k} of {len(v)} per-run worst "
                    f"values beyond it")
        if name in STRUCTURAL:
            thr = max(thr, STRUCTURAL[name]) if op == "gt" else min(thr, STRUCTURAL[name])
            rule += f"; stricter of that and the structural bound {STRUCTURAL[name]:g}"
        out[name] = {"threshold": thr, "n_runs": int(len(v)), "rule": rule, "op": op,
                     "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}
    return out


def fire_rate(stats: Dict[str, List[float]], name: str, thr: Optional[float]) -> Optional[Dict[str, Any]]:
    v = stats.get(name, [])
    if thr is None or not v:
        return None
    op = op_of(name)
    n_fire = sum(1 for x in v if (x > thr if op == "gt" else x < thr))
    return {"fired": n_fire, "runs": len(v), "rate": n_fire / len(v)}


# ---------------------------------------------------------------------------------------------- tiny trainings
def tiny_runs(out: Path, seeds: int, epochs: int) -> Dict[str, Any]:
    """Train ``seeds`` x 2 healthy tiny CPU models (close-only and the default OHLCV catalogue) with a recording
    monitor (every step, no thresholds) and keep what stored runs lack: the output-probe statistics per epoch,
    the step-window ratios the two step detectors compute, and the callback's own cost."""
    import tempfile

    import pandas as pd

    import neural_trade.training.trainer as trainer_mod
    from neural_trade.core.config import Config
    from neural_trade.training.monitor import EPOCH_DETECTORS, Thresholds, TrainingMonitor

    rng = np.random.default_rng(0)
    close = (110_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=3000)))).astype(np.float64)
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 15.0, size=close.shape[0]))
    bars = pd.DataFrame({"datetime": pd.date_range("2025-10-11 02:30:00", periods=close.shape[0], freq="1min", tz="UTC"),
                         "open": open_, "high": np.maximum(open_, close) + spread,
                         "low": np.minimum(open_, close) - spread, "close": close,
                         "volume": rng.gamma(2.0, 20.0, size=close.shape[0])})
    tmp = Path(tempfile.mkdtemp(prefix="nt327_tiny_"))
    csv = tmp / "bars.csv"
    bars.to_csv(csv, index=False)
    det = {n: {"severity": "soft", "threshold": 0.0, "params": {}} for n in EPOCH_DETECTORS}
    det["loss_spike"] = {"severity": "soft", "threshold": 1e18, "params": {"window": 20, "min_points": 8}}
    det["divergence"] = {"severity": "hard", "threshold": 1e18, "params": {"warmup_windows": 5, "consecutive": 3}}
    th = Thresholds(data={"enabled": True, "every_steps": 1, "probe_samples": 256, "detectors": det}, sha256="recording")
    made: List[Any] = []

    def recording(cfg, run_dir=None, *, val_x=None, val_y=None, run_id=None, thresholds_path=None):
        m = TrainingMonitor(None, thresholds=th, probe_x=np.asarray(val_x)[:256], probe_y=np.asarray(val_y)[:256])
        made.append(m)
        return m

    trainer_mod.build_monitor = recording
    records = []
    for kind in ("close_only", "ohlcv_default", "ohlcv_hygiene"):
        for seed in range(seeds):
            cfg = Config()
            cfg.EPOCHS, cfg.BATCH_SIZE, cfg.MAX_SEQUENCE_COUNT, cfg.SEED = epochs, 16, 600, seed
            cfg.PATIENCE = cfg.EARLY = 50
            cfg.CSV_PATH = str(csv)
            if kind == "close_only":
                cfg.INPUT_SERIES = ["close"]
                cfg.INDICATOR_FAMILIES = {}
                cfg.MA_SPANS, cfg.RSI_PERIODS, cfg.BB_PERIODS = [5], [14], [20]
                cfg.MACD_SETTINGS = [{"fast": 12, "slow": 26, "signal": 9}]
            if kind == "ohlcv_hygiene":     # D-073's bundle, set here (the defaults are NT-323's to change)
                cfg.DIRECTION_SKIP_INIT, cfg.DIRECTION_SKIP_STANDARDIZE, cfg.DIRECTION_DEEP_ZERO_INIT = "logistic", True, True
                cfg.VARIANCE_CONTEXT, cfg.TRUNK_INPUT_NORM, cfg.LAMBDA_EXTENDED_TREND = True, "standardize", 0.0
            cfg.validate()
            made.clear()
            trainer_mod.train_and_evaluate(config=cfg, epochs=epochs, force=True, calibrate=True, fit_calibration=False,
                                           save_artifacts=False)
            m = made[-1]
            probe = [{k: v for k, v in r.items() if k.startswith("probe/")} for r in m.core.history]
            records.append({"kind": kind, "seed": seed, "epochs": len(m.core.history), "probe_per_epoch": probe,
                            "step_values": m.core.step_values, "values": m.core.values, "cost": m.cost(),
                            "epoch_loss": [r.get("loss") for r in m.core.history]})
            print(kind, seed, "done", flush=True)
    out.write_text(json.dumps(records, indent=1), encoding="utf-8")
    return {"runs": len(records)}


def tiny_rule(tiny: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Thresholds for the detectors stored runs cannot calibrate, from the healthy tiny trainings (``--tiny``):
    an lt detector gets a tenth of the smallest healthy value, a gt detector ten times the largest (a ratio-like
    statistic) or 1.25 times the largest with a floor (a fraction); the step detectors get ten times the largest
    healthy window ratio, floored at STEP_FLOORS."""
    def vals(key):
        return [p[key] for r in tiny for p in r["probe_per_epoch"] if key in p]
    pu = [v for k in ("probe/p_up_std_h0", "probe/p_up_std_h1", "probe/p_up_std_h2") for v in vals(k)]
    sg = [v for k in ("probe/sigma_ratio_h0", "probe/sigma_ratio_h1", "probe/sigma_ratio_h2") for v in vals(k)]
    gr = vals("probe/gru_saturation")
    spike = [x for r in tiny for x in r["step_values"]["loss_spike"]]
    div = [x for r in tiny for x in r["step_values"]["divergence"]]
    return {
        "p_up_constant": {"threshold": min(pu) / 10, "rule": "lt: a tenth of the smallest healthy tiny value",
                          "observed": [min(pu), max(pu)], "n": len(pu)},
        "sigma_collapse": {"threshold": min(sg) / 10, "rule": "lt: a tenth of the smallest healthy tiny value",
                           "observed": [min(sg), max(sg)], "n": len(sg)},
        "sigma_explode": {"threshold": max(sg) * 10, "rule": "gt: ten times the largest healthy tiny value",
                          "observed": [min(sg), max(sg)], "n": len(sg)},
        "gru_saturation": {"threshold": max(1.25 * max(gr), 0.9),
                           "rule": "gt: 1.25 x the largest healthy tiny value, at least 0.9",
                           "observed": [min(gr), max(gr)], "n": len(gr)},
        "loss_spike": {"threshold": max(10 * max(spike), STEP_FLOORS["loss_spike"]),
                       "observed": [min(spike), max(spike)], "n": len(spike),
                       "rule": "gt: ten times the largest healthy single-step window ratio, at least "
                               + format(STEP_FLOORS["loss_spike"], "g")},
        "divergence": {"threshold": max(10 * max(div), STEP_FLOORS["divergence"]),
                       "observed": [min(div), max(div)], "n": len(div),
                       "rule": "gt (hard): ten times the largest healthy ratio to the starting level, at least "
                               + format(STEP_FLOORS["divergence"], "g")},
    }


def build_yaml(derived: Dict[str, Dict[str, Any]], tiny: Dict[str, Dict[str, Any]], n_runs, out_path: Path) -> None:
    """Write the thresholds file. Run once; the file is then frozen (its sha256 is committed beside the output)."""
    from neural_trade.training.monitor import ALL_DETECTORS

    params = {"loss_flat": {"epochs": 3}, "oscillation_clipped": {"window": 4},
              "grad_share_low": {"group": "trunk", "core_terms": ["point", "dir", "crps", "nll"]},
              "grad_share_high": {"group": "trunk"},
              "value_share_low": {"core_terms": ["point", "dir", "crps", "nll"]},
              "p_up_collapsed": {"min_epoch": 2}, "gru_saturation": {"bound": 0.99},
              "periods_at_bounds": {"rel_tol": 0.01},
              "lambda_at_clamp": {"terms": ["lambda_point", "lambda_dir", "lambda_crps", "lambda_var"]},
              "gap_growth": {"epochs": 3}, "val_below_baseline": {"min_epoch": 2},
              "loss_spike": {"window": 20, "min_points": 8},
              "divergence": {"warmup_windows": 5, "consecutive": 3}}
    det: Dict[str, Any] = {}
    why: Dict[str, str] = {}
    for name, info in ALL_DETECTORS.items():
        if name in derived and derived[name]["threshold"] is not None:
            thr, why[name] = derived[name]["threshold"], derived[name]["rule"] + " (n=%d runs)" % derived[name]["n_runs"]
        elif name in tiny:
            thr = tiny[name]["threshold"]
            why[name] = tiny[name]["rule"] + " (observed %s, n=%d)" % (
                [float("%.4g" % x) for x in tiny[name]["observed"]], tiny[name]["n"])
        elif name in FIXED:
            thr, why[name] = FIXED[name], "structural: no stored run carries the gradient probe (PROBE_GRADIENTS was off)"
        else:
            raise SystemExit("no threshold for " + name)
        sev = "hard" if name in HARD_DETECTORS or name == "divergence" else "soft"
        det[name] = {"severity": sev, "op": info.op, "threshold": float("%.4g" % thr), "params": params.get(name, {})}
    lines = ["# Training-monitor thresholds, v1 (NT-327, D-074). FROZEN: calibrated once by scripts/calibrate_monitor.py",
             "# and never tuned afterwards (D-064). A change is a new file, v2, named by whatever study uses it.",
             "# Calibration: %d healthy stored runs (acc_recheck_*, capacity_v1*, NT-074/NT-114 checks);" % n_runs["calibration"],
             "# holdout %d (funnel_night_v1_*). Soft false-alarm rate on the calibration set <= %g; a hard" % (n_runs["holdout"], ALPHA),
             "# detector fires on none of them. Tiny-training rules: scripts/calibrate_monitor.py --tiny.",
             "# Rule per detector:"]
    lines += ["#   %s: %s" % (n, w) for n, w in why.items()]
    lines += ["", "version: 1", "enabled: true          # the trainer builds the monitor unless this is false",
              "every_steps: 10        # step detectors read the loss of the last N batches (TRAIN_METRICS_EVERY's cadence)",
              "probe_samples: 256     # validation windows the output probe runs on, once per epoch end",
              "max_alarms_per_detector: 5   # alarms.jsonl lines per detector per run (later ones only count)", "",
              "detectors:"]
    for name, d in det.items():
        lines.append("  %s:" % name)
        lines.append("    severity: %s" % d["severity"])
        lines.append("    op: %s" % d["op"])
        lines.append("    threshold: %g" % d["threshold"])
        lines.append("    params: %s" % json.dumps(d["params"]))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _frac(c) -> str:
    return "n/a" if c is None else "%d/%d" % (c["fired"], c["runs"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True, help="the runs directory to scan (read only)")
    ap.add_argument("--out", required=True, help="where the calibration output goes")
    ap.add_argument("--tiny", default=None, help="instead: record tiny healthy CPU trainings into this json file")
    ap.add_argument("--tiny-seeds", type=int, default=3)
    ap.add_argument("--tiny-epochs", type=int, default=6)
    ap.add_argument("--tiny-json", default=None, help="the --tiny output to use for the probe and step detectors")
    ap.add_argument("--write-yaml", default=None, help="write the thresholds file here (needs --tiny-json); once")
    args = ap.parse_args(argv)
    runs_root = Path(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.tiny:
        print(tiny_runs(Path(args.tiny), args.tiny_seeds, args.tiny_epochs))
        return 0

    per_set: Dict[str, Dict[str, List[float]]] = {"calibration": {}, "holdout": {}}
    n_runs = {"calibration": 0, "holdout": 0, "other_scenarios_or_unhealthy": 0}
    table = []
    for path in sorted(runs_root.rglob("metrics.jsonl")):
        rows = read_rows(path)
        sc = scenario_of(path, runs_root)
        which = ("calibration" if sc.startswith(CALIBRATION_SETS) else
                 "holdout" if sc.startswith(HOLDOUT_SETS) else None)
        if which is None or not is_healthy(rows):
            if rows and "grad_norm_max_main" in rows[0]:
                n_runs["other_scenarios_or_unhealthy"] += 1
            continue
        values = replay(rows, run_context(path.parent))
        n_runs[which] += 1
        rec = {"run": str(path.parent.relative_to(runs_root)).replace("\\", "/"), "set": which, "epochs": len(rows)}
        for name in values:
            s = run_statistic(values, name)
            if s is not None:
                per_set[which].setdefault(name, []).append(s)
                rec[name] = s
        table.append(rec)

    derived = derive(per_set["calibration"])
    rates = {name: {w: fire_rate(per_set[w], name, d["threshold"]) for w in ("calibration", "holdout")}
             for name, d in derived.items()}
    (out / "calibration_run_statistics.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    (out / "calibration_thresholds.json").write_text(json.dumps(
        {"alpha": ALPHA, "hard_margin": HARD_MARGIN, "n_runs": n_runs, "calibration_sets": CALIBRATION_SETS,
         "holdout_sets": HOLDOUT_SETS, "derived": derived}, indent=1), encoding="utf-8")
    (out / "calibration_false_alarm_rates.json").write_text(json.dumps(rates, indent=1), encoding="utf-8")
    lines = [f"healthy runs: calibration {n_runs['calibration']}, holdout {n_runs['holdout']}; "
             f"other scenarios or unhealthy (not used): {n_runs['other_scenarios_or_unhealthy']}", "",
             "| detector | op | threshold | calibration fired | holdout fired | calibration min / median / max |",
             "|---|---|---|---|---|---|"]
    for name, d in derived.items():
        thr = "n/a" if d["threshold"] is None else format(d["threshold"], ".5g")
        spread = "n/a" if "min" not in d else "%.4g / %.4g / %.4g" % (d["min"], d["median"], d["max"])
        lines.append(f"| {name} | {d['op']} | {thr} | {_frac(rates[name]['calibration'])} | "
                     f"{_frac(rates[name]['holdout'])} | {spread} |")
    (out / "calibration_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if args.write_yaml:
        if not args.tiny_json:
            raise SystemExit("--write-yaml needs --tiny-json")
        tiny = tiny_rule(json.loads(Path(args.tiny_json).read_text(encoding="utf-8")))
        (out / "calibration_tiny_thresholds.json").write_text(json.dumps(tiny, indent=1), encoding="utf-8")
        build_yaml(derived, tiny, n_runs, Path(args.write_yaml))
    return 0


if __name__ == "__main__":
    sys.exit(main())
