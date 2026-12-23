"""Calibrate the training monitor's thresholds on stored runs (NT-327, D-074; D-064's rule: calibrate once, freeze).

What it does (CPU only, no training):

1. Finds every stored ``metrics.jsonl`` that carries NT-037's health fields and replays it, epoch by epoch,
   through the monitor's epoch detectors (``neural_trade.training.monitor``: the very code a live run uses).
   A run is HEALTHY when every logged loss is finite and no non-finite step or masked loss term was ever counted
   (NT-036's counters). No stored run is known to be broken, so "healthy" means "nothing known wrong": a weak
   model is healthy here.
2. Uses ALL healthy runs as the calibration set (repair round 1: calibrating on a subset left two soft detectors
   above the stated rate on the rest). Control-like and hygiene runs (D-073's switches on in the run's config) are
   reported separately, as information.
3. Derives each epoch detector's threshold by one rule fixed in advance: a run's statistic is the worst value over
   its epochs (largest for ``gt`` detectors, smallest for ``lt``); a SOFT threshold is the order statistic that
   leaves at most floor(ALPHA n) runs beyond it, tightened by a structural bound and ROUNDED OUTWARD (up for gt, down
   for lt) to four significant digits; a HARD threshold is HARD_MARGIN times the worst value seen. A detector with no
   stored values (it needs the output probe or the gradient probe) gets no threshold here; see ``--tiny``.
4. With ``--write-yaml`` writes the thresholds file, then REPLAYS every healthy run against the file as written and
   reports each detector's false-alarm rate per population (``false_alarm_rates_replayed.*``). That replay, not the
   derivation, is the rate. A file with layouts (NT-357, v3) is replayed with each run's layout, as the live callback
   finds it, and its rates are also counted per layout.
5. NT-357's per-layout rule (``layout_runs``, ``per_run_worst``, ``layout_rule``): for one layout's calibration runs,
   each overfitting detector's threshold is the larger of its structural bound (``LAYOUT_STRUCTURAL``) and the soft
   order statistic above, rounded outward. ``runs/impl_logs/nt-357/calibrate_v3.py`` applies it to write and check
   v3.
6. Rule R_W (NT-370; here since NT-383): the unit is the fold window, a training block (``fold_window``); a window's
   statistic is the most extreme run statistic among its runs (``per_window_worst``), and the threshold is the
   (k + 1)-th most extreme window value with k = floor(ALPHA (W + 1)) - 1, then the structural bound as a floor (``gt``:
   the larger of the two; ``lt``: the smaller), rounded outward (``rw_rule``). Its out-of-sample rate is at most
   (k + 1)/(W + 1) when windows are exchangeable; ``derive``'s rule over runs is not (its rate (k + 1)/(n + 1) exceeds
   ALPHA at small n). v4's overfitting values came from it (``runs/experiments/monitor_oos_v1/calibrate_v4.py``).
7. ``--min-lr-sum`` writes the LR-clock gate (NT-426) into ``grad_share_low`` and ``grad_share_high`` (NT-431).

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
#: NT-357 (v3): the per-layout rule's structural bounds for the two overfitting detectors. gap_growth keeps
#: STRUCTURAL's; val_far_below_baseline gets one (v1 had none): a quarter nat of validation direction BCE above the base
#: rate's, what an uninformative head with a logit standard deviation of about 1.56 costs. Kept apart from STRUCTURAL
#: so that a re-run of v1's or v2's calibration still writes its own file.
LAYOUT_STRUCTURAL = {"gap_growth": STRUCTURAL["gap_growth"], "val_far_below_baseline": 0.25}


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


def stored_config(run_dir: Path):
    """The run's Config as stored (NT-323's fill for keys it lacks); None when it cannot be read."""
    from neural_trade.core.config import Config

    try:
        return Config.from_stored_yaml(run_dir / "config.yaml")  # a stored run keeps its meaning (NT-323)
    except Exception:
        return None


def run_context(run_dir: Path, *, thresholds=None) -> Dict[str, Any]:
    """The context MonitorCore needs for a stored run: its period and loss-weight bounds; when ``thresholds`` has
    layouts (NT-357), the layout the run's stored Config is on (``layout``, None for none), as the live callback finds
    it; and the rule of the epoch the run served (``served``, ``monitor.served_epoch_rule`` of its stored Config, NT-382),
    which only a detector with ``grace_epochs`` reads. A run whose config cannot be read gets the defaults' bounds, no
    layout (the defaults are a layout) and the trainer's default rule."""
    from neural_trade.core.config import Config
    from neural_trade.training.monitor import match_layout, served_epoch_rule

    stored = stored_config(run_dir)
    cfg = stored if stored is not None else Config()
    ctx: Dict[str, Any] = {"period_lo": float(cfg.MOMENTUM_CLIP_MIN), "period_hi": float(cfg.momentum_clip_max),
                           "lam_lo": float(cfg.CALIB_LAMBDA_MIN), "lam_hi": float(cfg.CALIB_LAMBDA_MAX)}
    if thresholds is not None and thresholds.layouts:
        ctx["layout"] = match_layout(thresholds.layouts, stored) if stored is not None else None
    ctx["served"] = served_epoch_rule(stored)
    return ctx


def replay_thresholds(params: Optional[Dict[str, Dict[str, Any]]] = None):
    """Every epoch detector at threshold 0 (soft), so the replay records each one's value at every epoch it is
    evaluated. ``params``: a detector's params (``{"gap_growth": {"epochs": 3, "grace_epochs": 6}}``); the others run
    with the defaults their functions take (an empty dict), as v1's calibration did."""
    from neural_trade.training.monitor import EPOCH_DETECTORS, Thresholds

    det = {n: {"severity": "soft", "threshold": 0.0, "params": dict((params or {}).get(n) or {})}
           for n in EPOCH_DETECTORS}
    return Thresholds(data={"enabled": True, "detectors": det}, sha256="replay")


def replay(rows, ctx, *, params: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, List[float]]:
    from neural_trade.training.monitor import MonitorCore

    core = MonitorCore(replay_thresholds(params), ctx)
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


def round_outward(x: float, op: str, digits: int = 4) -> float:
    """``x`` to ``digits`` significant digits, rounded AWAY from the firing side: up for a gt detector, down for an
    lt one, so the file's threshold never fires on a run the calibration let through."""
    if x == 0:
        return 0.0
    scale = 10.0 ** (digits - 1 - math.floor(math.log10(abs(x))))
    r = (math.ceil(x * scale) if op == "gt" else math.floor(x * scale)) / scale
    return float("%.*g" % (digits, r))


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


def build_yaml(derived: Dict[str, Dict[str, Any]], tiny: Dict[str, Dict[str, Any]], n_runs, out_path: Path, *,
               min_lr_sum: Optional[float] = None) -> None:
    """Write the thresholds file. Run once; the file is then frozen (its sha256 is committed beside the output).

    ``min_lr_sum`` (NT-431): the LR-clock gate of ``grad_share_low`` and ``grad_share_high`` (NT-426), written into both
    detectors' params; None (the default) writes no gate, as every file up to v5 has none. A value the monitor would
    refuse (not a finite number >= 0) is refused here, before anything is written."""
    from neural_trade.training.monitor import ALL_DETECTORS, check_params

    gate = {} if min_lr_sum is None else {"min_lr_sum": min_lr_sum}
    if gate:
        check_params({"detectors": {"grad_share_low": {"params": gate}}}, where="--min-lr-sum")
    params = {"loss_flat": {"epochs": 3}, "oscillation_clipped": {"window": 4},
              "grad_share_low": {"group": "trunk", "core_terms": ["point", "dir", "crps", "nll"], **gate},
              "grad_share_high": {"group": "trunk", **gate},
              "value_share_low": {"core_terms": ["point", "dir", "crps", "nll"]},
              "p_up_collapsed": {"min_epoch": 2}, "gru_saturation": {"bound": 0.99},
              "periods_at_bounds": {"rel_tol": 0.01},
              "lambda_at_clamp": {"terms": ["lambda_point", "lambda_dir", "lambda_crps", "lambda_var"]},
              "gap_growth": {"epochs": 3}, "val_far_below_baseline": {"min_epoch": 2},
              "loss_spike": {"window": 20, "min_points": 8},
              "divergence": {"warmup_windows": 5, "consecutive": 3}}
    det: Dict[str, Any] = {}
    why: Dict[str, str] = {}
    for name, info in ALL_DETECTORS.items():
        if name in derived and derived[name]["threshold"] is not None:
            thr, why[name] = derived[name]["threshold"], derived[name]["rule"] + " (n=%d runs, healthy median %.4g)" % (
                derived[name]["n_runs"], derived[name]["median"])
        elif name in tiny:
            thr = tiny[name]["threshold"]
            why[name] = tiny[name]["rule"] + " (observed %s, n=%d)" % (
                [float("%.4g" % x) for x in tiny[name]["observed"]], tiny[name]["n"])
        elif name in FIXED:
            thr, why[name] = FIXED[name], "structural: no stored run carries the gradient probe (PROBE_GRADIENTS was off)"
        else:
            raise SystemExit("no threshold for " + name)
        sev = "hard" if name in HARD_DETECTORS or name == "divergence" else "soft"
        det[name] = {"severity": sev, "op": info.op, "threshold": round_outward(thr, info.op), "params": params.get(name, {})}
    lines = ["# Training-monitor thresholds, v1 (NT-327, D-074). FROZEN: calibrated once by scripts/calibrate_monitor.py",
             "# and never tuned afterwards (D-064). A change is a new file, v2, named by whatever study uses it.",
             "# Calibration: all %d healthy stored runs with NT-037 health fields (%d control-like, %d hygiene)." % (
                 n_runs["calibration"], n_runs["control_like"], n_runs["hygiene"]),
             "# Soft false-alarm rate over them, replayed against this file, <= %g per detector; a hard" % ALPHA,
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
    ap.add_argument("--min-lr-sum", type=float, default=None,
                    help="with --write-yaml: the LR-clock gate min_lr_sum of grad_share_low and grad_share_high "
                         "(NT-426, NT-431); omitted, the file has no gate")
    ap.add_argument("--fixture", default=None, help="also write the healthy runs, trimmed, to this .jsonl.gz")
    args = ap.parse_args(argv)
    runs_root = Path(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.tiny:
        print(tiny_runs(Path(args.tiny), args.tiny_seeds, args.tiny_epochs))
        return 0

    # v1 (re-frozen in repair round 1): the calibration set is EVERY healthy stored run that carries NT-037's
    # health fields, control-like and hygiene arms together; the populations below are reported as information.
    pool: Dict[str, List[float]] = {}
    n_runs = {"control_like": 0, "hygiene": 0, "unhealthy_or_without_health_fields": 0}
    table = []
    for path in sorted(runs_root.rglob("metrics.jsonl")):
        rows = read_rows(path)
        if not is_healthy(rows):
            n_runs["unhealthy_or_without_health_fields"] += 1
            continue
        pop = population_of(path.parent)
        values = replay(rows, run_context(path.parent))
        n_runs[pop] += 1
        rec = {"run": str(path.parent.relative_to(runs_root)).replace("\\", "/"), "population": pop, "epochs": len(rows)}
        for name in values:
            st = run_statistic(values, name)
            if st is not None:
                pool.setdefault(name, []).append(st)
                rec[name] = st
        table.append(rec)
    n_runs["calibration"] = n_runs["control_like"] + n_runs["hygiene"]

    derived = derive(pool)
    (out / "calibration_run_statistics.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    (out / "calibration_thresholds.json").write_text(json.dumps(
        {"alpha": ALPHA, "hard_margin": HARD_MARGIN, "n_runs": n_runs, "derived": derived}, indent=1), encoding="utf-8")
    if args.write_yaml:
        if not args.tiny_json:
            raise SystemExit("--write-yaml needs --tiny-json")
        tiny = tiny_rule(json.loads(Path(args.tiny_json).read_text(encoding="utf-8")))
        (out / "calibration_tiny_thresholds.json").write_text(json.dumps(tiny, indent=1), encoding="utf-8")
        build_yaml(derived, tiny, n_runs, Path(args.write_yaml), min_lr_sum=args.min_lr_sum)
        verify_file(Path(args.write_yaml), runs_root, out)
        if args.fixture:
            print("fixture runs:", write_fixture(runs_root, Path(args.fixture)))
    return 0


FIXTURE_KEYS = ("epoch", "n_steps", "loss", "val_loss", "grad_clip_steps_main", "grad_clip_steps_indicator")
FIXTURE_PREFIXES = ("lambda_", "contrib_", "val_pred_up_rate_h", "val_true_up_rate_h", "val_dir_loss_h", "period/")


def write_fixture(runs_root: Path, path: Path) -> int:
    """Every healthy stored run, cut to the keys the epoch detectors read, as gzip JSON lines (one run per line:
    population, context, rows). A committed copy lets CI replay the frozen thresholds without ``runs/``."""
    import gzip

    n = 0
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        for p in sorted(runs_root.rglob("metrics.jsonl")):
            rows = read_rows(p)
            if not is_healthy(rows):
                continue
            keep = [{k: v for k, v in r.items()
                     if k in FIXTURE_KEYS or k.startswith(FIXTURE_PREFIXES)} for r in rows]
            f.write(json.dumps({"run": str(p.parent.relative_to(runs_root)).replace("\\", "/"),
                                "population": population_of(p.parent), "context": run_context(p.parent),
                                "rows": keep}) + "\n")
            n += 1
    return n


def population_of(run_dir: Path) -> str:
    """"hygiene" when the run's config has any of D-073's trunk or variance-context switches on, else "control_like"."""
    import yaml

    try:
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return "control_like"
    on = str(cfg.get("TRUNK_INPUT_NORM", "none")).lower() != "none" or bool(cfg.get("VARIANCE_CONTEXT", False))
    return "hygiene" if on else "control_like"


def verify_file(yaml_path: Path, runs_root: Path, out: Path) -> None:
    """Replay every healthy stored run against the thresholds file AS WRITTEN (rounded, severities included) and
    report, per detector and population, how many runs it fired on. This, not the derivation, is the rate."""
    from neural_trade.training.monitor import EPOCH_DETECTORS, HardAlarmError, MonitorCore, load_thresholds

    th = load_thresholds(yaml_path)
    counts: Dict[str, Dict[str, List[int]]] = {n: {"control_like": [0, 0], "hygiene": [0, 0], "all": [0, 0]}
                                               for n in EPOCH_DETECTORS}
    #: NT-357: a file with layouts is also counted per layout ("(none)": a run on no listed layout)
    by_layout: Dict[str, Dict[str, List[int]]] = {}
    for path in sorted(runs_root.rglob("metrics.jsonl")):
        rows = read_rows(path)
        if not is_healthy(rows):
            continue
        pop = population_of(path.parent)
        ctx = run_context(path.parent, thresholds=th)
        core = MonitorCore(th, ctx)
        try:
            for r in rows:
                core.observe_epoch(r)
        except HardAlarmError:
            pass
        lay = str(ctx.get("layout") or "(none)")
        for name in EPOCH_DETECTORS:
            if name in core.values or name in core.fired:
                for key in (pop, "all"):
                    counts[name][key][1] += 1
                    counts[name][key][0] += int(name in core.fired)
                if th.layouts:
                    c = by_layout.setdefault(name, {}).setdefault(lay, [0, 0])
                    c[1] += 1
                    c[0] += int(name in core.fired)
    rec = {"thresholds_sha256": th.sha256, "alpha": ALPHA, "counts": counts}
    if th.layouts:
        rec["counts_by_layout"] = by_layout
    (out / "false_alarm_rates_replayed.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    lines = [f"thresholds sha256 {th.sha256}", "", "| detector | severity | control-like | hygiene | all |", "|---|---|---|---|---|"]

    def cell(c):
        return "n/a" if not c[1] else "%d/%d (%.1f%%)" % (c[0], c[1], 100.0 * c[0] / c[1])
    for name, c in counts.items():
        lines.append(f"| {name} | {th.spec(name).get('severity')} | {cell(c['control_like'])} | {cell(c['hygiene'])} "
                     f"| {cell(c['all'])} |")
    if th.layouts:
        names = sorted({lay for d in by_layout.values() for lay in d})
        lines += ["", "Per layout (NT-357):", "", "| detector | " + " | ".join(names) + " |",
                  "|---|" + "---|" * len(names)]
        for name, d in by_layout.items():
            lines.append(f"| {name} | " + " | ".join(cell(d.get(lay, [0, 0])) for lay in names) + " |")
    (out / "false_alarm_rates_replayed.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------------------------------- per-layout rule (NT-357)
def layout_runs(runs_root: Path, thresholds) -> Dict[str, List[Path]]:
    """Every healthy stored run under ``runs_root`` (``is_healthy``) by the layout of ``thresholds`` its stored Config
    is on; a run on no listed layout is not returned."""
    out: Dict[str, List[Path]] = {}
    for path in sorted(runs_root.rglob("metrics.jsonl")):
        if not (path.parent / "config.yaml").is_file() or not is_healthy(read_rows(path)):
            continue
        lay = run_context(path.parent, thresholds=thresholds).get("layout")
        if lay is not None:
            out.setdefault(lay, []).append(path.parent)
    return out


def per_run_worst(run_dirs: List[Path], names=tuple(LAYOUT_STRUCTURAL)) -> Dict[str, List[float]]:
    """{detector: each run's worst value} over ``run_dirs`` (the same replay and statistic as ``main``), for the
    runs on which the detector is evaluated."""
    pool: Dict[str, List[float]] = {n: [] for n in names}
    for d in run_dirs:
        values = replay(read_rows(d / "metrics.jsonl"), run_context(d))
        for n in names:
            st = run_statistic(values, n)
            if st is not None:
                pool[n].append(st)
    return pool


def layout_rule(pool: Dict[str, List[float]], structural=None) -> Dict[str, Dict[str, Any]]:
    """NT-357's rule for one layout's calibration runs: per detector the larger (gt) or smaller (lt) of its
    structural bound and v1's soft order statistic (``derive``: at most floor(ALPHA n) per-run worst values beyond
    it), rounded outward to 4 significant digits."""
    structural = LAYOUT_STRUCTURAL if structural is None else structural
    out: Dict[str, Dict[str, Any]] = {}
    for name, values in pool.items():
        op = op_of(name)
        q = _bare_order_statistic(values, op)
        bound = structural[name]
        thr = bound if q is None else (max(q, bound) if op == "gt" else min(q, bound))
        out[name] = {"op": op, "structural": bound, "order_statistic": q, "n_runs": len(values),
                     "k": int(math.floor(ALPHA * len(values))),
                     "binds": "structural bound" if thr == bound else "order statistic",
                     "threshold": round_outward(thr, op),
                     "median": float(np.median(values)) if values else None,
                     "max": float(max(values)) if values else None}
    return out


def _bare_order_statistic(values: List[float], op: str) -> Optional[float]:
    """``derive``'s soft order statistic (at most floor(ALPHA n) values beyond it) without a structural bound, which
    ``layout_rule`` applies itself."""
    if not values:
        return None
    k = int(math.floor(ALPHA * len(values)))
    srt = sorted(values)
    return float(srt[len(values) - 1 - k] if op == "gt" else srt[k])


# ---------------------------------------------------------------------------------------- rule R_W (NT-370, NT-383)
def fold_window(run_dir: Path) -> Optional[str]:
    """The run's fold window, rule R_W's unit (NT-370): its training block. On a timed layout (``FOLD_STARTS``) the
    start of its fold, ``"timed:<start>"`` (two grids that share a start share the block); otherwise its fold of the
    one file, ``"tscv:<FOLD_INDEX>"``. None when the stored config cannot be read. R_W is applied per layout, which fixes
    the block lengths, so the start names the block."""
    cfg = stored_config(run_dir)
    if cfg is None:
        return None
    fold = int(cfg.FOLD_INDEX)
    starts = getattr(cfg, "FOLD_STARTS", None)
    if starts:
        return f"timed:{starts[fold]}"
    return f"tscv:{fold}"


def per_window_worst(run_dirs: List[Path], names=tuple(LAYOUT_STRUCTURAL), *,
                     params: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Dict[str, float]]:
    """{detector: {window: the window's statistic}} over ``run_dirs``: a run's statistic is its worst epoch (the replay
    and statistic of ``main``, with ``params`` for the detectors, e.g. ``grace_epochs``); a window's is the most extreme
    over its runs (:func:`fold_window`). A run on which a detector is never evaluated adds nothing to it."""
    out: Dict[str, Dict[str, float]] = {n: {} for n in names}
    for d in run_dirs:
        w = fold_window(d)
        if w is None:
            raise SystemExit(f"{d}: no fold window (its config.yaml cannot be read)")
        values = replay(read_rows(d / "metrics.jsonl"), run_context(d), params=params)
        for n in names:
            st = run_statistic(values, n)
            if st is None:
                continue
            prev = out[n].get(w)
            out[n][w] = st if prev is None else (max(prev, st) if op_of(n) == "gt" else min(prev, st))
    return out


def rw_rule(window_values: Dict[str, float], op: str, structural: Optional[float],
            alpha: float = ALPHA) -> Dict[str, Any]:
    """Rule R_W (NT-370's SPEC, ``runs/experiments/monitor_oos_v1/``; v4's overfitting values): with W windows, each
    holding its most extreme run statistic, k = floor(alpha (W + 1)) - 1; the threshold is the (k + 1)-th most extreme
    window value, then the structural bound as a floor (``gt``: the larger of the two; ``lt``: the smaller), rounded
    outward (:func:`round_outward`). On a new run on a new window its false-alarm rate is then at most
    (k + 1)/(W + 1) whatever the correlation of runs within a window (windows exchangeable). k < 0 (W < 1/alpha - 1) means no rank reaches alpha:
    the most extreme window is the threshold and ``reaches_alpha`` is False. Beside ``derive`` (v1's rule over runs,
    whose rate (k + 1)/(n + 1) out of sample exceeds alpha at small n)."""
    vals = sorted(window_values.values(), reverse=(op == "gt"))
    w = len(vals)
    k = math.floor(alpha * (w + 1)) - 1
    order = vals[max(k, 0)] if vals else None
    thr = order
    if structural is not None and order is not None:
        thr = max(order, structural) if op == "gt" else min(order, structural)
    return {"W": w, "k": k, "order_statistic": order, "structural": structural,
            "binds": None if order is None else ("structural bound" if thr == structural and thr != order
                                                 else "order statistic"),
            "threshold": None if thr is None else round_outward(thr, op),
            "expected_rate_at_most": (max(k, 0) + 1) / (w + 1) if w else None, "reaches_alpha": k >= 0}


if __name__ == "__main__":
    sys.exit(main())
