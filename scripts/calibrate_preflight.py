"""Calibrate the training preflight's maths thresholds on healthy configurations (NT-326, D-074; D-064's rule:
calibrate, freeze, commit the thresholds file alone before any code blocks on it; an earlier file never changes).

This script derives ``configs/preflight_thresholds_v4.yaml`` (measurement spec 3: the census's 128 synthetic windows,
the weights the first training step uses). Earlier files, all frozen and no longer judged:

* v1, derived by this script as it stood at 8899ef8d (one draw per configuration, the gradient census in the
  ``training=False`` forward, a running-mean overfit statistic, the exemptions in code; measurements in
  ``runs/impl_logs/nt-326/calibration/``);
* v2, derived at d29b4a8e (5 draws per configuration, 12 windows, the configured weights;
  ``runs/impl_logs/nt-326/calibration_v2/``). Never wired: out of sample it blocked 2 of 24 healthy cases, on the share
  bounds of Casimir and vac_overflow (``runs/impl_logs/nt-326/round1/oos_v2.log``);
* v3, v2 without share bounds for Casimir, vac_overflow, IFE and vac (``runs/impl_logs/nt-326/calibration_v3/``).
  qa-deep failed it: dropping the hinges' upper bounds let Casimir x1000 pass (56-70% of a group, 0 violations);
  about 2% of fresh healthy draws were still blocked, because at 12 windows NLL's gradient norm, which dominates
  every share's denominator, varies up to about 300x between draws; and it judged the configured weights, while the
  calibration pass rescales them before the first step (and lifts LAMBDA_VOL from 0 to 0.1).

v4: the census measures 128 windows (on the default's development draws NLL's norm spread fell from 1.9 / 1.3 / 2.4
decades (trunk / head / indicator) to 1.0 / 1.1 / 1.3, and the share bounds the margin rule picks from about 3.1 to
1.9 decades wide:
``runs/impl_logs/nt-326/round2/batch_pilot.*``, ``batch_margin.py``); it judges the weights after the calibration pass;
every term has an upper share bound and only the hinges (``HINGES``) lack a lower one; the margins of the share bounds
are picked by held-out replay (``_choose_margin``): one for the lower side, one per term for the upper side (rule
'gradient_share': changed after the first v4 derivation, before the file was committed).

The calibration set is the distinct configurations of

* every HEALTHY stored run (``scripts/calibrate_monitor.py`` ``is_healthy``: NT-037's health fields present, every
  logged loss finite, no non-finite step and no masked term ever counted), read through ``Config.from_stored_yaml``;
* every shipped configuration: ``configs/default.yaml``, ``configs/ci.yaml`` and every configuration of every scenario
  (the list of ``tests/test_preflight_configs.py``);
* the reference default at N = 2, 4 and 5 horizons (``horizon_variants``; rule 'horizons'): every configuration
  above has 3.

Two configurations that agree on every census-relevant value are one (``preflight.census_key`` without its code part:
the Config values outside ``preflight._NO_KEY`` and the paths). Each configuration is measured under ``--draws``
census seeds (``preflight.CENSUS_SEED + 7919 k``, k = 0 the preflight's own): a seed fixes the model's initial weights,
the synthetic batch and the noise, and a new architecture (another horizon count, window or layer) is in effect a new
draw, so the bounds must cover the spread between draws, not one draw (v1 had one: the healthy default fell outside its
share bounds under a new seed at N = 3 and under its own seed at N = 4, ``runs/impl_logs/nt-326/round1/v1_draws.log``).
Every draw runs ``preflight_maths.measure`` on the CPU (the census batch, nothing is trained but the overfit's K steps)
in ``--workers`` subprocesses; the raw measurements go to ``--out/measurements/<key>_d<k>.json`` (resumable: an
existing file is not recomputed). ``--derive`` then reads them and writes

* ``--out/table.md``: one row per check and per (term, group), the worst value, the threshold and the margin;
* ``--out/thresholds_derived.json`` and, with ``--write-yaml``, the thresholds file;
* ``--out/replay.json``: every draw judged against the derived thresholds (a violation there is a FINDING, never a
  reason to loosen a rule after the fact);

by the rules in ``RULES`` and the declarations below them, which are written into the file. When they were fixed:
v1's rules were written before its measurements and two of them (the gradient floor's factor and the group-share
lower bound) were widened after its first out-of-sample check, before that file was committed (the rule texts in v1
say so). v2's rules and declarations were fixed after the v1 measurements, qa-deep's report on them and an 8-draw
measurement of the default (``runs/impl_logs/nt-326/round1/``), and before any v2 measurement was made. v3's one
change was made after v2's out-of-sample check, on the same measurements. v4's rules were fixed after qa-deep's report
on v3, the comparison of share statistics on v3's 210 draws (``runs/impl_logs/nt-326/round2/stat_candidates.*``) and
the batch pilot on the default's development draws (seeds k < 61), and before any v4 measurement was made; the target
it is judged against (at most 1 false block in at least 100 fresh draws, seeds k >= 61) was fixed by the lead before.
Two changes came later, both before the file was committed and both recorded in their rules: the horizon variants
(rule 'horizons') joined the set while the v4 measurements ran, after the development out-of-sample draws
(``runs/impl_logs/nt-326/round2/dev_shift.log``) and before any v4 derivation; and the upper share margin became one per
term after the first derivation (rule 'gradient_share'; ``runs/impl_logs/nt-326/round2/margin_variants.log``).

    PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 python scripts/calibrate_preflight.py --runs runs --out <dir> --workers 4 --max-lookback 120
    ... the same with --min-lookback 121 --workers 1     (the long windows: their indicator matrices are T x T)
    ... --derive --out <dir> --write-yaml configs/preflight_thresholds_v4.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
VERSION = 4
V1_SHA256 = "e49412bb5feac8fe0cec4ae55bb0a2547661e6e9b662f517862e0cdef93ef27c"
V2_SHA256 = "5fa8a1962f63107d92ac80bf1c6d0bf93a55b358861f6e5ae37355ebecd3a617"
V3_SHA256 = "3c0677ca2208dcaef072177bbdd3189fe3a9d9c5a7fc7d0d11c046317245e6c2"
K_STEPS = 10
TAIL = 3
DRAWS = 5
SEED_STEP = 7919
DIRECTION_BAND = 0.25
MIN_DRAWS = 5           # a (term, group) checked in fewer draws gets no floor and no share bound
#: The margins a share bound may take ([min / M, max * M]); derive() picks one per side by held-out replay.
MARGIN_GRID = (1.5, 2.0, 3.0, 5.0, 10.0, 20.0)
CONSTANT_STD = 1e-6     # a learnable-indicator channel whose std over the batch and the window is below this is constant

def _rules(batch: int) -> Dict[str, str]:
    """The derivation rules of v4, fixed before its measurements (written into the file)."""
    return {**RULES, "batch": (
        f"every part but the overfit measures the census's first max(12, min({batch}, 7680 // LOOKBACK)) synthetic "
        f"windows (preflight_maths.maths_batch: {batch} at the reference 60 bars, 32 at 240, whose indicator matrices are T x T: "
        f"128 windows of 240 bars took 8 minutes and 30 GB on the CPU; v1-v3: 12). At 12 windows a few windows "
        f"whose variance head starts small dominate the NLL's gradient, and so every share's denominator. On the "
        f"default's development draws (runs/impl_logs/nt-326/round2/batch_pilot.*, batch_margin.py), NLL's norm "
        f"spread 1.9 / 1.3 / 2.4 decades (trunk / head / indicator) over 20 draws at 12 windows, 1.0 / 1.1 / 1.3 over "
        f"13 at 128, and the Casimir hinge was exactly 0 in 9 of the 20 and in none of the 13. With one margin for "
        f"all terms (rule 'gradient_share' as first written), the share bounds of the non-hinge terms were 3.1 decades "
        f"wide (median) at 12 windows and 1.9 at 128. The cost: the gradient census takes about 3 times as long")}


#: The derivation rules (v4; written into the file with _rules()).
RULES = {
    "draws": f"every configuration is measured under {DRAWS} census seeds (preflight.CENSUS_SEED + {SEED_STEP} k, k = "
             f"0 the preflight's own): the initial weights, the batch and the noise. A new architecture is a new draw, "
             f"so every bound below is taken over all draws, not one",
    "horizons": "every shipped configuration and every healthy stored run has 3 horizons, and the preflight must "
                "accept any number (D-022; round 1's regression was a false block of every 4-horizon "
                "configuration): the reference default joins the set at N = 2, 4 and 5 (HORIZON_STEPS and "
                "EXTENDED_TREND_PERIODS [10, 20], [10, 15, 20, 30], [10, 15, 20, 30, 40]), each a configuration of "
                "its own. Added while the v4 measurements ran and before any v4 derivation: on development draws "
                "(runs/impl_logs/nt-326/round2/dev_shift.log, seeds k <= 10) the default's shares of non-hinge "
                "terms left its own range over its 5 calibration draws at N = 3 by up to x6.9 under new seeds at "
                "N = 3 and by up to x11.8 at N = 4 (t_perp to the indicators)",
    "forward": "train_step's forward (training=True, the census's seeded stochastic layers reset to the census seed "
               "before each forward) for the terms, the gradient census, the indicator outputs and every overfit step",
    "weights": "the weights the first training step uses: train_and_evaluate builds the model with the configured "
               "weights, runs calibrate_loss_weights when it calibrates (its default), then ABLATE_LAMBDAS, then "
               "trains; the census runs the same two calls (the calibration pass on the census batch) unless the run "
               "does not calibrate. The calibration set is measured calibrated, as train_and_evaluate does by default "
               "and every shipped scenario sets it; a run that does not calibrate is judged on its configured "
               "weights against the same bounds (runs/impl_logs/nt-326/round2/dev_oos/ measured three such cases). "
               "v1-v3 judged the configured weights, so the calibration pass's lift of LAMBDA_VOL from 0 to "
               "CALIB_LAMBDA_MIN trained unchecked",
    "loss_rel_tol": "the larger of 1e-3 and 10 x the worst relative error over all draws",
    "loss_abs_tol": "the larger of 1e-5 and 10 x the worst absolute error over all draws",
    "direction_ln2_band": "FIXED at 0.25, a prior and not calibrated: the healthy stored runs of the pre-D-073 default "
                          "start up to 1.2 away from ln 2 (the untrained direction skip, NT-307); it writes a note only",
    "units_rel_tol": "the larger of 1e-3 and 10 x the worst relative change under x10 prices over all draws",
    "units_abs_tol": "the larger of 1e-5 and 10 x the worst absolute change under x10 prices over all draws",
    "exempt_when_zero": "a term is exempt from its floor and its share bounds exactly when its differentiable part is "
                        "exactly 0 on the census batch (see gradient.exempt_when_zero); every exemption is written to "
                        "preflight.json with its reason",
    "declared_zero": "a (term, group) pair whose gradient is zero by construction in a configuration is declared in "
                     "gradient.declared_zero with the reason and the condition; it is neither floored nor bounded",
    "gradient_floor": f"a thousandth of the smallest norm of that (term, group) over every draw that checks it (not "
                      f"exempt, not declared zero), rounded down to 3 significant digits; none when fewer than "
                      f"{MIN_DRAWS} draws check it, or when a checked draw has an exactly zero gradient (that is a "
                      f"finding of the calibration, listed in its table). The floor separates a dead gradient from a "
                      f"live one; a relative collapse is judged by the shares",
    "gradient_share": f"the share of a term in its group's gradient, n_k / sum_j n_j, bounded by [smallest / M_lo, "
                      f"min(1, largest x M_hi[term])] over every draw that checks the (term, group), rounded outward to "
                      f"3 significant digits; none when fewer than {MIN_DRAWS} draws check it. Each M is the smallest of "
                      f"{list(MARGIN_GRID)} at which two held-out replays of the calibration draws block no draw (each "
                      f"draw judged against the bounds of the other seeds' draws, and against those of the other "
                      f"measured models' draws, configurations whose measurements agree being one model), then one grid "
                      f"step above it, for draws and architectures the calibration did not see; the largest grid value "
                      f"when every grid value still blocks a draw. M_lo is one margin for every term but the hinges: a share's lower tail "
                      f"is heavy (a term whose gradient can vanish at initialisation: t_perp's squared log ratio, the "
                      f"kink of vol's absolute value, coherence's ordering hinge, the layer regulariser), and the floors "
                      f"catch a dead gradient. M_hi is chosen per term, over its groups: the upper side is where an "
                      f"over-weighted term shows, and one term whose share varies a lot between models must not loosen "
                      f"every other term's upper bound. Changed after the first v4 derivation, before the file was "
                      f"committed: with one M_hi for all terms (v4's rule as first written) the replay picked 20 because "
                      f"of vol alone (one stored model's vol share at x48 the other models' largest, its weight lifted by "
                      f"the calibration pass to its clamp of 20: runs/impl_logs/nt-326/round2/margin_diag_v4.log), which "
                      f"left the upper bound of every term but the four hinges at 1 and let t_perp x100 pass with 0 "
                      f"violations (runs/impl_logs/nt-326/round2/margin_variants.log, check_first_margin.log). The share "
                      f"was kept against the alternatives "
                      f"measured on the 210 v3 draws (runs/impl_logs/nt-326/round2/stat_candidates.*): without NLL in the "
                      f"denominator, or relative to the median or the geometric mean of the group's terms, the median "
                      f"spread between draws was 1.37-1.49 decades against the share's 1.56, and the widest 2.36-2.85 "
                      f"against 2.71: 5-12% narrower at best, because the spread comes from the hinges and the variance "
                      f"terms as well as from NLL. The larger census batch did more: NLL's norm spread fell from 1.9 / 1.3 "
                      f"/ 2.4 to 1.0 / 1.1 / 1.3 decades and the bounds the margin rule picks narrowed by 1.2 decades "
                      f"(rule 'batch'). And the share is bounded (0 to 1) and reads directly as the part of a group's "
                      f"gradient a term carries, so its upper bound says how much of a group a term may take (Casimir "
                      f"x1000 took 56-70% of a group under v3)",
    "hinges": "a hinge (gradient.hinges) has no lower share bound: a draw can put a single window just past its "
              "threshold, so its share has no healthy minimum; its upper bound applies, and so does its floor wherever "
              "it is not exactly 0 (v3 had dropped the hinges' upper bounds as well, so Casimir x1000 passed)",
    "group_share": "the share of a group in the whole loss's gradient norm, bounded like a term's share, with one "
                   "held-out margin per side over the three groups",
    "families": "the direction term must reach every direction-skip variable and the NLL every variance-context "
                "variable (FIXED); floor a thousandth of the smallest such norm over the draws where the term is "
                "checked, rounded down",
    "indicator_output": f"FIXED: a channel whose std over the batch and the window is below {CONSTANT_STD:g} is "
                        f"constant; at most as many constant channels as any draw has, and a smallest channel std of "
                        f"at least a tenth of the smallest over the draws (rounded down)",
    "overfit_steps": f"K = {K_STEPS} train_steps on the first 12 census windows (preflight_maths.OVERFIT_BATCH: fitting one small batch is the question, and 10 steps on 128 windows cost about 35 s on the CPU), with the weights "
                     f"the first training step uses, the stochastic layers and the metrics reset before each (one "
                     f"fixed noise draw; the step's own loss, not Keras's running mean), then the loss after the "
                     f"K-th update with the same draw",
    "overfit_min_reduction": f"the statistic 1 - mean(loss after the last {TAIL} updates) / |loss before the first|; "
                             f"the threshold is half of the smallest over all draws, rounded down to 0.01",
}

#: Exempt from the floor and the share bounds when this measured quantity (``gradient.parts``) is exactly 0; every
#: other term when its own value is exactly 0.
EXEMPT_WHEN_ZERO = {
    "part": {"coherence": "coherence_magnitude", "vac_overflow": "vacuum_overflow_max"},
    "reason": {
        "default": "its value is exactly 0 at initialisation: a weight of 0, or a hinge that is not yet active, so "
                   "its gradient is 0 by construction",
        "casimir": "the Casimir hinge is off at initialisation: no window has both a sign disagreement between "
                   "neighbouring price heads and a mean variance below 1 (its interference weight is under "
                   "stop_gradient), so its gradient is 0",
        "ife": "the IFE hinge is off: no neighbouring pair of price heads correlates above RHO_MAX on the batch",
        "vac": "the vacuum-bandwidth hinge is off: LAMBDA_VAC is 0, or the cross-horizon spread is below it",
        "coherence": "the coherence penalty's magnitude-ordering hinge is 0 on the batch; its sign-agreement and "
                     "target-smoothness parts carry no gradient (tf.sign, tf.equal), so the term has none",
        "vac_overflow": "the vacuum overflow is 0 on every window (no energy above VACUUM_E_MAX); the residual it is "
                        "compared with is under stop_gradient, so the term is a constant with no gradient",
    },
}

#: (term, group) pairs whose gradient is zero by construction in a configuration (the form of FieldSpec.inactive_when:
#: any listed condition, every field of it with one of its values; no "when": always).
DECLARED_ZERO = [
    {"terms": ["dir", "dir_align", "soft_ece"], "groups": ["trunk", "indicator"],
     "when": [{"DIRECTION_DEEP_ZERO_INIT": [True]}],
     "reason": "DIRECTION_DEEP_ZERO_INIT: the direction head's deep logit kernel starts at 0, so a loss on the "
               "direction probability reaches the head group only (the logit kernel, the skip, the bias)"},
    {"terms": ["vac_overflow"], "groups": ["head"],
     "reason": "the overflow is computed from the trunk's saturated T_perp projection and the residual it is compared "
               "with is under stop_gradient, so no head variable is on its path"},
    {"terms": ["inter_reg"], "groups": ["trunk"], "when": [{"REG_MOMENTUM_L2": [0, 0.0]}],
     "reason": "REG_MOMENTUM_L2 is 0: no trunk variable carries a layer regulariser, so the regulariser term cannot "
               "reach the trunk"},
    {"terms": ["inter_reg"], "groups": ["indicator"],
     "when": [{"INDICATOR_L2": [0, 0.0]}, {"FREEZE_INDICATOR_PERIODS": [True]}],
     "reason": "INDICATOR_L2 is 0 (or the periods are frozen): no indicator variable carries a regulariser"},
    {"terms": ["inter_reg"], "groups": ["head"],
     "when": [{"DIRECTION_SKIP": [False]}, {"DIRECTION_SKIP_L2": [0, 0.0]}],
     "reason": "no direction skip, or DIRECTION_SKIP_L2 is 0: no head variable carries a regulariser"},
]

#: The variable family a term must reach (``preflight_maths.FAMILY_MARKERS`` names the variables).
FAMILIES = {"skip": "dir", "context": "nll"}

#: The hinges (v4): no LOWER share bound (a hinge just past its threshold has a share near 0); their UPPER bound and
#: their floor (where they are not exactly 0) apply like any term's. Any other term found exactly 0 in some draws and
#: non-zero in others of one configuration joins them (derive()).
HINGES = {
    "casimir": "the Casimir hinge (a sign disagreement where the mean variance is below 1): a draw can put a single "
               "window just inside it",
    "vac_overflow": "the vacuum overflow (energy above VACUUM_E_MAX, which the vacuum noise fills to by design): a "
                    "draw can put a single window just over it",
    "ife": "the IFE hinge (a neighbouring correlation above RHO_MAX)",
    "vac": "the vacuum-bandwidth hinge (the cross-horizon spread above LAMBDA_VAC)",
}


def census_values_key(cfg) -> str:
    from neural_trade.core.config import Config
    from neural_trade.training import preflight as pf
    specs = Config.field_specs()
    values = {k: v for k, v in cfg.to_dict().items()
              if k not in pf._NO_KEY and (specs[k].group != "paths" or k == "PLUGINS_DIR")}
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:16]


def draw_seeds(n: int) -> List[int]:
    from neural_trade.training.preflight import CENSUS_SEED
    return [CENSUS_SEED + SEED_STEP * k for k in range(n)]


def shipped_configs() -> List[Tuple[str, Any]]:
    from neural_trade.core.config import Config
    from neural_trade.experiments.scenario import Scenario
    configs = ROOT / "configs"
    found: List[Tuple[str, Any]] = []
    for path in (configs / "default.yaml", configs / "ci.yaml"):
        found.append((f"configs/{path.name}", Config.from_yaml(path)))
    for path in sorted((configs / "scenarios").glob("*.yaml")):
        for conf in Scenario.from_yaml(path).configurations():
            found.append((f"scenarios/{path.name}:{conf.name}", conf.config))
    return found


def stored_configs(runs_root: Path) -> List[Tuple[str, Any]]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import calibrate_monitor as cm
    from neural_trade.core.config import Config
    found: List[Tuple[str, Any]] = []
    for path in sorted(runs_root.rglob("metrics.jsonl")):
        if not cm.is_healthy(cm.read_rows(path)):
            continue
        cfg_path = path.parent / "config.yaml"
        if not cfg_path.exists():
            continue
        try:
            found.append((f"run:{path.parent.relative_to(runs_root).as_posix()}", Config.from_stored_yaml(cfg_path)))
        except Exception as exc:  # a stored config the current code cannot read
            print(f"skip {path.parent}: {exc!r}", file=sys.stderr)
    return found


#: the horizon counts the reference default is calibrated at besides its own 3 (rule 'horizons')
HORIZON_VARIANTS = ([10, 20], [10, 15, 20, 30], [10, 15, 20, 30, 40])


def horizon_variants() -> List[Tuple[str, Any]]:
    """The reference default with HORIZON_STEPS and EXTENDED_TREND_PERIODS set to each of ``HORIZON_VARIANTS``."""
    from neural_trade.core.config import Config
    default = Config.from_yaml(ROOT / "configs" / "default.yaml")
    return [(f"configs/default.yaml at N = {len(hz)} {list(hz)}",
             default.copy(HORIZON_STEPS=list(hz), EXTENDED_TREND_PERIODS=list(hz))) for hz in HORIZON_VARIANTS]


def collect(runs_root: Path) -> Dict[str, Dict[str, Any]]:
    """key -> {"labels": [...], "config": Config}, shipped configurations first, then the horizon variants."""
    out: Dict[str, Dict[str, Any]] = {}
    for label, cfg in shipped_configs() + horizon_variants() + stored_configs(runs_root):
        key = census_values_key(cfg)
        out.setdefault(key, {"labels": [], "config": cfg})["labels"].append(label)
    return out


# ------------------------------------------------------------------------------------------------ measuring
#: the marks of a failure of the machine, not of the measured code (memory, the paging file, a DLL that cannot load):
#: such a draw is measured again and never counted as a healthy draw, a pass or a block
INFRA_MARKERS = ("ResourceExhausted", "OOM when allocating", "MemoryError", "Unable to allocate", "bad_alloc",
                 "paging file", "Файл подкачки", "DLL load failed")
MAX_ATTEMPTS = 4


def is_infrastructure_failure(text: str) -> bool:
    return any(m in str(text) for m in INFRA_MARKERS)


def needs_measuring(path: Path) -> bool:
    """A draw is (re)measured when its file is missing, unreadable (a crash while writing) or records an
    infrastructure failure."""
    if not path.exists():
        return True
    try:
        r = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return bool(r.get("infrastructure")) or ("error" in r and is_infrastructure_failure(r["error"]))


def measure_one(config_json: str, out_path: str, steps: int, parts=None, seed=None) -> int:
    import neural_trade  # noqa: F401  (CUDA DLL path before tensorflow)
    from neural_trade.core.config import Config
    from neural_trade.registries import load_all
    from neural_trade.training import preflight_maths as pm
    cfg = Config.from_dict(json.loads(Path(config_json).read_text(encoding="utf-8")))
    load_all(cfg, strict=False)
    t0 = time.perf_counter()
    try:
        res = pm.measure(cfg, steps=steps, parts=tuple(parts or pm.PARTS), seed=seed)
    except Exception as exc:
        text = f"{type(exc).__name__}: {exc}"
        res = {"error": text, "infrastructure": is_infrastructure_failure(text), "seed": seed}
    res["wall_seconds"] = round(time.perf_counter() - t0, 2)
    old = Path(out_path)
    if parts and old.exists() and "error" not in res:   # re-measured parts replace their keys in the stored result
        stored = json.loads(old.read_text(encoding="utf-8"))
        stored.update({k: v for k, v in res.items() if k in parts})
        stored["timings"] = {**stored.get("timings", {}), **res.get("timings", {})}
        res = stored
    Path(out_path).write_text(json.dumps(res, default=str), encoding="utf-8")
    return 0


def run_all(runs_root: Path, out: Path, workers: int, limit: int, parts=None, draws: int = DRAWS,
            keys=None, min_lookback: int = 0, max_lookback: int = 10 ** 9) -> None:
    import os
    configs = collect(runs_root)
    meas = out / "measurements"
    meas.mkdir(parents=True, exist_ok=True)
    index = {k: v["labels"] for k, v in configs.items()}
    (out / "configs.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    seeds = draw_seeds(draws)
    (out / "draws.json").write_text(json.dumps({"seeds": seeds, "seed_step": SEED_STEP}, indent=1), encoding="utf-8")
    pending = []
    for key, rec in configs.items():
        cfg_path = out / "cfg" / f"{key}.json"
        cfg_path.parent.mkdir(exist_ok=True)
        cfg_path.write_text(json.dumps(rec["config"].to_dict(), default=str), encoding="utf-8")
        for k, seed in enumerate(seeds):
            if parts or needs_measuring(meas / f"{key}_d{k}.json"):
                pending.append((key, k, seed))
    lookback = {key: int(rec["config"].LOOKBACK) for key, rec in configs.items()}
    pending = [p for p in pending if (not keys or p[0] in keys) and min_lookback <= lookback[p[0]] <= max_lookback]
    if limit:
        pending = pending[:limit]
    print(f"{len(configs)} distinct configurations x {draws} draws, {len(pending)} to measure, {workers} workers",
          flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8",
               PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    run_measurements([(f"{key}_d{k}", out / "cfg" / f"{key}.json", meas / f"{key}_d{k}.json", seed)
                      for key, k, seed in pending], workers, env, out / "reruns.jsonl", parts)


def run_measurements(jobs, workers: int, env, rerun_log: Path, parts=None) -> int:
    """Measure ``jobs`` ((label, config json, out json, seed)) in ``workers`` subprocesses of ``--one``. A draw that
    fails on the machine (no output file, an unreadable one, or an infrastructure error: ``INFRA_MARKERS``) is
    measured again, up to ``MAX_ATTEMPTS`` times; every re-run is appended to ``rerun_log`` with the tail of the
    subprocess's stderr. Returns the number of re-runs."""
    import tempfile
    pending = [(label, cfg_path, out_path, seed, 1) for label, cfg_path, out_path, seed in jobs]
    running: List[Tuple[Any, subprocess.Popen, Any]] = []
    t0, reruns = time.time(), 0
    while pending or running:
        while pending and len(running) < workers:
            job = pending.pop(0)
            label, cfg_path, out_path, seed, attempt = job
            cmd = [sys.executable, str(Path(__file__).resolve()), "--one", str(cfg_path), str(out_path),
                   "--steps", str(K_STEPS), "--seed", str(seed)] + (["--parts", *parts] if parts else [])
            err = tempfile.TemporaryFile()
            running.append((job, subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=err), err))
        time.sleep(2.0)
        for item in list(running):
            job, proc, err = item
            if proc.poll() is None:
                continue
            running.remove(item)
            label, cfg_path, out_path, seed, attempt = job
            err.seek(0, 2)
            err.seek(max(0, err.tell() - 2000))
            tail = err.read().decode("utf-8", "replace")
            err.close()
            failed = needs_measuring(Path(out_path)) or (proc.returncode != 0 and not Path(out_path).exists())
            if failed and attempt < MAX_ATTEMPTS:
                reruns += 1
                with open(rerun_log, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"draw": label, "attempt": attempt, "returncode": proc.returncode,
                                         "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stderr_tail": tail[-600:]}) + "\n")
                pending.append((label, cfg_path, out_path, seed, attempt + 1))
            state = "done" if not failed else ("RERUN" if attempt < MAX_ATTEMPTS else "GAVE UP (infrastructure)")
            print(f"{state} {label} rc={proc.returncode} attempt {attempt} ({len(pending)} pending, {reruns} re-runs, "
                  f"{time.time() - t0:.0f} s)", flush=True)
    return reruns


# ------------------------------------------------------------------------------------------------ deriving
def _sig(x: float, direction: str) -> float:
    """``x`` rounded to 3 significant digits, down (toward 0) or up: outward rounding keeps every healthy value inside."""
    if x == 0 or not math.isfinite(x):
        return float(x)
    e = math.floor(math.log10(abs(x))) - 2
    q = x / 10 ** e
    q = math.floor(q + 1e-9) if direction == "down" else math.ceil(q - 1e-9)
    return float(f"{q * 10 ** e:.3g}")


def _floor_to(x: float, step: float) -> float:
    return math.floor(x / step + 1e-9) * step


def _model_groups(runs) -> Dict[str, str]:
    """configuration key -> the key of the first configuration whose measured shares agree with its own at every
    draw (to 6 significant digits): configurations that differ only in fields the census never reaches."""
    sig: Dict[str, Tuple] = {}
    for (key, k), r in sorted(runs.items()):
        rows = tuple(sorted((t, grp, float(f"{rec['share']:.6g}")) for t, by in r["gradient"]["terms"].items()
                            for grp, rec in by.items()))
        sig.setdefault(key, ())
        sig[key] = sig[key] + ((k, rows),)
    first: Dict[Tuple, str] = {}
    return {key: first.setdefault(s, key) for key, s in sorted(sig.items())}


def _heldout_blocked(xs: List[Tuple[str, int, float]], m: float, side: str) -> set:
    """The draws (configuration, seed) of one series that a bound with margin ``m`` on ``side`` ('lo' or 'hi') would
    block when each draw is judged against the bounds of the OTHER draws: leaving its seed out (what a fresh seed
    meets) and, separately, leaving its configuration out (what another configuration meets)."""
    blocked = set()
    for split in (1, 0):                       # 1: leave one seed out; 0: leave one configuration out
        for held in {x[split] for x in xs}:
            train = [x[2] for x in xs if x[split] != held]
            if len(train) < MIN_DRAWS:
                continue
            lo, hi = min(train), max(train)
            for x in xs:
                if x[split] == held and ((side == "hi" and x[2] > hi * m) or (side == "lo" and x[2] < lo / m)):
                    blocked.add((x[0], x[1]))
    return blocked


def _choose_margin(series: Dict[Any, List[Tuple[str, int, float]]], side: str) -> Tuple[float, Dict[str, int]]:
    """The margin of one side of the share bounds: the smallest ``MARGIN_GRID`` value at which the held-out replays of
    every series block no draw, then one grid step above it (room for draws and architectures the calibration did not
    see); the largest grid value when none reaches 0. Returns it and the blocked-draw count at every grid value."""
    counts: Dict[str, int] = {}
    for m in MARGIN_GRID:
        blocked: set = set()
        for xs in series.values():
            blocked |= _heldout_blocked(xs, m, side)
        counts[str(m)] = len(blocked)
    zero = [m for m in MARGIN_GRID if counts[str(m)] == 0]
    if not zero:
        return MARGIN_GRID[-1], counts
    i = MARGIN_GRID.index(zero[0])
    return MARGIN_GRID[min(i + 1, len(MARGIN_GRID) - 1)], counts


def _load(src: Path):
    """The configurations, the draw seeds and every measurement of the calibration folder ``src``."""
    from neural_trade.core.config import Config
    index = json.loads((src / "configs.json").read_text(encoding="utf-8"))
    draws = json.loads((src / "draws.json").read_text(encoding="utf-8"))["seeds"]
    runs: Dict[Tuple[str, int], Dict[str, Any]] = {}
    failed: Dict[str, str] = {}
    for key in index:
        cfg = Config.from_dict(json.loads((src / "cfg" / f"{key}.json").read_text(encoding="utf-8")))
        for k in range(len(draws)):
            p = src / "measurements" / f"{key}_d{k}.json"
            if not p.exists():
                failed[f"{key}_d{k}"] = "not measured"
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            if "error" in r:
                failed[f"{key}_d{k}"] = r["error"]
                continue
            r["_cfg"] = cfg
            runs[(key, k)] = r
    return index, draws, runs, failed


def derive(out: Path, measured: Optional[Path] = None) -> Dict[str, Any]:
    """Derive the thresholds from the measurements in ``measured`` (default ``out``) and write the table, the replay
    and the derived thresholds to ``out``."""
    from neural_trade.training import preflight_maths as pm
    src = Path(measured) if measured else out
    index, seeds, runs, failed = _load(src)
    stats: Dict[str, Any] = {"n_configurations": len(index), "n_draws": len(seeds), "n_measurements": len(runs),
                             "failed": failed}
    # 1. loss at initialisation
    worst_rel = worst_abs = dir_dev = 0.0
    ln2 = math.log(2.0)
    for r in runs.values():
        for name, row in r["terms"].items():
            if not row.get("active") or row.get("kind") == "structural":
                continue
            if name == "total" and r.get("objective") != "custom_loss":
                continue
            err = abs(row["measured"] - row["expected"])
            scale = max(abs(row["measured"]), abs(row["expected"]))
            worst_abs = max(worst_abs, err)
            if scale > 1e-3:
                worst_rel = max(worst_rel, err / scale)
            if name.startswith("dir_h"):
                dir_dev = max(dir_dev, abs(row["measured"] - ln2))
    rel_tol = max(1e-3, 10 * worst_rel)
    abs_tol = max(1e-5, 10 * worst_abs)
    # 2. units
    u_rel = u_abs = 0.0
    for r in runs.values():
        for name, base in r["components"].items():
            other = r["units"]["components"].get(name)
            if other is None:
                continue
            err = abs(base - other)
            u_abs = max(u_abs, err)
            if max(abs(base), abs(other)) > 1e-3:
                u_rel = max(u_rel, err / max(abs(base), abs(other)))
    # 3. gradient
    norms: Dict[Tuple[str, str], List[float]] = {}
    shares: Dict[Tuple[str, str], List[float]] = {}
    zeros: Dict[Tuple[str, str], List[str]] = {}
    exempt: Dict[str, int] = {}
    declared: Dict[Tuple[str, str], int] = {}
    fam: Dict[str, List[float]] = {}
    gshare: Dict[str, List[float]] = {}
    shares_keyed: Dict[Tuple[str, str], List[Tuple[str, int, float]]] = {}   # (term, group) -> (config, draw, share)
    gshare_keyed: Dict[str, List[Tuple[str, int, float]]] = {}
    hinge_seen: Dict[str, Dict[str, set]] = {}     # term -> config -> {exempt?} over its draws (both = a hinge)
    io_const: List[int] = []
    io_min: List[float] = []
    for (key, k), r in runs.items():
        g, cfg = r["gradient"], r["_cfg"]
        active = set()
        for term in g["values"]:
            is_exempt = pm.exemption(g, term, EXEMPT_WHEN_ZERO) is not None
            hinge_seen.setdefault(term, {}).setdefault(key, set()).add(is_exempt)
            if is_exempt:
                exempt[term] = exempt.get(term, 0) + 1
                continue
            active.add(term)
            for grp, rec in g["terms"].get(term, {}).items():
                if pm.declared_zero(cfg, term, grp, DECLARED_ZERO):
                    declared[(term, grp)] = declared.get((term, grp), 0) + 1
                elif rec["norm"] == 0.0:
                    zeros.setdefault((term, grp), []).append(f"{index[key][0]} d{k}")
                else:
                    norms.setdefault((term, grp), []).append(rec["norm"])
                    shares.setdefault((term, grp), []).append(rec["share"])
                    shares_keyed.setdefault((term, grp), []).append((key, k, rec["share"]))
        for family, term in FAMILIES.items():
            rec = (g.get("families", {}).get(family) or {}).get("terms", {}).get(term)
            if rec is not None and term in active:
                fam.setdefault(family, []).append(rec["min_norm"])
        for grp, v in g.get("group_share", {}).items():
            gshare.setdefault(grp, []).append(v)
            gshare_keyed.setdefault(grp, []).append((key, k, v))
        io = g.get("indicator_output")
        if io:
            io_const.append(sum(1 for s in io["stds"] if s < CONSTANT_STD))
            io_min.append(io["min_std"])
    floor: Dict[str, Dict[str, float]] = {}
    share: Dict[str, Dict[str, List[float]]] = {}
    for (term, grp), v in sorted(norms.items()):
        if len(v) >= MIN_DRAWS and (term, grp) not in zeros:
            floor.setdefault(term, {})[grp] = _sig(min(v) / 1000.0, "down")
    # the hinges: declared, plus any term exactly 0 in some draws and non-zero in others of one configuration
    hinges = dict(HINGES)
    for term, by_key in hinge_seen.items():
        if term not in hinges and any(len(states) == 2 for states in by_key.values()):
            hinges[term] = ("exactly 0 in some draws and not in others of one configuration in the calibration: a "
                            "hinge at its threshold")
    # leave-one-configuration-out holds out whole groups of configurations that measure the identical model (their
    # shares at every draw agree to 6 digits): a held-out configuration must not stay in through its twins
    model_of = _model_groups(runs)
    shares_keyed = {p: [(model_of[key], k, x) for key, k, x in xs] for p, xs in shares_keyed.items()}
    gshare_keyed = {g: [(model_of[key], k, x) for key, k, x in xs] for g, xs in gshare_keyed.items()}
    stats["distinct_models"] = len(set(model_of.values()))
    series = {p: xs for p, xs in shares_keyed.items() if len(xs) >= MIN_DRAWS}
    # the upper margin per term (rule 'gradient_share'); what one margin for all terms would have been is recorded
    m_hi_all, hi_counts_all = _choose_margin(series, "hi")
    m_hi: Dict[str, float] = {}
    hi_counts: Dict[str, Dict[str, int]] = {}
    for term in sorted({t for t, _ in series}):
        m_hi[term], hi_counts[term] = _choose_margin({p: xs for p, xs in series.items() if p[0] == term}, "hi")
    m_lo, lo_counts = _choose_margin({p: xs for p, xs in series.items() if p[0] not in hinges}, "lo")
    for (term, grp), xs in sorted(series.items()):
        v = [x for _, _, x in xs]
        share.setdefault(term, {})[grp] = [0.0 if term in hinges else _sig(min(v) / m_lo, "down"),
                                           min(1.0, _sig(max(v) * m_hi[term], "up"))]
    gseries = {(grp, "group"): xs for grp, xs in gshare_keyed.items() if len(xs) >= MIN_DRAWS}
    mg_hi, ghi_counts = _choose_margin(gseries, "hi")
    mg_lo, glo_counts = _choose_margin(gseries, "lo")
    group_share = {grp: [_sig(min(x for _, _, x in xs) / mg_lo, "down"),
                         min(1.0, _sig(max(x for _, _, x in xs) * mg_hi, "up"))] for (grp, _), xs in sorted(gseries.items())}
    stats["margin_selection"] = {"grid": list(MARGIN_GRID), "share_upper": {"chosen": m_hi, "blocked": hi_counts},
                                 "share_upper_one_for_all_terms": {"chosen": m_hi_all, "blocked": hi_counts_all},
                                 "share_lower": {"chosen": m_lo, "blocked": lo_counts},
                                 "group_upper": {"chosen": mg_hi, "blocked": ghi_counts},
                                 "group_lower": {"chosen": mg_lo, "blocked": glo_counts}}
    families = {f: {"term": FAMILIES[f], "floor": _sig(min(v) / 1000.0, "down")} for f, v in sorted(fam.items())}
    indicator_output = {"constant_std": CONSTANT_STD, "max_constant_channels": max(io_const) if io_const else 0,
                        "min_std_floor": _sig(min(io_min) / 10.0, "down") if io_min else 0.0}
    # 4. overfit
    reds = [pm.reduction(r["overfit"]["loss"], K_STEPS, TAIL) for r in runs.values() if "overfit" in r]
    min_red = _floor_to(min(reds) / 2.0, 0.01) if reds else 0.0
    thresholds = {
        "version": VERSION,
        "spec": pm.SPEC,
        "supersedes": [
            {"file": "preflight_thresholds_v1.yaml", "sha256": V1_SHA256,
             "why": "qa-deep of NT-326 (2026-12-03): v1 exempted six terms from the gradient floor by name (a dead "
                    "Casimir passed), its exemptions lived in code, its share bounds came from one draw per "
                    "configuration (a healthy N = 4 default, and the N = 3 default under a new draw, fell outside "
                    "them), and its gradient census and overfit did not use train_step's forward"},
            {"file": "preflight_thresholds_v2.yaml", "sha256": V2_SHA256,
             "why": "never wired: out of sample its share bounds on Casimir and vac_overflow blocked 2 of 24 healthy "
                    "cases (runs/impl_logs/nt-326/round1/oos_v2.log)"},
            {"file": "preflight_thresholds_v3.yaml", "sha256": V3_SHA256,
             "why": "qa-deep of round 1 (2026-12-03; its findings in BACKLOG NT-326): v3 dropped the hinges' upper "
                    "share bounds too (its rationale that a dominating hinge fails the other terms' lower bounds "
                    "was false: Casimir x1000 took 56-70% of a group with 0 violations); about 2% of 98 fresh "
                    "healthy draws were still blocked, because at 12 census windows NLL's gradient norm, which "
                    "dominates every share's denominator, varies up to about 300x between draws; and it judged "
                    "the configured weights, not the calibrated ones that train"}],
        "rules": _rules(pm.MATHS_BATCH),
        "calibration": {"n_configurations": len(index), "draws_per_configuration": len(seeds), "seeds": seeds,
                        "batch": pm.MATHS_BATCH, "window_bars": pm.MATHS_WINDOW_BARS,
                        "weights": "calibrated (train_and_evaluate(calibrate=True))",
                        "n_measurements": len(runs), "n_failed_to_run": len(failed),
                        "measurements": src.as_posix() + "/"},
        "loss_at_init": {"rel_tol": rel_tol, "abs_tol": abs_tol, "direction_ln2_band": DIRECTION_BAND},
        "units": {"price_mult": pm.UNITS_MULT, "rel_tol": max(1e-3, 10 * u_rel), "abs_tol": max(1e-5, 10 * u_abs)},
        "gradient": {"forward": "training", "exempt_when_zero": EXEMPT_WHEN_ZERO, "declared_zero": DECLARED_ZERO,
                     "hinges": hinges, "families": families, "floor": floor, "share": share,
                     "share_margins": {"lower": m_lo, "upper": m_hi}, "group_share": group_share,
                     "group_share_margins": {"lower": mg_lo, "upper": mg_hi}, "indicator_output": indicator_output},
        "overfit": {"steps": K_STEPS, "tail": TAIL, "min_reduction": min_red},
    }
    stats.update({"worst_rel_loss_err": worst_rel, "worst_abs_loss_err": worst_abs, "worst_dir_dev_from_ln2": dir_dev,
                  "worst_units_rel": u_rel, "worst_units_abs": u_abs, "min_overfit_reduction": min(reds) if reds else None,
                  "exact_zero_gradients_of_checked_pairs": {f"{t}:{g}": v for (t, g), v in sorted(zeros.items())},
                  "exempt_draws": exempt, "declared_zero_draws": {f"{t}:{g}": n for (t, g), n in sorted(declared.items())},
                  "smallest_gradient_norm": {f"{t}:{g}": min(v) for (t, g), v in sorted(norms.items())}})
    # the replay: every draw judged against the derived thresholds. A violation here means a healthy draw fails:
    # the thresholds are wrong or the check found a real defect (reported either way)
    replay = []
    margins: Dict[str, float] = {}
    for (key, k), r in runs.items():
        for f in pm.judge(r, thresholds, r["_cfg"]):
            replay.append({"config": index[key][:2], "draw": k, "kind": f.kind, "level": f.level, "field": f.field,
                           "message": f.message[:300]})
        for term, chk in r["gradient"].get("checks", {}).items():
            for grp, st in (chk.get("groups") or {}).items():
                if st.get("status") == "checked" and st["floor"]:
                    m = st["norm"] / st["floor"]
                    margins[f"{term}:{grp}"] = min(margins.get(f"{term}:{grp}", m), m)
    stats["replay_violations"] = [x for x in replay if x["level"] == "violation"]
    stats["replay_notes"] = {}
    for x in replay:
        if x["level"] == "note":
            stats["replay_notes"][x["kind"]] = stats["replay_notes"].get(x["kind"], 0) + 1
    stats["smallest_floor_margin"] = margins
    (out / "replay.json").write_text(json.dumps(replay, indent=1), encoding="utf-8")
    _table(out, index, runs, failed, thresholds, stats, norms, shares, zeros, gshare, fam, reds, io_const, io_min)
    (out / "thresholds_derived.json").write_text(json.dumps({"thresholds": thresholds, "stats": stats}, indent=1),
                                                 encoding="utf-8")
    print(f"{len(runs)} measurements of {len(index)} configurations, {len(failed)} failed to run, "
          f"{len(stats['replay_violations'])} replay violations, notes {stats['replay_notes']}, "
          f"{len(zeros)} checked pairs with an exactly zero gradient")
    return {"thresholds": thresholds, "stats": stats}


def _table(out, index, runs, failed, thr, stats, norms, shares, zeros, gshare, fam, reds, io_const, io_min) -> None:
    li, un, gt, ot = thr["loss_at_init"], thr["units"], thr["gradient"], thr["overfit"]
    lines = [f"# NT-326 calibration table, thresholds v{VERSION}", "",
             f"{len(index)} configurations x {len(thr['calibration']['seeds'])} draws (seeds "
             f"{thr['calibration']['seeds']}): {len(runs)} measured, {len(failed)} could not run.", "",
             "| check | worst value over all draws | threshold | margin |", "|---|---|---|---|",
             f"| loss at init, relative error | {stats['worst_rel_loss_err']:.3g} | {li['rel_tol']:.3g} | "
             f"x{li['rel_tol'] / max(stats['worst_rel_loss_err'], 1e-12):.3g} |",
             f"| loss at init, absolute error | {stats['worst_abs_loss_err']:.3g} | {li['abs_tol']:.3g} | "
             f"x{li['abs_tol'] / max(stats['worst_abs_loss_err'], 1e-12):.3g} |",
             f"| direction BCE vs ln 2 (a note) | {stats['worst_dir_dev_from_ln2']:.4f} | {li['direction_ln2_band']:.2f} | "
             f"x{li['direction_ln2_band'] / max(stats['worst_dir_dev_from_ln2'], 1e-12):.3g} |",
             f"| units, relative change | {stats['worst_units_rel']:.3g} | {un['rel_tol']:.3g} | "
             f"x{un['rel_tol'] / max(stats['worst_units_rel'], 1e-12):.3g} |",
             f"| overfit reduction (K={ot['steps']}, smallest) | {min(reds):.4f} | {ot['min_reduction']:.2f} | "
             f"x{(min(reds) / ot['min_reduction']) if ot['min_reduction'] else float('nan'):.3g} |",
             f"| indicator channels with std < {gt['indicator_output']['constant_std']:g} (most) | "
             f"{max(io_const) if io_const else 0} | {gt['indicator_output']['max_constant_channels']} | - |",
             f"| indicator channel std (smallest) | {min(io_min) if io_min else float('nan'):.3g} | "
             f"{gt['indicator_output']['min_std_floor']:.3g} | "
             f"x{(min(io_min) / gt['indicator_output']['min_std_floor']) if io_min else float('nan'):.3g} |", "",
             "Group share of the whole loss's gradient norm (smallest, largest, bounds):", ""]
    lines += [f"- {g}: {min(v):.4g}, {max(v):.4g}, {gt['group_share'][g]}" for g, v in sorted(gshare.items())]
    lines += ["", "| term | group | draws checked | smallest norm | floor | smallest margin | smallest share | "
              "largest share | share bounds |", "|---|---|---|---|---|---|---|---|---|"]
    for (term, grp), v in sorted(norms.items()):
        fl = gt["floor"].get(term, {}).get(grp)
        sb = gt["share"].get(term, {}).get(grp)
        margin = stats["smallest_floor_margin"].get(f"{term}:{grp}")
        lines.append(f"| {term} | {grp} | {len(v)} | {min(v):.3g} | {fl if fl is not None else 'none'} | "
                     f"{f'x{margin:.3g}' if margin else '-'} | {min(shares[(term, grp)]):.3g} | "
                     f"{max(shares[(term, grp)]):.3g} | {sb if sb else 'none'} |")
    lines += ["", "Checked pairs with an exactly zero gradient in a healthy draw (findings; no floor for them): "
              + (json.dumps({f"{t}:{g}": v[:4] for (t, g), v in sorted(zeros.items())}) if zeros else "none"),
              "", "Hinges (no lower share bound; upper bound and floor apply): " + ", ".join(sorted(gt.get("hinges", {}))),
              "", "Margin selection (draws blocked by the held-out replays at each grid margin; chosen = one step above the smallest with none): " + json.dumps(stats.get("margin_selection")),
              "", "Exempt (differentiable part exactly 0), draws per term: " + json.dumps(stats["exempt_draws"]),
              "", "Declared zero, draws per (term, group): " + json.dumps(stats["declared_zero_draws"]), "",
              "Families: " + json.dumps({f: {"smallest": min(v), "floor": gt["families"][f]["floor"],
                                             "draws": len(v)} for f, v in sorted(fam.items())}),
              "", "Failed to run:", ""] + [f"- {k}: {e[:200]}" for k, e in failed.items()]
    hinge: Dict[str, Dict[str, int]] = {}
    for r in runs.values():
        if "overfit" not in r:
            continue
        for name in HINGE_ROWS:
            row = r["terms"].get(name)
            if not row or not row.get("active"):
                continue
            h = hinge.setdefault(name, {"active_draws": 0, "zero_at_init": 0, "nonzero_after_overfit": 0,
                                        "zero_at_init_and_nonzero_after": 0, "changed_by_overfit": 0})
            h["active_draws"] += 1
            at0 = abs(row["measured"]) <= 1e-9
            after = abs(r["overfit"]["after"].get(name, 0.0)) > 1e-9
            h["zero_at_init"] += int(at0)
            h["nonzero_after_overfit"] += int(after)
            h["zero_at_init_and_nonzero_after"] += int(at0 and after)
            h["changed_by_overfit"] += int(abs(r["overfit"]["after"].get(name, 0.0) - row["measured"])
                                           > 1e-6 * max(1.0, abs(row["measured"])))
    stats["hinges_after_overfit"] = hinge
    lines += ["", f"Hinge terms (active weight) at initialisation and after the {K_STEPS}-step overfit, all draws "
              f"(train_step's forward):", "",
              "| term | active draws | 0 at init | non-zero after | 0 at init and non-zero after | value changed |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {h['active_draws']} | {h['zero_at_init']} | {h['nonzero_after_overfit']} | "
              f"{h['zero_at_init_and_nonzero_after']} | {h['changed_by_overfit']} |" for n, h in hinge.items()]
    far = sorted({index[key][0] for (key, _k), r in runs.items()
                  if any(n.startswith("dir_h") and row.get("active") and abs(row["measured"] - math.log(2)) > DIRECTION_BAND
                         for n, row in r["terms"].items())})
    stats["direction_band_exceeded_by"] = far
    lines += ["", f"Configurations whose direction BCE at initialisation is more than {DIRECTION_BAND} from ln 2 in at "
              f"least one draw ({len(far)} of {len(index)}; a note, never a block):", ""] + [f"- {x}" for x in far]
    lines += ["", f"Replay of all {len(runs)} draws against the derived thresholds: "
              f"{len(stats['replay_violations'])} violations, notes {json.dumps(stats['replay_notes'])}."]
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


HINGE_ROWS = ("casimir_val", "vac_val", "ife_val", "coherence_penalty_val", "vac_overflow_val")


def write_yaml(thresholds: Dict[str, Any], path: Path, out: Path) -> None:
    import yaml
    head = (f"# Pre-registered thresholds of the training preflight's mathematics checks, version {VERSION} (NT-326, "
            "D-074).\n"
            "# Derived by scripts/calibrate_preflight.py from the healthy configurations listed in\n"
            f"# {out.as_posix()}/table.md, each under several draws, by the rules and declarations below.\n"
            f"# Committed alone, before any code blocks on it (D-064). Never edited: a change is a new file (v{VERSION + 1})\n"
            "# named in the item that needs it. v1, v2 and v3 (preflight_thresholds_v1.yaml, _v2.yaml, _v3.yaml) stay as "
            "they were.\n")
    path.write_text(head + yaml.safe_dump(thresholds, sort_keys=False, width=110), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--draws", type=int, default=DRAWS, help="census seeds per configuration")
    ap.add_argument("--limit", type=int, default=0, help="measure at most this many draws (smoke)")
    ap.add_argument("--keys", nargs="*", default=None, help="measure only these configuration keys")
    ap.add_argument("--min-lookback", type=int, default=0, help="measure only configurations with at least this LOOKBACK")
    ap.add_argument("--max-lookback", type=int, default=10 ** 9, help="... and at most this LOOKBACK (memory: the "
                    "indicators build batch x T x T matrices, so long windows run with fewer workers)")
    ap.add_argument("--derive", action="store_true")
    ap.add_argument("--write-yaml", default=None)
    ap.add_argument("--measured", default=None, help="with --derive: the calibration folder whose measurements are "
                    "read (default --out); the table, replay and derived thresholds go to --out")
    ap.add_argument("--parts", nargs="*", default=None, help="re-measure only these parts (terms units gradient overfit) "
                    "into the stored measurements")
    ap.add_argument("--one", nargs=2, metavar=("CONFIG_JSON", "OUT_JSON"), help="(internal) measure one draw")
    ap.add_argument("--steps", type=int, default=K_STEPS)
    ap.add_argument("--seed", type=int, default=None, help="(internal, with --one) the census seed")
    args = ap.parse_args()
    if args.one:
        return measure_one(args.one[0], args.one[1], args.steps, args.parts, args.seed)
    if not args.out:
        ap.error("--out is required")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.derive:
        res = derive(out, Path(args.measured) if args.measured else None)
        if args.write_yaml:
            write_yaml(res["thresholds"], Path(args.write_yaml), out)
        return 0
    run_all(Path(args.runs), out, args.workers, args.limit, args.parts, args.draws, args.keys, args.min_lookback,
            args.max_lookback)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
