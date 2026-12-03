"""NT-326 repair round 1, evidence: the thresholds the preflight reads (v3) out of sample, and each injected defect.

Healthy cases the calibration never measured must give no violation: the reference default at N = 2, 4 and 5
(qa-deep's regression: every 4-horizon configuration was blocked), the default at N = 3 under sixteen census seeds
and at N = 4 under four, all outside the calibration's draws (k = 5..20 and 5..8; the calibration used k = 0..4),
other architectures at N = 4, the tests' tiny close-only configuration, and qa-deep's six variants. Then qa-deep's
mutations, on the default and on the default at N = 4: each must fail, and the line names the checks that fired.
(v2's run, oos_v2.py, had 8 and 2 such seeds; its two failures are why v3 exists.)

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-326/round1/oos_v3.py <worktree> <out.json>
"""
import contextlib
import json
import sys
import time
from pathlib import Path

import neural_trade  # noqa: F401
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.experiments.scenario import Scenario
from neural_trade.registries import load_all
from neural_trade.training import preflight as pf
from neural_trade.training import preflight_maths as pm

WT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(WT))
from tests.pre_d073 import PRE_D073  # noqa: E402

THR = pm.load_thresholds()
FOUR = [10, 15, 20, 30]


def scenario(path, name):
    for conf in Scenario.from_yaml(WT / "configs" / "scenarios" / path).configurations():
        if conf.name == name:
            return conf.config
    raise SystemExit(f"no configuration {path}:{name}")


def tiny(**kw):
    cfg = Config()
    cfg.EPOCHS, cfg.BATCH_SIZE, cfg.MAX_SEQUENCE_COUNT, cfg.PATIENCE, cfg.EARLY = 1, 16, 600, 1, 1
    cfg.INPUT_SERIES = ["close"]
    for k, v in PRE_D073.items():
        setattr(cfg, k, v)
    cfg.INDICATOR_FAMILIES = {}
    cfg.MA_SPANS, cfg.RSI_PERIODS, cfg.BB_PERIODS = [5], [14], [20]
    cfg.MACD_SETTINGS = [{"fast": 12, "slow": 26, "signal": 9}]
    for k, v in kw.items():
        setattr(cfg, k, v)
    cfg.validate()
    return cfg


def n_h(cfg, hz):
    return cfg.copy(HORIZON_STEPS=hz, EXTENDED_TREND_PERIODS=hz)


default = Config.from_yaml(WT / "configs" / "default.yaml")
seed0 = pf.CENSUS_SEED
healthy = [("default N2", n_h(default, [10, 20]), None), ("default N4", n_h(default, FOUR), None),
           ("default N5", n_h(default, [10, 15, 20, 30, 40]), None)]
healthy += [(f"default N3 seed k={k}", default, seed0 + 7919 * k) for k in range(5, 21)]
healthy += [(f"default N4 seed k={k}", n_h(default, FOUR), seed0 + 7919 * k) for k in range(5, 9)]
healthy += [("capacity_v1:control N4", n_h(scenario("capacity_v1.yaml", "control"), FOUR), None),
            ("capacity_v1:linear_indicators N4", n_h(scenario("capacity_v1.yaml", "linear_indicators"), FOUR), None),
            ("capacity_v1:gru_small N4", n_h(scenario("capacity_v1.yaml", "gru_small"), FOUR), None),
            ("tiny close-only N3", tiny(), None), ("tiny close-only N4", n_h(tiny(), FOUR), None)]
# qa-deep's out-of-sample variants of the default (they passed v1): v3 must not be narrower for them
healthy += [(f"default {k}={v}", default.copy(**{k: v}), None) for k, v in (
    ("NLL_KIND", "student_t"), ("OPTIMIZER_NAME", "adamw"), ("DIRECTION_LOSS", "focal_dice"), ("LOOKBACK", 120),
    ("WINDOW_NORMALIZER", "per_lag_standard"), ("LR", 3e-4))]


@contextlib.contextmanager
def mutation(name):
    """Install one of qa-deep's defects (``D:/Разобрать/nt/nt_qa/nt326/mutate.py``) for the duration."""
    from neural_trade.losses import functions as F
    from neural_trade.models import gru_attention as ga
    from neural_trade.models.layers.learnable_indicators import LearnableIndicators
    from neural_trade.registries.losses import Losses
    from neural_trade.utils import math as mh
    undo = []

    def patch(obj, attr, value):
        undo.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, value)

    def stop(fn):
        return lambda *a, **k: tf.stop_gradient(fn(*a, **k))

    if name in ("dead_casimir", "dead_point", "dead_crps", "dead_hd", "dead_tperp", "dead_vac_overflow"):
        fn = {"dead_casimir": "casimir_interference_loss", "dead_point": "point_huber", "dead_crps": "crps_gaussian_loss",
              "dead_hd": "hyper_decoherence_coupling_loss", "dead_tperp": "t_perp_calibration_loss",
              "dead_vac_overflow": "vacuum_overflow_t_perp_loss"}[name]
        patch(F, fn, stop(getattr(F, fn)))
    elif name == "dead_coherence":
        real = F.custom_loss

        def detached(model, *a, **k):
            c = real(model, *a, **k)
            w = model.lambda_coherence_outer
            coh = tf.stop_gradient(c.coherence_penalty_val)
            return c._replace(coherence_penalty_val=coh, total=c.total - w * c.coherence_penalty_val + w * coh)
        patch(F, "custom_loss", detached)
        patch(Losses, "get_objective", staticmethod(lambda n: detached))
    elif name == "targets_only_tperp":
        patch(F, "t_perp_calibration_loss", lambda model, y, p, v: tf.square(
            tf.math.log(tf.reduce_mean(tf.square(tf.cast(y, tf.float32))) + 1e-8)))
    elif name == "units_point_dollars":
        real = F.point_huber
        patch(F, "point_huber", lambda model, y, p, *a, **k: real(
            model, y * tf.cast(model.pred_scale, tf.float32), p * tf.cast(model.pred_scale, tf.float32)))
    elif name == "x20":
        patch(LearnableIndicators, "_alpha_from_logit", lambda self, logit: mh.alpha_from_logit(20.0 * logit))
    elif name in ("skip_stop", "price_x1000"):
        real_layers = ga.layers

        class _Layers:
            def __getattr__(self, k):
                return getattr(real_layers, k)

            def Dense(self, *a, name=None, **kw):  # noqa: N802
                dense = real_layers.Dense(*a, name=name, **kw)
                if mut == "skip_stop" and name and name.endswith("_skip"):
                    return lambda x: real_layers.Lambda(tf.stop_gradient, name=f"{name}_stop")(dense(x))
                if mut == "price_x1000" and name and name.startswith("price_h") and name[7:].isdigit():
                    return lambda x: real_layers.Lambda(lambda t: t * 1000.0, name=f"{name}_x")(dense(x))
                return dense
        mut = name
        patch(ga, "layers", _Layers())
    elif name == "lr_tiny":
        pass                     # a config change, below
    else:
        raise SystemExit(name)
    try:
        yield
    finally:
        for obj, attr, value in reversed(undo):
            setattr(obj, attr, value)


MUTATIONS = ["dead_casimir", "dead_coherence", "dead_vac_overflow", "dead_point", "dead_crps", "dead_hd",
             "dead_tperp", "targets_only_tperp", "units_point_dollars", "x20", "skip_stop", "price_x1000", "lr_tiny"]


def run(label, cfg, seed=None, parts=pm.PARTS, steps=10):
    load_all(cfg, strict=False)
    t0 = time.time()
    meas = pm.measure(cfg, steps=steps, parts=parts, seed=seed)
    findings = pm.judge(meas, THR, cfg)
    viol = [f for f in findings if f.level == "violation"]
    by = {}
    for f in viol:
        by.setdefault(f.kind, set()).add(f.field)
    line = f"{label}: {len(viol)} violation(s) {json.dumps({k: sorted(v) for k, v in sorted(by.items())})}"
    if "overfit" in meas:
        line += f" | overfit reduction {meas['overfit'].get('reduction', float('nan')):.4f}"
    print(f"{line} ({time.time() - t0:.0f} s)", flush=True)
    for f in viol[:3]:
        print(f"    {f.kind} {f.field}: {f.message[:170]}", flush=True)
    tf.keras.backend.clear_session()
    return {"case": label, "violations": [{"kind": f.kind, "field": f.field, "message": f.message} for f in viol],
            "notes": [f.kind for f in findings if f.level == "note"]}


out = {"thresholds_sha256": THR["sha256"], "healthy": [], "mutations": []}
print(f"thresholds {pm.THRESHOLDS_PATH.name} sha256 {THR['sha256']}\n-- healthy, never measured by the calibration")
for label, cfg, seed in healthy:
    out["healthy"].append(run(label, cfg, seed))
print("-- injected defects (each must fail)")
for base_label, base in (("default", default), ("default N4", n_h(default, FOUR))):
    for name in MUTATIONS:
        cfg = base.copy(LR=1e-9) if name == "lr_tiny" else base
        parts = ("overfit",) if name == "lr_tiny" else ("terms", "units", "gradient")
        with mutation(name):
            out["mutations"].append(run(f"{name} on {base_label}", cfg, parts=parts, steps=10 if name == "lr_tiny" else 0))
OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
bad_healthy = [r["case"] for r in out["healthy"] if r["violations"]]
missed = [r["case"] for r in out["mutations"] if not r["violations"]]
print(f"-- {len(out['healthy'])} healthy cases, {len(bad_healthy)} with a violation {bad_healthy}; "
      f"{len(out['mutations'])} defects, {len(missed)} not caught {missed}")
