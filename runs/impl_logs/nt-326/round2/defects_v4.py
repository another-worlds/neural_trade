"""NT-326 repair round 2: every injected defect against the thresholds the preflight reads, on the same code.

The defects: criterion 5's four (x20 on the indicator logits, a term from targets only, a term in price units, a
stop_gradient on the direction skip); dead or detached Casimir and coherence (round 1's and qa-deep's variants);
qa-deep's other mutations of round 1 (D:/Разобрать/nt/nt_qa/nt326_r1/mutate_r1.py, mut_lam.json); a dead point, CRPS,
HD, T_perp and vac_overflow; the price heads x1000; an LR that cannot fit one batch and an optimizer that applies
nothing (qa-deep's overfit mutations, D:/Разобрать/nt/nt_qa/nt326_r1/overfit_mut.py); and the two the lead added,
LAMBDA_CASIMIR x1000 and LAMBDA_VAC_OVERFLOW x1000. Each runs on the reference default at the given N and census
draw k, measured as the preflight measures (spec 3, calibrated weights), and must give at least one violation.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python defects_v4.py <worktree> <out.json> <N: 3|4> <k> [thresholds]

(the thresholds file defaults to the one the preflight reads)
"""
import contextlib
import json
import sys
import time
from pathlib import Path

import neural_trade  # noqa: F401
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.registries import load_all
from neural_trade.training import preflight as pf
from neural_trade.training import preflight_maths as pm

WT, OUT, N, K = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
THR_PATH = Path(sys.argv[5]) if len(sys.argv) > 5 else pm.THRESHOLDS_PATH
THR = pm.load_thresholds(THR_PATH)
default = Config.from_yaml(WT / "configs" / "default.yaml")
BASE = default if N == 3 else default.copy(HORIZON_STEPS=[10, 15, 20, 30], EXTENDED_TREND_PERIODS=[10, 15, 20, 30])
SEED = pf.CENSUS_SEED + 7919 * K
#: (name, config overrides as a multiple of the base value, parts)
MUTATIONS = [
    "x20", "targets_only_tperp", "units_point_dollars", "skip_stop",                       # criterion 5
    "dead_casimir", "casimir_hinge_cut", "dead_coherence", "dead_coherence_hinge",         # Casimir and coherence
    "casimir_zero", "dead_vac_overflow", "point_zero", "targets_only_crps", "units_crps_dollars",   # qa-deep, r1
    "dead_point", "dead_crps", "dead_hd", "dead_tperp", "price_x1000", "lr_tiny", "noop_apply",
    "dead_vol",                                                                            # vol trains at 0.1
    "lam:LAMBDA_CASIMIR:1000", "lam:LAMBDA_VAC_OVERFLOW:1000", "lam:LAMBDA_T_PERP:100",     # over-weighted terms
    # information only (not required): qa-deep's smaller over-weights of round 1, which v3 did not catch either, and
    # the third physics term the calibration pass leaves unscaled
    "info:LAMBDA_CASIMIR:10", "info:LAMBDA_CASIMIR:100", "info:LAMBDA_VAC_OVERFLOW:100", "info:LAMBDA_HD:1000",
]


@contextlib.contextmanager
def mutation(name):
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

    dead = {"dead_casimir": "casimir_interference_loss", "dead_point": "point_huber", "dead_crps": "crps_gaussian_loss",
            "dead_hd": "hyper_decoherence_coupling_loss", "dead_tperp": "t_perp_calibration_loss",
            "dead_vac_overflow": "vacuum_overflow_t_perp_loss"}
    if name in dead:
        patch(F, dead[name], stop(getattr(F, dead[name])))
    elif name == "casimir_hinge_cut":           # only the variance inputs detached (qa-deep)
        real = F.casimir_interference_loss

        def casimir(model, *heads):
            n = len(heads) // 2
            return real(model, *(list(heads[:n]) + [tf.stop_gradient(v) for v in heads[n:]]))
        patch(F, "casimir_interference_loss", casimir)
    elif name == "casimir_zero":                # a broken hinge that is never on (qa-deep)
        real = F.casimir_interference_loss
        patch(F, "casimir_interference_loss", lambda *a, **k: 0.0 * real(*a, **k))
    elif name == "dead_coherence":              # the whole penalty detached, its value kept (round 1)
        real = F.custom_loss

        def detached(model, *a, **k):
            c = real(model, *a, **k)
            w = model.lambda_coherence_outer
            coh = tf.stop_gradient(c.coherence_penalty_val)
            return c._replace(coherence_penalty_val=coh, total=c.total - w * c.coherence_penalty_val + w * coh)
        patch(F, "custom_loss", detached)
        patch(Losses, "get_objective", staticmethod(lambda n: detached))
    elif name == "dead_coherence_hinge":        # only the magnitude hinge, the part with a gradient (qa-deep)
        real = F._finite_or_zero

        def fz(model, x, term, *a, **k):
            out = real(model, x, term, *a, **k)
            return tf.stop_gradient(out) if term == "magnitude_loss" else out
        patch(F, "_finite_or_zero", fz)
    elif name == "dead_vol":                    # vol detached: the calibration pass lifts its weight from 0 to 0.1
        real_fz = F._finite_or_zero

        def fz_vol(model, x, term, *a, **k):
            out = real_fz(model, x, term, *a, **k)
            return tf.stop_gradient(out) if term == "vol_loss" else out
        patch(F, "_finite_or_zero", fz_vol)
    elif name == "point_zero":                  # a term with a weight that returns 0 (qa-deep)
        real = F.point_huber
        patch(F, "point_huber", lambda *a, **k: 0.0 * real(*a, **k))
    elif name == "targets_only_tperp":
        patch(F, "t_perp_calibration_loss", lambda model, y, p, v: tf.square(
            tf.math.log(tf.reduce_mean(tf.square(tf.cast(y, tf.float32))) + 1e-8)))
    elif name == "targets_only_crps":           # qa-deep
        real = F.crps_gaussian_loss

        def crps(model, y, mu, var):
            yy = tf.cast(y, tf.float32)
            return real(model, y, tf.zeros_like(yy) + tf.reduce_mean(yy),
                        tf.zeros_like(yy) + tf.math.reduce_variance(yy) + 1e-3)
        patch(F, "crps_gaussian_loss", crps)
    elif name == "units_point_dollars":
        real = F.point_huber
        patch(F, "point_huber", lambda model, y, p, *a, **k: real(
            model, y * tf.cast(model.pred_scale, tf.float32), p * tf.cast(model.pred_scale, tf.float32)))
    elif name == "units_crps_dollars":          # qa-deep
        real = F.crps_gaussian_loss

        def crps_d(model, y, mu, var):
            s = tf.cast(model.pred_scale, tf.float32)
            return real(model, y * s, mu * s, var * s * s)
        patch(F, "crps_gaussian_loss", crps_d)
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
    elif name == "noop_apply":                  # the optimizers apply nothing (qa-deep, round 1)
        patch(tf.keras.optimizers.Optimizer, "apply_gradients", lambda self, *a, **k: None)
    elif name == "lr_tiny" or name.startswith(("lam:", "info:")):
        pass                                    # a config change, below
    else:
        raise SystemExit(name)
    try:
        yield
    finally:
        for obj, attr, value in reversed(undo):
            setattr(obj, attr, value)


res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
done = {r["mutation"] for r in res}
print(f"thresholds {THR_PATH.name} sha256 {THR['sha256']}; default N={N} k={K}", flush=True)
for name in MUTATIONS:
    if name in done:
        continue
    cfg, parts, steps = BASE, ("terms", "units", "gradient"), 0
    if name == "lr_tiny":
        cfg, parts, steps = BASE.copy(LR=1e-9), ("overfit",), 10
    elif name == "noop_apply":
        parts, steps = ("overfit",), 10
    elif name.startswith(("lam:", "info:")):
        _, field, mult = name.split(":")
        cfg = BASE.copy(**{field: getattr(BASE, field) * float(mult)})
    load_all(cfg, strict=False)
    t0 = time.time()
    with mutation(name):
        meas = pm.measure(cfg, steps=steps, parts=parts, seed=SEED)
    findings = pm.judge(meas, THR, cfg)
    viol = [f for f in findings if f.level == "violation"]
    if meas["weights"].get("calibrated") and meas["weights"].get("calibration") is None and name != "noop_apply":
        raise SystemExit(f"{name}: the calibration pass failed in this measurement (a full machine?): not judged, "
                         f"run the battery again")
    by = {}
    for f in viol:
        by.setdefault(f.kind, set()).add(f.field)
    g = meas.get("gradient") or {}
    row = {"mutation": name, "N": N, "k": K, "required": not name.startswith("info:"), "caught": bool(viol),
           "violations": {k: sorted(v) for k, v in by.items()},
           "n_violations": len(viol), "messages": [f.message for f in viol[:4]],
           "values": {t: g.get("values", {}).get(t) for t in ("casimir", "vac_overflow", "coherence", "vol", "t_perp")},
           "trained_weights": {k: v for k, v in meas["weights"]["trained"].items()
                               if k in ("lambda_casimir", "lambda_vac_overflow", "lambda_t_perp", "lambda_vol")}}
    res.append(row)
    print(f"{name} N={N} k={K}: {'CAUGHT' if viol else 'MISSED'} {json.dumps(row['violations'])} "
          f"({time.time() - t0:.0f} s)", flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    tf.keras.backend.clear_session()
missed = [r["mutation"] for r in res if not r["caught"] and r.get("required", True)]
info = {r["mutation"]: r["caught"] for r in res if not r.get("required", True)}
print(f"-- default N={N} k={K}: {sum(r.get('required', True) for r in res)} required defects, {len(missed)} missed "
      f"{missed}; information only (caught?): {info}")
