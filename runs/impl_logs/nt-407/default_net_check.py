"""NT-407 criterion 2 on the default network (configs/default.yaml on the screen layout, the bundled 30-day file, the
newest data; CPU, graph mode): from the same state, the steps with and without the evaluation after each give
bit-identical training losses, gradient norms and training state; one evaluation changes no training state; eval_loss
at steps 0, 1 and the last against an independent inference-mode pass (the difference is reported, not asserted).

    PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 python default_net_check.py <checkout>
"""
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("NT_PREFLIGHT_CENSUS", "skip")

import neural_trade  # noqa: E402,F401
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.experiments import lr_range as lr  # noqa: E402
from neural_trade.registries import load_all  # noqa: E402

WT = Path(sys.argv[1])
os.chdir(WT)                                     # CSV_PATH of configs/default.yaml is relative to the checkout


def bits(arrays):
    return [np.asarray(a).tobytes() for a in arrays]


def generators(model):
    out = []
    for layer in model.submodules:
        for g in (getattr(getattr(layer, "_random_generator", None), "_generator", None), getattr(layer, "_generator", None)):
            if callable(getattr(g, "reset_from_seed", None)):
                out.append(g)
    return out


def state(sweep):
    m = sweep.model
    s = {"weights": bits(w.numpy() for w in m.weights)}
    for key, opt in (("main", sweep.pair.main), ("indicator", sweep.pair.indicator)):
        s[f"optimizer_{key}"] = bits([v.numpy() for v in opt.variables()] + [opt.iterations.numpy()])
    s["clip_norm"] = bits([m._grad_clip_norm_var.numpy()])
    s["lambdas"] = {k: v.numpy().tobytes() for k, v in m._lambda_vars.items()}
    s["target_scale"] = bits([m.pred_scale.numpy(), m.pred_mean.numpy()])
    s["step_means"] = {k: bits(v.numpy() for v in mean.variables) for k, mean in m._step_means.items()}
    s["grad_health"] = bits([m._grad_norm_max._state.numpy(), m._grad_clip_steps._state.numpy()])
    s["mask_counters"] = bits([m._mask_counters._state.numpy()])
    s["generators"] = bits(g.state.numpy() for g in generators(m))
    s["bookkeeping"] = bits([m._contrib_means._state.numpy()]
                            + [v.numpy() for acc in (m.nonfinite_grad_steps, m._dir_head_acc, m._dir_gauss_acc,
                                                     m._pit_acc) for v in acc.variables]
                            + [acc._value.numpy() for acc in m._var_floor_counters.values()])
    return s


def zero_bookkeeping(sweep):
    m = sweep.model
    m._reset_light_accumulators()
    for acc in (*m._step_means.values(), m.nonfinite_grad_steps, m._dir_head_acc, m._dir_gauss_acc, m._pit_acc):
        acc.reset_state()


def _objective(model, x, y, lc, ext):
    y_pred = model(x, training=False)
    return model.custom_loss(x, y, y_pred[:3 * model.n_horizons], lc, ext, vacuum_overflow=None).total


def independent(model, arrays):
    """The objective's total from model(x, training=False), run eagerly (no trace)."""
    previous = tf.config.functions_run_eagerly()
    tf.config.run_functions_eagerly(True)
    try:
        return float(_objective(model, *(tf.constant(a) for a in arrays)))
    finally:
        tf.config.run_functions_eagerly(previous)


_TRACED = {}


def independent_traced(model, arrays):
    """The same, through its own tf.function (traced once, graph-optimised as the evaluation is)."""
    fn = _TRACED.setdefault(id(model), tf.function(lambda x, y, lc, ext: _objective(model, x, y, lc, ext)))
    return float(fn(*(tf.constant(a) for a in arrays)))


EAGER = "--eager" in sys.argv[2:]
tf.config.run_functions_eagerly(EAGER)
t_start = time.perf_counter()
head = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"git rev-parse HEAD: {head}")
print(f"mode: {'eager (every tf.function run eagerly)' if EAGER else 'graph (the step and the evaluation traced)'}")
cfg = lr.screen_layout_config(Config.from_yaml(WT / "configs/default.yaml")).copy(SEEDED_STOCHASTIC_LAYERS=True)
load_all(cfg, plugins_dir=getattr(cfg, "PLUGINS_DIR", None), strict=False)
print(f"config: configs/default.yaml on the screen layout, CSV_PATH={cfg.CSV_PATH}, DATA_END={cfg.DATA_END}, "
      f"INPUT_SERIES={cfg.INPUT_SERIES}, DETERMINISTIC_GRU={cfg.DETERMINISTIC_GRU}, CPU")
built = lr._build_model(cfg, 0, calibrate=True, cache={})
arrays = lr._training_arrays(built.prepared.train_ds)
lrs = lr.lr_schedule(1e-4, 1.0, 2)
sweep = lr._ModelSweep(cfg, built.model, built.pair, arrays, 0, len(lrs), other_group="frozen", curve="eval")
print(f"n_train {arrays[0].shape[0]}, batch {sweep.batch}, steps {len(lrs)} ({lrs[0]:.0e} to {lrs[-1]:.0e}), "
      f"main vars {len(sweep.main_vars)}, indicator vars {len(sweep.ind_vars)}, non-trainable "
      f"{len(sweep.model.non_trainable_weights)}, generators {len(generators(sweep.model))}; "
      f"built in {time.perf_counter() - t_start:.1f} s")
ok = True
last = len(lrs) - 1
for group in lr.GROUPS:
    sweep.curve = "train"
    sweep.reset()
    zero_bookkeeping(sweep)
    step = sweep.step_fn(group)
    rows_a = [step(k, float(r)) for k, r in enumerate(lrs)]
    state_a = state(sweep)
    sweep.curve = "eval"
    sweep.reset()
    zero_bookkeeping(sweep)
    step = sweep.step_fn(group)
    rows_b, kept = [], {}
    for k, r in enumerate(lrs):
        rows_b.append(step(k, float(r)))
        if k in (0, 1, last):
            kept[k] = sweep.model.get_weights()
    state_b = state(sweep)
    same_cols = all(bits(r[c] for r in rows_a) == bits(r[c] for r in rows_b)
                    for c in ("loss", "grad_norm_main", "grad_norm_indicator"))
    differing = sorted(k for k in state_a if state_a[k] != state_b[k])
    before = state(sweep)
    sweep._eval_fn(*sweep._block)
    after_one = sorted(k for k in before if before[k] != state(sweep)[k])
    print(f"[{group}] train columns (loss, grad norms) bit-identical with and without the evaluation: {same_cols}")
    print(f"[{group}] training state after the sweep bit-identical: {not differing} (differing: {differing})")
    print(f"[{group}] one evaluation leaves every training state unchanged: {not after_one} (changed: {after_one})")
    print(f"[{group}] masked_train {[r['masked_train'] for r in rows_b]}, masked_eval {[r['masked_eval'] for r in rows_b]}")
    print(f"[{group}] ind_logit_move {[round(r['ind_logit_move'], 6) for r in rows_b]}")
    for k, weights in kept.items():
        sweep.model.set_weights(weights)
        ind = independent(sweep.model, arrays)
        e = rows_b[k]["eval_loss"]
        line = (f"[{group}] step {k}: eval_loss {e!r}, independent eager pass {ind!r} (relative difference "
                f"{abs(e - ind) / max(abs(ind), 1e-30):.3e})")
        if not EAGER:
            tr = independent_traced(sweep.model, arrays)
            line += f", independent traced pass {tr!r} ({'equal' if tr == e else 'differs'})"
        elif e != ind:
            ok = False
        print(line)
    ok = ok and same_cols and not differing and not after_one
if not EAGER:
    print(f"tracing counts: train step {sweep._fn.experimental_get_tracing_count()}, evaluation "
          f"{sweep._eval_fn.experimental_get_tracing_count()}")
print(f"RESULT: {'PASS' if ok else 'FAIL'} ({time.perf_counter() - t_start:.1f} s)")
