"""NT-142 criterion 2, the lead's check (2026-12-23): does a gradient whose elements are finite, but whose norm overflows
float32, pass CustomTrainModel's finite guard, and what do the two optimizers then receive?

Hand-made gradients through the model's own `_guard_and_clip` (as tests/test_screen_clip_nt444.py does), CPU, eager.
"""
import types

from neural_trade.core.config import Config  # noqa: F401  (neural_trade before tensorflow)

import tensorflow as tf

from neural_trade.training.custom_model import CustomTrainModel, _AccumGroup

GROUPS = ("main", "indicator")


def run(name, ga, gb, gi, loss=1.0):
    a, b, ind = tf.Variable([1.0, 2.0]), tf.Variable([3.0, 4.0]), tf.Variable([5.0])
    fake = types.SimpleNamespace(
        trainable_variables=[a, b, ind], _indicator_var_ids={id(ind)}, grad_clip_norm=20.0,
        nonfinite_grad_steps=tf.keras.metrics.Sum(), _grad_norm_max=_AccumGroup(GROUPS, "max"),
        _grad_clip_steps=_AccumGroup(GROUPS, "sum"))
    grads = [tf.constant(g, tf.float32) for g in (ga, gb, gi)]
    nn, iv, joint = CustomTrainModel._guard_and_clip(fake, grads, tf.constant(loss, tf.float32))
    opt = tf.keras.optimizers.Adam(1e-3)
    opt.apply_gradients(nn)
    opt2 = tf.keras.optimizers.Adam(1e-3)
    opt2.apply_gradients(iv)
    print(f"{name}\n  elements finite: {all(bool(tf.reduce_all(tf.math.is_finite(g))) for g in grads)}; joint norm {float(joint)}"
          f"\n  counted non-finite: {float(fake.nonfinite_grad_steps.result())}; counted clipped: "
          f"{ {g: float(fake._grad_clip_steps[g].result()) for g in GROUPS} }"
          f"\n  clipped main gradients: {[g.numpy().tolist() for g, _ in nn]}; indicator {[g.numpy().tolist() for g, _ in iv]}"
          f"\n  main weights after one Adam step: {a.numpy().tolist()} {b.numpy().tolist()}; indicator {ind.numpy().tolist()}")


run("ordinary step", [9.0, 0.0], [0.0, 12.0], [15.0])
run("one element of 1e20 in the main group (its square overflows float32)", [1e20, 0.0], [0.0, 12.0], [15.0])
run("one element of 1e18 in the main group (its square does not)", [1e18, 0.0], [0.0, 12.0], [15.0])
run("a NaN element (the guard's own case)", [float("nan"), 0.0], [0.0, 12.0], [15.0])
