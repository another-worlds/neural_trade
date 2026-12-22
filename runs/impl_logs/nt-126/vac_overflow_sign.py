"""NT-126 evidence: the vacuum_overflow term's gradient sign and reach, switch off (VAC_OVERFLOW_FORM overflow, today)
and on (signal_energy), with the real layers of a built gru_attention model and the real loss function.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-126/vac_overflow_sign.py

The model is the tiny close-only gru_attention of tests/conftest.py's ``tiny_close_only_config`` (the pre-D-073
network), with ``SEEDED_STOCHASTIC_LAYERS`` on so that the vacuum noise can be drawn again from the same seed. The
head ``vacuum_overflow`` and the noise layer ``vacuum_saturation`` are taken from the model; which tensor the head
reads (the noise layer's output, or the projection ``t_perp_proj`` before it) is read from the model's own graph.

1. Sign table. h = tanh(a z), z ~ N(0, 1) of shape [B, T_PERP_DIM], every horizon's residual |y - p| = 0.5. L(a) is
   the term (``losses.functions.vacuum_overflow_t_perp_loss``) on the head's output; autodiff dL/da against a
   central finite difference with the same noise draw (the generator reset to the same seed before every forward),
   at two step sizes. Five (z, noise) seed pairs.
2. Reach. L over a grid of a, for both forms; then Adam on a alone, and on the real projection's kernel and bias
   (the model's own context on random-walk windows, a fresh noise draw every step as in training), 300 steps each.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import neural_trade  # noqa: E402,F401  (before tensorflow: the CUDA DLLs)
import tensorflow as tf  # noqa: E402

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.losses import vacuum_overflow_t_perp_loss  # noqa: E402
from neural_trade.models.registry import Models  # noqa: E402
from tests.pre_d073 import PRE_D073  # noqa: E402

B = 2048
RESIDUAL = 0.5
A_VALUES = (0.05, 0.3, 1.0, 2.0, 4.0)
GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
SEEDS = (0, 1, 2, 3, 4)
FORMS = ("overflow", "signal_energy")
OUT = Path(__file__).resolve().parent


def tiny_cfg(form: str) -> Config:
    return Config(**PRE_D073, INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, MA_SPANS=[5],
                  MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}], RSI_PERIODS=[14], BB_PERIODS=[20],
                  VAC_OVERFLOW_FORM=form, SEEDED_STOCHASTIC_LAYERS=True)


def side_path(form: str) -> SimpleNamespace:
    cfg = tiny_cfg(form)
    tf.keras.utils.set_random_seed(0)
    model = Models.build(cfg.MODEL_NAME, cfg)
    proj, noise, head = (model.get_layer(n) for n in ("t_perp_proj", "vacuum_saturation", "vacuum_overflow"))
    src = head.input._keras_history.layer
    if src is noise:
        def fwd(h, training=True):
            return head(noise(h, training=training))
    elif src is proj:
        def fwd(h, training=True):
            return head(h)
    else:
        raise AssertionError(f"vacuum_overflow reads {src.name}")
    return SimpleNamespace(cfg=cfg, model=model, proj=proj, noise=noise, head=head, fwd=fwd, reads=src.name,
                           ns=SimpleNamespace(config=cfg))


def pairs(n: int):
    y = tf.fill([n, 1], RESIDUAL)
    p = tf.zeros([n, 1])
    return (y, p) * 3


def loss_at(sp, a, z, noise_seed):
    sp.noise._generator.reset_from_seed(noise_seed)
    ov = sp.fwd(tf.tanh(a * z))
    return vacuum_overflow_t_perp_loss(sp.ns, ov, *pairs(int(z.shape[0]))), ov


def autodiff(sp, a, z, noise_seed):
    av = tf.Variable(a, dtype=tf.float32)
    with tf.GradientTape() as tape:
        val, ov = loss_at(sp, av, z, noise_seed)
    return float(val), float(tape.gradient(val, av)), float(tf.reduce_mean(ov))


def fd(sp, a, z, noise_seed, delta):
    hi, _ = loss_at(sp, tf.constant(a + delta), z, noise_seed)
    lo, _ = loss_at(sp, tf.constant(a - delta), z, noise_seed)
    return (float(hi) - float(lo)) / (2.0 * delta)


def zs(seed: int, dim: int):
    return tf.constant(np.random.default_rng(seed).normal(0.0, 1.0, size=(B, dim)).astype(np.float32))


def random_walk_windows(seed: int, n: int, lookback: int):
    """Window-relative close windows ((close - last close) / pred_scale, pred_scale 1 here): a random walk whose
    one-bar change is 0.25 target-scaler units, about a 1-minute bar against the 15-minute delta scale."""
    steps = np.random.default_rng(seed).normal(0.0, 0.25, size=(n, lookback))
    path = np.cumsum(steps, axis=1)
    return tf.constant((path - path[:, -1:]).astype(np.float32))


def descend_a(sp, a0, steps=300, lr=0.05, seed=0):
    z = zs(seed, int(sp.proj.units))
    av = tf.Variable(a0, dtype=tf.float32)
    opt = tf.keras.optimizers.Adam(lr)
    sp.noise._generator.reset_from_seed(seed)
    trace = []
    for k in range(steps + 1):
        with tf.GradientTape() as tape:
            ov = sp.fwd(tf.tanh(av * z))        # a fresh noise draw every step, as in training
            val = vacuum_overflow_t_perp_loss(sp.ns, ov, *pairs(B))
        if k % 50 == 0:
            trace.append((k, float(av), float(val)))
        if k < steps:
            opt.apply_gradients([(tape.gradient(val, av), av)])
    return trace


def descend_kernel(sp, steps=300, lr=0.01, seed=0):
    """Adam on a copy of the real t_perp_proj (kernel and bias) fed the model's own context of random-walk windows."""
    ctx_model = tf.keras.Model(sp.model.input, sp.proj.input)
    ctx = ctx_model(random_walk_windows(seed, B, int(sp.cfg.LOOKBACK)), training=False)
    dense = tf.keras.layers.Dense.from_config(sp.proj.get_config())
    dense.build(ctx.shape)
    dense.set_weights(sp.proj.get_weights())
    opt = tf.keras.optimizers.Adam(lr)
    sp.noise._generator.reset_from_seed(seed)
    trace = []
    for k in range(steps + 1):
        with tf.GradientTape() as tape:
            h = dense(ctx)
            ov = sp.fwd(h)
            val = vacuum_overflow_t_perp_loss(sp.ns, ov, *pairs(B))
        if k % 50 == 0:
            q = float(tf.reduce_mean(tf.square(h)))
            trace.append((k, float(val), q, float(tf.reduce_mean(ov)),
                          float(tf.reduce_mean(tf.cast(tf.abs(h) > 0.99, tf.float32)))))
        if k < steps:
            g = tape.gradient(val, dense.trainable_variables)
            opt.apply_gradients(zip(g, dense.trainable_variables))
    return trace, float(tf.reduce_mean(tf.square(ctx))), int(ctx.shape[1])


def main():
    result = {"B": B, "residual": RESIDUAL, "seeds": list(SEEDS), "forms": {}}
    lines = [f"NT-126: vacuum_overflow term, h = tanh(a z), B = {B}, residual |y - p| = {RESIDUAL} on every horizon",
             "L = vacuum_overflow_t_perp_loss on the built model's vacuum_overflow head (gru_attention, tiny close-only "
             "config, SEEDED_STOCHASTIC_LAYERS on)", ""]
    for form in FORMS:
        sp = side_path(form)
        dim = int(sp.proj.units)
        rows = []
        lines.append(f"== VAC_OVERFLOW_FORM {form}: the head reads '{sp.reads}', T_PERP_DIM {dim}")
        lines.append("seed     a        L       mean head   autodiff dL/da   FD d=1e-3     FD d=1e-2    signs agree")
        for seed in SEEDS:
            z = zs(seed, dim)
            for a in A_VALUES:
                val, g, ov = autodiff(sp, a, z, seed)
                f3, f2 = fd(sp, a, z, seed, 1e-3), fd(sp, a, z, seed, 1e-2)
                agree = bool(np.sign(g) == np.sign(f3) == np.sign(f2))
                rows.append({"seed": seed, "a": a, "L": val, "mean_head": ov, "autodiff": g, "fd_1e-3": f3,
                             "fd_1e-2": f2, "agree": agree})
                lines.append(f"{seed:>4} {a:>6.2f} {val:>9.5f} {ov:>11.5f} {g:>+15.6f} {f3:>+12.6f} {f2:>+12.6f}"
                             f"    {'yes' if agree else 'NO'}")
        for a in A_VALUES:
            sel = [r for r in rows if r["a"] == a]
            lines.append(f"   a = {a:<5}: signs agree on {sum(r['agree'] for r in sel)} of {len(sel)} seeds")
        grid = []
        z0 = zs(0, dim)
        for a in GRID:
            val, ov = loss_at(sp, tf.constant(a), z0, 0)
            grid.append({"a": a, "L": float(val), "mean_head": float(tf.reduce_mean(ov))})
        best = min(grid, key=lambda r: r["L"])
        lines.append("grid of a (seed 0): " + ", ".join(f"a={r['a']}: L={r['L']:.4f} head={r['mean_head']:.4f}"
                                                     for r in grid))
        lines.append(f"smallest L on the grid: {best['L']:.5f} at a = {best['a']} (mean head {best['mean_head']:.5f})")
        da = {a0: descend_a(sp, a0) for a0 in (0.3, 4.0)}
        for a0, tr in da.items():
            lines.append(f"Adam on a from {a0} (lr 0.05, a fresh noise draw per step): "
                         + "; ".join(f"step {k}: a={av:.3f} L={val:.5f}" for k, av, val in tr))
        kt, ctx_ms, ctx_dim = descend_kernel(sp)
        lines.append(f"Adam on the real t_perp_proj (kernel {ctx_dim} x {dim} and bias, lr 0.01) fed the model's context "
                     f"of random-walk windows (mean square {ctx_ms:.4f}): "
                     + "; ".join(f"step {k}: L={val:.5f} q={q:.4f} head={ov:.4f} |h|>0.99: {sat:.3f}"
                                 for k, val, q, ov, sat in kt))
        lines.append("")
        result["forms"][form] = {"reads": sp.reads, "rows": rows, "grid": grid, "descend_a": da, "descend_kernel": kt}
    text = "\n".join(lines)
    print(text)
    (OUT / "vac_overflow_sign.txt").write_text(text + "\n", encoding="utf-8")
    (OUT / "vac_overflow_sign.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
