"""NT-126: the vacuum_overflow term's ``signal_energy`` form (``Config.VAC_OVERFLOW_FORM``).

Today's form (``overflow``, the default, unchanged) compares relu(mean_d h_sat^2 - E_max) of the noise-filled T-perp
projection with the mean residual. Its noise level is under ``stop_gradient``, so autodiff disagrees in sign with a
finite difference from a = 1 up (h = tanh(a z)), and the overflow never comes near a residual of 0.5, so the term
cannot fall below about 0.5. ``signal_energy`` compares the projection's energy BEFORE the noise, q = mean_d h^2 in
[0, 1), with the saturated residual t = c (1 - exp(-r / c)), c = min(E_max, 1).

The criteria run with the real layers of a built model (the noise layer ``vacuum_saturation`` and the head
``vacuum_overflow``, wired as the model wires them) and the real loss function; the evidence table is
``runs/impl_logs/nt-126/vac_overflow_sign.txt``.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.losses import vacuum_overflow_t_perp_loss
from neural_trade.models.layers.vacuum_saturation_noise import vacuum_signal_energy
from neural_trade.models.registry import Models
from tests.pre_d073 import PRE_D073

B = 2048
RESIDUAL = 0.5
A_VALUES = (0.3, 1.0, 2.0, 4.0)
SEEDS = (0, 1, 2)
FORMS = ("overflow", "signal_energy")


def _cfg(form, **overrides):
    return Config(**PRE_D073, INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, MA_SPANS=[5],
                  MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}], RSI_PERIODS=[14], BB_PERIODS=[20],
                  VAC_OVERFLOW_FORM=form, SEEDED_STOCHASTIC_LAYERS=True, **overrides)


def _side_path(form, model_name="gru_attention"):
    cfg = _cfg(form, MODEL_NAME=model_name)
    tf.keras.utils.set_random_seed(0)
    model = Models.build(model_name, cfg)
    proj, noise, head = (model.get_layer(n) for n in ("t_perp_proj", "vacuum_saturation", "vacuum_overflow"))
    src = head.input._keras_history.layer
    if src is noise:
        def fwd(h, training=True):
            return head(noise(h, training=training))
    else:
        assert src is proj, src.name

        def fwd(h, training=True):
            return head(h)
    return SimpleNamespace(cfg=cfg, model=model, proj=proj, noise=noise, head=head, fwd=fwd, reads=src.name,
                           ns=SimpleNamespace(config=cfg))


@pytest.fixture(scope="module")
def paths():
    return {form: _side_path(form) for form in FORMS}


def _pairs(n, residual=RESIDUAL):
    return (tf.fill([n, 1], float(residual)), tf.zeros([n, 1])) * 3


def _z(seed, dim):
    return tf.constant(np.random.default_rng(seed).normal(0.0, 1.0, size=(B, dim)).astype(np.float32))


def _loss(sp, a, z, noise_seed):
    sp.noise._generator.reset_from_seed(noise_seed)
    return vacuum_overflow_t_perp_loss(sp.ns, sp.fwd(tf.tanh(a * z)), *_pairs(int(z.shape[0])))


def _autodiff_and_fd(sp, a, z, noise_seed, delta=1e-3):
    av = tf.Variable(a, dtype=tf.float32)
    with tf.GradientTape() as tape:
        val = _loss(sp, av, z, noise_seed)
    g = float(tape.gradient(val, av))
    fd = (float(_loss(sp, tf.constant(a + delta), z, noise_seed))
          - float(_loss(sp, tf.constant(a - delta), z, noise_seed))) / (2.0 * delta)
    return float(val), g, fd


# ------------------------------------------------------------------------------------- the switch and the wiring
@pytest.mark.parametrize("model_name", ["gru_attention", "gru_small", "linear_indicators"])
def test_the_default_is_todays_overflow_head_and_the_switch_reads_the_projection(model_name):
    assert Config().VAC_OVERFLOW_FORM == "overflow"
    assert _side_path("overflow", model_name).reads == "vacuum_saturation"
    assert _side_path("signal_energy", model_name).reads == "t_perp_proj"


def test_signal_energy_head_is_q_and_live_at_inference_where_the_overflow_is_zero(paths):
    """The head of the switch is q = mean_d h^2 of the projection, the same at training=False; today's head is 0
    there on every window (the noise layer passes h through and mean_d h^2 < 1 = E_max), so in the NT-037 probe's
    ``training=False`` forward today's term is a constant with no gradient, and the switch's term is live."""
    rng = np.random.default_rng(1)
    x = tf.constant(np.cumsum(rng.normal(0.0, 0.25, size=(64, 60)), axis=1).astype(np.float32))
    for form, sp in paths.items():
        sub = tf.keras.Model(sp.model.input, [sp.proj.output, sp.head.output])
        h, ov = sub(x, training=False)
        if form == "overflow":
            assert float(tf.reduce_max(tf.abs(ov))) == 0.0
        else:
            np.testing.assert_array_equal(ov.numpy(), vacuum_signal_energy(h).numpy())
            assert float(tf.reduce_min(ov)) > 0.0
            with tf.GradientTape() as tape:
                h, ov = sub(x, training=False)
                val = vacuum_overflow_t_perp_loss(sp.ns, ov, *_pairs(64))
            g = tape.gradient(val, sp.proj.kernel)
            assert g is not None and float(tf.norm(g)) > 0.0


def test_vacuum_signal_energy_is_the_mean_square_and_zero_on_a_non_finite_window():
    h = np.array([[0.5, -0.5, 0.0, 1.0], [np.nan, 0.1, 0.2, 0.3], [np.inf, 0.0, 0.0, 0.0]], np.float32)
    q = vacuum_signal_energy(tf.constant(h)).numpy()
    assert q.shape == (3, 1)
    assert q[0, 0] == pytest.approx(0.375) and q[1, 0] == 0.0 and q[2, 0] == 0.0


# ------------------------------------------------------------------------------------- criterion 1: the sign
@pytest.mark.parametrize("a", A_VALUES)
def test_switch_on_autodiff_and_a_finite_difference_agree_for_h_tanh_a_z(paths, a):
    """Criterion 1: with the switch on, the sign (and the value) of autodiff dL/da equals the central finite
    difference under the same seeds, at a = 0.3, 1, 2 and 4."""
    sp = paths["signal_energy"]
    for seed in SEEDS:
        _, g, fd = _autodiff_and_fd(sp, a, _z(seed, int(sp.proj.units)), seed)
        assert np.sign(g) == np.sign(fd) != 0, (seed, g, fd)
        assert g == pytest.approx(fd, rel=2e-2, abs=1e-4), (seed, g, fd)


@pytest.mark.parametrize("a", (1.0, 2.0, 4.0))
def test_switch_off_still_shows_todays_sign_error(paths, a):
    """Today's form, kept as the default: autodiff says more signal lowers the term, a finite difference with the
    same noise draw says it raises it (the noise level, under stop_gradient, falls as the signal grows)."""
    sp = paths["overflow"]
    for seed in SEEDS:
        _, g, fd = _autodiff_and_fd(sp, a, _z(seed, int(sp.proj.units)), seed)
        assert g < 0.0 < fd, (seed, g, fd)


# ------------------------------------------------------------------------------------- criterion 2: the reach
def test_switch_on_the_term_is_pushed_below_0_1_at_a_residual_of_0_5(paths):
    """Criterion 2: Adam on the real projection (kernel and bias) fed the model's own context, at a residual of 0.5
    on every window, takes the switch's term from its initial value to below 0.1."""
    sp = paths["signal_energy"]
    rng = np.random.default_rng(2)
    windows = np.cumsum(rng.normal(0.0, 0.25, size=(512, 60)), axis=1)
    ctx = tf.keras.Model(sp.model.input, sp.proj.input)(tf.constant((windows - windows[:, -1:]).astype(np.float32)),
                                                         training=False)
    dense = tf.keras.layers.Dense.from_config(sp.proj.get_config())
    dense.build(ctx.shape)
    dense.set_weights(sp.proj.get_weights())
    opt = tf.keras.optimizers.Adam(1e-2)
    first = None
    for _ in range(200):
        with tf.GradientTape() as tape:
            val = vacuum_overflow_t_perp_loss(sp.ns, sp.fwd(dense(ctx)), *_pairs(512))
        first = float(val) if first is None else first
        opt.apply_gradients(zip(tape.gradient(val, dense.trainable_variables), dense.trainable_variables))
    last = float(vacuum_overflow_t_perp_loss(sp.ns, sp.fwd(dense(ctx)), *_pairs(512)))
    assert first > 0.1 and last < 0.1, (first, last)


def test_switch_off_cannot_fall_below_about_0_5_at_a_residual_of_0_5(paths):
    """Today's reachable range (the docstring's): over a in [0.05, 8] the overflow stays below 0.15 and the term
    above 0.45 at a residual of 0.5."""
    sp = paths["overflow"]
    z = _z(0, int(sp.proj.units))
    for a in (0.05, 0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0):
        sp.noise._generator.reset_from_seed(0)
        ov = sp.fwd(tf.tanh(a * z))
        val = float(vacuum_overflow_t_perp_loss(sp.ns, ov, *_pairs(B)))
        assert float(tf.reduce_mean(ov)) < 0.15 and val > 0.45, (a, val)


@pytest.mark.parametrize("e_max", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("residual", [0.01, 0.5, 3.0, 10.0])
def test_the_target_is_below_one_and_the_term_is_zero_where_q_meets_it(e_max, residual):
    """t = c (1 - exp(-r / c)), c = min(E_max, 1): about r for a small r, below c for any r, so some q in [0, 1)
    meets it and the term is 0 there."""
    cfg = _cfg("signal_energy", VACUUM_E_MAX=e_max)
    c = min(e_max, 1.0)
    t = c * (1.0 - np.exp(-residual / c))
    assert 0.0 < t < c <= 1.0
    if residual <= 0.01:
        assert t == pytest.approx(residual, rel=0.02)
    ov = tf.fill([16, 1], float(t))
    assert float(vacuum_overflow_t_perp_loss(SimpleNamespace(config=cfg), ov, *_pairs(16, residual))) < 1e-10


def test_switch_on_the_term_sends_no_gradient_into_the_price_heads():
    """The target (the saturated residual) is under stop_gradient in both forms: only q is pulled."""
    cfg = _cfg("signal_energy")
    rng = np.random.default_rng(5)
    hv = tf.Variable(rng.normal(0.0, 1.0, size=(128, 16)).astype(np.float32))
    ys = [tf.constant(rng.normal(0.0, 1.0, size=(128, 1)).astype(np.float32)) for _ in range(3)]
    ps = [tf.Variable(rng.normal(0.0, 1.0, size=(128, 1)).astype(np.float32)) for _ in range(3)]
    with tf.GradientTape() as tape:
        val = vacuum_overflow_t_perp_loss(SimpleNamespace(config=cfg), vacuum_signal_energy(tf.tanh(hv)),
                                          ys[0], ps[0], ys[1], ps[1], ys[2], ps[2])
    g_h, *g_p = tape.gradient(val, [hv] + ps)
    assert float(val) >= 0.0 and g_h is not None and float(tf.norm(g_h)) > 0.0
    assert all(g is None for g in g_p)
