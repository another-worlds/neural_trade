"""NT-135 and NT-089: the hyper-decoherence (HD) term's volatility statistic.

NT-135 (``Config.HD_LOCAL_VOL``): the default ``level_std`` (the std of the window's close values, today's graph) ranks a
steady trend above a choppy flat window; ``step_std`` (the std of the window's one-bar changes) ranks them as realised
volatility does. NT-089: a window with a +inf, -inf, NaN or 1e30 bar made the statistic, then every window's z-score and,
through ``0 * NaN``, the variance heads' gradient NaN, at ``LAMBDA_HD`` 0 too; the statistic is now sanitised before use
(``losses.functions._hd_log_local_vol``), bit for bit today's on finite windows.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.losses import functions as F
from neural_trade.losses import hyper_decoherence_coupling_loss
from neural_trade.models.gru_attention import window_scale

from tests.test_custom_loss import _batch, _heads, _y_pred

B, L = 64, 60
EPS = tf.constant(1e-3, dtype=tf.float32)
BAD_BARS = {"+inf": np.inf, "-inf": -np.inf, "nan": np.nan, "1e30": 1e30}


def _model(make_loss_model, **overrides):
    return make_loss_model(261.0, 3.2, config=Config(**overrides))


def _trend_and_chop(n_each=32, seed=0):
    """``n_each`` steady trends (a drift of 0.05-0.5 scaled units per bar, almost no noise) and ``n_each`` choppy
    flat windows (bars alternating around a level with noise 0.05-0.5 per bar, no drift), window-relative (the last
    bar is 0). A trend's one-bar changes are nearly constant, a chop's are large; a trend's levels spread far, a
    chop's do not."""
    rng = np.random.default_rng(seed)
    t = np.arange(L, dtype=np.float64)
    trend = rng.uniform(0.05, 0.5, size=(n_each, 1)) * t + rng.normal(0.0, 0.002, size=(n_each, L))
    chop = rng.uniform(0.05, 0.5, size=(n_each, 1)) * rng.choice([-1.0, 1.0], size=(n_each, L))
    x = np.concatenate([trend, chop], axis=0)
    return x - x[:, -1:]


def _np_step_std(x):
    return np.std(np.diff(x, axis=1), axis=1)


# ------------------------------------------------------------------------------------- NT-135 (the statistic)
def test_the_default_is_the_level_std_and_its_graph_is_todays_bit_for_bit(make_loss_model):
    """Finite windows: ``level_std`` gives exactly the values of the unguarded statistic of before NT-089/NT-135,
    and the term exactly its old value (a ``tf.where`` selects the same numbers)."""
    assert Config().HD_LOCAL_VOL == "level_std"
    m = _model(make_loss_model)
    rng = np.random.default_rng(1)
    x = tf.constant(rng.normal(0.0, 1.0, size=(B, L)).astype(np.float32) * rng.uniform(0.2, 3.0, size=(B, 1))
                    .astype(np.float32))
    v = [tf.constant(rng.uniform(0.3, 3.0, size=(B, 1)).astype(np.float32)) for _ in range(3)]
    old_log_vol = tf.math.log(tf.stop_gradient(tf.math.reduce_std(x, axis=1)) + EPS)
    np.testing.assert_array_equal(F._hd_log_local_vol(m, x, EPS).numpy(), old_log_vol.numpy())

    log_var = tf.math.log((tf.squeeze(v[0], 1) + tf.squeeze(v[1], 1) + tf.squeeze(v[2], 1)) / 3.0 + EPS)

    def z(a):
        return (a - tf.reduce_mean(a)) / (tf.math.reduce_std(a) + EPS)

    old = 1.0 - tf.reduce_mean(z(old_log_vol) * z(log_var))
    assert float(hyper_decoherence_coupling_loss(m, x, *v)) == float(old)


def test_step_std_is_the_std_of_the_one_bar_changes(make_loss_model):
    m = _model(make_loss_model, HD_LOCAL_VOL="step_std")
    x = _trend_and_chop()
    got = np.exp(F._hd_log_local_vol(m, tf.constant(x.astype(np.float32)), EPS).numpy()) - 1e-3
    np.testing.assert_allclose(got, _np_step_std(x.astype(np.float32).astype(np.float64)), rtol=1e-4, atol=1e-6)


def test_step_std_ranks_a_choppy_flat_window_above_a_steady_trend_and_rewards_that_variance_ordering(
        make_loss_model):
    """Criterion (1): a steady trend against a choppy flat window. ``step_std`` gives the chop the larger statistic
    (``level_std`` the trend: the defect), and a variance ordering that follows realised volatility (chop high,
    trend low) gets the lower HD loss under ``step_std`` (and the higher under ``level_std``)."""
    x = _trend_and_chop()
    xt = tf.constant(x.astype(np.float32))
    n = x.shape[0] // 2
    step = _model(make_loss_model, HD_LOCAL_VOL="step_std")
    level = _model(make_loss_model)
    vol_step = F._hd_log_local_vol(step, xt, EPS).numpy()
    vol_level = F._hd_log_local_vol(level, xt, EPS).numpy()
    assert vol_step[n:].min() > vol_step[:n].max(), "step_std: every chop above every trend"
    assert np.median(vol_level[:n]) > np.median(vol_level[n:]), "level_std ranks the trends higher (the defect)"

    realised = _np_step_std(x)
    follows = tf.constant((realised ** 2).reshape(-1, 1).astype(np.float32))        # chop high, trend low
    reverse = tf.constant((1.0 / realised ** 2).reshape(-1, 1).astype(np.float32))  # trend high, chop low
    step_follows = float(hyper_decoherence_coupling_loss(step, xt, follows, follows, follows))
    step_reverse = float(hyper_decoherence_coupling_loss(step, xt, reverse, reverse, reverse))
    level_follows = float(hyper_decoherence_coupling_loss(level, xt, follows, follows, follows))
    level_reverse = float(hyper_decoherence_coupling_loss(level, xt, reverse, reverse, reverse))
    assert step_follows < 0.05 and step_reverse > 1.95
    assert step_follows < step_reverse
    assert level_follows > level_reverse, "level_std rewards the reversed ordering on these windows"


def test_step_std_hd_is_bounded_and_sends_no_gradient_into_the_window(make_loss_model):
    """Criterion (2): the term stays in [0, 2], and the statistic is data (no gradient into the window)."""
    m = _model(make_loss_model, HD_LOCAL_VOL="step_std")
    rng = np.random.default_rng(3)
    for trial in range(5):
        xv = tf.Variable(rng.normal(0.0, 1.0, size=(B, L)).astype(np.float32)
                         * rng.uniform(0.1, 5.0, size=(B, 1)).astype(np.float32))
        v = [tf.Variable(rng.uniform(1e-4, 10.0, size=(B, 1)).astype(np.float32)) for _ in range(3)]
        with tf.GradientTape() as tape:
            val = hyper_decoherence_coupling_loss(m, xv, *v)
        assert 0.0 <= float(val) <= 2.0 + 1e-6, trial
        g_x, *g_v = tape.gradient(val, [xv] + v)
        assert g_x is None, "no gradient into the window (local_vol is under stop_gradient)"
        assert all(g is not None and bool(tf.reduce_all(tf.math.is_finite(g))) for g in g_v)


def test_under_window_sigma_step_std_is_not_constant_and_near_its_minimum_for_a_constant_unit_free_variance(
        make_loss_model):
    """WINDOW_NORMALIZER window_sigma (NT-107): the loss reads the input's close channel in target-scaler units (the
    model divides by the window scale u inside its graph), so the one-bar std is not constant across windows and
    the term is not blind. The variance heads carry u^2 (u from the same one-bar changes), so with a constant
    unit-free variance the term is near its minimum by construction; a unit-free variance against u still
    costs."""
    rng = np.random.default_rng(4)
    vol = rng.uniform(0.05, 1.0, size=(B, 1))
    path = np.cumsum(rng.normal(0.0, 1.0, size=(B, L)) * vol, axis=1)
    x = tf.constant((path - path[:, -1:]).astype(np.float32))
    m = _model(make_loss_model, HD_LOCAL_VOL="step_std")
    log_vol = F._hd_log_local_vol(m, x, EPS).numpy()
    assert np.std(log_vol) > 0.3, "the statistic varies across windows: the term is not blind"
    u = window_scale(x, horizon_bars=15.0, floor=1e-3)                  # [B, 1], the model's own scale
    constant = 0.8 * tf.square(u)                                       # a constant unit-free variance, times u^2
    against = (1.0 / tf.square(u) ** 2) * tf.square(u)                  # a unit-free variance of 1 / u^4, times u^2
    near_min = float(hyper_decoherence_coupling_loss(m, x, constant, constant, constant))
    costly = float(hyper_decoherence_coupling_loss(m, x, against, against, against))
    assert near_min < 0.05
    assert costly > 1.9


# ------------------------------------------------------------------------------------- NT-089 (non-finite bars)
def _bad_batch(bad, seed=8, last_close=110_000.0):
    rng = np.random.default_rng(seed)
    x, y, lc, ext = _batch(rng, last_close)
    xn = x.numpy().copy()
    xn[5, 17] = bad
    price, dirs, var = _heads(rng)
    return tf.constant(xn), y, lc, ext, price, dirs, var


@pytest.mark.parametrize("statistic", ["level_std", "step_std"])
@pytest.mark.parametrize("lambda_hd", [0.0, 0.1])
@pytest.mark.parametrize("bad", list(BAD_BARS))
def test_a_bad_bar_leaves_the_total_and_every_heads_gradient_finite(make_loss_model, bad, lambda_hd, statistic):
    """NT-089: +inf, -inf, NaN and 1e30 bars, at LAMBDA_HD 0 and 0.1, under both statistics: the total and the
    gradient into every one of the nine heads are finite, and the masked window is counted."""
    m = _model(make_loss_model, LAMBDA_HD=lambda_hd, HD_LOCAL_VOL=statistic)
    x, y, lc, ext, price, dirs, var = _bad_batch(BAD_BARS[bad])
    with tf.GradientTape() as tape:
        out = m.custom_loss(x, y, _y_pred(price, dirs, var), lc, ext)
    assert np.isfinite(float(out.total)) and np.isfinite(float(out.hd_val))
    assert 0.0 <= float(out.hd_val) <= 2.0 * lambda_hd + 1e-6
    grads = tape.gradient(out.total, price + dirs + var)
    for name, g in zip([f"{k}_h{i}" for k in ("price", "dir", "var") for i in range(3)], grads):
        assert g is not None and bool(tf.reduce_all(tf.math.is_finite(g))), f"non-finite gradient on {name}"
    fired = {t: float(c.result()) for t, c in m._mask_counters.items()}
    assert fired["hd_local_vol"] == 1.0
    assert fired["hd_loss"] == 0.0, "the term's own guard no longer has anything to mask"


@pytest.mark.parametrize("statistic", ["level_std", "step_std"])
def test_a_bad_window_enters_at_z_zero_and_the_others_keep_their_order(make_loss_model, statistic):
    m = _model(make_loss_model, HD_LOCAL_VOL=statistic)
    rng = np.random.default_rng(9)
    clean = rng.normal(0.0, 1.0, size=(B, L)).astype(np.float32) * rng.uniform(0.2, 3.0, size=(B, 1)).astype(np.float32)
    dirty = clean.copy()
    dirty[[3, 40], [10, 59]] = [np.inf, np.nan]
    got = F._hd_log_local_vol(m, tf.constant(dirty), EPS).numpy()
    ref = F._hd_log_local_vol(m, tf.constant(clean), EPS).numpy()
    good = np.ones(B, bool)
    good[[3, 40]] = False
    assert np.all(np.isfinite(got))
    np.testing.assert_array_equal(got[good], ref[good])                 # the good windows' statistic is untouched
    np.testing.assert_allclose(got[~good], got[good].mean(), rtol=1e-5)  # the bad ones sit at the good mean: z = 0


def test_with_no_good_window_the_term_is_one(make_loss_model):
    m = _model(make_loss_model)
    x = tf.fill([B, L], math.inf)
    v = tf.constant(np.linspace(0.5, 2.0, B, dtype=np.float32).reshape(-1, 1))
    assert float(hyper_decoherence_coupling_loss(m, x, v, v, v)) == pytest.approx(1.0, abs=1e-6)


def test_strict_mode_lifts_the_hd_mask(make_loss_model):
    """``STRICT_LOSS_MASKS`` (NT-036) makes a bad bar loud again: the term and the total are not finite."""
    m = _model(make_loss_model, STRICT_LOSS_MASKS=True)
    x, y, lc, ext, price, dirs, var = _bad_batch(np.inf)
    out = m.custom_loss(x, y, _y_pred(price, dirs, var), lc, ext)
    assert not np.isfinite(float(out.hd_val)) and not np.isfinite(float(out.total))


@pytest.mark.parametrize("statistic", ["level_std", "step_std"])
@pytest.mark.parametrize("bad", [None, "nan", "1e30"])
def test_the_expectation_at_initialisation_follows_the_statistic_and_the_mask(make_loss_model, statistic, bad):
    """``losses.expected_init.expected_terms`` recomputes the HD term in NumPy for the preflight (NT-326): it follows
    ``HD_LOCAL_VOL`` and puts a bad window at z = 0, as the graph does."""
    from neural_trade.losses import expected_init as ei

    m = _model(make_loss_model, HD_LOCAL_VOL=statistic)
    x, y, lc, ext, price, dirs, var = _bad_batch(BAD_BARS[bad] if bad else 0.0)
    out = m.custom_loss(x, y, _y_pred(price, dirs, var), lc, ext)
    heads = [h.numpy() for h in _y_pred(price, dirs, var)]
    exp = ei.expected_terms(model=m, cfg=m.config, x_window=x.numpy(), y_scaled=y.numpy(),
                            y_raw=y.numpy() * 261.0 + 3.2, last_close=lc.numpy()[:, 0], extended=ext.numpy(),
                            heads=heads, overflow=None, reg_loss=0.0, pred_scale=261.0, pred_mean=3.2)
    assert exp["hd_val"].value == pytest.approx(float(out.hd_val), abs=1e-5)
    assert "step_std" in ei.DERIVATIONS["hd_val"] and "NT-089" in ei.DERIVATIONS["hd_val"]
