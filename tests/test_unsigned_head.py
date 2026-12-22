"""NT-320 criteria 1, 3 and 4: the unsigned head in the graph, its start at the HAR logistic, its loss term and the
training step.

Pinned here: with the switch off the model has no head layer and its 3N + 1 outputs; with it on, the head adds only its
own named, zero-initialised layers (every other weight is the same, under the same seed, so the auto-numbered names and
the initial draws do not move); the model registry refuses a head that is missing, misnamed or misshaped; after
``fit_unsigned_head`` the head's probabilities equal the baseline's within 1e-5; the loss term is the masked BCE of its
definition (a masked row reaches neither its value nor its gradient) and is added to ``total`` with its weight; the
term is a component of the Losses registry; and a strict-mode training step with the head trains it, logs it and stays
finite. The trained run, the bundle, the Predictor and the scorer: ``tests/test_unsigned_training.py``.
"""
from __future__ import annotations

import numpy as np
import pytest

from neural_trade.core.config import Config
from neural_trade.core.unsigned import UNSIGNED_OUTPUT

EVENTS = ["end_k1", "big20"]
N_H = 3


def _small(**overrides):
    """A small gru_attention that can carry the head: close and volume (the variance context needs a multi-series
    window), one instance of the four close-only indicator families."""
    cfg = Config().override(INPUT_SERIES=["close", "volume"], INDICATOR_FAMILIES={}, MA_SPANS=[5],
                            MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}], RSI_PERIODS=[14], BB_PERIODS=[20],
                            BATCH_SIZE=32, **overrides)
    cfg.validate()
    return cfg


def _build(tf, cfg, seed=0):
    from neural_trade.registries.models import Models
    from neural_trade.utils.seeding import seed_everything

    tf.keras.backend.clear_session()
    seed_everything(seed)
    return Models.build(cfg.MODEL_NAME, cfg)


def _windows(cfg, n=256, seed=0):
    from neural_trade.data.variance_context import append_context

    rng = np.random.default_rng(seed)
    x = np.stack([rng.normal(0.0, 1.0, size=(n, cfg.LOOKBACK)), rng.uniform(0.5, 2.0, size=(n, cfg.LOOKBACK))], -1)
    ctx = rng.normal(0.0, 1.0, size=(n, 7))
    return append_context(x.astype("float32"), ctx), ctx


def _labels(ctx, seed=0, n_events=None):
    """Events driven by the first two context features, so the logistic has something to fit; 7 rows masked."""
    n_events = len(EVENTS) if n_events is None else n_events
    rng = np.random.default_rng(seed + 100)
    z = 1.2 * ctx[:, 0] - 0.8 * ctx[:, 1] - 0.7
    p = 1.0 / (1.0 + np.exp(-z))
    lab = (rng.random((len(ctx), N_H, n_events)) < p[:, None, None]).astype("float32")
    lab[:7] = np.nan
    return lab


# ------------------------------------------------------------------------------------------------ the graph
def test_switch_off_builds_todays_graph_and_the_head_moves_no_other_weight(tf):
    off_cfg, on_cfg = _small(), _small(UNSIGNED_TARGETS=EVENTS)
    off = _build(tf, off_cfg)
    w_off = {w.name: w.numpy() for w in off.weights}
    names_off = [layer.name for layer in off.layers]
    X, _ = _windows(off_cfg, n=16)
    y_off = [t.numpy() for t in off(X, training=False)]
    on = _build(tf, on_cfg)
    w_on = {w.name: w.numpy() for w in on.weights}
    names_on = [layer.name for layer in on.layers]

    assert len(off.outputs) == 3 * N_H + 1 and UNSIGNED_OUTPUT not in off.output_names
    assert not [n for n in names_off if n.startswith("unsigned_")]
    assert sorted(n for n in names_on if not n.startswith("unsigned_")) == sorted(names_off)
    extra = sorted(set(w_on) - set(w_off))
    assert extra == sorted([f"unsigned_h{i}_linear/{k}:0" for i in range(N_H) for k in ("kernel", "bias")]
                           + [f"unsigned_h{i}_deep/kernel:0" for i in range(N_H)])
    assert not set(w_off) - set(w_on)
    for name, value in w_off.items():          # the same seed draws the same initial weights
        np.testing.assert_array_equal(w_on[name], value, err_msg=name)
    for name in extra:
        assert not w_on[name].any(), name       # zero-initialised: they drew no random numbers
    assert len(on.outputs) == 3 * N_H + 2 and on.output_names[-1] == UNSIGNED_OUTPUT
    assert tuple(on.outputs[-1].shape) == (None, N_H, len(EVENTS))
    y_on = [t.numpy() for t in on(X, training=False)]
    for k, (a, b) in enumerate(zip(y_off, y_on[:-1])):
        np.testing.assert_array_equal(a, b, err_msg=f"output {k}")
    assert not y_on[-1].any()                   # every head weight 0: logits 0


def _fake(tf, last=None, n_h=N_H):
    """A tiny model with the 3N + 1 named predictive outputs and, optionally, one more output ``last(x)``."""
    from neural_trade.core.horizons import predictive_output_fields

    inp = tf.keras.Input(shape=(4,))
    outs = [tf.keras.layers.Dense(1, name=f)(inp) for f in predictive_output_fields(n_h)]
    if last is not None:
        outs.append(last(inp))
    return tf.keras.Model(inp, outs)


def test_the_registry_finds_the_head_by_name_and_shape_and_refuses_anything_else(tf):
    from neural_trade.core.exceptions import ComponentValidationError
    from neural_trade.models.registry import ensure_predictive_outputs

    L = tf.keras.layers

    def head(name=UNSIGNED_OUTPUT, n_h=N_H, e=2):
        return lambda x: L.Reshape((n_h, e), name=name)(L.Dense(n_h * e)(x))

    ensure_predictive_outputs(_fake(tf), n_horizons=N_H)
    ensure_predictive_outputs(_fake(tf, head()), n_horizons=N_H, unsigned_events=EVENTS)
    with pytest.raises(ComponentValidationError, match="expected 11 outputs"):
        ensure_predictive_outputs(_fake(tf), n_horizons=N_H, unsigned_events=EVENTS)     # the head is missing
    with pytest.raises(ComponentValidationError, match="expected 10 outputs"):
        ensure_predictive_outputs(_fake(tf, head()), n_horizons=N_H)                      # a head nobody asked for
    with pytest.raises(ComponentValidationError, match="must be named 'unsigned_logits'"):
        ensure_predictive_outputs(_fake(tf, head(name="logits")), n_horizons=N_H, unsigned_events=EVENTS)
    with pytest.raises(ComponentValidationError, match=r"must be \[None, 3, 2\]"):
        ensure_predictive_outputs(_fake(tf, head(e=3)), n_horizons=N_H, unsigned_events=EVENTS)


def test_the_head_starts_at_the_baseline(tf):
    from neural_trade.evaluation.unsigned import sigmoid
    from neural_trade.training.unsigned import context_features, fit_unsigned_head, predict_logits

    cfg = _small(UNSIGNED_TARGETS=EVENTS)
    base = _build(tf, cfg)
    X, ctx = _windows(cfg, n=512, seed=1)
    lab = _labels(ctx, seed=1)
    baseline = fit_unsigned_head(base, cfg, X, lab)
    assert baseline is not None and baseline.fitted.all() and baseline.events == tuple(EVENTS)
    Z = context_features(base, X)
    assert Z.shape == (512, 7) and np.isfinite(Z).all()
    for i in range(N_H):
        kernel, bias = base.get_layer(f"unsigned_h{i}_linear").get_weights()
        np.testing.assert_allclose(kernel, baseline.coef[i], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(bias, baseline.intercept[i], rtol=1e-6, atol=1e-7)
        assert not base.get_layer(f"unsigned_h{i}_deep").get_weights()[0].any()
    head = sigmoid(predict_logits(base, X))
    want = baseline.probabilities(Z)
    assert head.shape == want.shape == (512, N_H, len(EVENTS))
    assert np.max(np.abs(head - want)) < 1e-5
    assert fit_unsigned_head(base, _small(), X, lab) is None      # the switch off: nothing runs


# ------------------------------------------------------------------------------------------------ the loss term
def test_the_output_probe_drops_the_head_and_leaves_the_model_outputs_alone(tf):
    """The monitor's output probe (``build_output_probe``) returns the 3N + 1 predictive outputs (and the Bi-GRU's),
    never the head's logits, and appends to a copy: the model's own output list keeps its length."""
    from neural_trade.training.monitor import build_output_probe

    for events in ([], EVENTS):
        cfg = _small(UNSIGNED_TARGETS=events)
        base = _build(tf, cfg)
        n_out = len(base.outputs)
        probe, gru_index = build_output_probe(base)
        assert len(base.outputs) == n_out == 3 * N_H + 1 + (1 if events else 0), events
        X, _ = _windows(cfg, n=8)
        res = probe(tf.constant(X))
        assert len(res) == 3 * N_H + 1 + (gru_index is not None), events
        assert gru_index in (None, 3 * N_H + 1)


def _reference_term(labels, logits):
    """Per horizon: the mean over the events with a labelled row of the masked mean cross-entropy (plain loops)."""
    B, N, E = labels.shape
    out = []
    for i in range(N):
        per_event = []
        for e in range(E):
            rows = [b for b in range(B) if np.isfinite(labels[b, i, e])]
            if rows:
                ce = [max(z, 0.0) - z * y + np.log1p(np.exp(-abs(z)))
                      for z, y in ((float(logits[b, i, e]), float(labels[b, i, e])) for b in rows)]
                per_event.append(np.mean(ce))
        out.append(np.mean(per_event) if per_event else 0.0)
    return np.array(out)


def test_the_term_is_the_masked_bce_and_a_masked_row_reaches_neither_value_nor_gradient(tf):
    from neural_trade.evaluation.unsigned import sigmoid
    from neural_trade.losses.expected_init import unsigned_bce
    from neural_trade.losses.unsigned import per_horizon_bce

    rng = np.random.default_rng(0)
    labels = (rng.random((64, N_H, 2)) < 0.3).astype("float32")
    labels[:10, 0, 0] = np.nan                  # masked rows
    labels[:, 2, 1] = np.nan                    # an event with no labelled row: left out of h2's mean
    logits = rng.normal(0.0, 2.0, size=(64, N_H, 2)).astype("float32")
    clean = logits.copy()
    logits[:5, 0, 0], logits[5:10, 0, 0] = np.inf, np.nan        # non-finite logits on the masked rows only
    lt = tf.Variable(logits)
    with tf.GradientTape() as tape:
        u = per_horizon_bce(tf.constant(labels), lt)
        total = tf.add_n(u)
    got = np.array([float(x) for x in u])
    np.testing.assert_allclose(got, _reference_term(labels, clean), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got, unsigned_bce(labels, sigmoid(clean)), rtol=1e-5, atol=1e-6)  # the preflight's
    g = tape.gradient(total, lt).numpy()
    assert np.isfinite(g).all() and not g[:10, 0, 0].any() and not g[:, 2, 1].any()
    assert np.abs(g[10:, 0, 0]).min() > 0.0
    none = per_horizon_bce(tf.constant(np.full((8, N_H, 2), np.nan, "float32")), tf.zeros((8, N_H, 2)))
    assert [float(x) for x in none] == [0.0] * N_H                # no labelled row at all: 0, not NaN


def test_the_weighted_term_is_added_to_the_total_and_registered(tf, make_loss_model):
    from neural_trade.core.horizons import loss_components_type
    from neural_trade.losses.unsigned import (per_horizon_bce, unsigned_components_type, unsigned_event_bce,
                                              with_unsigned_term)
    from neural_trade.registries.losses import Losses

    m = make_loss_model()
    m.lambda_unsigned = 0.7
    comps_t = loss_components_type(N_H)
    comps = comps_t(*([tf.constant(0.0)] * len(comps_t._fields)))._replace(total=tf.constant(1.25))
    rng = np.random.default_rng(1)
    labels = tf.constant((rng.random((32, N_H, 2)) < 0.4).astype("float32"))
    logits = tf.constant(rng.normal(size=(32, N_H, 2)).astype("float32"))
    out = with_unsigned_term(m, comps, labels, logits)
    u = [float(x) for x in per_horizon_bce(labels, logits)]
    assert type(out) is unsigned_components_type(N_H)
    assert float(out.total) == pytest.approx(1.25 + 0.7 * sum(u), rel=1e-6)
    assert float(out.unsigned_val) == pytest.approx(0.7 * sum(u), rel=1e-6)
    assert [float(getattr(out, f"unsigned_h{i}")) for i in range(N_H)] == pytest.approx(u, rel=1e-6)
    assert out._fields[:len(comps_t._fields)] == comps_t._fields      # every reader that names a field keeps working
    assert "unsigned_event_bce" in Losses.list_components()
    assert Losses.get("unsigned_event_bce") is unsigned_event_bce
    assert float(unsigned_event_bce(None, labels, logits)) == pytest.approx(sum(u), rel=1e-6)


# ------------------------------------------------------------------------------------------------ the training step
@pytest.mark.stability
def test_a_strict_training_step_with_the_head_trains_it_logs_it_and_stays_finite(tf):
    """Strict mode (masks off): one epoch of real train steps with masked labels gives finite losses and gradients,
    logs the term, and the gradient reaches the head's linear and deep kernels; a batch without labels is refused."""
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.training.optim import build_optimizers
    from neural_trade.training.unsigned import fit_unsigned_head

    cfg = _small(UNSIGNED_TARGETS=EVENTS, STRICT_LOSS_MASKS=True)
    base = _build(tf, cfg)
    X, ctx = _windows(cfg, n=128, seed=2)
    lab = _labels(ctx, seed=2)
    fit_unsigned_head(base, cfg, X, lab)
    opt = build_optimizers(cfg)
    m = CustomTrainModel(base_model=base, pred_scale=1.0, pred_mean=0.0, config=cfg, indicator_optimizer=opt.indicator,
                         inputs=base.inputs, outputs=base.outputs)
    m.compile(optimizer=opt.main)
    assert m._unsigned is not None and m._unsigned.events == tuple(EVENTS) and float(m.lambda_unsigned) == 1.0
    linear0 = [m.get_layer(f"unsigned_h{i}_linear").get_weights()[0].copy() for i in range(N_H)]
    rng = np.random.default_rng(2)
    y = rng.normal(0.0, 1.0, size=(128, N_H)).astype("float32")
    lc = np.full((128, 1), 100_000.0, dtype="float32")
    ext = rng.normal(0.0, 1.0, size=(128, N_H)).astype("float32")
    ds = tf.data.Dataset.from_tensor_slices((X, y, lc, ext, lab)).batch(32)
    hist = m.fit(ds, validation_data=ds, epochs=1, verbose=0).history
    assert np.isfinite(hist["loss"]).all() and float(m.nonfinite_grad_steps.result()) == 0.0
    for key in ("unsigned_loss", "unsigned_h0", "unsigned_h2", "val_unsigned_loss", "masked_unsigned_total"):
        assert key in hist and np.isfinite(hist[key]).all(), key
    assert hist["masked_unsigned_total"] == [0.0]
    assert 0.0 < hist["val_unsigned_loss"][0] < N_H * np.log(2.0)    # below the constant 0.5 forecast's
    for i in range(N_H):
        assert np.abs(m.get_layer(f"unsigned_h{i}_deep").get_weights()[0]).max() > 0.0
        assert not np.array_equal(m.get_layer(f"unsigned_h{i}_linear").get_weights()[0], linear0[i])
    four = tf.data.Dataset.from_tensor_slices((X, y, lc, ext)).batch(32)
    with pytest.raises(ValueError, match="no unsigned labels"):
        m.fit(four, epochs=1, verbose=0)


def _custom(tf, cfg, n=128, seed=2):
    """A compiled ``CustomTrainModel`` of ``cfg`` with its head started at the baseline, and its dataset of 32-window
    batches ``(x, y, last_close, ext, labels)``."""
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.training.optim import build_optimizers
    from neural_trade.training.unsigned import fit_unsigned_head

    base = _build(tf, cfg)
    X, ctx = _windows(cfg, n=n, seed=seed)
    lab = _labels(ctx, seed=seed)
    fit_unsigned_head(base, cfg, X, lab)
    opt = build_optimizers(cfg)
    m = CustomTrainModel(base_model=base, pred_scale=1.0, pred_mean=0.0, config=cfg, indicator_optimizer=opt.indicator,
                         inputs=base.inputs, outputs=base.outputs)
    m.compile(optimizer=opt.main)
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 1.0, size=(n, N_H)).astype("float32")
    lc = np.full((n, 1), 100_000.0, dtype="float32")
    ext = rng.normal(0.0, 1.0, size=(n, N_H)).astype("float32")
    return m, tf.data.Dataset.from_tensor_slices((X, y, lc, ext, lab)).batch(32)


@pytest.mark.slow       # a training of a small real network with the probe on every step; -m stability runs it
@pytest.mark.stability
def test_the_gradient_probe_and_the_monitor_shares_carry_the_term(tf):
    """With PROBE_GRADIENTS the probe splits the objective into its weighted terms, the unsigned head's among them: it
    has a share in every group, a positive one in the head group, and each group's shares sum to 1 with it; the
    monitor's share detectors read it from the same keys."""
    from neural_trade.training.monitor import _grad_shares

    m, ds = _custom(tf, _small(UNSIGNED_TARGETS=EVENTS, PROBE_GRADIENTS=True, PROBE_EVERY=1, TRAIN_METRICS_EVERY=1))
    hist = m.fit(ds, epochs=1, verbose=0).history
    last = {k: v[-1] for k, v in hist.items()}
    for group in ("trunk", "head"):
        shares = {k: v for k, v in last.items() if k.startswith("probe_grad_share_") and k.endswith("_" + group)}
        assert f"probe_grad_share_unsigned_{group}" in shares, sorted(shares)
        assert sum(shares.values()) == pytest.approx(1.0, abs=1e-3), (group, shares)
        assert "unsigned" in _grad_shares(last, {"group": group})
    assert last["probe_grad_share_unsigned_head"] > 0.0
    assert np.isfinite([v for k, v in last.items() if k.startswith("probe_")]).all()


@pytest.mark.stability
def test_outside_strict_mode_a_non_finite_horizon_is_masked_counted_and_reaches_no_weight(tf, monkeypatch):
    """Masks on (STRICT_LOSS_MASKS off): when one horizon's term is non-finite on every step, its guard replaces it by 0
    and counts it (masked_unsigned_h0), the loss stays finite, and that horizon's head layers get no gradient (they keep
    their start) while the other horizons' train."""
    import neural_trade.losses.unsigned as lu

    real = lu.per_horizon_bce

    def nan_on_h0(labels, logits):
        u = real(labels, logits)
        return [u[0] + tf.constant(float("nan"))] + list(u[1:])

    monkeypatch.setattr(lu, "per_horizon_bce", nan_on_h0)
    m, ds = _custom(tf, _small(UNSIGNED_TARGETS=EVENTS, STRICT_LOSS_MASKS=False, TRAIN_METRICS_EVERY=1))
    start = {f"unsigned_h{i}_{part}": [w.copy() for w in m.get_layer(f"unsigned_h{i}_{part}").get_weights()]
             for i in range(N_H) for part in ("linear", "deep")}
    hist = m.fit(ds, validation_data=ds, epochs=1, verbose=0).history
    assert np.isfinite(hist["loss"]).all() and float(m.nonfinite_grad_steps.result()) == 0.0
    assert hist["masked_unsigned_h0"][0] == 4.0 and hist["val_masked_unsigned_h0"][0] == 4.0   # 4 batches, each masked
    assert hist["masked_unsigned_h1"] == [0.0] and hist["masked_unsigned_h2"] == [0.0]
    assert hist["unsigned_h0"] == [0.0] and np.isfinite(hist["contrib_unsigned"]).all()
    for name, weights in start.items():
        now = m.get_layer(name).get_weights()
        same = all(np.array_equal(a, b) for a, b in zip(weights, now))
        assert same == name.startswith("unsigned_h0_"), name
