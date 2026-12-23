"""NT-340: the gradient probe takes one backward pass per term over all variables, split by group.

The values must equal what the old probe logged: one ``tape.gradient`` per term per variable group (as at 1f97e4ce).
NT-346: the old probe is computed here, in the same process and on the same tiny cell, instead of being read from a
fixture written on Windows (CI's Linux kernels reduce in another order, so a cross-platform fixture could only be
compared loosely). At every probed step the test runs the real probe, then the old one at the same weights into a
second set of means; the two sets must agree within float32 rounding on every platform.
"""
import numpy as np
import pytest
import tensorflow as tf

#: The old probe sums per group, the new one slices one Jacobian: the same float32 numbers reduced in another order.
#: On Windows the two agreed to about 1e-6 against the fixture (NT-340); a cosine or a share of small value carries the
#: rounding of the 1.0-sized norms it divides (cancellation), hence the absolute floor.
REL, ABS = 1e-5, 1e-6


def _old_per_group_probe(model, means, x_window, y_true, last_close, extended_trends):
    """The gradient probe of 1f97e4ce (before NT-340), writing into ``means`` instead of the model's ``probe_*`` means.

    One persistent tape over the forward pass and the objective; then, per variable group, one ``tape.gradient`` for
    the total and one per term. The terms come from ``_probe_term_values``, the definition both probes share (NT-326
    factored it out of the old probe). The mask counters are saved and restored around the extra ``custom_loss`` call,
    as the old probe did. The NT-385 skip of a non-finite step is not modelled: every step of this cell is finite (the
    test asserts it), and on a finite step the new probe's update is the plain one, bit for bit."""
    from neural_trade.core.horizons import predictive_outputs_type

    groups = model._probe_groups_of()
    mask_snapshot = {k: acc.snapshot() for k, acc in model._mask_counters.items()}
    with tf.GradientTape(persistent=True) as tape:
        y_pred_list = model(x_window, training=False)
        heads = predictive_outputs_type(model.n_horizons)(*y_pred_list)
        y_pred_9 = y_pred_list[:3 * model.n_horizons]
        c = model.custom_loss(x_window, y_true, y_pred_9, last_close, extended_trends,
                              vacuum_overflow=heads.vacuum_overflow)
        terms = model._probe_term_values(c)
    for k, acc in model._mask_counters.items():
        acc.restore(mask_snapshot[k])
    assert bool(tf.math.is_finite(c.total)), "the cell must stay finite: the old probe does not model NT-385's skip"

    abs_values = {k: tf.abs(v) for k, v in terms.items()}
    value_sum = tf.add_n(list(abs_values.values())) + model.eps
    for name in terms:
        means[f'probe_value_share_{name}'].update_state(abs_values[name] / value_sum)

    def _flat_grad(target, vs):
        gs = tape.gradient(target, vs)
        return tf.concat([tf.reshape(g if g is not None else tf.zeros_like(v), [-1]) for g, v in zip(gs, vs)], axis=0)

    names = list(terms)
    for gname, vs in groups.items():
        if not vs:
            continue
        total_flat = _flat_grad(c.total, vs)
        total_norm = tf.norm(total_flat)
        flats = {name: _flat_grad(terms[name], vs) for name in names}
        norms = {name: tf.norm(flats[name]) for name in names}
        norm_sum = tf.add_n(list(norms.values())) + model.eps
        for name in names:
            cos = tf.reduce_sum(flats[name] * total_flat) / (norms[name] * total_norm + model.eps)
            means[f'probe_cos_{name}_{gname}'].update_state(cos)
            means[f'probe_grad_share_{name}_{gname}'].update_state(norms[name] / norm_sum)
        pair_cos = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = flats[names[i]], flats[names[j]]
                pair_cos.append(tf.reduce_sum(a * b) / (norms[names[i]] * norms[names[j]] + model.eps))
        stacked = tf.stack(pair_cos)
        means[f'probe_conflict_mean_{gname}'].update_state(tf.reduce_mean(stacked))
        means[f'probe_conflict_min_{gname}'].update_state(tf.reduce_min(stacked))


def probe_cell_values(monkeypatch):
    """(new, old): the probe_* logs after 2 probed steps of linear_indicators (trunk, head and indicator groups all
    non-empty), fixed seed and batches, probe forwarded with training=False; ``old`` from the old per-group probe run
    at each probed step right after the real one, at the same weights."""
    from neural_trade.core.config import Config
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel, _Accum
    from neural_trade.utils.seeding import seed_everything

    seed_everything(5)
    tf.keras.backend.clear_session()
    cfg = Config(MODEL_NAME="linear_indicators", PROBE_GRADIENTS=True, PROBE_EVERY=1, TRUNK_INPUT_NORM="none", VARIANCE_CONTEXT=False,
                 LAMBDA_CRPS=0.2, LAMBDA_SOFT_ECE=0.2, LAMBDA_T_PERP=0.1, LAMBDA_CASIMIR=0.1,
                 LAMBDA_HD=0.1, LAMBDA_IFE=0.1, LAMBDA_VAC_OVERFLOW=0.1)
    base = Models.build(cfg.MODEL_NAME, cfg)
    m = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg,
                         inputs=base.inputs, outputs=base.outputs)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    old_means = {k: _Accum("mean") for k in m._probe_means}
    real_probe = CustomTrainModel._run_gradient_probe
    probed = []

    def both_probes(self, x_window, y_true, last_close, extended_trends, **kw):   # kw: NT-320's unsigned_labels
        real_probe(self, x_window, y_true, last_close, extended_trends, **kw)
        _old_per_group_probe(self, old_means, x_window, y_true, last_close, extended_trends)
        probed.append(1)

    monkeypatch.setattr(CustomTrainModel, "_run_gradient_probe", both_probes)
    rng = np.random.default_rng(3)
    in_shape = base.input_shape[1:]
    for _ in range(2):
        x = tf.constant(rng.normal(0, 1, size=(16,) + tuple(in_shape)).astype(np.float32))
        y = tf.constant(rng.normal(0, 1, size=(16, 3)).astype(np.float32))
        lc = tf.constant((110_000.0 + rng.normal(0, 500, size=(16, 1))).astype(np.float32))
        ext = tf.constant(rng.normal(0, 200, size=(16, 3)).astype(np.float32))
        m.train_step((x, y, lc, ext))
    assert len(probed) == 2, "the probe must fire on both steps (PROBE_EVERY 1, eager train_step)"
    logs = m.train_epoch_logs()
    new = {k: float(v) for k, v in logs.items() if k.startswith("probe_")}
    old = {k: float(acc.result()) for k, acc in old_means.items()}
    return new, old


def test_probe_values_equal_the_old_per_group_probe_within_float32_rounding(monkeypatch):
    new, old = probe_cell_values(monkeypatch)
    assert set(new) == set(old)
    assert any(k.endswith("_indicator") for k in old) and any(k.endswith("_head") for k in old)
    # not vacuous: every group has real gradients (the stack-outside-the-tape mutation zeroes the new probe's)
    for g in ("trunk", "head", "indicator"):
        assert sum(v for k, v in old.items() if k.startswith("probe_grad_share_") and k.endswith(g)) > 0.5, g
    for k, r in old.items():
        assert new[k] == pytest.approx(r, rel=REL, abs=ABS), k
