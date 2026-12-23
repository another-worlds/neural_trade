"""NT-379: the mask counters count exactly, through the real ``train_step``, in the per-push suite.

``golden_nt312.npz`` has every ``masked_*`` key at 0, so the golden verify cannot see mask counting (qa-deep on NT-355:
a mutant that drops the ``crps_loss`` tally passed it), and the training comparisons that make the counters fire
(``tests/test_step_bookkeeping.py``) are slow-marked. This test trains four steps of a tiny network through
``CustomTrainModel.train_step`` with NaN injected into two loss pieces on chosen steps, and asserts every counter:

- ``crps_gaussian_loss`` NaN: one guard site, ``crps_loss``, once per objective call (the per-horizon values are summed
  first and guarded once);
- ``_logcosh_safe`` NaN: several guard sites, one ``point_huber_raw`` and one ``extended_trend_raw`` per horizon.

Only the counters are asserted, not the epoch means of the masked steps (NT-387 changes those).
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf

#: (crps NaN, logcosh NaN) per step
SCHEDULE = ((False, False), (True, False), (False, True), (True, True))


def test_mask_counters_count_every_guard_site_of_two_injected_terms_exactly(monkeypatch):
    import neural_trade.losses.functions as lf
    from tests.pre_d073 import old_config
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.utils.seeding import seed_everything

    crps_on = tf.Variable(False, trainable=False)
    logcosh_on = tf.Variable(False, trainable=False)
    crps, logcosh = lf.crps_gaussian_loss, lf._logcosh_safe
    nan = float("nan")

    def crps_nan_when_on(model, y_true_scaled, mu_scaled, var_scaled):
        value = crps(model, y_true_scaled, mu_scaled, var_scaled)
        return tf.where(crps_on, tf.fill(tf.shape(value), nan), value)   # tf.where: the gradients stay finite

    def logcosh_nan_when_on(x):
        value = logcosh(x)
        return tf.where(logcosh_on, tf.fill(tf.shape(value), nan), value)

    monkeypatch.setattr(lf, "crps_gaussian_loss", crps_nan_when_on)
    monkeypatch.setattr(lf, "_logcosh_safe", logcosh_nan_when_on)

    seed_everything(11)
    tf.keras.backend.clear_session()
    # a close-only input with one instance of the four close-only indicator families: the guard sites and their counts
    # do not depend on the input width, and the default OHLCV catalogue costs minutes of eager steps on the CPU
    cfg = old_config(MODEL_NAME="linear_indicators", INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, MA_SPANS=[5],
                     RSI_PERIODS=[14], BB_PERIODS=[20], MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}],
                     LAMBDA_CRPS=0.2)
    base = Models.build(cfg.MODEL_NAME, cfg)
    m = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg,
                         inputs=base.inputs, outputs=base.outputs)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    n_h = m.n_horizons
    assert not m.strict_loss_masks   # the masks replace the NaN, so the total and the gradients stay finite

    rng = np.random.default_rng(4)
    in_shape = tuple(base.input_shape[1:])
    for crps_nan, logcosh_nan in SCHEDULE:
        crps_on.assign(crps_nan)
        logcosh_on.assign(logcosh_nan)
        x = tf.constant(rng.normal(0, 1, size=(16,) + in_shape).astype(np.float32))
        y = tf.constant(rng.normal(0, 1, size=(16, n_h)).astype(np.float32))
        lc = tf.constant((110_000.0 + rng.normal(0, 500, size=(16, 1))).astype(np.float32))
        ext = tf.constant(rng.normal(0, 200, size=(16, len(cfg.EXTENDED_TREND_PERIODS))).astype(np.float32))
        out = m.train_step((x, y, lc, ext))
        assert np.isfinite(float(out["loss"])), "a masked term must leave the step's loss finite"

    logs = m.train_epoch_logs()
    masked = {k: v for k, v in logs.items() if k.startswith("masked_")}
    crps_steps = sum(c for c, _ in SCHEDULE)
    logcosh_steps = sum(lc_ for _, lc_ in SCHEDULE)
    expected = {k: 0.0 for k in masked}
    expected.update({
        "masked_crps_loss": float(crps_steps),                    # 2: one site per call
        "masked_point_huber_raw": float(logcosh_steps * n_h),     # 6 at N = 3: one site per horizon
        "masked_extended_trend_raw": float(logcosh_steps * n_h),  # 6 at N = 3
    })
    assert len(masked) > 3 and set(expected) == set(masked), sorted(set(expected) ^ set(masked))
    assert masked == expected, {k: (masked[k], expected[k]) for k in masked if masked[k] != expected[k]}
    assert logs["nonfinite_grad_steps"] == 0.0
