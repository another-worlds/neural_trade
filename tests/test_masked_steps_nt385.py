"""NT-385: an epoch with a masked step logs finite ``contrib_*`` and ``probe_*`` means.

A masked step is one where a loss-term guard of the objective fired (``losses.functions._finite_or_zero``): the term's
value was not finite, and it entered ``total`` as the guard's fallback, 0. ``LossComponents`` carries ``crps_h*`` and
``soft_ece_h*`` from before their term's guard, and ``reg_loss`` and ``inter_reg`` have no guard of their own. Before
NT-385 the logged ``contrib_*`` and the gradient probe read those fields as they are, so one masked step made the
epoch's ``contrib_crps`` (or ``contrib_soft_ece``) and every ``probe_value_share_*`` NaN. A probed step with a
non-finite gradient did the same to every probe gradient statistic.

The definition pinned here (``CustomTrainModel._as_entered_total`` and ``_probe_update``):

- ``contrib_*`` is the batch-weighted mean, over every step, of each addend as it entered ``total``: a masked term
  counts 0 on its masked steps. This is not the mean over the unmasked steps. That mean would not sum to ``loss`` (the
  masked step's ``loss`` has the term at 0), and it would show a term masked on all but one step at its full size.
- The probe differentiates the terms as they entered ``total``, so a masked term is 0 there with no gradient. A probed
  step counts for a family of keys (the value shares, or one variable group's gradient statistics) when all of the
  family's statistics are finite and the sum its shares divide by is above 0. A step with a non-finite gradient (the
  training step's guard zeroed its update) therefore counts for the value shares and not for the gradient statistics.

The monitor's value-share detectors are tested in ``tests/test_training_monitor.py``.
"""
from __future__ import annotations

import contextlib
import math

import numpy as np
import pytest
import tensorflow as tf

from neural_trade.metrics.tf_direction import CONTRIB_KEYS

#: Batch sizes of the three steps: not equal, and not powers of two, so the batch weighting of the means is on the path.
SIZES = (48, 30, 40)
MASKED = 1                                   # the masked step
#: (the injected loss function, its contrib_* key, its guard): the two terms whose LossComponents fields are read
#: before the guard
INJECTED = [("crps_gaussian_loss", "contrib_crps", "crps_loss"),
            ("soft_ece_loss", "contrib_soft_ece", "soft_ece_loss")]


def _config(**kw):
    from neural_trade.core.config import Config
    return Config(LAMBDA_CRPS=0.3, LAMBDA_SOFT_ECE=0.2, LAMBDA_T_PERP=0.1, LAMBDA_CASIMIR=0.1, LAMBDA_HD=0.1,
                  LAMBDA_IFE=0.1, LAMBDA_VAC_OVERFLOW=0.1, LAMBDA_VAC=0.1, **kw)


def _batch(rng, b, nan_target=False):
    x = rng.normal(0.0, 1.0, size=(b, 60)).astype(np.float32)
    y = rng.normal(0.0, 1.0, size=(b, 3)).astype(np.float32)        # scaled deltas
    if nan_target:
        y[0, 1] = np.nan                                             # one sample of h1
    lc = (110_000.0 + rng.normal(0.0, 550.0, size=(b, 1))).astype(np.float32)
    ext = rng.normal(0.0, 200.0, size=(b, 3)).astype(np.float32)    # raw dollar deltas
    return tuple(tf.constant(a) for a in (x, y, lc, ext))


def _nan_switch(monkeypatch, fn):
    """Patch ``losses.functions.<fn>`` to return NaN while ``switch["on"]`` (the steps here run eagerly, so the switch
    is read at every call). The NaN replaces the value, so no gradient flows through it: a mask on the value alone."""
    import neural_trade.losses.functions as lf
    real = getattr(lf, fn)
    switch = {"on": False}

    def patched(*a, **k):
        value = real(*a, **k)
        return tf.fill(tf.shape(value), float("nan")) if switch["on"] else value

    monkeypatch.setattr(lf, fn, patched)
    return switch


@contextlib.contextmanager
def _uncounted(m):
    """The reference's own objective call must not count a mask again."""
    snap = {k: acc.snapshot() for k, acc in m._mask_counters.items()}
    try:
        yield
    finally:
        for k, acc in m._mask_counters.items():
            acc.restore(snap[k])


def _addends_by_hand(m, c):
    """The 18 addends of ``total`` in ``losses.functions.custom_loss``, from the LossComponents ``c`` and the model's
    weights, in float64. Written out here, not taken from the code under test."""
    def hsum(prefix):
        return sum(float(getattr(c, f"{prefix}h{i}")) for i in range(3))

    def lam(name):
        return float(getattr(m, name))

    return {
        "contrib_point": hsum("point_"),
        "contrib_trend": lam("lambda_trend_outer") * hsum("extended_"),
        "contrib_dir": lam("lambda_dir_outer") * lam("lambda_dir") * hsum("dir_"),
        "contrib_dir_align": lam("lambda_dir_align_outer") * float(c.dir_align_val),
        "contrib_reg": 0.0 * float(c.reg_loss),
        "contrib_inter_reg": 0.1 * float(c.inter_reg),
        "contrib_vol": 0.1 * float(c.vol_loss),
        "contrib_coherence": lam("lambda_coherence_outer") * float(c.coherence_penalty_val),
        "contrib_nll": lam("lambda_nll_outer") * lam("lambda_var") * hsum("nll_"),
        "contrib_crps": lam("lambda_crps") * hsum("crps_"),
        "contrib_soft_ece": lam("lambda_soft_ece") * hsum("soft_ece_"),
        "contrib_t_perp": float(c.t_perp_total),
        "contrib_casimir": float(c.casimir_val),
        "contrib_vac": float(c.vac_val),
        "contrib_hd": float(c.hd_val),
        "contrib_ife": float(c.ife_val),
        "contrib_vac_overflow": float(c.vac_overflow_val),
        "contrib_pnl": float(c.pnl_val),
    }


def _reference(m, x, y, lc, ext, *, training, vacuum_overflow):
    """The step's addends by hand, from a forward pass at the model's current weights (the masks it fires are not
    counted)."""
    with _uncounted(m):
        pred = m(x, training=training)
        c = m.custom_loss(x, y, pred[:9], lc, ext, vacuum_overflow=pred[9] if vacuum_overflow else None)
    return _addends_by_hand(m, c)


def _probe_state(m):
    """{probe key: (its weighted sum, its weight)}: the two numbers behind each probe_* mean."""
    return {k: (float(a._value.numpy()), float(a._count.numpy())) for k, a in m._probe_means.items()}


def _increments(before, after):
    return {k: (after[k][0] - before[k][0], after[k][1] - before[k][1]) for k in after}


def _finite_logs(logs, prefixes):
    bad = {k: v for k, v in logs.items() if k.startswith(prefixes) and not math.isfinite(float(v))}
    assert not bad, f"non-finite epoch means: {bad}"


# ------------------------------------------------------------------------------------------------ contrib_*
@pytest.mark.parametrize("side", ["val", "train"])
@pytest.mark.parametrize("fn, key, mask", INJECTED, ids=[i[2] for i in INJECTED])
def test_one_masked_step_logs_each_contrib_as_the_mean_of_what_entered_the_total(make_loss_model, monkeypatch, side,
                                                                                fn, key, mask):
    """Criterion 1: three steps, the middle one masked for one term. Every ``contrib_*`` epoch mean is finite and
    equals the batch-weighted mean of the addends as they entered ``total`` (the masked term at 0 on its masked step),
    computed here by hand; they sum to ``loss``; and the masked term's mean is not its mean over the unmasked steps."""
    m = make_loss_model(config=_config())
    if side == "train":
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    switch = _nan_switch(monkeypatch, fn)
    rng = np.random.default_rng(31)
    entered, raw_masked = [], None
    for s, b in enumerate(SIZES):
        x, y, lc, ext = _batch(rng, b)
        switch["on"] = s == MASKED
        # before the step: train_step takes its loss at the weights before its update
        add = _reference(m, x, y, lc, ext, training=side == "train", vacuum_overflow=side == "train")
        assert math.isfinite(add[key]) == (s != MASKED), (s, add[key])    # the injection masks that step only
        assert all(math.isfinite(v) for k, v in add.items() if k != key), add
        if s == MASKED:
            raw_masked = add[key]
            add = dict(add, **{key: 0.0})                                  # entered total as the guard's fallback
        entered.append((b, add))
        if side == "val":
            logs = m.test_step((x, y, lc, ext))
        else:
            m.train_step((x, y, lc, ext))
    if side == "train":
        logs = m.train_epoch_logs()
    logs = {k: float(v) for k, v in logs.items()}

    assert not math.isfinite(raw_masked)
    weight = sum(b for b, _ in entered)
    want = {k: sum(b * a[k] for b, a in entered) / weight for k in CONTRIB_KEYS}
    _finite_logs(logs, ("contrib_",))
    for k in CONTRIB_KEYS:
        assert logs[k] == pytest.approx(want[k], rel=1e-6, abs=1e-6), (k, logs[k], want[k])
    assert sum(logs[k] for k in CONTRIB_KEYS) == pytest.approx(logs["loss"], rel=1e-5)
    assert {k: v for k, v in logs.items() if k.startswith("masked_") and v > 0} == {f"masked_{mask}": 1.0}
    unmasked = [(b, a) for s, (b, a) in enumerate(entered) if s != MASKED]
    unmasked_mean = sum(b * a[key] for b, a in unmasked) / sum(b for b, _ in unmasked)
    assert logs[key] != pytest.approx(unmasked_mean, rel=1e-3)


def test_a_total_the_guard_replaced_enters_as_zero_for_every_term(make_loss_model):
    """``_as_entered_total`` on one step's addends, against what ``custom_loss`` does: a non-finite addend with a
    guard of its own enters as 0 and the others stay; a non-finite ``reg`` or ``inter_reg`` (no guard of their own)
    makes the sum non-finite, and ``total``'s guard replaces it, so every addend enters as 0; strict mode masks
    nothing; a finite step passes bit for bit."""
    from neural_trade.training.custom_model import _CONTRIB_NO_OWN_GUARD

    m = make_loss_model(config=_config())
    rng = np.random.default_rng(5)
    base = rng.normal(0.0, 2.0, size=len(CONTRIB_KEYS)).astype(np.float32)
    i_crps, i_reg = CONTRIB_KEYS.index("contrib_crps"), CONTRIB_KEYS.index("contrib_inter_reg")
    assert [k for k, u in zip(CONTRIB_KEYS, _CONTRIB_NO_OWN_GUARD) if u] == ["contrib_reg", "contrib_inter_reg"]

    def entered(values, model=m):
        return model._as_entered_total(tf.constant(values), _CONTRIB_NO_OWN_GUARD).numpy()

    assert entered(base).tobytes() == base.tobytes()                       # nothing masked: the identity
    masked = base.copy()
    masked[i_crps] = np.nan
    want = base.copy()
    want[i_crps] = 0.0
    assert entered(masked).tobytes() == want.tobytes()                     # the term's own guard
    for bad in (np.nan, np.inf):
        whole = base.copy()
        whole[i_reg] = bad
        assert not entered(whole).any()                                    # total's guard: every addend 0
    overflow = np.full(len(CONTRIB_KEYS), 3.0e38, dtype=np.float32)
    assert not entered(overflow).any()                                     # a finite sum that overflows: total's guard
    strict = make_loss_model(config=_config(STRICT_LOSS_MASKS=True))
    got = entered(masked, strict)
    assert np.isnan(got[i_crps]) and np.array_equal(np.delete(got, i_crps), np.delete(masked, i_crps))


# ------------------------------------------------------------------------------------------------ probe_*
def test_a_probed_step_counts_for_a_family_only_with_finite_statistics_and_a_scale_above_zero(make_loss_model):
    """``_probe_update`` on its own: a family's step is added with weight 1 (the plain update, bit for bit), or not at
    all when a statistic is not finite or the sum its shares divide by is 0 (a total the guard replaced: every term 0)."""
    from neural_trade.training.custom_model import _Accum

    m = make_loss_model(config=_config(PROBE_GRADIENTS=True))
    keys = ("probe_value_share_point", "probe_value_share_dir")
    third = np.float32(1.0) / np.float32(3.0)
    steps = [((third, 1 - third), 0.7, True), ((0.25, np.nan), 0.7, False), ((0.0, 0.0), 0.0, False),
             ((0.0, 0.0), -0.0, False), ((0.5, 0.5), np.nan, False), ((2 * third, third), 1e-30, True)]
    plain = {k: _Accum("mean") for k in keys}
    for (a, b), scale, counts in steps:
        before = _probe_state(m)
        m._probe_update({keys[0]: tf.constant(a, tf.float32), keys[1]: tf.constant(b, tf.float32)},
                        tf.constant(scale, tf.float32))
        inc = _increments(before, _probe_state(m))
        assert inc[keys[0]][1] == inc[keys[1]][1] == (1.0 if counts else 0.0), ((a, b), scale)
        if counts:
            for k, x in zip(keys, (a, b)):
                plain[k].update_state(tf.constant(x, tf.float32))
    for k in keys:
        assert m._probe_means[k].result().numpy().tobytes() == plain[k].result().numpy().tobytes(), k


def test_a_probed_step_with_a_masked_term_counts_it_as_zero(make_loss_model, monkeypatch):
    """Criterion 1 for the probe, a mask on a value with finite gradients: every ``probe_*`` epoch mean is finite. The
    masked step counts for the value shares and for the gradient statistics, with the masked term at 0 in both. Its
    value shares equal the shares of the addends as they entered ``total`` (by hand, at the weights the probe read),
    and the shares sum to 1 per step and per epoch."""
    m = make_loss_model(config=_config(PROBE_GRADIENTS=True, PROBE_EVERY=1))
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    switch = _nan_switch(monkeypatch, "crps_gaussian_loss")
    rng = np.random.default_rng(41)
    terms = list(m._probe_terms)
    for s, b in enumerate(SIZES):
        x, y, lc, ext = _batch(rng, b)
        switch["on"] = s == MASKED
        before = _probe_state(m)
        m.train_step((x, y, lc, ext))
        inc = _increments(before, _probe_state(m))
        shares = [inc[f"probe_value_share_{t}"][0] for t in terms]
        grad_shares = [inc[f"probe_grad_share_{t}_trunk"][0] for t in terms]
        assert sum(shares) == pytest.approx(1.0, abs=1e-5) and sum(grad_shares) == pytest.approx(1.0, abs=1e-5), s
        counted = {k: n for k, (_, n) in inc.items() if k.endswith("_trunk") or k.startswith("probe_value_share_")}
        assert set(counted.values()) == {1.0}, (s, counted)                # every step counts, the masked one too
        if s != MASKED:
            continue
        # the probe forwards after the step's update, with training=False and the train-side objective
        add = _reference(m, x, y, lc, ext, training=False, vacuum_overflow=True)
        assert not math.isfinite(add["contrib_crps"])
        v = {t: abs(add["contrib_" + t]) for t in terms}
        v["crps"] = 0.0                                                    # entered total as 0
        want = {t: v[t] / (sum(v.values()) + 1e-8) for t in terms}
        for t in terms:
            assert inc[f"probe_value_share_{t}"][0] == pytest.approx(want[t], rel=1e-5, abs=1e-9), t
        assert inc["probe_value_share_crps"][0] == 0.0
        assert inc["probe_grad_share_crps_trunk"][0] == 0.0 and inc["probe_cos_crps_trunk"][0] == 0.0
    logs = m.train_epoch_logs()
    _finite_logs(logs, ("probe_", "contrib_"))
    assert float(logs["masked_crps_loss"]) == 1.0
    assert sum(logs[f"probe_value_share_{t}"] for t in terms) == pytest.approx(1.0, abs=1e-5)
    assert sum(logs[f"probe_grad_share_{t}_trunk"] for t in terms) == pytest.approx(1.0, abs=1e-5)


def test_a_probed_step_with_a_non_finite_gradient_counts_for_the_value_shares_only(make_loss_model):
    """Criterion 1 for the probe, a real non-finite value: a NaN in one target masks several terms (CRPS among them)
    and makes the step's gradient non-finite, so the training step zeroes its update. The probe counts that step for
    the value shares (the addends as they entered ``total`` are finite) and not for the gradient statistics: those
    epoch means are the means over the other probed steps. Every ``probe_*`` and ``contrib_*`` mean is finite."""
    m = make_loss_model(config=_config(PROBE_GRADIENTS=True, PROBE_EVERY=1))
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    rng = np.random.default_rng(43)
    terms = list(m._probe_terms)
    incs = []
    for s, b in enumerate(SIZES):
        x, y, lc, ext = _batch(rng, b, nan_target=s == MASKED)
        before = _probe_state(m)
        nonfinite_before = float(m.nonfinite_grad_steps.result())
        m.train_step((x, y, lc, ext))
        assert float(m.nonfinite_grad_steps.result()) - nonfinite_before == (1.0 if s == MASKED else 0.0), s
        incs.append(_increments(before, _probe_state(m)))
    masked = incs[MASKED]
    assert {masked[f"probe_value_share_{t}"][1] for t in terms} == {1.0}
    assert masked["probe_value_share_crps"][0] == 0.0
    assert sum(masked[f"probe_value_share_{t}"][0] for t in terms) == pytest.approx(1.0, abs=1e-5)
    trunk = [k for k in masked if k.endswith("_trunk")]
    assert trunk and all(masked[k] == (0.0, 0.0) for k in trunk), {k: masked[k] for k in trunk if masked[k] != (0, 0)}
    logs = m.train_epoch_logs()
    _finite_logs(logs, ("probe_", "contrib_"))
    assert float(logs["masked_crps_loss"]) >= 1.0
    for k in trunk:
        others = [incs[s][k] for s in range(len(SIZES)) if s != MASKED]
        assert logs[k] == pytest.approx(sum(v for v, _ in others) / sum(n for _, n in others), rel=1e-6, abs=1e-7), k
    assert sum(logs[f"probe_grad_share_{t}_trunk"] for t in terms) == pytest.approx(1.0, abs=1e-5)
    assert sum(logs[f"probe_value_share_{t}"] for t in terms) == pytest.approx(1.0, abs=1e-5)
    assert sum(logs[k] for k in CONTRIB_KEYS) == pytest.approx(logs["loss"], rel=1e-5)


# ------------------------------------------------------------------------------------------------ no mask: unchanged
@pytest.mark.slow       # two trainings of a small real network with the probe on; -m stability runs it
@pytest.mark.stability
def test_without_a_masked_step_contrib_and_probe_log_what_they_logged_before_bit_for_bit():
    """Criterion 2 where the golden run cannot look: the golden run trains with the probe off. A small gru_attention
    (all three probe groups non-empty) trains through ``fit`` (graph mode) with the probe on every second step and no
    masked step, once with NT-385's bookkeeping and once with the bookkeeping before it (``_PreNT385``: the addends as
    ``LossComponents`` gives them, every probed step averaged with weight 1; its ops are the base's). Every logged key,
    every weight and every optimizer slot must be identical bit for bit. Grappler's arithmetic rewrite is off, as for
    every multi-series config (two builds of the same code differ by an ULP with it on: tests/test_step_bookkeeping.py)."""
    from tests.test_step_bookkeeping import (N_TRAIN, N_VAL, _arithmetic_rewrite, _assert_identical, _small_config,
                                             _synthetic_data, _train)
    from neural_trade.training.custom_model import CustomTrainModel

    class _PreNT385(CustomTrainModel):
        def _as_entered_total(self, addends, no_own_guard):
            return addends

        def _probe_update(self, stats, scale):
            for key, x in stats.items():
                self._probe_means[key].update_state(x)

    def config():
        return _small_config(PROBE_GRADIENTS=True, PROBE_EVERY=2)

    before = _arithmetic_rewrite(False)
    try:
        cfg = config()
        train, val = _synthetic_data(cfg, N_TRAIN, seed=1), _synthetic_data(cfg, N_VAL, seed=2)
        old = _train(config(), _PreNT385, train, val, 250.0, 0.0)
        new = _train(config(), CustomTrainModel, train, val, 250.0, 0.0)
    finally:
        tf.config.optimizer.set_experimental_options({"arithmetic_optimization": before})
    _assert_identical(old, new)
    hist = new[1]
    assert not any(v > 0 for k, vs in hist.items() if "masked_" in k for v in vs)      # no step was masked
    for group in ("trunk", "head", "indicator"):                                      # every group was probed
        keys = [k for k in hist if k.startswith("probe_grad_share_") and k.endswith(f"_{group}")]
        assert len(keys) == 17, (group, keys)
        for e in range(len(hist["loss"])):
            assert sum(hist[k][e] for k in keys) == pytest.approx(1.0, abs=1e-4), (group, e)
