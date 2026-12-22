"""NT-387: an epoch with a masked step logs finite ``crps_*`` and ``soft_ece_*`` step means.

``losses.functions.custom_loss`` guards the CRPS and the soft-ECE term as a whole: the guard tests ``lambda * (the sum
over the horizons)``, and when that is not finite the term enters ``total`` as 0 and ``masked_crps_loss``
(``masked_soft_ece_loss``) counts the step. ``LossComponents`` carries the per-horizon values from before that guard.
Before NT-387 ``CustomTrainModel._update_diagnostics`` logged them as they are, so one masked step made the epoch's
``crps_h*`` and ``crps_loss`` (or ``soft_ece_h*`` and ``soft_ece_loss``) NaN, while ``point_h*``, ``dir_loss_h*`` and
``nll_h*`` read the values their own per-horizon guards had left.

The definition pinned here (``CustomTrainModel._as_guarded``) is NT-385's rule for ``contrib_*`` applied to these step
means: each is the batch-weighted mean, over the steps it is logged on, of the term's value as the objective used it.

- On a step where the term's guard fired, the term entered ``total`` as 0, so ``<term>_loss`` and every ``<term>_h*``
  count 0 there. On every other step they are what they were, bit for bit.
- So ``lambda * <term>_loss`` stays the term's addend of ``total`` (``contrib_<term>``, over the same steps), and the
  means are not the means over the unmasked steps, which would show a term masked on all but one step at full size.
- The masked step stays loud through ``masked_<term>``, which counts it on every step whatever ``TRAIN_METRICS_EVERY``
  is (the screen's ``max_masked_steps`` rule reads it, NT-390).
- Strict mode masks nothing: the NaN reaches these means as before.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import tensorflow as tf

from tests.test_masked_steps_nt385 import MASKED, SIZES, _batch, _config, _finite_logs, _uncounted

#: (the injected loss function, its diagnostics' prefix, its guard): the two terms whose LossComponents fields are
#: read before the guard
INJECTED = [("crps_gaussian_loss", "crps", "crps_loss"), ("soft_ece_loss", "soft_ece", "soft_ece_loss")]
TERMS = ("crps", "soft_ece")
WEIGHT = {"crps": "lambda_crps", "soft_ece": "lambda_soft_ece"}
HORIZONS = ("h0", "h1", "h2")


def _keys(term):
    """One term's step-mean keys: its sum over the horizons, then each horizon."""
    return [f"{term}_loss"] + [f"{term}_{h}" for h in HORIZONS]


def _plant_nan(monkeypatch, fn, batch_size=SIZES[MASKED]):
    """Patch ``losses.functions.<fn>`` to return NaN on a batch of ``batch_size`` samples and its value otherwise. The
    condition is a graph op, so it holds in ``fit`` as in an eager step. The NaN replaces the value, so no gradient
    flows through it: a mask on the value alone, with a finite gradient."""
    import neural_trade.losses.functions as lf
    real = getattr(lf, fn)

    def planted(model, first, *a, **k):
        value = real(model, first, *a, **k)
        hit = tf.equal(tf.shape(first)[0], batch_size)
        return tf.where(hit, tf.fill(tf.shape(value), float("nan")), value)

    monkeypatch.setattr(lf, fn, planted)


def _terms_by_hand(m, x, y, lc, ext, *, training, vacuum_overflow):
    """The step's per-horizon CRPS and soft-ECE values as ``LossComponents`` gives them (before the term's guard), from
    a forward pass at the model's current weights (the masks it fires are not counted)."""
    with _uncounted(m):
        pred = m(x, training=training)
        c = m.custom_loss(x, y, pred[:9], lc, ext, vacuum_overflow=pred[9] if vacuum_overflow else None)
    return {f"{t}_{h}": float(getattr(c, f"{t}_{h}")) for t in TERMS for h in HORIZONS}


def _as_logged(values, masked_term):
    """One step's values as this item defines the step means: the masked term's horizons at 0 (the term entered
    ``total`` as 0), and each term's sum over the horizons. Written out here, not taken from the code under test."""
    out = dict(values)
    if masked_term is not None:
        out.update({f"{masked_term}_{h}": 0.0 for h in HORIZONS})
    for t in TERMS:
        out[f"{t}_loss"] = sum(out[f"{t}_{h}"] for h in HORIZONS)
    return out


def _weighted_mean(steps, key):
    return sum(b * v[key] for b, v in steps) / sum(b for b, _ in steps)


def _dataset(rng):
    """The three batches of ``SIZES`` as a dataset of known length (``fit`` reads the train logs at its last batch)."""
    parts = [tf.data.Dataset.from_tensors(_batch(rng, b)) for b in SIZES]
    ds = parts[0]
    for part in parts[1:]:
        ds = ds.concatenate(part)
    return ds


# ------------------------------------------------------------------------------------------------ eager steps
@pytest.mark.parametrize("side", ["val", "train"])
@pytest.mark.parametrize("fn, term, guard", INJECTED, ids=[i[2] for i in INJECTED])
def test_one_masked_step_logs_finite_means_with_the_term_at_zero_on_that_step(make_loss_model, monkeypatch, side, fn,
                                                                              term, guard):
    """Criterion 1: three steps, each one logged (validation, or training at ``TRAIN_METRICS_EVERY: 1``), the middle
    one masked for one term. Every ``crps_*`` and ``soft_ece_*`` epoch mean is finite and equals the batch-weighted mean
    with the masked term at 0 on its masked step, computed here by hand; ``lambda * <term>_loss`` equals
    ``contrib_<term>`` for both terms; only the term's guard counted, once; and the masked term's means are not its
    means over the unmasked steps."""
    m = make_loss_model(config=_config(TRAIN_METRICS_EVERY=1))
    if side == "train":
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    _plant_nan(monkeypatch, fn)
    rng = np.random.default_rng(37)
    steps = []
    for s, b in enumerate(SIZES):
        x, y, lc, ext = _batch(rng, b)
        # before the step: train_step takes its loss at the weights before its update
        raw = _terms_by_hand(m, x, y, lc, ext, training=side == "train", vacuum_overflow=side == "train")
        want_finite = {k: s != MASKED or not k.startswith(f"{term}_") for k in raw}
        assert {k: math.isfinite(v) for k, v in raw.items()} == want_finite, (s, raw)  # that step, that term only
        steps.append((b, _as_logged(raw, term if s == MASKED else None)))
        if side == "val":
            logs = m.test_step((x, y, lc, ext))
        else:
            m.train_step((x, y, lc, ext))
    if side == "train":
        logs = m.train_epoch_logs()
    logs = {k: float(v) for k, v in logs.items()}

    _finite_logs(logs, ("crps_", "soft_ece_"))
    for k in _keys("crps") + _keys("soft_ece"):
        assert logs[k] == pytest.approx(_weighted_mean(steps, k), rel=1e-6, abs=1e-7), (k, logs[k])
    for t in TERMS:
        lam = float(getattr(m, WEIGHT[t]).numpy())
        assert lam * logs[f"{t}_loss"] == pytest.approx(logs[f"contrib_{t}"], rel=1e-5), t
    assert {k: v for k, v in logs.items() if k.startswith("masked_") and v > 0} == {f"masked_{guard}": 1.0}
    unmasked = [step for s, step in enumerate(steps) if s != MASKED]
    for k in _keys(term):
        assert logs[k] != pytest.approx(_weighted_mean(unmasked, k), rel=1e-3), k


@pytest.mark.parametrize("masked_step", [1, 2], ids=["not-logged", "logged"])
def test_at_train_metrics_every_2_a_masked_step_counts_zero_where_it_is_logged(make_loss_model, monkeypatch,
                                                                              masked_step):
    """Training at ``TRAIN_METRICS_EVERY: 2``: steps 0 and 2 are logged (``optimizer.iterations - 1`` even), step 1 is
    not. A masked CRPS step that is logged counts 0 in the CRPS means; one that is not leaves them the means over the
    logged steps. Either way the means are finite and ``masked_crps_loss`` counts the step once: the counter, not a step
    mean, reports a masked step whatever the cadence."""
    m = make_loss_model(config=_config(TRAIN_METRICS_EVERY=2))
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    _plant_nan(monkeypatch, "crps_gaussian_loss", batch_size=SIZES[masked_step])
    rng = np.random.default_rng(53)
    logged = []
    for s, b in enumerate(SIZES):
        x, y, lc, ext = _batch(rng, b)
        raw = _terms_by_hand(m, x, y, lc, ext, training=True, vacuum_overflow=True)
        assert math.isfinite(raw["crps_h0"]) == (s != masked_step), (s, raw)
        if s % 2 == 0:
            logged.append((b, _as_logged(raw, "crps" if s == masked_step else None)))
        m.train_step((x, y, lc, ext))
    logs = {k: float(v) for k, v in m.train_epoch_logs().items()}
    _finite_logs(logs, ("crps_", "soft_ece_"))
    for k in _keys("crps") + _keys("soft_ece"):
        assert logs[k] == pytest.approx(_weighted_mean(logged, k), rel=1e-6, abs=1e-7), (k, logs[k])
    assert logs["masked_crps_loss"] == 1.0


def test_strict_mode_keeps_the_nan_in_the_means(make_loss_model, monkeypatch):
    """Strict mode (``STRICT_LOSS_MASKS``) masks nothing, so the masked step's NaN reaches ``loss``, ``crps_loss`` and
    every ``crps_h*`` as before NT-387. The guard counts the step, and the soft-ECE means stay finite."""
    m = make_loss_model(config=_config(STRICT_LOSS_MASKS=True))
    _plant_nan(monkeypatch, "crps_gaussian_loss")
    rng = np.random.default_rng(59)
    for b in SIZES:
        logs = m.test_step(_batch(rng, b))
    logs = {k: float(v) for k, v in logs.items()}
    assert all(math.isnan(logs[k]) for k in _keys("crps") + ["loss"]), {k: logs[k] for k in _keys("crps") + ["loss"]}
    _finite_logs(logs, ("soft_ece_",))
    assert logs["masked_crps_loss"] == 1.0


# ------------------------------------------------------------------------------------------------ the rule itself
def test_as_guarded_zeroes_a_term_where_its_guard_fired_and_is_the_identity_elsewhere(make_loss_model):
    """``_as_guarded`` on one step's values, against the guard in ``custom_loss``, which tests ``lambda * (the sum over
    the horizons)``:

    - finite values pass bit for bit, in the same key order, a weight of 0 included;
    - a NaN or an infinity in one horizon zeroes that term's sum and every horizon; the other term stays;
    - a finite sum whose weighted value overflows is zeroed too (the guard sees an infinity);
    - a NaN term with weight 0 is zeroed (``0 * NaN`` is NaN: its guard fires and counts);
    - ``nll_*`` is never touched: the objective guards it per horizon before ``LossComponents``;
    - strict mode returns everything unchanged."""
    m = make_loss_model(config=_config())                     # lambda_crps 0.3, lambda_soft_ece 0.2
    strict = make_loss_model(config=_config(STRICT_LOSS_MASKS=True))
    rng = np.random.default_rng(71)
    base = {}
    for t in ("nll", "crps", "soft_ece"):
        hs = [np.float32(v) for v in rng.uniform(0.05, 2.0, size=3)]
        base[f"{t}_loss"] = np.float32(np.float32(hs[0] + hs[1]) + hs[2])
        base.update({f"{t}_{h}": v for h, v in zip(HORIZONS, hs)})

    def guarded(values, model=m):
        scalars = {k: tf.constant(v, tf.float32) for k, v in values.items()}
        out = model._as_guarded(scalars)
        assert list(out) == list(scalars)
        return {k: np.float32(v.numpy()) for k, v in out.items()}

    def same(a, b, keys):
        return all(a[k].tobytes() == b[k].tobytes() for k in keys)

    every = list(base)
    assert same(guarded(base), base, every)                                    # nothing masked: the identity

    def with_bad(term, h, bad):
        values = dict(base, **{f"{term}_{h}": np.float32(bad)})
        hs = [values[f"{term}_{k}"] for k in HORIZONS]
        values[f"{term}_loss"] = np.float32(np.float32(hs[0] + hs[1]) + hs[2])
        return values

    for term, other in (("crps", "soft_ece"), ("soft_ece", "crps")):
        for bad in (np.nan, np.inf, -np.inf):
            values = with_bad(term, "h1", bad)
            got = guarded(values)
            assert all(got[k] == 0.0 for k in _keys(term)), (term, bad, got)
            assert same(got, values, _keys(other) + _keys("nll")), (term, bad)
            assert same(guarded(values, strict), values, every), (term, bad)  # strict: NaN and inf stay

    big = dict(base, **{f"crps_{h}": np.float32(1e38) for h in HORIZONS})
    big["crps_loss"] = np.float32(3e38)
    assert same(guarded(big), big, every)                                      # 0.3 * 3e38 is finite: kept
    m.lambda_crps = 10.0
    got = guarded(big)                                                         # 10 * 3e38 overflows: the guard fires
    assert all(got[k] == 0.0 for k in _keys("crps")) and same(got, big, _keys("soft_ece") + _keys("nll"))
    m.lambda_crps = 0.3

    m.lambda_soft_ece = 0.0
    assert same(guarded(base), base, every)                                    # weight 0, finite: kept
    got = guarded(with_bad("soft_ece", "h2", np.nan))
    assert all(got[k] == 0.0 for k in _keys("soft_ece"))                       # weight 0, NaN: the guard fires
    m.lambda_soft_ece = 0.2

    nll_nan = dict(base, nll_h1=np.float32(np.nan))
    got = guarded(nll_nan)
    assert math.isnan(got["nll_h1"]) and same(got, nll_nan, [k for k in every if k != "nll_h1"])


def test_as_guarded_zeroes_exactly_on_the_steps_the_objective_guard_counts(make_loss_model, monkeypatch):
    """The rule against the objective itself: for a step with the CRPS term masked and one without, ``_as_guarded``
    applied to the step's ``LossComponents`` zeroes the CRPS values exactly when ``custom_loss``'s guard counted the
    step, and leaves them bit for bit otherwise."""
    m = make_loss_model(config=_config())
    _plant_nan(monkeypatch, "crps_gaussian_loss")
    rng = np.random.default_rng(73)
    for b in (SIZES[0], SIZES[MASKED]):
        x, y, lc, ext = _batch(rng, b)
        before = float(m._mask_counters["crps_loss"].result())
        pred = m(x, training=False)
        c = m.custom_loss(x, y, pred[:9], lc, ext, vacuum_overflow=None)
        fired = float(m._mask_counters["crps_loss"].result()) - before
        assert fired == (1.0 if b == SIZES[MASKED] else 0.0), b
        scalars = {"crps_loss": c.crps_h0 + c.crps_h1 + c.crps_h2}
        scalars.update({f"crps_{h}": getattr(c, f"crps_{h}") for h in HORIZONS})
        scalars["soft_ece_loss"] = c.soft_ece_h0 + c.soft_ece_h1 + c.soft_ece_h2
        scalars.update({f"soft_ece_{h}": getattr(c, f"soft_ece_{h}") for h in HORIZONS})
        out = m._as_guarded(scalars)
        for k in _keys("crps"):
            if fired:
                assert float(out[k]) == 0.0 and not math.isfinite(float(scalars[k])), k
            else:
                assert out[k].numpy().tobytes() == scalars[k].numpy().tobytes(), k


# ------------------------------------------------------------------------------------------------ graph mode
def test_fit_logs_finite_means_and_counts_every_masked_step(make_loss_model, monkeypatch):
    """Criterion 1 through Keras ``fit``: ``train_step`` and ``test_step`` traced as graphs, the training diagnostics
    in the ``TRAIN_METRICS_EVERY`` branch. At ``TRAIN_METRICS_EVERY: 2`` the CRPS term is masked on the third batch (a
    logged training step) and the soft-ECE term on the second (a training step that is not logged), in the training
    epoch and in the validation pass alike. On both sides every ``crps_*`` and ``soft_ece_*`` mean is finite and
    ``<term>_loss`` is the sum of its horizons' means; on the validation side, which logs every step as ``contrib_*``
    does, ``lambda * <term>_loss`` equals ``contrib_<term>`` (NT-385's addend as it entered ``total``, 0 on the masked
    step); and each guard counted its step once on each side."""
    m = make_loss_model(config=_config(TRAIN_METRICS_EVERY=2))
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    _plant_nan(monkeypatch, "crps_gaussian_loss", batch_size=SIZES[2])
    _plant_nan(monkeypatch, "soft_ece_loss", batch_size=SIZES[1])
    rng = np.random.default_rng(61)
    hist = m.fit(_dataset(rng), validation_data=_dataset(rng), epochs=1, verbose=0).history
    lam = {t: float(getattr(m, WEIGHT[t]).numpy()) for t in TERMS}
    for pre in ("", "val_"):
        def get(key, pre=pre):
            return float(hist[pre + key][-1])

        for t in TERMS:
            means = [get(k) for k in _keys(t)]
            assert all(math.isfinite(v) for v in means), (pre, t, means)
            assert means[0] == pytest.approx(sum(means[1:]), rel=1e-5), (pre, t, means)
            if pre:
                assert lam[t] * means[0] == pytest.approx(get(f"contrib_{t}"), rel=1e-5), t
        assert get("masked_crps_loss") == 1.0 and get("masked_soft_ece_loss") == 1.0, pre
