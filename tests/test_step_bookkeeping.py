"""NT-355: the training step's vector bookkeeping logs the same numbers as the base's per-term scalars, bit for bit.

NT-355 (D-018) cut the per-step work that NT-037 added to ``CustomTrainModel.train_step`` and ``test_step``:

- one vector Variable for the mask counters and one for the ``contrib_*`` means, instead of one scalar each;
- every global norm of the step from one ``L2Loss`` per gradient;
- a clip that reuses the group norms;
- the gradient health as two vectors.

``tests/step_bookkeeping_base.py`` holds the base's bookkeeping (526a4981) as ``BaseBookkeepingModel``. Each test
trains the same model on the same batches twice, once with the base's bookkeeping and once with the current one. Every
logged key and every weight must be identical bit for bit.

The runs are built to exercise the bookkeeping:

- loss terms turn non-finite on some batches, so the mask counters count, two of them up to three times per step;
- the clip norm changes per epoch: clipped on every step, off, and in between;
- in strict mode the masked terms reach the total: non-finite steps, zeroed updates, zero group norms.

The training comparisons are marked slow (two trainings each, 30 s and more on the CPU); ``-m stability`` runs them,
as the module is marked stability. The unit tests of ``_AccumGroup`` against ``_Accum`` run in the fast suite.
"""
from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

pytestmark = pytest.mark.stability

#: GRAD_CLIP_NORM per epoch: below every norm (each step clips), 0 (no clip: the cond's other branch), in between.
CLIP_PER_EPOCH = (1e-3, 0.0, 1.0)
EPOCHS = len(CLIP_PER_EPOCH)
BATCH = 16
#: Sample counts that are not powers of two (the last batch is short): an epoch mean divides by the sample count, and a
#: division by a power of two is exact, so with 64 and 32 a change in how the means divide would leave every bit alone.
N_TRAIN, N_VAL = 60, 30
STEPS_PER_EPOCH = -(-N_TRAIN // BATCH)


class _ClipSchedule(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.model.grad_clip_norm = CLIP_PER_EPOCH[epoch]


def _inject_nonfinite_terms(monkeypatch, crps_above=0.0, logcosh_above=0.05):
    """Make two loss pieces NaN on some batches, through ``tf.where`` so that the gradients stay finite.

    - ``crps_gaussian_loss`` (one guard site, ``crps_loss``): NaN when the horizon's mean scaled target is above
      ``crps_above``.
    - ``_logcosh_safe`` (inside point_huber and extended_trend, three guard sites each per objective call:
      ``point_huber_raw``, ``extended_trend_raw``): NaN when the mean of its argument is above ``logcosh_above``.
    """
    import neural_trade.losses.functions as lf

    crps, logcosh = lf.crps_gaussian_loss, lf._logcosh_safe
    nan = float("nan")

    def crps_nan_on_some_batches(model, y_true_scaled, mu_scaled, var_scaled):
        value = crps(model, y_true_scaled, mu_scaled, var_scaled)
        return tf.where(tf.reduce_mean(y_true_scaled) > crps_above, tf.constant(nan, tf.float32), value)

    def logcosh_nan_on_some_batches(x):
        value = logcosh(x)
        return tf.where(tf.reduce_mean(tf.cast(x, tf.float32)) > logcosh_above, tf.fill(tf.shape(value), nan),
                        value)

    monkeypatch.setattr(lf, "crps_gaussian_loss", crps_nan_on_some_batches)
    monkeypatch.setattr(lf, "_logcosh_safe", logcosh_nan_on_some_batches)


def _synthetic_data(cfg, n, seed):
    rng = np.random.default_rng(seed)
    n_series = len(cfg.INPUT_SERIES or ["close"])
    shape = (n, int(cfg.LOOKBACK)) if n_series <= 1 else (n, int(cfg.LOOKBACK), n_series)
    x = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    y = rng.normal(0.0, 1.0, size=(n, len(cfg.HORIZON_STEPS))).astype(np.float32)
    lc = (110_000.0 + rng.normal(0.0, 500.0, size=(n, 1))).astype(np.float32)
    ext = rng.normal(0.0, 200.0, size=(n, len(cfg.EXTENDED_TREND_PERIODS))).astype(np.float32)
    return x, y, lc, ext


def _dataset(arrays):
    return tf.data.Dataset.from_tensor_slices(tuple(arrays)).batch(BATCH)


def _train(cfg, model_cls, train, val, pred_scale, pred_mean, prepare=None, **model_kwargs):
    """Build the configured model from a fixed seed (``prepare(base)`` then runs the trainer's fits, if given), train
    it EPOCHS epochs through fit (the real path: the _EpochTrainLogs callback, the validation pass) and return
    (initial weights, history, final weights, optimizer weights, submodule names)."""
    from neural_trade.registries.models import Models
    from neural_trade.training.optim import build_optimizers
    from neural_trade.utils.seeding import seed_everything

    tf.keras.backend.clear_session()
    seed_everything(7)
    base = Models.build(cfg.MODEL_NAME, cfg)
    if prepare is not None:
        prepare(base)
    pair = build_optimizers(cfg)
    model = model_cls(base_model=base, pred_scale=pred_scale, pred_mean=pred_mean, config=cfg,
                      indicator_optimizer=pair.indicator, inputs=base.inputs, outputs=base.outputs, **model_kwargs)
    model.compile(optimizer=pair.main)
    w0 = [w.numpy().copy() for w in model.weights]
    hist = model.fit(_dataset(train), validation_data=_dataset(val), epochs=EPOCHS, verbose=0,
                     callbacks=[_ClipSchedule()])
    opt = [v.numpy().copy() for v in pair.main.variables() + pair.indicator.variables()]
    return w0, hist.history, [w.numpy().copy() for w in model.weights], opt, [m.name for m in model.submodules]


def _bits(values):
    a = np.asarray(values, dtype=np.float64)
    return a, np.isnan(a)


def _assert_identical(base, new):
    """Every history key, every weight and every optimizer slot of the two runs, bit for bit (NaN equals NaN)."""
    w0_b, hist_b, w_b, opt_b, sub_b = base
    w0_n, hist_n, w_n, opt_n, sub_n = new
    assert sub_b == sub_n, "the bookkeeping must not change model.submodules (the reset seeds, _Accum's docstring)"
    assert len(w0_b) == len(w0_n) and all(np.array_equal(a, b) for a, b in zip(w0_b, w0_n)), "different start"
    assert sorted(hist_b) == sorted(hist_n), sorted(set(hist_b) ^ set(hist_n))
    differ = []
    for k in sorted(hist_b):
        (a, na), (b, nb) = _bits(hist_b[k]), _bits(hist_n[k])
        if a.shape != b.shape or not np.array_equal(na, nb) or not np.array_equal(a[~na].view(np.int64),
                                                                                b[~nb].view(np.int64)):
            differ.append(f"{k}: {hist_b[k]} vs {hist_n[k]}")
    assert not differ, "logged values differ:\n" + "\n".join(differ[:20])
    assert len(w_b) == len(w_n)
    for i, (a, b) in enumerate(zip(w_b, w_n)):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), f"weight {i} differs"
    assert len(opt_b) == len(opt_n)
    for i, (a, b) in enumerate(zip(opt_b, opt_n)):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), f"optimizer variable {i} differs"


def _covered(hist):
    """What the run exercised, from its own logs (so a test cannot pass by never reaching the bookkeeping)."""
    def total(key):
        return float(np.nansum(hist.get(key, [0.0])))
    return {
        "masked_crps": total("masked_crps_loss") + total("val_masked_crps_loss"),
        "masked_point_huber_raw": total("masked_point_huber_raw") + total("val_masked_point_huber_raw"),
        "masked_extended_trend_raw": total("masked_extended_trend_raw") + total("val_masked_extended_trend_raw"),
        "clip_steps_main": hist["grad_clip_steps_main"],
        "clip_steps_indicator": hist["grad_clip_steps_indicator"],
        "nonfinite": total("nonfinite_grad_steps"),
    }


def _arithmetic_rewrite(on):
    """Set Grappler's arithmetic rewrite (process-wide) and return the previous setting, to put back.

    The comparison needs it OFF. With it on, two graph builds of the SAME code are not bit-identical: four builds of
    the base code in one process gave three different float32 values of val_gauss_dir_f1_h1, 1 ULP apart, on the
    small network in strict mode with the default injections, while with it off every build agreed on every key
    (runs/impl_logs/nt-355/probe_f1.py and .log). The trainer turns it off for every multi-series config
    (utils.seeding.set_arithmetic_rewrite), the reference one included."""
    before = tf.config.optimizer.get_experimental_options().get("arithmetic_optimization", True)
    tf.config.optimizer.set_experimental_options({"arithmetic_optimization": bool(on)})
    return before


@pytest.mark.parametrize("kind", ["sum", "max", "mean"])
def test_a_group_update_is_the_scalar_accumulators_update_bit_for_bit(kind):
    """``_AccumGroup.update_all`` against one ``_Accum`` per key, on values that round differently in float32
    (thirds, large and tiny magnitudes, a NaN), eagerly and in a tf.function; then the per-key views."""
    from neural_trade.training.custom_model import _Accum, _AccumGroup

    keys = [f"k{i}" for i in range(7)]
    rng = np.random.default_rng(3)
    steps = [rng.normal(0.0, 1.0, size=7).astype(np.float32) * np.float32(10.0) ** rng.integers(-6, 7, size=7)
             for _ in range(5)]
    steps[2][3] = np.float32(1.0) / np.float32(3.0)
    steps[4][5] = np.nan
    weights = [np.float32(w) for w in (16.0, 3.0, 7.0, 1.0, 64.0)]

    def run(update):
        group, scalars = _AccumGroup(keys, kind), {k: _Accum(kind) for k in keys}
        for x, w in zip(steps, weights):
            update(group, scalars, tf.constant(x), tf.constant(w))
        return group, scalars

    def eager(group, scalars, x, w):
        group.update_all(list(tf.unstack(x)), weight=w if kind == "mean" else None)
        for i, k in enumerate(keys):
            scalars[k].update_state(x[i], weight=w if kind == "mean" else None)

    graph = tf.function(eager)
    for update in (eager, graph):
        group, scalars = run(update)
        got = group.results()
        for k in keys:
            want = scalars[k].result().numpy()
            assert np.asarray(got[k].numpy()).tobytes() == np.asarray(want).tobytes(), (k, got[k], want)
            assert np.asarray(group[k].result().numpy()).tobytes() == np.asarray(want).tobytes(), k

    # the per-key views: one key's update, snapshot / restore and reset touch that key alone
    group = _AccumGroup(keys, kind)
    group.update_all([tf.constant(float(i + 1)) for i in range(7)], weight=tf.constant(2.0) if kind == "mean" else None)
    before = {k: group[k].result().numpy() for k in keys}
    snap = group["k3"].snapshot()
    group["k3"].update_state(tf.constant(100.0), weight=tf.constant(1.0) if kind == "mean" else None)
    assert group["k3"].result().numpy() != before["k3"]
    assert all(group[k].result().numpy() == before[k] for k in keys if k != "k3")
    group["k3"].restore(snap)
    assert group["k3"].result().numpy() == before["k3"]
    group["k1"].reset_state()
    assert group["k1"].result().numpy() == 0.0 and group["k2"].result().numpy() == before["k2"]
    group.reset_state()
    assert all(group[k].result().numpy() == 0.0 for k in keys)
    assert list(group) == keys and len(group) == 7 and "k6" in group and "k7" not in group
    assert [k for k, _ in group.items()] == keys


def test_a_batch_adds_every_tally_of_a_call_once_and_a_nested_graph_counts_at_once():
    """``tally`` inside ``batch``: one update per call that adds each key's failed checks (a key tallied at several
    sites gets their sum); outside a batch, or from inside a graph the batch did not open (a cond branch), the count
    is made at once. Eagerly and in a tf.function."""
    from neural_trade.training.custom_model import _AccumGroup

    def call(group):
        with group.batch():
            group.tally("a", tf.constant(False))       # counts
            group.tally("b", tf.constant(True))        # does not
            group.tally("a", tf.constant(False))       # a second site of "a": counts again
            with group.batch():                        # nested: joins the outer batch
                group.tally("c", tf.constant(False))
            tf.cond(tf.constant(True), lambda: (group.tally("d", tf.constant(False)), tf.constant(0.0))[1],
                    lambda: tf.constant(0.0))           # another graph: counted at once in that branch
        group.tally("e", tf.constant(False))           # no batch open: at once
        return tf.constant(0.0)

    for runner in (call, tf.function(call)):
        group = _AccumGroup(("a", "b", "c", "d", "e"), "sum")
        runner(group)
        runner(group)
        got = {k: float(v) for k, v in group.results().items()}
        assert got == {"a": 4.0, "b": 0.0, "c": 2.0, "d": 2.0, "e": 2.0}, got


def _small_config(**overrides):
    """A small real network (gru_attention, the four close-only indicator families, LOOKBACK 32), with every
    contrib_* term live, so both optimizer groups, the regularisers and all 18 contrib_* means are on the path."""
    from tests.pre_d073 import old_config

    return old_config(LOOKBACK=32, INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, MA_SPANS=[5], RSI_PERIODS=[14],
                      BB_PERIODS=[20], MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}],
                      LAMBDA_CRPS=0.3, LAMBDA_SOFT_ECE=0.2, LAMBDA_T_PERP=0.1, LAMBDA_CASIMIR=0.1, LAMBDA_HD=0.1,
                      LAMBDA_IFE=0.1, LAMBDA_VAC=0.1, LAMBDA_VAC_OVERFLOW=0.1, LAMBDA_DIR_ALIGN_OUTER=0.2,
                      TRAIN_METRICS_EVERY=3, **overrides)


@pytest.mark.slow  # two trainings of a real network, about 30 s on the CPU; -m stability runs it (module marker)
@pytest.mark.parametrize("strict", [False, True], ids=["masks-on", "strict"])
def test_vector_bookkeeping_logs_what_the_base_scalars_logged_bit_for_bit(monkeypatch, strict):
    from tests.step_bookkeeping_base import BaseBookkeepingModel
    from neural_trade.training.custom_model import CustomTrainModel

    cfg_kwargs = dict(STRICT_LOSS_MASKS=strict)
    cfg = _small_config(**cfg_kwargs)
    before = _arithmetic_rewrite(False)
    try:
        # strict: one NaN source, CRPS on two training batches of four (their largest horizon means are 0.464 and
        # 0.499; the other two stay below 0.17, every validation batch below 0.26), so that the other steps keep a
        # finite total and every epoch mixes zeroed and normal steps
        _inject_nonfinite_terms(monkeypatch, **(dict(crps_above=0.3, logcosh_above=1.0) if strict else {}))
        train, val = _synthetic_data(cfg, N_TRAIN, seed=1), _synthetic_data(cfg, N_VAL, seed=2)
        base = _train(_small_config(**cfg_kwargs), BaseBookkeepingModel, train, val, 250.0, 0.0)
        new = _train(_small_config(**cfg_kwargs), CustomTrainModel, train, val, 250.0, 0.0)
    finally:
        tf.config.optimizer.set_experimental_options({"arithmetic_optimization": before})
    _assert_identical(base, new)

    hist, seen = new[1], _covered(new[1])
    assert seen["masked_crps"] > 0, seen
    if not strict:  # three guard sites share each of these two counters: some step counted more than once
        assert seen["masked_point_huber_raw"] > 0 and seen["masked_extended_trend_raw"] > 0, seen
        assert max(hist["masked_point_huber_raw"]) > 1 or max(hist["masked_extended_trend_raw"]) > 1, seen
    # Epoch 1 (clip 1e-3): every step whose update survives the finite guard clips both groups; a zeroed step has
    # group norms of 0 and does not. Epoch 2 (clip 0): no step clips.
    finite_steps = STEPS_PER_EPOCH - hist["nonfinite_grad_steps"][0]
    assert finite_steps > 0, hist["nonfinite_grad_steps"]
    assert seen["clip_steps_main"][0] == finite_steps and seen["clip_steps_indicator"][0] == finite_steps, seen
    assert seen["clip_steps_main"][1] == 0 and seen["clip_steps_indicator"][1] == 0, seen
    if strict:  # a masked term reached the total on some steps, not on all
        assert 0 < seen["nonfinite"] < STEPS_PER_EPOCH * EPOCHS, seen
    else:
        assert seen["nonfinite"] == 0, seen


@pytest.mark.slow
@pytest.mark.data
def test_vector_bookkeeping_is_bit_for_bit_at_the_reference_config(monkeypatch, repo_root):
    """The reference config (Config(): gru_attention, OHLCV with all 14 indicator families, the hygiene bundle,
    Grappler's arithmetic rewrite off), on real windows of the bundled file, as the trainer builds the model."""
    from tests.step_bookkeeping_base import BaseBookkeepingModel
    from neural_trade.core.config import Config
    from neural_trade.data.processor import DataProcessor
    from neural_trade.models.layers.direction_skip import fit_direction_skip
    from neural_trade.models.layers.trunk_input_norm import fit_trunk_input_norm
    from neural_trade.training.custom_model import CustomTrainModel

    def config():
        cfg = Config(CSV_PATH=str(repo_root / "binance_btcusdt_1min_ccxt.csv"), MAX_SEQUENCE_COUNT=1000,
                     LAMBDA_CRPS=0.3)
        cfg.validate()
        return cfg

    cfg = config()
    dp = DataProcessor(cfg)
    df, close = dp.load_and_prepare_data()
    x_tr, y_tr_s, lc_tr, ext_tr, *_rest = dp.prepare_datasets(df, close)
    y_tr = _rest[4]
    vb = dp.val_block
    train = (x_tr[:N_TRAIN], y_tr_s[:N_TRAIN], lc_tr[:N_TRAIN].reshape(-1, 1), ext_tr[:N_TRAIN])
    val = (vb["X"][:N_VAL], vb["y_scaled"][:N_VAL], vb["last_close"][:N_VAL].reshape(-1, 1),
           vb["extended_trends"][:N_VAL])
    pred_scale, pred_mean = float(np.std(y_tr)), float(np.mean(y_tr))

    def prepare(base):  # the trainer's fits of the hygiene bundle's input norm and direction skip (D-073)
        fit_trunk_input_norm(base, x_tr)
        fit_direction_skip(base, cfg, x_tr, y_tr, lc_tr)

    from neural_trade.utils.seeding import set_arithmetic_rewrite
    before = _arithmetic_rewrite(False)
    assert set_arithmetic_rewrite(cfg) is False  # the trainer's own setting for this config: off
    try:
        _inject_nonfinite_terms(monkeypatch)
        base = _train(config(), BaseBookkeepingModel, train, val, pred_scale, pred_mean, prepare=prepare)
        new = _train(config(), CustomTrainModel, train, val, pred_scale, pred_mean, prepare=prepare)
    finally:
        tf.config.optimizer.set_experimental_options({"arithmetic_optimization": before})
    _assert_identical(base, new)
    seen = _covered(new[1])
    assert seen["masked_point_huber_raw"] > 0 and seen["clip_steps_main"][0] == STEPS_PER_EPOCH, seen


@pytest.mark.parametrize("kind", ["sum", "max", "mean"])
def test_a_counter_returns_its_value_never_its_variable(kind):
    """Run eagerly, ``result()`` goes into the epoch logs as it is. A ``tf.Variable`` there stopped every eager fit that
    kept the default CALLBACKS: Keras's CSVLogger takes it for a sequence and iterates it (QA of NT-481, 2026-12-23)."""
    from neural_trade.training.custom_model import _Accum

    acc = _Accum(kind)
    acc.update_state(2.0)
    value = acc.result()
    assert isinstance(value, tf.Tensor) and not isinstance(value, tf.Variable) and float(value) == 2.0
