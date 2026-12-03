"""NT-307: the DIRECTION_SKIP linear logit gets standardised features and a fitted start.

Acceptance (BACKLOG NT-307, acc_recheck_v1 REPORT C0):
(1) ``DIRECTION_SKIP_INIT`` ('glorot' default | 'zero' | 'logistic') and ``DIRECTION_SKIP_STANDARDIZE``
    (False default); the defaults build today's graph (bit-identity is pinned by
    ``scripts/golden_run.py verify``, not re-run here; this file pins the structure);
(2) standardize: training-block statistics, frozen, saved with the weights; logistic: before the first
    step the skip kernel and the head bias are an L2 logistic fit of the training-block labels (the
    loss's deadband mask), so the initial P(up) equals that fit;
(3) no leak; the fit equals scikit-learn's LogisticRegression on the same features, labels, mask and L2
    (``C = 1 / (2 n DIRECTION_SKIP_L2)``, ``models/layers/direction_skip.py``); every model with the skip.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("tf")

MODELS = ("gru_attention", "gru_small", "linear_indicators")
LAST_CLOSE = 1_000.0   # deadband 5 bps = 0.5 dollars


def _cfg(tiny_close_only_config, **overrides):
    cfg = tiny_close_only_config
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.validate()
    return cfg


def _data(n=1500, lookback=60, seed=0, n_h=3):
    """Window-relative close windows of a random walk (scale about +-10) and raw dollar targets whose
    sign leans on the last 5-bar change (so the fit has a real slope), some inside the 5 bps deadband."""
    rng = np.random.default_rng(seed)
    walks = np.cumsum(rng.normal(0.0, 1.0, size=(n, lookback)), axis=1)
    X = (walks - walks[:, -1:]).astype(np.float32)
    signal = -X[:, -6]          # last - x[-6]: the 5-bar trailing change
    y = np.stack([0.6 * signal * (1 + i) + rng.normal(0.0, 4.0 * (1 + i), size=n) for i in range(n_h)], axis=1)
    y[::17] = 0.3               # |return| = 0.3 / 1000 < 5 bps: neutral, masked
    last_close = np.full(n, LAST_CLOSE)
    return X, y.astype(np.float64), last_close


def _skip_inputs(model, cfg, X):
    """The features the skip Dense layers read (after the norm when the switch is on)."""
    import tensorflow as tf

    name = "direction_skip_norm" if cfg.DIRECTION_SKIP_STANDARDIZE else "direction_skip_features"
    return np.asarray(tf.keras.Model(model.inputs, model.get_layer(name).output)(X, training=False),
                      dtype=np.float64)


# ----------------------------------------------------------------------------- (1) switches, defaults
def test_defaults_and_validation(tiny_close_only_config):
    from neural_trade.core.config import Config
    from neural_trade.core.exceptions import InvalidConfigurationError

    c = Config()
    assert c.DIRECTION_SKIP_INIT == "logistic" and c.DIRECTION_SKIP_STANDARDIZE is True  # D-073 (NT-323)
    spec = Config.__dataclass_fields__["DIRECTION_SKIP_INIT"].metadata
    assert spec["group"] == "direction" and spec["choices"] == ("glorot", "zero", "logistic")
    assert Config.__dataclass_fields__["DIRECTION_SKIP_STANDARDIZE"].metadata["group"] == "direction"

    cfg = tiny_close_only_config
    cfg.DIRECTION_SKIP_INIT = "bogus"
    with pytest.raises(ValueError):
        cfg.validate()
    cfg.DIRECTION_SKIP_INIT = "glorot"
    cfg.DIRECTION_SKIP = False
    cfg.validate()                              # skip off at the defaults: fine
    for overrides in ({"DIRECTION_SKIP_INIT": "logistic"}, {"DIRECTION_SKIP_INIT": "zero"},
                      {"DIRECTION_SKIP_STANDARDIZE": True}):
        bad = cfg.copy()
        for k, v in overrides.items():
            setattr(bad, k, v)
        with pytest.raises(InvalidConfigurationError, match="need DIRECTION_SKIP on"):
            bad.validate()


def test_logistic_needs_the_zero_deep_kernel(tiny_close_only_config):
    """NT-322 (1): 'logistic' with a glorot deep kernel does not start at the fit (qa-deep on NT-307: |initial
    P(up) - fitted P(up)| up to 0.42 / 0.51 / 0.44 at h0 / h1 / h2 on the reference data), so validate refuses
    it. The shipped default (D-073: both on) and the other skip starts with either deep kernel stay valid."""
    from neural_trade.core.config import Config
    from neural_trade.core.exceptions import InvalidConfigurationError

    Config().validate()
    assert Config().DIRECTION_SKIP_INIT == "logistic" and Config().DIRECTION_DEEP_ZERO_INIT is True
    with pytest.raises(InvalidConfigurationError, match="needs DIRECTION_DEEP_ZERO_INIT on"):
        Config(DIRECTION_DEEP_ZERO_INIT=False)
    with pytest.raises(InvalidConfigurationError, match="needs DIRECTION_DEEP_ZERO_INIT on"):
        Config(DIRECTION_SKIP_INIT="LOGISTIC", DIRECTION_DEEP_ZERO_INIT=False)   # the choice ignores case
    cfg = tiny_close_only_config                       # PRE_D073: glorot, deep kernel glorot
    for init in ("glorot", "zero"):
        for deep in (False, True):
            cfg.copy(DIRECTION_SKIP_INIT=init, DIRECTION_DEEP_ZERO_INIT=deep)
    cfg.copy(DIRECTION_SKIP_INIT="logistic", DIRECTION_DEEP_ZERO_INIT=True)
    with pytest.raises(InvalidConfigurationError, match="needs DIRECTION_DEEP_ZERO_INIT on"):
        cfg.copy(DIRECTION_SKIP_INIT="logistic")
    # the skip off: the existing rule names the missing skip, whatever the deep kernel
    with pytest.raises(InvalidConfigurationError, match="need DIRECTION_SKIP on"):
        cfg.copy(DIRECTION_SKIP=False, DIRECTION_SKIP_INIT="logistic", DIRECTION_DEEP_ZERO_INIT=True)


@pytest.mark.parametrize("name", MODELS)
def test_default_builds_todays_skip(tiny_close_only_config, name):
    """No norm layer; the skip Dense keeps Keras's own glorot-uniform default (no initializer passed),
    and the layer list differs from the standardize build by exactly the norm layer."""
    import tensorflow as tf

    from neural_trade.models.layers.direction_skip import DirectionSkipNorm, fit_direction_skip
    from neural_trade.registries.models import Models

    cfg = _cfg(tiny_close_only_config, MODEL_NAME=name)
    model = Models.build(name, cfg)
    assert not any(isinstance(layer, DirectionSkipNorm) for layer in model.layers)
    skip = model.get_layer("direction_h0_skip")
    assert isinstance(skip.kernel_initializer, tf.keras.initializers.GlorotUniform)
    assert np.any(skip.kernel.numpy() != 0.0)
    X, y, lc = _data(64)
    before = [w.copy() for w in model.get_weights()]
    assert fit_direction_skip(model, cfg, X, y, lc) is None          # defaults: nothing runs
    for a, b in zip(before, model.get_weights()):
        np.testing.assert_array_equal(a, b)

    names = [layer.name for layer in model.layers]
    std_names = [layer.name for layer in Models.build(name, cfg.copy(DIRECTION_SKIP_STANDARDIZE=True)).layers]
    assert len(std_names) == len(names) + 1 and "direction_skip_norm" in std_names


@pytest.mark.parametrize("name", MODELS)
def test_zero_init_starts_every_skip_kernel_at_zero(tiny_close_only_config, name):
    from neural_trade.core.horizons import keys_for
    from neural_trade.registries.models import Models

    cfg = _cfg(tiny_close_only_config, MODEL_NAME=name, DIRECTION_SKIP_INIT="zero")
    model = Models.build(name, cfg)
    for h in keys_for(cfg):
        np.testing.assert_array_equal(model.get_layer(f"direction_{h}_skip").kernel.numpy(), 0.0)


# ----------------------------------------------------------------------------- (2) standardize
@pytest.mark.parametrize("name", MODELS)
def test_standardize_feeds_every_skip_and_is_frozen(tiny_close_only_config, name):
    import tensorflow as tf

    from neural_trade.core.horizons import keys_for
    from neural_trade.models.layers.direction_skip import fit_direction_skip
    from neural_trade.registries.models import Models

    cfg = _cfg(tiny_close_only_config, MODEL_NAME=name, DIRECTION_SKIP_STANDARDIZE=True)
    model = Models.build(name, cfg)
    norm = model.get_layer("direction_skip_norm")
    assert norm.input is model.get_layer("direction_skip_features").output
    for h in keys_for(cfg):
        assert model.get_layer(f"direction_{h}_skip").input is norm.output
    assert norm.trainable_weights == []
    np.testing.assert_array_equal(norm.mean.numpy(), 0.0)   # identity until measured
    np.testing.assert_array_equal(norm.std.numpy(), 1.0)

    X, y, lc = _data(800)
    fit_direction_skip(model, cfg, X, y, lc)
    z = _skip_inputs(model, cfg, X)
    np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-4)
    np.testing.assert_allclose(z.std(axis=0), 1.0, rtol=1e-4)
    tf.random.set_seed(0)   # determinism is on in tests: the model's dropout needs a seed
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(model(X[:32], training=True)[1])
    assert tape.gradient(loss, [norm.mean, norm.std]) == [None, None]


@pytest.mark.parametrize("name", MODELS)
def test_standardize_applies_the_stored_statistics_to_other_windows(tiny_close_only_config, name):
    """NT-322 (2): the norm is frozen, not per-batch. Fitted on the training windows, it maps a subset of them
    and windows of another distribution (validation-like: another walk, twice the scale, a ramp) through the
    STORED training mean and std, ``(raw - stored mean) / stored std``, in inference and in training mode. A
    layer that standardised with the batch's own statistics would centre every batch; the shifted windows keep
    their offset here."""
    import tensorflow as tf

    from neural_trade.models.layers.direction_skip import STD_FLOOR, fit_direction_skip
    from neural_trade.registries.models import Models

    cfg = _cfg(tiny_close_only_config, MODEL_NAME=name, DIRECTION_SKIP_STANDARDIZE=True)
    model = Models.build(name, cfg)
    X, y, lc = _data(800)
    summary = fit_direction_skip(model, cfg, X, y, lc)
    norm = model.get_layer("direction_skip_norm")
    mean, std = norm.mean.numpy().astype(np.float64), norm.std.numpy().astype(np.float64)
    # the stored statistics are the training windows' (float32 storage)
    np.testing.assert_allclose(mean, summary["norm_mean"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(std, np.maximum(summary["norm_std"], STD_FLOOR), rtol=1e-6, atol=1e-6)

    X_val, _, _ = _data(300, seed=7)
    X_val = (2.0 * X_val + np.linspace(-3.0, 3.0, X_val.shape[1])).astype(np.float32)
    raw_probe = tf.keras.Model(model.inputs, model.get_layer("direction_skip_features").output)
    norm_probe = tf.keras.Model(model.inputs, norm.output)
    for windows in (X[:16], X[100:117], X_val):
        raw = np.asarray(raw_probe(windows, training=False), dtype=np.float64)
        expected = (raw - mean) / std
        for training in (False, True):
            got = np.asarray(norm_probe(windows, training=training), dtype=np.float64)
            np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
    z_val = np.asarray(norm_probe(X_val, training=False), dtype=np.float64)
    assert np.max(np.abs(z_val.mean(axis=0))) > 0.1, "the shifted windows must keep an offset under the frozen norm"


# ----------------------------------------------------------------------------- (2)+(3) logistic = sklearn
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("standardize", [False, True])
def test_logistic_start_equals_sklearn_and_sets_the_initial_p_up(tiny_close_only_config, name, standardize):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    from neural_trade.core.horizons import keys_for
    from neural_trade.metrics.direction_labels import direction_labels_np
    from neural_trade.models.layers.direction_skip import fit_direction_skip, sklearn_c
    from neural_trade.registries.models import Models

    cfg = _cfg(tiny_close_only_config, MODEL_NAME=name, DIRECTION_SKIP_INIT="logistic",
               DIRECTION_SKIP_STANDARDIZE=standardize, DIRECTION_DEEP_ZERO_INIT=True)
    model = Models.build(name, cfg)
    X, y, lc = _data(1500)
    summary = fit_direction_skip(model, cfg, X, y, lc)
    feats = _skip_inputs(model, cfg, X)
    labels = direction_labels_np(y, lc, cfg.DIR_DEADBAND_BPS)
    out = model(X, training=False)
    for i, h in enumerate(keys_for(cfg)):
        lab, mask = labels[h]
        assert 0 < mask.sum() < len(mask)                     # the deadband masks some windows
        fit = summary["logistic"][h]
        assert fit["n_masked"] == int(mask.sum())
        C = sklearn_c(fit["n_masked"], cfg.DIRECTION_SKIP_L2)
        assert C == pytest.approx(1.0 / (2 * mask.sum() * 1e-4))
        sk = LogisticRegression(C=C, tol=1e-12, max_iter=10_000).fit(feats[mask], lab[mask])
        w = model.get_layer(f"direction_{h}_skip").kernel.numpy().reshape(-1)
        b = float(model.get_layer(f"direction_{h}_logit").bias.numpy()[0])
        np.testing.assert_allclose(w, sk.coef_.reshape(-1), rtol=1e-3, atol=1e-5)
        assert b == pytest.approx(float(sk.intercept_[0]), abs=1e-5)
        ours = feats[mask] @ w + b
        auc = roc_auc_score(lab[mask], ours)
        assert auc == pytest.approx(roc_auc_score(lab[mask], sk.decision_function(feats[mask])), abs=1e-9)
        assert auc > 0.6, "the synthetic labels lean on the 5-bar change: the fit must find it"
        # the head starts exactly at the fit (deep kernel zero): P(up) == sigmoid(fit) == sklearn's
        p_model = np.asarray(out[3 * i + 1], dtype=np.float64).reshape(-1)
        np.testing.assert_allclose(p_model, 1.0 / (1.0 + np.exp(-(feats @ w + b))), atol=1e-5)
        np.testing.assert_allclose(p_model, sk.predict_proba(feats)[:, 1], atol=1e-4)


def test_logistic_without_penalty_matches_unpenalised_sklearn():
    from sklearn.linear_model import LogisticRegression

    from neural_trade.models.layers.direction_skip import fit_l2_logistic, sklearn_c

    rng = np.random.default_rng(3)
    X = rng.normal(size=(2000, 4)) * np.array([0.4, 1.0, 5.3, 2.0])
    y = (X @ np.array([0.5, -0.3, 0.05, 0.0]) + 0.2 + rng.logistic(size=2000) > 0).astype(float)
    assert sklearn_c(2000, 0.0) is None
    w, b = fit_l2_logistic(X, y, 0.0)
    sk = LogisticRegression(penalty=None, tol=1e-12, max_iter=10_000).fit(X, y)
    np.testing.assert_allclose(w, sk.coef_.reshape(-1), rtol=1e-4, atol=1e-6)
    assert b == pytest.approx(float(sk.intercept_[0]), abs=1e-6)


def test_too_few_labels_fall_back_to_zero(tiny_close_only_config):
    from neural_trade.models.layers.direction_skip import fit_direction_skip
    from neural_trade.registries.models import Models

    cfg = _cfg(tiny_close_only_config, DIRECTION_SKIP_INIT="logistic", DIRECTION_DEEP_ZERO_INIT=True)
    model = Models.build("gru_attention", cfg)
    X, _, lc = _data(200)
    y = np.full((200, 3), 100.0)                # every move up: one class only
    summary = fit_direction_skip(model, cfg, X, y, lc)
    assert summary["logistic"]["h0"]["coef"] == [0.0] * 8
    np.testing.assert_array_equal(model.get_layer("direction_h0_skip").kernel.numpy(), 0.0)
    assert float(model.get_layer("direction_h0_logit").bias.numpy()[0]) == 0.0


# ----------------------------------------------------------------------------- (2) saved and restored
@pytest.mark.parametrize("name", ["gru_attention", "linear_indicators"])
def test_statistics_and_fit_round_trip_through_weights_h5(tiny_close_only_config, tmp_path, name):
    from neural_trade.models.layers.direction_skip import fit_direction_skip
    from neural_trade.registries.models import Models

    cfg = _cfg(tiny_close_only_config, MODEL_NAME=name, DIRECTION_SKIP_INIT="logistic",
               DIRECTION_SKIP_STANDARDIZE=True, DIRECTION_DEEP_ZERO_INIT=True)
    model = Models.build(name, cfg)
    X, y, lc = _data(600)
    fit_direction_skip(model, cfg, X, y, lc)
    path = str(tmp_path / "weights.h5")
    model.save_weights(path)
    fresh = Models.build(name, cfg)
    np.testing.assert_array_equal(fresh.get_layer("direction_skip_norm").std.numpy(), 1.0)
    fresh.load_weights(path)
    for layer in ("direction_skip_norm", "direction_h1_skip", "direction_h1_logit"):
        for a, b in zip(model.get_layer(layer).get_weights(), fresh.get_layer(layer).get_weights()):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(_skip_inputs(fresh, cfg, X[:16]), _skip_inputs(model, cfg, X[:16]))


# ----------------------------------------------------------------------------- (3) no leak, via the trainer
class _Stop(Exception):
    pass


def _trainer_fit(cfg, df, tmp_path, monkeypatch, tag):
    """Run train_and_evaluate up to the skip fit; return what it saw and the fitted weights."""
    import neural_trade.training.trainer as trainer
    from neural_trade.data.processor import DataProcessor
    from neural_trade.models.layers import direction_skip

    csv = tmp_path / f"bars_{tag}.csv"
    df.to_csv(csv, index=False)
    cfg = cfg.copy(CSV_PATH=str(csv), MODEL_PATH=str(tmp_path / f"w_{tag}.h5"),
                   SCALER_PATH=str(tmp_path / f"s_{tag}.joblib"))
    seen = {}
    real = direction_skip.fit_direction_skip

    def _capture(model, config, X, y, lc, **kw):
        real(model, config, X, y, lc, **kw)
        norm = model.get_layer("direction_skip_norm")
        seen.update(X=np.asarray(X).copy(), y=np.asarray(y).copy(), lc=np.asarray(lc).copy(),
                    mean=norm.mean.numpy().copy(),
                    std=norm.std.numpy().copy(),
                    w=[model.get_layer(f"direction_h{i}_skip").kernel.numpy().copy() for i in range(3)],
                    b=[model.get_layer(f"direction_h{i}_logit").bias.numpy().copy() for i in range(3)])
        raise _Stop

    monkeypatch.setattr(trainer, "fit_direction_skip", _capture)
    with pytest.raises(_Stop):
        trainer.train_and_evaluate(config=cfg, epochs=1, force=True, calibrate=False, fit_calibration=False)
    dp = DataProcessor(cfg)
    d, c = dp.load_and_prepare_data()
    prepared = dp.prepare_datasets(d, c)
    np.testing.assert_array_equal(seen["X"], prepared[0])     # the training windows
    np.testing.assert_array_equal(seen["y"], prepared[8])     # their raw targets
    # NT-322 (3): the labels' last closes are the training block's closes (mutation a3 shifted them)
    np.testing.assert_array_equal(seen["lc"], _training_block_closes(dp, c, d))
    return seen, np.asarray(dp.val_block["X"]), np.asarray(dp.cal_block["X"])


def _training_block_closes(dp, close_values, df):
    """The last close of every training window, read from the raw (unnormalised) close windows of the
    processor's own split (``dp.fold.train``), not from the ``last_close`` arrays the code under test passes;
    checked against the bar series itself."""
    X_seq, _, _, _, _ = dp.build_windows(close_values, df)
    raw = np.asarray(X_seq)
    if raw.ndim == 3:                                        # [N, L, C]: the close channel
        raw = raw[..., list(dp.config.INPUT_SERIES).index("close")]
    closes = raw[np.asarray(dp.fold.train), -1]
    assert closes.size > 0 and np.all(np.isin(closes, np.asarray(close_values))), \
        "every training window must end on a bar of the series"
    assert np.unique(closes).size > closes.size // 2, "a real block's closes vary (a shifted copy must differ)"
    return closes


def test_fit_never_reads_validation_calibration_or_test_bars(
        tiny_close_only_config, synthetic_bars, tmp_path, monkeypatch):
    cfg = _cfg(tiny_close_only_config, DIRECTION_SKIP_INIT="logistic", DIRECTION_SKIP_STANDARDIZE=True,
               DIRECTION_DEEP_ZERO_INIT=True)
    clean = synthetic_bars.copy()
    base, val_clean, cal_clean = _trainer_fit(cfg, clean, tmp_path, monkeypatch, "clean")

    # As tests/test_trunk_input_norm.py: 3,000 bars; the training windows end at bar 2,559 (labels to
    # 2,579); everything from bar 2,600 on feeds only validation, calibration and out-of-sample windows.
    planted = clean.copy()
    cols = ["open", "high", "low", "close"]
    planted.loc[2600:, cols] = planted.loc[2600:, cols].to_numpy() * 3.0 + 1e5
    planted.loc[2600:, "volume"] = 1e9
    leak, val_planted, cal_planted = _trainer_fit(cfg, planted, tmp_path, monkeypatch, "planted")
    assert not np.allclose(val_clean, val_planted) and not np.allclose(cal_clean, cal_planted), \
        "the plant must reach the validation and calibration windows, or the test proves nothing"
    for key in ("X", "y", "mean", "std"):
        np.testing.assert_array_equal(leak[key], base[key])
    for a, b in zip(leak["w"] + leak["b"], base["w"] + base["b"]):
        np.testing.assert_array_equal(a, b)

    # positive control: a plant inside the training windows moves the fit
    inside = clean.copy()
    inside.loc[2400:2500, "close"] = inside.loc[2400:2500, "close"].to_numpy() * 1.05
    moved, _, _ = _trainer_fit(cfg, inside, tmp_path, monkeypatch, "inside")
    assert not all(np.array_equal(a, b) for a, b in zip(moved["w"], base["w"]))


# ----------------------------------------------------------------------------- the screen hook
def test_screen_hook_fits_on_the_trial_training_windows(tiny_close_only_config, monkeypatch):
    from types import SimpleNamespace

    import neural_trade.experiments.screen as screen
    from neural_trade.models.layers import direction_skip

    calls = []
    monkeypatch.setattr(direction_skip, "fit_direction_skip", lambda *a, **k: calls.append(a))
    prepared = SimpleNamespace(X_train="X", y_train="y", last_close_train="lc")
    screen._fit_direction_skip(tiny_close_only_config, "model", prepared)
    assert calls == []                                          # defaults: nothing runs
    cfg = tiny_close_only_config.copy(DIRECTION_SKIP_INIT="logistic", DIRECTION_DEEP_ZERO_INIT=True)
    screen._fit_direction_skip(cfg, "model", prepared)
    assert calls == [("model", cfg, "X", "y", "lc")]


def test_screen_prepares_the_training_block_closes(tiny_close_only_config, synthetic_bars, tmp_path):
    """NT-322 (3): the screen's prepared trial carries the training windows and the training block's last
    closes (what the hook above passes to the fit); mutation a5 stored the validation block's closes."""
    import neural_trade.experiments.screen as screen
    from neural_trade.data.processor import DataProcessor

    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    cfg = tiny_close_only_config.copy(CSV_PATH=str(csv), DIRECTION_SKIP_INIT="logistic",
                                      DIRECTION_SKIP_STANDARDIZE=True, DIRECTION_DEEP_ZERO_INIT=True)
    prepared = screen._prepare_trial_data(cfg, {})

    dp = DataProcessor(cfg)
    d, c = dp.load_and_prepare_data()
    reference = dp.prepare_datasets(d, c)
    closes = _training_block_closes(dp, c, d)
    np.testing.assert_array_equal(np.asarray(prepared.last_close_train), closes)
    np.testing.assert_array_equal(np.asarray(prepared.X_train), reference[0])
    np.testing.assert_array_equal(np.asarray(prepared.y_train), reference[8])
    assert not np.array_equal(np.resize(np.asarray(dp.val_block["last_close"]), closes.shape), closes)
