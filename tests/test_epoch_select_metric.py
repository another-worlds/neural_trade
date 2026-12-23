"""NT-103 (D-053): ``EPOCH_SELECT_METRIC`` chooses the served epoch on proper scores.

``proper_scores`` logs ``val_proper_scores = val_dir_loss / val_dir_loss(first epoch) + val_crps_loss /
val_crps_loss(first epoch)``. EarlyStopping, model_checkpoint and the served epoch follow it; ReduceLROnPlateau
stays on val_loss, and the default (``val_loss``, D-011) changes nothing. Every test here fails without NT-103.

NT-481 (the section at the end): under ``val_loss`` an epoch whose validation pass masked a value is not eligible to be
served or checkpointed, and when every epoch is masked the run falls back to the lowest val_loss and says so; a run
that fails on an unusable first epoch says so in status.json; a real fit's val_dir_loss and val_crps_loss are
recomputed from its validation batches.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from neural_trade.core.config import Config, epoch_select_key
from neural_trade.core.exceptions import InvalidConfigurationError

H = ("h0", "h1", "h2")
REPO = Path(__file__).resolve().parents[1]

# One scripted validation history, two different argmins: val_loss is lowest at epoch 2 (1-based), the proper
# scores at epoch 3. Epochs 4 to 6 are worse on both.
VAL_LOSS = [3.0, 1.0, 2.0, 2.5, 2.6, 2.7]
DIR = [2.0, 1.9, 1.5, 2.1, 2.2, 2.3]
CRPS = [4.0, 3.9, 3.2, 4.4, 4.5, 4.6]
PROPER = [d / DIR[0] + c / CRPS[0] for d, c in zip(DIR, CRPS)]      # [2.0, 1.925, 1.55, 2.15, 2.225, 2.3]
BEST = {"val_loss": 2, "proper_scores": 3}                          # 1-based


def _same(a, b) -> bool:
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


# ------------------------------------------------------------------ the field and Config.validate
def test_the_default_selects_on_val_loss_and_leaves_every_identity_unchanged():
    from neural_trade.experiments.scenario import config_hash, config_identity
    from neural_trade.training import preflight as pf

    base, proper = Config(), Config(EPOCH_SELECT_METRIC="proper_scores")
    assert base.EPOCH_SELECT_METRIC == "val_loss" and epoch_select_key(base) == "val_loss"
    # the resume / rescore identity of stored runs and scenarios: a field at its default is not in it
    assert "EPOCH_SELECT_METRIC" not in config_identity(base)
    assert config_identity(proper)["EPOCH_SELECT_METRIC"] == "proper_scores"
    assert config_hash(proper) != config_hash(base)                  # a proper_scores arm is its own cell
    # a stored config written before NT-103 reads back as val_loss and hashes as before
    stored = {k: v for k, v in base.to_dict().items() if k != "EPOCH_SELECT_METRIC"}
    old = Config.from_stored_dict(stored)
    assert old.EPOCH_SELECT_METRIC == "val_loss" and config_hash(old) == config_hash(base)
    # the training step never reads it: not in the LR band identity, not in the knob census or its cache key
    assert pf.lr_band_identity(proper) == pf.lr_band_identity(base)
    assert "EPOCH_SELECT_METRIC" in pf._NO_KEY and not Config.field_specs()["EPOCH_SELECT_METRIC"].is_knob


def test_epoch_select_key_reads_configs_stored_dicts_and_names():
    assert epoch_select_key(None) == epoch_select_key({}) == epoch_select_key("val_loss") == "val_loss"
    assert epoch_select_key({"EPOCH_SELECT_METRIC": "proper_scores"}) == "val_proper_scores"
    assert epoch_select_key(Config(EPOCH_SELECT_METRIC="proper_scores")) == "val_proper_scores"
    with pytest.raises(InvalidConfigurationError, match="EPOCH_SELECT_METRIC"):
        epoch_select_key("val_auc")


@pytest.mark.parametrize("value", ["val_auc", "proper", "", "VAL_LOSS"])
def test_validate_refuses_an_unknown_metric(value):
    with pytest.raises(InvalidConfigurationError, match="EPOCH_SELECT_METRIC"):
        Config(EPOCH_SELECT_METRIC=value)


def test_validate_refuses_focal_dice_under_proper_scores():
    Config(DIRECTION_LOSS="focal_dice")                              # allowed when selecting on val_loss
    with pytest.raises(InvalidConfigurationError, match="needs DIRECTION_LOSS 'bce'.*focal \\+ dice"):
        Config(EPOCH_SELECT_METRIC="proper_scores", DIRECTION_LOSS="focal_dice")


def test_validate_refuses_an_objective_not_known_to_log_both_scores():
    Config(LOSS_NAME="my_objective")                                 # registry keys are checked at load, not here
    with pytest.raises(InvalidConfigurationError, match="needs LOSS_NAME custom_loss or pnl_utility"):
        Config(EPOCH_SELECT_METRIC="proper_scores", LOSS_NAME="my_objective")
    Config(EPOCH_SELECT_METRIC="proper_scores", LOSS_NAME="pnl_utility")


def test_zero_loss_weights_are_accepted_because_both_scores_are_computed_whatever_their_weights(make_loss_model):
    """Criterion 5's example 'a zero direction or CRPS weight that skips the term': no weight skips either term.
    custom_loss returns the per-horizon direction BCE and CRPS before LAMBDA_DIR, LAMBDA_DIR_OUTER and LAMBDA_CRPS
    multiply them, and the validation diagnostics sum those fields unconditionally, so val_dir_loss and val_crps_loss
    are the same with the weights at 0 as at 1; only the total changes."""
    Config(EPOCH_SELECT_METRIC="proper_scores", LAMBDA_DIR=0.0, LAMBDA_DIR_OUTER=0.0, LAMBDA_CRPS=0.0,
           ABLATE_LAMBDAS=["LAMBDA_DIR", "LAMBDA_CRPS"])
    rng = np.random.default_rng(0)
    b = 64
    x = tf.constant(rng.normal(size=(b, 60)).astype(np.float32))
    y = tf.constant(rng.normal(size=(b, 3)).astype(np.float32))
    lc = tf.constant((110_000.0 + rng.normal(0.0, 500.0, size=(b, 1))).astype(np.float32))
    ext = tf.constant(rng.normal(0.0, 200.0, size=(b, 3)).astype(np.float32))
    heads = []
    for _ in H:
        heads += [tf.constant(rng.normal(size=(b, 1)).astype(np.float32)),
                  tf.constant(rng.uniform(0.05, 0.95, size=(b, 1)).astype(np.float32)),
                  tf.constant(rng.uniform(0.5, 2.0, size=(b, 1)).astype(np.float32))]
    m = make_loss_model(261.0, 3.2, config=Config(EPOCH_SELECT_METRIC="proper_scores"))
    out = {}
    for weight in (1.0, 0.0):
        m.lambda_dir = m.lambda_dir_outer = m.lambda_crps = weight
        out[weight] = m.custom_loss(x, y, tuple(heads), lc, ext)
    for h in H:
        for field in (f"dir_{h}", f"crps_{h}"):
            on, off = float(getattr(out[1.0], field)), float(getattr(out[0.0], field))
            assert on == off and math.isfinite(on) and on > 0.0, field
    assert float(out[1.0].total) != float(out[0.0].total)


# ------------------------------------------------------------------ the callback
def _epochs(cb, rows):
    """Feed ``rows`` (epoch logs) to ``cb`` as one fit; returns the logs as the later callbacks see them."""
    cb.on_train_begin()
    out = []
    for e, row in enumerate(rows):
        logs = dict(row)
        cb.on_epoch_end(e, logs)
        out.append(logs)
    return out


def test_the_score_is_each_component_over_its_first_epoch_value():
    from neural_trade.training.callbacks import ProperScores

    logs = _epochs(ProperScores(), [{"val_dir_loss": d, "val_crps_loss": c, "val_loss": v}
                                    for d, c, v in zip(DIR, CRPS, VAL_LOSS)])
    assert [r["val_proper_scores"] for r in logs] == PROPER and PROPER[0] == 2.0
    assert [r["val_loss"] for r in logs] == VAL_LOSS                 # nothing else in the logs changes
    assert int(np.argmin(PROPER)) + 1 == BEST["proper_scores"] != int(np.argmin(VAL_LOSS)) + 1 == BEST["val_loss"]


def test_the_normaliser_is_fixed_for_one_fit_and_set_again_by_the_next():
    from neural_trade.training.callbacks import ProperScores

    cb = ProperScores()
    first = _epochs(cb, [{"val_dir_loss": 2.0, "val_crps_loss": 4.0}, {"val_dir_loss": 1.0, "val_crps_loss": 4.0}])
    assert [r["val_proper_scores"] for r in first] == [2.0, 1.5] and cb.reference == {"val_dir_loss": 2.0,
                                                                                       "val_crps_loss": 4.0}
    # a second fit (a warm start trains a fresh fit) normalises by its own first epoch, never by the last fit's
    second = _epochs(cb, [{"val_dir_loss": 1.0, "val_crps_loss": 2.0}, {"val_dir_loss": 0.5, "val_crps_loss": 2.0}])
    assert [r["val_proper_scores"] for r in second] == [2.0, 1.5]


def test_the_score_adds_no_work_to_any_step():
    """Criterion 6 (D-018): the score is computed from the epoch logs only. Keras calls a callback per batch only when
    it overrides a batch hook, and ProperScores overrides none, so no training, validation or prediction step pays."""
    from neural_trade.training.callbacks import ProperScores

    cb = ProperScores()
    assert not (cb._implements_train_batch_hooks() or cb._implements_test_batch_hooks()
                or cb._implements_predict_batch_hooks())


@pytest.mark.parametrize("first, named", [
    ({"val_dir_loss": float("nan"), "val_crps_loss": 4.0}, "val_dir_loss = nan"),
    ({"val_dir_loss": 2.0, "val_crps_loss": float("inf")}, "val_crps_loss = inf"),
    ({"val_dir_loss": 0.0, "val_crps_loss": 4.0}, "val_dir_loss = 0.0"),
    ({"val_dir_loss": 2.0, "val_crps_loss": -1.0}, "val_crps_loss = -1.0"),
    ({"val_crps_loss": 4.0}, "val_dir_loss is not in the epoch logs"),
    ({"val_dir_loss": 2.0, "val_crps_loss": None}, "val_crps_loss = None"),
    ({"val_dir_loss": 2.0, "val_crps_loss": 4.0, "val_masked_head_dir_h1": 3.0}, "val_masked_head_dir_h1 = 3"),
    ({"val_dir_loss": 2.0, "val_crps_loss": 4.0, "val_masked_head_var_h2": 1.0}, "val_masked_head_var_h2 = 1"),
    ({"val_dir_loss": 2.0, "val_crps_loss": 4.0, "val_masked_dir_loss_h0": 2.0}, "val_masked_dir_loss_h0 = 2"),
    ({"val_dir_loss": 2.0, "val_crps_loss": 4.0, "val_masked_crps_loss": float("nan")}, "val_masked_crps_loss = nan"),
], ids=["nan", "inf", "zero", "negative", "missing", "none", "masked-dir-head", "masked-var-head",
        "masked-dir-term", "nan-counter"])
def test_an_unusable_first_epoch_fails_loudly_and_names_the_value(first, named):
    from neural_trade.training.callbacks import ProperScores, ProperScoresUnusable

    with pytest.raises(ProperScoresUnusable) as info:
        _epochs(ProperScores(), [first])
    text = str(info.value)
    assert "EPOCH_SELECT_METRIC 'proper_scores'" in text and "first epoch (epoch 1)" in text and named in text


def test_a_later_masked_or_incomplete_epoch_scores_nan_and_is_never_selected():
    from neural_trade.training.callbacks import ProperScores

    healthy = {"val_dir_loss": 1.0, "val_crps_loss": 2.0, "val_masked_head_dir_h0": 0.0, "val_masked_crps_loss": 0}
    rows = [{"val_dir_loss": 2.0, "val_crps_loss": 4.0, "val_masked_nll_h0": 7.0},   # a mask that feeds neither score
            dict(healthy, val_masked_head_price_h1=1.0),
            {"val_dir_loss": 0.1},                                                  # val_crps_loss missing
            dict(healthy, val_dir_loss=float("nan")),
            healthy]
    scores = [r["val_proper_scores"] for r in _epochs(ProperScores(), rows)]
    assert scores[0] == 2.0 and scores[4] == 1.0 and all(math.isnan(s) for s in scores[1:4])
    es = tf.keras.callbacks.EarlyStopping(monitor="val_proper_scores", mode="min")
    assert not es.monitor_op(float("nan"), 2.0)                     # NaN never improves the stopper's best
    assert int(np.nanargmin(scores)) == 4


# ------------------------------------------------------------------ the builders
def test_the_builders_monitor_the_selected_metric_and_reduce_lr_stays_on_val_loss():
    from neural_trade.registries.callbacks import build_callbacks
    from neural_trade.training.callbacks import TrainContext, build_early_stopping, build_model_checkpoint

    default, proper = Config(), Config(EPOCH_SELECT_METRIC="proper_scores")
    for cfg, key in ((default, "val_loss"), (proper, "val_proper_scores")):
        es, mc = build_early_stopping(cfg, None), build_model_checkpoint(cfg, None)
        assert es.monitor == mc.monitor == key
        assert es.monitor_op is np.less and mc.monitor_op is np.less
        assert es.patience == cfg.EARLY and es.restore_best_weights and mc.save_best_only and mc.save_weights_only
        (plateau,) = build_callbacks(cfg, TrainContext(), ["reduce_lr_on_plateau"])
        assert plateau.monitor == "val_loss" and plateau.patience == cfg.PATIENCE


# ------------------------------------------------------------------ every way a run ends (real Keras fit)
class _Script(tf.keras.callbacks.Callback):
    """Overwrite the validation numbers in the epoch logs before the selection reads them (the trainer's first
    callbacks run in this position)."""

    def on_epoch_end(self, epoch, logs=None):
        logs.update(val_loss=VAL_LOSS[epoch], val_dir_loss=DIR[epoch], val_crps_loss=CRPS[epoch])


class _Capture(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.weights = []

    def on_epoch_end(self, epoch, logs=None):
        self.weights.append([np.array(w, copy=True) for w in self.model.get_weights()])


class _StopDuring(tf.keras.callbacks.Callback):
    """The notebook's Stop: ``model.stop_training`` set from a batch callback in the middle of an epoch
    (notebook/session.py ``_SessionCallback.on_train_batch_end``)."""

    def __init__(self, epoch):
        super().__init__()
        self.at, self.epoch = epoch, None

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch

    def on_train_batch_end(self, batch, logs=None):
        if self.epoch == self.at:
            self.model.stop_training = True


def _model():
    tf.keras.utils.set_random_seed(0)
    m = tf.keras.Sequential([tf.keras.layers.Dense(4, activation="tanh", input_shape=(3,)), tf.keras.layers.Dense(1)])
    m.compile(optimizer=tf.keras.optimizers.SGD(0.05), loss="mse")
    return m


# path -> (EARLY, EPOCHS, the 0-based epoch in which the notebook's Stop is pressed, or None)
PATHS = {"the stopper fires": (2, 6, None), "the epoch cap": (50, 5, None), "the notebook's Stop": (50, 6, 3)}


@pytest.mark.parametrize("path", list(PATHS))
@pytest.mark.parametrize("metric", ["val_loss", "proper_scores"])
def test_each_setting_serves_and_checkpoints_its_own_argmin_however_the_run_ends(metric, path, tmp_path):
    from neural_trade.training.callbacks import ProperScores, build_early_stopping, build_model_checkpoint
    from neural_trade.training.trainer import _serve_best_weights

    early, epochs, stop_at = PATHS[path]
    cfg = Config(EARLY=early, EPOCHS=epochs, EPOCH_SELECT_METRIC=metric, MODEL_PATH=str(tmp_path / "best.weights.h5"))
    key = epoch_select_key(cfg)
    rng = np.random.default_rng(1)
    x, xv = rng.normal(size=(64, 3)).astype("float32"), rng.normal(size=(32, 3)).astype("float32")
    y, yv = x.sum(axis=1, keepdims=True), xv.sum(axis=1, keepdims=True)
    model, capture = _model(), _Capture()
    es, mc = build_early_stopping(cfg, None), build_model_checkpoint(cfg, None)
    cbs = ([_Script()] + ([ProperScores()] if key != "val_loss" else []) + [capture, es, mc]
           + ([_StopDuring(stop_at)] if stop_at is not None else []))
    history = model.fit(x, y, validation_data=(xv, yv), epochs=epochs, batch_size=16, verbose=0, callbacks=cbs)

    ran = len(history.history["val_loss"])
    if path == "the stopper fires":
        assert es.stopped_epoch > 0 and ran == BEST[metric] + early < epochs
    elif path == "the epoch cap":
        assert es.stopped_epoch == 0 and ran == epochs
    else:
        assert es.stopped_epoch == 0 and ran == stop_at + 1
    epoch, val_loss, source = _serve_best_weights(model, cbs, history, monitor=key)
    best, other = BEST[metric], BEST["proper_scores" if metric == "val_loss" else "val_loss"]
    assert epoch == best and val_loss == VAL_LOSS[best - 1]           # that epoch's validation loss, not the minimum
    assert _same(model.get_weights(), capture.weights[best - 1])
    assert not _same(model.get_weights(), capture.weights[other - 1])
    assert not _same(model.get_weights(), capture.weights[-1])
    if key == "val_loss":
        assert "val_proper_scores" not in history.history and source.startswith("best validation epoch, ")
    else:
        assert history.history["val_proper_scores"] == PROPER[:ran]
        assert source.startswith("best epoch by val_proper_scores, ")
    # the checkpoint file holds the served epoch's weights
    saved = tf.keras.models.clone_model(model)
    saved.build((None, 3))
    saved.load_weights(cfg.MODEL_PATH)
    assert _same(saved.get_weights(), capture.weights[best - 1])


# ------------------------------------------------------------------ _serve_best_weights on stub stoppers
class _StubModel:
    def __init__(self):
        self.set_to = None

    def set_weights(self, w):
        self.set_to = w


def _stopper(monitor, best_epoch, stopped_epoch, best):
    es = tf.keras.callbacks.EarlyStopping(monitor=monitor, restore_best_weights=True)
    es.best_weights, es.best_epoch, es.stopped_epoch, es.best = ["best"], best_epoch, stopped_epoch, best
    return es


def test_serve_best_weights_serves_the_stopper_that_watches_the_selection_metric():
    from neural_trade.training.trainer import _serve_best_weights

    hist = type("H", (), {"history": {"val_loss": VAL_LOSS[:4], "val_proper_scores": PROPER[:4]}})()
    by_loss, by_scores = _stopper("val_loss", 1, 0, 1.0), _stopper("val_proper_scores", 2, 0, PROPER[2])
    m = _StubModel()
    epoch, vl, source = _serve_best_weights(m, [by_loss, by_scores], hist, monitor="val_proper_scores")
    assert (epoch, vl, m.set_to) == (3, 2.0, ["best"])               # val_loss of epoch 3, not the stopper's best
    assert source == ("best epoch by val_proper_scores, restored after training (EarlyStopping did not stop the "
                      "run: 4 epochs ran)")
    m = _StubModel()      # the default ignores a stopper on another key, and its text is what it was before NT-103
    epoch, vl, source = _serve_best_weights(m, [by_scores, by_loss], hist)
    assert (epoch, vl) == (2, 1.0) and source == ("best validation epoch, restored after training (EarlyStopping did "
                                                  "not stop the run: 4 epochs ran)")
    epoch, vl, source = _serve_best_weights(_StubModel(), [by_loss], hist, monitor="val_proper_scores")
    assert (epoch, vl) == (4, 2.5) and source == "last epoch (no EarlyStopping restoring the best val_proper_scores)"
    assert _serve_best_weights(_StubModel(), [], hist)[2] == "last epoch (no EarlyStopping restoring the best val_loss)"
    fired = _stopper("val_proper_scores", 2, 4, PROPER[2])
    assert _serve_best_weights(_StubModel(), [fired], hist, monitor="val_proper_scores")[2] == (
        "best epoch by val_proper_scores, restored by EarlyStopping (stopped at epoch 5)")


# ------------------------------------------------------------------ the real trainer on the tiny setup
def _tiny_trainer_config(cfg, tmp_path, synthetic_bars, monkeypatch):
    """The tiny trainer setup of tests/test_served_epoch.py, on the synthetic bars.

    The monitor's thresholds file is named by its path in this checkout (NT-481). The default 'v2' resolves under the
    project root of the imported package (core.config.monitor_thresholds_file), and a copy of src/ alone, as a mutation
    run imports it (``-o pythonpath=<copy>/src``), has no configs/ there: the run failed reading that file, which read
    as a flake under load (QA of NT-103, F6). The file is the frozen v2, so the run is the same."""
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    cfg.CSV_PATH = str(csv)
    cfg.MAX_SEQUENCE_COUNT, cfg.BATCH_SIZE = 400, 32
    cfg.MONITOR_THRESHOLDS = str(REPO / "configs" / "monitor_thresholds_v2.yaml")
    return cfg


def test_the_trainer_serves_records_and_checkpoints_the_best_proper_scores_epoch(
        tf, tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    """The real ``train_and_evaluate`` on the tiny setup of tests/test_served_epoch.py. The validation numbers are
    scripted in the first callback's position, so the two argmins differ by construction; the real values the
    validation pass logged are checked to be there and usable."""
    import neural_trade.training.trainer as trainer_mod
    from neural_trade.experiments.run_context import RunContext
    from neural_trade.telemetry.epoch_logger import read_metrics

    cfg = _tiny_trainer_config(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch)
    cfg.EARLY = cfg.PATIENCE = 50                 # the run reaches the epoch cap: the trainer restores the best epoch
    cfg.CALLBACKS = ["model_checkpoint", "early_stopping"]     # any order: ProperScores runs before both
    cfg.EPOCH_SELECT_METRIC = "proper_scores"
    cfg.validate()
    ctx = RunContext.create(cfg, root=tmp_path / "runs")
    seen = []

    class Scripted(trainer_mod.LearningRateInEffect):      # the first callback of the trainer's list
        def on_epoch_end(self, epoch, logs=None):
            super().on_epoch_end(epoch, logs)
            seen.append({k: logs.get(k) for k in ("val_dir_loss", "val_crps_loss")})
            logs.update(val_loss=VAL_LOSS[epoch], val_dir_loss=DIR[epoch], val_crps_loss=CRPS[epoch])

    monkeypatch.setattr(trainer_mod, "LearningRateInEffect", Scripted)
    capture = _Capture()
    result = trainer_mod.train_and_evaluate(config=ctx.config, run_context=ctx, epochs=4, force=True,
                                            calibrate=False, fit_calibration=False, extra_callbacks=[capture])

    # the validation pass logged both scores, usable as normalisers
    assert len(seen) == 4 and all(isinstance(v, float) and math.isfinite(v) and v > 0 for r in seen for v in r.values())
    assert result.history.history["val_proper_scores"] == PROPER[:4]
    served = result.model.get_weights()
    assert len(capture.weights) == 4 and _same(served, capture.weights[2])           # epoch 3: the proper argmin
    assert not _same(served, capture.weights[1]) and not _same(served, capture.weights[3])
    assert (result.weights_epoch, result.weights_val_loss) == (3, 2.0)               # epoch 3's validation loss
    assert (result.weights_select_metric, result.weights_select_value) == ("proper_scores", PROPER[2])
    assert result.weights_source.startswith("best epoch by val_proper_scores, restored after training")
    for name in ("artifacts/meta.json", "status.json"):
        record = json.loads((ctx.run_dir / name).read_text(encoding="utf-8"))
        assert (record["weights_epoch"], record["weights_val_loss"]) == (3, 2.0), name
        assert (record["weights_select_metric"], record["weights_select_value"]) == ("proper_scores", PROPER[2]), name
        assert (record["val_masked_epochs"], record["weights_epoch_masked"]) == ([], False), name   # NT-481
    rows = read_metrics(ctx.run_dir / "metrics.jsonl")
    assert [r["val_proper_scores"] for r in rows] == PROPER[:4]
    # model_checkpoint wrote the served epoch's weights (the run context points MODEL_PATH into the run directory)
    checkpoint = ctx.config.MODEL_PATH
    assert Path(checkpoint).parent == ctx.run_dir and Path(checkpoint).is_file()
    result.model.load_weights(checkpoint)
    assert _same(result.model.get_weights(), served)


# ================================================================== NT-481: masked validation epochs
MASK = {"val_masked_head_dir_h1": 2.0}                                # a validation mask counter that fired
CLEAN = {"val_masked_head_dir_h1": 0.0, "val_masked_crps_loss": 0}     # logged, and nothing masked
# epoch 3 (1-based) reads lowest, but its validation pass masked a value: epoch 2 is the best eligible one
VAL_M = [3.0, 1.0, 0.5, 2.5, 2.6, 2.7]


class _EpochWeights:
    """A model stand-in for replaying a stopper: its weights are the number of the epoch being replayed."""

    def __init__(self):
        self.epoch, self.set_to, self.stop_training = None, None, False

    def get_weights(self):
        return [np.array(self.epoch)]

    def set_weights(self, weights):
        self.set_to = int(weights[0])


def _replay(cb, rows):
    """Feed ``rows`` (epoch logs) to the stopper ``cb`` as Keras's fit does, until it stops the run. Returns the
    stand-in model and the number of epochs run."""
    model, ran = _EpochWeights(), 0
    cb.set_model(model)
    cb.on_train_begin()
    for epoch, row in enumerate(rows):
        model.epoch, ran = epoch, epoch + 1
        cb.on_epoch_end(epoch, dict(row))
        if model.stop_training:
            break
    cb.on_train_end()
    return model, ran


def test_a_validation_mask_counter_that_fired_marks_its_epoch():
    from neural_trade.training.callbacks import masked_validation, masked_validation_epochs

    assert masked_validation({"val_loss": 1.0, **CLEAN, "masked_head_dir_h1": 5.0}) == {}   # a training counter
    assert masked_validation({"val_loss": 1.0, **CLEAN, **MASK}) == MASK
    assert set(masked_validation({"val_masked_total_loss": float("nan")})) == {"val_masked_total_loss"}
    assert masked_validation(None) == {}
    hist = type("H", (), {"history": {"val_loss": [1.0, 2.0, 3.0], "val_masked_head_dir_h1": [0.0, 2.0, 0.0],
                                      "val_masked_crps_loss": [0.0, 0.0, float("nan")],
                                      "masked_dir_loss": [9.0, 9.0, 9.0]}})()
    assert masked_validation_epochs(hist) == [2, 3]
    assert masked_validation_epochs(type("H", (), {"history": {"val_loss": [1.0]}})()) == []
    assert masked_validation_epochs(None) == []


def test_a_masked_epoch_is_never_the_best_and_patience_counts_it_as_no_improvement():
    from neural_trade.training.callbacks import MaskAwareEarlyStopping

    rows = [{"val_loss": 3.0, **CLEAN}, {"val_loss": 1.0, **CLEAN}, {"val_loss": 0.5, **CLEAN, **MASK},
            {"val_loss": 0.4, **CLEAN, **MASK}, {"val_loss": 2.0, **CLEAN}]
    plain = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    model, ran = _replay(plain, rows)
    assert (plain.best_epoch, plain.stopped_epoch, ran, model.set_to) == (3, 0, 5, None)   # before: the masked 0.4
    aware = MaskAwareEarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    model, ran = _replay(aware, rows)
    assert (aware.best_epoch, aware.best, aware.stopped_epoch, ran, model.set_to) == (1, 1.0, 3, 4, 1)
    assert aware.masked_epochs == [2, 3] and not aware.fallback and int(aware.best_weights[0]) == 1


@pytest.mark.parametrize("patience, stopped, ran, set_to", [(3, 2, 3, 1), (50, 0, 5, None)],
                         ids=["the stopper fires", "the epoch cap"])
def test_when_every_epoch_is_masked_the_lowest_val_loss_is_kept_and_the_fallback_is_said(patience, stopped, ran,
                                                                                         set_to):
    from neural_trade.training.callbacks import MaskAwareEarlyStopping
    from neural_trade.training.trainer import _serve_best_weights

    rows = [{"val_loss": v, **MASK} for v in (3.0, 1.0, 2.0, 2.5, 2.6)]
    es = MaskAwareEarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    model, n = _replay(es, rows)
    assert (es.best_epoch, es.best, es.stopped_epoch, n, model.set_to) == (1, 1.0, stopped, ran, set_to)
    assert es.fallback and es.masked_epochs == list(range(ran)) and int(es.best_weights[0]) == 1
    hist = type("H", (), {"history": {"val_loss": [r["val_loss"] for r in rows[:ran]],
                                      "val_masked_head_dir_h1": [2.0] * ran}})()
    served = _StubModel()
    epoch, val_loss, source = _serve_best_weights(served, [es], hist)
    assert (epoch, val_loss) == (2, 1.0) and served.set_to is (None if stopped else es.best_weights)
    assert source.endswith("; no epoch's validation pass was free of masked values, so the lowest val_loss is "
                           "served, a masked epoch (NT-481)")


HEALTHY = sorted(p for p in (REPO / "tests" / "fixtures" / "nt038_healthy").iterdir() if p.is_dir())


@pytest.mark.parametrize("run", HEALTHY, ids=lambda p: p.name)
def test_a_stored_run_without_a_masked_epoch_keeps_its_served_epoch(run):
    """Seven stored healthy runs (four log the mask counters, three predate them): the stored history replayed
    through Keras's EarlyStopping and through the mask-aware one gives the same best and stopped epochs, epochs run,
    best value and restored weights, and that best epoch is the one the run served."""
    import yaml
    from neural_trade.telemetry.epoch_logger import read_metrics
    from neural_trade.training.callbacks import MaskAwareEarlyStopping, masked_validation

    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    served = json.loads((run / "status.json").read_text(encoding="utf-8"))["weights_epoch"]
    rows = [r for r in read_metrics(run / "metrics.jsonl") if "val_loss" in r]
    assert "early_stopping" in cfg["CALLBACKS"] and not any(masked_validation(r) for r in rows)
    out = {}
    for name, cls in (("plain", tf.keras.callbacks.EarlyStopping), ("aware", MaskAwareEarlyStopping)):
        es = cls(monitor="val_loss", patience=cfg["EARLY"], restore_best_weights=True)
        model, ran = _replay(es, rows)
        out[name] = (es.best_epoch, es.stopped_epoch, ran, es.best, model.set_to, int(es.best_weights[0]))
    assert out["aware"] == out["plain"] and out["plain"][0] == served - 1 and out["plain"][2] == len(rows)
    # the same history with the served epoch's validation pass masked serves another epoch
    rows[served - 1] = dict(rows[served - 1], **MASK)
    es = MaskAwareEarlyStopping(monitor="val_loss", patience=cfg["EARLY"], restore_best_weights=True)
    _replay(es, rows)
    assert es.best_epoch != served - 1 and es.masked_epochs == [served - 1] and not es.fallback


class _ScriptMasked(tf.keras.callbacks.Callback):
    """Scripted validation losses and one mask counter (fired on the 0-based epochs in ``masked``), in the position
    of the trainer's first callback."""

    def __init__(self, values, masked):
        super().__init__()
        self.values, self.masked = values, set(masked)

    def on_epoch_end(self, epoch, logs=None):
        logs.update(val_loss=self.values[epoch], val_masked_head_dir_h1=2.0 if epoch in self.masked else 0.0)


def _fit(model, cbs, epochs):
    rng = np.random.default_rng(1)
    x, xv = rng.normal(size=(64, 3)).astype("float32"), rng.normal(size=(32, 3)).astype("float32")
    y, yv = x.sum(axis=1, keepdims=True), xv.sum(axis=1, keepdims=True)
    return model.fit(x, y, validation_data=(xv, yv), epochs=epochs, batch_size=16, verbose=0, callbacks=cbs,
                     shuffle=False)


def _checkpoint(model, path):
    saved = tf.keras.models.clone_model(model)
    saved.build((None, 3))
    saved.load_weights(path)
    return saved.get_weights()


@pytest.mark.parametrize("path", list(PATHS))
def test_a_masked_validation_epoch_is_neither_served_nor_checkpointed_however_the_run_ends(path, tmp_path):
    from neural_trade.training.callbacks import build_early_stopping, build_model_checkpoint, masked_validation_epochs
    from neural_trade.training.trainer import _serve_best_weights

    early, epochs, stop_at = PATHS[path]
    cfg = Config(EARLY=early, EPOCHS=epochs, MODEL_PATH=str(tmp_path / "best.weights.h5"))
    model, capture = _model(), _Capture()
    es, mc = build_early_stopping(cfg, None), build_model_checkpoint(cfg, None)
    cbs = ([_ScriptMasked(VAL_M, {2}), capture, es, mc]
           + ([_StopDuring(stop_at)] if stop_at is not None else []))
    history = _fit(model, cbs, epochs)

    ran = len(history.history["val_loss"])
    assert ran == {"the stopper fires": 4, "the epoch cap": 5, "the notebook's Stop": 4}[path]
    assert masked_validation_epochs(history) == [3] and es.masked_epochs == [2] and not es.fallback
    assert int(np.argmin(VAL_M[:ran])) == 2                          # Keras's own rule would serve epoch 3
    epoch, val_loss, source = _serve_best_weights(model, cbs, history)
    assert (epoch, val_loss) == (2, 1.0) and "NT-481" not in source
    assert _same(model.get_weights(), capture.weights[1]) and not _same(model.get_weights(), capture.weights[2])
    assert _same(_checkpoint(model, cfg.MODEL_PATH), capture.weights[1])


def test_when_every_validation_pass_is_masked_the_lowest_epoch_is_served_checkpointed_and_named(tmp_path):
    from neural_trade.training.callbacks import build_early_stopping, build_model_checkpoint
    from neural_trade.training.trainer import _serve_best_weights

    cfg = Config(EARLY=50, EPOCHS=5, MODEL_PATH=str(tmp_path / "best.weights.h5"))
    model, capture = _model(), _Capture()
    es, mc = build_early_stopping(cfg, None), build_model_checkpoint(cfg, None)
    cbs = [_ScriptMasked(VAL_M, range(6)), capture, es, mc]
    history = _fit(model, cbs, 5)
    epoch, val_loss, source = _serve_best_weights(model, cbs, history)
    assert (epoch, val_loss) == (3, 0.5) and es.fallback and source.endswith("a masked epoch (NT-481)")
    assert _same(model.get_weights(), capture.weights[2])
    assert _same(_checkpoint(model, cfg.MODEL_PATH), capture.weights[2])


@pytest.mark.parametrize("path", list(PATHS))
def test_without_a_masked_epoch_the_mask_aware_callbacks_change_nothing(path, tmp_path):
    """Keras's own EarlyStopping and ModelCheckpoint against the builders' mask-aware ones, on the same seeded fit with
    every mask counter logged at 0: the same history, best and stopped epochs, served weights and checkpoint."""
    from neural_trade.training.callbacks import (MaskAwareEarlyStopping, MaskAwareModelCheckpoint,
                                                 build_early_stopping, build_model_checkpoint)
    from neural_trade.training.trainer import _serve_best_weights

    early, epochs, stop_at = PATHS[path]
    runs = {}
    for name in ("plain", "aware"):
        cfg = Config(EARLY=early, EPOCHS=epochs, MODEL_PATH=str(tmp_path / f"{name}.weights.h5"))
        if name == "plain":
            es = tf.keras.callbacks.EarlyStopping(patience=early, restore_best_weights=True, monitor="val_loss")
            mc = tf.keras.callbacks.ModelCheckpoint(cfg.MODEL_PATH, save_best_only=True, save_weights_only=True,
                                                    monitor="val_loss")
        else:
            es, mc = build_early_stopping(cfg, None), build_model_checkpoint(cfg, None)
            assert isinstance(es, MaskAwareEarlyStopping) and isinstance(mc, MaskAwareModelCheckpoint)
        model, capture = _model(), _Capture()
        cbs = ([_ScriptMasked(VAL_LOSS, ()), capture, es, mc]
               + ([_StopDuring(stop_at)] if stop_at is not None else []))
        history = _fit(model, cbs, epochs)
        served = _serve_best_weights(model, cbs, history)
        runs[name] = (history.history, es.best_epoch, es.stopped_epoch, served, model.get_weights(),
                      _checkpoint(model, cfg.MODEL_PATH), capture.weights)
    plain, aware = runs["plain"], runs["aware"]
    assert plain[0] == aware[0] and plain[1:4] == aware[1:4] and plain[3][0] == BEST["val_loss"]
    assert _same(plain[4], aware[4]) and _same(plain[5], aware[5])
    assert len(plain[6]) == len(aware[6]) and all(_same(a, b) for a, b in zip(plain[6], aware[6]))


def test_the_recorded_value_is_the_selection_metric_at_the_served_epoch():
    from neural_trade.training.trainer import _selected_value

    hist = type("H", (), {"history": {"val_loss": VAL_LOSS[:4], "val_proper_scores": PROPER[:4]}})()
    assert _selected_value("val_loss", hist, 2, 1.0) == 1.0
    assert _selected_value("val_proper_scores", hist, 3, 2.0) == PROPER[2]
    assert _selected_value("val_proper_scores", hist, None, None) is None


# ------------------------------------------------------------------ NT-481 in the real trainer
def _recomputed_scores(model, val_ds, cfg):
    """``val_dir_loss`` and ``val_crps_loss`` of ``model`` over ``val_ds``, recomputed in NumPy from the loss's formulas
    (losses/functions.py). Direction: the labels of metrics.tf_direction.direction_labels_tf (|return| above
    DIR_DEADBAND_BPS, computed in float32 as the graph does, so a row at the band's edge falls on the same side), the
    BCE with P(up) clipped to the float32 [1e-7, 1 - 1e-7], the masked mean per horizon, summed over the horizons. CRPS:
    crps_gaussian_loss of the variance head floored at VAR_FLOOR, each row cut to [0, 100], the mean per horizon,
    summed. Each batch is weighted by its size, as the epoch's step means are (CustomTrainModel._update_diagnostics)."""
    from scipy.special import erf

    f32 = np.float32
    scale, mean = f32(model.pred_scale.numpy()), f32(model.pred_mean.numpy())
    deadband = f32(cfg.DIR_DEADBAND_BPS) / f32(10000.0)
    n = model.n_horizons
    dir_sum = crps_sum = weight = 0.0
    for batch in val_ds:
        x, y, last_close = batch[0], batch[1].numpy(), batch[2].numpy().reshape(-1)
        heads = [np.asarray(h) for h in model(x, training=False)[:3 * n]]
        rows = y.shape[0]
        dir_b = crps_b = 0.0
        for i in range(n):
            price, prob, var = (heads[3 * i + k].reshape(-1).astype(np.float64) for k in range(3))
            ret = (y[:, i].astype(f32) * scale + mean) / (last_close.astype(f32) + f32(1e-8))
            mask, up = (np.abs(ret) > deadband).astype(np.float64), (ret > deadband).astype(np.float64)
            p = np.clip(prob, float(f32(1e-7)), float(f32(1.0 - 1e-7)))          # the graph's float32 bounds
            bce = -(up * np.log(p) + (1.0 - up) * np.log(1.0 - p))
            dir_b += float((bce * mask).sum() / (mask.sum() + 1e-8))
            sigma = np.sqrt(np.maximum(np.maximum(var, float(f32(cfg.VAR_FLOOR))), 1e-8))
            omega = (y[:, i].astype(np.float64) - price) / (sigma + 1e-8)
            crps = sigma * (omega * (2.0 * 0.5 * (1.0 + erf(omega / np.sqrt(2.0))) - 1.0)
                            + 2.0 * np.exp(-0.5 * omega ** 2) / np.sqrt(2.0 * np.pi) - 1.0 / np.sqrt(np.pi))
            crps_b += float(np.clip(crps, 0.0, 100.0).mean())
        dir_sum, crps_sum, weight = dir_sum + rows * dir_b, crps_sum + rows * crps_b, weight + rows
    return dir_sum / weight, crps_sum / weight


def _capture_val_ds(monkeypatch, trainer_mod):
    seen = {}
    real = trainer_mod.create_datasets

    def create_datasets(*args, **kwargs):
        seen["train"], seen["val"] = real(*args, **kwargs)
        return seen["train"], seen["val"]

    monkeypatch.setattr(trainer_mod, "create_datasets", create_datasets)
    return seen


def test_the_trainer_does_not_serve_a_masked_validation_epoch_and_its_scores_recompute(
        tf, tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    """The real trainer under the default selection (val_loss): epoch 3's validation pass is scripted to have masked a
    value and to read lowest, so epoch 2 is served, checkpointed and recorded with the masked epoch. The served epoch's
    logged val_dir_loss and val_crps_loss (not scripted) are recomputed from the validation batches (NT-481 point 5)."""
    import neural_trade.training.trainer as trainer_mod
    from neural_trade.experiments.run_context import RunContext

    cfg = _tiny_trainer_config(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch)
    cfg.EARLY = cfg.PATIENCE = 50
    cfg.CALLBACKS = ["model_checkpoint", "early_stopping"]
    cfg.validate()
    ctx = RunContext.create(cfg, root=tmp_path / "runs")

    class Scripted(trainer_mod.LearningRateInEffect):      # the first callback of the trainer's list
        def on_epoch_end(self, epoch, logs=None):
            super().on_epoch_end(epoch, logs)
            logs.update(val_loss=VAL_M[epoch], val_masked_head_dir_h1=2.0 if epoch == 2 else 0.0)

    monkeypatch.setattr(trainer_mod, "LearningRateInEffect", Scripted)
    seen, capture = _capture_val_ds(monkeypatch, trainer_mod), _Capture()
    result = trainer_mod.train_and_evaluate(config=ctx.config, run_context=ctx, epochs=4, force=True,
                                            calibrate=False, fit_calibration=False, extra_callbacks=[capture])

    assert (result.weights_epoch, result.weights_val_loss) == (2, 1.0)
    assert (result.val_masked_epochs, result.weights_epoch_masked) == ([3], False)
    assert "NT-481" not in result.weights_source
    served = result.model.get_weights()
    assert _same(served, capture.weights[1]) and not _same(served, capture.weights[2])
    for name in ("artifacts/meta.json", "status.json"):
        record = json.loads((ctx.run_dir / name).read_text(encoding="utf-8"))
        assert (record["weights_epoch"], record["val_masked_epochs"], record["weights_epoch_masked"]) == (2, [3], False)
    result.model.load_weights(ctx.config.MODEL_PATH)
    assert _same(result.model.get_weights(), served)
    logged = result.history.history
    want = (logged["val_dir_loss"][1], logged["val_crps_loss"][1])
    assert _recomputed_scores(result.model, seen["val"], ctx.config) == pytest.approx(want, rel=1e-5)


def test_zero_direction_and_crps_weights_train_under_calibration_and_their_scores_recompute(
        tf, tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    """LAMBDA_DIR and LAMBDA_CRPS at 0 with the calibration pass on (the default): both stay 0 (NT-481 point 6; the
    pass used to lift LAMBDA_DIR to CALIB_LAMBDA_MIN and the preflight then blocked the run), the run trains, and the
    served epoch's val_dir_loss and val_crps_loss, logged whatever the weights, are recomputed from the validation
    batches (point 5)."""
    import neural_trade.training.trainer as trainer_mod
    from neural_trade.experiments.run_context import RunContext

    cfg = _tiny_trainer_config(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch)
    cfg.LAMBDA_DIR = cfg.LAMBDA_CRPS = 0.0
    cfg.validate()
    ctx = RunContext.create(cfg, root=tmp_path / "runs")
    seen = _capture_val_ds(monkeypatch, trainer_mod)
    result = trainer_mod.train_and_evaluate(config=ctx.config, run_context=ctx, epochs=2, force=True,
                                            calibrate=True, fit_calibration=False)

    cal = result.calibration_lambdas
    assert cal is not None and not cal.get("calib_failed")
    assert cal["lambda_dir"] == cal["lambda_crps"] == 0.0
    assert float(result.model.lambda_dir) == float(result.model.lambda_crps) == 0.0
    assert result.weights_epoch is not None and result.weights_epoch_masked is False
    logged = result.history.history
    e = result.weights_epoch - 1
    want = (logged["val_dir_loss"][e], logged["val_crps_loss"][e])
    assert all(math.isfinite(v) and v > 0 for v in want)
    assert _recomputed_scores(result.model, seen["val"], ctx.config) == pytest.approx(want, rel=1e-5)


def test_a_run_that_fails_on_an_unusable_first_epoch_says_so_in_its_status(
        tf, tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    """A notebook or CLI run directory has only status.json (the engine also writes result.json): a run that stops
    because proper_scores has no usable first epoch records there that it failed, and why."""
    import neural_trade.training.trainer as trainer_mod
    from neural_trade.experiments.run_context import RunContext
    from neural_trade.training.callbacks import ProperScoresUnusable

    cfg = _tiny_trainer_config(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch)
    cfg.CALLBACKS = ["model_checkpoint", "early_stopping"]
    cfg.EPOCH_SELECT_METRIC = "proper_scores"
    cfg.validate()
    ctx = RunContext.create(cfg, root=tmp_path / "runs")

    class Scripted(trainer_mod.LearningRateInEffect):
        def on_epoch_end(self, epoch, logs=None):
            super().on_epoch_end(epoch, logs)
            logs.update(val_dir_loss=float("nan"))

    monkeypatch.setattr(trainer_mod, "LearningRateInEffect", Scripted)
    with pytest.raises(ProperScoresUnusable) as info:
        trainer_mod.train_and_evaluate(config=ctx.config, run_context=ctx, epochs=1, force=True, calibrate=False,
                                       fit_calibration=False)
    status = json.loads((ctx.run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["failed"] is True and status["done"] is False
    assert status["error"] == {"type": "ProperScoresUnusable", "message": str(info.value)}
    assert "val_dir_loss = nan" in status["error"]["message"]
