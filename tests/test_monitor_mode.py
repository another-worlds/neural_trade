"""NT-334: a per-run switch for the training monitor (``Config.MONITOR_MODE``: on / soft / off).

``on`` (the default) keeps NT-327's behaviour exactly: v1's hard alarms stop the run. ``soft`` records the same alarm
(severity soft, the detail says it was hard) and never stops the run. ``off`` builds no monitor at all. The run records
the mode in ``monitor.json`` and ``status.json``; a stored config without the key behaves as ``on``; a scenario arm
sets the field like any other override. The frozen ``configs/monitor_thresholds_v1.yaml`` is not touched.
"""
from __future__ import annotations

import copy
import functools
import json

import pytest

from neural_trade.core.config import Config
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.telemetry.alarms import ALARMS_FILE, HARD, SOFT, read_alarms
from neural_trade.training.monitor import (
    DEFAULT_MONITOR_MODE, MONITOR_MODES, HardAlarmError, MonitorCore, Thresholds, TrainingMonitor, build_monitor,
    load_thresholds, monitor_mode_of,
)

#: one hard detector that a diverging run trips quickly (the same set as test_training_monitor's divergence run)
DIVERGENCE = {"enabled": True, "every_steps": 1, "probe_samples": 32, "detectors": {
    "divergence": {"severity": "hard", "op": "gt", "threshold": 5.0,
                   "params": {"warmup_windows": 3, "consecutive": 2}}}}


# ------------------------------------------------------------------------------- the field
def test_the_default_is_on_and_the_modes_are_on_soft_off():
    assert Config().MONITOR_MODE == "on" == DEFAULT_MONITOR_MODE
    assert MONITOR_MODES == ("on", "soft", "off")


@pytest.mark.parametrize("bad", ["maybe", "ON", "", "hard"])
def test_validate_refuses_any_other_value(bad):
    cfg = Config()
    cfg.MONITOR_MODE = bad
    with pytest.raises(InvalidConfigurationError, match="MONITOR_MODE"):
        cfg.validate()


@pytest.mark.parametrize("mode", ["on", "soft", "off"])
def test_validate_accepts_each_mode(mode):
    cfg = Config()
    cfg.MONITOR_MODE = mode
    cfg.validate()


def test_a_stored_config_without_the_key_behaves_as_on():
    """No STORED_CONFIG_FILL row is needed: the default did not change, so a stored config without the key reads as
    'on' and builds the same monitor a run before NT-334 got."""
    from neural_trade.core.config import STORED_CONFIG_FILL

    assert "MONITOR_MODE" not in STORED_CONFIG_FILL
    d = Config().to_dict()
    d.pop("MONITOR_MODE")
    for cfg in (Config.from_stored_dict(d), Config.from_dict(d)):
        assert cfg.MONITOR_MODE == "on"
    m = build_monitor(cfg)
    assert isinstance(m, TrainingMonitor) and m.mode == "on"
    assert m.thresholds.sha256 == load_thresholds().sha256
    # an object without the field at all (the trainer's getattr path) is 'on' too
    assert monitor_mode_of(object()) == "on" and monitor_mode_of(None) == "on"


def test_monitor_mode_of_refuses_an_unknown_value():
    cfg = Config()
    cfg.MONITOR_MODE = "maybe"
    with pytest.raises(ValueError, match="MONITOR_MODE"):
        monitor_mode_of(cfg)


def test_off_builds_no_monitor_and_loads_no_thresholds(monkeypatch):
    import neural_trade.training.monitor as mon

    def boom(*a, **k):
        raise AssertionError("MONITOR_MODE off must not load the thresholds file")

    monkeypatch.setattr(mon, "load_thresholds", boom)
    cfg = Config()
    cfg.MONITOR_MODE = "off"
    assert build_monitor(cfg) is None


def test_soft_builds_the_same_monitor_with_the_soft_mode():
    cfg = Config()
    cfg.MONITOR_MODE = "soft"
    m = build_monitor(cfg)
    assert isinstance(m, TrainingMonitor) and m.mode == "soft"
    assert m.thresholds.sha256 == load_thresholds().sha256       # the same frozen file (the default, NT-333)


def test_the_monitor_refuses_off_or_an_unknown_mode_directly():
    th = Thresholds(data=DIVERGENCE, sha256="t")
    for bad in ("off", "maybe"):
        with pytest.raises(ValueError):
            MonitorCore(th, mode=bad)
        with pytest.raises(ValueError):
            TrainingMonitor(None, thresholds=th, mode=bad)


def test_a_scenario_arm_sets_the_mode_like_any_override():
    from neural_trade.experiments.scenario import Scenario, ScenarioError

    spec = {"schema_version": 1, "name": "modes", "variants": {"control": {}, "soft": {"MONITOR_MODE": "soft"},
                                                                 "off": {"MONITOR_MODE": "off"}},
            "folds": [-1], "seeds": [0], "strategy": {"name": "calibrated_quantile", "params": {}}}
    modes = {cell.configuration.name: cfg.MONITOR_MODE for cell, cfg in Scenario.from_dict(spec).validate()}
    assert modes == {"control": "on", "soft": "soft", "off": "off"}
    bad = copy.deepcopy(spec)
    bad["variants"]["soft"]["MONITOR_MODE"] = "maybe"
    with pytest.raises((ScenarioError, InvalidConfigurationError), match="MONITOR_MODE"):
        Scenario.from_dict(bad).validate()


# ------------------------------------------------------------------------------- the core, no TensorFlow training
def _diverge(core: MonitorCore):
    for i, loss in enumerate([1.0, 1.0, 1.0, 1.0, 50.0, 50.0, 50.0], start=1):
        core.observe_window_loss(i, loss)


def test_on_a_hard_alarm_stops_exactly_as_before():
    core = MonitorCore(Thresholds(data=DIVERGENCE, sha256="t"))
    assert core.mode == "on"
    with pytest.raises(HardAlarmError) as ei:
        _diverge(core)
    assert ei.value.detector == "divergence" and ei.value.alarm.severity == HARD
    assert "recorded as soft" not in ei.value.alarm.detail


def test_soft_records_the_same_alarm_and_does_not_stop():
    on = MonitorCore(Thresholds(data=DIVERGENCE, sha256="t"))
    with pytest.raises(HardAlarmError) as ei:
        _diverge(on)
    soft = MonitorCore(Thresholds(data=DIVERGENCE, sha256="t"), mode="soft")
    _diverge(soft)                                         # no exception
    rec = [a for a in soft.log.alarms if a.detector == "divergence"]
    assert rec, "the soft mode must still record the alarm"
    first, hard = rec[0], ei.value.alarm
    assert (first.step, first.value, first.threshold, first.op, first.cause, first.check) == (
        hard.step, hard.value, hard.threshold, hard.op, hard.cause, hard.check)
    assert first.severity == SOFT and "hard in the thresholds file" in first.detail
    assert soft.fired["divergence"] == SOFT


def test_soft_leaves_soft_detectors_as_they_are():
    data = {"enabled": True, "every_steps": 1, "detectors": {
        "loss_spike": {"severity": "soft", "op": "gt", "threshold": 3.0, "params": {"window": 20, "min_points": 8}}}}
    on, soft = MonitorCore(Thresholds(data=data, sha256="t")), MonitorCore(Thresholds(data=data, sha256="t"), mode="soft")
    for core in (on, soft):
        for i in range(1, 12):
            core.observe_window_loss(i, 1.0)
        core.observe_window_loss(12, 10.0)
    a, b = on.log.alarms[-1], soft.log.alarms[-1]
    assert a.severity == b.severity == SOFT and a.detail == b.detail and a.value == b.value


# ------------------------------------------------------------------------------- real tiny trainings
def _patch_thresholds(monkeypatch, data, holder=None):
    """The trainer's real ``build_monitor`` (so the mode comes from the Config), with a small thresholds set."""
    import neural_trade.training.trainer as trainer_mod

    real = functools.partial(build_monitor, thresholds=Thresholds(data=data, sha256="test"))

    def build(*a, **k):
        m = real(*a, **k)
        if holder is not None:
            holder.append(m)
        return m

    monkeypatch.setattr(trainer_mod, "build_monitor", build)


def _tiny_run(cfg, tmp_path, synthetic_bars, monkeypatch, *, epochs=3, extra=None, **cfg_kw):
    import neural_trade.training.trainer as trainer_mod
    from neural_trade.experiments.run_context import RunContext

    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    cfg.CSV_PATH = str(csv)
    cfg.MAX_SEQUENCE_COUNT, cfg.BATCH_SIZE = 400, 32
    cfg.EARLY = cfg.PATIENCE = 50
    cfg.CALLBACKS = ["early_stopping", "model_checkpoint"]
    for k, v in cfg_kw.items():
        setattr(cfg, k, v)
    ctx = RunContext.create(cfg, root=tmp_path / "runs")
    res = trainer_mod.train_and_evaluate(config=ctx.config, run_context=ctx, epochs=epochs, force=True,
                                         calibrate=False, fit_calibration=False, extra_callbacks=extra)
    return ctx, res


class _Corrupt(__import__("tensorflow").keras.callbacks.Callback):
    """Fault injection: scale every weight at one batch (what a diverging optimiser does)."""

    def __init__(self, at_batch, factor):
        super().__init__()
        self.at, self.factor, self.n = at_batch, factor, 0

    def on_train_batch_begin(self, batch, logs=None):
        self.n += 1
        if self.n == self.at:
            self.model.set_weights([w * self.factor for w in self.model.get_weights()])


def _status(run_dir):
    return json.loads((run_dir / "status.json").read_text(encoding="utf-8"))


def test_on_a_diverging_run_is_stopped_and_records_the_mode(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    _patch_thresholds(monkeypatch, DIVERGENCE)
    assert tiny_close_only_config.MONITOR_MODE == "on"
    with pytest.raises(HardAlarmError) as ei:
        _tiny_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, epochs=4,
                  extra=[_Corrupt(at_batch=6, factor=1e3)])
    assert ei.value.detector == "divergence"
    run_dir = next((tmp_path / "runs").rglob(ALARMS_FILE)).parent
    assert read_alarms(run_dir)[-1]["severity"] == "hard"
    assert json.loads((run_dir / "monitor.json").read_text(encoding="utf-8"))["mode"] == "on"
    assert _status(run_dir)["monitor_mode"] == "on"


def test_soft_the_same_diverging_run_records_the_alarm_and_finishes(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    _patch_thresholds(monkeypatch, DIVERGENCE)
    ctx, res = _tiny_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, epochs=4,
                         extra=[_Corrupt(at_batch=6, factor=1e3)], MONITOR_MODE="soft")
    assert res is not None
    recs = [r for r in read_alarms(ctx.run_dir) if r["detector"] == "divergence"]
    assert recs and all(r["severity"] == "soft" for r in recs)
    assert "hard in the thresholds file" in recs[0]["detail"] and recs[0]["step"] >= 6
    assert not [r for r in read_alarms(ctx.run_dir) if r["severity"] == "hard"]
    assert json.loads((ctx.run_dir / "monitor.json").read_text(encoding="utf-8"))["mode"] == "soft"
    st = _status(ctx.run_dir)
    assert st["monitor_mode"] == "soft" and st["epochs_completed"] == 4


def test_off_runs_no_detector_and_records_the_mode(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    import tensorflow as tf

    holder: list = []
    _patch_thresholds(monkeypatch, DIVERGENCE, holder)
    seen: list = []
    orig = tf.keras.Model.fit

    def fit(self, *a, callbacks=None, **k):
        seen.extend(callbacks or [])
        return orig(self, *a, callbacks=callbacks, **k)

    monkeypatch.setattr(tf.keras.Model, "fit", fit)
    ctx, res = _tiny_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, epochs=3,
                         extra=[_Corrupt(at_batch=6, factor=1e3)], MONITOR_MODE="off")
    assert holder == [None]
    assert seen and not any(isinstance(c, TrainingMonitor) for c in seen)
    assert not (ctx.run_dir / ALARMS_FILE).exists() and not (ctx.run_dir / "monitor.json").exists()
    assert _status(ctx.run_dir)["monitor_mode"] == "off"
    assert res is not None and _status(ctx.run_dir)["epochs_completed"] == 3


# ------------------------------------------------------------------------------- the Callbacks registry entry
def test_the_registry_entry_follows_the_mode():
    from neural_trade.registries.callbacks import build_callbacks
    from neural_trade.training.callbacks import TrainContext

    ctx = TrainContext(model=None, indicator_layer=None, run_dir=None, run_id=None)
    for mode, want in (("on", "on"), ("soft", "soft"), ("off", None)):
        cfg = Config()
        cfg.MONITOR_MODE = mode
        made = build_callbacks(cfg, ctx, ["training_monitor"])          # 'off' is skipped, not refused
        mons = [c for c in made if isinstance(c, TrainingMonitor)]
        assert [m.mode for m in mons] == ([want] if want else [])


def _registry_run(cfg, tmp_path, synthetic_bars, monkeypatch, mode, holder):
    """A tiny run with ``training_monitor`` in Config.CALLBACKS (the registry path); the trainer then adds no monitor
    of its own (it skips one when a TrainingMonitor is already in the list). The registry's monitor loads the real
    thresholds file, so it is given the small divergence set here."""
    import neural_trade.training.monitor as mon
    import neural_trade.training.trainer as trainer_mod

    th = Thresholds(data=DIVERGENCE, sha256="test")
    monkeypatch.setattr(mon, "load_thresholds", lambda *a, **k: th)
    monkeypatch.setattr(trainer_mod, "build_monitor", lambda *a, **k: None)   # only the registry's monitor runs
    orig_init = TrainingMonitor.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        holder.append(self)

    monkeypatch.setattr(TrainingMonitor, "__init__", init)
    monkeypatch.chdir(tmp_path)
    from neural_trade.experiments.run_context import RunContext

    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    cfg.CSV_PATH = str(csv)
    cfg.MAX_SEQUENCE_COUNT, cfg.BATCH_SIZE = 400, 32
    cfg.EARLY = cfg.PATIENCE = 50
    cfg.CALLBACKS = ["early_stopping", "model_checkpoint", "training_monitor"]
    cfg.MONITOR_MODE = mode
    ctx = RunContext.create(cfg, root=tmp_path / "runs")
    res = trainer_mod.train_and_evaluate(config=ctx.config, run_context=ctx, epochs=4, force=True, calibrate=False,
                                fit_calibration=False, extra_callbacks=[_Corrupt(at_batch=6, factor=1e3)])
    return ctx, res


def test_registry_monitor_soft_records_the_alarm_and_does_not_stop(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    holder: list = []
    ctx, res = _registry_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, "soft", holder)
    assert res is not None and [m.mode for m in holder] == ["soft"]
    recs = [r for r in read_alarms(ctx.run_dir) if r["detector"] == "divergence"]
    assert recs and all(r["severity"] == "soft" for r in recs)
    st = _status(ctx.run_dir)
    assert st["monitor_mode"] == "soft" and st["epochs_completed"] == 4


def test_registry_monitor_off_builds_no_monitor(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    holder: list = []
    ctx, res = _registry_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, "off", holder)
    assert res is not None and holder == []
    assert not (ctx.run_dir / ALARMS_FILE).exists()
    assert _status(ctx.run_dir)["monitor_mode"] == "off"


def test_registry_monitor_on_stops_and_records_the_mode(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    holder: list = []
    with pytest.raises(HardAlarmError):
        _registry_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, "on", holder)
    assert [m.mode for m in holder] == ["on"]
    run_dir = next((tmp_path / "runs").rglob(ALARMS_FILE)).parent
    assert _status(run_dir)["monitor_mode"] == "on"
