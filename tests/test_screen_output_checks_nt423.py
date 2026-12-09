"""NT-423: the screen's output checks (NT-358) follow the monitor's off switches, and a missing record is noted.

* ``MONITOR_MODE: off`` and a thresholds file with ``enabled: false`` turn the monitor off in a training run
  (``training.monitor.build_monitor``); the screen's output checks are the monitor's detectors, so they do not run
  either: no forward pass, ``skipped`` says why, and the row's ``notes`` repeat it. ``MONITOR_MODE: soft`` judges as
  ``on`` (a fired detector fails the trial).
* With the ``output_checks`` rule on, a trained trial whose health carries no ``output_checks`` record (a custom
  ``trainer=``) is written into the row's ``notes`` instead of passing silently; a trial the preflight stopped (health
  ``{}``) has nothing to note.
* Criterion 2: the probe's forward pass is bit-repeatable on the CPU under the arithmetic-rewrite setting a screen
  trial of the default (OHLCV) network runs with (``utils.seeding.set_arithmetic_rewrite``: off). With Grappler's
  arithmetic rewrite on (TensorFlow's default, close-only configs) the forward pass's add chains become AddN ops whose
  CPU kernel reorders its inputs by thread scheduling (NT-337), and two calls differed by up to 2e-4 relative
  (``runs/impl_logs/nt-423/probe_repeat.log``).
"""
from __future__ import annotations

import numpy as np
import pytest
import yaml

from neural_trade.core.config import Config  # import neural_trade before tensorflow (CUDA DLLs on PATH)
import tensorflow as tf
from neural_trade.experiments import screen as sc
from neural_trade.experiments.screen import (OUTPUT_DETECTORS, ScreenSpec, _output_checks,
                                             _output_checks_skip_reason, apply_rules, build_trials, run_trial)
from neural_trade.training import monitor as mon
from tests.test_screen import SAFE_DATA_END, _stub_trainer, spec_dict
from tests.test_screen_masked_and_outputs import _toy_model, _val_block

MISSING = "output checks not recorded"


@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("screen_nt423_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


@pytest.fixture
def disabled_file(tmp_path):
    """v2's thresholds with ``enabled: false``."""
    data = yaml.safe_load(mon.monitor_thresholds_file("v2").read_text(encoding="utf-8"))
    data["enabled"] = False
    path = tmp_path / "monitor_thresholds_off.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(path)


def _no_probe(monkeypatch):
    """Fail loudly if anything builds the output probe."""
    def boom(model):
        raise AssertionError("the output probe was built although the checks are off")
    monkeypatch.setattr(mon, "build_output_probe", boom)


# ------------------------------------------------------------------ the off switches
def test_monitor_mode_off_skips_the_output_checks_without_a_forward_pass(monkeypatch):
    _no_probe(monkeypatch)
    cfg = Config(MONITOR_MODE="off")
    assert _output_checks_skip_reason(cfg).startswith("MONITOR_MODE is off")
    checks = _output_checks(_toy_model(p_up="constant"), _val_block(), cfg)
    assert checks.get("error") is None, checks
    assert checks["skipped"].startswith("MONITOR_MODE is off") and checks["monitor_mode"] == "off"
    assert checks["fired"] == [] and checks["detectors"] == {} and checks["stats"] == {} and checks["n_windows"] == 0
    notes = []
    assert apply_rules({"finite": True, "output_checks": checks}, {}, notes=notes) == (True, [])
    assert notes == [f"output checks skipped: {checks['skipped']}"]


def test_a_thresholds_file_with_enabled_false_skips_the_output_checks(monkeypatch, disabled_file):
    _no_probe(monkeypatch)
    cfg = Config(MONITOR_THRESHOLDS=disabled_file)
    assert mon.load_thresholds(disabled_file).enabled is False
    checks = _output_checks(_toy_model(p_up="constant"), _val_block(), cfg)
    assert checks.get("error") is None, checks
    assert "enabled: false" in checks["skipped"] and checks["monitor_mode"] == "on"
    assert checks["thresholds_file"] and checks["thresholds_file"].endswith("monitor_thresholds_off.yaml")
    assert checks["fired"] == [] and checks["detectors"] == {}
    notes = []
    assert apply_rules({"finite": True, "output_checks": checks}, {}, notes=notes) == (True, [])
    assert len(notes) == 1 and "enabled: false" in notes[0]


def test_monitor_mode_soft_judges_as_on():
    """A collapsed P(up) fails the trial under soft as under on: soft only says whether a hard alarm stops a run."""
    for mode in ("on", "soft"):
        checks = _output_checks(_toy_model(p_up="constant"), _val_block(), Config(MONITOR_MODE=mode))
        assert checks.get("skipped") is None and checks["monitor_mode"] == mode
        assert "p_up_constant" in checks["fired"], checks["detectors"]
        assert set(checks["detectors"]) == set(OUTPUT_DETECTORS)
        assert apply_rules({"finite": True, "output_checks": checks}, {})[0] is False


def test_a_run_trial_row_under_monitor_mode_off_passes_and_notes_the_skip(bars_csv, monkeypatch):
    _no_probe(monkeypatch)
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0]))
    trial = build_trials(spec)[0]
    cfg_off = trial.config.copy(MONITOR_MODE="off")

    def trainer(cfg, cache, *, calibrate):
        health, auc, timings = _stub_trainer(cfg, cache, calibrate=calibrate)
        health["output_checks"] = _output_checks(_toy_model(p_up="constant"), _val_block(), cfg_off)
        return health, auc, timings

    row = run_trial(trial, spec, {}, trainer=trainer)
    assert row["passed"] is True, row["reasons"]
    assert row["notes"] == ["output checks skipped: MONITOR_MODE is off: no monitor, so no output checks"]


# ------------------------------------------------------------------ a missing record
def test_a_missing_output_checks_record_is_noted_while_the_rule_is_on(monkeypatch):
    warned = []
    monkeypatch.setattr(sc.logger, "warning", lambda msg, *a, **k: warned.append(msg % a))
    health = {"finite": True}
    notes = []
    assert apply_rules(health, {}, notes=notes) == (True, [])
    assert len(notes) == 1 and notes[0].startswith(MISSING)
    assert any(MISSING in w for w in warned)
    notes = []
    assert apply_rules(health, {"output_checks": True}, notes=notes) == (True, []) and len(notes) == 1
    notes = []   # the rule off: nothing to note
    assert apply_rules(health, {"output_checks": False}, notes=notes) == (True, []) and notes == []
    notes = []   # a trial the preflight stopped has no health at all
    assert apply_rules({}, {}, notes=notes) == (False, ["non-finite value in the training history"]) and notes == []
    # without a notes list the verdict is unchanged (backward compatible)
    assert apply_rules(health, {}) == (True, [])


def test_a_recorded_check_leaves_no_note():
    checks = _output_checks(_toy_model(), _val_block(), Config())
    notes = []
    assert apply_rules({"finite": True, "output_checks": checks}, {}, notes=notes) == (True, []) and notes == []


def test_run_trial_writes_the_missing_record_into_the_rows_notes(bars_csv):
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0]))
    row = run_trial(build_trials(spec)[0], spec, {}, trainer=_stub_trainer)
    assert row["passed"] is True
    assert len(row["notes"]) == 1 and row["notes"][0].startswith(MISSING)
    off = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0],
                                         rules={"finite": True, "output_checks": False}))
    assert "notes" not in run_trial(build_trials(off)[0], off, {}, trainer=_stub_trainer)


# ------------------------------------------------------------------ criterion 2: a repeatable probe
def test_the_probe_is_bit_repeatable_under_the_default_networks_rewrite_setting():
    """The default network (OHLCV input) built and probed as a screen trial does it: ``set_arithmetic_rewrite`` turns
    Grappler's arithmetic rewrite off, and five calls of one compiled probe, plus a second probe built on the same
    model, give the same bits. This is why ``test_screen_preflight``'s exact comparison of two trials' output checks
    cannot flake."""
    from neural_trade.registries.models import Models
    from neural_trade.utils.seeding import arithmetic_rewrite_active, set_arithmetic_rewrite

    cfg = Config()
    assert len(cfg.INPUT_SERIES) > 1
    before = tf.config.optimizer.get_experimental_options()
    try:
        assert set_arithmetic_rewrite(cfg) is False and arithmetic_rewrite_active() is False
        tf.random.set_seed(0)
        model = Models.build(cfg.MODEL_NAME, cfg)
        rng = np.random.default_rng(3)   # spread P(up): the untrained default has a zero deep head
        model.set_weights([w + rng.normal(scale=0.05, size=w.shape).astype(w.dtype) if w.dtype.kind == "f" else w
                           for w in model.get_weights()])
        x = tf.constant(rng.normal(size=[256] + [int(s) for s in model.inputs[0].shape[1:]]).astype("float32"))
        fn, _ = mon.build_output_probe(model)
        first = [np.asarray(r) for r in fn(x)]
        fn2, _ = mon.build_output_probe(model)
        for res in [fn(x) for _ in range(4)] + [fn2(x)]:
            for a, b in zip(first, res):
                np.testing.assert_array_equal(a, np.asarray(b))
    finally:
        tf.config.optimizer.set_experimental_options(
            {"arithmetic_optimization": before.get("arithmetic_optimization", True)})
