"""NT-325: the preflight inside ``train_and_evaluate`` (the hook before the first training step).

A real tiny training run (close-only config, eager) with a ``RunContext``: the clean run writes ``preflight.json``
and records the mode in ``status.json`` (it survives the per-epoch status rewrites); an injected silent change of
the learning rate stops the run before its first step under 'block' and is recorded, not stopped, under 'warn'.
"""
from __future__ import annotations

import json

import pytest

import neural_trade.training.trainer as trainer_mod
from neural_trade.experiments.run_context import RunContext
from neural_trade.training import preflight as pf


@pytest.fixture
def run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    cfg = tiny_close_only_config
    cfg.CSV_PATH = str(csv)
    cfg.MAX_SEQUENCE_COUNT, cfg.BATCH_SIZE = 400, 32
    cfg.CALLBACKS = ["early_stopping"]
    ctx = RunContext.create(cfg, root=tmp_path / "runs")
    return ctx


def _halve_the_learning_rate(monkeypatch):
    """The injected defect: the main optimizer is built with half the requested learning rate."""
    real = trainer_mod.build_optimizers

    def build(config):
        pair = real(config)
        import tensorflow as tf
        tf.keras.backend.set_value(pair.main.learning_rate, config.LR / 2)
        return pair

    monkeypatch.setattr(trainer_mod, "build_optimizers", build)


def test_a_clean_run_writes_preflight_json_and_records_it_in_status_json(run):
    result = trainer_mod.train_and_evaluate(config=run.config, run_context=run, epochs=1, force=True,
                                            calibrate=True, fit_calibration=False)
    assert result.weights_epoch == 1
    record = json.loads((run.run_dir / "preflight.json").read_text(encoding="utf-8"))
    assert record["mode"] == "block" and record["passed"] is True
    # NT-329: the only finding of a clean run is the LR-band check's note (the suite's band file is a placeholder)
    assert [(f["kind"], f["level"]) for f in record["findings"]] == [("lr_band", "note")]
    assert record["lr_band"]["status"] == "no_band_measured" and record["warnings"] == 0
    assert record["census"]["status"] == "skipped"            # the suite's NT_PREFLIGHT_CENSUS=skip
    eff = record["effective_config"]["fields"]
    assert eff["LR"]["status"] == "equal" and eff["LAMBDA_DIR"]["status"] in ("equal", "explained")
    status = json.loads((run.run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["done"] is True                              # written by the epoch logger, after the gate
    assert status["preflight"] == "block" and status["preflight_passed"] is True
    assert status["preflight_census"] == "skipped"


def test_block_stops_the_run_before_the_first_step_on_a_silently_changed_learning_rate(run, monkeypatch):
    _halve_the_learning_rate(monkeypatch)
    with pytest.raises(pf.PreflightError, match="LR: requested"):
        trainer_mod.train_and_evaluate(config=run.config, run_context=run, epochs=1, force=True, calibrate=False,
                                       fit_calibration=False)
    record = json.loads((run.run_dir / "preflight.json").read_text(encoding="utf-8"))
    fields = {f["field"] for f in record["findings"]}
    assert record["passed"] is False and "LR" in fields and fields <= {"LR", "INDICATOR_LR_MULT"}
    assert not (run.run_dir / "metrics.jsonl").exists(), "no training step ran"


def test_warn_trains_on_and_records_that_it_did(run, monkeypatch):
    _halve_the_learning_rate(monkeypatch)
    run.config.PREFLIGHT = "warn"
    result = trainer_mod.train_and_evaluate(config=run.config, run_context=run, epochs=1, force=True,
                                            calibrate=False, fit_calibration=False)
    assert result.weights_epoch == 1
    record = json.loads((run.run_dir / "preflight.json").read_text(encoding="utf-8"))
    assert record["mode"] == "warn" and record["passed"] is False
    status = json.loads((run.run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["preflight"] == "warn" and status["preflight_passed"] is False and status["done"] is True
    from neural_trade.experiments.comparator import preflight_refusal
    assert "PREFLIGHT: warn" in preflight_refusal(run.run_dir)


def test_a_run_that_only_loads_existing_weights_is_not_preflighted_or_blocked(run, monkeypatch):
    """No training happens when MODEL_PATH exists and force is false: the preflight records that it did not run
    (even with a defect that would block a training run). NT-338: it records where the weights come from, the run that
    trained them in this directory, whose census the suite skipped, so a verdict refuses the load-only run."""
    first = trainer_mod.train_and_evaluate(config=run.config, run_context=run, epochs=1, force=True, calibrate=False,
                                           fit_calibration=False)
    first.model.save_weights(run.config.MODEL_PATH)
    _halve_the_learning_rate(monkeypatch)
    trainer_mod.train_and_evaluate(config=run.config, run_context=run, epochs=1, force=False, calibrate=False,
                                   fit_calibration=False)
    record = json.loads((run.run_dir / "preflight.json").read_text(encoding="utf-8"))
    assert record["ran"] is False and record["passed"] is None and "no training" in record["reason"]
    prov = record["weights_preflight"]
    assert prov["record"].endswith("preflight.json") and prov["mode"] == "block" and prov["passed"] is True
    assert prov["census"] == "skipped" and prov["verdict"] == "not_passed"
    from neural_trade.experiments.comparator import preflight_refusal
    assert "trained nothing" in preflight_refusal(run.run_dir) and "'skipped'" in preflight_refusal(run.run_dir)


#: Config fields read during ``fit`` that need no row: the NT-327 monitor (``training/monitor.py``) reads them to set
#: its alarm bounds; neither the model, the losses nor the optimizers use them (the calibration pass reads them
#: before the gate, and its result is checked through the loss-weight rows)
_MONITOR_ONLY = {"CALIB_LAMBDA_MIN", "CALIB_LAMBDA_MAX"}


def test_every_config_field_read_during_fit_has_a_row_in_preflight_json(run, monkeypatch):
    """Criterion 1 (repair round 2): the rows of preflight.json cover every Config field a real training run reads
    after the gate, the fields only ``train_step`` reads included (the census runs one step). The census runs in
    this process on its baseline only (``fields=[]``: the rows come from its used fields, not from the knobs)."""
    from neural_trade.core.config import Config
    from neural_trade.training.custom_model import CustomTrainModel

    monkeypatch.setattr(pf, "run_census", lambda cfg, **k: {**pf.census(cfg, fields=[]), "status": "done"})
    names = set(Config.field_names())
    reads: set = set()
    real_fit = CustomTrainModel.fit

    def fit(self, *a, **k):        # record every Config field read on the run's Config while fit runs
        cfg = run.config
        plain = type(cfg)

        class _Recording(plain):
            def __getattribute__(self, name):
                if name in names:
                    reads.add(name)
                return super().__getattribute__(name)

        cfg.__class__ = _Recording
        try:
            return real_fit(self, *a, **k)
        finally:
            cfg.__class__ = plain

    monkeypatch.setattr(CustomTrainModel, "fit", fit)
    trainer_mod.train_and_evaluate(config=run.config, run_context=run, epochs=1, force=True, calibrate=True,
                                   fit_calibration=False)
    record = json.loads((run.run_dir / "preflight.json").read_text(encoding="utf-8"))
    assert record["passed"] is True and record["census"]["status"] == "done"
    rows = record["effective_config"]["fields"]
    assert {"MOMENTUM_CLIP_MIN", "MOMENTUM_CLIP_MAX", "TRAIN_METRICS_EVERY", "PROBE_GRADIENTS"} <= reads
    assert sorted(reads - set(rows) - _MONITOR_ONLY) == []
    for name in ("MOMENTUM_CLIP_MIN", "MOMENTUM_CLIP_MAX", "TRAIN_METRICS_EVERY", "PROBE_GRADIENTS"):
        assert rows[name]["status"] == "equal" and rows[name]["requested"] == rows[name]["effective"]
    # the exclusion is honest: the monitor reads them
    from pathlib import Path
    import neural_trade.training.monitor as monitor
    source = Path(monitor.__file__).read_text(encoding="utf-8")
    assert all(f"cfg.{n}" in source for n in _MONITOR_ONLY)
