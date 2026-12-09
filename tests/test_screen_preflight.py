"""NT-338 criterion 4: a screen trial runs the training preflight (D-074) before its first step, as
``train_and_evaluate`` does: the effective-configuration check and the knob census; the mathematics at initialisation
(NT-326) are left out, and the row says why (``SCREEN_MATHS_SKIPPED``).

* the row's ``preflight`` records the outcome (``experiments.screen.preflight_summary``);
* under ``PREFLIGHT: block`` a violation stops the trial before training (no health numbers, ``passed: false``);
* under ``warn`` the trial trains and its row fails with the same reasons;
* on the reused-graph path the check runs against the trial's own request (the group's model holds the trial's Config),
  so it passes every clean trial of a group and catches a per-trial reset that misses a value;
* the preflight changes no number of the trial.

The suite skips the census subprocesses (``tests/conftest.py``: ``NT_PREFLIGHT_CENSUS=skip``); the tests that look at
what the census was asked for replace ``run_census`` with a spy.
"""
from __future__ import annotations

import pytest

from neural_trade.experiments import screen as screen_mod
from neural_trade.experiments.screen import ScreenSpec, build_trials, merge_results, run_screen, run_trial
from neural_trade.training import preflight as pf
from tests.test_screen import SAFE_DATA_END, spec_dict


@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("screen_preflight_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


def _one_trial_spec(bars_csv, **overrides):
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["overrides"].update(BATCH_SIZE=32, MAX_SEQUENCE_COUNT=800, **overrides)
    s["grid"] = {"axes": {}}
    s["run"] = {"calibrate": False, "epochs": 1}
    return ScreenSpec.from_dict(s)


def _census_spy(monkeypatch):
    """Replace the census subprocesses with a recorded stand-in: a done census whose used fields are unknown (the
    effective check then has a row for every non-path field)."""
    calls = []

    def run_census(cfg, **kwargs):
        calls.append(kwargs)
        return {"status": "done", "cached": True, "key": "spy", "knobs": 0, "fields": {}, "findings": []}

    monkeypatch.setattr(pf, "run_census", run_census)
    return calls


def _halve_the_learning_rate(monkeypatch):
    """The injected defect: the main optimizer is built with half the requested learning rate."""
    import neural_trade.training.optim as optim
    real = optim.build_optimizers

    def build(config):
        pair = real(config)
        import tensorflow as tf
        tf.keras.backend.set_value(pair.main.learning_rate, float(config.LR) / 2)
        return pair

    monkeypatch.setattr(optim, "build_optimizers", build)


def test_a_preflight_violation_stops_a_screen_trial_before_training_and_its_row_says_why(bars_csv, monkeypatch):
    calls = _census_spy(monkeypatch)
    _halve_the_learning_rate(monkeypatch)
    spec = _one_trial_spec(bars_csv)
    trained = []
    from neural_trade.training.custom_model import CustomTrainModel
    real_fit = CustomTrainModel.fit
    monkeypatch.setattr(CustomTrainModel, "fit", lambda self, *a, **k: trained.append(1) or real_fit(self, *a, **k))
    row = run_trial(build_trials(spec)[0], spec, {})
    assert trained == [], "a blocked trial must not train"
    assert row["passed"] is False and row["health"] == {} and row["direction_auc"] == {}
    assert row["reasons"] and all(r.startswith("preflight blocked the trial before training") for r in row["reasons"])
    assert any("LR: requested" in r for r in row["reasons"])
    pf_row = row["preflight"]
    assert pf_row["mode"] == "block" and pf_row["passed"] is False and pf_row["census"]["status"] == "done"
    assert {f["field"] for f in pf_row["findings"] if f["level"] == "violation"} <= {"LR", "INDICATOR_LR_MULT"}
    assert pf_row["maths_skipped"] == screen_mod.SCREEN_MATHS_SKIPPED
    assert calls == [{"calibrated": False, "maths": False}]   # the knob census of the trial, without the maths


@pytest.mark.slow
def test_a_clean_screen_trial_records_its_preflight_and_warn_trains_on_a_violation_but_fails_the_row(bars_csv,
                                                                                                   monkeypatch):
    calls = _census_spy(monkeypatch)
    spec = _one_trial_spec(bars_csv)
    row = run_trial(build_trials(spec)[0], spec, {})
    pf_row = row["preflight"]
    assert pf_row["passed"] is True and pf_row["mode"] == "block" and pf_row["effective_fields"] >= 25
    assert [f["kind"] for f in pf_row["findings"] if f["level"] == "violation"] == []
    assert "preflight" not in row["health"] and row["health"]["epochs_run"] == 1
    assert row["passed"] is True, row["reasons"]
    assert calls and calls[0]["maths"] is False

    _halve_the_learning_rate(monkeypatch)
    warn = _one_trial_spec(bars_csv, PREFLIGHT="warn")
    row = run_trial(build_trials(warn)[0], warn, {})
    assert row["health"]["epochs_run"] == 1, "warn trains on"
    assert row["preflight"]["mode"] == "warn" and row["preflight"]["passed"] is False
    assert row["passed"] is False and any(r.startswith("preflight (PREFLIGHT: warn") for r in row["reasons"])


@pytest.mark.slow
def test_reused_graph_trials_pass_the_effective_check_and_a_reset_that_misses_a_value_is_caught(bars_csv,
                                                                                                monkeypatch, tmp_path):
    """Two continuous-only trials share one compiled model (one structural group). The second trial's request (LR
    0.002) is checked against the group's model after the per-trial reset: clean, it passes. A reset that forgets the
    indicator optimizer's learning rate leaves it at the first trial's: the second trial is blocked on
    INDICATOR_LR_MULT."""
    _census_spy(monkeypatch)
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["overrides"].update(BATCH_SIZE=32, MAX_SEQUENCE_COUNT=800)
    s["grid"] = {"axes": {"LR": [0.001, 0.002]}}
    s["run"] = {"calibrate": False, "epochs": 1}
    spec = ScreenSpec.from_dict(s)
    run_screen(spec, store=str(tmp_path / "clean"))
    rows = sorted(merge_results(store=str(tmp_path / "clean"), name=spec.name), key=lambda r: r["trial_index"])
    assert [r["preflight"]["passed"] for r in rows] == [True, True], [r["preflight"]["findings"] for r in rows]
    assert all(r["passed"] for r in rows), [r["reasons"] for r in rows]

    real_reset = screen_mod._TrialGroup._reset_continuous

    def forgetful(self, cfg):
        real_reset(self, cfg)
        self.optimizer_pair.indicator.learning_rate = 0.001 * float(cfg.INDICATOR_LR_MULT)   # the first trial's

    monkeypatch.setattr(screen_mod._TrialGroup, "_reset_continuous", forgetful)
    run_screen(spec, store=str(tmp_path / "forgetful"))
    rows = sorted(merge_results(store=str(tmp_path / "forgetful"), name=spec.name), key=lambda r: r["trial_index"])
    assert rows[0]["passed"] is True
    second = rows[1]
    assert second["passed"] is False and second["health"] == {}
    assert [f["field"] for f in second["preflight"]["findings"] if f["level"] == "violation"] == ["INDICATOR_LR_MULT"]


@pytest.mark.slow
def test_the_preflight_changes_no_number_of_a_screen_trial(bars_csv, monkeypatch):
    """The same trial with the preflight (the census as the suite runs it, skipped) and with the gate replaced by a
    no-op: every health number and AUC is equal, bit for bit."""
    spec = _one_trial_spec(bars_csv)
    trial = build_trials(spec)[0]
    with_pf = run_trial(trial, spec, {})
    monkeypatch.setattr(screen_mod, "_screen_preflight", lambda *a, **k: {"passed": None, "findings": []})
    without = run_trial(trial, spec, {})
    for row in (with_pf, without):   # NT-358: the output checks' wall-clock seconds are a timing, not a number
        assert row["health"]["output_checks"].pop("seconds") > 0
    # NT-423: the exact comparison holds because this (OHLCV) trial runs with Grappler's arithmetic rewrite off
    # (utils.seeding.set_arithmetic_rewrite). With it on (a close-only input) the probe's forward pass is not
    # bit-repeatable on the CPU: two calls on one input differed by up to 2e-4 relative, by thread scheduling
    # (runs/impl_logs/nt-423/probe_repeat.log; tests/test_screen_output_checks_nt423.py pins the repeatable case).
    # If the trial's input ever becomes close-only, this fails here instead of flaking below.
    from neural_trade.utils.seeding import arithmetic_rewrite_active
    assert len(trial.config.INPUT_SERIES) > 1 and arithmetic_rewrite_active() is False
    assert with_pf["health"] == without["health"]
    assert with_pf["direction_auc"] == without["direction_auc"]
