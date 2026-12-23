"""NT-325 (D-074) and its NT-338 follow-ups: the training preflight's two checks, each shown to catch its defect.

* ``check_effective``: the effective configuration (loss weights after calibration, learning rates, optimizer
  settings, the Config itself) equals the requested one, or a declared rule explains the difference.
* ``census``: every knob (tunable field) changes the initial loss, the loss at the activated state of the hinges, a
  gradient or an optimizer update on a fixed tiny CPU batch, unless Config declares it inactive in this configuration
  with a reason; a declaration any of those stages contradicts is stale (NT-338).
* NT-338: the census cache shared across continuous values, the hinge knobs observed at the activated state, the
  provenance of a load-only run's weights, the holder in an untraced row, and shard 0's one knob fewer.

These tests run on ``tiny_close_only_config`` (close-only, one instance per family). The suite's conftest skips
the census of ordinary training runs (about 25 s cold at the reference config); the tests here call it directly.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_trade.core.config import Config, Lacks
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.training import preflight as pf


# --------------------------------------------------------------------------------- the effective configuration
def _model_and_optimizers(make_loss_model, cfg, **ctor):
    from neural_trade.training.optim import build_optimizers

    model = make_loss_model(config=cfg, lambda_point=cfg.LAMBDA_POINT, lambda_dir=cfg.LAMBDA_DIR,
                            lambda_local_trend=cfg.LAMBDA_LOCAL_TREND, lambda_global_trend=cfg.LAMBDA_GLOBAL_TREND,
                            lambda_extended_trend=cfg.LAMBDA_EXTENDED_TREND, **ctor)
    return model, build_optimizers(cfg)


def _violations(result):
    return [f for f in result["findings"] if f.level == "violation"]


def test_nothing_changed_means_no_finding(make_loss_model):
    cfg = Config()
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    result = pf.check_effective(requested, cfg, model, optimizers)
    assert result["findings"] == []
    assert result["checked_fields"] >= 25
    assert result["fields"]["LAMBDA_DIR"]["status"] == "equal"
    assert result["fields"]["LR"]["status"] == "equal"
    assert result["fields"]["ADAM_BETA2"]["effective"] == pytest.approx(cfg.ADAM_BETA2)
    assert result["fields"]["INDICATOR_LR_MULT"]["effective"] == pytest.approx(cfg.INDICATOR_LR_MULT)
    # adam is the default optimizer: WEIGHT_DECAY has no live counterpart (no adamw), so its row is the Config's
    assert result["fields"]["WEIGHT_DECAY"]["source"] == "config" and result["fields"]["LR"]["source"] == "live"
    assert result["live_fields"] >= 25 and result["checked_fields"] > result["live_fields"]


def _silent_clamp(model):
    """The injected defect: a clamp of a loss weight that no rule declares."""
    model.lambda_dir = min(float(model.lambda_dir), 5.0)


def test_a_silent_clamp_of_a_loss_weight_is_a_violation_that_names_the_field_and_the_code(make_loss_model):
    cfg = Config()
    cfg.LAMBDA_DIR = 8.0
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    assert float(model.lambda_dir) == 8.0
    _silent_clamp(model)
    bad = _violations(pf.check_effective(requested, cfg, model, optimizers))
    assert [f.field for f in bad] == ["LAMBDA_DIR"]
    assert "requested 8.0, effective 5.0" in bad[0].message
    assert "_silent_clamp" in bad[0].message and "test_preflight.py" in bad[0].message


def test_the_calibration_pass_may_rescale_inside_its_clamp_and_must_match_its_own_report(make_loss_model):
    cfg = Config()
    cfg.LAMBDA_DIR = 8.0
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    model.lambda_dir = 3.0
    report = {"lambda_dir": 3.0}
    ok = pf.check_effective(requested, cfg, model, optimizers, calibrated=True, calib_lambdas=report)
    assert _violations(ok) == []
    assert ok["fields"]["LAMBDA_DIR"]["status"] == "explained"
    # the model holds something other than what the pass reports: a clamp outside the pass
    model.lambda_dir = 2.0
    bad = _violations(pf.check_effective(requested, cfg, model, optimizers, calibrated=True, calib_lambdas=report))
    assert [f.field for f in bad] == ["LAMBDA_DIR"] and "calibration pass's own report" in bad[0].message
    # outside the declared clamp [CALIB_LAMBDA_MIN, CALIB_LAMBDA_MAX]
    model.lambda_dir = 50.0
    bad = _violations(pf.check_effective(requested, cfg, model, optimizers, calibrated=True,
                                         calib_lambdas={"lambda_dir": 50.0}))
    assert [f.field for f in bad] == ["LAMBDA_DIR"] and "outside the declared clamp" in bad[0].message


def test_a_weight_set_to_zero_that_comes_out_non_zero_is_a_violation_unless_a_declared_rule_lifts_it(make_loss_model):
    """D-058: calibration lifted LAMBDA_VOL 0 to 0.1. That lift is a declared rule (CALIB_VOL_ZERO_TO_FLOOR); the
    same lift of any other weight, or with the switch off, is not."""
    cfg = Config()
    assert cfg.LAMBDA_VOL == 0.0 and cfg.CALIB_VOL_ZERO_TO_FLOOR is True
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    model.lambda_vol = 0.1
    lifted = pf.check_effective(requested, cfg, model, optimizers, calibrated=True, calib_lambdas={"lambda_vol": 0.1})
    assert _violations(lifted) == [] and "CALIB_VOL_ZERO_TO_FLOOR" in lifted["fields"]["LAMBDA_VOL"]["rule"]

    cfg_off = Config(CALIB_VOL_ZERO_TO_FLOOR=False)
    model_off, optimizers_off = _model_and_optimizers(make_loss_model, cfg_off)
    model_off.lambda_vol = 0.1
    bad = _violations(pf.check_effective(pf.requested_of(cfg_off), cfg_off, model_off, optimizers_off,
                                         calibrated=True, calib_lambdas={"lambda_vol": 0.1}))
    assert [f.field for f in bad] == ["LAMBDA_VOL"] and "no declared rule lifts it" in bad[0].message

    model.lambda_soft_ece = 0.1   # configured 0, never declared
    bad = _violations(pf.check_effective(requested, cfg, model, optimizers, calibrated=True,
                                         calib_lambdas={"lambda_vol": 0.1, "lambda_soft_ece": 0.1}))
    assert [f.field for f in bad] == ["LAMBDA_SOFT_ECE"]


def test_an_ablated_weight_is_explained_and_a_clamp_bound_weight_is_noted_not_blocked(make_loss_model):
    cfg = Config()
    cfg.ABLATE_LAMBDAS = ["LAMBDA_HD"]
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    model.lambda_hd = 0.0
    result = pf.check_effective(requested, cfg, model, optimizers)
    assert result["findings"] == [] and result["fields"]["LAMBDA_HD"]["status"] == "explained"
    cfg2 = Config()
    requested2 = pf.requested_of(cfg2)
    model2, optimizers2 = _model_and_optimizers(make_loss_model, cfg2)
    model2.lambda_dir = cfg2.CALIB_LAMBDA_MAX
    res = pf.check_effective(requested2, cfg2, model2, optimizers2, calibrated=True,
                             calib_lambdas={"lambda_dir": cfg2.CALIB_LAMBDA_MAX})
    assert _violations(res) == [] and [f.kind for f in res["findings"]] == ["note"]
    assert res["fields"]["LAMBDA_DIR"]["at_clamp"] is True


def test_a_non_finite_weight_the_calibration_reports_is_left_to_the_stability_guard(make_loss_model):
    """A NaN in the input makes calibration report a NaN weight; the harness case fault_nan_input expects the
    StabilityGuard's UnstableTrainingError, so the preflight must not stop that run first (NT-038)."""
    cfg = Config()
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    model.lambda_dir = float("nan")
    res = pf.check_effective(requested, cfg, model, optimizers, calibrated=True,
                             calib_lambdas={"lambda_dir": float("nan")})
    assert _violations(res) == []


def test_an_optimizer_built_with_another_learning_rate_is_a_violation(make_loss_model):
    cfg = Config()
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    import tensorflow as tf

    tf.keras.backend.set_value(optimizers.main.learning_rate, cfg.LR / 2)
    tf.keras.backend.set_value(optimizers.indicator.learning_rate, cfg.LR * cfg.INDICATOR_LR_MULT * 3)
    bad = {f.field for f in _violations(pf.check_effective(requested, cfg, model, optimizers))}
    assert bad == {"LR", "INDICATOR_LR_MULT"}


def test_a_config_field_written_after_the_snapshot_is_a_violation(make_loss_model):
    cfg = Config()
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    cfg.HUBER_DELTA = 2.0
    bad = _violations(pf.check_effective(requested, cfg, model, optimizers))
    assert [f.field for f in bad] == ["HUBER_DELTA"] and "written after" in bad[0].message


def test_weight_decay_is_compared_when_the_optimizer_is_adamw(make_loss_model):
    cfg = Config()
    cfg.OPTIMIZER_NAME = "adamw"
    cfg.INDICATOR_OPTIMIZER_NAME = "adamw"
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    res = pf.check_effective(requested, cfg, model, optimizers)
    assert res["findings"] == [] and res["fields"]["WEIGHT_DECAY"]["effective"] == pytest.approx(cfg.WEIGHT_DECAY)


# --------------------------------------------------------------------------------- the census
@pytest.fixture
def census_cfg(tiny_close_only_config):
    return tiny_close_only_config


def _with_spec(monkeypatch, name, **changes):
    """Replace one Config field's cached FieldSpec (what a field declaration would say)."""
    specs = Config.field_specs()
    monkeypatch.setitem(__import__("neural_trade.core.config", fromlist=["_SPECS"])._SPECS, Config,
                        {**specs, name: dataclasses.replace(specs[name], **changes)})


def test_the_census_finds_the_observable_that_each_kind_of_knob_moves(census_cfg):
    res = pf.census(census_cfg, fields=["LAMBDA_POINT", "LR", "ADAM_BETA2", "INDICATOR_LR_MULT", "LAMBDA_HD"])
    rows = res["fields"]
    assert res["findings"] == []
    assert rows["LAMBDA_POINT"]["status"] == "effect" and rows["LAMBDA_POINT"]["stage"] == "loss"
    assert rows["LAMBDA_HD"]["status"] == "effect" and rows["LAMBDA_HD"]["stage"] == "loss"
    # a learning rate and Adam's beta2 show only in the parameter updates of the fixed gradient sequence
    assert rows["LR"]["stage"] == rows["ADAM_BETA2"]["stage"] == "optimizer_update"
    assert rows["INDICATOR_LR_MULT"]["effect"]["observable"].startswith("update.") and \
        "indicator" in rows["INDICATOR_LR_MULT"]["effect"]["observable"]


def test_a_tunable_field_the_code_never_reads_fails_the_census(census_cfg, monkeypatch):
    """TANH_SCALE is a deprecated 'unused' field: made a knob, the census must say so."""
    assert Config.field_specs()["TANH_SCALE"].is_knob is False
    _with_spec(monkeypatch, "TANH_SCALE", knob=True)
    res = pf.census(census_cfg, fields=["TANH_SCALE"])
    assert res["fields"]["TANH_SCALE"]["status"] == "no_effect"
    assert [(f["kind"], f["field"]) for f in res["findings"]] == [("no_effect", "TANH_SCALE")]
    assert "inactive_when" in res["findings"][0]["message"]


def test_weight_decay_under_adam_fails_without_its_declaration_and_passes_with_it(census_cfg, monkeypatch):
    assert Config.field_specs()["WEIGHT_DECAY"].is_knob
    declared = pf.census(census_cfg, fields=["WEIGHT_DECAY"])
    assert declared["fields"]["WEIGHT_DECAY"]["status"] == "declared_inactive" and declared["findings"] == []
    _with_spec(monkeypatch, "WEIGHT_DECAY", inactive_when=())
    undeclared = pf.census(census_cfg, fields=["WEIGHT_DECAY"])
    assert undeclared["fields"]["WEIGHT_DECAY"]["status"] == "no_effect"
    assert [f["field"] for f in undeclared["findings"]] == ["WEIGHT_DECAY"]


def test_weight_decay_has_an_effect_under_adamw_and_the_declaration_stops_applying(census_cfg):
    cfg = census_cfg.copy(OPTIMIZER_NAME="adamw", INDICATOR_OPTIMIZER_NAME="adamw")
    assert Config.field_specs()["WEIGHT_DECAY"].inactive_reason(cfg.to_dict()) is None
    res = pf.census(cfg, fields=["WEIGHT_DECAY"])
    row = res["fields"]["WEIGHT_DECAY"]
    assert row["status"] == "effect" and row["stage"] == "optimizer_update" and res["findings"] == []


def test_a_declaration_the_census_contradicts_is_a_stale_declaration(census_cfg, monkeypatch):
    _with_spec(monkeypatch, "LAMBDA_POINT",
               inactive_when=({"when": {}, "reason": "claimed to do nothing", "strict": True},))
    res = pf.census(census_cfg, fields=["LAMBDA_POINT"])
    assert res["fields"]["LAMBDA_POINT"]["status"] == "stale_declaration"
    assert [f["kind"] for f in res["findings"]] == ["stale_declaration"]
    # a non-strict declaration ("cannot show at initialisation") tolerates an observed effect
    _with_spec(monkeypatch, "LAMBDA_POINT",
               inactive_when=({"when": {}, "reason": "may not show at initialisation", "strict": False},))
    res = pf.census(census_cfg, fields=["LAMBDA_POINT"])
    assert res["fields"]["LAMBDA_POINT"]["status"] == "effect" and res["findings"] == []


def test_the_census_is_deterministic(census_cfg):
    a = pf.census(census_cfg, fields=["LAMBDA_CRPS", "LR"])
    b = pf.census(census_cfg, fields=["LAMBDA_CRPS", "LR"])
    strip = lambda r: {k: {kk: vv for kk, vv in v.items() if kk != "seconds"} for k, v in r["fields"].items()}  # noqa: E731
    assert strip(a) == strip(b)


def test_exempt_knobs_are_listed_with_their_reason_and_a_range_with_no_second_value_is_reported(census_cfg):
    rows = pf.census(census_cfg, fields=["BATCH_SIZE", "RESAMPLE_MINUTES", "PATIENCE"])["fields"]
    assert {r["status"] for r in rows.values()} == {"exempt"} and all(r["reason"] for r in rows.values())


# --------------------------------------------------------------------------------- the metadata
def test_every_declared_inactive_rule_names_real_fields_and_a_reason():
    specs = Config.field_specs()
    for name, spec in specs.items():
        for rule in spec.inactive_when:
            assert rule["reason"].strip(), name
            assert set(rule["when"]) <= set(specs), (name, rule)
            for field_name, values in rule["when"].items():
                if isinstance(values, Lacks):
                    continue
                assert values and all(specs[field_name].check(v) is None for v in values), (name, field_name)
        if spec.census_exempt:
            assert spec.is_knob, f"{name}: census_exempt on a field that is no knob"


def test_the_knobs_are_the_tunable_fields_weight_decay_and_the_gradient_clip():
    """WEIGHT_DECAY and (NT-380) GRAD_CLIP_NORM, which a shipped screen sweeps, are knobs without being tunable."""
    knobs = {n for n, s in Config.field_specs().items() if s.is_knob}
    tunable = {n for n, s in Config.field_specs().items() if s.tunable}
    assert knobs == tunable | {"WEIGHT_DECAY", "GRAD_CLIP_NORM"}


def test_preflight_defaults_to_block_and_reads_back_from_a_stored_config_without_the_key():
    assert Config().PREFLIGHT == "block"
    assert "PREFLIGHT" not in __import__("neural_trade.core.config", fromlist=["x"]).STORED_CONFIG_FILL
    stored = Config().to_dict()
    del stored["PREFLIGHT"]
    assert Config.from_stored_dict(stored).PREFLIGHT == "block"
    with pytest.raises(InvalidConfigurationError):
        Config(PREFLIGHT="off")


# --------------------------------------------------------------------------------- cache, skip, refusal
def test_the_census_key_ignores_the_paths_the_seed_the_mode_and_continuous_values_but_not_their_zero_state():
    """NT-338 criterion 3: the knob census is keyed by each continuous knob's zero or non-zero state, not its value;
    every other census-relevant field stays exact. The maths at initialisation measure the exact values: their own
    key (``maths_key``) follows every value."""
    base = Config()
    key, mkey = pf.census_key(base), pf.maths_key(base)
    ignored = base.copy(SEED=7, PREFLIGHT="warn", EPOCHS=3, MODEL_PATH="x.weights.h5", SEEDED_STOCHASTIC_LAYERS=True,
                        DATA_END="2025-10-01T00:00:00+00:00", DATA_END_PROTECTED_DAYS=3.0)
    assert pf.census_key(ignored) == key and pf.maths_key(ignored) == mkey
    assert {"LR", "LAMBDA_DIR", "ADAM_BETA2", "RHO_MAX", "WEIGHT_DECAY"} <= set(pf.continuous_knobs())
    assert not {"T_PERP_DIM", "BATCH_SIZE", "PATIENCE", "RESAMPLE_MINUTES"} & set(pf.continuous_knobs())
    swept = base.copy(LR=0.002, LAMBDA_DIR=2.0, ADAM_BETA2=0.99, RHO_MAX=0.9)
    assert pf.census_key(swept) == key                        # a sweep of continuous values: one census
    assert pf.maths_key(swept) != mkey                        # but the maths of each configuration
    assert pf.census_key(base.copy(LAMBDA_DIR=0.0)) != key    # a weight switched off
    assert pf.census_key(base.copy(LAMBDA_VAC=0.5)) != key    # a threshold switched on
    assert pf.census_key(base.copy(T_PERP_DIM=24)) != key     # a structural field stays exact
    assert pf.census_key(base.copy(OPTIMIZER_NAME="adamw")) != key
    assert pf.maths_key(base, calibrated=False) != mkey


def test_the_monitor_fields_change_no_census_or_maths_key(census_cfg):
    """NT-363: the training monitor's mode and thresholds file are read only by the monitor callback the trainer
    builds, the screen's output checks and the reports, never by what the census or the maths run. Two configurations
    that differ only in them share every key, and a census does not list them among the fields it used."""
    monitor = {"MONITOR_MODE", "MONITOR_THRESHOLDS"}
    assert monitor <= pf._NO_KEY
    base = Config()
    other = base.copy(MONITOR_MODE="soft", MONITOR_THRESHOLDS="v1")
    assert other.MONITOR_MODE != base.MONITOR_MODE and other.MONITOR_THRESHOLDS != base.MONITOR_THRESHOLDS
    assert pf.census_key(other) == pf.census_key(base)
    assert pf.census_exact_key(other) == pf.census_exact_key(base)
    assert pf.maths_key(other) == pf.maths_key(base)
    assert pf.census_key(base.copy(MONITOR_MODE="off")) == pf.census_key(base)
    assert not monitor & set(pf.census(census_cfg, fields=[])["used_fields"])


def test_a_configuration_whose_declared_state_differs_does_not_share_the_census(monkeypatch):
    """NT-338 criterion 3: the same zero states, but a declaration that applies to one configuration only (here an
    invented one on a non-zero value of LR): two keys."""
    _with_spec(monkeypatch, "LAMBDA_HD", inactive_when=({"when": {"LR": (0.002,)}, "reason": "test", "strict": True},))
    base = Config()
    assert pf.census_key(base.copy(LR=0.003)) == pf.census_key(base)   # the rule applies to neither
    assert pf.census_key(base.copy(LR=0.002)) != pf.census_key(base)   # it applies to one


def test_the_skip_switch_is_recorded_and_a_cached_result_is_served_without_a_subprocess(monkeypatch, tmp_path):
    cfg = Config()
    monkeypatch.setenv(pf.CENSUS_ENV, "skip")
    skipped = pf.run_census(cfg)
    assert skipped["status"] == "skipped" and skipped["findings"] == []
    monkeypatch.delenv(pf.CENSUS_ENV)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path))
    (tmp_path / f"{pf.census_key(cfg)}.json").write_text(json.dumps(
        {"fields": {"LR": {"status": "effect"}}, "findings": [], "knobs": 1,
         "continuous_values": {"LR": cfg.LR}}), encoding="utf-8")
    (tmp_path / f"{pf.maths_key(cfg)}.json").write_text(json.dumps(
        {"maths": {"spec": 3}, "findings": [{"kind": "note", "field": "x", "level": "note", "message": "m"}]}),
        encoding="utf-8")
    monkeypatch.setattr(pf.subprocess, "Popen", lambda *a, **k: pytest.fail("a cache hit must not spawn a process"))
    hit = pf.run_census(cfg)
    assert hit["cached"] is True and hit["status"] == "done" and hit["fields"]["LR"]["status"] == "effect"
    assert hit["cached_parts"] == {"knobs": True, "maths": True} and hit["maths"] == {"spec": 3}
    assert [f["field"] for f in hit["findings"]] == ["x"] and "shared_from" not in hit


def test_another_continuous_value_reuses_the_knob_census_and_runs_only_the_maths(monkeypatch, tmp_path):
    """NT-338 criterion 3: with both parts cached for one configuration, another LR runs the two maths subprocesses
    (their key is exact) and no knob shard (its census is shared)."""
    cfg = Config()
    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path))
    (tmp_path / f"{pf.census_key(cfg)}.json").write_text(json.dumps(
        {"fields": {}, "findings": [], "knobs": 0, "continuous_values": {"LR": cfg.LR}}), encoding="utf-8")
    (tmp_path / f"{pf.maths_key(cfg)}.json").write_text(json.dumps({"maths": {}, "findings": []}), encoding="utf-8")
    started = []

    class _Stop(Exception):
        pass

    def popen(cmd, *a, **k):
        started.append(cmd)
        raise _Stop

    monkeypatch.setattr(pf.subprocess, "Popen", popen)
    assert pf.run_census(cfg)["cached"] is True and started == []
    with pytest.raises(_Stop):
        pf.run_census(cfg.copy(LR=cfg.LR * 2))
    assert started and all("--maths-json" in cmd and "--census-json" not in cmd for cmd in started)


def test_the_census_runs_in_subprocesses_and_merges_their_shards(tiny_close_only_config, monkeypatch, tmp_path):
    """The real path (cold): two worker processes, each a shard of a restricted knob list; the merged result
    holds every knob once and is written to the cache."""
    cfg = tiny_close_only_config
    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path))
    knobs = ["LAMBDA_POINT", "LAMBDA_VAR", "LR", "WEIGHT_DECAY"]
    res = pf.run_census(cfg, fields=knobs, workers=2)
    assert res["status"] == "done" and res["workers"] == 2 and res["cached"] is False, res.get("reason")
    assert sorted(res["fields"]) == ["LAMBDA_POINT", "LAMBDA_VAR", "LR", "WEIGHT_DECAY"]
    assert res["findings"] == []
    # only shard 0 runs the training step; the merged used fields still hold what only the step reads
    assert {"MOMENTUM_CLIP_MIN", "TRAIN_METRICS_EVERY", "PROBE_GRADIENTS"} <= set(res["used_fields"])
    assert list(tmp_path.glob("*.json")), "the result is cached"
    again = pf.run_census(cfg, fields=knobs, workers=2)
    assert again["cached"] is True and again["fields"].keys() == res["fields"].keys()


def test_status_fields_are_small_and_the_comparator_reads_preflight_json(tmp_path):
    rec = {"mode": "warn", "passed": False, "findings": [{}], "census": {"status": "done"}}
    assert pf.status_fields(rec) == {"preflight": "warn", "preflight_ran": True, "preflight_passed": False,
                                     "preflight_census": "done",
                                     "preflight_findings": 1, "preflight_warnings": 0}
    # NT-326's fallback: the advisory share findings are counted apart (they never block)
    rec["findings"] = [{"level": "violation"}, {"level": "warning"}, {"level": "warning"}, {"level": "note"}]
    assert pf.status_fields(rec)["preflight_findings"] == 4 and pf.status_fields(rec)["preflight_warnings"] == 2
    from neural_trade.experiments.comparator import preflight_refusal

    d = tmp_path / "run"
    d.mkdir()
    assert preflight_refusal(d) is None   # a run from before the preflight: not refused
    (d / "preflight.json").write_text(json.dumps({"mode": "warn"}), encoding="utf-8")
    assert "PREFLIGHT: warn" in preflight_refusal(d)
    (d / "preflight.json").write_text(json.dumps({"mode": "block", "census": {"status": "skipped"}}), encoding="utf-8")
    assert "skipped" in preflight_refusal(d)
    (d / "preflight.json").write_text(json.dumps({"mode": "block", "census": {"status": "done"}}), encoding="utf-8")
    assert preflight_refusal(d) is None


def test_the_comparator_refuses_a_verdict_on_runs_that_used_warn(tmp_path):
    from neural_trade.experiments.comparator import compare, pair_runs
    from tests.test_comparator import _base_spec, _populate

    _populate(tmp_path, a_auc=0.60, b_auc=0.50)
    spec = _base_spec(tmp_path, min_effect=0.02)
    assert compare(spec).verdict == "A beats B"          # before: the verdict stands
    run = sorted((tmp_path / "scenarios" / "A").iterdir())[0]
    (run / "preflight.json").write_text(json.dumps({"mode": "warn", "passed": False}), encoding="utf-8")
    pairs, excluded = pair_runs(spec)
    assert len(pairs) == 4 and any("PREFLIGHT: warn" in e.reason for e in excluded)
    result = compare(spec)
    assert result.verdict == "refused" and "judgement fold" in result.refusal_reason


def test_gate_blocks_or_warns_and_writes_the_record(make_loss_model, tmp_path, monkeypatch):
    monkeypatch.setenv(pf.CENSUS_ENV, "skip")
    cfg = Config()
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    ctx = SimpleNamespace(run_dir=tmp_path)
    ok = pf.gate(cfg, requested, model, optimizers, run_context=ctx)
    assert ok["passed"] is True and ok["mode"] == "block" and ok["census"]["status"] == "skipped"
    saved = json.loads((tmp_path / "preflight.json").read_text(encoding="utf-8"))
    assert saved["passed"] is True and saved["effective_config"]["checked_fields"] >= 25
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))["preflight"] == "block"

    _silent_clamp(model)
    cfg.LAMBDA_DIR = 8.0   # the model was built at 1.0; requested below is what was asked
    requested = dict(requested, LAMBDA_DIR=8.0)
    with pytest.raises(pf.PreflightError, match="LAMBDA_DIR"):
        pf.gate(cfg, requested, model, optimizers, run_context=ctx)
    assert json.loads((tmp_path / "preflight.json").read_text(encoding="utf-8"))["passed"] is False
    cfg.PREFLIGHT = "warn"
    rec = pf.gate(cfg, requested, model, optimizers, run_context=ctx)
    assert rec["mode"] == "warn" and rec["passed"] is False
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))["preflight"] == "warn"
    assert os.environ[pf.CENSUS_ENV] == "skip"


# --------------------------------------------------------------------------------- repair round 1: optimizers
def _opt_violations(cfg, make_loss_model, main=None, indicator=None, requested=None):
    from neural_trade.training.optim import OptimizerPair, build_optimizers

    requested = requested or pf.requested_of(cfg)
    model = _model_and_optimizers(make_loss_model, cfg)[0]
    pair = build_optimizers(cfg)
    result = pf.check_effective(requested, cfg, model, OptimizerPair(main=main or pair.main,
                                                                     indicator=indicator or pair.indicator))
    return {f.field: f for f in _violations(result)}


def test_q1_a_main_optimizer_built_with_another_epsilon_is_a_violation(make_loss_model):
    import tensorflow as tf

    cfg = Config()
    main = tf.keras.optimizers.Adam(learning_rate=cfg.LR, beta_1=cfg.ADAM_BETA1, beta_2=cfg.ADAM_BETA2, epsilon=1e-3)
    bad = _opt_violations(cfg, make_loss_model, main=main)
    assert list(bad) == ["ADAM_EPSILON"] and "on the main optimizer" in bad["ADAM_EPSILON"].message
    assert "registries/optimizers.py" in bad["ADAM_EPSILON"].message and "build_adam" in bad["ADAM_EPSILON"].message


def test_q2_an_indicator_optimizer_of_another_class_is_a_violation(make_loss_model):
    import tensorflow as tf

    cfg = Config()
    ind = tf.keras.optimizers.SGD(learning_rate=cfg.LR * cfg.INDICATOR_LR_MULT)
    bad = _opt_violations(cfg, make_loss_model, indicator=ind)
    assert list(bad) == ["INDICATOR_OPTIMIZER_NAME"] and "'SGD'" not in bad["INDICATOR_OPTIMIZER_NAME"].message
    assert "effective 'sgd_momentum'" in bad["INDICATOR_OPTIMIZER_NAME"].message


def test_q3_a_main_optimizer_of_another_class_is_named_as_such_not_as_an_unreadable_beta(make_loss_model):
    import tensorflow as tf

    cfg = Config()
    bad = _opt_violations(cfg, make_loss_model, main=tf.keras.optimizers.RMSprop(learning_rate=cfg.LR))
    assert list(bad) == ["OPTIMIZER_NAME"] and "effective 'rmsprop'" in bad["OPTIMIZER_NAME"].message


def test_q4_sgd_momentum_and_nesterov_are_compared(make_loss_model):
    import tensorflow as tf

    cfg = Config(OPTIMIZER_NAME="sgd_momentum")
    main = tf.keras.optimizers.SGD(learning_rate=cfg.LR, momentum=0.0, nesterov=False)
    bad = _opt_violations(cfg, make_loss_model, main=main)
    assert set(bad) == {"SGD_MOMENTUM", "SGD_NESTEROV"}
    clean = _opt_violations(cfg, make_loss_model)
    assert clean == {}


def test_every_hyperparameter_of_the_indicator_optimizer_is_compared_too(make_loss_model):
    import tensorflow as tf

    cfg = Config()
    ind = tf.keras.optimizers.Adam(learning_rate=cfg.LR * cfg.INDICATOR_LR_MULT, beta_1=0.5, beta_2=cfg.ADAM_BETA2,
                                   epsilon=cfg.ADAM_EPSILON)
    bad = _opt_violations(cfg, make_loss_model, indicator=ind)
    assert list(bad) == ["ADAM_BETA1"] and "indicator optimizer" in bad["ADAM_BETA1"].message
    ind = tf.keras.optimizers.Adam(learning_rate=cfg.LR, beta_1=cfg.ADAM_BETA1, beta_2=cfg.ADAM_BETA2,
                                   epsilon=cfg.ADAM_EPSILON)   # the multiplier is lost
    assert list(_opt_violations(cfg, make_loss_model, indicator=ind)) == ["INDICATOR_LR_MULT"]


def test_weight_decay_is_compared_when_only_the_indicator_optimizer_is_adamw(make_loss_model):
    import tensorflow as tf

    cfg = Config(INDICATOR_OPTIMIZER_NAME="adamw")
    assert _opt_violations(cfg, make_loss_model) == {}
    wrong = tf.keras.optimizers.experimental.AdamW(learning_rate=cfg.LR * cfg.INDICATOR_LR_MULT, weight_decay=0.5,
                                                   beta_1=cfg.ADAM_BETA1, beta_2=cfg.ADAM_BETA2,
                                                   epsilon=cfg.ADAM_EPSILON)
    bad = _opt_violations(cfg, make_loss_model, indicator=wrong)
    assert list(bad) == ["WEIGHT_DECAY"] and "indicator optimizer" in bad["WEIGHT_DECAY"].message


def test_a_plugin_optimizer_name_is_not_judged_by_a_class_it_does_not_have(make_loss_model):
    from neural_trade.training.optim import build_optimizers

    cfg = Config(OPTIMIZER_NAME="my_plugin_optimizer")
    requested = pf.requested_of(cfg)
    model = make_loss_model(config=cfg, lambda_point=cfg.LAMBDA_POINT, lambda_dir=cfg.LAMBDA_DIR,
                            lambda_local_trend=cfg.LAMBDA_LOCAL_TREND, lambda_global_trend=cfg.LAMBDA_GLOBAL_TREND,
                            lambda_extended_trend=cfg.LAMBDA_EXTENDED_TREND)
    res = pf.check_effective(requested, cfg, model, build_optimizers(Config()))   # an adam, whatever the plugin built
    assert _violations(res) == []


# --------------------------------------------------------------------------------- repair round 1: rows and names
def test_every_used_field_has_a_row_with_its_requested_and_effective_value(make_loss_model):
    cfg = Config()
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    used = ["LOOKBACK", "T_PERP_DIM", "HORIZON_STEPS", "LAMBDA_HD", "LR"]
    res = pf.check_effective(requested, cfg, model, optimizers, used_fields=used)
    for name in used:
        row = res["fields"][name]
        assert row["requested"] == requested[name] and "effective" in row and row["status"] == "equal"
    assert res["fields"]["LOOKBACK"]["source"] == "config" and res["fields"]["LAMBDA_HD"]["source"] == "live"
    cfg.T_PERP_DIM = 24      # written after the snapshot: the row says so
    res = pf.check_effective(requested, cfg, model, optimizers, used_fields=used)
    assert res["fields"]["T_PERP_DIM"]["status"] == "violation" and res["fields"]["T_PERP_DIM"]["effective"] == 24


def _change_the_clip(model):
    model.grad_clip_norm = 1.0


def _write_the_config(cfg):
    cfg.T_PERP_DIM = 24


def test_the_code_that_changed_a_clip_a_config_field_or_an_optimizer_is_named(make_loss_model):
    cfg = Config()
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    _change_the_clip(model)
    _write_the_config(cfg)
    import tensorflow as tf

    tf.keras.backend.set_value(optimizers.main.learning_rate, cfg.LR / 2)
    bad = {f.field: f for f in _violations(pf.check_effective(requested, cfg, model, optimizers))}
    assert "_change_the_clip" in bad["GRAD_CLIP_NORM"].message and "test_preflight.py" in bad["GRAD_CLIP_NORM"].message
    assert "_write_the_config" in bad["T_PERP_DIM"].message
    assert "build_adam" in bad["LR"].message and "registries/optimizers.py" in bad["LR"].message
    assert "optimizer writes are not traced" in bad["LR"].message


# --------------------------------------------------------------------------------- repair round 2
def _write_the_weight_through_the_setter(model):
    model.lambda_hd = 0.0


def test_a_traced_write_of_a_loss_weight_that_holds_the_live_value_is_named(make_loss_model):
    cfg = Config()
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    _write_the_weight_through_the_setter(model)
    bad = {f.field: f for f in _violations(pf.check_effective(requested, cfg, model, optimizers))}
    assert "the last write of this weight is" in bad["LAMBDA_HD"].message
    assert "_write_the_weight_through_the_setter" in bad["LAMBDA_HD"].message
    assert "test_preflight.py" in bad["LAMBDA_HD"].detail["changed_by"]


@pytest.mark.parametrize("assign", ["variable", "property"])
def test_a_direct_assign_of_a_loss_weight_does_not_blame_the_constructor_and_names_the_holder(make_loss_model,
                                                                                              assign):
    cfg = Config()
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    assert pf.last_writer(model, "hd") is not None            # the constructor's traced write of the right value
    if assign == "variable":
        model._lambda_vars["hd"].assign(0.0)
    else:
        model.lambda_hd.assign(0.0)                            # the getter returns the tf.Variable
    res = pf.check_effective(requested, cfg, model, optimizers)
    bad = {f.field: f for f in _violations(res)}
    msg = bad["LAMBDA_HD"].message
    assert "requested 0.1, effective 0.0" in msg
    assert "no traced write of the current value" in msg and "_lambda_vars['hd']" in msg
    assert "custom_model.py" not in msg and "__init__" not in msg
    assert bad["LAMBDA_HD"].detail["changed_by"] is None
    # NT-338 criterion 6: the holder is in the row's detail too, not only in the message
    assert "_lambda_vars['hd']" in bad["LAMBDA_HD"].detail["holder"]
    assert res["fields"]["LAMBDA_HD"]["holder"] == bad["LAMBDA_HD"].detail["holder"]


def test_an_untraced_write_of_the_clip_or_of_the_config_puts_the_holder_in_the_detail(make_loss_model):
    """NT-338 criterion 6: the clip's variable assigned directly, and a Config field written past its traced
    ``__setattr__``: no writer is named, and the row's detail says what holds the value."""
    cfg = Config()
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    model._grad_clip_norm_var.assign(1.0)
    object.__setattr__(cfg, "T_PERP_DIM", 24)
    res = pf.check_effective(requested, cfg, model, optimizers)
    bad = {f.field: f for f in _violations(res)}
    assert bad["GRAD_CLIP_NORM"].detail["changed_by"] is None
    assert "_grad_clip_norm_var" in bad["GRAD_CLIP_NORM"].detail["holder"]
    assert bad["T_PERP_DIM"].detail["changed_by"] is None and bad["T_PERP_DIM"].detail["holder"] == "the Config"
    assert res["fields"]["T_PERP_DIM"]["holder"] == "the Config" and "held by the Config" in bad["T_PERP_DIM"].message


def test_the_census_reads_what_only_the_training_step_reads_and_leaves_its_baseline_unchanged(census_cfg):
    """MOMENTUM_CLIP_MIN/MAX (the learned-period clip), TRAIN_METRICS_EVERY and PROBE_GRADIENTS are read only by
    CustomTrainModel.train_step: the census runs one step, so they are used fields (rows); the step does not
    change the base model the knobs are compared with."""
    c = pf._Census(census_cfg)
    assert c.step_error is None
    for name in ("MOMENTUM_CLIP_MIN", "MOMENTUM_CLIP_MAX", "TRAIN_METRICS_EVERY", "PROBE_GRADIENTS"):
        assert name in c.step_reads
        assert name not in c.loss_reads and name not in c.reads   # the stages of a knob are decided as before
    assert c._loss_obs(c.cfg, c.base) == c.base_obs
    res = pf.census(census_cfg, fields=[])
    assert {"MOMENTUM_CLIP_MIN", "TRAIN_METRICS_EVERY"} <= set(res["used_fields"])
    assert res["findings"] == []


def test_a_training_step_the_census_cannot_run_is_a_finding(census_cfg, monkeypatch):
    from neural_trade.training.custom_model import CustomTrainModel

    def broken(self, data):
        raise RuntimeError("injected")

    monkeypatch.setattr(CustomTrainModel, "train_step", broken)
    res = pf.census(census_cfg, fields=[])
    assert [(f["kind"], f["field"]) for f in res["findings"]] == [("census_error", "(train_step)")]
    assert "injected" in res["findings"][0]["message"]


# --------------------------------------------------------------------------------- repair round 1: declarations
def test_lambda_inter_is_declared_inactive_when_every_layer_regulariser_is_zero(census_cfg):
    spec = Config.field_specs()["LAMBDA_INTER"]
    cfg = census_cfg.copy(DIRECTION_SKIP_L2=0.0, REG_MOMENTUM_L2=0.0, INDICATOR_L2=0.0)
    assert cfg.DIRECTION_SKIP is True and spec.inactive_reason(cfg.to_dict())
    res = pf.census(cfg, fields=["LAMBDA_INTER"])
    assert res["fields"]["LAMBDA_INTER"]["status"] == "declared_inactive" and res["findings"] == []
    # with the skip's L2 on it has an effect and the declaration does not apply
    cfg = census_cfg.copy(DIRECTION_SKIP_L2=1e-4, REG_MOMENTUM_L2=0.0, INDICATOR_L2=0.0)
    assert spec.inactive_reason(cfg.to_dict()) is None
    assert pf.census(cfg, fields=["LAMBDA_INTER"])["fields"]["LAMBDA_INTER"]["status"] == "effect"


def test_patience_is_declared_inactive_without_the_plateau_callback_and_casimir_stays_non_strict():
    from neural_trade.core.config import Lacks

    specs = Config.field_specs()
    assert specs["PATIENCE"].inactive_reason(Config(CALLBACKS=["early_stopping"]).to_dict())
    assert specs["PATIENCE"].inactive_reason(Config(CALLBACKS=["early_stopping", "reduce_lr_on_plateau"]).to_dict()) is None
    assert isinstance(specs["PATIENCE"].inactive_when[0]["when"]["CALLBACKS"], Lacks)
    # item 9 asked to drop LAMBDA_CASIMIR's declaration; two shipped configs show it at 0 at initialisation
    # (runs/impl_logs/nt-325/round1/shipped_configs.txt), so it stays, non-strict
    assert [r["strict"] for r in specs["LAMBDA_CASIMIR"].inactive_when] == [False]
    assert "BATCH_SIZE" not in specs["PATIENCE"].census_exempt   # the read-back comment is about PATIENCE only


# --------------------------------------------------------------------------------- repair round 1: gate and cache
def test_the_gate_does_not_run_or_block_when_nothing_trains(make_loss_model, tmp_path):
    cfg = Config(MODEL_PATH=str(tmp_path / "elsewhere" / "weights.h5"))
    requested = pf.requested_of(cfg)
    model, optimizers = _model_and_optimizers(make_loss_model, cfg)
    _silent_clamp(model)
    cfg.LAMBDA_DIR = 8.0   # a violation that would block a training run
    requested = dict(requested, LAMBDA_DIR=8.0)
    ctx = SimpleNamespace(run_dir=tmp_path)
    rec = pf.gate(cfg, requested, model, optimizers, run_context=ctx, trains=False)
    assert rec["ran"] is False and rec["passed"] is None and "no training" in rec["reason"]
    saved = json.loads((tmp_path / "preflight.json").read_text(encoding="utf-8"))
    assert saved["ran"] is False
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))["preflight_ran"] is False
    # NT-338 criterion 5: nothing shows that the weights it loads were trained under a passing preflight, so a verdict
    # refuses the run (before NT-338 it was not refused)
    assert saved["weights_preflight"]["verdict"] == "unknown"
    from neural_trade.experiments.comparator import preflight_refusal
    assert "trained nothing" in preflight_refusal(tmp_path)


def test_the_cache_lives_under_runs_by_default_is_ignored_by_git_and_is_pruned(tmp_path, monkeypatch):
    import subprocess
    import time

    monkeypatch.delenv(pf.CACHE_ENV, raising=False)
    cache = pf._cache_dir()
    assert cache.parts[-2:] == ("runs", "preflight_cache") or cache.name == "neural_trade_preflight_cache"
    repo = Path(__file__).resolve().parent.parent
    if (repo / ".git").exists() or (repo / ".git").is_file():
        out = subprocess.run(["git", "check-ignore", "-q", "runs/preflight_cache/x.json"], cwd=repo)
        assert out.returncode == 0, "runs/preflight_cache/ must be in .gitignore"
    old, fresh, big = tmp_path / "old.json", tmp_path / "fresh.json", tmp_path / "big.json"
    for p, size in ((old, 10), (fresh, 10), (big, 3000)):
        p.write_text("x" * size, encoding="utf-8")
    now = time.time()
    long_ago = now - 40 * 86400
    os.utime(old, (long_ago, long_ago))
    os.utime(big, (now - 60, now - 60))     # explicit ages: the oldest goes first above the size limit, and the
    os.utime(fresh, (now, now))             # write order alone left fresh older than big under load (a flake)
    assert pf.prune_cache(tmp_path, max_age_days=30, max_bytes=2000) == 2   # old by age, then big by size
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["fresh.json"]


PLUGIN = """
import tensorflow as tf
from neural_trade.registries.optimizers import Optimizers


@Optimizers.register(name="plugin_adam", tags=["plugin"])
def build_plugin_adam(config, learning_rate=None):
    return tf.keras.optimizers.Adam(learning_rate=config.LR if learning_rate is None else learning_rate)
"""


def test_the_census_loads_plugins_so_a_plugin_optimizer_resolves_and_the_key_follows_the_plugin(
        tiny_close_only_config, tmp_path, monkeypatch):
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "my_opt.py").write_text(PLUGIN, encoding="utf-8")
    cfg = tiny_close_only_config.copy(PLUGINS_DIR=str(plug), OPTIMIZER_NAME="plugin_adam")
    key = pf.census_key(cfg)
    assert key != pf.census_key(cfg.copy(PLUGINS_DIR=None, OPTIMIZER_NAME="adam"))
    (plug / "my_opt.py").write_text(PLUGIN + "\n# edited\n", encoding="utf-8")
    assert pf.census_key(cfg) != key
    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path / "cache"))
    res = pf.run_census(cfg, fields=["LR"], workers=1)    # the subprocess must load the plugin to build the model
    assert res["status"] == "done", res.get("reason")
    assert res["findings"] == [] and res["fields"]["LR"]["status"] == "effect"
    assert "LR" in res["used_fields"]


# --------------------------------------------------------------------------------- NT-338
# 1. Every knob goes through every census stage, a declared one included: a wrong declaration fails at whatever stage
#    the knob acts (QA of NT-325, mutations M2b and M2c).
def test_a_wrong_declaration_on_a_gradient_stage_knob_is_stale(census_cfg, monkeypatch):
    """INDICATOR_GRAD_MULT scales the backward pass of the indicator logits only: the loss is unchanged, the
    gradients are not. Declared inactive by mistake, it fails at the gradient stage (before NT-338 a declared knob was
    checked at the loss stage only, and passed)."""
    _with_spec(monkeypatch, "INDICATOR_GRAD_MULT",
               inactive_when=({"when": {}, "reason": "wrong on purpose", "strict": True},))
    res = pf.census(census_cfg, fields=["INDICATOR_GRAD_MULT"])
    row = res["fields"]["INDICATOR_GRAD_MULT"]
    assert row["status"] == "stale_declaration" and row["stage"] == "gradient", row
    assert [(f["kind"], f["field"]) for f in res["findings"]] == [("stale_declaration", "INDICATOR_GRAD_MULT")]


@pytest.mark.parametrize("optimizer, knobs", [("adam", ["LR", "INDICATOR_LR_MULT"]), ("adamw", ["WEIGHT_DECAY"])])
def test_a_wrong_declaration_on_an_update_stage_knob_is_stale(census_cfg, monkeypatch, optimizer, knobs):
    """A learning rate, its indicator multiplier and adamw's weight decay show only in the parameter updates. A
    declaration that says they do nothing under this optimizer fails at the update stage (M2b, M2c)."""
    cfg = census_cfg.copy(OPTIMIZER_NAME=optimizer, INDICATOR_OPTIMIZER_NAME=optimizer)
    for knob in knobs:
        _with_spec(monkeypatch, knob, inactive_when=({"when": {"OPTIMIZER_NAME": (optimizer,)},
                                                      "reason": "wrong on purpose", "strict": True},))
    res = pf.census(cfg, fields=knobs)
    for knob in knobs:
        row = res["fields"][knob]
        assert row["status"] == "stale_declaration" and row["stage"] == "optimizer_update", (knob, row)
    assert sorted(f["field"] for f in res["findings"]) == sorted(knobs)
    assert {f["kind"] for f in res["findings"]} == {"stale_declaration"}


# 2. The hinge knobs are observed at the activated state of the hinges, so a hinge the code stops reading fails.
_HINGES = ["LAMBDA_VAC", "LAMBDA_IFE", "RHO_MAX", "LAMBDA_CASIMIR"]


def test_the_hinge_knobs_show_their_effect_at_the_activated_state(census_cfg):
    """On the tiny config the vacuum bandwidth and IFE are 0 at initialisation (their knobs move no initial loss term,
    no gradient and no update); at the activated state every hinge is live and each knob moves its own term."""
    res = pf.census(census_cfg, fields=_HINGES)
    rows = res["fields"]
    assert res["findings"] == []
    for name, term in (("LAMBDA_VAC", "vac_val"), ("LAMBDA_IFE", "ife_val"), ("RHO_MAX", "ife_val")):
        assert rows[name]["status"] == "effect" and rows[name]["stage"] == "activated_loss", (name, rows[name])
        assert rows[name]["effect"]["observable"] == f"activated.{term}"
        assert rows[name]["declared_inactive"]          # the non-strict declaration stays, as documentation
    assert rows["LAMBDA_CASIMIR"]["status"] == "effect"  # live at initialisation on this config already


def _vac_threshold_fixed(monkeypatch):
    import neural_trade.losses.functions as lf
    real = lf.vacuum_bandwidth_loss
    monkeypatch.setattr(lf, "vacuum_bandwidth_loss",
                        lambda model, *prices, lambda_vac=None: real(model, *prices, lambda_vac=1.0))


def _ife_threshold_fixed(monkeypatch):
    import neural_trade.losses.functions as lf
    real = lf.information_flow_entropy_loss
    monkeypatch.setattr(lf, "information_flow_entropy_loss",
                        lambda model, *prices, rho_max=None: real(model, *prices, rho_max=0.95))


def _weight_fixed(key):
    def mutate(monkeypatch):
        from neural_trade.training.custom_model import CustomTrainModel
        real_init = CustomTrainModel.__init__

        def init(self, *a, **k):
            real_init(self, *a, **k)
            self._lambda_vars[key].assign(0.1)   # the configured value never reaches the loss

        monkeypatch.setattr(CustomTrainModel, "__init__", init)
    return mutate


@pytest.mark.parametrize("dead, mutate", [("LAMBDA_VAC", _vac_threshold_fixed), ("RHO_MAX", _ife_threshold_fixed),
                                          ("LAMBDA_IFE", _weight_fixed("ife")),
                                          ("LAMBDA_CASIMIR", _weight_fixed("casimir"))])
def test_a_hinge_knob_the_code_stops_reading_fails_the_census(census_cfg, monkeypatch, dead, mutate):
    """The code stops reading one hinge knob (a fixed threshold, a fixed weight): that knob is a ``no_effect``
    finding, and the other three hinge knobs still show their effect. Before NT-338 the same mutations passed: the
    hinge knobs' declarations excused any knob that showed nothing at initialisation."""
    mutate(monkeypatch)
    res = pf.census(census_cfg, fields=_HINGES)
    assert res["fields"][dead]["status"] == "no_effect", res["fields"][dead]
    assert [(f["kind"], f["field"]) for f in res["findings"]] == [("no_effect", dead)]
    assert "nothing the census measures depends on it at these values" in res["findings"][0]["message"]
    for other in _HINGES:
        if other != dead:
            assert res["fields"][other]["status"] == "effect", (other, res["fields"][other])


def test_rho_max_is_declared_inactive_when_the_ife_weight_is_zero(census_cfg):
    """With LAMBDA_IFE 0 the IFE term is 0 at any threshold, even at the activated state: RHO_MAX's strict declaration
    applies (it comes before the hinge's non-strict one) and the census agrees with it."""
    cfg = census_cfg.copy(LAMBDA_IFE=0.0)
    reason, strict = Config.field_specs()["RHO_MAX"].inactive_rule(cfg.to_dict())
    assert strict and "LAMBDA_IFE is 0" in reason
    res = pf.census(cfg, fields=["RHO_MAX", "LAMBDA_IFE"])
    assert res["fields"]["RHO_MAX"]["status"] == "declared_inactive" and res["findings"] == []
    assert res["fields"]["LAMBDA_IFE"]["stage"] == "activated_loss"    # moved from 0 to 1, the term comes alive


# 3. Configurations that differ only in continuous values share one knob census.
def test_a_configuration_that_differs_only_in_continuous_values_is_served_the_shared_census(census_cfg, monkeypatch,
                                                                                            tmp_path):
    """The real path: the first configuration's census runs in a subprocess; the second (another LR and LAMBDA_HD, the
    same zero states) is served from it without a subprocess, and says which values the census was computed on."""
    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path))
    knobs = ["LAMBDA_HD", "LR"]
    first = pf.run_census(census_cfg, fields=knobs, workers=1)
    assert first["status"] == "done" and first["cached"] is False and "shared_from" not in first, first.get("reason")
    assert first["findings"] == []          # a clean result: kept as its own and as the shared one
    assert (tmp_path / f"{first['exact_key']}.json").exists() and (tmp_path / f"{first['key']}.json").exists()
    monkeypatch.setattr(pf.subprocess, "Popen", lambda *a, **k: pytest.fail("the shared census must not run again"))
    other = census_cfg.copy(LR=census_cfg.LR * 3, LAMBDA_HD=0.4)
    second = pf.run_census(other, fields=knobs, workers=1)
    assert second["cached"] is True and second["key"] == first["key"] and second["fields"] == first["fields"]
    assert second["shared_from"] == {"LAMBDA_HD": {"census": census_cfg.LAMBDA_HD, "this_config": 0.4},
                                     "LR": {"census": census_cfg.LR, "this_config": census_cfg.LR * 3}}


# 5. A run that trains nothing records where its weights come from; the comparator refuses it unless they passed.
def _trained_record(run_dir: Path, age_s: float = 60.0, **changes) -> None:
    import time
    rec = {"version": 1, "mode": "block", "ran": True, "passed": True, "census": {"status": "done"},
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - age_s))}
    rec.update(changes)
    (run_dir / "preflight.json").write_text(json.dumps(rec), encoding="utf-8")


@pytest.mark.parametrize("trained, verdict", [({}, "passed"), ({"mode": "warn"}, "not_passed"),
                                              ({"passed": False}, "not_passed"),
                                              ({"census": {"status": "skipped"}}, "not_passed"),
                                              (None, "unknown")])
def test_a_load_only_run_records_its_weights_provenance_and_is_refused_unless_they_passed(tmp_path, trained, verdict):
    from neural_trade.experiments.comparator import preflight_refusal

    run = tmp_path / "run"
    run.mkdir()
    if trained is not None:
        _trained_record(run, **trained)
    (run / "weights.h5").write_bytes(b"weights written after the preflight of their training")
    cfg = Config(MODEL_PATH=str(run / "weights.h5"))
    rec = pf.gate(cfg, pf.requested_of(cfg), None, None, run_context=SimpleNamespace(run_dir=run), trains=False)
    assert rec["ran"] is False and rec["weights_preflight"]["verdict"] == verdict, rec["weights_preflight"]
    saved = json.loads((run / "preflight.json").read_text(encoding="utf-8"))
    assert saved["ran"] is False and saved["weights_preflight"]["verdict"] == verdict   # read before replacing it
    refusal = preflight_refusal(run)
    if verdict == "passed":
        assert refusal is None
    else:
        assert "trained nothing" in refusal and saved["weights_preflight"]["reason"] in refusal


def test_weights_older_than_the_record_beside_them_have_no_known_provenance_and_a_chain_of_loads_keeps_it(tmp_path):
    import time
    run = tmp_path / "run"
    run.mkdir()
    weights = run / "weights.h5"
    weights.write_bytes(b"w")
    old = time.time() - 3600
    os.utime(weights, (old, old))
    _trained_record(run)          # a preflight 60 s ago: after these weights were written
    stale = pf.weights_provenance(weights)
    assert stale["verdict"] == "unknown" and "predate" in stale["reason"]
    os.utime(weights, None)       # written now: after the preflight
    first = pf.weights_provenance(weights)
    assert first["verdict"] == "passed" and first["record"].endswith("preflight.json")
    (run / "preflight.json").write_text(json.dumps({"mode": "block", "ran": False, "weights_preflight": first}),
                                        encoding="utf-8")
    again = pf.weights_provenance(weights)   # a second load from the same run directory
    assert again["verdict"] == "passed" and again["via"].endswith("preflight.json")
    (run / "preflight.json").write_text(json.dumps({"mode": "block", "ran": False}), encoding="utf-8")
    assert pf.weights_provenance(weights)["verdict"] == "unknown"   # a pre-NT-338 load-only record


# 6. Shard 0 runs the census's training step too, so it holds one knob fewer.
def test_shard_0_holds_one_knob_fewer_than_the_plain_round_robin_and_every_knob_runs_once():
    names = [n for n, s in Config.field_specs().items() if s.is_knob]
    heavy = {"T_PERP_DIM", "VACUUM_E_MAX", "INDICATOR_GRAD_MULT", "REG_MOMENTUM_L2", "DIRECTION_SKIP_L2"}
    for n_knobs in (len(names), 40, 35, 4, 1):
        subset = (names * 2)[:n_knobs] if n_knobs > len(names) else names[:n_knobs]
        subset = list(dict.fromkeys(subset)) + [f"X{i}" for i in range(n_knobs - len(dict.fromkeys(subset)))]
        for k in (2, 3, 5):
            parts = pf.shard_knobs(subset, heavy, k)
            assert sorted(n for p in parts for n in p) == sorted(subset)
            order = [n for n in subset if n in heavy] + [n for n in subset if n not in heavy]
            plain0 = len(order[0::k])
            assert len(parts[0]) == plain0 - 1, (n_knobs, k, [len(p) for p in parts])
            heavy_counts = [sum(n in heavy for n in p) for p in parts]
            assert max(heavy_counts) - min(heavy_counts) <= 1      # the costly knobs stay spread
    assert pf.shard_knobs(["A", "B"], set(), 1) == [["A", "B"]]  # one shard keeps everything


# --------------------------------------------------------------------------------- NT-338 repair round 1 (qa-deep)
# The CustomTrainModel's loss-weight arguments were read from the plain Config, so the census never recorded them as
# loss reads and skipped the later stages of LAMBDA_POINT, LAMBDA_DIR and LAMBDA_EXTENDED_TREND: at small direction
# weights the loss stage alone reported a false no_effect, and the shared cache passed it on to other configurations.
_B_CORNER = dict(LAMBDA_DIR=0.1, LAMBDA_DIR_OUTER=0.1, LAMBDA_CRPS=10.0, LAMBDA_VAR=10.0, LAMBDA_NLL_OUTER=10.0,
                 LAMBDA_POINT=10.0, LAMBDA_SHORT=10.0, LAMBDA_LONG=10.0)


def test_the_block_b_corner_gives_lambda_dir_an_effect_and_no_finding():
    """A corner of the screen campaign's block B (``configs/screens/campaign_l1/B_loss_weights.yaml``: each weight in
    [0.1x, 10x]) on the reference config: the direction loss weighted 0.01 against point, CRPS and NLL weights of 10.
    Moving LAMBDA_DIR changes the total by less than the loss stage's tolerance; it moves the gradient on the direction
    skip's variables by half. Before the repair its gradient stage was skipped (the read was not recorded): no_effect."""
    res = pf.census(Config().copy(**_B_CORNER), fields=["LAMBDA_DIR", "LAMBDA_DIR_OUTER", "LAMBDA_POINT"])
    assert res["findings"] == [], res["findings"]
    assert {n: r["status"] for n, r in res["fields"].items()} == {"LAMBDA_DIR": "effect", "LAMBDA_DIR_OUTER": "effect",
                                                                  "LAMBDA_POINT": "effect"}
    # at the ordinary move, at the gradient stage (NT-386: a further move would show it at the loss stage, so a
    # gradient stage that missed it would pass unnoticed; NT-338's re-QA mutations MB and MD are caught here)
    assert res["fields"]["LAMBDA_DIR"]["stage"] == "gradient", res["fields"]["LAMBDA_DIR"]
    assert not any("escalated_to" in r for r in res["fields"].values())


def test_every_knob_that_moves_the_loss_or_a_gradient_has_its_read_recorded(census_cfg):
    """The census skips the activated and gradient stages of a knob that neither the model build nor the loss reads,
    so a knob those stages can move must be in the recorded reads, whatever path the code reads it by (the
    constructor's arguments included); otherwise another configuration, where the loss stage misses it, would get a
    false no_effect."""
    c = pf._Census(census_cfg, step=False)
    specs = Config.field_specs()
    assert {"LAMBDA_POINT", "LAMBDA_DIR", "LAMBDA_EXTENDED_TREND"} <= c.loss_reads
    for name, spec in specs.items():
        if not spec.is_knob or spec.census_exempt:
            continue
        row = c.knob(spec)
        if row.get("stage") in ("loss", "activated_loss", "gradient_clip", "gradient"):
            assert name in c.reads | c.loss_reads, (name, row["stage"])


def test_a_finding_computed_for_one_configuration_is_never_served_to_another(monkeypatch, tmp_path):
    """The sharing rule (NT-338 repair round 1): a shared knob-census entry that carries a finding, computed for other
    continuous values, is not served; the configuration is computed itself. A configuration's own result, findings
    included, is kept under its exact key and served back to it. A result without any finding is shared."""
    cfg, small = Config(), Config().copy(LAMBDA_DIR=0.1)
    assert pf.census_key(cfg) == pf.census_key(small) and pf.census_exact_key(cfg) != pf.census_exact_key(small)
    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path))
    finding = {"kind": "no_effect", "field": "LAMBDA_DIR", "level": "violation", "message": "m"}

    def entry(findings):
        return json.dumps({"fields": {}, "findings": findings, "knobs": 0, "continuous_values": {"LAMBDA_DIR": 0.1}})

    started = []

    class _Stop(Exception):
        pass

    def popen(cmd, *a, **k):
        started.append(cmd)
        raise _Stop

    monkeypatch.setattr(pf.subprocess, "Popen", popen)
    (tmp_path / f"{pf.census_key(cfg)}.json").write_text(entry([finding]), encoding="utf-8")
    with pytest.raises(_Stop):                 # the shared entry carries a finding: computed for this config instead
        pf.run_census(cfg, maths=False)
    assert started and all("--census-json" in cmd for cmd in started)
    started.clear()
    (tmp_path / f"{pf.census_exact_key(small)}.json").write_text(entry([finding]), encoding="utf-8")
    own = pf.run_census(small, maths=False)    # its own result, its finding included
    assert started == [] and own["cached"] is True and [f["field"] for f in own["findings"]] == ["LAMBDA_DIR"]
    assert "shared_from" not in own
    (tmp_path / f"{pf.census_key(cfg)}.json").write_text(entry([]), encoding="utf-8")
    shared = pf.run_census(cfg, maths=False)   # a clean result is shared, with the values it was computed on
    assert started == [] and shared["findings"] == []
    assert shared["shared_from"] == {"LAMBDA_DIR": {"census": 0.1, "this_config": cfg.LAMBDA_DIR}}


@pytest.mark.slow
@pytest.mark.parametrize("small", ["block B corner", "LAMBDA_VAR 1e-6"])
def test_the_shared_census_gives_no_configuration_a_finding_it_does_not_have_alone(monkeypatch, tmp_path, small):
    """Both orders through the real path (subprocesses, one cache): a small-weight configuration and the reference
    config. Each is first computed alone in its own cache; then both in one cache, the small-weight one first, and again
    the reference first. Neither gets a finding it does not have alone.

    * The block B corner: before the repair its false LAMBDA_DIR no_effect (the constructor's reads went unrecorded)
      was served to the reference config after it (qa-deep's poison_qa.log), which it blocks.
    * LAMBDA_VAR at 1e-6: even with every read recorded, a weight that small moved no observable above the census's
      tolerance at x1.5 on this machine. Before NT-386 its own census gave a false no_effect
      (``runs/impl_logs/nt-338/tiny_weights.log``) that only the sharing rule kept from the reference config; since
      NT-386 the census moves it further and finds its effect (on the Linux CI build of run 51217256274 it already
      showed at x1.5), so neither configuration has a finding alone."""
    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    knobs = ["LAMBDA_DIR", "LAMBDA_DIR_OUTER", "LAMBDA_VAR"]
    changes = _B_CORNER if small == "block B corner" else {"LAMBDA_VAR": 1e-6}
    configs = {small: Config().copy(**changes), "reference": Config()}

    def findings(cfg, cache):
        monkeypatch.setenv(pf.CACHE_ENV, str(cache))
        res = pf.run_census(cfg, fields=knobs, workers=1)
        assert res["status"] == "done", res.get("reason")
        return {(f["kind"], f["field"], f.get("level", "violation")) for f in res["findings"]}

    alone = {label: findings(cfg, tmp_path / f"alone {label}") for label, cfg in configs.items()}
    # NT-386 repair: a weight observed only at a further move carries a note, which never blocks (LAMBDA_VAR at 1e-6
    # on this machine); neither configuration has a violation alone
    blocking = {label: {f for f in got if f[2] != "note"} for label, got in alone.items()}
    assert blocking == {small: set(), "reference": set()}, alone
    assert all(f[0] == "below_resolution" for got in alone.values() for f in got), alone
    for first, second in ((small, "reference"), ("reference", small)):
        cache = tmp_path / f"{first} first"
        for label in (first, second):
            assert findings(configs[label], cache) <= alone[label], (first, label)
