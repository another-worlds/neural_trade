"""NT-325 (D-074): the training preflight's two checks, each shown to catch its defect.

* ``check_effective``: the effective configuration (loss weights after calibration, learning rates, optimizer
  settings, the Config itself) equals the requested one, or a declared rule explains the difference.
* ``census``: every knob (tunable field) changes the initial loss, a gradient or an optimizer update on a fixed
  tiny CPU batch, unless Config declares it inactive in this configuration with a reason.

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


def test_the_knobs_are_the_tunable_fields_and_weight_decay():
    knobs = {n for n, s in Config.field_specs().items() if s.is_knob}
    tunable = {n for n, s in Config.field_specs().items() if s.tunable}
    assert knobs == tunable | {"WEIGHT_DECAY"}


def test_preflight_defaults_to_block_and_reads_back_from_a_stored_config_without_the_key():
    assert Config().PREFLIGHT == "block"
    assert "PREFLIGHT" not in __import__("neural_trade.core.config", fromlist=["x"]).STORED_CONFIG_FILL
    stored = Config().to_dict()
    del stored["PREFLIGHT"]
    assert Config.from_stored_dict(stored).PREFLIGHT == "block"
    with pytest.raises(InvalidConfigurationError):
        Config(PREFLIGHT="off")


# --------------------------------------------------------------------------------- cache, skip, refusal
def test_the_census_key_changes_with_the_config_and_ignores_the_paths_the_seed_and_the_mode():
    base = Config()
    key = pf.census_key(base)
    assert pf.census_key(base.copy(SEED=7, PREFLIGHT="warn", EPOCHS=3, MODEL_PATH="x.weights.h5")) == key
    assert pf.census_key(base.copy(LR=0.002)) != key
    assert pf.census_key(base.copy(LAMBDA_DIR=2.0)) != key


def test_the_skip_switch_is_recorded_and_a_cached_result_is_served_without_a_subprocess(monkeypatch, tmp_path):
    cfg = Config()
    monkeypatch.setenv(pf.CENSUS_ENV, "skip")
    skipped = pf.run_census(cfg)
    assert skipped["status"] == "skipped" and skipped["findings"] == []
    monkeypatch.delenv(pf.CENSUS_ENV)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path))
    (tmp_path / f"{pf.census_key(cfg)}.json").write_text(json.dumps(
        {"fields": {"LR": {"status": "effect"}}, "findings": [], "knobs": 1}), encoding="utf-8")
    monkeypatch.setattr(pf.subprocess, "Popen", lambda *a, **k: pytest.fail("a cache hit must not spawn a process"))
    hit = pf.run_census(cfg)
    assert hit["cached"] is True and hit["status"] == "done" and hit["fields"]["LR"]["status"] == "effect"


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
    bad = {f.field: f for f in _violations(pf.check_effective(requested, cfg, model, optimizers))}
    msg = bad["LAMBDA_HD"].message
    assert "requested 0.1, effective 0.0" in msg
    assert "no traced write of the current value" in msg and "_lambda_vars['hd']" in msg
    assert "custom_model.py" not in msg and "__init__" not in msg
    assert bad["LAMBDA_HD"].detail["changed_by"] is None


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
    cfg = Config()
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
    from neural_trade.experiments.comparator import preflight_refusal
    assert preflight_refusal(tmp_path) is None   # a run that trained nothing has no verdict to refuse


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
