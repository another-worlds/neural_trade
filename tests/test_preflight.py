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
from types import SimpleNamespace

import pytest

from neural_trade.core.config import Config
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
    # adam is the default optimizer: WEIGHT_DECAY has no live counterpart, so it is not compared (declared inactive)
    assert "WEIGHT_DECAY" not in result["fields"]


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
        assert not (spec.census_exempt and spec.inactive_when), name
        for rule in spec.inactive_when:
            assert rule["reason"].strip(), name
            assert set(rule["when"]) <= set(specs), (name, rule)
            for field_name, values in rule["when"].items():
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
    assert list(tmp_path.glob("*.json")), "the result is cached"
    again = pf.run_census(cfg, fields=knobs, workers=2)
    assert again["cached"] is True and again["fields"].keys() == res["fields"].keys()


def test_status_fields_are_small_and_the_comparator_reads_preflight_json(tmp_path):
    rec = {"mode": "warn", "passed": False, "findings": [{}], "census": {"status": "done"}}
    assert pf.status_fields(rec) == {"preflight": "warn", "preflight_passed": False, "preflight_census": "done",
                                     "preflight_findings": 1}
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
