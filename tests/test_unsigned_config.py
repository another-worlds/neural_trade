"""NT-320 criteria 1 and 6: the switch ``UNSIGNED_TARGETS`` and its weight ``LAMBDA_UNSIGNED`` in ``Config``.

Pinned here: every refusal of ``Config.validate`` fires on its injected defect and names the field; the valid forms
pass; a stored configuration (which never records the new keys) reads with no head; and the resume identity (NT-083)
of a configuration does not move when the new keys stay at their defaults, and does when the switch is on. The same
identity recomputed over every stored run directory before and after the change is the committed check
``runs/impl_logs/nt-320/check_stored_identity.py``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from neural_trade.core.config import Config
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.experiments.scenario import config_hash, config_identity

FIX = Path(__file__).parent / "fixtures" / "stored_configs"


@pytest.mark.parametrize("overrides, match", [
    ({"UNSIGNED_TARGETS": ["end_k1", "end_k3"]}, r"UNSIGNED_TARGETS names unknown event\(s\) \['end_k3'\]"),
    ({"UNSIGNED_TARGETS": ["big20", "big20"]}, r"UNSIGNED_TARGETS lists \['big20'\] more than once"),
    ({"UNSIGNED_TARGETS": "end_k1"}, "UNSIGNED_TARGETS must be a list of event names"),
    ({"UNSIGNED_TARGETS": ["end_k1"], "VARIANCE_CONTEXT": False}, "UNSIGNED_TARGETS needs VARIANCE_CONTEXT on"),
    ({"LOSS_WEIGHT_SCHEDULE": {"lambda_unsigned": {0: 0.5}}}, "LOSS_WEIGHT_SCHEDULE schedules lambda_unsigned"),
    ({"ABLATE_LAMBDAS": ["LAMBDA_UNSIGNED"]}, "ABLATE_LAMBDAS names LAMBDA_UNSIGNED"),
    ({"UNSIGNED_TARGETS": ["end_k1"], "LAMBDA_UNSIGNED": -0.5}, "LAMBDA_UNSIGNED"),
])
def test_each_refusal_fires_and_names_the_field(overrides, match):
    with pytest.raises(InvalidConfigurationError, match=match):
        Config(**overrides)


def test_the_valid_forms_pass():
    Config(UNSIGNED_TARGETS=["end_k1", "end_k2", "path_k1", "path_k2", "big20"])
    assert Config(UNSIGNED_TARGETS=("big20",)).UNSIGNED_TARGETS == ["big20"]   # a tuple is stored as a list (YAML)
    Config(UNSIGNED_TARGETS=["end_k1"], LAMBDA_UNSIGNED=0.0)
    Config(UNSIGNED_TARGETS=["end_k1"], LOSS_WEIGHT_SCHEDULE={"lambda_unsigned": {0: 0.0, 2: 1.0}},
           ABLATE_LAMBDAS=["LAMBDA_UNSIGNED"])
    Config(LAMBDA_UNSIGNED=3.0)                 # the weight alone is inactive, not wrong (the preflight says so)


def test_the_close_only_input_cannot_carry_the_head():
    """The head reads the variance-context features, which only a multi-series gru_attention window carries."""
    with pytest.raises(InvalidConfigurationError, match="VARIANCE_CONTEXT"):
        Config(UNSIGNED_TARGETS=["end_k1"], INPUT_SERIES=["close"])


@pytest.mark.parametrize("name", sorted(p.stem for p in FIX.glob("*.yaml")))
def test_a_stored_configuration_reads_with_no_head(name):
    cfg = Config.from_stored_yaml(FIX / f"{name}.yaml")
    assert cfg.UNSIGNED_TARGETS == [] and cfg.LAMBDA_UNSIGNED == 1.0
    ident = config_identity(cfg)
    assert "UNSIGNED_TARGETS" not in ident and "LAMBDA_UNSIGNED" not in ident


def test_the_identity_moves_only_when_the_switch_or_its_weight_leaves_its_default():
    base = Config(EPOCHS=3)
    assert config_hash(Config(EPOCHS=3, UNSIGNED_TARGETS=[], LAMBDA_UNSIGNED=1.0)) == config_hash(base)
    on = Config(EPOCHS=3, UNSIGNED_TARGETS=["end_k1"])
    assert config_hash(on) != config_hash(base)
    assert config_identity(on)["UNSIGNED_TARGETS"] == ["end_k1"]
    assert config_hash(Config(EPOCHS=3, UNSIGNED_TARGETS=["end_k1"], LAMBDA_UNSIGNED=0.5)) != config_hash(on)


def test_new_runs_write_both_keys_and_read_them_back(tmp_path):
    cfg = Config(UNSIGNED_TARGETS=["path_k2", "big20"], LAMBDA_UNSIGNED=0.25)
    path = tmp_path / "config.yaml"
    path.write_text(cfg.to_yaml(), encoding="utf-8")
    back = Config.from_stored_yaml(path)
    assert back.UNSIGNED_TARGETS == ["path_k2", "big20"] and back.LAMBDA_UNSIGNED == 0.25
    assert config_hash(back) == config_hash(cfg)


def test_the_settings_table_shows_the_weight_off_without_the_head_and_calibrated_with_it():
    from neural_trade.visualization import analytics_tables as AT

    off = AT.run_settings_table(config=Config(), metrics=[])
    row = off.loc[("loss weights", "LAMBDA_UNSIGNED")]
    assert row["effective"] == "off" and "UNSIGNED_TARGETS is empty" in row["note"]
    on = AT.run_settings_table(config=Config(UNSIGNED_TARGETS=["big20"]),
                               metrics=[{"epoch": 0, "lambda_dir": 0.7, "lambda_unsigned": 0.42}])
    row = on.loc[("loss weights", "LAMBDA_UNSIGNED")]
    assert row["config"] == "1" and row["effective"] == "0.42" and "auto-calibrated" in row["note"]
