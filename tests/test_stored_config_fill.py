"""NT-323 repair 1 (D-073): a config read back from a run directory or a bundle means the network it was written for.

A stored ``config.yaml`` that predates a key, or predates the change of its default, fills the key with its value
before the change (``STORED_CONFIG_FILL``), not with today's default. User-authored configs and ``Config()`` keep
today's defaults. New runs write every key, so the fill never applies to them.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from neural_trade.core.config import STORED_CONFIG_FILL, Config
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.experiments.scenario import Scenario, config_hash, config_hash_of_dir
from tests.pre_d073 import PRE_D073

REPO = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures" / "stored_configs"
OLD = dict(PRE_D073)  # an independent copy of the six old values


def test_the_fill_table_is_the_six_old_values_and_every_key_is_a_field():
    """D-073's six old values, and NT-333's: before MONITOR_THRESHOLDS existed every run was watched with v1 (D-081)."""
    assert STORED_CONFIG_FILL == {**OLD, "MONITOR_THRESHOLDS": "v1"}
    assert set(STORED_CONFIG_FILL) <= set(Config.field_names())


@pytest.mark.parametrize("name, model, series", [("gru_small_legacy", "gru_small", 5), ("linear_legacy", "linear_indicators", 5),
                                                 ("close_only_legacy", "gru_attention", 1),
                                                 ("no_skip_legacy", "gru_attention", 5)])
def test_stored_configs_that_lack_the_keys_read_as_the_old_network(name, model, series):
    path = FIX / f"{name}.yaml"
    recorded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "DIRECTION_SKIP_INIT" not in recorded  # the shape that broke (no_skip records VARIANCE_CONTEXT, the others not)
    with pytest.raises(InvalidConfigurationError):   # today's defaults refuse them (the bug the fill fixes)
        Config.from_yaml(path)
    cfg = Config.from_stored_yaml(path)
    assert cfg.MODEL_NAME == model and len(cfg.INPUT_SERIES) == series
    for key, old in OLD.items():
        assert getattr(cfg, key) == recorded.get(key, old), key   # a recorded key is kept, a missing one is the old value
    assert cfg.VARIANCE_CONTEXT is False and cfg.DIRECTION_SKIP_INIT == "glorot"


def test_user_authored_configs_and_config_itself_keep_todays_defaults(tmp_path):
    bare = tmp_path / "bare.yaml"
    bare.write_text("EPOCHS: 3\n", encoding="utf-8")
    cfg = Config.from_yaml(bare)
    for key in OLD:
        assert getattr(cfg, key) == getattr(Config(), key) != OLD[key], key
    assert Config.from_stored_yaml(bare).VARIANCE_CONTEXT is False   # the same file as a stored run: the old network


def test_new_runs_and_bundles_write_every_key(tmp_path):
    cfg = Config(VARIANCE_CONTEXT=True)
    written = yaml.safe_load(cfg.to_yaml())
    assert set(STORED_CONFIG_FILL) <= set(written)
    assert set(Config.field_names()) == set(written)
    path = tmp_path / "config.yaml"
    cfg.to_yaml(path)
    assert Config.from_stored_yaml(path) == Config.from_yaml(path)   # nothing is filled: every key is recorded
    assert Config.from_stored_yaml(path).VARIANCE_CONTEXT is True


def test_config_hash_of_dir_reads_stored_cells_by_their_own_meaning(tmp_path):
    for name in ("gru_small_legacy", "linear_legacy", "close_only_legacy", "no_skip_legacy"):
        d = tmp_path / name
        d.mkdir()
        shutil.copy(FIX / f"{name}.yaml", d / "config.yaml")
        got = config_hash_of_dir(d)
        assert got is not None, name
        explicit = {**yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))}
        for key, old in OLD.items():
            explicit.setdefault(key, old)
        assert got == config_hash(Config.from_dict(explicit)), name


@pytest.mark.parametrize("scenario", ["capacity_v1", "capacity_v1_timing", "acc_recheck_h1"])
def test_stored_cells_of_the_pinned_scenarios_match_their_spec_cells(scenario):
    runs = REPO / "runs" / "scenarios" / scenario
    if not runs.is_dir():
        pytest.skip("the stored cells are not on this machine")
    sc = Scenario.from_yaml(REPO / "configs" / "scenarios" / f"{scenario}.yaml")
    want = {cell.key: config_hash(cfg) for cell, cfg in sc.validate()}
    seen = 0
    for d in sorted(runs.iterdir()):
        if not (d / "config.yaml").exists():
            continue
        key = next((k for k in want if f"-{k}" in d.name), None)
        if key is None:
            continue
        assert config_hash_of_dir(d) == want[key], d.name
        seen += 1
    assert seen > 0


def test_every_stored_run_config_reads_with_the_six_values_it_was_written_with():
    files = sorted((REPO / "runs").glob("**/config.yaml")) if (REPO / "runs").is_dir() else []
    if not files:
        pytest.skip("no stored runs on this machine")
    bad = []
    for f in files:
        try:
            recorded = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            cfg = Config.from_stored_yaml(f)
        except Exception as exc:  # noqa: BLE001 - a config that never parsed (another reason) is not this rule's
            if any(k in str(exc) for k in OLD):
                bad.append((f.as_posix(), str(exc)[:100]))
            continue
        for key, old in OLD.items():
            if getattr(cfg, key) != recorded.get(key, old):
                bad.append((f.as_posix(), key))
    assert not bad, bad[:5]


def test_family_lines_accepts_series_and_context_widths_and_names_both_in_its_error():
    import numpy as np

    from neural_trade.visualization.discovered_indicators import family_lines

    cfg = Config()
    n = len(cfg.INPUT_SERIES)
    periods = {}
    with pytest.raises(ValueError, match=rf"{n}.*{n + 7}"):
        family_lines(np.zeros((60, n + 3), np.float32), periods, cfg)
