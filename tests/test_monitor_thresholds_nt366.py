"""NT-366: three follow-ups of ``Config.MONITOR_THRESHOLDS`` (NT-333) from qa-deep.

1. The resume identity (NT-083) leaves out only a registered version whose hard alarms equal v1's (v1, v2 and v3): the
   monitor changes no trained number, but a hard alarm stops a cell, so a value that may stop a cell where another
   would not stays in it. A path stays in it, even a path to a frozen file's copy.
2. A stored config whose ``MONITOR_THRESHOLDS`` is a path that no longer exists (another machine, a moved checkout)
   loads with a warning and the path kept as text, so the run context, the run report and the lab still read it;
   ``config_hash_of_dir`` no longer returns None for it. A config written by hand that names a missing file is still
   refused, and a monitor still cannot be built from the gone path.
3. The live panel draws no threshold lines for a run that recorded no thresholds file (``thresholds_file`` null in
   ``monitor.json``, or no ``monitor.json``), where its subtitle says "not recorded"; it used to draw v1's.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

import neural_trade.core.config as config_mod
import neural_trade.experiments.scenario as scenario
from neural_trade.core.config import Config
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.experiments.scenario import config_hash, config_hash_of_dir, config_identity
from neural_trade.telemetry.run_view import RunView
from neural_trade.training.monitor import THRESHOLDS_FILES, build_monitor
from neural_trade.visualization import live_training as L
from tests.test_live_panel import full_run  # noqa: F401  (the fixture)

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def fresh_signatures(monkeypatch):
    """The identity's per-version cache, empty for this test (a test may register a version)."""
    monkeypatch.setattr(scenario, "_HARD_SIGNATURES", {})


@pytest.fixture
def fresh_missing(monkeypatch):
    """The stored-missing-path set, empty for this test and restored after it."""
    monkeypatch.setattr(config_mod, "_STORED_MISSING_THRESHOLDS", set())


def _copy_with(tmp_path: Path, name: str, src: str = "v1", **hard) -> Path:
    """A copy of ``src``'s file with the given detectors' threshold changed."""
    data = yaml.safe_load(THRESHOLDS_FILES[src].read_text(encoding="utf-8"))
    for det, thr in hard.items():
        data["detectors"][det]["threshold"] = thr
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------- 1. the identity
def test_the_registered_versions_with_v1s_hard_alarms_leave_the_identity(fresh_signatures):
    assert scenario._hard_signature("v1") is not None
    for v in ("v1", "v2", "v3"):
        assert scenario._thresholds_left_out(v), v
        assert "MONITOR_THRESHOLDS" not in config_identity(Config(MONITOR_THRESHOLDS=v))
    assert config_hash(Config(MONITOR_THRESHOLDS="v1")) == config_hash(Config()) == config_hash(
        Config(MONITOR_THRESHOLDS="v3"))
    assert config_hash(Config(MONITOR_THRESHOLDS="v1", EPOCHS=3)) == config_hash(Config(EPOCHS=3))


def test_a_path_stays_in_the_identity_even_to_a_frozen_files_copy(tmp_path, fresh_signatures):
    same = tmp_path / "v1_copy.yaml"
    same.write_bytes(THRESHOLDS_FILES["v1"].read_bytes())
    other = _copy_with(tmp_path, "harder.yaml", divergence=1.5)
    for value in (str(same), str(other), "configs/monitor_thresholds_v1.yaml",
                  "configs/monitor_thresholds_v4.yaml", str(THRESHOLDS_FILES["v2"])):
        cfg = Config(MONITOR_THRESHOLDS=value)
        assert config_identity(cfg)["MONITOR_THRESHOLDS"] == value
        assert config_hash(cfg) != config_hash(Config())
        assert not scenario._thresholds_left_out(value)
    assert config_hash(Config(MONITOR_THRESHOLDS=str(same))) != config_hash(Config(MONITOR_THRESHOLDS=str(other)))


def test_a_registered_version_with_other_hard_alarms_stays_in(tmp_path, monkeypatch, fresh_signatures):
    """A version whose hard alarms differ from v1's (a hard threshold, or a soft detector made hard) is a different
    cell: it may stop the run where v1 would not."""
    harder = _copy_with(tmp_path, "v9.yaml", divergence=1.5)
    monkeypatch.setitem(config_mod.MONITOR_THRESHOLDS_FILES, "v9", str(harder))
    data = yaml.safe_load(THRESHOLDS_FILES["v1"].read_text(encoding="utf-8"))
    data["detectors"]["gap_growth"]["severity"] = "hard"
    made_hard = tmp_path / "v8.yaml"
    made_hard.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    monkeypatch.setitem(config_mod.MONITOR_THRESHOLDS_FILES, "v8", str(made_hard))
    softer = _copy_with(tmp_path, "v7.yaml", gap_growth=99.0)          # a soft threshold only: same hard alarms
    monkeypatch.setitem(config_mod.MONITOR_THRESHOLDS_FILES, "v7", str(softer))
    for v, left_out in (("v9", False), ("v8", False), ("v7", True)):
        assert scenario._thresholds_left_out(v) is left_out, v
        assert ("MONITOR_THRESHOLDS" in config_identity(Config(MONITOR_THRESHOLDS=v))) is not left_out, v
    unreadable = tmp_path / "v6x.yaml"
    unreadable.write_text("detectors: [not, a, mapping\n", encoding="utf-8")
    monkeypatch.setitem(config_mod.MONITOR_THRESHOLDS_FILES, "v6x", str(unreadable))
    assert scenario._hard_signature("v6x") is None and not scenario._thresholds_left_out("v6x")
    assert not scenario._thresholds_left_out(None) and not scenario._thresholds_left_out("no_such_version")


def test_the_stored_v1_cells_still_match_their_spec_cells(tmp_path, fresh_signatures):
    """What NT-333 made the exclusion for: a stored cell without the key reads as v1 and matches today's v2 cell."""
    d = Config(EPOCHS=3).to_dict()
    d.pop("MONITOR_THRESHOLDS")
    cell = tmp_path / "cell"
    cell.mkdir()
    (cell / "config.yaml").write_text(yaml.safe_dump(d), encoding="utf-8")
    assert config_hash_of_dir(cell) == config_hash(Config(EPOCHS=3))


# ------------------------------------------------------------------------------- 2. a stored config with a gone path
def test_a_stored_config_with_a_gone_path_loads_with_a_warning(tmp_path, fresh_missing, fresh_signatures):
    gone = str(tmp_path / "moved_checkout" / "configs" / "monitor_thresholds_v6.yaml")
    stored = Config(EPOCHS=3).to_dict()
    stored["MONITOR_THRESHOLDS"] = gone
    with pytest.warns(UserWarning, match="names a file that does not exist here"):
        cfg = Config.from_stored_dict(stored)
    assert cfg.MONITOR_THRESHOLDS == gone                     # kept as text
    cfg.validate()                                            # a copy of it validates again (the lab, the report)
    assert Config.from_dict(cfg.to_dict()).MONITOR_THRESHOLDS == gone
    assert config_identity(cfg)["MONITOR_THRESHOLDS"] == gone  # a path stays in the identity (1.)
    cell = tmp_path / "cell"
    cell.mkdir()
    (cell / "config.yaml").write_text(yaml.safe_dump(stored), encoding="utf-8")
    assert config_hash_of_dir(cell) == config_hash(cfg) is not None
    with pytest.raises(OSError):                              # the monitor still cannot read it, before any step
        build_monitor(cfg)


def test_a_config_written_by_hand_with_a_missing_file_is_still_refused(tmp_path, fresh_missing):
    stored = Config().to_dict()
    stored["MONITOR_THRESHOLDS"] = str(tmp_path / "gone.yaml")
    with pytest.warns(UserWarning):
        Config.from_stored_dict(stored)
    for typo in (str(tmp_path / "typo.yaml"), "configs/monitor_thresholds_v66.yaml"):
        with pytest.raises(InvalidConfigurationError, match="no such file"):
            Config(MONITOR_THRESHOLDS=typo)
        with pytest.raises(InvalidConfigurationError, match="no such file"):
            Config().override(MONITOR_THRESHOLDS=typo)


def test_a_stored_config_with_a_bad_value_is_still_refused(fresh_missing):
    """Only a gone .yaml path is let through: a malformed value stays an error (``config_hash_of_dir`` None)."""
    for bad in ("v42", "thresholds.json", " v2"):
        stored = Config().to_dict()
        stored["MONITOR_THRESHOLDS"] = bad
        with pytest.raises(InvalidConfigurationError, match="MONITOR_THRESHOLDS"):
            Config.from_stored_dict(stored)
    assert not config_mod._STORED_MISSING_THRESHOLDS


def test_an_existing_path_and_a_version_load_without_a_warning(recwarn, fresh_missing):
    for value in ("v1", "v3", "configs/monitor_thresholds_v4.yaml", str(THRESHOLDS_FILES["v2"])):
        stored = Config().to_dict()
        stored["MONITOR_THRESHOLDS"] = value
        assert Config.from_stored_dict(stored).MONITOR_THRESHOLDS == value
    assert not [w for w in recwarn.list if "MONITOR_THRESHOLDS" in str(w.message)]
    assert not config_mod._STORED_MISSING_THRESHOLDS


# ------------------------------------------------------------------------------- 3. the panel without a recorded file
def _texts(fig) -> str:
    return " ".join(a.text or "" for a in fig.layout.annotations)


def _threshold_marks(view) -> dict:
    sat, grad = L.saturation_figure(view), L.gradient_figure(view)
    return {"saturation_labels": [t for t in ("alarm above", "alarm below", "stops the run") if t in _texts(sat)],
            "collapse_zones": len([sh for sh in sat.layout.shapes if sh.type == "rect"]),
            "gradient_label": "monitor:" in _texts(grad)}


def test_a_run_that_recorded_no_file_draws_no_threshold_lines(full_run):  # noqa: F811
    recorded = RunView(full_run)                       # a record from before NT-333: v1, named as v1
    assert recorded.thresholds_file == "configs/monitor_thresholds_v1.yaml" and recorded.thresholds
    marks = _threshold_marks(recorded)
    assert marks["saturation_labels"] and marks["collapse_zones"] and marks["gradient_label"]
    assert "thresholds: configs/monitor_thresholds_v1.yaml (frozen)" in L.alarm_figure(recorded).layout.title.text

    (full_run / "monitor.json").write_text(json.dumps({"thresholds_file": None, "thresholds_path": None,
                                                       "every_steps": 10}), encoding="utf-8")
    memory = RunView(full_run)                         # a set built in memory: no file recorded
    assert memory.thresholds_file is None and memory.thresholds == {}
    assert _threshold_marks(memory) == {"saturation_labels": [], "collapse_zones": 0, "gradient_label": False}
    assert "thresholds: not recorded" in L.alarm_figure(memory).layout.title.text

    (full_run / "monitor.json").unlink()
    nothing = RunView(full_run)                        # no monitor.json: the monitor did not run (or not yet)
    assert nothing.thresholds_file is None and nothing.thresholds == {}
    assert _threshold_marks(nothing) == {"saturation_labels": [], "collapse_zones": 0, "gradient_label": False}


def test_a_recorded_path_is_still_read_when_the_file_name_is_null(full_run, tmp_path):  # noqa: F811
    """A hand-written record with a readable full path and no ``thresholds_file`` still draws that file's lines."""
    (full_run / "monitor.json").write_text(json.dumps({"thresholds_file": None,
                                                       "thresholds_path": str(THRESHOLDS_FILES["v2"])}),
                                           encoding="utf-8")
    view = RunView(full_run)
    assert view.thresholds["loss_spike"]["threshold"] == 9.949
