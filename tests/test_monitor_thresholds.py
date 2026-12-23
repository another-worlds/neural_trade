"""NT-333 criterion 5 (D-081): ``Config.MONITOR_THRESHOLDS`` chooses the training monitor's frozen thresholds file.

The default is v2; ``v1``, ``v2``, ``v3`` (NT-357) or the path of another frozen file are valid and anything else is
refused at validation; a stored config without the key reads as v1 (``STORED_CONFIG_FILL``), the file every run used before; the
trainer and the Callbacks registry entry both read the file the field names; the field is not part of a cell's resume
identity (the monitor changes no trained number), so the stored cells of every scenario still match their spec cells;
the scenarios whose study relies on v1 pin it. The trainer path with a real training is in test_training_monitor.py.
"""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from neural_trade.core.config import (
    MONITOR_THRESHOLDS_FILES, STORED_CONFIG_FILL, Config, monitor_thresholds_file,
)
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.training.monitor import (
    DEFAULT_THRESHOLDS, FROZEN_SHA256, THRESHOLDS_FILES, Thresholds, TrainingMonitor, build_monitor, load_thresholds,
    monitor_thresholds_of,
)

REPO = Path(__file__).resolve().parents[1]


def _without_key(**changes):
    d = Config(**changes).to_dict()
    d.pop("MONITOR_THRESHOLDS")
    return d


# ------------------------------------------------------------------------------- the field
def test_the_default_is_v2_and_the_versions_are_v1_v2_and_v3():
    assert Config().MONITOR_THRESHOLDS == "v2" == DEFAULT_THRESHOLDS
    assert set(MONITOR_THRESHOLDS_FILES) == set(FROZEN_SHA256) == set(THRESHOLDS_FILES) == {"v1", "v2", "v3"}
    for v in ("v1", "v2", "v3"):
        assert monitor_thresholds_file(v) == THRESHOLDS_FILES[v] == REPO / MONITOR_THRESHOLDS_FILES[v]
        assert THRESHOLDS_FILES[v].is_file()
    spec = Config.field_specs()["MONITOR_THRESHOLDS"]
    assert spec.group == "stability" and not spec.tunable and "D-081" in spec.doc
    names = Config.field_names()
    assert names.index("MONITOR_THRESHOLDS") == names.index("MONITOR_MODE") + 1     # beside MONITOR_MODE


@pytest.mark.parametrize("bad", ["v4", "V2", "", " v2", "v2 ", "latest", "configs/monitor_thresholds_v2.json",
                                 "configs/no_such_thresholds.yaml", "D:/nowhere/monitor_thresholds_v9.yaml"])
def test_validate_refuses_a_bad_value(bad):
    cfg = Config()
    cfg.MONITOR_THRESHOLDS = bad
    with pytest.raises(InvalidConfigurationError, match="MONITOR_THRESHOLDS"):
        cfg.validate()
    with pytest.raises(InvalidConfigurationError, match="MONITOR_THRESHOLDS"):
        Config().override(MONITOR_THRESHOLDS=bad)


def test_validate_accepts_a_version_or_an_existing_yaml_file(tmp_path, monkeypatch):
    copy_ = tmp_path / "frozen_copy.yaml"
    copy_.write_bytes(THRESHOLDS_FILES["v1"].read_bytes())
    for good in ("v1", "v2", "v3", "configs/monitor_thresholds_v1.yaml", str(THRESHOLDS_FILES["v2"]), str(copy_)):
        assert Config(MONITOR_THRESHOLDS=good).MONITOR_THRESHOLDS == good
    # a relative path is read from the working directory first, else from the project root
    monkeypatch.chdir(tmp_path)
    assert monitor_thresholds_file("frozen_copy.yaml") == Path("frozen_copy.yaml")
    assert monitor_thresholds_file("configs/monitor_thresholds_v1.yaml") == THRESHOLDS_FILES["v1"]
    assert Config(MONITOR_THRESHOLDS="frozen_copy.yaml").MONITOR_THRESHOLDS == "frozen_copy.yaml"
    assert Config(MONITOR_THRESHOLDS="configs/monitor_thresholds_v1.yaml").MONITOR_THRESHOLDS


# ------------------------------------------------------------------------------- stored runs keep their meaning
def test_a_stored_config_without_the_key_reads_as_v1_and_builds_a_v1_monitor(tmp_path):
    """STORED_CONFIG_FILL (the definition of done, NT-323's rule): every run before NT-333 was watched with v1."""
    assert STORED_CONFIG_FILL["MONITOR_THRESHOLDS"] == "v1"
    d = _without_key()
    stored = Config.from_stored_dict(d)
    assert stored.MONITOR_THRESHOLDS == "v1" and Config.from_dict(d).MONITOR_THRESHOLDS == "v2"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(d), encoding="utf-8")
    assert Config.from_stored_yaml(path).MONITOR_THRESHOLDS == "v1"
    assert Config.from_yaml(path).MONITOR_THRESHOLDS == "v2"           # a user-authored file: today's default
    m = build_monitor(stored)
    assert isinstance(m, TrainingMonitor) and m.thresholds.version == "v1"
    assert m.thresholds.sha256 == FROZEN_SHA256["v1"]


def test_new_runs_record_the_key_so_the_fill_never_applies_to_them(tmp_path):
    for value in ("v1", "v2"):
        path = tmp_path / f"{value}.yaml"
        Config(MONITOR_THRESHOLDS=value).to_yaml(path)
        assert yaml.safe_load(path.read_text(encoding="utf-8"))["MONITOR_THRESHOLDS"] == value
        assert Config.from_stored_yaml(path).MONITOR_THRESHOLDS == value


def test_the_field_is_not_part_of_a_cells_resume_identity():
    """The monitor changes no trained number and v1 and v2 have the same hard alarms, so the file is not in the resume
    identity (NT-083): a stored cell (v1 by the fill) still matches today's spec cell (v2), and an arm that pins v1 is
    the same cell as one that does not. Every other field still counts."""
    from neural_trade.experiments.scenario import config_hash, config_identity

    stored = Config.from_stored_dict(_without_key())
    assert stored.MONITOR_THRESHOLDS == "v1" and "MONITOR_THRESHOLDS" not in config_identity(stored)
    assert config_hash(stored) == config_hash(Config()) == config_hash(Config(MONITOR_THRESHOLDS="v1"))
    assert config_hash(Config(MONITOR_THRESHOLDS="v1", EPOCHS=3)) == config_hash(Config(EPOCHS=3))
    assert config_hash(Config(MONITOR_MODE="soft")) != config_hash(Config())


def test_a_stored_cell_directory_without_the_key_matches_its_spec_cell(tmp_path):
    from neural_trade.experiments.scenario import config_hash, config_hash_of_dir

    cell = tmp_path / "cell"
    cell.mkdir()
    (cell / "config.yaml").write_text(yaml.safe_dump(_without_key(EPOCHS=3)), encoding="utf-8")
    assert config_hash_of_dir(cell) == config_hash(Config(EPOCHS=3))


# ------------------------------------------------------------------------------- scenarios
def test_a_scenario_arm_sets_the_file_like_any_override_and_a_bad_one_is_refused():
    from neural_trade.experiments.scenario import Scenario, ScenarioError

    spec = {"schema_version": 1, "name": "thresholds", "variants": {"control": {}, "v1": {"MONITOR_THRESHOLDS": "v1"}},
            "folds": [-1], "seeds": [0], "strategy": {"name": "calibrated_quantile", "params": {}}}
    got = {cell.configuration.name: cfg.MONITOR_THRESHOLDS for cell, cfg in Scenario.from_dict(spec).validate()}
    assert got == {"control": "v2", "v1": "v1"}
    bad = copy.deepcopy(spec)
    bad["variants"]["v1"]["MONITOR_THRESHOLDS"] = "v4"
    with pytest.raises((ScenarioError, InvalidConfigurationError), match="MONITOR_THRESHOLDS"):
        Scenario.from_dict(bad).validate()


@pytest.mark.parametrize("name", ["monitor_v2", "monitor_v2_noprobe"])
def test_the_scenarios_whose_study_relies_on_v1_pin_it(name):
    """The scenarios a run used v1 for on purpose: NT-333's study ran its cells with v1's live monitor and compares v1
    with v2 on them (its driver requires v1's sha256 in each cell's monitor.json). Every other committed scenario either
    predates the monitor or does not depend on which file watched it."""
    from neural_trade.experiments.scenario import Scenario

    sc = Scenario.from_yaml(REPO / "configs" / "scenarios" / f"{name}.yaml")
    assert {cfg.MONITOR_THRESHOLDS for _cell, cfg in sc.validate()} == {"v1"}


# ------------------------------------------------------------------------------- the builders
def test_build_monitor_reads_the_config_and_an_explicit_choice_wins():
    """thresholds (a loaded set) > thresholds_path (what the trainer passes) > config.MONITOR_THRESHOLDS."""
    assert build_monitor(Config()).thresholds.version == "v2"
    assert build_monitor(Config(MONITOR_THRESHOLDS="v1")).thresholds.version == "v1"
    assert build_monitor(Config(MONITOR_THRESHOLDS="v1"), thresholds_path="v2").thresholds.version == "v2"
    own = Thresholds(data={"enabled": True, "detectors": {}}, sha256="own")
    assert build_monitor(Config(MONITOR_THRESHOLDS="v1"), thresholds_path="v2", thresholds=own).thresholds is own
    assert build_monitor(None).thresholds.version == DEFAULT_THRESHOLDS
    assert monitor_thresholds_of(None) == monitor_thresholds_of(object()) == "v2"
    assert monitor_thresholds_of(Config(MONITOR_THRESHOLDS="v1")) == "v1"
    assert build_monitor(Config(MONITOR_MODE="off", MONITOR_THRESHOLDS="v1")) is None


def test_a_monitor_built_without_a_choice_reads_the_default_file():
    assert TrainingMonitor(None).thresholds.version == "v2"
    assert TrainingMonitor(None, thresholds_path="v1").thresholds.version == "v1"
    assert load_thresholds(None).version == load_thresholds().version == "v2"


@pytest.mark.parametrize("value", ["v1", "v2"])
def test_the_callbacks_registry_entry_reads_the_file_too(value):
    """The registry path (``training_monitor`` in Config.CALLBACKS) follows the field as it follows MONITOR_MODE."""
    from neural_trade.registries.callbacks import build_callbacks
    from neural_trade.training.callbacks import TrainContext

    ctx = TrainContext(model=None, indicator_layer=None, run_dir=None, run_id=None)
    for mode in ("on", "soft"):
        made = build_callbacks(Config(MONITOR_THRESHOLDS=value, MONITOR_MODE=mode), ctx, ["training_monitor"])
        mons = [c for c in made if isinstance(c, TrainingMonitor)]
        assert [(m.mode, m.thresholds.version) for m in mons] == [(mode, value)]


def test_monitor_json_records_the_version_the_file_and_the_sha256(tmp_path):
    """What a run directory records (the trainer path with a real training: test_training_monitor.py)."""
    import json

    for value in ("v1", "v2"):
        run_dir = tmp_path / value
        mon = TrainingMonitor(run_dir, thresholds_path=value, run_id=value)
        mon.set_model(_FakeModel())
        mon.on_train_begin()
        meta = json.loads((run_dir / "monitor.json").read_text(encoding="utf-8"))
        assert meta["thresholds"] == value and meta["thresholds_sha256"] == FROZEN_SHA256[value]
        assert meta["thresholds_file"] == MONITOR_THRESHOLDS_FILES[value]
        assert Path(meta["thresholds_path"]) == THRESHOLDS_FILES[value].resolve()


class _FakeModel:
    """Just enough of a Keras model for ``on_train_begin`` without a probe batch."""
    config = Config()


# ------------------------------------------------------------------------------- the live panel names the file in use
#: a stored cell watched with v1 before NT-333 (committed light files): its monitor.json has no thresholds_file, and its
#: thresholds_path is the experimenter's worktree, gone on any other machine
STORED_V1_CELL = (REPO / "runs" / "scenarios" / "monitor_v2_noprobe"
                  / "20261203T153645Z-31e4106a-f4bc6c8b-noprobe__f-10__s0-97af37")


def _monitored_run(tmp_path, value) -> Path:
    """A run directory whose monitor.json today's monitor wrote while reading ``value`` (no training)."""
    run_dir = tmp_path / f"run_{Path(str(value)).stem}"
    mon = TrainingMonitor(run_dir, thresholds_path=value, run_id=run_dir.name)
    mon.set_model(_FakeModel())
    mon.on_train_begin()
    return run_dir


def _write_monitor_json(run_dir: Path, record: dict) -> Path:
    import json

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "monitor.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir


def test_the_run_view_names_the_file_the_run_recorded(tmp_path):
    """RunView.thresholds_file (NT-333): monitor.json's thresholds_file; a record from before that field means v1 (as
    STORED_CONFIG_FILL reads a stored config); none when the monitor did not run or read a set built in memory."""
    from neural_trade.telemetry.run_view import PRE_NT333_THRESHOLDS, RunView

    assert PRE_NT333_THRESHOLDS == MONITOR_THRESHOLDS_FILES[STORED_CONFIG_FILL["MONITOR_THRESHOLDS"]]
    assert PRE_NT333_THRESHOLDS == "configs/monitor_thresholds_v1.yaml"
    for value in ("v1", "v2"):
        assert RunView(_monitored_run(tmp_path, value)).thresholds_file == MONITOR_THRESHOLDS_FILES[value]
    old = _write_monitor_json(tmp_path / "old", {"thresholds_path": "gone/never.yaml", "every_steps": 10})
    assert RunView(old).thresholds_file == "configs/monitor_thresholds_v1.yaml"
    none = tmp_path / "no_monitor"
    none.mkdir()
    assert RunView(none).thresholds_file is None
    memory = _write_monitor_json(tmp_path / "memory", {"thresholds_file": None, "thresholds_path": None})
    assert RunView(memory).thresholds_file is None
    if STORED_V1_CELL.is_dir():
        assert RunView(STORED_V1_CELL).thresholds_file == "configs/monitor_thresholds_v1.yaml"


def test_a_gone_path_reads_the_recorded_file_in_this_checkout_before_falling_back_to_v1(tmp_path):
    """A record whose full path is gone (another machine, a moved checkout) is read from thresholds_file in this
    checkout: a v2 run draws v2's thresholds, not v1's. A record from before NT-333 with its path gone still reads v1."""
    import json

    from neural_trade.telemetry.run_view import RunView

    v1_spike = load_thresholds("v1").spec("loss_spike")["threshold"]
    v2_spike = load_thresholds("v2").spec("loss_spike")["threshold"]
    assert (v1_spike, v2_spike) == (15.01, 9.949)
    run = _monitored_run(tmp_path, "v2")
    meta = json.loads((run / "monitor.json").read_text(encoding="utf-8"))
    meta["thresholds_path"] = str(tmp_path / "another_machine" / "configs" / "monitor_thresholds_v2.yaml")
    _write_monitor_json(run, meta)
    view = RunView(run)
    assert not Path(meta["thresholds_path"]).exists() and view.thresholds_file == "configs/monitor_thresholds_v2.yaml"
    assert view.thresholds["loss_spike"]["threshold"] == v2_spike
    old = _write_monitor_json(tmp_path / "old", {"thresholds_path": str(tmp_path / "gone" / "x.yaml")})
    assert RunView(old).thresholds["loss_spike"]["threshold"] == v1_spike


def test_the_view_rereads_the_thresholds_when_monitor_json_appears(tmp_path):
    """A panel attached before the monitor wrote monitor.json must not keep the v1 fallback for a v2 run."""
    from neural_trade.telemetry.run_view import RunView

    run = tmp_path / "late"
    run.mkdir()
    view = RunView(run)
    assert view.thresholds == {}            # nothing recorded yet: no thresholds, so no lines (NT-366; was v1's)
    mon = TrainingMonitor(run, thresholds_path="v2", run_id="late")
    mon.set_model(_FakeModel())
    mon.on_train_begin()
    view.refresh()
    assert view.thresholds_file == "configs/monitor_thresholds_v2.yaml"
    assert view.thresholds["loss_spike"]["threshold"] == 9.949


def test_the_alarms_figure_names_the_file_the_run_was_watched_with(tmp_path):
    """The live panel's alarms figure (notebook 10): its subtitle names the run's own file, a v2 run v2 and a stored
    run from before NT-333 v1, never a file typed by hand; everything else in the figure is as before."""
    from neural_trade.telemetry.run_view import RunView
    from neural_trade.visualization import live_training as L

    v2 = L.alarm_figure(RunView(_monitored_run(tmp_path, "v2"))).layout.title.text
    assert "thresholds: configs/monitor_thresholds_v2.yaml (frozen); a hard alarm stops the run" in v2
    assert "monitor_thresholds_v1" not in v2
    old = _write_monitor_json(tmp_path / "old", {"thresholds_path": "gone/never.yaml", "every_steps": 10})
    text = L.alarm_figure(RunView(old)).layout.title.text
    assert "thresholds: configs/monitor_thresholds_v1.yaml (frozen)" in text and "monitor_thresholds_v2" not in text
    memory = _write_monitor_json(tmp_path / "memory", {"thresholds_file": None, "thresholds_path": None})
    assert "thresholds: not recorded;" in L.alarm_figure(RunView(memory)).layout.title.text
    if not STORED_V1_CELL.is_dir():
        pytest.skip("the stored v1 cell is not in this checkout")
    stored = L.alarm_figure(RunView(STORED_V1_CELL)).layout.title.text
    assert "thresholds: configs/monitor_thresholds_v1.yaml (frozen)" in stored and "monitor_thresholds_v2" not in stored

    def __init__(self):
        self.stop_training = False
