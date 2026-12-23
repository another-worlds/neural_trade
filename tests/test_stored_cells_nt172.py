"""NT-172 and NT-442: which stored runs a resume and a rescore count as a spec cell's result, and why the others are not.

NT-172 measured every stored scenario (``runs/impl_logs/nt-172/``): every field in which a stored cell differs from
its spec cell is a real difference of configuration (a default changed since, or the spec was edited), so nothing is
normalised; instead the plan and the rescore name the fields. NT-442: a run whose fold blocks are not the ones the plan
cuts today (NT-193 widened the purge gap of some configurations) is not this cell's result either. Nothing here
trains: the run directories are written by hand from the plan's own cells, so no TensorFlow is loaded.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from neural_trade.core.config import STORED_CONFIG_FILL, Config
from neural_trade.experiments.runner import Runner, blocks_moved, plan_table
from neural_trade.experiments.scenario import (Scenario, config_hash, config_hash_of_dir, config_identity,
                                               config_identity_of_dir, describe_identity_difference,
                                               identity_difference, short_hash)
from neural_trade.experiments.store import RunStore

REPO = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ helpers
@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("nt172_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


def spec(csv, **overrides):
    return {"schema_version": 1, "name": "tiny172", "description": "NT-172 / NT-442",
            "overrides": {"CSV_PATH": str(csv), "MAX_SEQUENCE_COUNT": 1500, "EPOCHS": 1, "BATCH_SIZE": 32, **overrides},
            "variants": {"default": {}}, "folds": [-2, -1], "seeds": [0],
            "strategy": {"name": "calibrated_quantile", "params": {}}, "backtest": {"random_seeds": 5},
            "run": {"calibrate": False, "save_artifacts": False}}


def write_run(store: RunStore, runner: Runner, pc, *, config: Config = None, blocks="plan", settings_hash=None,
              status="done", name=None):
    """A finished run directory of ``pc``'s cell as the runner writes one (config.yaml, meta.json, result.json),
    without training. ``blocks``: "plan" (the plan's fold blocks and gap), None (no record, as before NT-026's blocks),
    or a dict written as meta.json ``blocks``."""
    cfg = (config or pc.config)
    d = store.scenario_dir(runner.scenario.name) / (name or f"20261223T000000Z-test-{pc.key}")
    d.mkdir(parents=True)
    cfg.to_yaml(d / "config.yaml")
    meta = {"run_id": d.name, "seed": pc.cell.seed, "tags": [], "created_utc": "20261223T000000Z",
            "engine": {"scenario": runner.scenario.name, "cell_key": pc.key, "configuration": pc.cell.configuration.name,
                       "fold": pc.cell.fold, "seed": pc.cell.seed, "role": pc.role, "config_hash": config_hash(cfg),
                       "settings_hash": settings_hash or runner.scenario.settings_hash,
                       "run": {"calibrate": False}}}
    if blocks == "plan":
        meta["blocks"] = {"gap": pc.fold["gap"], **pc.fold["blocks"]}
    elif blocks is not None:
        meta["blocks"] = blocks
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "result.json").write_text(json.dumps({"run_id": d.name, "status": status, "scores": {}}), encoding="utf-8")
    return d


@pytest.fixture
def logs(caplog, monkeypatch):
    """caplog for the package logger (core.logging stops it propagating to the root logger)."""
    monkeypatch.setattr(logging.getLogger("neural_trade"), "propagate", True)
    return caplog


def planned(store, sc):
    return {pc.key: pc for pc in Runner(sc, store, check_components=False).plan()}


# ------------------------------------------------------------------ NT-172: the identity and its reasons
def test_the_identity_of_a_directory_is_the_hash_input_so_no_identity_moves(tmp_path):
    cfg = Config().override(LOOKBACK=30, LAMBDA_VOL=1.0, DIRECTION_SKIP_INIT="glorot")
    d = tmp_path / "run"
    d.mkdir()
    cfg.to_yaml(d / "config.yaml")
    ident = config_identity_of_dir(d)
    assert ident == config_identity(Config.from_stored_yaml(d / "config.yaml"))
    assert config_hash_of_dir(d) == short_hash(ident) == config_hash(Config.from_stored_yaml(d / "config.yaml"))
    assert config_identity_of_dir(tmp_path / "missing") is None and config_hash_of_dir(tmp_path / "missing") is None


def test_identity_difference_names_each_field_with_both_values_and_marks_an_old_default():
    run = config_identity(Config().override(LAMBDA_VOL=1.0, DIRECTION_SKIP_INIT="glorot", BATCH_SIZE=512))
    want = config_identity(Config().override(BATCH_SIZE=1024))
    diff = identity_difference(run, want)
    assert diff == {"BATCH_SIZE": (512, 1024), "DIRECTION_SKIP_INIT": ("glorot", Config().DIRECTION_SKIP_INIT),
                    "LAMBDA_VOL": (1.0, Config().LAMBDA_VOL)}
    text = describe_identity_difference(diff)
    assert "LAMBDA_VOL: run 1.0, spec 0.0" in text and "BATCH_SIZE: run 512, spec 1024" in text
    assert STORED_CONFIG_FILL["DIRECTION_SKIP_INIT"] == "glorot"
    assert 'DIRECTION_SKIP_INIT: run "glorot" (its value before the default changed)' in text
    assert identity_difference(want, want) == {}


def test_a_stored_cell_of_an_old_default_is_not_reused_and_the_plan_names_the_field(tmp_path, bars_csv, logs):
    sc = Scenario.from_dict(spec(bars_csv))
    store = RunStore(tmp_path / "runs")
    runner = Runner(sc, store, check_components=False)
    cells = {pc.key: pc for pc in runner.plan()}
    same, old = list(cells)
    write_run(store, runner, cells[same])                                     # the spec's own configuration
    write_run(store, runner, cells[old], config=cells[old].config.copy(LAMBDA_VOL=1.0))   # before D-057
    with logs.at_level(logging.INFO, logger="neural_trade.experiments.runner"):
        now = planned(store, sc)
    assert now[same].state == "done" and now[same].stale == []
    assert now[old].state == "pending" and now[old].runs == []
    (s,) = now[old].stale
    assert "configuration differs" in s["reason"] and "LAMBDA_VOL: run 1.0, spec 0.0" in s["reason"]
    warned = [r.getMessage() for r in logs.records if r.levelno == logging.WARNING]
    assert any(old in m and "LAMBDA_VOL" in m and "trains anew" in m for m in warned), warned
    rows = {r["cell"]: r for r in plan_table(list(now.values()))}
    assert "not_reused" not in rows[same] and rows[old]["not_reused"][0]["run_id"] == s["run_id"]


def test_a_run_with_other_settings_is_named_not_silently_dropped(tmp_path, bars_csv):
    sc = Scenario.from_dict(spec(bars_csv))
    store = RunStore(tmp_path / "runs")
    runner = Runner(sc, store, check_components=False)
    pc = runner.plan()[0]
    write_run(store, runner, pc, settings_hash="0123456789ab")
    got = planned(store, sc)[pc.key]
    assert got.state == "pending" and "settings differ" in got.stale[0]["reason"]


def test_the_rescore_skip_reason_names_the_fields(tmp_path, bars_csv):
    from neural_trade.experiments.rescore import select_cells

    sc = Scenario.from_dict(spec(bars_csv))
    store = RunStore(tmp_path / "runs")
    runner = Runner(sc, store, check_components=False)
    pc = runner.plan()[0]
    d = write_run(store, runner, pc, config=pc.config.copy(TRUNK_INPUT_NORM="none"))
    _, skipped, _ = select_cells(sc, store)
    (row,) = [s for s in skipped if s["run_dir"].endswith(d.name)]
    assert row["reason"].startswith("config hash differs") and "TRUNK_INPUT_NORM: run \"none\"" in row["reason"]


# The stored cells that matched their spec cell at a3462274 (runs/impl_logs/nt-172/matches_before.json, measured on
# the main checkout's run store): with the yaml specs of configs/scenarios, each must still match (criterion 3).
MATCHES_AT_BASE = REPO / "tests" / "fixtures" / "nt172_matches_a3462274.json"


def test_every_stored_cell_that_matched_its_spec_cell_still_matches():
    import yaml

    from neural_trade.data.splits import purge_gap

    runs = REPO / "runs" / "scenarios"
    if not runs.is_dir():
        pytest.skip("the stored run directories are not in this checkout")
    by_name = {}
    for p in sorted((REPO / "configs" / "scenarios").glob("*.yaml")):
        by_name[(yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("name")] = p
    want = {}
    checked = 0
    for scenario, label, run in json.loads(MATCHES_AT_BASE.read_text(encoding="utf-8")):
        if not label.startswith("yaml:") or not (runs / scenario / run).is_dir():
            continue
        if scenario not in want:
            sc = Scenario.from_yaml(by_name[scenario])
            want[scenario] = {c.key: config_hash(cfg) for c, cfg in sc.validate()}
        meta = json.loads((runs / scenario / run / "meta.json").read_text(encoding="utf-8"))
        key = meta["engine"]["cell_key"]
        assert config_hash_of_dir(runs / scenario / run) == want[scenario][key], f"{scenario}/{run}"
        # NT-442 (3), without the data: its recorded purge gap is the one today's split cuts its configuration with,
        # so the gap check leaves it done (runs/impl_logs/nt-172/plan_compare.txt checks the block ranges on the data)
        cfg = Config.from_stored_yaml(runs / scenario / run / "config.yaml")
        assert int(meta["blocks"]["gap"]) == purge_gap(cfg), f"{scenario}/{run}"
        checked += 1
    assert checked >= 200


# ------------------------------------------------------------------ NT-442: the fold blocks
def test_a_run_whose_purge_gap_differs_from_the_plan_is_not_done(tmp_path, bars_csv, logs):
    sc = Scenario.from_dict(spec(bars_csv))
    store = RunStore(tmp_path / "runs")
    runner = Runner(sc, store, check_components=False)
    pc = runner.plan()[0]
    write_run(store, runner, pc, blocks={"gap": pc.fold["gap"] - 7, **pc.fold["blocks"]})
    with logs.at_level(logging.WARNING, logger="neural_trade.experiments.runner"):
        got = planned(store, sc)[pc.key]
    assert got.state == "pending" and got.runs == []
    reason = got.stale[0]["reason"]
    assert f"purge gap {pc.fold['gap'] - 7} bars in the run, {pc.fold['gap']} in the plan" in reason
    assert "NT-193" in reason
    assert any(pc.key in r.getMessage() and "purge gap" in r.getMessage() for r in logs.records)


def test_a_run_whose_block_range_moved_is_not_done(tmp_path, bars_csv):
    sc = Scenario.from_dict(spec(bars_csv))
    store = RunStore(tmp_path / "runs")
    runner = Runner(sc, store, check_components=False)
    pc = runner.plan()[0]
    moved = json.loads(json.dumps(pc.fold["blocks"]))
    moved["cal"]["start"] += 3
    write_run(store, runner, pc, blocks={"gap": pc.fold["gap"], **moved})
    got = planned(store, sc)[pc.key]
    assert got.state == "pending" and "cal block" in got.stale[0]["reason"]


def test_a_run_that_records_no_blocks_is_done_only_at_the_old_gap(tmp_path, bars_csv):
    # LOOKBACK 30, lags up to 20: the gap is LOOKBACK + max(H) both before and after NT-193
    sc = Scenario.from_dict(spec(bars_csv, LOOKBACK=30))
    store = RunStore(tmp_path / "runs")
    runner = Runner(sc, store, check_components=False)
    pc = runner.plan()[0]
    assert pc.fold["gap"] == 30 + max(pc.config.HORIZON_STEPS)
    write_run(store, runner, pc, blocks=None)
    assert planned(store, sc)[pc.key].state == "done"
    # a lag beyond LOOKBACK: NT-193 widened the gap, so an unrecorded run trained on other blocks
    sc2 = Scenario.from_dict({**spec(bars_csv, LOOKBACK=30, EXTENDED_TREND_PERIODS=[40, 40, 40]), "name": "tiny172b"})
    runner2 = Runner(sc2, store, check_components=False)
    pc2 = runner2.plan()[0]
    assert pc2.fold["gap"] > 30 + max(pc2.config.HORIZON_STEPS)
    write_run(store, runner2, pc2, blocks=None, name=f"20261223T000001Z-test-{pc2.key}-b")
    got = planned(store, sc2)[pc2.key]
    assert got.state == "pending" and "records no fold blocks" in got.stale[0]["reason"]
    assert str(30 + max(pc2.config.HORIZON_STEPS)) in got.stale[0]["reason"]


def test_blocks_moved_is_none_for_the_plans_own_blocks():
    fold = {"gap": 80, "blocks": {"train": {"start": 0, "stop": 10}, "test": {"start": 90, "stop": 100}}}
    cfg = Config()
    assert blocks_moved({"gap": 80, **fold["blocks"]}, fold, cfg) is None
    assert blocks_moved({}, fold, cfg) is None                       # unrecorded, and the plan's gap is the old one
    assert "purge gap 60" in blocks_moved({"gap": 60, **fold["blocks"]}, fold, cfg)


def test_every_new_run_records_its_purge_gap(tmp_path, bars_csv):
    from neural_trade.data.splits import purge_gap
    from neural_trade.experiments.run_context import RunContext

    cfg = Config().override(CSV_PATH=str(bars_csv), LOOKBACK=30, EXTENDED_TREND_PERIODS=[40, 40, 40])
    ctx = RunContext.create(cfg, root=tmp_path / "runs", write_env=False)
    meta = json.loads((ctx.run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["purge_gap"] == purge_gap(cfg) == 41 + max(cfg.HORIZON_STEPS)


def test_the_gap_note_names_both_gaps_and_the_reader_of_one_block_warns(tmp_path, monkeypatch):
    from neural_trade.evaluation.frame import purge_gap_note
    from neural_trade.experiments import scorer
    from neural_trade.notebook import run_report

    cfg = Config().override(LOOKBACK=30, EXTENDED_TREND_PERIODS=[40, 40, 40])
    d = tmp_path / "run"
    d.mkdir()
    cfg.to_yaml(d / "config.yaml")
    (d / "meta.json").write_text(json.dumps({"run_id": "run"}), encoding="utf-8")     # no gap recorded
    old, now = 30 + max(cfg.HORIZON_STEPS), 41 + max(cfg.HORIZON_STEPS)
    note = purge_gap_note(d, cfg)
    assert f"purge gap of {old} bars" in note and f"with {now} bars" in note and "NT-193" in note
    (d / "meta.json").write_text(json.dumps({"run_id": "run", "purge_gap": now}), encoding="utf-8")
    assert purge_gap_note(d, cfg) == ""
    (d / "meta.json").write_text(json.dumps({"run_id": "run", "blocks": {"gap": old}}), encoding="utf-8")

    monkeypatch.setattr(scorer, "rebuilt_blocks", lambda config: {})
    monkeypatch.setattr(scorer, "load_checked_block", lambda path, blocks, run=None: ("frame", "bars", {}))
    with pytest.warns(UserWarning, match=f"purge gap of {old} bars"):
        assert run_report.load_checked_block(d, "oos") == ("frame", "bars", {})

    def refuse(path, blocks, run=None):
        raise scorer.ScoringError("run run: 3 of 10 anchors differ")

    monkeypatch.setattr(scorer, "load_checked_block", refuse)
    with pytest.raises(scorer.ScoringError, match=f"anchors differ; the run trained with a purge gap of {old}"):
        run_report.load_checked_block(d, "cal")
