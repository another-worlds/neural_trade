"""NT-168 (superseded cells, duplicate (fold, seed) pairs), NT-171 (a recorded rescore supplies a cell's numbers at
the board's cost profile; the stored-spec fallback ignores file times) and NT-364 (the alarms column names each
cell's monitor thresholds file). Fake run directories, no training."""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

import pytest

from neural_trade.experiments.leaderboard import (
    SupersedeError, apply_supersedes, board_notes, build_leaderboard, cell_thresholds, cost_header, find_scenario_spec,
    leaderboard_markdown, scenario_cost_profile, scenario_rows, table_cells, TABLE_HEADER,
)
from neural_trade.experiments.store import RunStore

S = "recs"


def _run(store, run_id, *, configuration="cfg", fold=-2, seed=0, role="dev", status="done", sharpe=1.0,
         cost=(0.0, 0.0, 0.0), config_hash="h1", scenario=S, finished="20260101T000000Z", strategy=None,
         backtest=None, monitor=None, alarms=False, n_trades=20.0):
    d = Path(store) / "scenarios" / scenario / run_id
    d.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "created_utc": run_id.split("-")[0],
            "engine": {"scenario": scenario, "cell_key": f"{configuration}__f{fold}__s{seed}",
                       "configuration": configuration, "variant": configuration, "params": {}, "fold": fold,
                       "fold_id": abs(fold), "role": role, "seed": seed, "config_hash": config_hash,
                       "settings_hash": "s", "spec_hash": "z", "commit": "c",
                       "strategy": strategy or {"name": "calibrated_quantile", "params": {}},
                       "backtest": dict(backtest or {}), "run": {"calibrate": True}}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    result = {"status": status, "finished_utc": finished, "scores": {} if status != "done" else {
        "backtest/sharpe_net": sharpe, "backtest/total_return": 0.02, "backtest/max_drawdown": 0.05,
        "backtest/n_trades": n_trades, "backtest/buy_and_hold/total_return": 0.01,
        "backtest/random_same_freq/percentile_total_return": 80.0}}
    if status == "done":
        result["report"] = f"eval_report_{role}.json"
        cfg = {"fee_bps": cost[0], "half_spread_bps": cost[1], "slippage_bps": cost[2]}
        (d / result["report"]).write_text(json.dumps({"backtest": {"config": cfg}}), encoding="utf-8")
    (d / "result.json").write_text(json.dumps(result), encoding="utf-8")
    if monitor is not None:
        (d / "monitor.json").write_text(json.dumps(monitor), encoding="utf-8")
    if alarms:
        (d / "alarms.jsonl").write_text("", encoding="utf-8")
    return d


def _board(store, scenario=S, **kw):
    st = RunStore(store, Path(store) / "idx.sqlite")
    return build_leaderboard(st.sync(scenario), store_root=st.root, **kw)


def _snapshot(d: Path):
    return {p.name: p.read_bytes() for p in sorted(Path(d).iterdir())}


# ------------------------------------------------------------------ NT-168: supersede
def _two_folds(store, *, old_sharpe=9.0):
    _run(store, "20260101T000000Z-a-cfg-f3", fold=-3, sharpe=1.0)
    return _run(store, "20260101T000100Z-a-cfg-f2", fold=-2, sharpe=old_sharpe)


def _supersede(store, records, scenario=S):
    p = Path(store) / "scenarios" / scenario / "supersede.json"
    p.write_text(json.dumps({"schema_version": 1, "supersedes": records}), encoding="utf-8")
    return p


def test_a_supersede_replaces_a_cell_by_its_rerun_in_another_store_and_the_board_names_both(tmp_path):
    store = tmp_path / "runs"
    old = _two_folds(store)
    before = _snapshot(old)
    assert _board(store)[0].dev.values["sharpe_net"] == pytest.approx(5.0)      # (1 + 9) / 2
    new = _run(tmp_path / "runs" / "other_store", "20260105T000000Z-b-cfg-f2", fold=-2, sharpe=3.0)
    _supersede(store, [{"old_run_id": old.name, "new_run_dir": "runs/other_store/scenarios/recs/" + new.name,
                        "reason": "suspect cell", "decision": "D-999"}])
    (row,) = _board(store)
    assert row.dev.values["sharpe_net"] == pytest.approx(2.0)                   # (1 + 3) / 2: the re-run's number
    assert row.dev.n_rows == 2 and row.dev.folds == (-3, -2)
    notes = board_notes([row])
    assert len(notes) == 1 and old.name in notes[0] and new.name in notes[0] and "D-999" in notes[0]
    status = dict(zip(TABLE_HEADER, table_cells(row)))["status"]
    assert "1 cell superseded by a re-run" in status
    md = leaderboard_markdown([row])
    assert old.name in md and new.name in md
    assert _snapshot(old) == before                                              # the old cell is never edited


@pytest.mark.parametrize("case, match", [
    ("missing", "is missing"), ("unscored", "not scored"), ("fold", "fold -2 vs -3"), ("seed", "seed 0 vs 1"),
    ("configuration", "configuration 'cfg' vs 'other'"), ("hash", "config_hash 'h1' vs 'h2'"),
    ("no_old", "holds no cell"), ("twice", "superseded twice"), ("malformed", "exactly the non-empty strings")])
def test_a_supersede_that_cannot_be_applied_fails_loudly(tmp_path, case, match):
    store = tmp_path / "runs"
    old = _two_folds(store)
    kw = {"fold": -2}
    if case == "unscored":
        kw["status"] = "failed"
    elif case == "fold":
        kw["fold"] = -3
    elif case == "seed":
        kw["seed"] = 1
    elif case == "configuration":
        kw["configuration"] = "other"
    elif case == "hash":
        kw["config_hash"] = "h2"
    new_id = "20260105T000000Z-b-cfg"
    if case != "missing":
        _run(store / "re", new_id, **kw)
    rec = {"old_run_id": "nope" if case == "no_old" else old.name,
           "new_run_dir": f"runs/re/scenarios/recs/{new_id}", "reason": "r", "decision": "D-1"}
    recs = [rec, rec] if case == "twice" else [rec]
    if case == "malformed":
        recs = [{**rec, "decision": ""}]
    _supersede(store, recs)
    with pytest.raises(SupersedeError, match=match):
        _board(store)


def test_the_cli_refuses_a_board_whose_supersede_cannot_be_applied(tmp_path, capsys):
    from neural_trade.cli import main

    store = tmp_path / "runs"
    old = _two_folds(store)
    _supersede(store, [{"old_run_id": old.name, "new_run_dir": "runs/gone", "reason": "r", "decision": "D-1"}])
    assert main(["leaderboard", S, "--store", str(store), "--specs-dir", str(tmp_path / "none")]) == 2
    assert "leaderboard refused" in capsys.readouterr().err


def test_a_duplicate_fold_seed_pair_is_never_averaged_as_a_seed(tmp_path):
    store = tmp_path / "runs"
    _run(store, "20260101T000000Z-a-cfg-f3", fold=-3, sharpe=1.0)
    _run(store, "20260101T000100Z-a-cfg-f2", fold=-2, sharpe=3.0)
    dup = _run(store, "20260101T000200Z-b-cfg-f2", fold=-2, sharpe=7.0)
    _run(store, "20260101T000300Z-c-cfg-f2-failed", fold=-2, seed=1, status="failed")
    (row,) = _board(store)
    # both cells of (fold -2, seed 0) leave the numbers: the mean is fold -3's alone, never (1 + (3 + 7) / 2) / 2
    assert row.dev.values["sharpe_net"] == pytest.approx(1.0) and row.dev.n_rows == 1
    rail = {g.name: g for g in row.guard_rails}["duplicate_cells"]
    assert not rail.passed and dup.name in rail.detail and "fold -2 seed 0: 2 scored cells" in rail.detail
    assert row.disqualified and not row.is_winner
    assert any("duplicate (fold, seed)" in n and dup.name in n for n in board_notes([row]))
    # a failed cell beside a scored one on the same (fold, seed) is no duplicate
    store2 = tmp_path / "runs2"
    _run(store2, "20260101T000000Z-a-cfg-f2", fold=-2, sharpe=3.0)
    _run(store2, "20260101T000100Z-b-cfg-f2", fold=-2, status="failed")
    (row2,) = _board(store2)
    assert row2.duplicates == () and "duplicate_cells" not in {g.name for g in row2.guard_rails}


def test_a_supersede_resolves_a_duplicate_in_the_same_store(tmp_path):
    store = tmp_path / "runs"
    _run(store, "20260101T000000Z-a-cfg-f3", fold=-3, sharpe=1.0)
    old = _run(store, "20260101T000100Z-a-cfg-f2", fold=-2, sharpe=3.0)
    new = _run(store, "20260101T000200Z-b-cfg-f2", fold=-2, sharpe=7.0)
    _supersede(store, [{"old_run_id": old.name, "new_run_dir": f"runs/scenarios/recs/{new.name}",
                        "reason": "r", "decision": "D-1"}])
    (row,) = _board(store)
    assert row.duplicates == () and row.dev.values["sharpe_net"] == pytest.approx(4.0)


def test_the_real_loss_prune_v1_board_uses_the_f39_rerun():
    repo = Path(__file__).resolve().parent.parent
    old = "20261001T000824Z-fb840fd-d0074ed7-ece0__f-39__s0"
    new = "20261003T093120Z-2573116-d0074ed7-ece0__f-39__s0"
    runs = repo / "runs"
    if not (runs / "scenarios" / "loss_prune_v1" / old).is_dir() \
            or not (runs / "loss_prune_v1_ece0_f39_rerun" / "scenarios" / "loss_prune_v1" / new).is_dir():
        pytest.skip("loss_prune_v1's cells are not in this checkout")
    from neural_trade.experiments.store import read_run

    rows = [read_run(d, runs)[0] for d in RunStore(runs).run_dirs("loss_prune_v1")]
    board = {r.configuration: r for r in build_leaderboard(rows, store_root=runs)}
    ece0 = board["ece0"]
    assert ece0.dev.values["sharpe_net"] == pytest.approx(1.4916, abs=5e-4)    # BACKLOG NT-168: 1.492, not 1.597
    assert ece0.dev.fold_values["sharpe_net"][-39] == pytest.approx(5.17, abs=5e-3)
    assert len(ece0.superseded) == 1 and old in ece0.superseded[0] and new in ece0.superseded[0]


# ------------------------------------------------------------------ NT-441: part of a scenario
def _two_configurations(store, scenario=S, *, old_status="done"):
    """cfg and other on folds -3 and -2; returns cfg's fold -2 cell, which the records below replace."""
    _run(store, "20260101T000000Z-a-cfg-f3", fold=-3, sharpe=1.0, scenario=scenario)
    old = _run(store, "20260101T000100Z-a-cfg-f2", fold=-2, sharpe=9.0, status=old_status, scenario=scenario)
    _run(store, "20260101T000200Z-a-oth-f3", configuration="other", fold=-3, sharpe=2.0, scenario=scenario)
    _run(store, "20260101T000300Z-a-oth-f2", configuration="other", fold=-2, sharpe=4.0, scenario=scenario)
    return old


def _rerun_record(store, old, scenario=S):
    new = _run(store / "re", "20260105T000000Z-b-cfg-f2", fold=-2, sharpe=3.0, scenario=scenario)
    _supersede(store, [{"old_run_id": old.name, "new_run_dir": f"runs/re/scenarios/{scenario}/{new.name}",
                        "reason": "r", "decision": "D-1"}], scenario=scenario)
    return new


def test_a_part_of_a_scenario_gets_the_cells_of_the_whole_board(tmp_path):
    """One configuration's rows, chosen before or after the records, build the row the whole board builds; a part
    whose rows hold no cell of a record is not stopped by it; applying the records twice changes nothing."""
    store = tmp_path / "runs"
    old = _two_configurations(store)
    new = _rerun_record(store, old)
    st = RunStore(store, store / "idx.sqlite")
    rows = st.sync(S)
    whole = {r.configuration: r for r in build_leaderboard(rows, store_root=st.root)}
    assert whole["cfg"].dev.values["sharpe_net"] == pytest.approx(2.0)          # (1 + 3) / 2: the re-run in place
    assert whole["other"].dev.values["sharpe_net"] == pytest.approx(3.0) and not whole["other"].superseded
    for name in ("cfg", "other"):
        before = [r for r in rows if r["configuration"] == name]               # chosen by identity, then applied
        after = scenario_rows(st, S, keep=lambda r, n=name: r["configuration"] == n)   # applied, then chosen
        for part in (before, after):
            (row,) = build_leaderboard(part, store_root=st.root)
            assert row.dev.values == whole[name].dev.values and row.superseded == whole[name].superseded
    assert sorted(r["run_id"] for r in after) == sorted(r["run_id"] for r in rows if r["configuration"] == "other")
    cfg = scenario_rows(st, S, keep=lambda r: r["configuration"] == "cfg")
    assert sorted(r["run_id"] for r in cfg) == sorted(["20260101T000000Z-a-cfg-f3", new.name])
    applied, notes = apply_supersedes(rows, st.root)
    again, notes_again = apply_supersedes(applied, st.root)
    assert again == applied and len(notes) == 1 and notes_again == notes    # applied once; its note stays
    old_row = next(r for r in rows if r["run_id"] == old.name)
    assert apply_supersedes(applied + [old_row], st.root)[0] == applied     # the old cell never returns beside it


def test_the_part_is_chosen_after_the_records_so_a_failed_cell_gives_way_to_its_rerun(tmp_path):
    """The replaced cell failed and its re-run scored: the scored cells of the scenario hold the re-run (a sweep's
    trial score reads its done cells this way)."""
    store = tmp_path / "runs"
    old = _two_configurations(store, old_status="failed")
    new = _rerun_record(store, old)
    st = RunStore(store, store / "idx.sqlite")
    st.sync(S)
    done = scenario_rows(st, S, keep=lambda r: r["status"] == "done" and r["configuration"] == "cfg")
    assert sorted(r["run_id"] for r in done) == sorted(["20260101T000000Z-a-cfg-f3", new.name])
    (row,) = build_leaderboard(done, store_root=st.root)
    assert row.dev.values["sharpe_net"] == pytest.approx(2.0) and row.dev.n_rows == 2


@pytest.mark.parametrize("case, match", [
    ("missing", "is missing"), ("unscored", "not scored"), ("configuration", "configuration 'cfg' vs 'other'"),
    ("no_old", "holds no cell"), ("twice", "superseded twice"), ("malformed", "exactly the non-empty strings")])
def test_a_wrong_record_outside_the_part_is_refused_as_on_the_whole_board(tmp_path, case, match):
    """The part holds only the configuration 'other'; the record names a cell of 'cfg' (or none): checked against the
    whole scenario, with the whole board's error, never skipped."""
    store = tmp_path / "runs"
    old = _two_configurations(store)
    kw = {"fold": -2}
    if case == "unscored":
        kw["status"] = "failed"
    elif case == "configuration":
        kw["configuration"] = "other"
    new_id = "20260105T000000Z-b-cfg"
    if case != "missing":
        _run(store / "re", new_id, **kw)
    rec = {"old_run_id": "nope" if case == "no_old" else old.name,
           "new_run_dir": f"runs/re/scenarios/recs/{new_id}", "reason": "r", "decision": "D-1"}
    recs = [rec, rec] if case == "twice" else [rec]
    if case == "malformed":
        recs = [{**rec, "decision": ""}]
    _supersede(store, recs)
    st = RunStore(store, store / "idx.sqlite")
    rows = st.sync(S)
    other = [r for r in rows if r["configuration"] == "other"]
    with pytest.raises(SupersedeError, match=match) as whole:
        build_leaderboard(rows, store_root=st.root)
    with pytest.raises(SupersedeError, match=match) as part:
        build_leaderboard(other, store_root=st.root)
    with pytest.raises(SupersedeError, match=match):
        scenario_rows(st, S, keep=lambda r: r["configuration"] == "other")
    assert str(part.value) == str(whole.value)


# ------------------------------------------------------------------ NT-171: recorded rescores
RESCORE_COLS = ("config_id", "run_id", "run_dir", "role", "sharpe_net", "total_return", "max_drawdown", "n_trades",
                "buy_and_hold/total_return", "random_same_freq/percentile_total_return")


def _rescore(store, name, cells, *, created="20260201T000000Z", confs=None, values=None, scenario=S,
             scenario_backtest=None, seeds=None, cell_extra=None):
    d = Path(store) / "scenarios" / scenario / "rescore" / name
    d.mkdir(parents=True, exist_ok=True)
    confs = confs or [{"id": "cq0", "entry": "cq0", "strategy": "calibrated_quantile", "params": {},
                       "backtest": {"fee_bps": 0.0, "half_spread_bps": 0.0, "slippage_bps": 0.0}}]
    meta = {"created_utc": created, "scenario": scenario, "scenario_backtest": dict(scenario_backtest or {}),
            "random_seeds_override": seeds, "configurations": confs,
            "cells": [{"run_dir": f"scenarios/{scenario}/{c.name}", "run_id": c.name, "role": "dev",
                       "bar_minutes": 1.0, **(cell_extra or {})} for c in cells]}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with open(d / "cells.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(RESCORE_COLS)
        for conf in confs:
            for i, c in enumerate(cells):
                v = (values or {}).get((conf["id"], c.name), 2.0 + i)
                w.writerow([conf["id"], c.name, f"scenarios/{scenario}/{c.name}", "dev", v, 0.03, 0.04, 30, 0.01, 90])
    return d


def _thirteen(store):
    a = _run(store, "20260101T000000Z-a-cfg-f3", fold=-3, sharpe=-5.0, cost=(10.0, 1.0, 2.0))
    b = _run(store, "20260101T000100Z-a-cfg-f2", fold=-2, sharpe=-6.0, cost=(10.0, 1.0, 2.0))
    return a, b


def test_a_recorded_rescore_supplies_the_numbers_at_the_boards_profile_and_says_so(tmp_path):
    store = tmp_path / "runs"
    a, b = _thirteen(store)
    (row,) = _board(store)
    assert not row.cost_comparable and row.disqualified                         # 13 bps/side stored, no rescore
    _rescore(store, "zero-20260201T000000Z", [a, b], values={("cq0", a.name): 2.0, ("cq0", b.name): 4.0})
    (row,) = _board(store)
    assert row.dev.values["sharpe_net"] == pytest.approx(3.0) and row.dev.values["n_trades"] == pytest.approx(30)
    assert row.cost_comparable and row.n_rescored == 2 and not row.disqualified and row.is_winner
    assert ("2 of 2 scored cells from a recorded rescore: zero-20260201T000000Z (cq0; matched by run id and time "
            "order: no predictions hash recorded)") in row.cost_text
    head = cost_header([row])
    assert "from a recorded rescore" in head and "zero-20260201T000000Z" in head
    cost_col = TABLE_HEADER.index("cost profile of the net Sharpe (stored, or a recorded rescore's [r])")
    assert "zero-20260201T000000Z" in table_cells(row)[cost_col]


def test_a_cell_already_at_the_boards_profile_keeps_its_stored_numbers(tmp_path):
    store = tmp_path / "runs"
    a = _run(store, "20260101T000000Z-a-cfg-f2", sharpe=1.5)
    _rescore(store, "zero-20260201T000000Z", [a], values={("cq0", a.name): 9.0})
    (row,) = _board(store)
    assert row.dev.values["sharpe_net"] == 1.5 and row.n_rescored == 0
    assert cost_header([row]).endswith("every scored row's stored net Sharpe was computed at it.")


@pytest.mark.parametrize("case, reason", [
    ("other_run", "other predictions"), ("other_dir", "other predictions"), ("before", "before the cell was scored"),
    ("no_created", "records no created_utc"), ("no_finished", "records no finished_utc"),
    ("hash", "predictions hash differs"), ("hash_file_gone", "predictions hash differs"),
    ("max_hold", "backtest settings differ"),
    ("bar", "it backtested 5.0-minute bars, the cell's are 1-minute"), ("no_bar", "records no bar size")])
def test_a_rescore_of_other_predictions_or_settings_is_refused_with_its_reason(tmp_path, case, reason):
    store = tmp_path / "runs"
    a = _run(store, "20260101T000000Z-a-cfg-f2", sharpe=-5.0, cost=(10.0, 1.0, 2.0),
             finished=None if case == "no_finished" else "20260101T010000Z")
    (a / "predictions_oos.npz").write_bytes(b"x")
    created = {"before": "20251231T000000Z", "no_created": None}.get(case, "20260201T000000Z")
    d = _rescore(store, "zero-20260201T000000Z", [a], created=created,
                 cell_extra={"predictions_sha256": {"predictions_oos.npz": "0" * 64}} if case == "hash" else
                 {"predictions_sha256": {"predictions_cal.npz": "0" * 64}} if case == "hash_file_gone" else
                 {"bar_minutes": 5.0} if case == "bar" else {"bar_minutes": None} if case == "no_bar" else None)
    if case in ("other_run", "other_dir"):   # the same run id at another directory is other predictions too
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if case == "other_run":
            meta["cells"][0]["run_id"] = "20250101T000000Z-older-run"
        else:
            meta["cells"][0]["run_dir"] = f"scenarios/elsewhere/{a.name}"
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if case == "max_hold":
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        meta["configurations"][0]["backtest"]["max_hold"] = 5
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (row,) = _board(store)
    assert row.n_rescored == 0 and not row.cost_comparable and row.dev.values["sharpe_net"] == -5.0
    assert len(row.rescore_refusals) == 1 and reason in row.rescore_refusals[0]
    assert "Rescores refused" in cost_header([row]) and reason in cost_header([row])


def test_a_matching_predictions_hash_is_accepted_and_the_board_says_which_rule_matched(tmp_path):
    import hashlib

    from neural_trade.experiments.leaderboard import RESCORE_RULE_HASH, RESCORE_RULE_STAMPS

    store = tmp_path / "runs"
    a = _run(store, "20260101T000000Z-a-cfg-f2", sharpe=-5.0, cost=(10.0, 1.0, 2.0))
    (a / "predictions_oos.npz").write_bytes(b"x")
    _rescore(store, "zero-20260201T000000Z", [a],
             cell_extra={"predictions_sha256": {"predictions_oos.npz": hashlib.sha256(b"x").hexdigest()}})
    (row,) = _board(store)
    assert row.n_rescored == 1 and f"(cq0; {RESCORE_RULE_HASH})" in row.cost_text
    assert RESCORE_RULE_STAMPS not in row.cost_text and RESCORE_RULE_HASH in cost_header([row])
    # a rescore of the time before NT-445 (no hash recorded) is still accepted, by the run id and the stamps, and says so
    _rescore(store, "zero-20260201T000000Z", [a])
    (row,) = _board(store)
    assert row.n_rescored == 1 and f"(cq0; {RESCORE_RULE_STAMPS})" in row.cost_text
    assert RESCORE_RULE_STAMPS in table_cells(row)[TABLE_HEADER.index(TABLE_HEADER[4])]


def test_a_bar_size_alone_decides_between_two_otherwise_equal_rescores(tmp_path):
    """NT-445: two rescores that differ only in the bar size they backtested: the one at the cell's bar size is
    taken, even though the other is newer; with only the other one the cell keeps its stored numbers."""
    store = tmp_path / "runs"
    a = _run(store, "20260101T000000Z-a-cfg-f2", sharpe=-5.0, cost=(10.0, 1.0, 2.0))
    _rescore(store, "same-20260201T000000Z", [a], values={("cq0", a.name): 2.0})
    _rescore(store, "five-20260301T000000Z", [a], created="20260301T000000Z", values={("cq0", a.name): 7.0},
             cell_extra={"bar_minutes": 5.0})
    (row,) = _board(store)
    assert row.dev.values["sharpe_net"] == 2.0 and "same-20260201T000000Z" in row.cost_text
    assert any("five-20260301T000000Z: it backtested 5.0-minute bars" in x for x in row.rescore_refusals)
    shutil.rmtree(store / "scenarios" / S / "rescore" / "same-20260201T000000Z")
    (row,) = _board(store)
    assert row.n_rescored == 0 and row.dev.values["sharpe_net"] == -5.0 and not row.cost_comparable


def test_a_rescore_of_another_strategy_or_another_profile_does_not_apply(tmp_path):
    store = tmp_path / "runs"
    a = _run(store, "20260101T000000Z-a-cfg-f2", sharpe=-5.0, cost=(10.0, 1.0, 2.0))
    _rescore(store, "other-20260201T000000Z", [a], confs=[
        {"id": "cq95", "strategy": "calibrated_quantile", "params": {"entry_quantile": 0.95},
         "backtest": {"fee_bps": 0.0, "half_spread_bps": 0.0, "slippage_bps": 0.0}},
        {"id": "cq5bps", "strategy": "calibrated_quantile", "params": {},
         "backtest": {"fee_bps": 5.0, "half_spread_bps": 0.0, "slippage_bps": 0.0}}])
    (row,) = _board(store)
    assert row.n_rescored == 0 and row.rescore_refusals == () and not row.cost_comparable
    # the same reader serves a board at another profile: a scenario at 5 bps/side takes the 5 bps configuration
    (row,) = _board(store, board_cost=scenario_cost_profile({"fee_bps": 5.0}))
    assert row.n_rescored == 1 and row.cost_comparable and "(cq5bps;" in row.cost_text
    # the default entry quantile (0.9) written out is the same strategy as the cell's empty params
    _rescore(store, "explicit-20260301T000000Z", [a], confs=[
        {"id": "cq90", "strategy": "calibrated_quantile", "params": {"entry_quantile": 0.9},
         "backtest": {"fee_bps": 0.0, "half_spread_bps": 0.0, "slippage_bps": 0.0}}])
    assert "(cq90;" in _board(store)[0].cost_text


def test_the_newest_rescore_by_its_own_stamp_wins_never_the_file_time(tmp_path):
    store = tmp_path / "runs"
    a = _run(store, "20260101T000000Z-a-cfg-f2", sharpe=-5.0, cost=(10.0, 1.0, 2.0))
    old = _rescore(store, "zero-20260201T000000Z", [a], created="20260201T000000Z", values={("cq0", a.name): 1.0})
    new = _rescore(store, "zero-20260301T000000Z", [a], created="20260301T000000Z", values={("cq0", a.name): 2.0})
    os.utime(old / "meta.json", (2_000_000_000, 2_000_000_000))                 # the older rescore's files look newer
    os.utime(old, (2_000_000_000, 2_000_000_000))
    os.utime(new / "meta.json", (1_000_000_000, 1_000_000_000))
    (row,) = _board(store)
    assert row.dev.values["sharpe_net"] == 2.0 and "zero-20260301T000000Z" in row.cost_text


def test_the_stored_spec_fallback_is_chosen_by_the_specs_own_stamp_not_mtime(tmp_path):
    store = tmp_path / "runs"
    specs = store / "scenarios" / S / "specs"
    specs.mkdir(parents=True)
    for h, folds in (("aaaa", [-3, -1]), ("bbbb", [-4, -3, -1])):
        (specs / f"{h}.json").write_text(json.dumps({"name": S, "folds": folds}), encoding="utf-8")
    r_old = _run(store, "20260101T000000Z-a-cfg-f3", fold=-3)
    r_new = _run(store, "20260301T000000Z-a-cfg-f2", fold=-2)
    for d, h in ((r_old, "bbbb"), (r_new, "aaaa")):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        meta["engine"]["spec_hash"] = h
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    os.utime(specs / "bbbb.json", (2_000_000_000, 2_000_000_000))               # the older spec's file looks newer
    os.utime(specs / "aaaa.json", (1_000_000_000, 1_000_000_000))
    spec, where = find_scenario_spec(S, tmp_path / "none", specs)
    assert where == "stored spec specs/aaaa.json" and spec["folds"] == [-3, -1]
    # no run recorded either hash: the hash order decides (the last name), still no file time
    for d in (r_old, r_new):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        meta["engine"]["spec_hash"] = "zzzz"
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert find_scenario_spec(S, tmp_path / "none", specs)[1] == "stored spec specs/bbbb.json"


# ------------------------------------------------------------------ NT-364: thresholds per cell
def test_cell_thresholds_names_the_file_that_watched_each_cell(tmp_path):
    def d(name, monitor=None, alarms=False):
        p = tmp_path / name
        p.mkdir()
        if monitor is not None:
            (p / "monitor.json").write_text(json.dumps(monitor) if not isinstance(monitor, str) else monitor,
                                            encoding="utf-8")
        if alarms:
            (p / "alarms.jsonl").write_text("", encoding="utf-8")
        return p

    assert cell_thresholds(d("v2", {"thresholds": "v2", "thresholds_file": "configs/monitor_thresholds_v2.yaml"})) == "v2"
    assert cell_thresholds(d("v6", {"thresholds": None, "thresholds_file": "configs/monitor_thresholds_v6.yaml"})) \
        == "configs/monitor_thresholds_v6.yaml"
    assert cell_thresholds(d("file_v2", {"thresholds": None, "thresholds_file": "configs/monitor_thresholds_v2.yaml"})) \
        == "v2"
    assert cell_thresholds(d("pre333", {"thresholds_path": "x/monitor_thresholds_v1.yaml",
                                        "thresholds_sha256": "98ab"})) == "v1"
    assert cell_thresholds(d("memory", {"thresholds": None, "thresholds_file": None})) == "built in memory"
    assert cell_thresholds(d("empty", {})) == "not recorded"
    assert cell_thresholds(d("bad", "{not json")) == "not recorded"
    assert cell_thresholds(d("alarms_only", alarms=True)) == "not recorded"
    assert cell_thresholds(d("none")) is None


def test_the_alarms_column_names_each_cells_thresholds_and_a_mixed_board_says_so(tmp_path):
    store = tmp_path / "runs"
    v2 = {"thresholds": "v2", "thresholds_file": "configs/monitor_thresholds_v2.yaml"}
    v1 = {"thresholds_path": "x/monitor_thresholds_v1.yaml", "thresholds_sha256": "98ab"}
    _run(store, "20260101T000000Z-a-old-f3", configuration="old", fold=-3, monitor=v1)
    _run(store, "20260101T000100Z-a-old-f2", configuration="old", fold=-2, monitor=v2)
    _run(store, "20260101T000200Z-a-new-f3", configuration="new", fold=-3, monitor=v2)
    _run(store, "20260101T000300Z-a-new-f2", configuration="new", fold=-2, monitor=v2)
    _run(store, "20260101T000400Z-a-bare-f3", configuration="bare", fold=-3)
    board = {r.configuration: r for r in _board(store)}
    col = next(k for k in TABLE_HEADER if k.startswith("training alarms"))
    text = {c: dict(zip(TABLE_HEADER, table_cells(r)))[col] for c, r in board.items()}
    assert text["old"] == "none (2 cells monitored; thresholds v1 (1), v2 (1))"
    assert text["new"] == "none (2 cells monitored; thresholds v2)"
    assert text["bare"].startswith("n/a")
    assert board["old"].alarm_thresholds == ("v1", "v2") and board["bare"].alarm_thresholds == ()
    rows = list(board.values())
    md = leaderboard_markdown(rows)
    assert "different monitor thresholds files: v1, v2" in md
    one = [board["new"], board["bare"]]
    assert not any("thresholds files" in n for n in board_notes(one))
    assert "different monitor thresholds files" not in leaderboard_markdown(one)


def test_the_figure_caption_carries_the_boards_notes(tmp_path):
    from neural_trade.visualization.leaderboard_fig import leaderboard_figure

    store = tmp_path / "runs"
    _run(store, "20260101T000000Z-a-cfg-f3", fold=-3, monitor={"thresholds": "v1"})
    _run(store, "20260101T000100Z-a-cfg-f2", fold=-2, monitor={"thresholds": "v2"})
    fig = leaderboard_figure(_board(store))
    title = json.dumps(fig.to_plotly_json()["layout"].get("title"))
    assert "different monitor thresholds files" in title


def test_a_rescore_fed_row_is_marked_and_its_coarser_random_null_is_said_where_the_percentile_is(tmp_path):
    from neural_trade.experiments.leaderboard import RESCORE_MARK
    from neural_trade.visualization.leaderboard_fig import leaderboard_figure

    store = tmp_path / "runs"
    a, b = _thirteen(store)
    _rescore(store, "zero-20260201T000000Z", [a, b], seeds=20)
    (row,) = _board(store)
    cells = dict(zip(TABLE_HEADER, table_cells(row)))
    null = "random null of 20 seeds (the cells': 100) in 2 of 2 rescored cells"
    assert RESCORE_MARK == "[r]" and cells[TABLE_HEADER[3]].endswith(" [r]")
    assert null in cells["dev random-null percentile"]
    assert null in next(g.detail for g in row.guard_rails if g.name == "beat_random_null")
    assert any(n.startswith("[r] marks a row") for n in board_notes([row]))
    fig = leaderboard_figure([row])
    assert "[r]" in fig.layout.yaxis.ticktext[0] and "[r] marks a row" in fig.layout.title.text


def test_a_row_with_no_rescore_carries_no_mark_and_no_note(tmp_path):
    store = tmp_path / "runs"
    _run(store, "20260101T000000Z-a-cfg-f2", sharpe=1.5)
    (row,) = _board(store)
    cells = table_cells(row)
    assert "[r]" not in cells[3] and "random null of" not in cells[9]
    assert not any("[r]" in n for n in board_notes([row]))


# ------------------------------------------------------------------ NT-168: the notebook panel's refresh paths
def _panel(tmp_path):
    pytest.importorskip("ipywidgets")
    from neural_trade.notebook.control_panel import ControlPanel

    store = tmp_path / "runs"
    sid = "sw1"
    (store / "sweeps" / sid).mkdir(parents=True)
    (store / "sweeps" / sid / "sweep.json").write_text(json.dumps(
        {"sweep_id": sid, "scenario": sid, "mode": "quick", "state": "done", "trials": []}), encoding="utf-8")
    _run(store, "20260101T000000Z-a-cfg-f3", fold=-3, sharpe=1.0, scenario=sid)
    old = _run(store, "20260101T000100Z-a-cfg-f2", fold=-2, sharpe=9.0, scenario=sid)
    RunStore(store).sync(sid)
    p = ControlPanel(store=str(store), specs_dir=str(tmp_path / "none"), root=tmp_path)
    p.board()
    assert p.board_rows()[0].dev.values["sharpe_net"] == 5.0 and p.board_error is None
    bad = _supersede(store, [{"old_run_id": old.name, "new_run_dir": "runs/gone", "reason": "r", "decision": "D-1"}],
                     scenario=sid)
    return p, bad


def _status(p):
    return p._w["board_status"].value


def test_the_panels_poll_shows_a_refused_board_and_retries_until_it_is_fixed(tmp_path):
    import threading

    p, bad = _panel(tmp_path)
    stop = threading.Event()
    calls = []

    def one_poll(_every):        # stop.wait: run exactly one poll iteration
        calls.append(1)
        return len(calls) > 1

    stop.wait = one_poll
    p._poll(stop, 0.0)                                       # never raises
    assert "Board refused: a supersede record cannot be applied" in _status(p)
    assert str(bad) in _status(p) and "the board below is the one of" in _status(p).lower()
    assert "is missing" in p.board_error and p.board_rows()[0].dev.values["sharpe_net"] == 5.0
    with pytest.raises(SupersedeError):                       # the fingerprint was not taken: a poll tries again
        p.refresh_board()
    bad.unlink()
    calls.clear()
    p._poll(stop, 0.0)
    assert p.board_error is None and "Board refused" not in _status(p)
    assert p.board_rows()[0].dev.values["sharpe_net"] == 5.0


def test_the_refresh_button_shows_the_refusal_in_the_status_line(tmp_path):
    p, bad = _panel(tmp_path)
    assert p._refresh_shown(force=True) is False             # the button's callback
    assert "Board refused" in _status(p) and str(bad) in _status(p)
    with pytest.raises(SupersedeError):                       # a call in a cell still raises
        p.refresh_board(force=True)
    p._choose_board_ids(["sw1"])                               # the sweep selector's callback
    assert "Board refused" in _status(p)


def test_a_new_panels_board_raises_in_the_cell_and_keeps_the_refusal_on_screen(tmp_path):
    from neural_trade.notebook.control_panel import ControlPanel

    p, bad = _panel(tmp_path)
    p2 = ControlPanel(store=p.store.root, specs_dir=str(tmp_path / "none"), root=tmp_path)
    with pytest.raises(SupersedeError):
        p2.board()
    assert "Board refused" in _status(p2) and "no board has been drawn yet" in _status(p2).lower()


def test_a_half_written_file_does_not_end_the_polling(tmp_path, monkeypatch):
    import threading

    from neural_trade.notebook import panel_data as PD

    p, bad = _panel(tmp_path)
    real = PD.build_board

    def torn(*a, **k):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")

    monkeypatch.setattr(PD, "build_board", torn)
    stop = threading.Event()
    n = []
    stop.wait = lambda _e: (n.append(1), len(n) > 2)[1]       # two poll iterations
    p._poll(stop, 0.0)
    assert len(n) == 3 and "Board refresh failed: ValueError" in _status(p)
    monkeypatch.setattr(PD, "build_board", real)
    bad.unlink()          # the store is back where the drawn board was: the pending error still makes it rebuild
    n.clear()
    p._poll(stop, 0.0)
    assert p.board_error is None and "Board refresh failed" not in _status(p)


# ------------------------------------------------------------------ NT-441: the compare tab
def _compare_panel(tmp_path, *, draw_comparison=True):
    """A panel on sweep sw1 with two configurations on its board (and its comparison drawn); returns (panel, the
    store, cfg's fold -2 cell)."""
    pytest.importorskip("ipywidgets")
    from neural_trade.notebook.control_panel import ControlPanel

    store = tmp_path / "runs"
    sid = "sw1"
    (store / "sweeps" / sid).mkdir(parents=True)
    (store / "sweeps" / sid / "sweep.json").write_text(json.dumps(
        {"sweep_id": sid, "scenario": sid, "mode": "quick", "state": "done", "trials": []}), encoding="utf-8")
    old = _two_configurations(store, sid)
    RunStore(store).sync(sid)
    p = ControlPanel(store=str(store), specs_dir=str(tmp_path / "none"), root=tmp_path)
    if draw_comparison:
        p.comparison()
    else:
        p.board()
    return p, store, old


def _note(p):
    return p._w["compare_note"].value


def test_the_compare_button_shows_a_refusal_in_the_comparisons_status_line(tmp_path):
    p, store, old = _compare_panel(tmp_path)
    assert "2 cell(s)" in _note(p) and p._w["compare_figs"].children                 # a comparison is drawn
    bad = _supersede(store, [{"old_run_id": old.name, "new_run_dir": "runs/gone", "reason": "r", "decision": "D-1"}],
                     scenario="sw1")
    p._w["compare_go"].click()                                     # the button's callback: shown, never raised
    assert "Comparison refused: a supersede record cannot be applied" in _note(p)
    assert "is missing" in _note(p) and str(bad) in _note(p) and "press Compare again" in _note(p)
    assert p._w["compare_verdict"].value == "" and p._w["compare_figs"].children == ()  # nothing from a refused store
    with pytest.raises(SupersedeError):                            # a call in a cell still raises
        p.compare()
    bad.unlink()
    p._w["compare_go"].click()
    assert "refused" not in _note(p) and "2 cell(s)" in _note(p) and p._w["compare_figs"].children


def test_a_new_comparison_view_raises_in_the_cell_and_keeps_the_refusal_on_screen(tmp_path):
    p, store, old = _compare_panel(tmp_path, draw_comparison=False)
    _supersede(store, [{"old_run_id": old.name, "new_run_dir": "runs/gone", "reason": "r", "decision": "D-1"}],
               scenario="sw1")
    with pytest.raises(SupersedeError, match="is missing"):
        p.comparison()
    assert "Comparison refused" in _note(p) and p._w["compare_figs"].children == ()


# ------------------------------------------------------------------ NT-445: follow-ups of NT-168's QA
def test_the_panels_poll_sees_a_rescore_that_lands_in_two_steps(tmp_path):
    """QA's cases H to L: rescore.py makes the folder first and writes its files afterwards. A poll that lands in
    between must not fix the old board: the next poll after the files are written redraws, with the rescore."""
    pytest.importorskip("ipywidgets")
    from neural_trade.notebook.control_panel import ControlPanel

    store = tmp_path / "runs"
    sid = "sw1"
    (store / "sweeps" / sid).mkdir(parents=True)
    (store / "sweeps" / sid / "sweep.json").write_text(json.dumps(
        {"sweep_id": sid, "scenario": sid, "mode": "quick", "state": "done", "trials": []}), encoding="utf-8")
    cells = [_run(store, "20260101T000000Z-a-cfg-f3", fold=-3, sharpe=1.0, scenario=sid, cost=(10.0, 1.0, 2.0)),
             _run(store, "20260101T000100Z-a-cfg-f2", fold=-2, sharpe=9.0, scenario=sid, cost=(10.0, 1.0, 2.0))]
    RunStore(store).sync(sid)
    p = ControlPanel(store=str(store), specs_dir=str(tmp_path / "none"), root=tmp_path)
    p.board()

    def shown():
        (r,) = p.board_rows()
        return r.dev.values["sharpe_net"], r.n_rescored, r.cost_comparable

    assert shown() == (5.0, 0, False)                                         # H: stored at 13 bps/side
    built = _rescore(tmp_path / "staging", "zero-20270101T000000Z", cells, created="20270101T000000Z",
                     scenario=sid, values={("cq0", c.name): 4.0 for c in cells})
    rd = store / "scenarios" / sid / "rescore" / built.name
    rd.mkdir(parents=True)
    assert p._refresh_shown() is True and shown() == (5.0, 0, False)          # I: the empty folder
    shutil.copy2(built / "cells.csv", rd / "cells.csv")
    assert p._refresh_shown() is True and shown() == (5.0, 0, False)          # cells.csv, no meta.json yet
    (rd / "meta.json").write_text((built / "meta.json").read_text(encoding="utf-8")[:40], encoding="utf-8")
    assert p._refresh_shown() is True and shown() == (5.0, 0, False)          # a half-written meta.json
    shutil.copy2(built / "meta.json", rd / "meta.json")
    assert p._refresh_shown() is True and shown() == (4.0, 2, True)           # J: the files written
    assert p._refresh_shown() is False and shown() == (4.0, 2, True)          # K: nothing changed since


def test_rescore_writes_its_meta_json_last_and_whole(tmp_path, monkeypatch):
    """A reader that finds meta.json finds the other files: they exist when meta.json appears, and meta.json
    appears by a rename (never half-written)."""
    from types import SimpleNamespace

    from neural_trade.experiments import rescore as R

    order = []
    real_csv = R._csv

    def csv_(path, rows, columns=None):
        order.append(Path(path).name)
        real_csv(path, rows, columns)

    def atomic(path, text, **_k):
        order.append(("atomic", Path(path).name, sorted(p.name for p in Path(path).parent.iterdir())))
        Path(path).write_text(text, encoding="utf-8")

    monkeypatch.setattr(R, "_csv", csv_)
    monkeypatch.setattr(R, "atomic_write_text", atomic)
    monkeypatch.setattr(R, "leaderboard_markdown", lambda _r: "md\n")
    report = SimpleNamespace(out_dir=tmp_path, rows=[{"a": 1}], leaderboard=[{"b": 2}], meta={"cells": []})
    study = SimpleNamespace(to_dict=lambda: {"name": "s"})
    R.write_outputs(report, study)
    assert order == ["cells.csv", "leaderboard.csv",
                     ("atomic", "meta.json", ["cells.csv", "leaderboard.csv", "leaderboard.md", "study.yaml"])]
    with pytest.raises(FileExistsError):                       # an existing rescore is never overwritten
        R.write_outputs(report, study)


def test_a_failed_row_shows_one_short_line_and_keeps_the_whole_text_in_the_record_and_the_hover(tmp_path):
    from neural_trade.experiments.leaderboard import short_error
    from neural_trade.visualization.leaderboard_fig import leaderboard_figure

    store = tmp_path / "runs"
    a = _run(store, "20260101T000000Z-a-probe-f2", configuration="probe", status="failed")
    trace = "Graph execution error:\n\nDetected at node 'FloorMod_1' " + "x" * 300 + "\n" + "  File line\n" * 80
    res = json.loads((a / "result.json").read_text(encoding="utf-8"))
    res["error"] = {"type": "UnknownError", "message": trace}
    (a / "result.json").write_text(json.dumps(res), encoding="utf-8")
    _run(store, "20260101T000000Z-a-cfg-f2", sharpe=1.0)
    rows = _board(store)
    failed = next(r for r in rows if r.status == "failed")
    whole = "UnknownError: " + trace
    assert failed.errors == (whole,)
    assert whole in next(g.detail for g in failed.guard_rails if g.name == "status")      # the record keeps it
    cell = table_cells(failed)[TABLE_HEADER.index("guard-rails")]
    assert "UnknownError: Graph execution error:" in cell and "FloorMod_1" not in cell and len(cell) < 400
    assert "the whole text is in each cell's result.json and in the picture's hover" in cell
    assert cell in leaderboard_markdown(rows)
    assert short_error("a" * 300) == "a" * 99 + "\u2026" and short_error("\n\n  b  \nc") == "b"
    fig = leaderboard_figure(rows)
    hovers = [h for t in fig.data if getattr(t, "customdata", None) is not None for h in t.customdata]
    assert any("FloorMod_1" in h and "File line" in h for h in hovers)                 # the hover keeps it
    table = next(t for t in fig.data if t.type == "table")
    shown = [v for col in table.cells.values for v in col]
    assert not any("FloorMod_1" in str(v) for v in shown)
    # the table's row height follows the longest cell: the failed row no longer stretches it
    assert fig.layout.height < 1500


def test_the_cost_and_percentile_columns_say_the_cells_own_null_in_the_same_words(tmp_path):
    store = tmp_path / "runs"
    a, b = _thirteen(store)
    _rescore(store, "zero-20260201T000000Z", [a, b], seeds=20)
    (row,) = _board(store)
    cells = table_cells(row)
    words = "random null of 20 seeds (the cells': 100)"
    assert words in cells[4] and words in cells[9] and "the cell's:" not in cells[4]
