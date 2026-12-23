"""Supersede records in the paired comparator and the control panel's comparison (NT-441; the rescore's reader is
tested in tests/test_rescore.py) and what the judgement folds share (NT-437 (1), (2); D-090).

Hand-written run directories, as in tests/test_comparator.py, plus the repository's stored comparisons and
loss_prune_v1's light files where the checkout has them (each such test skips when they are absent)."""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml

import neural_trade.experiments.comparator as C
from neural_trade.experiments.comparator import (
    CompareSpec, break_even_correlation, compare, folds_share, pair_runs, per_fold_retention,
)
from neural_trade.experiments.leaderboard import SupersedeError, apply_supersedes, build_leaderboard
from neural_trade.experiments.store import RunStore, read_run
from neural_trade.metrics.statistics import paired_t_ci, pocock_alpha
from tests.test_comparator import AUC_KEY, _write_run

REPO = Path(__file__).resolve().parent.parent
NEW_KEYS = ("superseded", "break_even_correlation", "folds_share")
FOLDS6 = (-1, -2, -3, -4, -5, -6)
T0 = datetime(2020, 1, 1)
# funnel_night_v1 stage 3, the size of the move, hygiene - control, one 3-seed mean per fold
# (runs/experiments/funnel_night_v1/result_stage3.json "hygiene" "size" "diffs"; D-073, D-090)
FUNNEL_SIZE_DIFFS = (0.08007068192858369, 0.03181864778058635, 0.06926664793800782, 0.052299301386714486,
                     0.04378344803052259)


def _nt178():
    path = REPO / "runs" / "impl_logs" / "nt-178" / "fold_correlation.py"
    spec = importlib.util.spec_from_file_location("nt178_fold_correlation", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def _block(first_min: int, n_bars: int):
    """A 1-minute training block of ``n_bars`` bars starting ``first_min`` minutes after T0."""
    return _iso(T0 + timedelta(minutes=first_min)), _iso(T0 + timedelta(minutes=first_min + n_bars - 1))


def _cell(root, scenario, *, seed, fold, scores, configuration="default", created="20260101T000000Z", run_id=None,
          train=None, status="done", test_block=(0, 43200)):
    d = _write_run(Path(root), scenario, seed=seed, fold=fold, scores=scores, configuration=configuration,
                   created_utc=created, run_id=run_id, status=status, test_block=test_block)
    if train is not None:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        meta["blocks"]["train"] = {"start": 0, "stop": 1, "n": 1, "first_timestamp": train[0], "last_timestamp": train[1]}
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def _design(root, diffs, *, folds=None, seeds=(0,), base=0.5, train=None, train_b=None, configuration_a="default",
            configuration_b="default", scenario_a="A", scenario_b="B"):
    """A side = base + diff, B side = base, for each metric of ``diffs`` ({metric: [one diff per fold, None = the
    metric is not recorded on that fold]}); ``train`` / ``train_b``: fold -> training block of A's / B's runs."""
    folds = folds or tuple(-(i + 1) for i in range(len(next(iter(diffs.values())))))
    train_b = train_b if train_b is not None else train
    day = 0
    for i, f in enumerate(folds):
        for s in seeds:
            day += 1
            created = (datetime(2026, 1, 1) + timedelta(days=day)).strftime("%Y%m%dT%H%M%SZ")
            sa = {m: base + v[i] for m, v in diffs.items() if v[i] is not None}
            sb = {m: base for m, v in diffs.items() if v[i] is not None}
            _cell(root, scenario_a, seed=s, fold=f, scores=sa, configuration=configuration_a, created=created,
                  train=train(f) if train else None)
            _cell(root, scenario_b, seed=s, fold=f, scores=sb, configuration=configuration_b, created=created,
                  train=train_b(f) if train_b else None)
    return folds


def _spec(root, folds, **kw):
    d = dict(name="t", scenario_a="A", scenario_b="B", metric=AUC_KEY, min_effect=0.02, judgment_folds=list(folds),
             root=str(root), registered_utc="20260101T000000Z")
    d.update(kw)
    return CompareSpec.from_dict(d)


def _without_new_keys(result) -> str:
    return json.dumps({k: v for k, v in result.to_dict().items() if k not in NEW_KEYS}, indent=2, default=str)


def _entry(result, verdict_of, metric=AUC_KEY):
    (e,) = [b for b in result.break_even if b["verdict_of"] == verdict_of and b["metric"] == metric]
    return e


# ---------------------------------------------------------------------------------- NT-441: supersede records
def _supersede(store, records, scenario="A"):
    p = Path(store) / "scenarios" / scenario / "supersede.json"
    p.write_text(json.dumps({"schema_version": 1, "supersedes": records}), encoding="utf-8")
    return p


def _with_a_suspect_cell(tmp_path):
    """Store ``runs`` with five folds; A's fold -1 cell is the suspect one (value 0.40, the others 0.55 against
    0.50), and its re-run (0.56) lives in another store, ``runs/rerun``."""
    store = tmp_path / "runs"
    folds = _design(store, {AUC_KEY: [-0.10, 0.05, 0.06, 0.04, 0.05]})
    (old,) = [d for d in RunStore(store).run_dirs("A") if "-f-1-" in d.name]
    new = _cell(store / "rerun", "A", seed=0, fold=-1, scores={AUC_KEY: 0.56}, created="20260301T000000Z",
                run_id="20260301T000000Z-rerun-A-s0-f-1")
    return store, folds, old, new


def test_a_supersede_record_replaces_the_cell_by_its_rerun_in_another_store_and_the_result_names_both(tmp_path):
    store, folds, old, new = _with_a_suspect_cell(tmp_path)
    before = compare(_spec(store, folds, name="before"))
    assert [p.a_run_id for p in before.pairs if p.fold == -1] == [old.name]
    assert before.superseded == []
    _supersede(store, [{"old_run_id": old.name, "new_run_dir": f"runs/rerun/scenarios/A/{new.name}",
                        "reason": "trained during a code-tree mix-up", "decision": "D-999"}])
    result = compare(_spec(store, folds, name="after"))
    (p,) = [p for p in result.pairs if p.fold == -1]
    assert p.a_run_id == new.name and p.a_value == pytest.approx(0.56) and p.diff == pytest.approx(0.06)
    assert result.estimate["estimate"] == pytest.approx(np.mean([0.06, 0.05, 0.06, 0.04, 0.05]))
    (s,) = result.superseded
    assert s == {"side": "A", "scenario": "A", "configuration": "default", "fold": -1, "seed": 0,
                 "old_run_id": old.name, "new_run_id": new.name, "new_run_dir": f"runs/rerun/scenarios/A/{new.name}",
                 "decision": "D-999", "reason": "trained during a code-tree mix-up",
                 "record": (store / "scenarios" / "A" / "supersede.json").as_posix(), "in_pairs": True}
    assert json.loads(json.dumps(result.to_dict(), default=str))["superseded"][0]["new_run_id"] == new.name
    md = result.to_markdown()
    assert "Superseded cells" in md and old.name in md and new.name in md and "D-999" in md
    assert md.index("Superseded cells") < md.index("**Verdict:")
    assert pair_runs(_spec(store, folds, name="after"))[0] == result.pairs        # the public pairing applies it too


def test_the_cli_writes_the_superseded_cells_into_result_json_and_report_md(tmp_path, capsys):
    store, folds, old, new = _with_a_suspect_cell(tmp_path)
    _supersede(store, [{"old_run_id": old.name, "new_run_dir": f"runs/rerun/scenarios/A/{new.name}",
                        "reason": "r", "decision": "D-999"}])
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(_spec(store, folds).to_dict()), encoding="utf-8")
    from neural_trade.cli import main

    rc = main(["compare", str(spec_path), "--out", str(tmp_path / "out")])
    capsys.readouterr()
    assert rc == 0
    doc = json.loads((tmp_path / "out" / "result.json").read_text(encoding="utf-8"))
    assert [(s["old_run_id"], s["new_run_id"], s["decision"]) for s in doc["superseded"]] == [(old.name, new.name,
                                                                                               "D-999")]
    assert list(doc)[-3:] == list(NEW_KEYS)
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert old.name in report and new.name in report and "D-999" in report


def _edit_json(path, edit):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    edit(doc)
    Path(path).write_text(json.dumps(doc), encoding="utf-8")


def _rerun_of_the_rerun(store, new):
    """A re-run of ``new`` (fold -1 seed 0 of A) in a third store, ``runs/rerun2``, and the two records of a chain:
    (the old cell -> ``new``, ``new`` -> this one)."""
    third = _cell(store / "rerun2", "A", seed=0, fold=-1, scores={AUC_KEY: 0.57}, created="20260401T000000Z",
                  run_id="20260401T000000Z-rerun2-A-s0-f-1")
    return third, {"old_run_id": new.name, "new_run_dir": f"runs/rerun2/scenarios/A/{third.name}", "reason": "r",
                   "decision": "D"}


def _broken(kind, store, old, new):
    rec = {"old_run_id": old.name, "new_run_dir": f"runs/rerun/scenarios/A/{new.name}", "reason": "r", "decision": "D"}
    if kind == "missing":
        _supersede(store, [{**rec, "new_run_dir": "runs/rerun/scenarios/A/nowhere"}])
    elif kind == "unscored":
        _edit_json(new / "result.json", lambda res: res.update(status="failed"))
        _supersede(store, [rec])
    elif kind == "no_score":                                       # done, but nothing scored (QA of NT-441, point 1)
        _edit_json(new / "result.json", lambda res: res.update(scores={}))
        _supersede(store, [rec])
    elif kind == "null_scores":                                    # done, every score NaN or null
        _edit_json(new / "result.json", lambda res: res.update(scores={AUC_KEY: None, "x": float("nan")}))
        _supersede(store, [rec])
    elif kind == "another_cell":
        _edit_json(new / "meta.json", lambda meta: meta["engine"].update(fold=-2))
        _supersede(store, [rec])
    elif kind == "another_dataset":                                # the comparator's fingerprint (point 2)
        _edit_json(new / "meta.json", lambda meta: meta["dataset"].update(sha256="ds-2"))
        _supersede(store, [rec])
    elif kind == "another_setup":
        _edit_json(new / "meta.json", lambda meta: meta["setup"].update(HORIZON_STEPS=[10, 15, 30]))
        _supersede(store, [rec])
    elif kind == "another_block":
        _edit_json(new / "meta.json", lambda meta: meta["blocks"]["test"].update(stop=999))
        _supersede(store, [rec])
    elif kind == "not_held":
        _supersede(store, [{**rec, "old_run_id": "20250101T000000Z-not-a-cell"}])
    elif kind == "twice":
        _supersede(store, [rec, rec])
    elif kind in ("chain", "chain_reversed"):                      # point 3
        _third, link = _rerun_of_the_rerun(store, new)
        _supersede(store, [rec, link] if kind == "chain" else [link, rec])
    elif kind == "malformed":
        (store / "scenarios" / "A" / "supersede.json").write_text(json.dumps({"schema_version": 2, "supersedes": []}),
                                                                  encoding="utf-8")


@pytest.mark.parametrize("kind, words", [
    ("missing", "is missing"), ("unscored", "is not scored"), ("no_score", "is not scored"),
    ("null_scores", "is not scored"), ("another_cell", "is not a re-run of the same cell"),
    ("another_dataset", r"dataset_sha256 'ds-1' vs 'ds-2'"), ("another_setup", "horizon_steps"),
    ("another_block", r"judged block \(0, 43200, "), ("not_held", "holds no cell with this run id"),
    ("twice", "superseded twice"), ("chain", "a chain of records"), ("chain_reversed", "a chain of records"),
    ("malformed", "schema_version")])
def test_a_record_that_cannot_be_applied_raises_the_boards_own_error(tmp_path, kind, words):
    """The board, the function itself, the comparator and the control panel's comparison refuse the same record with
    the same message (the sweep and the rescore read through the same function: tests/test_sweep.py,
    tests/test_rescore.py)."""
    from neural_trade.notebook import panel_compare as PC

    store, folds, old, new = _with_a_suspect_cell(tmp_path)
    _broken(kind, store, old, new)
    rows = [read_run(d, store)[0] for d in RunStore(store).run_dirs("A")]
    with pytest.raises(SupersedeError, match=words) as board:
        build_leaderboard(rows, store_root=store)
    with pytest.raises(SupersedeError) as direct:
        apply_supersedes(rows, store)
    with pytest.raises(SupersedeError) as comp:
        compare(_spec(store, folds))
    st = RunStore(store)
    st.sync("A")
    with pytest.raises(SupersedeError) as panel:
        PC.aggregate_selection(st, [("A", "default")])
    assert str(comp.value) == str(board.value) == str(direct.value) == str(panel.value)
    with pytest.raises(SupersedeError):
        pair_runs(_spec(store, folds))


def test_the_record_holds_a_rerun_to_the_comparators_whole_fingerprint():
    """Every field the comparator pairs on is a field the record checks (QA of NT-441, point 2), the judged block's
    bounds in the comparator's order, so a field added to one is not missed by the other."""
    import neural_trade.experiments.leaderboard as L

    assert set(C.FINGERPRINT_FIELDS) <= set(L._SUPERSEDE_IDENTITY)
    bounds = (1, 2, "2020-01-01T00:00:00", "2020-01-02T00:00:00")
    assert C._block_fingerprint({"_blocks": {"test": dict(zip(L._JUDGED_BLOCK_FIELDS, bounds))}}) == bounds


def test_a_chain_of_records_is_refused_by_one_sentence_whatever_their_order(tmp_path):
    """QA of NT-441, point 3: X -> Y and Y -> Z in one file are refused in either order, by the same sentence, which
    names both links and the one record that says the same; that record is applied and names X and Z."""
    store, folds, old, new = _with_a_suspect_cell(tmp_path)
    third, link = _rerun_of_the_rerun(store, new)
    first = {"old_run_id": old.name, "new_run_dir": f"runs/rerun/scenarios/A/{new.name}", "reason": "r",
             "decision": "D"}
    said = []
    for records in ([first, link], [link, first]):
        _supersede(store, records)
        with pytest.raises(SupersedeError) as err:
            compare(_spec(store, folds))
        said.append(str(err.value))
    assert said[0] == said[1]
    assert f"{old.name} is replaced by {new.name}" in said[0]
    assert f"write one record from {old.name} to runs/rerun2/scenarios/A/{third.name}" in said[0]
    _supersede(store, [{**first, "new_run_dir": link["new_run_dir"]}])          # the one record that says the same
    result = compare(_spec(store, folds))
    (s,) = result.superseded
    assert (s["old_run_id"], s["new_run_id"]) == (old.name, third.name)
    (p,) = [p for p in result.pairs if p.fold == -1]
    assert p.a_run_id == third.name and p.a_value == pytest.approx(0.57)


def test_the_cli_refuses_a_record_that_cannot_be_applied_with_exit_2_and_prints_no_result(tmp_path, capsys):
    store, folds, old, new = _with_a_suspect_cell(tmp_path)
    _broken("missing", store, old, new)
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(_spec(store, folds).to_dict()), encoding="utf-8")
    from neural_trade.cli import main

    rc = main(["compare", str(spec_path), "--out", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == "" and not (tmp_path / "out").exists()
    assert "compare refused" in captured.err and "is missing" in captured.err


def test_a_record_of_another_configuration_is_applied_but_changes_no_number(tmp_path):
    store = tmp_path / "runs"
    folds = _design(store, {AUC_KEY: [0.03, 0.05, 0.06, 0.04, 0.05]}, scenario_b="A", configuration_a="ece0",
                    configuration_b="control")
    other = _cell(store, "A", seed=0, fold=-1, scores={AUC_KEY: 0.1}, configuration="vol0", run_id="old-vol0")
    new = _cell(store / "rerun", "A", seed=0, fold=-1, scores={AUC_KEY: 0.2}, configuration="vol0",
                run_id="20260301T000000Z-new-vol0", created="20260301T000000Z")
    kw = dict(scenario_a="A", scenario_b="A", configuration_a="ece0", configuration_b="control")
    plain = compare(_spec(store, folds, name="plain", **kw))
    _supersede(store, [{"old_run_id": other.name, "new_run_dir": f"runs/rerun/scenarios/A/{new.name}",
                        "reason": "r", "decision": "D"}])
    recorded = compare(_spec(store, folds, name="plain", **kw))
    recorded.generated_utc = plain.generated_utc
    assert _without_new_keys(recorded) == _without_new_keys(plain)
    (s,) = recorded.superseded
    assert s["side"] == "neither" and s["in_pairs"] is False and s["configuration"] == "vol0"
    assert "another configuration, not compared" in recorded.to_markdown()


def test_a_field_one_side_did_not_record_is_not_compared_and_the_comparator_still_pairs_by_its_rule(tmp_path):
    """QA of NT-441, point 2: the record holds a re-run to its cell's dataset, setup and judged block where both
    recorded them; another one is refused in every reader (the kinds "another_dataset", "another_setup" and
    "another_block" above). A field one side did not record is not compared, as before; the comparator then pairs the
    re-run by its own fingerprint rule, which refuses it against B's recorded dataset and block."""
    store, folds, old, new = _with_a_suspect_cell(tmp_path)

    def unrecorded(meta):
        del meta["dataset"], meta["blocks"]["test"]["stop"]

    _edit_json(new / "meta.json", unrecorded)
    _supersede(store, [{"old_run_id": old.name, "new_run_dir": f"runs/rerun/scenarios/A/{new.name}", "reason": "r",
                        "decision": "D"}])
    rows = [read_run(d, store)[0] for d in RunStore(store).run_dirs("A")]
    applied, notes = apply_supersedes(rows, store)
    ids = {r["run_id"] for r in applied}
    assert new.name in ids and old.name not in ids and len(notes) == 1
    pairs, excluded = pair_runs(_spec(store, folds))
    assert -1 not in {p.fold for p in pairs}
    assert any(e.fold == -1 and "fingerprint mismatch on ['dataset_sha256', 'judged_block']" in e.reason
               for e in excluded)


def test_the_control_panels_comparison_uses_the_rerun_as_its_board_and_the_comparator_do(tmp_path):
    """Notebook 06's comparison view aggregates a scenario's index rows with its supersede record applied, and a
    record it cannot apply raises the board's own error there too."""
    from neural_trade.notebook import panel_compare as PC

    store, folds, old, new = _with_a_suspect_cell(tmp_path)
    st = RunStore(store)
    for name in ("A", "B"):
        st.sync(name)
    selection = [("A", "default"), ("B", "default")]
    plain, _ = PC.aggregate_selection(st, selection)
    assert dict(plain.aggs[AUC_KEY].fold_values)[-1] == pytest.approx(0.40)
    _supersede(store, [{"old_run_id": old.name, "new_run_dir": f"runs/rerun/scenarios/A/{new.name}",
                        "reason": "r", "decision": "D-999"}])
    a, b = PC.aggregate_selection(st, selection)
    assert dict(a.aggs[AUC_KEY].fold_values)[-1] == pytest.approx(0.56)
    assert a.n_cells == 5 and a.folds == tuple(sorted(folds))
    pairs = sorted(compare(_spec(store, folds)).pairs, key=lambda p: p.fold)
    assert [r["diff"] for r in PC.paired_by_fold(a, b, AUC_KEY)] == pytest.approx([p.diff for p in pairs])
    _broken("missing", store, old, new)
    with pytest.raises(SupersedeError, match="is missing"):
        PC.aggregate_selection(st, selection)


def test_the_panel_applies_a_record_to_the_whole_scenario_before_it_takes_a_configuration(tmp_path):
    """QA of NT-441, mutant M20 (the panel filters by configuration before it applies the record). Two
    configurations of one scenario are compared while a record replaces a cell of a third: the compared aggregates
    are those of before, and the third configuration's aggregate reads its re-run; a record of a compared
    configuration changes that configuration only. (Since round 2 the part-safe function makes M20 an equivalent
    mutant, as tests/test_leaderboard_records.py test_a_part_of_a_scenario_gets_the_cells_of_the_whole_board shows;
    this test pins the panel's behaviour.)"""
    from neural_trade.notebook import panel_compare as PC

    store = tmp_path / "runs"
    _design(store, {AUC_KEY: [0.03, 0.05, 0.06, 0.04, 0.05]}, scenario_b="A", configuration_a="ece0",
            configuration_b="control")
    other = _cell(store, "A", seed=0, fold=-1, scores={AUC_KEY: 0.1}, configuration="vol0", run_id="old-vol0")
    new = _cell(store / "rerun", "A", seed=0, fold=-1, scores={AUC_KEY: 0.2}, configuration="vol0",
                run_id="20260301T000000Z-new-vol0", created="20260301T000000Z")
    st = RunStore(store)
    st.sync("A")
    selection = [("A", "ece0"), ("A", "control")]
    values = lambda cs: dict(cs.aggs[AUC_KEY].fold_values)                    # noqa: E731
    plain = [values(cs) for cs in PC.aggregate_selection(st, selection)]
    _supersede(store, [{"old_run_id": other.name, "new_run_dir": f"runs/rerun/scenarios/A/{new.name}",
                        "reason": "r", "decision": "D"}])
    assert [values(cs) for cs in PC.aggregate_selection(st, selection)] == plain
    (vol0,) = PC.aggregate_selection(st, [("A", "vol0")])
    assert values(vol0) == {-1: pytest.approx(0.2)}
    (ece0_old,) = [d for d in st.run_dirs("A") if json.loads((d / "meta.json").read_text(encoding="utf-8"))[
        "engine"]["configuration"] == "ece0" and "-f-1-" in d.name]
    ece0_new = _cell(store / "rerun", "A", seed=0, fold=-1, scores={AUC_KEY: 0.9}, configuration="ece0",
                     run_id="20260302T000000Z-new-ece0", created="20260302T000000Z")
    _supersede(store, [{"old_run_id": other.name, "new_run_dir": f"runs/rerun/scenarios/A/{new.name}",
                        "reason": "r", "decision": "D"},
                       {"old_run_id": ece0_old.name, "new_run_dir": f"runs/rerun/scenarios/A/{ece0_new.name}",
                        "reason": "r", "decision": "D"}])
    ece0, control = (values(cs) for cs in PC.aggregate_selection(st, selection))
    assert ece0 == {**plain[0], -1: pytest.approx(0.9)} and control == plain[1]


def test_the_panels_verdict_view_shows_the_superseded_cells_and_what_the_folds_share_in_report_mds_words(tmp_path):
    """The stored result's superseded cells, break-even correlations and shared training bars, in report.md's own
    lines; a result stored without those fields (or with them empty) gets exactly the view of before."""
    import html
    import re

    from neural_trade.experiments.comparator import fold_dependence_markdown, superseded_markdown
    from neural_trade.notebook import panel_compare as PC

    store = tmp_path / "runs"
    folds = _design(store, {AUC_KEY: [-0.10, 0.05, 0.06, 0.04, 0.05]}, train=lambda f: _block(3000 * (5 + f), 6000))
    (old,) = [d for d in RunStore(store).run_dirs("A") if "-f-1-" in d.name]
    new = _cell(store / "rerun", "A", seed=0, fold=-1, scores={AUC_KEY: 0.56}, created="20260301T000000Z",
                run_id="20260301T000000Z-rerun-A-s0-f-1", train=_block(3000 * 4, 6000))
    _supersede(store, [{"old_run_id": old.name, "new_run_dir": f"runs/rerun/scenarios/A/{new.name}",
                        "reason": "trained during a mix-up", "decision": "D-999"}])
    spec = _spec(store, folds)
    result = compare(spec)
    doc = json.loads(json.dumps(result.to_dict(), default=str))           # as result.json stores it
    assert doc["superseded"] and doc["break_even_correlation"] and doc["folds_share"]["A"]["mean"] == pytest.approx(0.2)
    lines = superseded_markdown(doc["superseded"]) + fold_dependence_markdown(doc["break_even_correlation"],
                                                                              doc["folds_share"])
    report = result.to_markdown().splitlines()
    assert all(line in report for line in lines)                           # report.md's own lines
    page = PC.result_html(doc, spec)
    inline = re.sub(r"</?(?:b|code)>", "", page)                           # bold and code are inside a line
    text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", inline)).split())
    for line in lines:
        if not line.strip() or set(line) <= set("|-"):
            continue
        if line.startswith("|"):
            words = " ".join(c.strip() for c in line.strip().strip("|").split("|"))
        else:
            words = " ".join(line.removeprefix("- ").removeprefix("## ").replace("**", "").replace("`", "").split())
        assert words in text, words
    assert old.name in text and new.name in text and "A mean 0.200, max 0.500" in text
    plain = {k: v for k, v in doc.items() if k not in NEW_KEYS}
    before = PC.result_html(plain, spec)
    assert "Superseded" not in before and "What the folds share" not in before
    assert PC.result_html({**plain, "superseded": [], "break_even_correlation": [], "folds_share": None}, spec) == before
    sup = PC._report_md_html(superseded_markdown(doc["superseded"]))
    shared = PC._report_md_html(fold_dependence_markdown(doc["break_even_correlation"], doc["folds_share"]))
    assert before.count("<br>registered") == 1
    assert page == sup + "<br>" + before.replace("<br>registered", "<br>" + shared + "<br>registered")


# ------------------------------------------------------------------------- the repository's stored comparisons
def _stored(rel):
    p = REPO / rel
    if not p.is_file():
        pytest.skip(f"{rel} is not in this checkout")
    return json.loads(p.read_text(encoding="utf-8"))


def _recompute(doc, tmp_path, monkeypatch):
    """The stored comparison recomputed from this checkout's run files, its registration sidecar copied to
    ``tmp_path`` (nothing is written into the checkout), at the stored time."""
    stored_sidecar = REPO / doc["spec"]["root"] / "compares" / doc["spec"]["name"] / "registration.json"
    sidecar = tmp_path / "registration.json"
    if stored_sidecar.is_file():
        shutil.copyfile(stored_sidecar, sidecar)
    monkeypatch.setattr(C, "_registration_path", lambda spec: sidecar)
    monkeypatch.chdir(REPO)
    spec = CompareSpec.from_dict(doc["spec"])
    spec.registered_utc_effective = doc["registration"]["effective"]
    spec.registered_utc_source = doc["registration"]["source"]
    result = compare(spec)
    result.generated_utc = doc["generated_utc"]
    return result


@pytest.mark.parametrize("rel", [
    "runs/compares/acc_recheck_h1_chan_norm/result.json", "runs/compares/acc_recheck_h1_no_skip/result.json",
    "runs/compares/acc_recheck_h2_var_context/result.json", "runs/compares/capacity_v1_gru_small/result.json",
    "runs/compares/capacity_v1_linear_indicators/result.json", "runs/compares/loss_prune_v1_ece0_vol0/result.json",
    "runs/loss_prune_v1_ece0_f39_rerun/compares/loss_prune_v1_ece0/result.json"])
def test_a_stored_comparison_recomputes_to_the_stored_result_plus_the_new_keys_only(rel, tmp_path, monkeypatch):
    """No verdict changes: every stored comparison whose cells no record touches is recomputed to its stored
    result.json, field for field and in the same order, with the three new keys after them. (loss_prune_v1_ece0
    read from ``runs`` is the one a record changes: the next test.)"""
    doc = _stored(rel)
    result = _recompute(doc, tmp_path, monkeypatch)
    assert _without_new_keys(result) == json.dumps(doc, indent=2, default=str)
    assert list(result.to_dict())[-3:] == list(NEW_KEYS)


def test_loss_prune_v1_ece0_read_from_the_scenarios_own_store_gives_d057s_numbers(tmp_path, monkeypatch):
    if not (REPO / "runs" / "scenarios" / "loss_prune_v1" / "supersede.json").is_file():
        pytest.skip("loss_prune_v1's supersede record (NT-168) is not in this checkout")
    own = _stored("runs/compares/loss_prune_v1_ece0/result.json")              # root "runs": the scenario's store
    d057 = _stored("runs/loss_prune_v1_ece0_f39_rerun/compares/loss_prune_v1_ece0/result.json")
    result = _recompute(own, tmp_path, monkeypatch).to_dict()
    for key in ("n_pairs", "n_folds", "pairs", "fold_rows", "excluded_pairs", "alpha_used", "estimate", "verdict",
                "guard_rails", "non_inferiority"):
        assert json.dumps(result[key], default=str) == json.dumps(d057[key], default=str), key
    e = result["estimate"]
    assert (round(e["estimate"], 6), round(e["ci_lo"], 6), round(e["ci_hi"], 6)) == (0.002556, -0.000997, 0.006109)
    (s,) = result["superseded"]
    assert (s["old_run_id"], s["new_run_id"], s["decision"], s["in_pairs"]) == (
        "20261001T000824Z-fb840fd-d0074ed7-ece0__f-39__s0", "20261003T093120Z-2573116-d0074ed7-ece0__f-39__s0", "D-057",
        True)


# ------------------------------------------------------------------- NT-437 (1): the break-even correlation
def test_break_even_correlation_equals_nt178s_break_even_on_known_numbers():
    nt178 = _nt178()
    assert round(break_even_correlation(0.0554, 0.0252, 0.020, 5), 2) == 0.07          # D-090's example
    assert round(break_even_correlation(0.0554, 0.0252, 0.0, 5), 2) == 0.32
    rng = np.random.default_rng(7)
    cases = [(0.0554, 0.0252, 0.020, 5), (0.0554, 0.0252, 0.0, 5), (0.1, 0.05, 0.0, 2), (0.1, 0.05, 0.05, 9),
             (0.1, 0.05, 0.06, 15), (0.3, 0.1, -0.2, 7)]
    cases += [(m, m - h, m - q * h, int(n)) for m, h, q, n in zip(rng.normal(0, 0.05, 40), rng.uniform(1e-3, 0.05, 40),
                                                                    rng.uniform(0.05, 6.0, 40), rng.integers(2, 30, 40))]
    for m, lo, e, n in cases:
        assert break_even_correlation(m, lo, e, n) == nt178.break_even(m, lo, e, n), (m, lo, e, n)
    assert math.isnan(break_even_correlation(0.01, 0.0, 0.02, 5)) and math.isnan(nt178.break_even(0.01, 0.0, 0.02, 5))


def test_the_break_even_is_where_the_widened_interval_meets_the_threshold():
    m, h, e = 0.05, 0.02, 0.01                      # q = 2
    for n in (2, 5, 9, 15):
        rho = break_even_correlation(m, m - h, e, n)
        k = math.sqrt((1 + (n - 1) * rho) / (1 - rho))
        assert m - k * h == pytest.approx(e, abs=1e-12)
    assert break_even_correlation(m, m - h, e, 2) == pytest.approx((4 - 1) / (4 + 1))
    assert break_even_correlation(m, m - h, m - h, 5) == 0.0                               # q = 1: on the threshold
    assert break_even_correlation(m, m - h, m - 0.5 * h, 5) < 0                            # q < 1: does not clear it
    assert math.isnan(break_even_correlation(m, m, e, 5))                                  # zero half-width
    assert math.isnan(break_even_correlation(m, m - h, e, 1))
    assert break_even_correlation(-m, -m + h, -e, 5) == break_even_correlation(m, m - h, e, 5)   # an upper bound


def test_the_funnel_stage3_size_verdict_breaks_even_at_007_through_compare(tmp_path):
    folds = _design(tmp_path, {AUC_KEY: list(FUNNEL_SIZE_DIFFS)})
    result = compare(_spec(tmp_path, folds, min_effect=0.020, alpha=0.025))          # its Holm level, 0.975
    assert result.verdict == "A beats B"
    est = result.estimate
    assert (round(est["estimate"], 4), round(est["ci_lo"], 4), round(est["ci_hi"], 4)) == (0.0554, 0.0252, 0.0857)
    b = _entry(result, "primary")
    assert (b["bound"], b["threshold"], b["interval"], b["alpha"]) == ("lower", 0.02, "t", 0.025)
    assert b["rho"] == _nt178().break_even(est["estimate"], est["ci_lo"], 0.020, 5)
    assert round(b["rho"], 2) == 0.07
    assert "| primary | h1/direction/auc | A beats B | 0.02 | lower |" in result.to_markdown()


def _verdict_case(tmp_path, case):
    """(result, the break-even entry) of one verdict kind."""
    g = "h1/variance/crpss"
    spread = [0.000, 0.004, -0.004, 0.002, -0.002]
    if case == "a_beats_b":
        r = compare(_spec(tmp_path, _design(tmp_path, {AUC_KEY: [0.05 + s for s in spread]})))
        return r, _entry(r, "primary")
    if case == "b_beats_a":
        r = compare(_spec(tmp_path, _design(tmp_path, {AUC_KEY: [-0.05 + s for s in spread]})))
        return r, _entry(r, "primary")
    if case == "inconclusive":
        r = compare(_spec(tmp_path, _design(tmp_path, {AUC_KEY: [0.01 + 5 * s for s in spread]})))
        return r, _entry(r, "primary")
    if case.startswith("ni_"):
        centre = {"ni_pass": 0.0, "ni_breach": -0.05, "ni_undecided": -0.01}[case]
        scale = 5 if case == "ni_undecided" else 1
        r = compare(_spec(tmp_path, _design(tmp_path, {AUC_KEY: [centre + scale * s for s in spread]}),
                          non_inferiority_margin=0.01))
        return r, _entry(r, "non_inferiority")
    if case.startswith("guard_"):
        centre = {"guard_pass": 0.0, "guard_breach": -0.05, "guard_undecided": -0.01, "guard_few": 0.0}[case]
        scale = 5 if case == "guard_undecided" else 1
        gd = [centre + scale * s for s in spread]
        if case == "guard_few":
            gd[0] = None                                            # recorded on 4 folds only
        r = compare(_spec(tmp_path, _design(tmp_path, {AUC_KEY: [0.05 + s for s in spread], g: gd}),
                          guard_rails=[{"metric": g, "max_degradation": 0.01}]))
        return r, _entry(r, "guard_rail", g)
    raise AssertionError(case)


@pytest.mark.parametrize("case, verdict, bound, threshold", [
    ("a_beats_b", "A beats B", "lower", 0.02), ("b_beats_a", "B beats A", "upper", -0.02),
    ("ni_pass", "pass", "lower", -0.01), ("ni_breach", "breach", "upper", -0.01),
    ("guard_pass", "pass", "lower", -0.01), ("guard_breach", "breach", "upper", -0.01)])
def test_a_verdict_that_holds_gets_its_break_even_on_the_bound_it_was_judged_on(tmp_path, case, verdict, bound,
                                                                                 threshold):
    result, b = _verdict_case(tmp_path, case)
    assert (b["verdict"], b["bound"], b["threshold"], b["interval"]) == (verdict, bound, threshold, "t")
    est = result.estimate if b["verdict_of"] != "guard_rail" else result.guard_rail_results[0]["estimate"]
    edge = est["ci_lo"] if bound == "lower" else est["ci_hi"]
    assert b["q"] >= 1 and 0 <= b["rho"] < 1
    assert b["rho"] == break_even_correlation(est["estimate"], edge, threshold, 5)
    k = math.sqrt((1 + 4 * b["rho"]) / (1 - b["rho"]))
    assert est["estimate"] - k * (est["estimate"] - edge) == pytest.approx(threshold, abs=1e-12)


@pytest.mark.parametrize("case, words", [
    ("inconclusive", "stays inconclusive at every correlation"), ("ni_undecided", "stays undecided"),
    ("guard_undecided", "stays undecided"), ("guard_few", "no interval")])
def test_a_verdict_that_holds_no_side_gets_no_number_and_says_why(tmp_path, case, words):
    _result, b = _verdict_case(tmp_path, case)
    assert b["rho"] is None and b["q"] is None and b["fragile"] is None and words in b["note"]


def test_the_exact_wilcoxon_interval_gets_no_number_and_its_t_fallback_gets_the_means(tmp_path):
    six = [0.05, 0.051, 0.052, 0.06, 0.049, 0.09]
    r6 = compare(_spec(tmp_path / "six", _design(tmp_path / "six", {AUC_KEY: six}), estimator="hodges_lehmann"))
    assert "note" not in r6.estimate and r6.verdict == "A beats B"
    b6 = _entry(r6, "primary")
    assert b6["interval"] == "wilcoxon" and b6["rho"] is None and "Wilcoxon" in b6["note"]
    five = six[:5]
    r5 = compare(_spec(tmp_path / "five", _design(tmp_path / "five", {AUC_KEY: five}), estimator="hodges_lehmann"))
    assert "note" in r5.estimate                                   # n = 5: the t interval around the mean
    b5 = _entry(r5, "primary")
    mean = paired_t_ci([f.mean_diff for f in r5.fold_rows])[0]
    assert b5["interval"] == "t" and b5["mean"] == mean != r5.estimate["estimate"]
    assert b5["rho"] == break_even_correlation(mean, r5.estimate["ci_lo"], 0.02, 5)


def test_a_zero_half_width_gets_no_number(tmp_path):
    result = compare(_spec(tmp_path, _design(tmp_path, {AUC_KEY: [0.05] * 5})))
    assert result.verdict == "A beats B" and result.estimate["ci_lo"] == result.estimate["ci_hi"]
    b = _entry(result, "primary")
    assert b["rho"] is None and "zero half-width" in b["note"]


def test_a_pocock_look_is_judged_at_its_own_level(tmp_path):
    folds = _design(tmp_path, {AUC_KEY: [0.05, 0.054, 0.046, 0.052, 0.048]})
    result = compare(_spec(tmp_path, folds, looks=2, look_index=1))
    b = _entry(result, "primary")
    assert b["alpha"] == pytest.approx(pocock_alpha(0.05, 2, one_sided=False)) == result.alpha_used
    assert b["rho"] == break_even_correlation(result.estimate["estimate"], result.estimate["ci_lo"], 0.02, 5)


def test_per_fold_retention_carries_the_break_even_of_its_one_sided_bound():
    diff = {f: [0.0] for f in range(-8, 0)}
    base = {f: 0.03 + 0.003 * (f % 3) for f in range(-8, 0)}
    out = per_fold_retention(diff, base, denom=1.0)
    assert out["verdict"] == "non_inferior"
    assert out["break_even_correlation"] == break_even_correlation(out["mean_r"], out["upper_bound"], 0.0, 8)
    loose = per_fold_retention({-1: [0.0], -2: [0.0]}, {-1: 0.03, -2: -0.03})
    assert loose["verdict"] == "undecided" and loose["break_even_correlation"] is None
    assert per_fold_retention({}, {})["break_even_correlation"] is None


def test_no_verdict_depends_on_the_training_blocks_or_the_break_even(tmp_path):
    """The comparator's rule still decides (D-090): the same runs with and without recorded training blocks give
    the same result apart from the new keys, though one of them is fragile."""
    diffs = {AUC_KEY: [0.0245, 0.0265, 0.0225, 0.0255, 0.0235],                  # q about 2.3: break-even 0.46
             "h1/variance/crpss": [0.0, 0.001, -0.001, 0.0005, -0.0005]}
    kw = dict(non_inferiority_margin=0.01, guard_rails=[{"metric": "h1/variance/crpss", "max_degradation": 0.005}])
    nested = _design(tmp_path / "nested", diffs, train=lambda f: _block(0, 1000 * -f))
    bare = _design(tmp_path / "bare", diffs)
    r_nested = compare(_spec(tmp_path / "nested", nested, name="x", **kw))
    r_bare = compare(_spec(tmp_path / "bare", bare, name="x", **kw))
    strip = lambda r: {k: v for k, v in r.to_dict().items()                     # noqa: E731
                       if k not in NEW_KEYS + ("spec", "spec_hash", "generated_utc")}
    assert json.dumps(strip(r_nested), default=str) == json.dumps(strip(r_bare), default=str)
    assert r_nested.verdict == "A beats B" and r_nested.non_inferiority["verdict"] == "pass"
    primary = _entry(r_nested, "primary")
    assert primary["rho"] < r_nested.share["A"]["mean"] and primary["fragile"] is True
    assert _entry(r_bare, "primary")["fragile"] is None                     # no blocks recorded: not known


@pytest.mark.parametrize("nested_side", ["A", "B"])
def test_fragile_holds_the_break_even_against_the_larger_sides_share(tmp_path, nested_side):
    """D-090 (2): the overlap a break-even is held against is the larger of A's and B's mean shares, whichever side
    trains on the nested blocks (QA of NT-441, mutant M13: the smaller one would call this verdict robust)."""
    diffs = {AUC_KEY: [0.0245, 0.0265, 0.0225, 0.0255, 0.0235]}                  # q about 2.3: break-even 0.46
    nested = lambda f: _block(0, 1000 * -f)                                      # noqa: E731
    apart = lambda f: _block(2000 * (5 + f), 1000)                               # noqa: E731
    train, train_b = (nested, apart) if nested_side == "A" else (apart, nested)
    result = compare(_spec(tmp_path, _design(tmp_path, diffs, train=train, train_b=train_b)))
    share = {s: result.share[s]["mean"] for s in ("A", "B")}
    expected = float(np.mean([math.sqrt(k / j) for k in range(1, 6) for j in range(k + 1, 6)]))
    assert share == {nested_side: pytest.approx(expected), ("B" if nested_side == "A" else "A"): 0.0}
    assert result.share["same_blocks"] is False
    primary = _entry(result, "primary")
    assert result.verdict == "A beats B" and 0.0 < primary["rho"] < expected and primary["fragile"] is True


# ----------------------------------------------------------------------- NT-437 (2): what the folds share
def _rows(blocks, seeds=(0,)):
    return {f: ([{"run_id": f"a{f}s{s}", "seed": s, "bar_minutes": 1.0, "_blocks": {"train": {
        "first_timestamp": b[0], "last_timestamp": b[1]}}} for s in seeds],
        [{"run_id": f"b{f}s{s}", "seed": s, "bar_minutes": 1.0, "_blocks": {"train": {
            "first_timestamp": b[0], "last_timestamp": b[1]}}} for s in seeds]) for f, b in blocks.items()}


def test_nested_training_blocks_share_the_square_root_of_their_size_ratio():
    out = folds_share(_rows({-k: _block(0, 1000 * k) for k in range(1, 6)}))
    ratios = [math.sqrt(k / j) for k in range(1, 6) for j in range(k + 1, 6)]
    assert out["A"]["mean"] == pytest.approx(np.mean(ratios), abs=1e-12)
    assert out["A"]["max"] == pytest.approx(math.sqrt(4 / 5), abs=1e-12)
    assert out["same_blocks"] is True and out["B"]["mean"] == out["A"]["mean"]
    (p,) = [p for p in out["pairs"] if p["folds"] == [-2, -1]]
    assert p["A"] == {"shared_bars": 1000, "bars": [2000, 1000], "share": pytest.approx(math.sqrt(0.5)),
                      "share_of_smaller": 1.0}


def test_overlapping_and_disjoint_training_blocks():
    sliding = folds_share(_rows({-(i + 1): _block(500 * i, 1000) for i in range(5)}))     # half of each block shared
    assert sliding["A"]["max"] == pytest.approx(0.5) and sliding["A"]["mean"] == pytest.approx(4 * 0.5 / 10)
    apart = folds_share(_rows({-(i + 1): _block(2000 * i, 1000) for i in range(5)}))
    assert apart["A"]["mean"] == 0.0 and apart["A"]["max"] == 0.0
    adjacent = folds_share(_rows({-1: _block(0, 1000), -2: _block(1000, 1000)}))          # next to each other
    assert adjacent["A"]["max"] == 0.0


def test_a_run_without_a_training_block_is_not_recorded_never_zero():
    rows = _rows({-(i + 1): _block(2000 * i, 1000) for i in range(5)})
    rows[-3][0][0]["_blocks"] = {}
    out = folds_share(rows)
    assert out["A"]["mean"] is None and out["A"]["max"] is None
    assert "fold -3, run a-3s0" in out["A"]["not_recorded"] and "blocks.train" in out["A"]["not_recorded"]
    assert out["B"]["mean"] == 0.0 and out["same_blocks"] is None
    assert all(p["A"] is None for p in out["pairs"])
    rows = _rows({-(i + 1): _block(2000 * i, 1000) for i in range(5)})
    rows[-2][1][0]["bar_minutes"] = None
    assert folds_share(rows)["B"]["mean"] is None and "bar size" in folds_share(rows)["B"]["not_recorded"]


def test_runs_of_one_fold_on_different_blocks_or_folds_of_different_bar_sizes_are_not_recorded():
    rows = _rows({-1: _block(0, 1000), -2: _block(5000, 1000)}, seeds=(0, 1))
    rows[-1][0][1]["_blocks"] = {"train": {"first_timestamp": _block(10, 1000)[0], "last_timestamp": _block(10, 1000)[1]}}
    assert "2 different training blocks" in folds_share(rows)["A"]["not_recorded"]
    rows = _rows({-1: _block(0, 1000), -2: _block(5000, 1000)})
    rows[-2][0][0]["bar_minutes"] = 5.0
    assert "bar sizes differ" in folds_share(rows)["A"]["not_recorded"]


def test_seeds_reused_by_the_folds():
    shared = folds_share(_rows({-(i + 1): _block(2000 * i, 1000) for i in range(5)}, seeds=(0, 1, 2)))
    assert shared["seeds_reused"] == [0, 1, 2]
    assert shared["seeds_by_fold"][0] == {"fold": -5, "seeds": [0, 1, 2]}
    own = _rows({-(i + 1): _block(2000 * i, 1000) for i in range(5)})
    for i, f in enumerate(sorted(own)):
        for side in own[f]:
            side[0]["seed"] = 10 + i                                # D-090 (3): each fold its own seed
    assert folds_share(own)["seeds_reused"] == []


def test_compare_reports_the_share_per_side_when_a_trains_on_longer_blocks(tmp_path):
    folds = _design(tmp_path, {AUC_KEY: [0.03, 0.032, 0.028, 0.031, 0.029]}, seeds=(0, 1, 2),
                    train=lambda f: _block(3000 * (5 + f), 3000), train_b=lambda f: _block(3000 * (5 + f) + 2000, 1000))
    result = compare(_spec(tmp_path, folds))
    sh = result.share
    assert sh["same_blocks"] is False
    assert sh["A"]["mean"] == 0.0 and sh["B"]["mean"] == 0.0           # adjacent, never overlapping
    assert sh["seeds_reused"] == [0, 1, 2] and [x["fold"] for x in sh["seeds_by_fold"]] == sorted(folds)
    assert [b["bars"] for b in sh["A"]["blocks"]] == [3000] * 5 and [b["bars"] for b in sh["B"]["blocks"]] == [1000] * 5
    md = result.to_markdown()
    assert "## What the folds share (D-090)" in md
    assert "A mean 0.000, max 0.000; B mean 0.000, max 0.000. Seeds on more than one judgement fold: [0, 1, 2]." in md


def test_a_refused_comparison_has_no_break_even_and_no_share(tmp_path):
    folds = _design(tmp_path, {AUC_KEY: [0.03, 0.032, 0.028]})
    result = compare(_spec(tmp_path, folds))
    assert result.verdict == "refused" and result.break_even == [] and result.share is None
    doc = result.to_dict()
    assert doc["break_even_correlation"] == [] and doc["folds_share"] is None and doc["superseded"] == []
    assert "What the folds share" not in result.to_markdown()
