"""NT-091 (3), NT-093 (2), NT-436 (1): resuming a screen and its summary.

* a resume finds the finished rows whatever the shard count was (a plain run after ``--shard i/3``, a ``--shard i/2``
  run after a plain one), and a relaunch of a finished screen appends nothing;
* a finished row is recognised by the identity recomputed from the configuration it records (its spec's base, grid
  point, slice and seed), so a row stored under an older identity rule is still found; a row of another spec record
  (other overrides) is not;
* the report counts the rows judged with notes (``MONITOR_MODE: off``: the output checks were skipped).

The trainer is a stub: nothing trains.
"""
from __future__ import annotations

import json

import pytest

from neural_trade.experiments.screen import (ScreenSpec, _finished_keys, build_trials, merge_results, parse_shard,
                                             run_screen)
from tests.test_screen import SAFE_DATA_END, _stub_trainer, spec_dict


@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("screen_resume_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


def _rows(out_dir):
    return [json.loads(line) for p in sorted(out_dir.glob("results*.jsonl"))
            for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_a_plain_run_after_three_shards_and_a_two_shard_run_find_every_finished_row(tmp_path, bars_csv):
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END, "2025-10-11T06:00:00+00:00"],
                                          seeds=[0, 1]))
    store = tmp_path / "runs"
    n_trials = len(build_trials(spec))
    for i in range(3):
        run_screen(spec, store=store, shard=parse_shard(f"{i}/3"), trainer=_stub_trainer)
    out_dir = store / "screens" / spec.name
    assert len(_rows(out_dir)) == n_trials
    plain = run_screen(spec, store=store, trainer=_stub_trainer)            # was: re-ran every trial (NT-091 (3))
    assert plain.ran == 0 and plain.skipped == n_trials
    for i in range(2):
        r = run_screen(spec, store=store, shard=parse_shard(f"{i}/2"), trainer=_stub_trainer)
        assert r.ran == 0 and r.skipped == r.n_trials
    assert len(_rows(out_dir)) == n_trials                                   # the relaunches appended nothing
    assert not (out_dir / "results.jsonl").exists()


def test_a_shard_run_after_a_plain_run_appends_nothing(tmp_path, bars_csv):
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1]))
    store = tmp_path / "runs"
    first = run_screen(spec, store=store, trainer=_stub_trainer)
    out_dir = store / "screens" / spec.name
    before = (out_dir / "results.jsonl").read_text(encoding="utf-8")
    for i in range(3):
        assert run_screen(spec, store=store, shard=parse_shard(f"{i}/3"), trainer=_stub_trainer).ran == 0
    assert (out_dir / "results.jsonl").read_text(encoding="utf-8") == before
    assert not list(out_dir.glob("results.shard-*"))
    assert len(merge_results(store=store, name=spec.name)) == first.ran


def _rewrite_keys(out_dir, key="old-rule-0000", drop_spec_hash=True):
    """Make every stored row look like one written under an older identity rule (NT-083 moved every key once)."""
    path = out_dir / "results.jsonl"
    rows = _rows(out_dir)
    for i, row in enumerate(rows):
        row["trial_key"] = f"{key}{i}"
        if drop_spec_hash:
            row.pop("spec_hash", None)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_a_row_under_an_older_identity_is_found_by_its_recorded_configuration(tmp_path, bars_csv):
    """NT-093 (2): the recorded trial_key no longer matches any trial (it was hashed under an older rule); the
    identity recomputed from the row's config diff, slice and seed with the spec's base does."""
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1]))
    store = tmp_path / "runs"
    first = run_screen(spec, store=store, trainer=_stub_trainer)
    out_dir = store / "screens" / spec.name
    _rewrite_keys(out_dir)
    assert not {t.key for t in build_trials(spec)} & {r["trial_key"] for r in _rows(out_dir)}
    assert _finished_keys(out_dir, spec) >= {t.key for t in build_trials(spec)}
    again = run_screen(spec, store=store, trainer=_stub_trainer)
    assert again.ran == 0 and again.skipped == first.ran
    assert len(_rows(out_dir)) == first.ran
    # without the recomputation (the recorded keys only) every trial would have run again
    assert not _finished_keys(out_dir) & {t.key for t in build_trials(spec)}


def test_a_row_of_another_spec_record_is_not_taken_for_this_specs_trial(tmp_path, bars_csv):
    """The recomputation uses this spec's base, so it is done only for rows whose spec record has the same base
    config and overrides: a row of a spec with other overrides (its old key no longer matching) trains again."""
    store = tmp_path / "runs"
    old = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1]))
    run_screen(old, store=store, trainer=_stub_trainer)
    out_dir = store / "screens" / old.name
    _rewrite_keys(out_dir, drop_spec_hash=False)
    changed = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1])
    changed["overrides"]["MAX_SEQUENCE_COUNT"] = 1400
    new = ScreenSpec.from_dict(changed)
    r = run_screen(new, store=store, trainer=_stub_trainer)
    assert r.ran == r.n_trials and r.skipped == 0
    # an unnamed old row (no spec_hash) is not recomputed either while the directory holds two different records
    _rewrite_keys(out_dir, key="older-", drop_spec_hash=True)
    assert not _finished_keys(out_dir, new) & {t.key for t in build_trials(new)}


def test_new_rows_name_their_spec_record(tmp_path, bars_csv):
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0]))
    store = tmp_path / "runs"
    run_screen(spec, store=store, trainer=_stub_trainer)
    out_dir = store / "screens" / spec.name
    assert {r["spec_hash"] for r in _rows(out_dir)} == {spec.spec_hash}
    assert (out_dir / f"spec-{spec.spec_hash}.json").is_file()


def test_the_report_counts_rows_judged_with_notes(tmp_path, bars_csv):
    """NT-436 (1): under MONITOR_MODE off the output checks are skipped; each row says so in ``notes``, and the
    report counts those rows (it never read ``row["notes"]`` before)."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1])
    s["overrides"]["MONITOR_MODE"] = "off"
    spec = ScreenSpec.from_dict(s)
    skipped = "MONITOR_MODE is off: no monitor, so no output checks"

    def trainer(cfg, cache, *, calibrate):
        health, auc, timings = _stub_trainer(cfg, cache, calibrate=calibrate)
        health["output_checks"] = {"skipped": skipped, "monitor_mode": str(cfg.MONITOR_MODE)}
        return health, auc, timings

    report = run_screen(spec, store=tmp_path / "runs", trainer=trainer)
    assert report.ran == report.n_trials == 4
    assert report.noted == 4 and report.passed == 4
    assert report.notes == {f"output checks skipped: {skipped}": 4}
    d = report.to_dict()
    assert d["noted"] == 4 and d["notes"] == report.notes
    line = report.summary_line()
    assert "4 of the 4 trials were judged with notes" in line and skipped in line
    # rows without notes count none
    plain = run_screen(ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0], name="plain",
                                                      rules={"finite": True, "output_checks": False})),
                       store=tmp_path / "runs", trainer=_stub_trainer)
    assert plain.noted == 0 and plain.notes == {} and "notes" not in plain.summary_line()
