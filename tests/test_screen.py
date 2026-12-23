"""Screen mode (NT-088): the spec, trial generation, sharding, resumability, data (and windowing)
caching, the pre-registered rules (with lambda-weighted term shares), non-finite handling, DATA_END
slicing / the protected-span preflight, and the timing breakdown.

Fast tests avoid real training (``_load_cached``/``_windowed_cached`` are spied on directly,
``run_trial`` is given a stub trainer); a handful of real CPU training tests (marked ``slow``) check
that known-bad configs (LR=1.0, LAMBDA_DIR=1e6, an extreme LAMBDA_POINT) fail the pre-registered
rules, or are recorded and not re-attempted, on real training.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from neural_trade.core.config import STORED_CONFIG_FILL, Config  # import neural_trade before tensorflow (CUDA DLLs on PATH)
import tensorflow as tf
from neural_trade.data.processor import DataProcessor, apply_data_end
from neural_trade.experiments.dataset import data_layout
from neural_trade.experiments.screen import (D073_DEFAULT_CHANGES, ScreenError, ScreenSpec, _load_cached,
                                             _sanitize_nonfinite, _windowed_cached, apply_rules, build_trials, merge_results,
                                             parse_shard, run_screen, run_trial, shard_of)

# The synthetic_bars fixture (tests/conftest.py) is a fixed 3,000-minute series starting
# 2025-10-11T02:30:00Z: a safe, always-in-range, always-far-from-its-own-tail DATA_END and a matching
# tiny protected span, for tests that do not care about DATA_END/protected-span semantics themselves.
# NT-088 round 2's preflight (D-020) now refuses the implicit "use the newest data" case exactly as it
# would an explicit one, since the newest data trivially sits inside the file's own protected span for
# any DATA_END_PROTECTED_DAYS >= 0 - so every screen spec here needs an explicit, safely-old DATA_END.
# NT-091: on a file shorter than 64 days the protected part is at least the test block of the default layout's latest
# fold (data.processor.protected_start); on this fixture that block's first bar is 2025-10-12T19:05:00Z.
SAFE_DATA_END = "2025-10-12T19:00:00+00:00"      # 5 minutes before the default layout's test block
SAFE_PROTECTED_DAYS = 0.001                       # ~86 seconds; the test block protects more here


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("screen_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


def spec_dict(csv, **changes):
    s = {"schema_version": 1, "name": "tiny_screen", "description": "test",
         "overrides": {"CSV_PATH": str(csv), "MAX_SEQUENCE_COUNT": 1500, "N_FOLDS": 2,
                       "VAL_FRACTION": 0.1, "CAL_FRACTION": 0.1, "DATA_END_PROTECTED_DAYS": SAFE_PROTECTED_DAYS},
         "grid": {"axes": {"BATCH_SIZE": [32, 64]}}, "slices": [SAFE_DATA_END], "seeds": [0, 1],
         "run": {"calibrate": False, "epochs": 1}, "rules": {"finite": True}}
    s.update(changes)
    return s


def _stub_trainer(cfg, cache, *, calibrate):
    """A fast stand-in for ``_run_trial_light``: deterministic health/AUC/timings, no TensorFlow."""
    rng = np.random.default_rng(int(cfg.SEED))
    health = {"finite": True, "nonfinite_grad_steps": 0, "grad_global_norm_max": 1.0,
             "grad_global_norm_mean": 0.5, "clipped_share": 0.0, "n_logged_steps": 10,
             "train_loss_drop": float(rng.uniform(0.0, 0.2)), "final_train_loss": 1.0,
             "final_val_loss": 1.1, "loss_term_shares": {"point_loss": 0.5}, "max_term_share": 0.5,
             "epochs_run": 1}
    auc = {"h0": {"auc": 0.5, "n": 10, "n_eff": 2}}
    timings = {"load_s": 0.001, "prep_s": 0.001, "build_s": 0.001, "train_s": 0.001, "score_s": 0.001,
              "epoch_s": [0.001]}
    return health, auc, timings


# ------------------------------------------------------------------ (1) the spec
def test_spec_refuses_unknown_top_level_key(bars_csv):
    with pytest.raises(ScreenError, match="unknown key"):
        ScreenSpec.from_dict({**spec_dict(bars_csv), "bogus": 1})


def test_spec_refuses_unknown_key_in_grid_sample_run_rules(bars_csv):
    for bad in ({"grid": {"bogus": {}}}, {"sample": {"n": 1, "method": "random", "seed": 0, "space": {},
                                                     "bogus": 1}},
                {"run": {"bogus": True}}, {"rules": {"bogus": 1}}):
        with pytest.raises(ScreenError, match="unknown key"):
            ScreenSpec.from_dict({**spec_dict(bars_csv), **bad})


def test_spec_refuses_unknown_config_field_in_overrides_axes_and_sample_space(bars_csv):
    with pytest.raises(ScreenError, match="unknown Config field"):
        build_trials(ScreenSpec.from_dict({**spec_dict(bars_csv), "overrides":
                                           {**spec_dict(bars_csv)["overrides"], "NOT_A_FIELD": 1}}))
    with pytest.raises(ScreenError, match="unknown Config field"):
        build_trials(ScreenSpec.from_dict({**spec_dict(bars_csv), "grid": {"axes": {"NOT_A_FIELD": [1, 2]}}}))
    s = spec_dict(bars_csv)
    s["sample"] = {"n": 3, "method": "random", "seed": 0, "space": {"NOT_A_FIELD": {"low": 0.0, "high": 1.0}}}
    with pytest.raises(ScreenError, match="unknown Config field"):
        build_trials(ScreenSpec.from_dict(s))


def test_sample_space_needs_explicit_bounds(bars_csv):
    s = spec_dict(bars_csv)
    s["sample"] = {"n": 3, "method": "random", "seed": 0, "space": {"LR": {"low": 0.0001}}}
    with pytest.raises(ScreenError, match="low.*high"):
        ScreenSpec.from_dict(s)


# ------------------------------------------------------------------ (1b) spec-load-time bounds (P3)
def test_sample_space_log_with_nonpositive_low_is_refused_before_any_trial_runs(bars_csv):
    s = spec_dict(bars_csv)
    s["sample"] = {"n": 3, "method": "random", "seed": 0,
                   "space": {"LAMBDA_HD": {"low": 0.0, "high": 1.0, "log": True}}}
    with pytest.raises(ScreenError, match="log sampling needs low > 0"):
        build_trials(ScreenSpec.from_dict(s))


def test_sample_space_bounds_outside_the_field_range_are_refused_before_any_trial_runs(bars_csv):
    s = spec_dict(bars_csv)
    s["sample"] = {"n": 3, "method": "random", "seed": 0, "space": {"LR": {"low": 0.5, "high": 2.0}}}  # LR <= 1.0
    with pytest.raises(ScreenError, match="outside"):
        build_trials(ScreenSpec.from_dict(s))
    s2 = spec_dict(bars_csv)
    s2["sample"] = {"n": 3, "method": "random", "seed": 0, "space": {"LAMBDA_HD": {"low": -1.0, "high": 1.0}}}
    with pytest.raises(ScreenError, match="outside"):
        build_trials(ScreenSpec.from_dict(s2))


# ------------------------------------------------------------------ (2) trial generation
def test_grid_x_slices_x_seeds_gives_the_expected_count_with_unique_keys(bars_csv):
    s = spec_dict(bars_csv, slices=["2025-10-11T06:00:00+00:00", "2025-10-12T00:00:00+00:00"])
    trials = build_trials(ScreenSpec.from_dict(s))
    assert len(trials) == 2 * 2 * 2   # 2 BATCH_SIZE values x 2 slices x 2 seeds
    assert len({t.key for t in trials}) == len(trials)
    assert {t.config.BATCH_SIZE for t in trials} == {32, 64}
    assert {t.config.SEED for t in trials} == {0, 1}
    assert {t.config.DATA_END for t in trials} == {"2025-10-11T06:00:00+00:00", "2025-10-12T00:00:00+00:00"}


def test_grid_and_sample_points_are_concatenated_not_crossed(bars_csv):
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["sample"] = {"n": 3, "method": "random", "seed": 0, "space": {"LR": {"low": 0.0001, "high": 0.01}}}
    trials = build_trials(ScreenSpec.from_dict(s))
    # 2 grid points (BATCH_SIZE axis) + 3 sample points, x 1 slice x 1 seed
    assert len(trials) == 2 + 3
    assert sum(t.source == "grid" for t in trials) == 2
    assert sum(t.source == "sample" for t in trials) == 3


def test_lhs_sampling_is_deterministic_and_stays_in_bounds(bars_csv):
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["sample"] = {"n": 8, "method": "lhs", "seed": 7, "space": {"LR": {"low": 1e-4, "high": 1e-2, "log": True}}}
    t1 = build_trials(ScreenSpec.from_dict(s))
    t2 = build_trials(ScreenSpec.from_dict(s))
    lr1 = sorted(t.config.LR for t in t1 if t.source == "sample")
    lr2 = sorted(t.config.LR for t in t2 if t.source == "sample")
    assert lr1 == lr2                                   # same seed -> same draw
    assert all(1e-4 <= v <= 1e-2 for v in lr1)


# ------------------------------------------------------------------ (3) sharding
def test_shard_partition_is_disjoint_and_its_union_is_every_trial(bars_csv):
    s = spec_dict(bars_csv, slices=["2025-10-11T06:00:00+00:00", "2025-10-11T12:00:00+00:00",
                                    "2025-10-12T00:00:00+00:00"], seeds=[0, 1, 2])
    trials = build_trials(ScreenSpec.from_dict(s))
    n = 3
    shards = [{t.index for t in trials if shard_of(t.index, parse_shard(f"{i}/{n}"))} for i in range(n)]
    union = set().union(*shards)
    assert union == {t.index for t in trials}
    for a in range(n):
        for b in range(a + 1, n):
            assert not (shards[a] & shards[b])


def test_parse_shard_rejects_bad_syntax():
    with pytest.raises(ScreenError):
        parse_shard("not-a-shard")
    with pytest.raises(ScreenError):
        parse_shard("3/2")   # i must be < N


def test_shard_runs_write_separate_files_and_merge_reconstructs_the_union(tmp_path, bars_csv):
    """NT-088 round 2, finding 6: concurrent --shard processes must never append to the same file."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END, "2025-10-11T06:00:00+00:00"], seeds=[0, 1])
    spec = ScreenSpec.from_dict(s)
    store = tmp_path / "runs"
    all_trials = build_trials(spec)
    n = 3
    for i in range(n):
        r = run_screen(spec, store=store, shard=parse_shard(f"{i}/{n}"), trainer=_stub_trainer)
        assert r.results_path.endswith(f"results.shard-{i}-of-{n}.jsonl")
    out_dir = store / "screens" / spec.name
    shard_files = sorted(out_dir.glob("results.shard-*-of-*.jsonl"))
    assert len(shard_files) == n
    assert not (out_dir / "results.jsonl").exists()   # never the plain, shared file
    merged = merge_results(store=store, name=spec.name, n=n)
    assert {row["trial_key"] for row in merged} == {t.key for t in all_trials}


def test_run_screen_with_shard_also_checks_other_shard_files_for_the_same_trial(tmp_path, bars_csv):
    """Resuming one shard must skip a trial ANY shard already finished, not only its own file."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1])
    spec = ScreenSpec.from_dict(s)
    store = tmp_path / "runs"
    n = 2
    trials = build_trials(spec)
    out_dir = store / "screens" / spec.name
    out_dir.mkdir(parents=True)
    shard0_trial = next(t for t in trials if shard_of(t.index, (0, n)))
    fake_row = run_trial(shard0_trial, spec, {}, trainer=_stub_trainer)
    (out_dir / f"results.shard-1-of-{n}.jsonl").write_text(json.dumps(fake_row) + "\n", encoding="utf-8")
    r = run_screen(spec, store=store, shard=parse_shard(f"0/{n}"), trainer=_stub_trainer)
    assert r.skipped == 1   # found via the OTHER shard's file


def test_shard_progress_log_position_never_exceeds_the_shards_own_trial_count(tmp_path, bars_csv):
    """The previous log line showed the trial's GLOBAL index against the SHARD's local trial count
    (a "trial 25/22"-style bug, NT-088 round 2 finding 6); position must never exceed the total.

    A handler is attached directly to the module logger (not ``caplog``): TensorFlow/absl resets the
    root logger's handlers on import, which silently empties ``caplog.records`` for any logger that
    propagates to root."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1, 2, 3, 4, 5])
    spec = ScreenSpec.from_dict(s)
    store = tmp_path / "runs"
    n = 3
    records: list = []

    class _Collect(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("neural_trade.experiments.screen")
    handler = _Collect()
    logger.addHandler(handler)
    old_level = logger.level
    logger.setLevel(logging.INFO)
    try:
        run_screen(spec, store=store, shard=parse_shard(f"2/{n}"), trainer=_stub_trainer)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
    lines = [m for m in records if m.startswith(f"[screen {spec.name}] trial ")]
    assert lines
    for line in lines:
        pos_str, total_str = line.split("trial ", 1)[1].split(" ", 1)[0].split("/")
        assert 1 <= int(pos_str) <= int(total_str)


# ------------------------------------------------------------------ (4) data / windowing caching
def test_load_cached_loads_the_raw_data_once_per_data_key_per_process(monkeypatch, bars_csv):
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1, 2])
    s["grid"] = {"axes": {"LR": [1e-4, 1e-3, 1e-2], "BATCH_SIZE": [32, 64]}}   # varies fields NOT in data_key
    trials = build_trials(ScreenSpec.from_dict(s))
    assert len(trials) == 3 * 2 * 3   # 6 configurations x 1 slice x 3 seeds, one data key

    calls = {"n": 0, "raw": 0}
    original, original_raw = DataProcessor.prepare_frame, DataProcessor.load_raw

    def counting(self, *a, **kw):
        calls["n"] += 1
        return original(self, *a, **kw)

    def counting_raw(self, *a, **kw):
        calls["raw"] += 1
        return original_raw(self, *a, **kw)

    monkeypatch.setattr(DataProcessor, "prepare_frame", counting)
    monkeypatch.setattr(DataProcessor, "load_raw", counting_raw)
    cache = {}
    for t in trials:
        _load_cached(t.config, cache)
    assert calls["n"] == 1                # one data key: LR/BATCH_SIZE/SEED never change it
    assert calls["raw"] == 1              # one file read
    assert len([k for k in cache if not k.startswith("frame:")]) == 1


def test_load_cached_loads_the_raw_data_once_per_distinct_data_key(monkeypatch, bars_csv):
    s = spec_dict(bars_csv, slices=["2025-10-11T05:00:00+00:00", "2025-10-11T10:00:00+00:00"], seeds=[0])
    trials = build_trials(ScreenSpec.from_dict(s))

    calls = {"n": 0, "raw": 0}
    original, original_raw = DataProcessor.prepare_frame, DataProcessor.load_raw

    def counting(self, *a, **kw):
        calls["n"] += 1
        return original(self, *a, **kw)

    def counting_raw(self, *a, **kw):
        calls["raw"] += 1
        return original_raw(self, *a, **kw)

    monkeypatch.setattr(DataProcessor, "prepare_frame", counting)
    monkeypatch.setattr(DataProcessor, "load_raw", counting_raw)
    cache = {}
    for t in trials:
        _load_cached(t.config, cache)
    assert calls["n"] == 2                # two distinct DATA_END values -> two distinct data keys
    assert calls["raw"] == 1              # NT-091: but the file is read and preprocessed once, for both slices
    assert len([k for k in cache if not k.startswith("frame:")]) == 2


def test_windowed_cached_builds_windows_exactly_once_per_data_key_per_process(monkeypatch, bars_csv):
    """NT-088 round 2, finding 1 (P1 perf): every trial used to rebuild windows over the whole sliced
    history (``make_sequences_with_extended_trends``, a per-bar loop) even when only a field OUTSIDE
    ``data_key`` (LR, BATCH_SIZE, SEED) varied. ``_windowed_cached`` must build them once per data key
    per process, like ``_load_cached`` already does for the raw load."""
    import neural_trade.data.processor as proc

    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1, 2])
    s["grid"] = {"axes": {"LR": [1e-4, 1e-3, 1e-2], "BATCH_SIZE": [32, 64]}}
    trials = build_trials(ScreenSpec.from_dict(s))
    assert len(trials) == 3 * 2 * 3

    calls = {"n": 0}
    original = proc.make_sequences_with_extended_trends

    def counting(*a, **kw):
        calls["n"] += 1
        return original(*a, **kw)

    monkeypatch.setattr(proc, "make_sequences_with_extended_trends", counting)
    cache = {}
    for t in trials:
        _windowed_cached(t.config, cache)
    assert calls["n"] == 1   # exactly one data key -> windows built exactly once


# ------------------------------------------------------------------ (5) DATA_END slicing / protected span
def test_data_end_slices_before_max_sequence_count_trims(synthetic_bars, bars_csv):
    cfg = Config(CSV_PATH=str(bars_csv), DATA_END_PROTECTED_DAYS=0.5)
    ts = synthetic_bars["datetime"]
    cutoff = ts.iloc[1500]
    cfg.override(DATA_END=str(cutoff))
    df, _ = DataProcessor(cfg).load_and_prepare_data()
    assert df["timestamp"].max() <= cutoff
    assert len(df) <= 1501


def test_data_end_within_the_protected_span_is_refused(synthetic_bars, bars_csv):
    ts = synthetic_bars["datetime"]
    last = ts.iloc[-1]
    cfg = Config(CSV_PATH=str(bars_csv), DATA_END_PROTECTED_DAYS=1.0)
    near_the_end = last - (last - ts.iloc[0]) * 0.1   # well inside the last 1 day of a ~2-day file
    cfg.override(DATA_END=str(near_the_end))
    with pytest.raises(ValueError, match="protected dev/test span"):
        DataProcessor(cfg).load_and_prepare_data()


def test_data_end_before_the_protected_span_is_allowed(synthetic_bars, bars_csv):
    ts = synthetic_bars["datetime"]
    cfg = Config(CSV_PATH=str(bars_csv), DATA_END_PROTECTED_DAYS=1.0)
    early = ts.iloc[500]   # well before the last 1 day of this ~2-day file
    cfg.override(DATA_END=str(early))
    df, _ = DataProcessor(cfg).load_and_prepare_data()
    assert len(df) >= 62


def test_apply_data_end_is_a_no_op_when_unset(synthetic_bars):
    cfg = Config()
    out = apply_data_end(synthetic_bars, cfg)
    assert out is synthetic_bars


def test_implicit_none_data_end_is_checked_against_the_protected_span(bars_csv):
    """NT-088 round 2, finding 3a: an unset DATA_END ("use the newest data") used to skip the
    protected-span check entirely in screen mode. The newest bar is trivially inside the file's own
    protected span for any DATA_END_PROTECTED_DAYS >= 0, so this must now always be refused."""
    s = spec_dict(bars_csv, slices=[None], seeds=[0])
    with pytest.raises(ScreenError, match="protected dev/test span"):
        build_trials(ScreenSpec.from_dict(s))


def test_screen_spec_cannot_lower_protected_days_against_a_file_at_least_that_long(monkeypatch, bars_csv):
    """NT-088 round 2, finding 3b: a screen spec must not lower DATA_END_PROTECTED_DAYS below the
    Config default against a file that actually spans at least that default (the real long
    2017-2025 file). Only a file SHORTER than the default (the bundled/synthetic CSV, RUNBOOK
    "Screen mode") may lower it - forcing the floor unconditionally would make it impossible to
    screen against the bundled 30-day CSV at all, which RUNBOOK and example_6h.yaml already document
    as the sanctioned exception."""
    long_ts = pd.date_range("2020-01-01", periods=200, freq="1D", tz="UTC")
    long_df = pd.DataFrame({"timestamp": long_ts})
    monkeypatch.setattr(DataProcessor, "load_raw", lambda self, *a, **k: None)
    monkeypatch.setattr(DataProcessor, "preprocess", lambda self, df: long_df)
    s = spec_dict(bars_csv, slices=["2020-02-01T00:00:00+00:00"], seeds=[0])
    s["overrides"]["DATA_END_PROTECTED_DAYS"] = 1.0   # far below the 64-day default
    with pytest.raises(ScreenError, match="DATA_END_PROTECTED_DAYS"):
        build_trials(ScreenSpec.from_dict(s))


def test_preflight_refuses_the_whole_spec_before_any_trial_trains(tmp_path, bars_csv):
    """NT-088 round 2, finding 3c: one violating slice must refuse the WHOLE spec before any trial
    trains, not only its own - not even the trials that would have been fine may run."""
    good = SAFE_DATA_END
    bad = "2025-10-13T04:28:59+00:00"   # 1 second before the fixture's last bar: inside the protected span
    s = spec_dict(bars_csv, slices=[good, bad], seeds=[0])
    spec = ScreenSpec.from_dict(s)
    store = tmp_path / "runs"
    with pytest.raises(ScreenError, match="protected dev/test span"):
        run_screen(spec, store=store, trainer=_stub_trainer)
    results_path = store / "screens" / spec.name / "results.jsonl"
    assert not results_path.exists() or results_path.read_text(encoding="utf-8").strip() == ""


def test_example_6h_spec_trains_on_360_windows_6_hours():
    """NT-088 round 2, finding 4: FOLD_INDEX -1 (with N_FOLDS: 2) gave a 1,860-window (31-hour)
    training block; the plan's reference size is 360 windows = 6 hours (FOLD_INDEX -2)."""
    spec = ScreenSpec.from_yaml("configs/screens/example_6h.yaml")
    trial = build_trials(spec)[0]
    layout = data_layout(trial.config)
    fold = layout.fold(int(trial.config.FOLD_INDEX))
    assert fold["blocks"]["train"]["n"] == 360


# ------------------------------------------------------------------ (6) rules
def test_apply_rules_pass_and_fail_with_reasons():
    healthy = {"finite": True, "nonfinite_grad_steps": 0, "clipped_share": 0.1, "train_loss_drop": 0.2,
              "max_term_share": 0.4}
    passed, reasons = apply_rules(healthy, {"finite": True, "max_nonfinite_grad_steps": 0,
                                            "max_clipped_share": 0.5, "min_train_loss_drop": 0.01,
                                            "max_term_share": 0.9})
    assert passed and not reasons

    broken = {"finite": False, "nonfinite_grad_steps": 5, "clipped_share": 0.9, "train_loss_drop": -0.1,
             "max_term_share": 0.99}
    passed, reasons = apply_rules(broken, {"finite": True, "max_nonfinite_grad_steps": 0,
                                           "max_clipped_share": 0.5, "min_train_loss_drop": 0.01,
                                           "max_term_share": 0.9})
    assert not passed
    assert len(reasons) == 5  # non-finite value, nonfinite_grad_steps, clipped_share, loss drop, term share


def test_loss_term_shares_apply_the_lambda_multiplier():
    """NT-088 round 2, finding 5b: history logs ``dir_loss`` RAW (unweighted); a huge LAMBDA_DIR must
    still show up as a large share once the multiplier is applied, or ``max_term_share`` can never see
    it dominating."""
    from neural_trade.experiments.screen import _GradNormSampler, _health_from_history

    class FakeHistory:
        def __init__(self, history):
            self.history = history

    cfg = Config(LAMBDA_DIR=1000.0, LAMBDA_DIR_OUTER=1.0)
    hist = {"loss": [10.0, 5.0], "point_loss": [1.0, 1.0], "dir_loss": [0.01, 0.004], "nll_loss": [0.0, 0.0]}
    health = _health_from_history(FakeHistory(hist), _GradNormSampler(0.0), cfg)
    # true contribution: LAMBDA_DIR_OUTER * LAMBDA_DIR * raw = 1000 * 0.004 = 4.0, of a final total of
    # 5.0 -> a 0.8 share (the previous, unweighted computation gave 0.004 / 5.0 = 0.0008).
    assert health["loss_term_shares"]["dir_loss"] == pytest.approx(4.0 / 5.0)
    assert health["max_term_share"] == pytest.approx(4.0 / 5.0)


def test_sanitize_nonfinite_replaces_nan_and_inf_with_null():
    obj = {"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": float("-inf")}, "e": 1.0}
    out, bad = _sanitize_nonfinite(obj)
    assert out == {"a": None, "b": [1.0, None], "c": {"d": None}, "e": 1.0}
    assert set(bad) == {"a", "b[1]", "c.d"}
    json.dumps(out, allow_nan=False)   # must not raise


# ------------------------------------------------------------------ (7) resumability
def test_resuming_a_screen_skips_trials_already_in_results_jsonl(tmp_path, bars_csv):
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1]))
    store = tmp_path / "runs"
    r1 = run_screen(spec, store=store, trainer=_stub_trainer)
    n = r1.n_trials
    assert r1.ran == n and r1.skipped == 0

    r2 = run_screen(spec, store=store, trainer=_stub_trainer)
    assert r2.ran == 0 and r2.skipped == n

    lines = (store / "screens" / spec.name / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == n   # no duplicate rows on the resumed run
    keys = [json.loads(line)["trial_key"] for line in lines]
    assert len(set(keys)) == n


def test_max_trials_stops_early_and_the_same_command_resumes(tmp_path, bars_csv):
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1]))
    store = tmp_path / "runs"
    r1 = run_screen(spec, store=store, max_trials=1, trainer=_stub_trainer)
    assert r1.ran == 1
    r2 = run_screen(spec, store=store, trainer=_stub_trainer)
    assert r2.skipped == 1
    assert r2.ran == r1.n_trials - 1


def test_run_trial_writes_a_pass_fail_row_with_reasons(bars_csv):
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0]))
    trial = build_trials(spec)[0]
    spec.rules.update(max_nonfinite_grad_steps=0)
    row = run_trial(trial, spec, {}, trainer=_stub_trainer)
    assert row["trial_key"] == trial.key
    assert row["passed"] is True and row["reasons"] == []
    assert set(row["timings"]) == {"load_s", "prep_s", "build_s", "train_s", "score_s", "epoch_s"}


# ------------------------------------------------------------------ (8) real CPU training
@pytest.mark.slow
def test_a_known_bad_learning_rate_fails_the_rules_on_real_cpu_training(bars_csv):
    """LR=1.0 (the top of its valid range) on real training: a known-bad config must fail the
    pre-registered rules (real training, not the fake trainer, per NT-088's acceptance criteria)."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["overrides"].update(LR=1.0, BATCH_SIZE=32)
    s["grid"] = {"axes": {}}
    # clip_skip_epochs: 0 (the default skips the first 6 updates (NT-444), which in this short trial
    # is where this LR=1.0 config's damage shows up; the whole point of this test is to prove real bad
    # training IS caught, so it turns the skip off).
    s["rules"] = {"finite": True, "max_nonfinite_grad_steps": 0, "max_clipped_share": 0.3,
                 "min_train_loss_drop": 0.0, "max_term_share": 0.9, "clip_skip_epochs": 0}
    spec = ScreenSpec.from_dict(s)
    trial = build_trials(spec)[0]
    row = run_trial(trial, spec, {})   # the real light path: no trainer override
    assert row["passed"] is False, f"a known-bad LR should fail the rules: {row['reasons']} / {row['health']}"
    assert row["reasons"]


@pytest.mark.slow
def test_a_lambda_of_1e6_fails_the_rules_on_real_cpu_training(bars_csv):
    """NT-088 round 2, finding 5a: a LAMBDA of 1e6 (LAMBDA_DIR) must also fail the pre-registered
    rules on real training, now that its weighted share can actually dominate max_term_share
    (finding 5b) - or, failing that, the training itself goes non-finite."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["overrides"].update(LAMBDA_DIR=1e6, BATCH_SIZE=32)
    s["run"] = {"calibrate": False, "epochs": 1}
    s["grid"] = {"axes": {}}
    s["rules"] = {"finite": True, "max_nonfinite_grad_steps": 0, "max_clipped_share": 1.0,
                 "min_train_loss_drop": -1.0, "max_term_share": 0.9}
    spec = ScreenSpec.from_dict(s)
    trial = build_trials(spec)[0]
    row = run_trial(trial, spec, {})
    assert row["passed"] is False, f"LAMBDA_DIR=1e6 should fail the rules: {row['reasons']} / {row['health']}"
    assert row["reasons"]


@pytest.mark.slow
def test_a_nonfinite_trial_is_recorded_failed_and_not_retried_on_resume(tmp_path, bars_csv):
    """NT-088 round 2, finding 2: an extreme LAMBDA_POINT (QA repro) drives training non-finite; the
    JSONL row must still be written (never crash ``json.dumps(allow_nan=False)``), recorded failed,
    and a resumed run must not re-attempt it."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["overrides"].update(LAMBDA_POINT=1e38, BATCH_SIZE=32)
    s["run"] = {"calibrate": False, "epochs": 2}
    s["grid"] = {"axes": {}}
    spec = ScreenSpec.from_dict(s)
    store = tmp_path / "runs"
    r1 = run_screen(spec, store=store)   # the real light path
    assert r1.ran == 1 and r1.failed == 1
    lines = (store / "screens" / spec.name / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])           # a plain json.loads: the row is valid JSON, no NaN/Infinity tokens
    assert row["passed"] is False
    assert any("non-finite" in r for r in row["reasons"])

    r2 = run_screen(spec, store=store)   # resumed: must not re-attempt the failed trial
    assert r2.ran == 0 and r2.skipped == 1


@pytest.mark.slow
def test_run_trial_reports_prep_build_epoch_timings_on_real_training(bars_csv):
    """NT-088 round 2, finding 7: prep_s (windowing/dataset construction) and epoch_s (per-epoch
    wall-clock times) are separate from build_s, for the phase-2 tracing decision."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["run"] = {"calibrate": False, "epochs": 2}
    s["grid"] = {"axes": {}}
    spec = ScreenSpec.from_dict(s)
    trial = build_trials(spec)[0]
    row = run_trial(trial, spec, {})
    t = row["timings"]
    assert set(t) == {"load_s", "prep_s", "build_s", "train_s", "score_s", "epoch_s"}
    assert isinstance(t["epoch_s"], list) and len(t["epoch_s"]) == 2
    assert all(isinstance(x, float) and x >= 0 for x in t["epoch_s"])


@pytest.mark.slow
def test_loss_term_shares_use_the_trained_models_own_lambdas_on_real_calibrated_training(bars_csv):
    """NT-088 round 3, QA finding 5 (re-check): with ``run.calibrate: true`` AND a non-default
    LAMBDA_T_PERP (100), the shares must (a) sum to about 1 and (b) NOT double-count t_perp.

    Before this fix, on the same kind of trial (QA's repro against the reference-setup CSV):
    reading ``cfg.LAMBDA_*`` instead of the model's actually-applied (post-calibration) lambdas made
    calibrated shares sum to 1.232 instead of ~1, and treating ``t_perp_loss`` as RAW (applying
    LAMBDA_T_PERP a second time on top of the ALREADY lambda_t_perp-weighted ``c.t_perp_total``)
    reported a share around 78 for a LAMBDA_T_PERP of 100 instead of its true, order-of-magnitude-
    smaller contribution. Recomputing both scenarios by hand from the captured history/model
    confirms the exact old numbers (1.2322 and 78.5654 respectively; see the repair-round report).

    NT-074 widened the tolerance from ``abs=0.2`` to ``abs=0.3``: fixing the stochastic-layer RNG
    bug (training/reset.py, NT-074) changed this SEED=0 trial's actual dropout/vacuum-noise stream
    (it was never meant to reproduce the old, buggy stream), which legitimately moves the unlogged
    dir_align_loss/coherence_penalty share at this extreme LAMBDA_T_PERP=100 stress setting. A seed
    scan after the fix (seeds 0-4, same spec) gave total_share 0.738 / 0.751 / 0.798 / 0.857 / 0.775
    (mean 0.784) - comfortably inside 0.3 of 1.0 and nowhere near the original bug's symptom values
    (~1.23 or a t_perp share around 78; t_perp_loss itself stayed small and seed-varying, 0.08-0.61,
    across the same scan), so the tolerance change accommodates real variance, not a regression.

    2026-12-23 (after NT-091 moved the data end): that spread was the sampling of the terms, not the seeds. Every loss
    term is a mean over the sampled steps (``TRAIN_METRICS_EVERY``, 10 by default) and the total is a mean over all
    steps, so at LAMBDA_T_PERP=100 one steep epoch moves the sum far from 1. The same trial, seed 0, with the same final
    loss 53.0804: the shares sum to 1.6400 with the terms sampled every 10th step and to 0.9937 with every step. So the
    test logs every step, and its tolerance is back to one that catches the old 1.232."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["overrides"].update(LAMBDA_T_PERP=100.0, BATCH_SIZE=32, TRAIN_METRICS_EVERY=1)
    s["run"] = {"calibrate": True, "epochs": 2}
    s["grid"] = {"axes": {}}
    spec = ScreenSpec.from_dict(s)
    trial = build_trials(spec)[0]
    row = run_trial(trial, spec, {})
    shares = row["health"]["loss_term_shares"]
    assert shares, f"expected non-empty loss_term_shares: {row['health']}"

    total_share = sum(shares.values())
    assert total_share == pytest.approx(1.0, abs=0.1), (
        f"loss_term_shares should sum to about 1 (the only unaccounted terms are the unlogged "
        f"dir_align_loss/coherence_penalty); got {total_share} from {shares}")

    # t_perp_loss must NOT be inflated by double-applying LAMBDA_T_PERP: its share stays a small
    # fraction of the total, nowhere near the ~78 the double-counting bug produced.
    t_perp_share = shares.get("t_perp_loss")
    if t_perp_share is not None:
        assert t_perp_share < 2.0, (
            f"t_perp_loss share {t_perp_share} looks double-counted (LAMBDA_T_PERP applied twice); "
            f"expected an order-of-magnitude-smaller share, well under 2.0")


def test_grad_norm_sampler_reports_the_joint_share_as_none_when_every_sampled_norm_is_nonfinite():
    """NT-088 round 3, fix 4: an all-non-finite trial (e.g. an extreme LAMBDA_* that drives the
    gradient norm itself to NaN on every logged step) must report the joint norm's share above the clip
    (``clipped_share`` before NT-444, ``joint_above_clip_share`` since) as ``None`` (JSON ``null``), not
    ``0.0`` -- ``0.0`` would misread as "nothing was above the clip" when in fact there was no valid
    signal at all."""
    from neural_trade.experiments.screen import _GradNormSampler

    class _FakeMean:
        def __init__(self):
            self.total = tf.Variable(0.0)
            self.count = tf.Variable(0.0)

    sampler = _GradNormSampler(clip_norm=1.0)
    sampler.model = type("M", (), {"_step_means": {"grad_global_norm": _FakeMean()}})()
    sampler.on_epoch_begin(0)
    # Three logged steps, each pushing the running total to NaN (a non-finite grad_global_norm
    # sampled every time): the per-step delta is NaN throughout.
    for i in range(1, 4):
        sampler.model._step_means["grad_global_norm"].total.assign(float("nan"))
        sampler.model._step_means["grad_global_norm"].count.assign(float(i))
        sampler.on_train_batch_end(i - 1)

    assert sampler.n_steps == 3
    assert sampler.n_valid_steps == 0
    assert sampler.joint_above_clip_share is None
    assert sampler.mean_norm is None


def test_a_resume_reads_shard_files_of_every_shard_count():
    """NT-091 (3) replaces NT-088 round 3's rule (only the same shard count was read): a trial key is the
    configuration's identity, not its place in a partition, so a resume reads every results file."""
    import shutil
    import tempfile

    from neural_trade.experiments.screen import _append_jsonl, _finished_keys, _shard_result_path

    tmp = tempfile.mkdtemp()
    try:
        out_dir = Path(tmp)
        _append_jsonl(_shard_result_path(out_dir, (0, 3)), {"trial_key": "from-n3"})
        _append_jsonl(_shard_result_path(out_dir, (0, 2)), {"trial_key": "from-n2"})
        _append_jsonl(_shard_result_path(out_dir, None), {"trial_key": "from-plain"})
        assert _finished_keys(out_dir) == {"from-n3", "from-n2", "from-plain"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_pnl_utility_term_counts_in_the_loss_term_shares_at_weight_one():
    """pnl_utility (NT-087) logs pnl_val already multiplied by LAMBDA_PNL, so it joins the shares at 1.0."""
    from neural_trade.core.config import Config
    from neural_trade.experiments.screen import LOSS_TERM_KEYS, _term_multiplier

    assert "pnl_val" in LOSS_TERM_KEYS
    assert _term_multiplier("pnl_val", Config()) == 1.0


# ------------------------------------------------------------------ (9) phase 2: reused-graph trials (NT-092)
def test_structural_key_ignores_continuous_fields_seed_data_end_and_epochs(bars_csv):
    """Two configs differing only in a CONTINUOUS_FIELDS entry, SEED, DATA_END or EPOCHS share one
    structural_key; a BATCH_SIZE (structural) difference gets a different one."""
    from neural_trade.experiments.screen import structural_key

    base_overrides = {"CSV_PATH": str(bars_csv), "MAX_SEQUENCE_COUNT": 1500, "N_FOLDS": 2,
                      "VAL_FRACTION": 0.1, "CAL_FRACTION": 0.1, "DATA_END_PROTECTED_DAYS": SAFE_PROTECTED_DAYS}
    base = Config().override(**base_overrides).copy()  # .copy() twice: normalises numeric field types
    same = base.copy(LR=0.01, LAMBDA_HD=0.5, GRAD_CLIP_NORM=5.0, ADAM_BETA1=0.8, INDICATOR_LR_MULT=2.0,
                     SEED=7, DATA_END=SAFE_DATA_END, EPOCHS=3)
    assert structural_key(base) == structural_key(same), "continuous-only + SEED/DATA_END/EPOCHS changes must not retrace"
    different = base.copy(BATCH_SIZE=64)
    assert structural_key(base) != structural_key(different), "BATCH_SIZE is structural"


def test_group_order_keeps_each_structural_groups_trials_contiguous(bars_csv):
    from neural_trade.experiments.screen import _group_order, structural_key

    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["grid"] = {"axes": {"BATCH_SIZE": [32, 64], "LR": [0.001, 0.002]}}
    spec = ScreenSpec.from_dict(s)
    trials = build_trials(spec)
    ordered = _group_order(trials)
    assert {t.index for t in ordered} == {t.index for t in trials}          # every trial, once
    keys = [structural_key(t.config) for t in ordered]
    seen = []
    for k in keys:
        if k not in seen:
            seen.append(k)
        else:
            assert k == seen[-1], f"group {k!r} is not contiguous in {keys}"


@pytest.mark.slow
def test_reuse_graph_compiles_once_per_structural_group_not_once_per_trial(bars_csv, monkeypatch, tmp_path):
    """Acceptance 1/3/4: continuous-only trials of one screen share one compiled model (one
    ``CustomTrainModel.compile`` call, real CPU training); a structural axis alongside them starts a
    second group (a second compile)."""
    from neural_trade.training.custom_model import CustomTrainModel

    calls = {"n": 0}
    orig_compile = CustomTrainModel.compile

    def counting_compile(self, *a, **kw):
        calls["n"] += 1
        return orig_compile(self, *a, **kw)

    monkeypatch.setattr(CustomTrainModel, "compile", counting_compile)

    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1])
    s["overrides"]["BATCH_SIZE"] = 32
    s["grid"] = {"axes": {"LR": [0.001, 0.002, 0.003]}}   # continuous only: one structural group
    s["run"] = {"calibrate": False, "epochs": 1}
    spec = ScreenSpec.from_dict(s)
    report = run_screen(spec, store=str(tmp_path / "continuous_only"))
    assert report.ran == 6      # 3 LR x 1 slice x 2 seeds
    assert report.failed == 0, "every trial should train and be scored"
    assert calls["n"] == 1, f"6 continuous-only trials should share one compiled graph, compiled {calls['n']} times"

    calls["n"] = 0
    s2 = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s2["grid"] = {"axes": {"BATCH_SIZE": [32, 64]}}       # structural: two groups
    s2["run"] = {"calibrate": False, "epochs": 1}
    spec2 = ScreenSpec.from_dict(s2)
    report2 = run_screen(spec2, store=str(tmp_path / "structural"))
    assert report2.ran == 2
    assert calls["n"] == 2, f"a structural (BATCH_SIZE) change must start a new group, compiled {calls['n']} times"


@pytest.mark.slow
def test_reused_first_trial_matches_a_fresh_trial_of_the_same_config_and_seed(bars_csv):
    """Acceptance 2: a reused-graph trial (here, the first trial of a fresh _TrialGroup - the case
    every later trial in the group also resets weights/optimizer/RNGs to, per training/reset.py's
    module doc) equals a standalone fresh-graph trial of the exact same config and seed. Compared on
    the final train/val loss (the scalar every other health number derives from) and the direction
    AUCs; both are exact floats from the same deterministic CPU op set, so this is bit-for-bit, not a
    tolerance."""
    from neural_trade.experiments.screen import _TrialGroup, _run_trial_light

    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[3])
    s["grid"] = {"axes": {}}
    s["overrides"]["LR"] = 0.002
    s["run"] = {"calibrate": False, "epochs": 1}
    spec = ScreenSpec.from_dict(s)
    trial = build_trials(spec)[0]

    health_fresh, auc_fresh, _ = _run_trial_light(trial.config, {}, calibrate=False)
    group = _TrialGroup(trial.config)
    health_reused, auc_reused, _ = group.run_one(trial.config, {}, calibrate=False)

    assert health_reused["final_train_loss"] == pytest.approx(health_fresh["final_train_loss"], rel=0, abs=0), (
        health_reused["final_train_loss"], health_fresh["final_train_loss"])
    assert health_reused["final_val_loss"] == pytest.approx(health_fresh["final_val_loss"], rel=0, abs=0)
    for h in auc_fresh:
        assert auc_reused[h]["auc"] == auc_fresh[h]["auc"]


@pytest.mark.slow
def test_reused_later_trial_matches_an_independent_fresh_run_with_default_dropout_and_noise(bars_csv):
    """Acceptance 2, QA repair round 1: trial 3 of a 4-trial group (LR, a LAMBDA, GRAD_CLIP_NORM and
    DATA_END all changed from trial 0; calibrate on; default dropout rate 0.1 and the
    VacuumSaturationNoise layer both ACTIVE, i.e. LAMBDA_T_PERP left at its nonzero default) matches
    an INDEPENDENT fresh run of that exact config and seed, bit-for-bit. Before the round-1 fix,
    Dropout/MultiHeadAttention's legacy stateful RNG and the noise layer's unseeded tf.random.normal
    both kept advancing across the group's earlier trials instead of resetting to trial 3's own seed,
    so this failed (QA's evidence: trial 3 val 6.5250 reused vs 6.0214 fresh, real BTC 1-minute data).
    Config.SEEDED_STOCHASTIC_LAYERS (forced True by screen.py itself, not this test) is what fixes it."""
    from neural_trade.experiments.screen import _TrialGroup, _run_trial_light

    base_overrides = {"CSV_PATH": str(bars_csv), "MAX_SEQUENCE_COUNT": 1500, "N_FOLDS": 2,
                      "VAL_FRACTION": 0.1, "CAL_FRACTION": 0.1, "DATA_END_PROTECTED_DAYS": SAFE_PROTECTED_DAYS,
                      "BATCH_SIZE": 32, "EPOCHS": 2, "DATA_END": SAFE_DATA_END}
    base = Config().override(**base_overrides)
    trial_overrides = [
        dict(SEED=0, LR=1e-3),
        dict(SEED=1, LR=2e-3, LAMBDA_HD=0.3),
        dict(SEED=2, LR=1e-3, GRAD_CLIP_NORM=0.5, ADAM_BETA1=0.8),
        dict(SEED=3, LR=5e-4, LAMBDA_DIR_OUTER=0.3, GRAD_CLIP_NORM=0.0,
            DATA_END="2025-10-12T04:19:00+00:00"),
    ]
    cfgs = [base.copy(**o) for o in trial_overrides]

    group = _TrialGroup(cfgs[0])
    for cfg in cfgs:
        health_reused, auc_reused, _ = group.run_one(cfg, {}, calibrate=True)
    # health_reused/auc_reused now hold trial 3's (the last one run) result.
    health_fresh, auc_fresh, _ = _run_trial_light(cfgs[3], {}, calibrate=True)

    assert health_reused["final_train_loss"] == pytest.approx(health_fresh["final_train_loss"], rel=0, abs=0), (
        health_reused["final_train_loss"], health_fresh["final_train_loss"])
    assert health_reused["final_val_loss"] == pytest.approx(health_fresh["final_val_loss"], rel=0, abs=0)
    for h in auc_fresh:
        assert auc_reused[h]["auc"] == auc_fresh[h]["auc"]


@pytest.mark.slow
def test_reuse_graph_median_trial_wall_after_the_first_is_well_under_the_first(bars_csv, tmp_path):
    """Acceptance 4: 8 continuous-only trials in one group, CPU: build_s is 0 for every trial but the
    first (nothing is rebuilt), and the group's later trials' median wall is well under the first
    trial's (which pays the one-off trace cost inside its first `fit()` call)."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["overrides"]["BATCH_SIZE"] = 32
    s["grid"] = {"axes": {"LR": [0.001 * i for i in range(1, 9)]}}   # 8 continuous-only trials
    s["run"] = {"calibrate": False, "epochs": 1}
    spec = ScreenSpec.from_dict(s)
    store = tmp_path / "timing"
    run_screen(spec, store=str(store))
    rows = sorted(merge_results(store=str(store), name="tiny_screen"), key=lambda r: r["trial_index"])
    assert len(rows) == 8
    wall = [r["wall_s"] for r in rows]
    train_s = [r["timings"]["train_s"] for r in rows]
    # build_s (Models.build for fresh initial weights + optimizer/lambda reset) is a real, roughly
    # constant per-trial cost in this design (~0.7s on this machine) - it is NOT the ~12s trace cost
    # the plan measured, which lives inside train_s's first `fit()` call. The trace saving shows up as
    # a much smaller train_s (and total wall) from trial 2 on, not as build_s == 0.
    median_train_rest = float(np.median(train_s[1:]))
    median_rest = float(np.median(wall[1:]))
    logging.getLogger(__name__).info(
        "NT-092 CPU timing (8-trial group, 1 epoch each): trial0 wall=%.3fs train_s=%.3fs | "
        "trials 2..8 median wall=%.3fs median train_s=%.3fs | full breakdown=%s",
        wall[0], train_s[0], median_rest, median_train_rest, rows[0]["timings"])
    assert median_train_rest < train_s[0], (
        f"trials after the first should train faster (no retrace of train_step): train_s={train_s}")
    assert median_rest < wall[0], f"trials after the first should have a lower total wall: {wall}"


def test_min_epochs_guard_refuses_an_explicit_clip_skip_epochs_at_or_above_epochs(bars_csv):
    """Acceptance 5: rules.clip_skip_epochs explicitly >= EPOCHS is refused before any trial trains."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["run"] = {"calibrate": False, "epochs": 2}
    s["rules"] = {"finite": True, "clip_skip_epochs": 2}
    with pytest.raises(ScreenError, match="clip_skip_epochs"):
        ScreenSpec.from_dict(s).base()


def test_min_epochs_guard_is_checked_per_trial_when_epochs_varies_by_axis(bars_csv):
    """QA repair round 1, P2: EPOCHS is in _STRUCTURAL_IGNORE, so a grid axis may override it per
    trial. rules.clip_skip_epochs=1 is fine against the spec-wide base EPOCHS=2, but a trial whose
    OWN EPOCHS axis value is 1 must still be refused (not silently scored on zero steps)."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["overrides"]["EPOCHS"] = 2
    s["grid"] = {"axes": {"EPOCHS": [1, 2]}}
    s["run"] = {"calibrate": False}
    s["rules"] = {"finite": True, "clip_skip_epochs": 1}
    spec = ScreenSpec.from_dict(s)
    spec.base()  # the spec-wide base (EPOCHS=2) alone must not raise
    with pytest.raises(ScreenError, match="clip_skip_epochs"):
        build_trials(spec)  # the EPOCHS=1 trial must be refused


def test_a_one_epoch_screen_without_a_skip_is_not_refused_and_skips_updates_not_epochs(bars_csv):
    """An ordinary 1-epoch smoke screen must not trip the min_epochs guard. Since NT-444 the unset skip
    is counted in updates (DEFAULT_CLIP_SKIP_UPDATES), not 1 epoch clamped to EPOCHS - 1, which made such
    a screen judge its opening updates (tests/test_screen_clip_nt444.py)."""
    from neural_trade.experiments.screen import DEFAULT_CLIP_SKIP_UPDATES

    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["run"] = {"calibrate": False, "epochs": 1}
    spec = ScreenSpec.from_dict(s)
    spec.base()  # must not raise
    assert spec.effective_clip_skip_epochs(1) == 0
    assert spec.clip_skip() == ("updates", DEFAULT_CLIP_SKIP_UPDATES)


def test_grad_norm_sampler_excludes_the_first_clip_skip_epochs_from_the_joint_telemetry():
    """An explicit clip_skip_epochs: steps logged during the skipped epoch(s) count toward n_steps
    but never toward the joint norm's share above the clip or its max/mean (NT-444 renamed the share
    and judges the groups' counters: tests/test_screen_clip_nt444.py)."""
    from neural_trade.experiments.screen import _GradNormSampler

    class _FakeMean:
        def __init__(self):
            self.total = tf.Variable(0.0)
            self.count = tf.Variable(0.0)

    sampler = _GradNormSampler(clip_norm=1.0, clip_skip_epochs=1)
    sampler.model = type("M", (), {"_step_means": {"grad_global_norm": _FakeMean()}})()
    m = sampler.model._step_means["grad_global_norm"]
    # Epoch 0 (skipped): two steps, both loudly over the clip norm. Keras resets a Mean metric at
    # every epoch boundary, so this fake resets total/count too (on_epoch_begin only resets the
    # sampler's OWN _prev_total/_prev_count, matching that reset).
    sampler.on_epoch_begin(0)
    total, count = 0.0, 0.0
    for value in (5.0, 5.0):
        total += value
        count += 1.0
        m.total.assign(total)
        m.count.assign(count)
        sampler.on_train_batch_end(int(count) - 1)
    # Epoch 1 (counted): one step, under the clip norm.
    sampler.on_epoch_begin(1)
    total, count = 0.0, 0.0
    total += 0.2
    count += 1.0
    m.total.assign(total)
    m.count.assign(count)
    sampler.on_train_batch_end(0)

    assert sampler.n_steps == 3
    assert sampler.n_valid_steps == 1
    assert sampler.n_joint_above_clip == 0
    assert sampler.joint_above_clip_share == 0.0
    assert sampler.max_norm == pytest.approx(0.2)


def test_continuous_fields_are_exactly_the_ones_this_module_documents_as_variable_backed():
    """CONTINUOUS_FIELDS matches training/lambdas.py's variable-backed lambda keys plus the
    Keras-hyper/tf.Variable fields this item added (LR, betas, GRAD_CLIP_NORM, INDICATOR_LR_MULT)."""
    from neural_trade.experiments.screen import CONTINUOUS_FIELDS
    from neural_trade.training.lambdas import CONFIG_NAME_OF_KEY

    for name in CONFIG_NAME_OF_KEY.values():
        assert name in CONTINUOUS_FIELDS, f"{name} is a tf.Variable-backed lambda but missing from CONTINUOUS_FIELDS"
    for extra in ("LR", "ADAM_BETA1", "ADAM_BETA2", "GRAD_CLIP_NORM", "INDICATOR_LR_MULT"):
        assert extra in CONTINUOUS_FIELDS
    # Known NOT continuous (documented exclusions): baked as plain Config reads outside training/, or
    # gating a Python `if` inside the traced loss.
    for excluded in ("LAMBDA_VAC", "LAMBDA_DIR_ALIGN", "LAMBDA_INTER", "LAMBDA_DIR_ALIGN_OUTER",
                     "INDICATOR_GRAD_MULT", "ABLATE_LAMBDAS"):
        assert excluded not in CONTINUOUS_FIELDS


def test_screen_mode_numbers_moved_once_when_the_seed_derivation_became_name_based():
    """NT-108 acceptance 2: a "golden screen record" of an actual trained loss cannot be pinned
    bit-for-bit here - CPU training of this model is already known to differ run-to-run at a fixed
    seed for reasons unrelated to this item (NT-074, P1: "op determinism is free but same-seed runs
    differ at epoch 0", docs/STATUS.md; observed while writing this test: a real-CPU
    ``_run_trial_light`` on this exact config gave ``final_train_loss`` 10.050235748291016 on one run
    and 10.259147644042969 on another, both BEFORE this item's fix). So the record this test pins is
    the derived SEED itself: an exact integer from sha256 + arithmetic, with no CPU thread-scheduling
    sensitivity at all.

    :func:`training.reset.reset_stateful_rngs` used to derive each stochastic layer's seed from
    ``i = enumerate(model.submodules)`` (this exact formula, at commit f7d4a41, reproduced below only
    to document the bug): ``seed * 1_000_003 + i``. NT-037 found that adding 18
    ``tf.keras.metrics.Mean`` objects to ``CustomTrainModel`` shifted a stochastic layer from
    position 10 (Keras ``lambda_t_perp`` 0.89 screen result) to position 28 (1.29) - the layer never
    moved, only its neighbours' names sorted differently in ``model.submodules``' attribute-name
    ordering.

    NT-074 found that the name-based fix (commit af1cbce) traded one process-dependence for another:
    Keras auto-names an unnamed Dropout/MultiHeadAttention from a GLOBAL per-process counter, so the
    SAME architecture built twice in the same process (screen phase 2's persistent group model versus
    an independent ``_run_trial_light`` call afterwards) gets different auto-generated names. This test
    now documents BOTH retired formulas and the current one (position among RESETTABLE generators
    only, :func:`reset_stateful_rngs`'s own traversal, NT-074): unaffected by an unrelated non-
    stochastic attribute (NT-108, reproduced below) AND unaffected by the layer's own (process-
    dependent) Keras name (NT-074, reproduced below)."""
    from neural_trade.training.reset import _identity_offset, reset_stateful_rngs

    def old_submodules_position_formula(seed: int, position: int) -> int:
        return int(seed) * 1_000_003 + position

    def old_name_formula(seed: int, name: str, slot: int) -> int:
        digest = hashlib.sha256(f"{name}#{slot}".encode("utf-8")).digest()
        return (int(seed) * 1_000_003 + int.from_bytes(digest[:8], "big")) % (2**31 - 1)

    seed = 5
    # NT-108's bug: the SAME Dropout layer, only its position in model.submodules changed (18 new
    # Mean metrics tracked earlier in the model's attribute traversal pushed it from 10 to 28).
    old_seed_before = old_submodules_position_formula(seed, position=10)
    old_seed_after = old_submodules_position_formula(seed, position=28)
    assert old_seed_before != old_seed_after, "documents NT-108's bug: an unrelated attribute changed the seed"

    # NT-074's bug: the SAME Dropout layer, built a second time in the same process, gets Keras's
    # NEXT auto-generated name ('dropout' then 'dropout_3', as measured on the real model, NT-074).
    name_seed_before = old_name_formula(seed, name="dropout", slot=0)
    name_seed_after = old_name_formula(seed, name="dropout_3", slot=0)
    assert name_seed_before != name_seed_after, "documents NT-074's bug: a later build's auto-name changed the seed"

    # The fix: position among resettable generators only (never shifted by an unrelated non-stochastic
    # attribute, since it is never a candidate) and never touches `.name` at all (so two builds of the
    # identical architecture in the same process - regardless of what Keras named their layers - agree).
    class _Gen:
        def reset_from_seed(self, s):
            self.seen = s

    class _Resettable(tf.Module):
        def __init__(self, name):
            super().__init__(name=name)
            self._generator = _Gen()

    def build(dropout_name: str, n_unrelated_before: int):
        m = tf.Module()
        for i in range(n_unrelated_before):
            setattr(m, f"unrelated_{i}", tf.Module(name=f"unrelated_{i}"))  # no generator: never a candidate
        m.dropout = _Resettable(dropout_name)
        return m

    model_fewer_unrelated = build("dropout", n_unrelated_before=0)
    model_more_unrelated = build("dropout_3", n_unrelated_before=18)  # a different auto-name too
    reset_stateful_rngs(model_fewer_unrelated, seed)
    reset_stateful_rngs(model_more_unrelated, seed)
    assert model_fewer_unrelated.dropout._generator.seen == model_more_unrelated.dropout._generator.seen, (
        "the fix: the only resettable layer keeps the same derived seed regardless of unrelated "
        "attributes or the layer's own (process-dependent) auto-generated name")

    # _identity_offset itself: same index always gives the same offset (no process-dependent input).
    assert _identity_offset(3) == _identity_offset(3)
    assert _identity_offset(3) != _identity_offset(4)


# ------------------------------------------------------------------ (10) NT-112: a failed calibration
def _fake_calib_failure(mode: str, message: str):
    def fail(custom_model, train_ds, cfg, n_train):
        return {"calib_failed": True, "calib_mode": mode,
                "calib_error": {"type": "RuntimeError", "message": message},
                # a real failure still carries the RESTORED configured lambdas (NT-111); irrelevant
                # to this test beyond proving the dict is not mistaken for an empty/ordinary one.
                "lambda_dir": float(cfg.LAMBDA_DIR)}
    return fail


@pytest.mark.slow
def test_run_trial_light_records_a_failed_calibration_as_failed(bars_csv, monkeypatch):
    """NT-112 acceptance 1, light-trial call site: ``_run_trial_light`` discarded
    ``calibrate_loss_weights``'s NT-111 return value, so a trial whose calibration failed trained and
    scored with restored, uncalibrated lambdas and no record at all. Injected directly at the call
    site (``training.lambda_calibration.calibrate_loss_weights``, imported locally inside
    ``_run_trial_light`` on every call, so patching the source module's attribute is picked up).
    Chosen fix: ``passed: False`` (excluded from rankings, same as any other failed rule) AND
    ``calib_failed``/``calib_mode``/``calib_error`` carried in the row's ``health`` (so a run can be
    told apart from an ordinary rule failure) - the engine's own ``scorer.score_result`` already
    raises on this exact condition for a normal training run (NT-111); the screen layout cannot raise
    (one trial's failure must not stop the whole screen), so it fails the row instead."""
    import neural_trade.training.lambda_calibration as lambda_calibration

    monkeypatch.setattr(lambda_calibration, "calibrate_loss_weights",
                        _fake_calib_failure("gradient", "boom in the light trial"))
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["run"] = {"calibrate": True, "epochs": 1}
    s["grid"] = {"axes": {}}
    spec = ScreenSpec.from_dict(s)
    trial = build_trials(spec)[0]

    row = run_trial(trial, spec, {})   # trainer=None: the real _run_trial_light path

    assert row["passed"] is False, f"a failed calibration must fail the row: {row['reasons']}"
    assert any("calibration failed" in r for r in row["reasons"])
    assert row["health"]["calib_failed"] is True
    assert row["health"]["calib_mode"] == "gradient"
    assert row["health"]["calib_error"]["message"] == "boom in the light trial"


@pytest.mark.slow
def test_trial_group_run_one_records_a_failed_calibration_as_failed(bars_csv, monkeypatch):
    """NT-112 acceptance 1, group-trial call site: ``_TrialGroup.run_one`` discarded
    ``calibrate_loss_weights``'s return value identically to the light path. Injected at this call
    site directly on :class:`_TrialGroup`, not through ``run_trial``'s fake-``trainer`` indirection
    (a fake trainer would bypass this code path entirely), so the failure is proven to reach
    ``health`` from the reused-graph path too, not only the fresh-model-per-trial one."""
    from neural_trade.experiments.screen import _TrialGroup
    import neural_trade.training.lambda_calibration as lambda_calibration

    monkeypatch.setattr(lambda_calibration, "calibrate_loss_weights",
                        _fake_calib_failure("value", "boom in the group trial"))
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["run"] = {"calibrate": True, "epochs": 1}
    s["grid"] = {"axes": {}}
    spec = ScreenSpec.from_dict(s)
    trial = build_trials(spec)[0]
    group = _TrialGroup(trial.config)

    health, auc, timings = group.run_one(trial.config, {}, calibrate=True)

    assert health["calib_failed"] is True
    assert health["calib_mode"] == "value"
    assert health["calib_error"]["message"] == "boom in the group trial"


@pytest.mark.slow
def test_run_screen_excludes_a_calibration_failure_from_the_passed_count_and_records_it(tmp_path, bars_csv, monkeypatch):
    """NT-112 acceptance 1, end to end through :func:`run_screen` (the reused-graph path, the one a
    real screen uses by default): the failed trial is written to the JSONL file (never silently
    dropped), counted as ``failed`` (so it is excluded from any downstream ranking that filters on
    ``passed``, e.g. ``scripts/presentation/extract.py``'s survivor count), and a resume does not
    re-attempt it."""
    import neural_trade.training.lambda_calibration as lambda_calibration

    monkeypatch.setattr(lambda_calibration, "calibrate_loss_weights",
                        _fake_calib_failure("gradient", "boom end to end"))
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["run"] = {"calibrate": True, "epochs": 1}
    s["grid"] = {"axes": {}}
    spec = ScreenSpec.from_dict(s)
    store = tmp_path / "runs"

    report = run_screen(spec, store=store)
    assert report.ran == 1 and report.passed == 0 and report.failed == 1

    lines = (store / "screens" / spec.name / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["passed"] is False
    assert row["health"]["calib_failed"] is True
    assert any("calibration failed" in r for r in row["reasons"])

    report2 = run_screen(spec, store=store)   # resumed: the failed trial is not retried
    assert report2.ran == 0 and report2.skipped == 1


def test_a_successful_calibration_never_adds_calib_failed_to_health(bars_csv):
    """NT-112 acceptance 2: :func:`_note_calib_failure` must be a strict no-op whenever calibration
    succeeds (the overwhelming default case) - a trial with a successful calibration gives the exact
    same row as before this item (see also the before/after comparison against commit d71e3b4 in the
    item's report: identical rows but for the worktree-local CSV_PATH inside trial_key)."""
    from neural_trade.experiments.screen import _note_calib_failure

    health = {"finite": True}
    _note_calib_failure(health, None)                               # calibrate: false
    assert health == {"finite": True}
    _note_calib_failure(health, {"lambda_dir": 0.83})                # an ordinary, successful result
    assert health == {"finite": True}
    assert "calib_failed" not in health and "calib_mode" not in health and "calib_error" not in health


def test_term_multiplier_uses_the_models_own_lambdas_not_cfg_when_a_model_is_given():
    """NT-112 acceptance 3: a direct unit test of :func:`_term_multiplier` itself. Since NT-074's
    stochastic-layer RNG fix changed this spec's actual dropout/vacuum-noise stream, the total_share
    sum check in test_loss_term_shares_use_the_trained_models_own_lambdas_on_real_calibrated_training
    widened to ``abs=0.3`` (until 2026-12-23, when it began to log every step) and no longer reliably caught a regression that reads
    ``cfg.LAMBDA_*`` instead of the model's own live ``lambda_*`` Variables when a model is given
    (NT-088 QA finding 5: this exact bug made calibrated shares sum to 1.232 instead of ~1). This test
    pins the behaviour directly, with no training and no tolerance: a fake ``model`` whose lambda_*
    attributes differ from ``cfg``'s must be the ones used for every live-backed key."""
    from neural_trade.core.config import Config
    from neural_trade.experiments.screen import _term_multiplier

    cfg = Config(LAMBDA_DIR_OUTER=2.0, LAMBDA_DIR=3.0, LAMBDA_NLL_OUTER=4.0, LAMBDA_VAR=5.0,
                LAMBDA_CRPS=6.0, LAMBDA_SOFT_ECE=7.0, LAMBDA_TREND_OUTER=8.0)

    class FakeModel:
        lambda_dir_outer = 20.0
        lambda_dir = 30.0
        lambda_nll_outer = 40.0
        lambda_var = 50.0
        lambda_crps = 60.0
        lambda_soft_ece = 70.0
        lambda_trend_outer = 80.0

    model = FakeModel()

    # model=None (round 1, unchanged): falls back to cfg.LAMBDA_*.
    assert _term_multiplier("dir_loss", cfg) == pytest.approx(2.0 * 3.0)
    assert _term_multiplier("nll_loss", cfg) == pytest.approx(4.0 * 5.0)
    assert _term_multiplier("crps_loss", cfg) == pytest.approx(6.0)
    assert _term_multiplier("soft_ece_loss", cfg) == pytest.approx(7.0)
    assert _term_multiplier("trend_loss", cfg) == pytest.approx(8.0)

    # a model given: ITS OWN lambda_* Variables, not cfg's (NT-088 QA finding 5).
    assert _term_multiplier("dir_loss", cfg, model) == pytest.approx(20.0 * 30.0)
    assert _term_multiplier("nll_loss", cfg, model) == pytest.approx(40.0 * 50.0)
    assert _term_multiplier("crps_loss", cfg, model) == pytest.approx(60.0)
    assert _term_multiplier("soft_ece_loss", cfg, model) == pytest.approx(70.0)
    assert _term_multiplier("trend_loss", cfg, model) == pytest.approx(80.0)


def test_the_screen_keeps_the_variance_context_on_by_default_and_a_spec_may_turn_it_off(bars_csv, tmp_path):
    """NT-331: ScreenSpec.base() keeps Config's default (context on, D-073); an explicit false (overrides or
    base_config) is honoured; the spec record and every row say which was trained."""
    spec = ScreenSpec.from_dict(spec_dict(bars_csv))
    assert spec.base().VARIANCE_CONTEXT is True
    off = ScreenSpec.from_dict({**spec_dict(bars_csv), "overrides": {**spec_dict(bars_csv)["overrides"],
                                                                     "VARIANCE_CONTEXT": False}})
    assert off.base().VARIANCE_CONTEXT is False
    base = tmp_path / "base.yaml"
    base.write_text("VARIANCE_CONTEXT: false\n", encoding="utf-8")
    assert ScreenSpec.from_dict({**spec_dict(bars_csv), "base_config": str(base)}).base().VARIANCE_CONTEXT is False
    for sp, expect in ((spec, True), (off, False)):
        store = tmp_path / f"runs_{expect}"
        run_screen(sp, store=store, trainer=_stub_trainer)
        out = store / "screens" / sp.name
        record = json.loads(next(out.glob("spec-*.json")).read_text(encoding="utf-8"))
        assert record["effective"] == {"VARIANCE_CONTEXT": expect}
        rows = [json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        assert rows and all(r["variance_context"] is expect for r in rows)


def test_the_screens_context_channels_equal_the_processors_and_the_cache_key_separates_on_from_off(bars_csv):
    """NT-331: for the same config, the screen's windows plus its cached context give the processor's
    train/val windows (bitwise: it is the processor's own function); a cache built with the context on is never
    reused with it off, nor the reverse."""
    from neural_trade.data.processor import DataProcessor
    from neural_trade.experiments.screen import _prepare_trial_data, _window_key

    ov = spec_dict(bars_csv)["overrides"]
    cfg = Config().override(**ov, DATA_END=SAFE_DATA_END, BATCH_SIZE=32)
    assert cfg.VARIANCE_CONTEXT is True
    cfg_off = cfg.copy(VARIANCE_CONTEXT=False)
    assert _window_key(cfg) != _window_key(cfg_off)
    cache = {}
    prepared = _prepare_trial_data(cfg, cache)
    assert cache["ctx:" + _window_key(cfg)] is not None
    n_ch = len(cfg.INPUT_SERIES) + 7
    assert prepared.X_train.shape[-1] == n_ch
    dp = DataProcessor(cfg)
    df, close = dp.load_and_prepare_data()
    ref = dp.prepare_datasets(df, close)
    # X_train_seq (the processor's standardised-free raw windows with the context appended) is output 0
    assert np.array_equal(ref[0], prepared.X_train)
    assert np.array_equal(dp.val_block["X"], prepared.val_block["X"])
    assert np.isfinite(prepared.val_block["X"]).all()
    # the other way round: an off cache holds no context and has the plain channel count
    prepared_off = _prepare_trial_data(cfg_off, cache)
    assert cache["ctx:" + _window_key(cfg_off)] is None
    assert prepared_off.X_train.shape[-1] == len(cfg.INPUT_SERIES)
    assert prepared.X_train.shape[-1] == n_ch    # the on entry was not touched


@pytest.mark.slow
def test_a_default_screen_trains_the_default_network_with_the_variance_context_on_real_cpu_training(bars_csv, tmp_path):
    """NT-331 criterion 2: a real tiny screen run with the defaults trains with the 7 context channels (the model's
    input has C + 7 channels), the record and the row say so, and the trial is healthy."""
    s = spec_dict(bars_csv, seeds=[0])
    s["grid"] = {"axes": {"BATCH_SIZE": [32]}}
    spec = ScreenSpec.from_dict(s)
    seen = {}
    import neural_trade.experiments.screen as screen_mod

    original = screen_mod._prepare_trial_data

    def spy(cfg, cache):
        prepared = original(cfg, cache)
        seen["channels"] = int(prepared.X_train.shape[-1])
        return prepared

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(screen_mod, "_prepare_trial_data", spy)
        run_screen(spec, store=str(tmp_path / "runs"))
    assert seen["channels"] == len(spec.base().INPUT_SERIES) + 7
    out = tmp_path / "runs" / "screens" / spec.name
    record = json.loads(next(out.glob("spec-*.json")).read_text(encoding="utf-8"))
    assert record["effective"] == {"VARIANCE_CONTEXT": True}
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows and all(r["variance_context"] is True and r["passed"] for r in rows), rows


# ------------------------------------------------------------------ NT-345: a stale record never mixes rows
def _results(out):
    return [json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _stale_screen(bars_csv, tmp_path, *, legacy: bool):
    """A screen directory as a run started before NT-331 (or before NT-323) left it: rows trained WITHOUT the
    variance context, and a record under the CURRENT default spec's hash whose ``effective`` says false (or, for a
    ``legacy`` record written before NT-323, no ``effective`` at all: Config's default was then false)."""
    spec = ScreenSpec.from_dict(spec_dict(bars_csv))
    off = ScreenSpec.from_dict({**spec_dict(bars_csv), "overrides": {**spec_dict(bars_csv)["overrides"],
                                                                     "VARIANCE_CONTEXT": False}})
    store = tmp_path / "runs"
    run_screen(off, store=store, trainer=_stub_trainer)     # rows without the context, as the old screen trained
    out = store / "screens" / spec.name
    for p in out.glob("spec-*.json"):
        p.unlink()
    record = spec.to_dict() if legacy else dict(spec.to_dict(), effective={"VARIANCE_CONTEXT": False})
    (out / f"spec-{spec.spec_hash}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return spec, off, store, out


@pytest.mark.parametrize("legacy", [False, True])
def test_resuming_a_screen_whose_record_says_another_variance_context_refuses_and_writes_nothing(
        bars_csv, tmp_path, legacy):
    """NT-345: the record says the stored trials trained without the context and today's spec.base() trains with
    it; the trial keys differ, so a resume used to re-run every trial and leave both sets in results.jsonl under
    the stale record. It must refuse with a message, before any trial runs."""
    spec, _off, store, out = _stale_screen(bars_csv, tmp_path, legacy=legacy)
    before = (out / "results.jsonl").read_text(encoding="utf-8")
    records_before = sorted(p.name for p in out.glob("spec-*.json"))
    calls = []

    def trainer(cfg, cache, *, calibrate):
        calls.append(cfg)
        return _stub_trainer(cfg, cache, calibrate=calibrate)

    with pytest.raises(ScreenError) as err:
        run_screen(spec, store=store, trainer=trainer)
    msg = str(err.value)
    assert "VARIANCE_CONTEXT" in msg and f"spec-{spec.spec_hash}.json" in msg
    # the remedy: a record with ``effective`` (since NT-323) resumes by pinning the recorded value; a record written
    # before NT-323 cannot resume at all (NT-360: no pin gives its old trial keys back), so it is never told to pin
    assert ("pin VARIANCE_CONTEXT: false in the spec's overrides" in msg) is not legacy
    assert ("predate NT-323" in msg and "cannot resume" in msg and "new screen name" in msg
            and "DIRECTION_SKIP_INIT: 'glorot'" in msg) is legacy
    assert calls == []
    assert (out / "results.jsonl").read_text(encoding="utf-8") == before
    assert sorted(p.name for p in out.glob("spec-*.json")) == records_before
    assert {r["variance_context"] for r in merge_results(store, spec.name)} == {False}


def test_a_refused_stale_screen_resumes_as_recorded_when_the_spec_pins_the_recorded_value(bars_csv, tmp_path):
    """NT-345: the remedy the message names for a record with ``effective`` (written since NT-323) works: pinning
    VARIANCE_CONTEXT: false gives the stored trials' keys back, so the resume skips every one of them and trains
    nothing. (A record written before NT-323 is never told to pin: NT-360, the stored-screen test below.)"""
    spec, off, store, out = _stale_screen(bars_csv, tmp_path, legacy=False)
    n = len(_results(out))
    r = run_screen(off, store=store, trainer=_stub_trainer)
    assert r.ran == 0 and r.skipped == n
    assert len(_results(out)) == n


_REPO = Path(__file__).resolve().parents[1]


def _stored_example_6h(tmp_path):
    """A copy of the stored screen runs/screens/example_6h (16 rows, a record written before NT-323: no
    ``effective``) in a scratch store, and its spec configs/screens/example_6h.yaml as it is today."""
    store = tmp_path / "runs"
    shutil.copytree(_REPO / "runs" / "screens" / "example_6h", store / "screens" / "example_6h")
    spec_path = _REPO / "configs" / "screens" / "example_6h.yaml"
    return store, spec_path, yaml.safe_load(spec_path.read_text(encoding="utf-8"))


def _pinned(spec_path, data, pins):
    return ScreenSpec.from_dict(dict(data, overrides=dict(data.get("overrides") or {}, **pins)),
                                source=spec_path, base_dir=spec_path.parent)


def test_a_stored_screen_from_before_nt323_is_refused_as_unresumable_and_never_told_to_pin(tmp_path):
    """NT-360: on a copy of a real stored screen (example_6h, recorded before NT-323) the refusal says the screen
    cannot resume and must run under a new name, and gives no pinning advice: config_identity hashes a field only
    when it differs from today's default, so a pin puts into the hash keys the old hashes left out, and neither
    pinning VARIANCE_CONTEXT nor all six D-073 keys gives back one stored trial key (QA of NT-345,
    stored_keys_check.log). Nothing is written and nothing trains."""
    store, spec_path, data = _stored_example_6h(tmp_path)
    out = store / "screens" / "example_6h"
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    stored_keys = {r["trial_key"] for r in merge_results(store, "example_6h")}
    assert len(stored_keys) == 16
    calls = []

    def trainer(cfg, cache, *, calibrate):
        calls.append(cfg)
        return _stub_trainer(cfg, cache, calibrate=calibrate)

    spec = ScreenSpec.from_yaml(spec_path)
    with pytest.raises(ScreenError) as err:
        run_screen(spec, store=store, trainer=trainer)
    msg = str(err.value)
    assert "spec-0ac1a9f1e70a.json" in msg and "16 rows" in msg
    assert "cannot resume" in msg and "predate NT-323" in msg and "Run it under a new screen name" in msg
    assert "To resume as recorded" not in msg and "in the spec's overrides; to train" not in msg
    assert calls == [] and {p.name: p.read_bytes() for p in out.iterdir()} == before
    # why: the advice the old message gave cannot work on this record
    for pins in ({"VARIANCE_CONTEXT": False}, {k: STORED_CONFIG_FILL[k] for k in D073_DEFAULT_CHANGES}):
        keys = {t.key for t in build_trials(_pinned(spec_path, data, pins))}
        assert len(keys) == 16 and not keys & stored_keys, pins


@pytest.mark.parametrize("pin", ["variance_context", "all_six_d073_keys"])
def test_a_stored_screen_from_before_nt323_is_refused_even_when_the_spec_pins_the_old_values(tmp_path, pin):
    """NT-360 repair round 1 (QA): a spec that pins the recorded VARIANCE_CONTEXT (or all six D-073 keys at their old
    values) made the recorded and the spec's values equal, so it passed the guard, trained all 16 trials of the
    stored example_6h again and wrote a second record beside the old one. A directory holding a record without
    ``effective`` is now refused whatever the spec pins: no trainer call, the directory byte-identical."""
    store, spec_path, data = _stored_example_6h(tmp_path)
    out = store / "screens" / "example_6h"
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    pins = ({"VARIANCE_CONTEXT": False} if pin == "variance_context"
            else {k: STORED_CONFIG_FILL[k] for k in D073_DEFAULT_CHANGES})
    spec = _pinned(spec_path, data, pins)
    calls = []

    def trainer(cfg, cache, *, calibrate):
        calls.append(cfg)
        return _stub_trainer(cfg, cache, calibrate=calibrate)

    with pytest.raises(ScreenError) as err:
        run_screen(spec, store=store, trainer=trainer)
    msg = str(err.value)
    assert "spec-0ac1a9f1e70a.json" in msg and "predate NT-323" in msg and "cannot resume" in msg
    assert "Run it under a new screen name" in msg and "To resume as recorded" not in msg
    assert calls == []
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_the_refusal_names_only_d073s_default_changes(tmp_path, monkeypatch):
    """NT-360 point 4: STORED_CONFIG_FILL also holds old values of later default changes (after NT-333,
    MONITOR_THRESHOLDS: 'v1', not a D-073 key); the refusal lists only D-073's six keys as its default changes."""
    monkeypatch.setitem(STORED_CONFIG_FILL, "MONITOR_THRESHOLDS", "v1")
    store, spec_path, _data = _stored_example_6h(tmp_path)
    with pytest.raises(ScreenError) as err:
        run_screen(ScreenSpec.from_yaml(spec_path), store=store, trainer=_stub_trainer)
    msg = str(err.value)
    assert "MONITOR_THRESHOLDS" not in msg
    assert all(f"{k}: {STORED_CONFIG_FILL[k]!r}" in msg for k in D073_DEFAULT_CHANGES)
    assert len(D073_DEFAULT_CHANGES) == 6 and set(D073_DEFAULT_CHANGES) <= set(STORED_CONFIG_FILL)


def test_a_matching_record_resumes_as_before(bars_csv, tmp_path):
    """NT-345: the check never refuses an ordinary resume (record and spec.base() agree), on or off."""
    for overrides in ({}, {"VARIANCE_CONTEXT": False}):
        spec = ScreenSpec.from_dict({**spec_dict(bars_csv), "overrides": {**spec_dict(bars_csv)["overrides"],
                                                                          **overrides}})
        store = tmp_path / f"runs{len(overrides)}"
        r1 = run_screen(spec, store=store, max_trials=1, trainer=_stub_trainer)
        r2 = run_screen(spec, store=store, trainer=_stub_trainer)
        assert r1.ran == 1 and r2.skipped == 1 and r2.ran == r1.n_trials - 1


def test_a_second_spec_under_the_same_name_with_another_variance_context_is_refused(bars_csv, tmp_path):
    """NT-345: one screen directory holds one variance-context value at the base: a different spec (another hash)
    under the same name whose base trains the other way is refused too, so its rows never join the old ones."""
    off = ScreenSpec.from_dict({**spec_dict(bars_csv), "overrides": {**spec_dict(bars_csv)["overrides"],
                                                                     "VARIANCE_CONTEXT": False}})
    store = tmp_path / "runs"
    run_screen(off, store=store, trainer=_stub_trainer)
    on = ScreenSpec.from_dict(spec_dict(bars_csv, seeds=[0, 1, 2]))    # another hash, context on
    with pytest.raises(ScreenError, match="VARIANCE_CONTEXT"):
        run_screen(on, store=store, trainer=_stub_trainer)
    assert not (store / "screens" / on.name / f"spec-{on.spec_hash}.json").exists()


def test_merge_results_reports_a_screen_whose_rows_mix_the_variance_context(bars_csv, tmp_path):
    """NT-345: a directory already mixed (by the bug, or by hand) is reported by merge_results: a warning with the
    counts of rows with and without the context; the rows themselves are returned unchanged."""
    spec, off, store, out = _stale_screen(bars_csv, tmp_path, legacy=False)
    n_off = len(_results(out))
    for p in out.glob("spec-*.json"):
        p.unlink()
    run_screen(spec, store=store, trainer=_stub_trainer)       # no record left to refuse on: the old bug's mix
    records: list = []

    class _Collect(logging.Handler):
        def emit(self, record):
            records.append((record.levelno, record.getMessage()))

    logger = logging.getLogger("neural_trade.experiments.screen")
    handler = _Collect()
    logger.addHandler(handler)
    try:
        rows = merge_results(store, spec.name)
    finally:
        logger.removeHandler(handler)
    assert sorted(r["variance_context"] for r in rows).count(False) == n_off
    warns = [m for lvl, m in records if lvl >= logging.WARNING and "variance context" in m]
    assert len(warns) == 1 and f"{n_off} without" in warns[0], records


def test_windowed_cached_docstring_names_the_window_key_not_the_old_data_key():
    """NT-345: the cache key is _window_key (data_key plus ':ctx' when the context is built), not 'win:' + data_key."""
    from neural_trade.experiments.screen import _windowed_cached

    doc = _windowed_cached.__doc__
    assert "_window_key" in doc and '"win:" + data_key' not in doc


# ------------------------------------------------------------------ NT-401: a trial the machine blocked is re-run
def _machine_blocked_then(trainer, blocked_seeds, *, real_finding=False):
    """A trainer that, on its first call for a seed in ``blocked_seeds``, raises the ``PreflightError`` the gate raises
    when the machine stopped the census twice (NT-365; with ``real_finding`` a real ``no_effect`` beside it, NT-399),
    and otherwise trains with ``trainer``."""
    from neural_trade.training.preflight import INFRA_KIND, PreflightError

    seen = []

    def run(cfg, cache, *, calibrate):
        seen.append(int(cfg.SEED))
        if int(cfg.SEED) in blocked_seeds and seen.count(int(cfg.SEED)) == 1:
            findings = [{"kind": INFRA_KIND, "field": "(census)", "level": "violation", "message": "memory, twice"}]
            if real_finding:
                findings.insert(0, {"kind": "no_effect", "field": "LR", "level": "violation", "message": "LR"})
            raise PreflightError("this is the MACHINE, not the config", record={
                "mode": "block", "ran": True, "passed": False, "findings": findings, "infrastructure_error": True,
                "census": {"status": "infrastructure_error"}})
        return trainer(cfg, cache, calibrate=calibrate)
    run.seen = seen
    return run


@pytest.mark.parametrize("real_finding", [False, True], ids=["machine", "machine_and_a_real_finding"])
def test_a_resume_reruns_a_trial_the_machine_blocked_and_its_new_row_replaces_the_old(tmp_path, bars_csv,
                                                                                       real_finding):
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1], grid={"axes": {}}))
    store = tmp_path / "runs"
    trainer = _machine_blocked_then(_stub_trainer, {1}, real_finding=real_finding)
    r1 = run_screen(spec, store=store, trainer=trainer)
    assert r1.n_trials == 2 and r1.ran == 2 and r1.failed == 1
    rows = merge_results(store, spec.name)
    blocked = [r for r in rows if r["seed"] == 1][0]
    assert blocked["passed"] is False and blocked["preflight"]["infrastructure_error"] is True
    assert blocked["health"] == {}

    r2 = run_screen(spec, store=store, trainer=trainer)          # the resume
    assert r2.skipped == 1 and r2.ran == 1 and r2.passed == 1, "only the blocked trial runs again"
    assert trainer.seen == [0, 1, 1]
    lines = (store / "screens" / spec.name / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3                                        # the blocked row stays in the file, as written
    rows = merge_results(store, spec.name)
    assert len(rows) == 2 and all(r["passed"] for r in rows)      # the re-run replaces it in the merged results
    assert "preflight" not in [r for r in rows if r["seed"] == 1][0]

    r3 = run_screen(spec, store=store, trainer=trainer)           # recorded as done now
    assert r3.ran == 0 and r3.skipped == 2 and trainer.seen == [0, 1, 1]


def test_a_trial_the_machine_blocked_again_stays_not_done_and_a_real_block_is_done(tmp_path, bars_csv):
    """A trial blocked by the machine on its re-run too keeps being re-run; one blocked on a real finding alone is a
    result and is never run again (the behaviour before NT-401)."""
    from neural_trade.training.preflight import PreflightError

    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0, 1], grid={"axes": {}}))
    store = tmp_path / "runs"
    calls = []

    def trainer(cfg, cache, *, calibrate):
        calls.append(int(cfg.SEED))
        machine = int(cfg.SEED) == 1
        raise PreflightError("blocked", record={
            "mode": "block", "passed": False, "infrastructure_error": machine,
            "findings": [{"kind": "infrastructure_error" if machine else "no_effect", "field": "LR",
                          "level": "violation", "message": "x"}]})
    run_screen(spec, store=store, trainer=trainer)
    r2 = run_screen(spec, store=store, trainer=trainer)
    assert r2.ran == 1 and r2.skipped == 1 and calls == [0, 1, 1]
    rows = merge_results(store, spec.name)
    assert len(rows) == 2 and not any(r["passed"] for r in rows)
