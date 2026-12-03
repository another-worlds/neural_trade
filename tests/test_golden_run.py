"""NT-122: ``scripts/golden_run.py verify`` must fail when a number turns NaN or an infinity changes.

``run()`` is monkeypatched, so nothing trains and TensorFlow is never imported (asserted). The
verdict is checked through the CLI exit code, the printed per-key and by-prefix lines and the
``golden_equal`` JSON line, which must all agree.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "golden_run.py"
NAN, INF = np.nan, np.inf


@pytest.fixture(scope="module")
def golden():
    spec = importlib.util.spec_from_file_location("golden_run_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _verify(golden, monkeypatch, tmp_path, capsys, recorded, new, *extra):
    rec = tmp_path / "rec.npz"
    np.savez(rec, **{k: np.asarray(v, dtype=np.float64) for k, v in recorded.items()})
    monkeypatch.setattr(golden, "run", lambda repo: {k: np.asarray(v, dtype=np.float64) for k, v in new.items()})
    tf_before = "tensorflow" in sys.modules  # another test in this worker may have imported it already
    code = golden.main(["verify", str(rec), *extra])
    out = capsys.readouterr().out
    verdict = json.loads(out.strip().splitlines()[-1])
    assert tf_before or "tensorflow" not in sys.modules  # verify with run() stubbed imports no TF
    return code, out, verdict


FAILS = {
    "nan_one_side_new": ([1.0, 2.0, 3.0], [1.0, NAN, 3.0]),
    "nan_one_side_recorded": ([1.0, NAN, 3.0], [1.0, 2.0, 3.0]),
    "whole_array_nan": ([1.0, 2.0, 3.0], [NAN, NAN, NAN]),
    "whole_array_nan_both_recorded": ([NAN, NAN], [1.0, 2.0]),
    "inf_to_finite": ([1.0, INF], [1.0, 5.0]),
    "finite_to_inf": ([1.0, 5.0], [1.0, INF]),
    "inf_sign_flip": ([1.0, INF], [1.0, -INF]),
    "inf_to_nan": ([INF], [NAN]),
    "shape_change": ([1.0, 2.0], [1.0, 2.0, 3.0]),
    "finite_change_beyond_tol": ([1.0, 2.0], [1.0, 2.1]),
}


@pytest.mark.parametrize("name", sorted(FAILS))
def test_verify_fails(golden, monkeypatch, tmp_path, capsys, name):
    a, b = FAILS[name]
    code, out, verdict = _verify(golden, monkeypatch, tmp_path, capsys, {"hist/x": a, "pred/y": [1.0]},
                                 {"hist/x": b, "pred/y": [1.0]})
    assert code == 1 and verdict["golden_equal"] is False and verdict["n_fail"] == 1
    assert "FAIL hist/x" in out and "ok   pred/y" in out
    assert "hist=0/1" in out and "pred=1/0" in out


def test_verify_fails_missing_key(golden, monkeypatch, tmp_path, capsys):
    code, out, verdict = _verify(golden, monkeypatch, tmp_path, capsys, {"a/x": [1.0], "b/y": [2.0]}, {"a/x": [1.0]})
    assert code == 1 and verdict == {"golden_equal": False, "n_fail": 0, "n_missing": 1}


PASSES = {
    "identical": ([1.0, 2.0], [1.0, 2.0]),
    "nan_same_positions": ([1.0, NAN, 3.0], [1.0, NAN, 3.0]),
    "all_nan_both": ([NAN, NAN], [NAN, NAN]),
    "inf_equal": ([INF, -INF, 1.0], [INF, -INF, 1.0]),
    "within_atol": ([1.0, 2.0], [1.0 + 5e-7, 2.0]),
    "within_rtol": ([1000.0], [1000.0 + 5e-3]),
    "empty": ([], []),
}


@pytest.mark.parametrize("name", sorted(PASSES))
def test_verify_passes(golden, monkeypatch, tmp_path, capsys, name):
    a, b = PASSES[name]
    code, out, verdict = _verify(golden, monkeypatch, tmp_path, capsys, {"hist/x": a}, {"hist/x": b})
    assert code == 0 and verdict == {"golden_equal": True, "n_fail": 0, "n_missing": 0}
    assert "ok   hist/x" in out and "hist=1/0" in out


def test_verify_passes_extra_key(golden, monkeypatch, tmp_path, capsys):
    code, out, verdict = _verify(golden, monkeypatch, tmp_path, capsys, {"a/x": [1.0]}, {"a/x": [1.0], "b/new": [9.0]})
    assert code == 0 and verdict["golden_equal"] is True and "extra=['b/new']" in out


def test_skip_prefix_ignores_nonfinite(golden, monkeypatch, tmp_path, capsys):
    code, _, verdict = _verify(golden, monkeypatch, tmp_path, capsys, {"hist/x": [1.0], "p/y": [1.0]},
                               {"hist/x": [NAN], "p/y": [1.0]}, "--skip", "hist/")
    assert code == 0 and verdict["golden_equal"] is True


def test_by_prefix_agrees_with_verdict(golden, monkeypatch, tmp_path, capsys):
    rec = {f"k{i}/a": [float(i), 1.0] for i in range(4)}
    new = {k: list(v) for k, v in rec.items()}
    new["k2/a"][1] = NAN
    code, out, verdict = _verify(golden, monkeypatch, tmp_path, capsys, rec, new)
    assert code == 1 and verdict["n_fail"] == 1
    assert "k2=0/1" in out and out.count("FAIL") == 1


def test_set_option_parses_yaml_values_and_reaches_run(golden, monkeypatch, tmp_path, capsys):
    """NT-323: ``--set KEY=VALUE`` (repeatable) reaches run() as parsed overrides; without it run() gets none."""
    assert golden.parse_sets(["A=false", "B=0.1", "C=none", "D=glorot"]) == {"A": False, "B": 0.1, "C": "none", "D": "glorot"}
    with pytest.raises(SystemExit):
        golden.parse_sets(["no_equals_sign"])
    seen = []
    monkeypatch.setattr(golden, "run", lambda repo, extra=None: seen.append(extra) or {"a": np.asarray([1.0])})
    rec = tmp_path / "rec.npz"
    np.savez(rec, a=np.asarray([1.0]))
    assert golden.main(["verify", str(rec), "--set", "X=true", "--set", "Y=2"]) == 0
    assert seen == [{"X": True, "Y": 2}]
    capsys.readouterr()


# ---------------------------------------------------------------- NT-312 (4): the wide setup
def _stub_run(golden, monkeypatch, seen, arrays=None):
    def fake(repo, extra=None, **kw):
        seen.append(kw.get("setup", "tiny"))
        return {k: np.asarray(v, dtype=np.float64) for k, v in (arrays or {"a/x": [1.0]}).items()}
    monkeypatch.setattr(golden, "run", fake)


def test_a_record_stores_its_setup_and_verify_reuses_it(golden, monkeypatch, tmp_path, capsys):
    """NT-312: ``record --setup wide`` stores the setup; ``verify`` without --setup re-runs that setup, and the
    stored setup is metadata, never compared as an array."""
    seen = []
    _stub_run(golden, monkeypatch, seen)
    rec = tmp_path / "wide.npz"
    assert golden.main(["record", str(rec), "--setup", "wide"]) == 0
    assert str(np.load(rec)[golden.META_KEY]) == "wide"
    assert golden.main(["verify", str(rec)]) == 0
    out = capsys.readouterr().out
    assert seen == ["wide", "wide"]
    assert "setup wide: compared 1 arrays" in out and golden.META_KEY not in out.split("setup wide:")[1]
    with pytest.raises(SystemExit, match="recorded with setup wide"):
        golden.main(["verify", str(rec), "--setup", "tiny"])


def test_an_old_record_without_a_setup_verifies_on_the_tiny_setup(golden, monkeypatch, tmp_path, capsys):
    """The records made before NT-312 (golden_nt117 / nt124 / nt323) carry no setup and stay on the tiny one."""
    seen = []
    _stub_run(golden, monkeypatch, seen)
    rec = tmp_path / "old.npz"
    np.savez(rec, **{"a/x": np.asarray([1.0])})
    assert golden.main(["verify", str(rec)]) == 0
    assert golden.main(["record", str(tmp_path / "new.npz")]) == 0
    assert seen == ["tiny", "tiny"] and str(np.load(tmp_path / "new.npz")[golden.META_KEY]) == "tiny"
    capsys.readouterr()


def test_the_tiny_setup_is_unchanged(golden):
    """The old records stay valid only if the tiny setup keeps its overrides and epochs."""
    assert golden.OVERRIDES == {"MAX_SEQUENCE_COUNT": 3000, "BATCH_SIZE": 64} and golden.EPOCHS == 2
    assert golden.SETUPS["tiny"] is golden.OVERRIDES


def test_the_wide_setup_is_a_timed_walk_forward_fold_with_purge_gaps_on_the_bundled_file(golden):
    """NT-312 (4): the wide setup trains on the timed layout's fold -2 (not the newest) of the bundled file, with
    the configured wall-clock blocks and the purge gap between them, on the default OHLCV input with all 14
    indicator families (D-047)."""
    from neural_trade.core.config import Config
    from neural_trade.experiments.dataset import data_layout

    repo = SCRIPT.parent.parent
    cfg = Config(**dict(golden.WIDE_OVERRIDES, CSV_PATH=str(repo / "binance_btcusdt_1min_ccxt.csv")))
    assert cfg.FOLD_LAYOUT == "timed" and cfg.FOLD_INDEX == -2
    assert list(cfg.INPUT_SERIES) == ["open", "high", "low", "close", "volume"]
    assert len(cfg.INDICATOR_FAMILIES) == 10  # plus ma / macd / rsi / bb from their own fields: 14 families
    layout = data_layout(cfg)
    assert len(layout.folds) == 3
    fold = layout.folds[cfg.FOLD_INDEX]
    b = fold["blocks"]
    want = [int(cfg.TRAIN_MINUTES), int(cfg.VAL_MINUTES), int(cfg.CAL_MINUTES), int(cfg.TEST_MINUTES)]
    assert [b[k]["n"] for k in ("train", "val", "cal", "test")] == want
    gap = cfg.LOOKBACK + max(cfg.HORIZON_STEPS)
    for a, nxt in (("train", "val"), ("val", "cal"), ("cal", "test")):
        assert pd.Timestamp(b[nxt]["first_timestamp"]) - pd.Timestamp(b[a]["last_timestamp"]) == pd.Timedelta(minutes=gap)
    newest = layout.folds[-1]["blocks"]["test"]["last_timestamp"]
    assert pd.Timestamp(b["test"]["last_timestamp"]) < pd.Timestamp(newest)
