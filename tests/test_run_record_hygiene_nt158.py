"""NT-158: run-record hygiene. The dirty flag counts the files that can change a run (not untracked run directories),
the notebooks' default run is the newest by when it was made (not by mtime), backtest.json is strict JSON (null, never
NaN), ``neural-trade train`` records ``--epochs`` and ``--no-calibrate``, and two direct runs of one config in the same
second get distinct directories. Nothing here trains or loads TensorFlow."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neural_trade.core.config import Config


def _strict(text: str):
    def refuse(token):
        raise ValueError(f"non-strict JSON token {token}")
    return json.loads(text, parse_constant=refuse)


# ------------------------------------------------------------------ (1) the dirty flag
def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
                   cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    for d in ("src", "scripts", "configs", "plugins", "runs"):
        (r / d).mkdir(parents=True)
        (r / d / "keep.txt").write_text("x", encoding="utf-8")
    _git(r, "init", "-q")
    _git(r, "add", ".")
    _git(r, "commit", "-q", "-m", "base")
    return r


def test_untracked_run_directories_do_not_make_a_run_dirty(repo):
    from neural_trade.utils.env import git_sha

    assert not git_sha(repo).endswith("-dirty")
    (repo / "runs" / "20261223T000000Z-abc").mkdir()
    (repo / "runs" / "20261223T000000Z-abc" / "meta.json").write_text("{}", encoding="utf-8")
    (repo / "notes.txt").write_text("scratch", encoding="utf-8")
    assert not git_sha(repo).endswith("-dirty")


@pytest.mark.parametrize("folder", ["src", "scripts", "configs", "plugins"])
def test_an_untracked_or_staged_source_file_makes_a_run_dirty(repo, folder):
    from neural_trade.utils.env import git_sha

    (repo / folder / "new.py").write_text("x = 1\n", encoding="utf-8")
    assert git_sha(repo).endswith("-dirty")                     # untracked
    _git(repo, "add", f"{folder}/new.py")
    assert git_sha(repo).endswith("-dirty")                     # staged


def test_a_changed_tracked_file_still_makes_a_run_dirty(repo):
    from neural_trade.utils.env import git_sha

    (repo / "runs" / "keep.txt").write_text("changed", encoding="utf-8")
    assert git_sha(repo).endswith("-dirty")
    _git(repo, "checkout", "--", "runs/keep.txt")
    _git(repo, "mv", "src/keep.txt", "src/moved.txt")              # a staged rename
    assert git_sha(repo).endswith("-dirty")


def test_the_dirty_check_is_fast_on_this_repository():
    import time

    from neural_trade.utils.env import REPO, git_sha

    git_sha(REPO)
    t0 = time.perf_counter()
    git_sha(REPO)
    assert time.perf_counter() - t0 < 2.0


# ------------------------------------------------------------------ (2) the notebooks' default run
def _run(root: Path, name: str, created=None, mtime=None) -> Path:
    d = root / name
    (d / "artifacts").mkdir(parents=True)
    (d / "artifacts" / "weights.h5").write_bytes(b"")
    if created is not None:
        (d / "meta.json").write_text(json.dumps({"run_id": name, "created_utc": created}), encoding="utf-8")
    if mtime is not None:
        os.utime(d, (mtime, mtime))
    return d


def test_pick_run_takes_the_newest_run_by_when_it_was_made_not_by_mtime(tmp_path):
    from neural_trade.notebook.runs import pick_run, servable_runs

    root = tmp_path / "runs"
    old = _run(root, "20261201T000000Z-aaa-11111111", "20261201T000000Z", mtime=2_000_000_000)   # touched later
    new = _run(root, "20261202T000000Z-bbb-22222222", "20261202T000000Z", mtime=1_000_000_000)
    stamp_only = _run(root, "20261130T000000Z-ccc-33333333", mtime=2_100_000_000)                # no meta.json
    assert pick_run(runs_dir=root) == new
    assert servable_runs(root) == [new, old, stamp_only]


# ------------------------------------------------------------------ (3) strict JSON
def test_dumps_strict_writes_null_for_every_non_finite_number():
    from neural_trade.experiments.run_context import dumps_strict

    obj = {"a": float("nan"), "b": [1.0, float("inf"), np.float32("nan"), np.float64(2.5)], "c": (np.int64(3),),
           "d": {"e": -math.inf, "f": np.array([1.0, np.nan])}, "g": "NaN", "h": True}
    got = _strict(dumps_strict(obj))
    assert got == {"a": None, "b": [1.0, None, None, 2.5], "c": [3], "d": {"e": None, "f": [1.0, None]},
                   "g": "NaN", "h": True}


def test_the_cli_backtest_json_is_strict(tmp_path, monkeypatch, capsys):
    import neural_trade.serving.predictor as predictor_mod
    from neural_trade.cli import main
    from neural_trade.serving.predictor import PredictionBatch

    n = 200
    close = np.full(n, 100_000.0)
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": np.ones(n)})
    csv = tmp_path / "bars.csv"
    df.to_csv(csv, index=False)
    hs = ("h0", "h1", "h2")
    batch = PredictionBatch(
        delta={h: np.zeros(n) for h in hs}, direction_prob={h: np.full(n, 0.5) for h in hs},
        direction_prob_calibrated={h: np.full(n, 0.5) for h in hs}, sigma={h: np.full(n, 50.0) for h in hs},
        variance_scaled={h: np.full(n, 0.25) for h in hs}, gauss_up_prob={h: np.full(n, 0.5) for h in hs},
        interval={h: (close - 100, close + 100) for h in hs}, last_close=close, horizon_steps=(10, 15, 20))

    class FakePredictor:
        config = Config()

        class bundle:
            pred_scale, pred_mean = 100.0, 0.0
            meta = {"var_scale": 1.0, "weighted_direction_quantiles": None}

        def predict_windows_frame(self, raw_df, batch_size=None):
            return batch, df, np.arange(n)

    monkeypatch.setattr(predictor_mod.Predictor, "from_artifacts", classmethod(lambda cls, d: FakePredictor()))
    out = tmp_path / "bt"
    assert main(["backtest", "--artifacts", str(tmp_path / "a"), "--csv", str(csv), "--strategy", "always_flat",
                 "--random-seeds", "0", "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)          # the printed summary keeps NaN (not a file)
    assert printed["n_trades"] == 0 and math.isnan(printed["hit_rate"]), "the test needs a NaN in the result"
    text = (out / "backtest.json").read_text(encoding="utf-8")
    doc = _strict(text)
    assert doc["summary"]["hit_rate"] is None and "NaN" not in text


# ------------------------------------------------------------------ (4) the CLI flags
class _Stop(Exception):
    pass


def test_cli_train_records_epochs_and_no_calibrate(tmp_path, monkeypatch, synthetic_bars):
    import neural_trade.registries as registries
    from neural_trade.cli import main

    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    seen = {}

    def train_and_evaluate(**kw):
        seen.update(kw)
        raise _Stop

    fake = types.ModuleType("neural_trade.training.trainer")
    fake.train_and_evaluate = train_and_evaluate
    monkeypatch.setitem(sys.modules, "neural_trade.training.trainer", fake)
    monkeypatch.setattr(registries, "load_all", lambda *a, **k: None)
    runs = tmp_path / "runs"
    with pytest.raises(_Stop):
        main(["train", "--csv", str(csv), "--epochs", "3", "--no-calibrate", "--runs-dir", str(runs),
              "--set", "MAX_SEQUENCE_COUNT=1500"])
    (run_dir,) = list(runs.iterdir())
    assert Config.from_stored_yaml(run_dir / "config.yaml").EPOCHS == 3
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["cli"] == {"command": "train", "epochs": 3, "epochs_flag": 3, "calibrate": False}
    assert seen["calibrate"] is False and seen["config"].EPOCHS == 3


# ------------------------------------------------------------------ (5) same-second run ids
def test_two_direct_runs_in_one_second_get_distinct_directories(tmp_path, monkeypatch, synthetic_bars):
    from neural_trade.experiments import run_context
    from neural_trade.experiments.run_context import RunContext

    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 23, 1, 2, 3, tzinfo=timezone.utc)

    monkeypatch.setattr(run_context, "datetime", Frozen)
    cfg = Config().override(CSV_PATH=str(csv))
    a = RunContext.create(cfg, root=tmp_path / "runs", write_env=False, name="x")
    b = RunContext.create(cfg, root=tmp_path / "runs", write_env=False, name="x")
    assert b.run_id == a.run_id + "-2" and b.run_dir.is_dir() and a.run_dir != b.run_dir
    assert json.loads((b.run_dir / "meta.json").read_text(encoding="utf-8"))["run_id"] == b.run_id
    with pytest.raises(FileExistsError):
        RunContext.create(cfg, root=tmp_path / "runs", write_env=False, name="x", on_collision="raise")
