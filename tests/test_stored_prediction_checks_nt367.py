"""NT-367: every reader of stored predictions runs NT-310's alignment and leak checks.

The readers: ``experiments.rescore`` (``StoredCell.load``, the rescore leaderboard), ``notebook.run_report``
(``load_checked_block`` / ``load_saved_blocks``, notebook 09's backtest) and notebook 09's fit-evaluation
cell (built by ``scripts/notebooks/build.py``, which calls ``run_report.load_checked_block``). Each rebuilds
the run's blocks from its stored config (``experiments.scorer.rebuilt_blocks``), ties the stored block to the
rebuilt one (the stored anchor timestamps, or the content for a file without them) and runs
``check_future_information``. The plants: the stamps one bar late, the content one bar late on a file without
stamps, and a P(up) built from the realised target. Each must be refused with the run named.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neural_trade.experiments.rescore import RescoreError, StrategyStudy, rescore, select_cells
from neural_trade.experiments.scenario import Scenario
from neural_trade.experiments.scorer import PREDICTION_FILES, ScoringError, load_block
from neural_trade.experiments.store import RunStore
from neural_trade.notebook import run_report
from tests.test_rescore import bars_csv, copy_of, write_study  # noqa: F401  (the module fixture)

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def stored(tmp_path_factory, bars_csv):  # noqa: F811
    """test_rescore's tiny scenario (folds -2 dev and -1 test x seeds 0, 1, the fake trainer) with 3000
    sequences in 3 folds and a 20% cal block (cal 584 and test 730 anchors), so both blocks are long enough
    for the future-information guard to judge h0 (n_eff 58 and 73). On test_rescore's 1500 sequences the cal
    block has about 190 anchors, where the guard is inert by design (NT-368)."""
    import yaml

    from neural_trade.experiments.runner import Runner
    from tests.test_experiment_engine import FakeTrainer, spec

    root = tmp_path_factory.mktemp("nt367_store")
    spec_path = root / "tiny.yaml"
    s = spec(bars_csv)
    s["overrides"].update(MAX_SEQUENCE_COUNT=3000, N_FOLDS=3, VAL_FRACTION=0.05, CAL_FRACTION=0.2)
    spec_path.write_text(yaml.safe_dump(s), encoding="utf-8")
    store = RunStore(root / "runs")
    report = Runner(Scenario.from_yaml(spec_path), store, trainer=FakeTrainer()).run()
    assert len(report.ran) == 4 and not report.failed
    return SimpleNamespace(root=root, spec=spec_path, store=store)


# ------------------------------------------------------------------ plants
def _arrays(path: Path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _roll(a):
    a = np.asarray(a)
    return np.concatenate([a[1:], a[-1:]], axis=0)


def _write(path: Path, arrays) -> None:
    path.unlink()
    np.savez_compressed(path, **arrays)


def plant(path: Path, how: str) -> None:
    """Rewrite one stored predictions file in place.

    * ``stamps``: the stored anchor timestamps one bar late (the content still lines up);
    * ``unstamped``: no stamps, content untouched (a file made before the stamps; must pass);
    * ``unstamped_shift``: no stamps and every row one bar late (only the content match can see it);
    * ``leak``: every P(up) and calibrated P(up) built from the realised target (AUC 1.0)."""
    a = _arrays(path)
    if how == "stamps":
        a["extra__anchor_timestamp"] = _roll(a["extra__anchor_timestamp"])
    elif how in ("unstamped", "unstamped_shift"):
        del a["extra__anchor_timestamp"]
        if how == "unstamped_shift":
            n = len(a["y"])
            for k in list(a):
                if not k.startswith("extra__") and a[k].ndim >= 1 and len(a[k]) == n:
                    a[k] = _roll(a[k])
    elif how == "leak":
        hs = [str(h) for h in a["horizons"]]
        y = np.asarray(a["y"], float)
        for i, h in enumerate(hs):
            p = 1.0 / (1.0 + np.exp(-y[:, i] / (np.std(y[:, i]) + 1e-9)))
            a[f"direction_prob__{h}"] = p
            if f"direction_prob_calibrated__{h}" in a:
                a[f"direction_prob_calibrated__{h}"] = p
    else:
        raise ValueError(how)
    _write(path, a)


def _cells(st):
    cells, _, _ = select_cells(Scenario.from_yaml(st.spec), st.store)
    return cells


def _dev_cell(st):
    return next(c for c in _cells(st) if c.role == "dev")


# ------------------------------------------------------------------ the rescore
def test_the_rescore_loads_every_stored_cell_through_the_checks(stored, tmp_path):  # noqa: F811
    """An untouched store passes the checks, and both blocks of every cell were tied to a rebuild."""
    st = copy_of(stored, tmp_path)
    for cell in _cells(st):
        signals, bars, oos = cell.load()
        assert len(bars) == len(oos) > 0


@pytest.mark.parametrize("block", ["oos", "cal"])
@pytest.mark.parametrize("how,match", [("stamps", "anchor timestamps differ"),
                                       ("unstamped_shift", "first mismatching anchor"),
                                       ("leak", "has seen the outcome")])
def test_the_rescore_refuses_a_shifted_or_leaked_stored_cell_naming_the_run(stored, tmp_path, block, how,  # noqa: F811
                                                                            match):
    st = copy_of(stored, tmp_path)
    cell = _dev_cell(st)
    plant(cell.run_dir / PREDICTION_FILES[block], how)
    with pytest.raises(RescoreError, match=match) as err:
        cell.load()
    assert cell.run_id in str(err.value)
    study = StrategyStudy.from_yaml(write_study(tmp_path))
    with pytest.raises(RescoreError, match=match) as err:                 # the leaderboard is never written
        rescore(Scenario.from_yaml(st.spec), study, st.store)
    assert cell.run_id in str(err.value)
    assert not (st.store.scenario_dir("tiny") / "rescore").exists()


def test_the_rescore_accepts_a_cell_stored_without_stamps_by_its_content(stored, tmp_path):  # noqa: F811
    st = copy_of(stored, tmp_path)
    cell = _dev_cell(st)
    before = cell.load()
    for name in PREDICTION_FILES.values():
        plant(cell.run_dir / name, "unstamped")
    after = cell.load()
    np.testing.assert_array_equal(before[2].y, after[2].y)
    np.testing.assert_array_equal(before[1].close, after[1].close)


# ------------------------------------------------------------------ the run report (notebook 09's backtest)
@pytest.mark.parametrize("block", ["oos", "cal"])
@pytest.mark.parametrize("how,match", [("stamps", "anchor timestamps differ"),
                                       ("unstamped_shift", "first mismatching anchor"),
                                       ("leak", "has seen the outcome")])
def test_the_run_report_refuses_a_shifted_or_leaked_saved_block_naming_the_run(stored, tmp_path, monkeypatch,  # noqa: F811
                                                                               block, how, match):
    from neural_trade.serving import predictor as predictor_mod

    st = copy_of(stored, tmp_path)
    run_dir = _dev_cell(st).run_dir
    fake = SimpleNamespace(config=run_report.load_config(run_dir))
    monkeypatch.setattr(predictor_mod.Predictor, "from_artifacts", classmethod(lambda cls, path: fake))
    blocks = run_report.load_saved_blocks(run_dir)                     # untouched: loads
    assert len(blocks["test"]) == len(blocks["bars"]) > 0
    plant(run_dir / PREDICTION_FILES[block], how)
    with pytest.raises(ScoringError, match=match) as err:
        run_report.load_checked_block(run_dir, block)
    assert run_dir.name in str(err.value)
    with pytest.raises(ScoringError, match=match) as err:
        run_report.load_saved_blocks(run_dir)
    assert run_dir.name in str(err.value)


def test_the_run_report_accepts_a_block_saved_without_stamps_by_its_content(stored, tmp_path):  # noqa: F811
    st = copy_of(stored, tmp_path)
    run_dir = _dev_cell(st).run_dir
    plant(run_dir / PREDICTION_FILES["oos"], "unstamped")
    frame, bars, extra = run_report.load_checked_block(run_dir, "oos")
    assert "anchor_timestamp" not in extra and len(frame) == len(bars)


# ------------------------------------------------------------------ notebook 09's fit-evaluation cell
def test_notebook_09_reads_its_saved_blocks_only_through_the_checked_reader():
    """The generated notebook 09 reads the saved prediction blocks through run_report (checked), never through
    a bare load_block, so the plants above are refused there too."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("nb_build_nt367", REPO / "scripts" / "notebooks" / "build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    code = "\n".join(src for kind, src, *_ in build.candidate_run if kind == "code")
    assert 'run_report.load_checked_block(run_dir, "oos")' in code
    assert "run_report.load_saved_blocks(run_dir)" in code
    assert "load_block(" not in code.replace("load_checked_block(", "")
    nb = (REPO / "notebooks" / "09_candidate_run.ipynb")
    if nb.is_file():                                                   # the committed notebook matches the generator
        text = nb.read_text(encoding="utf-8")
        assert "run_report.load_checked_block(run_dir, \\\"oos\\\")" in text


# ------------------------------------------------------------------ the helpers
def test_load_block_without_stamps_is_still_refused_unless_the_reader_allows_the_content_match(stored, tmp_path):  # noqa: F811
    """NT-310's contract of load_block(arrays=...) is unchanged: a file without stamps is refused by default."""
    from neural_trade.core.config import Config
    from neural_trade.experiments.scorer import rebuilt_blocks

    st = copy_of(stored, tmp_path)
    run_dir = _dev_cell(st).run_dir
    path = run_dir / PREDICTION_FILES["oos"]
    plant(path, "unstamped")
    blocks = rebuilt_blocks(Config.from_stored_yaml(run_dir / "config.yaml"))
    with pytest.raises(ScoringError, match="no anchor_timestamp"):
        load_block(path, arrays=blocks)
    load_block(path, arrays=blocks, require_timestamps=False)


def test_rebuilt_blocks_are_cached_per_data_and_fold_and_match_split_arrays(stored, tmp_path, monkeypatch):  # noqa: F811
    from neural_trade.core.config import Config
    from neural_trade.data import processor
    from neural_trade.experiments import scorer
    from neural_trade.experiments.scorer import rebuilt_blocks

    cells = _cells(stored)
    cfgs = [Config.from_stored_yaml(c.run_dir / "config.yaml") for c in cells]
    scorer._BLOCK_CACHE.clear()
    calls = []
    real = processor.split_arrays
    monkeypatch.setattr(processor, "split_arrays", lambda cfg, *a, **k: calls.append(cfg.FOLD_INDEX) or real(cfg, *a, **k))
    got = [rebuilt_blocks(c) for c in cfgs]
    folds = {int(c.FOLD_INDEX) for c in cfgs}
    assert len(cells) > len(folds) and sorted(calls) == sorted(folds)  # seeds of one fold share one rebuild
    for cfg, blocks in zip(cfgs, got):
        ref = real(cfg)
        for name in ("train", "val", "cal", "test"):
            for k in ("y", "last_close", "anchor_bar"):
                np.testing.assert_array_equal(blocks[name][k], ref[name][k])
    # a changed data file is rebuilt, not served from the cache
    moved = tmp_path / "bars_copy.csv"
    shutil.copy(cfgs[0].CSV_PATH, moved)
    calls.clear()
    rebuilt_blocks(cfgs[0].copy(CSV_PATH=str(moved)))
    assert calls == [cfgs[0].FOLD_INDEX]


def test_the_rescore_store_is_unchanged_on_disk_by_the_checks(stored, tmp_path):  # noqa: F811
    """The checks only read: the stored cells' files are byte-identical after a rescore."""
    from tests.test_rescore import snapshot

    st = copy_of(stored, tmp_path)
    runs = Path(st.store.root)
    before = {k: v for k, v in snapshot(runs).items() if "/rescore/" not in k}
    rescore(Scenario.from_yaml(st.spec), StrategyStudy.from_yaml(write_study(tmp_path)), st.store)
    after = {k: v for k, v in snapshot(runs).items() if "/rescore/" not in k}
    assert before == after
