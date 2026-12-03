"""NT-310: prediction alignment and the future-information guard in the scorer (acc_recheck_v1 REPORT C7).

* A PredictionFrame and the legacy metrics refuse arrays of different lengths instead of truncating them.
* The scorer, the CLI's ``train`` and ``walk_forward.evaluate_result`` tie the run's predictions to the rebuilt
  block anchor by anchor (last close and realised targets); ``load_block(arrays=...)`` also compares the anchor
  timestamps stored with the predictions. A mismatch names the run and the first mismatching anchor.
* The canaries: a 1-bar shift is refused by the anchor check; a P(up) built from the realised target (AUC 1.0)
  trips the future-information guard.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from neural_trade.core.config import Config
from tests.test_experiment_engine import bars_csv, fake_result  # noqa: F401  (the module fixture and helper)

RUN = "canary-run-nt310"


def _cfg(bars_csv) -> Config:  # noqa: F811
    return Config().override(CSV_PATH=str(bars_csv), MAX_SEQUENCE_COUNT=3000, FOLD_INDEX=-1, SEED=0)


def _roll(a):
    """Rows 1..N-1 then the last row again: what the run would hold had it predicted the anchors one bar later."""
    a = np.asarray(a)
    return np.concatenate([a[1:], a[-1:]], axis=0)


def _shifted_by_one_bar(result):
    out = copy.copy(result)
    out.y_test, out.last_close_test = _roll(result.y_test), _roll(result.last_close_test)
    out.windows_test = _roll(result.windows_test)
    out.predictions = {k: {h: _roll(v) for h, v in d.items()} for k, d in result.predictions.items()}
    return out


def _future_informed(result):
    """P(up) built from the realised target: the planted leak (AUC 1.0)."""
    out = copy.copy(result)
    y = np.asarray(result.y_test, float)
    out.predictions = dict(result.predictions)
    out.predictions["direction_prob"] = {h: 1.0 / (1.0 + np.exp(-y[:, i] / (np.std(y[:, i]) + 1e-9)))
                                         for i, h in enumerate(result.predictions["direction_prob"])}
    return out


# ------------------------------------------------------------------ lengths raise instead of truncating
def _frame_args(n=50, extra=0):
    rng = np.random.default_rng(0)
    hs = ("h0", "h1", "h2")
    long = {h: rng.normal(size=n + extra) for h in hs}
    ok = {h: rng.normal(size=n) for h in hs}
    return rng.normal(size=(n, 3)), 100.0 + rng.random(n), long, ok


@pytest.mark.parametrize("what", ["delta", "direction_prob", "variance_scaled", "calibrated", "y", "intervals"])
def test_a_prediction_frame_refuses_arrays_of_another_length_instead_of_truncating(what):
    from neural_trade.evaluation.frame import PredictionFrame

    y, lc, long, ok = _frame_args(extra=1)
    kw = dict(delta=ok, direction_prob=ok, variance_scaled=ok)
    cal, iv = None, None
    if what in kw:
        kw[what] = long
    elif what == "calibrated":
        cal = long
    elif what == "y":
        y = np.vstack([y, y[:1]])
    else:
        iv = {h: (v, v) for h, v in long.items()}
    with pytest.raises(ValueError, match="rows"):
        PredictionFrame(y, lc, kw["delta"], kw["direction_prob"], kw["variance_scaled"], 1.0,
                        direction_prob_calibrated=cal, intervals=iv)
    PredictionFrame(*_frame_args()[:2], ok, ok, ok, 1.0)          # equal lengths still build


def test_the_legacy_metrics_refuse_predictions_of_another_length():
    from neural_trade.metrics.evaluate import _compute_all_horizon_metrics

    rng = np.random.default_rng(1)
    y, lc = rng.normal(size=(40, 3)), 100.0 + rng.random(40)
    preds = {h: rng.normal(size=39) for h in ("h0", "h1", "h2")}
    with pytest.raises(ValueError, match="lengths must be equal"):
        _compute_all_horizon_metrics(config=Config(), y_true_deltas=y, y_pred_deltas=preds, last_close=lc)
    probs = {h: rng.random(41) for h in ("h0", "h1", "h2")}
    with pytest.raises(ValueError, match="direction probabilities"):
        _compute_all_horizon_metrics(config=Config(), y_true_deltas=y,
                                     y_pred_deltas={h: rng.normal(size=40) for h in preds}, last_close=lc,
                                     dir_probs=probs)


# ------------------------------------------------------------------ canary 1: a 1-bar shift
def test_canary_a_one_bar_shift_of_the_run_is_refused_by_the_scorer_naming_the_run_and_anchor(bars_csv):  # noqa: F811
    from neural_trade.data.processor import split_arrays
    from neural_trade.experiments.scorer import ScoringError, score_result

    cfg = _cfg(bars_csv)
    result = fake_result(cfg)
    score_result(result, role="test", run_id=RUN, backtest_params={"random_seeds": 2})   # aligned: scores
    first = str(_iso(split_arrays(cfg), 0))
    with pytest.raises(ScoringError, match="first mismatching anchor") as err:
        score_result(_shifted_by_one_bar(result), role="test", run_id=RUN, backtest_params={"random_seeds": 2})
    assert RUN in str(err.value) and "row 0" in str(err.value) and first in str(err.value)


def _iso(arrays, row):
    ts = arrays["df"]["timestamp"].iloc[int(arrays["test"]["anchor_bar"][row])]
    return ts.isoformat()


def test_canary_stored_anchor_timestamps_one_bar_off_are_refused_on_load(bars_csv, tmp_path):  # noqa: F811
    from neural_trade.data.processor import split_arrays
    from neural_trade.experiments.scorer import ScoringError, load_block, score_result

    cfg = _cfg(bars_csv)
    arrays = split_arrays(cfg)
    score_result(fake_result(cfg), role="test", run_id=RUN, out_dir=tmp_path, arrays=arrays,
                 backtest_params={"random_seeds": 2})
    path = tmp_path / "predictions_oos.npz"
    load_block(path, arrays=arrays)                                   # what was stored lines up
    with np.load(path) as z:
        stored = {k: z[k] for k in z.files}
    ts = stored["extra__anchor_timestamp"]
    stored["extra__anchor_timestamp"] = np.concatenate([ts[1:], ts[-1:]])   # the block one bar later
    shifted = tmp_path / "shifted" / "predictions_oos.npz"
    shifted.parent.mkdir()
    np.savez_compressed(shifted, **stored)
    with pytest.raises(ScoringError, match="anchor timestamps differ") as err:
        load_block(shifted, arrays=arrays, run=RUN)
    assert RUN in str(err.value) and f"stored {ts[1]}, rebuilt {ts[0]}" in str(err.value)
    # a file with no stored anchors cannot be checked: refused, not passed
    del stored["extra__anchor_timestamp"]
    bare = tmp_path / "bare.npz"
    np.savez_compressed(bare, **stored)
    with pytest.raises(ScoringError, match="no anchor_timestamp"):
        load_block(bare, arrays=arrays)


# ------------------------------------------------------------------ canary 2: planted future information
def test_canary_a_p_up_built_from_the_realised_target_trips_the_future_information_guard(bars_csv):  # noqa: F811
    from neural_trade.experiments.scorer import ScoringError, score_result

    leaked = _future_informed(fake_result(_cfg(bars_csv)))
    with pytest.raises(ScoringError, match="has seen the outcome") as err:
        score_result(leaked, role="dev", run_id=RUN, backtest_params={"random_seeds": 2})
    assert RUN in str(err.value) and "P(up) AUC 1.0000" in str(err.value)


def test_the_guard_also_runs_at_the_walk_forward_and_cli_scoring_sites(bars_csv, tmp_path, monkeypatch):  # noqa: F811
    import neural_trade.training.trainer as trainer
    from neural_trade import cli
    from neural_trade.evaluation.frame import AlignmentError, FutureInformationError
    from neural_trade.evaluation.walk_forward import evaluate_result

    cfg = _cfg(bars_csv)
    result = fake_result(cfg)
    evaluate_result(result, run_id=RUN)                               # aligned and honest: scores
    with pytest.raises(AlignmentError, match="first mismatching anchor is row 0"):
        evaluate_result(_shifted_by_one_bar(result), run_id=RUN)
    short = copy.copy(result)                                         # one anchor short: refused, not cut
    short.y_test, short.last_close_test = result.y_test[:-1], result.last_close_test[:-1]
    short.windows_test = None
    short.predictions = {k: {h: v[:-1] for h, v in d.items()} for k, d in result.predictions.items()}
    with pytest.raises(AlignmentError, match="485"):     # the frame (X_raw from the rebuilt block) or the check
        evaluate_result(short, run_id=RUN)
    with pytest.raises(FutureInformationError, match=RUN):
        evaluate_result(_future_informed(result), run_id=RUN)

    cases = ((_shifted_by_one_bar(result), AlignmentError), (_future_informed(result), FutureInformationError))
    for i, (bad, error) in enumerate(cases):
        monkeypatch.setattr(trainer, "train_and_evaluate", lambda *a, _bad=bad, **k: _bad)
        with pytest.raises(error, match=r"first mismatching anchor is row 0|has seen the outcome"):
            cli.main(["train", "--csv", str(bars_csv), "--runs-dir", str(tmp_path / f"runs{i}"),
                      "--set", "MAX_SEQUENCE_COUNT=3000", "--set", "FOLD_INDEX=-1"])


# ------------------------------------------------------------------ the guard's bound
def test_the_future_information_bound_lets_honest_and_short_noisy_blocks_through():
    from neural_trade.evaluation.frame import FUTURE_INFO_AUC_MARGIN, PredictionFrame, check_future_information

    rng = np.random.default_rng(3)
    hs = ("h0", "h1", "h2")
    n = 20_000
    y = rng.normal(size=(n, 3))
    # an honest forecast with a real but modest edge (AUC about 0.6) passes
    p = {h: 1.0 / (1.0 + np.exp(-(0.25 * y[:, i] + rng.normal(size=n)))) for i, h in enumerate(hs)}
    out = check_future_information(PredictionFrame(y, 100 + np.zeros(n), p, p, p, 1.0))
    assert all(0.55 < auc < 0.65 and bound == FUTURE_INFO_AUC_MARGIN for auc, bound in out["h1"].values())
    # a block of 60 anchors at 10-20 bar horizons (n_eff 3-6) can rank perfectly by chance: the bound widens
    y_s = y[:60]
    p_s = {h: 1.0 / (1.0 + np.exp(-y_s[:, i])) for i, h in enumerate(hs)}
    check_future_information(PredictionFrame(y_s, 100 + np.zeros(60), p_s, p_s, p_s, 1.0))
    # the same perfect ranking on 20,000 anchors is refused, and a sign-flipped leak too
    leak = {h: 1.0 / (1.0 + np.exp(-y[:, i])) for i, h in enumerate(hs)}
    for heads in (leak, {h: 1.0 - v for h, v in leak.items()}):
        with pytest.raises(ValueError, match="has seen the outcome"):
            check_future_information(PredictionFrame(y, 100 + np.zeros(n), p, heads, p, 1.0))


def test_the_stored_auc_scan_backs_the_bound():
    """The bound's reason: every stored block's direction AUC is far inside 0.5 +- FUTURE_INFO_AUC_MARGIN
    (the scan the implementer committed with NT-310)."""
    from neural_trade.evaluation.frame import FUTURE_INFO_AUC_MARGIN

    scan = Path(__file__).resolve().parents[1] / "runs" / "impl_logs" / "nt-310" / "stored_auc_scan.txt"
    if not scan.is_file():
        pytest.skip("the NT-310 scan is not in this checkout")
    line = next(ln for ln in scan.read_text(encoding="utf-8").splitlines() if ln.startswith("max |AUC - 0.5|"))
    assert float(line.split()[-1]) < FUTURE_INFO_AUC_MARGIN / 2
