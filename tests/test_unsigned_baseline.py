"""NT-320: the unsigned head's baseline and scores (``evaluation/unsigned.py``) and their place in the report.

Pinned here: the Newton fit equals scikit-learn's ``LogisticRegression(C=1)`` (the reference's ``fit_lr``); a class
with fewer than ``MIN_PER_CLASS`` training labels gives the intercept-only logistic; the baseline survives its
``to_dict`` round trip; ``expected_loss`` is the loss's reduction of the training BCE; the scores equal scikit-learn's
and count only computable rows; and the report carries ``<h>/unsigned/<event>/<key>`` only when the head is on.
The AUC against acc_recheck_v1's ``summary_unsigned.json`` on three stored folds is the committed check
``runs/impl_logs/nt-320/check_baseline_auc.py`` (it needs the Binance bars, which are not in the repository).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from neural_trade.evaluation.unsigned import (MIN_PER_CLASS, SCORE_KEYS, UnsignedBaseline, auc, auc_se, bce, brier,
                                              fit_logistic_l2, fit_unsigned_baseline, flat_scores, l2_of_c, markdown,
                                              mean_bce_of_logits, report_block, score_unsigned, sigmoid)

EVENTS = ("end_k1", "big20")


def _data(n=2000, f=7, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, f))
    w = np.linspace(-0.8, 0.9, f)
    p = sigmoid(Z @ w - 1.2)
    return Z, (rng.random(n) < p).astype(float)


# ------------------------------------------------------------------------------------------------ the fit
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_newton_fit_equals_scikit_learns_c1_logistic(seed):
    from sklearn.linear_model import LogisticRegression

    Z, y = _data(seed=seed)
    w, b = fit_logistic_l2(Z, y, l2_of_c(len(y), 1.0))
    ref = LogisticRegression(C=1.0, tol=1e-12, max_iter=10_000).fit(Z, y)
    np.testing.assert_allclose(w, ref.coef_[0], rtol=0, atol=1e-6)
    assert b == pytest.approx(float(ref.intercept_[0]), abs=1e-6)


def test_the_fitted_baseline_holds_each_horizon_and_event_and_its_training_bce():
    Z, y = _data()
    lab = np.stack([np.stack([y, 1.0 - y], -1), np.stack([y, y], -1)], 1)    # [n, 2 horizons, 2 events]
    lab[:100, 0, 1] = np.nan                                                    # masked rows are left out per cell
    base = fit_unsigned_baseline(Z, lab, EVENTS)
    assert base.horizons == ("h0", "h1") and base.events == EVENTS and base.fitted.all()
    assert base.n.tolist() == [[2000, 1900], [2000, 2000]]
    w, b = fit_logistic_l2(Z[100:], 1.0 - y[100:], l2_of_c(1900))
    np.testing.assert_allclose(base.coef[0, :, 1], w, atol=1e-12)
    assert base.intercept[0, 1] == pytest.approx(b, abs=1e-12)
    z = Z[100:] @ w + b
    assert base.train_bce[0, 1] == pytest.approx(mean_bce_of_logits(z, 1.0 - y[100:]), rel=1e-12)
    np.testing.assert_allclose(base.probabilities(Z[:5])[:, 0, 1], sigmoid(Z[:5] @ w + b), rtol=1e-12)
    exp = base.expected_loss()
    assert exp["h0"] == pytest.approx(np.mean(base.train_bce[0])) and exp["h1"] == pytest.approx(
        np.mean(base.train_bce[1]))
    assert exp["total"] == pytest.approx(exp["h0"] + exp["h1"])


def test_a_thin_class_gives_the_intercept_only_logistic_and_no_rows_a_zero_logit():
    Z, _ = _data(n=500)
    lab = np.zeros((500, 1, 2))
    lab[:MIN_PER_CLASS - 1, 0, 0] = 1.0          # 9 positives: too few to fit the features
    lab[:, 0, 1] = np.nan                        # no labelled row at all
    base = fit_unsigned_baseline(Z, lab, EVENTS)
    assert not base.fitted.any() and not base.coef.any()
    assert base.intercept[0, 0] == pytest.approx(math.log((9 + 0.5) / (491 + 0.5)))
    assert base.intercept[0, 1] == 0.0 and np.isnan(base.train_bce[0, 1]) and base.n[0, 1] == 0
    np.testing.assert_allclose(base.probabilities(Z)[:, 0, 0], 9.5 / 501.0, rtol=1e-12)   # a constant: AUC 0.5
    lab[:MIN_PER_CLASS, 0, 0] = 1.0              # 10 positives: fitted
    assert fit_unsigned_baseline(Z, lab, EVENTS).fitted[0, 0]


def test_rows_with_a_missing_feature_are_left_out_and_shapes_are_checked():
    Z, y = _data(n=600)
    Z[:50, 3] = np.nan
    lab = y[:, None, None].repeat(2, axis=2)
    base = fit_unsigned_baseline(Z, lab, EVENTS)
    assert base.n[0].tolist() == [550, 550]
    with pytest.raises(ValueError, match="labels of shape"):
        fit_unsigned_baseline(Z, lab[:10], EVENTS)
    with pytest.raises(ValueError, match="label columns"):
        fit_unsigned_baseline(Z, lab, ("end_k1",))


def test_the_baseline_survives_its_dict_round_trip():
    Z, y = _data(n=800)
    base = fit_unsigned_baseline(Z, np.stack([y, 1 - y], -1)[:, None, :], EVENTS)
    back = UnsignedBaseline.from_dict(json.loads(json.dumps(base.to_dict())))
    np.testing.assert_array_equal(back.logits(Z), base.logits(Z))
    for name in ("coef", "intercept", "n", "n_pos", "fitted", "train_bce"):
        np.testing.assert_array_equal(getattr(back, name), getattr(base, name))
    assert back.events == base.events and back.horizons == base.horizons and back.C == base.C


# ------------------------------------------------------------------------------------------------ the scores
def test_auc_bce_and_brier_equal_scikit_learns():
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    rng = np.random.default_rng(3)
    y = (rng.random(500) < 0.3).astype(float)
    p = np.round(rng.random(500), 2)            # ties
    assert auc(p, y) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert bce(p, y) == pytest.approx(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12)), rel=1e-10)
    assert brier(p, y) == pytest.approx(brier_score_loss(y, p), rel=1e-12)
    assert np.isnan(auc(p, np.zeros(500))) and np.isnan(auc_se(float("nan"), 5, 5))
    assert 0.0 < auc_se(0.6, 50, 100) < auc_se(0.6, 5, 10)


def test_scores_count_computable_rows_and_difference_against_the_baseline():
    rng = np.random.default_rng(4)
    n = 400
    lab = (rng.random((n, 2, 2)) < 0.4).astype(float)
    lab[:40] = np.nan
    p, q = rng.random((n, 2, 2)), rng.random((n, 2, 2))
    p[40:45, 1, 0] = np.nan                     # a non-finite head probability: left out and counted
    out = score_unsigned(p, lab, EVENTS, [10, 20], baseline_prob=q)
    r = out["h1"]["end_k1"]
    assert r["n"] == 355 and r["n_nonfinite"] == 5 and r["n_eff"] == 355 // 20
    ok = np.isfinite(lab[:, 1, 0]) & np.isfinite(p[:, 1, 0])
    assert r["auc"] == pytest.approx(auc(p[ok, 1, 0], lab[ok, 1, 0]))
    assert r["baseline_auc"] == pytest.approx(auc(q[ok, 1, 0], lab[ok, 1, 0]))
    assert r["auc_diff"] == pytest.approx(r["auc"] - r["baseline_auc"])
    assert r["bce_diff"] == pytest.approx(r["bce"] - r["baseline_bce"])
    assert r["brier_diff"] == pytest.approx(r["brier"] - r["baseline_brier"])
    assert out["h0"]["big20"]["n"] == 360 and out["h0"]["big20"]["n_eff"] == 36
    assert out["h0"]["big20"]["rate"] == pytest.approx(np.nanmean(lab[:, 0, 1]))
    with pytest.raises(ValueError, match="shapes differ"):
        score_unsigned(p[:10], lab, EVENTS, [10, 20])


def test_the_report_block_its_flat_keys_and_its_table():
    rng = np.random.default_rng(5)
    lab = (rng.random((300, 2, 2)) < 0.3).astype(float)
    sec = report_block({"events": list(EVENTS), "prob": rng.random((300, 2, 2)),
                        "baseline_prob": rng.random((300, 2, 2)), "label": lab}, [10, 20])
    flat = flat_scores(sec)
    assert len(flat) == 2 * 2 * len(SCORE_KEYS)
    for key in ("h0/unsigned/end_k1/auc", "h1/unsigned/big20/baseline_bce", "h1/unsigned/end_k1/brier_diff"):
        assert key in flat and np.isfinite(flat[key])
    assert flat_scores(None) == {} and markdown(None) == []
    lines = markdown(sec, [10, 20])
    rows = [ln for ln in lines if ln.startswith("| h") and not ln.startswith("| horizon")]   # not the header
    assert len(rows) == 4 and rows[0].startswith("| h0 (10 bars) | end_k1 |")
    assert all(cell.strip() != "" for cell in rows[0].split("|")[1:-1])


def test_the_eval_report_carries_the_block_only_with_the_head(tmp_path):
    from neural_trade.evaluation.report import EvalReport

    rng = np.random.default_rng(6)
    lab = (rng.random((300, 1, 2)) < 0.3).astype(float)
    sec = report_block({"events": list(EVENTS), "prob": rng.random((300, 1, 2)),
                        "baseline_prob": rng.random((300, 1, 2)), "label": lab}, [10])
    off = EvalReport("r", "test", 0.0, 300, {"horizons": {}, "coherence": {}}, meta={"horizon_steps": [10]})
    assert "unsigned" not in off.to_dict() and "unsigned" not in off.to_json()
    assert not [k for k in off.flat() if "/unsigned/" in k]
    on = EvalReport("r", "test", 0.0, 300, {"horizons": {}, "coherence": {}}, meta={"horizon_steps": [10]}, unsigned=sec)
    assert on.flat()["h0/unsigned/big20/auc"] == pytest.approx(sec["horizons"]["h0"]["big20"]["auc"])
    back = EvalReport.from_json(on.to_json(tmp_path / "r.json"))
    assert back.unsigned["horizons"]["h0"]["end_k1"]["auc"] == pytest.approx(sec["horizons"]["h0"]["end_k1"]["auc"])
    assert EvalReport.from_json(off.to_json()).unsigned is None
