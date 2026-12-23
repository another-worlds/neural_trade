"""NT-309: honest yardsticks in every report: the rv_gauss and HAR variance references (fitted on the
calibration block), the unmasked AUC, the contrarian direction baseline and the network-minus-baseline gaps.

The literal numbers are hand-computed on small planted series (comments show the arithmetic); the
integration test pins what the code gives on a seeded planted-volatility series."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from neural_trade.core.config import Config
from neural_trade.evaluation.baselines import (BaselineSet, attach_reference_context, reference_context)
from neural_trade.evaluation.frame import PredictionFrame
from neural_trade.evaluation.report import evaluate, score_frame
from neural_trade.experiments.scorer import leaderboard_scores


def test_reference_context_trailing_future_and_warmup_numbers():
    # returns: r1 = 0.02, then +-0.01 alternating: r^2 = 4e-4, then 1e-4 each
    r = np.array([0.0, 0.02] + [0.01 * (-1) ** k for k in range(200)])
    df = pd.DataFrame({"Close": 100.0 * np.exp(np.cumsum(r)),
                       "Date": pd.date_range("2025-01-01 22:00", periods=len(r), freq="min")})
    ctx = reference_context(df, np.array([2, 100]), horizon_steps=(10,))
    # anchor 2: two returns (r1, r2): (4e-4 + 1e-4) / 2 = 2.5e-4 for every window (fewer bars than the window)
    assert abs(ctx["rv15"][0] - 2.5e-4) < 1e-12
    assert abs(ctx["rv1440"][0] - 2.5e-4) < 1e-12
    # anchor 100: all 60 returns have r^2 = 1e-4
    assert abs(ctx["rv60"][1] - 1e-4) < 1e-12
    # the future sum over 10 bars after anchor 100 is 10 * 1e-4
    assert abs(ctx["frv10"][1] - 1e-3) < 1e-12
    # 22:00 + 100 min = 23:40
    assert list(ctx["hour"]) == [22, 23]


def test_rv_gauss_and_har_predict_the_documented_sigma():
    # sigma = k * sqrt(h * rv60) * price: 2 * sqrt(10 * 1e-4) * 100 -> sigma^2 = 4 * 10 * 1e-4 * 1e4 = 40
    # HAR with an intercept of log(1e-3) and k = 1: sigma^2 = 1e-3 * 100^2 = 10
    n = 4
    ctx = {"rv15": np.full(n, 1e-4), "rv60": np.full(n, 1e-4), "rv240": np.full(n, 1e-4),
           "rv1440": np.full(n, 1e-4), "hour": np.zeros(n, dtype=int)}
    frame = PredictionFrame(np.zeros((n, 1)), np.full(n, 100.0), {"h0": np.zeros(n)}, {"h0": np.full(n, 0.5)},
                            {"h0": np.ones(n)}, 1.0, 0.0, (10,), "test", meta={"reference_context": ctx})
    base = BaselineSet(np.zeros(1), np.ones(1), np.ones(1), np.full(1, 0.5))
    base.rv_k, base.har_k = {"h0": 2.0}, {"h0": 1.0}
    beta = np.zeros(1 + 4 + 23)
    beta[0] = math.log(1e-3)
    base.har_beta = {"h0": beta}
    out = base.predict(frame)
    assert np.allclose(out["rv_gauss"].variance_scaled["h0"], 40.0)
    # the HAR slope on the four log-RV regressors is zero here, so only the intercept counts
    assert np.allclose(out["har"].variance_scaled["h0"], 10.0)
    assert np.allclose(out["rv_gauss"].delta["h0"], 0.0)     # mean 0 (acc_recheck_v1)


def test_auc_unmasked_literal_number():
    # 10000 close, deadband 5 bps = 5 dollars. Moves +10 -10 +2 -2 +3 -3, P(up) .9 .1 .2 .8 .7 .3.
    # masked (|move| > 5): two bars, AUC 1.0. Unmasked: up = {.9,.2,.7}, down = {.1,.8,.3}:
    # .9 beats 3, .2 beats 1 (.1), .7 beats 2 (.1, .3) -> 6 / 9 pairs
    y = np.array([[10.0], [-10.0], [2.0], [-2.0], [3.0], [-3.0]])
    p = np.array([0.9, 0.1, 0.2, 0.8, 0.7, 0.3])
    frame = PredictionFrame(y, np.full(6, 10_000.0), {"h0": np.zeros(6)}, {"h0": p}, {"h0": np.ones(6)}, 1.0, 0.0,
                            (10,), "test")
    row = score_frame(frame, 5.0)["horizons"]["h0"]["direction"]
    assert row["auc"] == 1.0
    assert abs(row["auc_unmasked"] - 6.0 / 9.0) < 1e-12


def _bars(n, seed):
    """A close series with planted volatility regimes (600-bar blocks of sigma 0.0005 / 0.003 per 1-minute
    return): trailing realised variance predicts the next 15 bars' variance."""
    rng = np.random.default_rng(seed)
    sig = np.where((np.arange(n) // 600) % 2 == 0, 0.0005, 0.003)
    r = rng.normal(0, 1, n) * sig
    r[0] = 0.0
    return pd.DataFrame({"Close": 100_000.0 * np.exp(np.cumsum(r)),
                         "Date": pd.date_range("2025-01-01", periods=n, freq="min")})


def _block(df, anchors, steps=(10, 15, 20), lookback=60):
    c = df["Close"].to_numpy()
    X = np.stack([c[a - lookback + 1:a + 1] for a in anchors])
    y = np.stack([c[anchors + s] - c[anchors] for s in steps], axis=1)
    return {"X": X, "y": y, "last_close": c[anchors], "anchor_bar": anchors}


def _arrays(seed=0):
    df = _bars(14_000, seed)
    arrays = {"df": df}
    arrays["train"] = _block(df, np.arange(1500, 6000))
    arrays["cal"] = _block(df, np.arange(6100, 10_000))
    arrays["test"] = _block(df, np.arange(10_100, 13_900))
    return arrays


def _network_frame(arrays, block="test", sigma_share=1.0):
    """A stand-in 'network': zero delta, one constant sigma (the block's training RMS), so it knows no regime."""
    b, steps = arrays[block], (10, 15, 20)
    tr = arrays["train"]["y"]
    scale = float(tr.std())
    n = len(b["y"])
    sig = tr.std(0) * sigma_share
    return PredictionFrame(b["y"], b["last_close"], {f"h{i}": np.zeros(n) for i in range(3)},
                           {f"h{i}": np.full(n, 0.5) for i in range(3)},
                           {f"h{i}": np.full(n, (sig[i] / scale) ** 2) for i in range(3)}, scale, 0.0, steps,
                           block, X_raw=b["X"])


def test_references_in_the_report_beat_a_regime_blind_network_and_are_paired_with_noise_tests():
    arrays = _arrays()
    steps = (10, 15, 20)
    base = BaselineSet.fit(arrays["train"]["X"], arrays["train"]["y"], arrays["train"]["last_close"], 0.0,
                           horizon_steps=steps).fit_references(arrays, steps)
    test = attach_reference_context(_network_frame(arrays), arrays, "test")
    report = evaluate(test, Config(DIR_DEADBAND_BPS=0.0), baselines=base)
    for name in ("rv_gauss", "har", "contrarian", "const_var"):
        assert name in report.baselines
    for h in ("h0", "h1", "h2"):
        v = report.baselines["rv_gauss"]["horizons"][h]["variance"]
        # the planted regime makes the trailing-RV Gaussian clearly better than the constant variance
        assert v["crpss"] > 0.05 and report.baselines["har"]["horizons"][h]["variance"]["crpss"] > 0.05
        # network minus reference: the regime-blind network loses with a significant noise z
        mg = report.baseline_margins["rv_gauss"]["variance/crps"][h]
        assert mg["margin"] < 0 and mg["dm_z"] < -1.96
        assert report.baseline_margins["har"]["variance/crps"][h]["dm_z"] < -1.96
        assert "direction/auc" in report.baseline_margins["contrarian"]
    # the fitted scale is near the planted truth (the regimes' sigma is the Gaussian's own)
    assert 0.8 < base.rv_k["h1"] < 1.3
    # pinned on this seeded series (computed once with this code, see the comments of the planted regime)
    assert abs(base.rv_k["h1"] - 1.0854) < 5e-4 and abs(base.har_k["h1"] - 1.1626) < 5e-4
    assert abs(report.baselines["rv_gauss"]["horizons"]["h1"]["variance"]["crpss"] - 0.0863) < 5e-4
    assert abs(report.baselines["har"]["horizons"]["h1"]["variance"]["crpss"] - 0.0969) < 5e-4
    # NT-127: batch means over 5 chunks of 760 bars (t on 4 df, as a normal z); the Bartlett lag-2h rule gave -5.95
    assert abs(report.baseline_margins["rv_gauss"]["variance/crps"]["h1"]["dm_z"] - (-3.43)) < 0.02


def test_flat_scores_carry_the_new_keys_and_the_gaps_are_model_minus_reference():
    arrays = _arrays(seed=1)
    steps = (10, 15, 20)
    base = BaselineSet.fit(arrays["train"]["X"], arrays["train"]["y"], arrays["train"]["last_close"], 0.0,
                           horizon_steps=steps).fit_references(arrays, steps)
    test = attach_reference_context(_network_frame(arrays), arrays, "test")
    report = evaluate(test, Config(DIR_DEADBAND_BPS=0.0), baselines=base)

    class _NoBt:
        baselines = {}

    sc = leaderboard_scores(report, _NoBt())
    for h in ("h0", "h1", "h2"):
        assert f"{h}/direction/auc_unmasked" in sc
        for name in ("rv_gauss", "har"):
            for k in ("crps", "crpss", "corr_var_err2_spearman"):
                assert f"baseline/{name}/{h}/variance/{k}" in sc
            gap = sc[f"baseline_gap/{name}/{h}/variance/crps"]
            assert abs(gap - (sc[f"{h}/variance/crps"] - sc[f"baseline/{name}/{h}/variance/crps"])) < 1e-9
            assert sc[f"baseline_margin_z/{name}/{h}/variance/crps"] < -1.96
        assert f"baseline/contrarian/{h}/direction/auc" in sc
        assert f"baseline_gap/contrarian/{h}/direction/auc" in sc
    # the unmasked AUC of a deadband-0 report equals its masked AUC (no bar is masked but exact zeros)
    assert abs(sc["h1/direction/auc_unmasked"] - sc["h1/direction/auc"]) < 1e-12


def test_contrarian_on_a_planted_reversal_has_auc_one():
    # the 15-bar trailing return z decides the next move exactly: y = -z * 1000, so the best one-feature
    # score is the reversal and its AUC is exactly 1.0
    rng = np.random.default_rng(3)
    n = 3000
    z = rng.normal(0, 0.002, n)
    lc = np.full(n, 100.0)

    def windows(zz):
        X = np.full((len(zz), 60), 100.0)
        X[:, -1] = 100.0 * np.exp(zz)      # close 15 bars before the end stays 100: the 15-bar return = zz
        return X

    def frame(zz, X):
        return PredictionFrame(np.stack([-zz * 1000] * 3, axis=1), np.full(len(zz), 100.0),
                               {f"h{i}": np.zeros(len(zz)) for i in range(3)},
                               {f"h{i}": np.full(len(zz), 0.5) for i in range(3)},
                               {f"h{i}": np.ones(len(zz)) for i in range(3)}, 1.0, 0.0, (10, 15, 20), "test",
                               X_raw=X)

    Xtr, Xte = windows(z[:2000]), windows(z[2000:])
    tr = frame(z[:2000], Xtr)
    base = BaselineSet.fit(Xtr, tr.y, tr.last_close, 0.0, horizon_steps=(15, 15, 15))
    te = frame(z[2000:], Xte)
    out = base.predict(te)["contrarian"]
    rep = score_frame(out, 0.0)
    assert lc.shape == (n,)
    assert rep["horizons"]["h1"]["direction"]["auc"] == 1.0
    # and a momentum series gives the same AUC: the sign is fitted on the training block
    tr2 = frame(-z[:2000], Xtr)
    te2 = frame(-z[2000:], Xte)
    base2 = BaselineSet.fit(Xtr, tr2.y, tr2.last_close, 0.0, horizon_steps=(15, 15, 15))
    assert score_frame(base2.predict(te2)["contrarian"], 0.0)["horizons"]["h1"]["direction"]["auc"] == 1.0


def test_fit_references_reads_only_the_calibration_block():
    arrays = _arrays(seed=2)
    steps = (10, 15, 20)
    a = BaselineSet.fit(arrays["train"]["X"], arrays["train"]["y"], arrays["train"]["last_close"], 0.0,
                        horizon_steps=steps).fit_references(arrays, steps)
    poisoned = dict(arrays)
    poisoned["test"] = {**arrays["test"], "y": arrays["test"]["y"] * 100.0}   # the out-of-sample block is never read
    poisoned["train"] = {**arrays["train"], "y": arrays["train"]["y"] * 100.0}
    b = BaselineSet.fit(arrays["train"]["X"], arrays["train"]["y"], arrays["train"]["last_close"], 0.0,
                        horizon_steps=steps).fit_references(poisoned, steps)
    assert a.rv_k == b.rv_k and all(np.array_equal(a.har_beta[h], b.har_beta[h]) for h in a.har_beta)


def test_attach_reference_context_stores_no_future_quantity_for_a_scored_block():
    arrays = _arrays(seed=3)
    frame = attach_reference_context(_network_frame(arrays), arrays, "test")
    ctx = frame.meta["reference_context"]
    assert sorted(ctx) == ["hour", "rv1440", "rv15", "rv240", "rv60"]      # no frv<h> (realised variance AHEAD)
    # the cal block's future variance is read inside fit_references only
    steps = (10, 15, 20)
    assert "frv15" in reference_context(arrays["df"], arrays["cal"]["anchor_bar"], horizon_steps=steps)


def test_har_ols_recovers_an_exact_linear_log_variance(monkeypatch):
    from neural_trade.evaluation import baselines as B

    rng = np.random.default_rng(7)
    n = 3000
    ctx = {f"rv{W}": np.exp(rng.normal(-9.0, 0.5, n)) for W in B.RV_WINDOWS}
    ctx["hour"] = rng.integers(0, 24, n)
    beta_true = rng.normal(0, 0.3, 1 + 4 + 23)
    X = B._har_design(ctx)
    # log (frv + eps) = X beta exactly, so the OLS must give beta back to float precision
    ctx["frv15"] = np.exp(X @ beta_true) - B._EPS
    monkeypatch.setattr(B, "reference_context", lambda *a, **k: ctx)
    cal = {"anchor_bar": np.arange(n), "y": rng.normal(0, 50.0, (n, 1)), "last_close": np.full(n, 100.0)}
    base = BaselineSet(np.zeros(1), np.ones(1), np.ones(1), np.full(1, 0.5))
    base.fit_references({"df": None, "cal": cal}, (15,))
    assert np.max(np.abs(base.har_beta["h0"] - beta_true)) < 1e-8


def test_markdown_prints_the_unmasked_auc_and_the_references_crpss():
    arrays = _arrays(seed=4)
    steps = (10, 15, 20)
    base = BaselineSet.fit(arrays["train"]["X"], arrays["train"]["y"], arrays["train"]["last_close"], 0.0,
                           horizon_steps=steps).fit_references(arrays, steps)
    test = attach_reference_context(_network_frame(arrays), arrays, "test")
    md = evaluate(test, Config(DIR_DEADBAND_BPS=0.0), baselines=base).to_markdown()
    assert "AUC unmasked (every bar that moved, no deadband)" in md
    assert "CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance" in md
    assert "CRPSS of the HAR forecast (har) vs constant variance" in md


def _check_reports_carry_the_references(report):
    for name in ("rv_gauss", "har", "contrarian"):
        assert name in report.baselines, name
    for h in ("h0", "h1", "h2"):
        assert "crpss" in report.baselines["har"]["horizons"][h]["variance"]


def test_walk_forward_evaluate_result_fits_the_references_and_the_horizon_lag_contrarian(monkeypatch):
    from neural_trade.data import processor
    from neural_trade.evaluation.walk_forward import evaluate_result

    arrays = _arrays(seed=5)
    arrays["test"]["X"] = arrays["test"]["X"]
    frame = _network_frame(arrays)
    monkeypatch.setattr(processor, "split_arrays", lambda cfg: arrays)
    monkeypatch.setattr(PredictionFrame, "from_result", classmethod(lambda cls, res, split, X_raw=None: frame))
    result = type("R", (), {"config": Config(DIR_DEADBAND_BPS=0.0), "predictions_cal": None})()
    report = evaluate_result(result, run_id="t")
    _check_reports_carry_the_references(report)


def test_cli_train_report_carries_the_references(monkeypatch, tmp_path, capsys):
    import json

    from neural_trade import cli
    from neural_trade.data import processor
    from neural_trade.serving import indicator_report
    from neural_trade.training import trainer

    arrays = _arrays(seed=6)
    frame = _network_frame(arrays)
    result = type("R", (), {"predictions_cal": None})()
    monkeypatch.setattr(trainer, "train_and_evaluate", lambda **k: result)
    monkeypatch.setattr(processor, "split_arrays", lambda cfg: arrays)
    monkeypatch.setattr(PredictionFrame, "from_result", classmethod(lambda cls, res, split, X_raw=None: frame))
    monkeypatch.setattr(indicator_report, "write_indicator_report", lambda d: tmp_path / "x.html")
    rc = cli.main(["train", "--runs-dir", str(tmp_path / "runs"), "--epochs", "1", "--set", "DIR_DEADBAND_BPS=0"])
    assert rc == 0
    run_dir = capsys.readouterr().out.strip().splitlines()[-1]
    data = json.loads((__import__("pathlib").Path(run_dir) / "eval_report_test.json").read_text(encoding="utf-8"))
    for name in ("rv_gauss", "har", "contrarian"):
        assert name in data["baselines"]
