"""Evaluation protocol (plan C2): metric definitions, baselines, confidence gap, n_eff."""
from __future__ import annotations

import math

import numpy as np
import pytest

from neural_trade.core.config import Config
from neural_trade.evaluation.baselines import BaselineSet, lag_features
from neural_trade.evaluation.frame import HORIZONS, PredictionFrame
from neural_trade.evaluation.report import (confidence_gap, evaluate, gaussian_crps, gaussian_nll, health_block,
                                          variance_block)
from neural_trade.metrics import numpy_metrics as npm

SCALE, LC = 250.0, 110_000.0


def _frame(n=6000, signal=0.5, seed=0, calibrated_sigma=True):
    """y = a + e with a predictable part a (share `signal`^2 of the variance); the model predicts a
    and reports the honest residual sigma. Closes follow a random walk on BTC's monthly scale."""
    rng = np.random.default_rng(seed)
    sig = rng.uniform(100, 300, (n, 3))
    a = rng.normal(0, 1, (n, 3)) * sig * signal
    resid_sd = sig * math.sqrt(1 - signal ** 2)
    y = a + rng.normal(0, 1, (n, 3)) * resid_sd
    if not calibrated_sigma:
        resid_sd = np.full_like(sig, 200.0)
    prob = 1 / (1 + np.exp(-a / 60.0))
    close = LC + np.cumsum(rng.normal(0, 100, n + 60))
    X = np.stack([close[i:i + 60] for i in range(n)])
    lc = X[:, -1]
    return PredictionFrame(y, lc, {h: a[:, i] for i, h in enumerate(HORIZONS)},
                           {h: prob[:, i] for i, h in enumerate(HORIZONS)},
                           {h: (resid_sd[:, i] / SCALE) ** 2 for i, h in enumerate(HORIZONS)}, SCALE, 0.0,
                           (10, 15, 20), "test", X_raw=X)


def test_ece_positive_class_calibrated_is_zero_and_top_label_is_not_used():
    rng = np.random.default_rng(0)
    p = np.full(100_000, 0.05)
    labels = (rng.uniform(size=p.size) < 0.05).astype(float)
    assert npm.ece_pos(labels, p) < 0.005  # a top-label ECE mix reports ~0.9 here


def test_crps_closed_form_matches_monte_carlo():
    rng = np.random.default_rng(1)
    y, mu, s = 1.3, 0.2, 0.7
    draws = rng.normal(mu, s, 2_000_000)
    mc = np.mean(np.abs(draws - y)) - 0.5 * np.mean(np.abs(draws - rng.permutation(draws)))
    assert abs(float(gaussian_crps(np.array([y]), mu, s)[0]) - mc) < 5e-3


# ------------------------------------------------------------------ NT-129: the variance block, by hand
# 0.5 ln(2 pi) = 0.9189385332, ln 2 = 0.6931471806 (the constants the pins below are built from)
HALF_LN_2PI, LN2 = 0.9189385332046727, 0.6931471805599453


def test_gaussian_nll_is_the_per_sample_negative_log_density():
    # y = 1, mu = 0, sigma = 2: 0.5 ln(2 pi 4) + 1 / (2 x 4) = 0.5 ln(2 pi) + ln 2 + 0.125 = 1.7370857
    nll = gaussian_nll(np.array([1.0, 0.0, -3.0]), np.array([0.0, 0.0, -1.0]), np.array([2.0, 1.0, 0.5]))
    assert nll[0] == pytest.approx(1.7370857138, rel=1e-9)
    # y = mu, sigma = 1: 0.5 ln(2 pi) = 0.9189385
    assert nll[1] == pytest.approx(0.9189385332, rel=1e-9)
    # y = -3, mu = -1, sigma = 0.5: 0.5 ln(2 pi) + ln 0.5 + 4 / (2 x 0.25) = 0.9189385 - 0.6931472 + 8 = 8.2257914
    assert nll[2] == pytest.approx(8.2257913526, rel=1e-9)


def test_gaussian_nll_floors_sigma_at_1e_12():
    # sigma 0 is read as 1e-12: 0.5 ln(2 pi) + ln(1e-12) = 0.9189385 - 27.6310211 = -26.7120826 at y = mu
    assert float(gaussian_nll(np.array([5.0]), 5.0, np.array([0.0]))[0]) == pytest.approx(-26.7120825827, rel=1e-9)


def test_variance_block_pins_nll_coverage_width_and_the_sigma_dispersion():
    y = np.array([0.0, 1.0, -2.0, 3.0])
    mu = np.zeros(4)
    sigma = np.array([1.0, 1.0, 2.0, 2.0])
    lo, hi = np.array([-1.0, -1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0, 4.0])
    out = variance_block(y, mu, sigma, interval=(lo, hi))
    # per-sample NLL: sigma 1: 0.9189385 + y^2 / 2 -> 0.9189385, 1.4189385; sigma 2: 0.9189385 + 0.6931472 + y^2 / 8
    # -> 2.1120857, 2.7370857. Mean = (4 x 0.9189385 + 2 x 0.6931472 + 0 + 0.5 + 0.5 + 1.125) / 4 = 1.7967621
    assert out["nll"] == pytest.approx((4 * HALF_LN_2PI + 2 * LN2 + 2.125) / 4, rel=1e-12)
    assert out["nll"] == pytest.approx(1.7967621235, rel=1e-9)
    # coverage: 0 in [-1, 1] yes; 1 on the upper edge counts (inclusive) yes; -2 no; 3 in [-1, 4] yes -> 3 / 4
    assert out["coverage90"] == pytest.approx(0.75)
    # width: mean of hi - lo = (2 + 2 + 2 + 5) / 4
    assert out["width90"] == pytest.approx(2.75)
    # dispersion: population sd of [1, 1, 2, 2] = 0.5, over the mean 1.5 -> 1/3 (ddof 1 would give 0.3849)
    assert out["sigma_dispersion"] == pytest.approx(1 / 3, rel=1e-12)


def test_variance_block_coverage_counts_the_lower_edge_and_omits_the_interval_keys_without_one():
    y = np.array([-1.0, 0.5, 2.0, -3.0, 0.0])
    lo, hi = np.full(5, -1.0), np.full(5, 1.0)
    out = variance_block(y, np.zeros(5), np.ones(5), interval=(lo, hi))
    assert out["coverage90"] == pytest.approx(3 / 5)        # -1 (on the edge), 0.5 and 0 in; 2 and -3 out
    assert out["width90"] == pytest.approx(2.0)
    assert out["sigma_dispersion"] == 0.0                    # a constant sigma does not disperse
    bare = variance_block(y, np.zeros(5), np.ones(5))
    assert "coverage90" not in bare and "width90" not in bare


def test_variance_block_sigma_dispersion_uses_the_floored_sigma():
    # sigma [0, 2]: floored to [1e-12, 2]; sd 1 (population), mean 1 -> 1.0
    out = variance_block(np.zeros(2), np.zeros(2), np.array([0.0, 2.0]))
    assert out["sigma_dispersion"] == pytest.approx(1.0, rel=1e-9)


def test_informative_model_beats_baselines_and_n_eff_is_reported():
    train, test = _frame(seed=1), _frame(seed=2)
    base = BaselineSet.fit(train.X_raw, train.y, train.last_close, 5.0)
    rep = evaluate(test, Config(), baselines=base)
    h1 = rep.model["horizons"]["h1"]
    assert h1["delta"]["ev"] > 0.15 and h1["direction"]["auc"] > 0.6 and h1["variance"]["pit_ks"] < 0.05
    assert h1["n_eff"] == len(test) // 15
    assert rep.beats_baseline["zero_delta"]["delta/rmse"]["h1"]
    assert rep.beats_baseline["class_prior"]["direction/auc"]["h1"]
    assert rep.model["horizons"]["h1"]["variance"]["crpss"] > 0  # beats the constant-variance baseline


def test_ev_price_trap_is_not_reported():
    """Predicting no change scores EV ~0.999 on price LEVELS; only delta EV may be reported."""
    train, test = _frame(seed=3), _frame(seed=4)
    base = BaselineSet.fit(train.X_raw, train.y, train.last_close, 5.0)
    zero = base.predict(test)["zero_delta"]
    price_ev = npm.explained_variance(test.last_close + test.y[:, 1], test.last_close + zero.delta["h1"])
    assert price_ev > 0.99  # the trap
    rep = evaluate(zero, Config())
    assert abs(rep.model["horizons"]["h1"]["delta"]["ev"]) < 1e-9
    assert not any("price" in k for k in rep.flat())


def test_confidence_gap_separates_signal_from_noise():
    rng = np.random.default_rng(5)
    n = 8000
    conf = rng.uniform(0, 0.5, n)
    real = (rng.uniform(size=n) < 0.5 + conf * 0.4).astype(float)  # accuracy rises with confidence
    noise = (rng.uniform(size=n) < 0.55).astype(float)
    assert confidence_gap(real, conf, np.median(conf))["verdict"] == "WORKS"
    assert confidence_gap(noise, conf, np.median(conf))["verdict"] == "NOISE"


def test_logreg_baseline_builds_lag_features_and_predicts():
    rng = np.random.default_rng(6)
    n = 5000
    steps = rng.normal(0, 20, n + 80)
    close = LC + np.cumsum(steps)
    X = np.stack([close[i:i + 60] for i in range(n)])
    future = np.stack([close[i + 60 + h - 1] for i in range(n) for h in (10, 15, 20)]).reshape(n, 3)
    y = future - X[:, -1:]
    feats = lag_features(X)
    assert feats.shape == (n, 8)
    frame = PredictionFrame(y, X[:, -1], {h: np.zeros(n) for h in HORIZONS}, {h: np.full(n, 0.5) for h in HORIZONS},
                            {h: np.ones(n) for h in HORIZONS}, SCALE, X_raw=X)
    base = BaselineSet.fit(X[:3000], y[:3000], X[:3000, -1], 5.0)
    assert "logreg_lags" in base.predict(frame)


# ------------------------------------------------------------------ the numbers the old notebooks printed
def _shrunk(frame, betas):
    """The same frame with served deltas = beta x raw (as the calibration's delta shrink does)."""
    import copy

    served = copy.deepcopy(frame)
    raw = {h: frame.delta[h].copy() for h in HORIZONS}
    served.delta = {h: betas[h] * raw[h] for h in HORIZONS}
    return served, raw


def test_direction_block_reports_the_confusion_matrix_and_every_rate():
    from neural_trade.evaluation.report import HIGHER_IS_BETTER, LOWER_IS_BETTER, direction_block

    # 6 up, 4 down; the head calls up on 3 ups and 1 down -> tp 3, fn 3, fp 1, tn 3
    labels = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1], float)
    prob = np.array([.9, .8, .7, .2, .3, .4, .6, .1, .2, .3, .99])
    mask = np.array([True] * 10 + [False])  # the last sample sits inside the deadband
    d = direction_block(labels, mask, prob)
    assert (d["tp"], d["fn"], d["fp"], d["tn"], d["n_masked"]) == (3, 3, 1, 3, 10)
    assert d["precision"] == 3 / 4 and d["recall"] == 3 / 6 and d["specificity"] == 3 / 4
    assert math.isclose(d["f1"], 2 * 3 / (2 * 3 + 1 + 3)) and math.isclose(d["bal_acc"], (0.5 + 0.75) / 2)
    assert math.isclose(d["acc"], 0.6) and math.isclose(d["pred_up_rate"], 0.4)
    # a constant baseline has an empty "beats" on these, so they are never compared
    assert not {"precision", "recall", "specificity", "f1", "tp"} & (HIGHER_IS_BETTER | LOWER_IS_BETTER)
    none_up = direction_block(labels, mask, np.full(11, 0.2))
    assert math.isnan(none_up["precision"]) and none_up["recall"] == 0.0 and none_up["specificity"] == 1.0


def test_delta_block_reports_dollar_errors_against_zero_and_the_bias():
    from neural_trade.evaluation.report import delta_block

    y = np.array([10.0, -20.0, 30.0, -40.0])
    d = np.array([5.0, -5.0, -5.0, -5.0])
    b = delta_block(y, d)
    assert math.isclose(b["rmse_zero"], math.sqrt(np.mean(y ** 2))) and math.isclose(b["mae_zero"], 25.0)
    assert math.isclose(b["rmse"], math.sqrt(np.mean((y - d) ** 2))) and math.isclose(b["mean_pred"], -2.5)
    assert math.isclose(b["mean_true"], -5.0) and b["share_pred_up"] == 0.25 and b["share_true_up"] == 0.5
    assert math.isclose(b["skill_vs_zero"], 1 - b["rmse"] ** 2 / b["rmse_zero"] ** 2)


def test_coherence_scores_the_trained_ordering_on_the_raw_heads():
    """A per-horizon shrink reorders the served magnitudes; the report must say so and score the raw heads."""
    rng = np.random.default_rng(7)
    frame = _frame(n=3000, seed=7)
    ordered = np.sort(np.abs(rng.normal(0, 50, (3000, 3))), axis=1) * np.sign(rng.normal(size=(3000, 1)))
    frame.delta = {h: ordered[:, i] for i, h in enumerate(HORIZONS)}
    betas = {"h0": 0.2, "h1": 0.02, "h2": 0.25}
    served, raw = _shrunk(frame, betas)
    rep = evaluate(served, Config(), raw_delta=raw, delta_scale=betas)
    c = rep.model["coherence"]
    assert c["mag_order_full_raw"] == 1.0 and c["mag_h0_le_h1_raw"] == 1.0
    assert c["mag_order_full"] < 0.2 and c["mag_h0_le_h1"] < 0.2          # the served (shrunk) ordering
    p = np.stack([served.prob(h) for h in HORIZONS], 1) > 0.5
    for i, h in enumerate(HORIZONS):
        assert math.isclose(c[f"delta_dir_align_{h}"], np.mean((raw[h] > 0) == p[:, i]))
    assert math.isclose(c["coherence_primary"], c["delta_dir_align_h1"])
    assert 0 <= c["delta_dir_align_indep_all"] <= min(c[f"delta_dir_align_indep_{h}"] for h in HORIZONS) + 1e-12
    # the raw heads are scored too, and the betas are recorded
    h1 = rep.model["horizons"]["h1"]
    assert math.isclose(h1["delta_raw"]["rmse"], math.sqrt(np.mean((frame.y[:, 1] - raw["h1"]) ** 2)))
    assert math.isclose(h1["delta"]["rmse"], math.sqrt(np.mean((frame.y[:, 1] - 0.02 * raw["h1"]) ** 2)))
    assert rep.meta["delta_scale"] == betas
    assert "h1/delta_raw/rmse" in rep.flat()


def test_evaluate_recovers_the_raw_heads_from_the_betas_or_estimates_the_betas():
    frame = _frame(n=2000, seed=8)
    betas = {"h0": 0.5, "h1": 0.1, "h2": 0.3}
    served, raw = _shrunk(frame, betas)
    by_beta = evaluate(served, Config(), delta_scale=betas).model
    by_raw = evaluate(served, Config(), raw_delta=raw)
    for h in HORIZONS:
        assert math.isclose(by_beta["horizons"][h]["delta_raw"]["rmse"], by_raw.model["horizons"][h]["delta_raw"]["rmse"])
        assert math.isclose(by_raw.meta["delta_scale"][h], betas[h])      # least-squares served / raw
    plain = evaluate(served, Config())
    assert "delta_raw" not in plain.model["horizons"]["h1"] and "mag_order_full_raw" not in plain.model["coherence"]


def test_a_zero_beta_is_flagged_and_the_sign_checks_use_the_raw_heads():
    frame = _frame(n=2000, seed=10)
    betas = {"h0": 0.3, "h1": 0.0, "h2": 0.3}
    served, raw = _shrunk(frame, betas)
    rep = evaluate(served, Config(), raw_delta=raw, delta_scale=betas)
    p1 = served.prob("h1") > 0.5
    assert math.isclose(rep.model["coherence"]["delta_dir_align_h1"], np.mean((raw["h1"] > 0) == p1))
    assert "beta = 0 for h1" in rep.to_markdown()


def _md_row(md: str, label: str) -> list:
    line = next(s for s in md.splitlines() if s.startswith(f"| {label} |"))
    return [c.strip() for c in line.strip("|").split("|")[1:]]


PEARSON_RAW = "corr, Pearson, raw heads (the same for served while beta > 0)"


def test_markdown_at_beta_zero_prints_the_raw_heads_correlations_not_the_constant():
    """beta = 0 serves the constant 0: its correlation is undefined, and the raw heads' is not 0 (final review,
    findings 3 and 13)."""
    import copy

    from scipy.stats import spearmanr

    from neural_trade.evaluation.report import ZERO_BETA_NA

    frame = _frame(n=3000, seed=30)
    betas = {h: 0.0 for h in HORIZONS}
    served, raw = _shrunk(frame, betas)
    served.meta["delta_raw"], served.meta["delta_scale"] = raw, betas          # as PredictionFrame.from_result does
    rep = evaluate(served, Config())
    md = rep.to_markdown()
    assert "the same raw and served" not in md and "| corr, Pearson |" not in md and "| corr, Spearman |" not in md
    pearson, spear = _md_row(md, PEARSON_RAW), _md_row(md, "corr, Spearman, raw heads")
    for i, h in enumerate(HORIZONS):
        y = frame.y[:, i]
        assert pearson[i] == f"{np.corrcoef(y, raw[h])[0, 1]:.4f}" != "0.0000"
        assert spear[i] == f"{spearmanr(y, raw[h]).correlation:.4f}"
    assert _md_row(md, "share predicted up, raw heads") == [f"{np.mean(raw[h] > 0):.4f}" for h in HORIZONS]
    assert "beta = 0 for h0, h1, h2: the served delta is 0 there" in md
    assert rep.model["horizons"]["h1"]["delta"]["corr"] == 0.0                  # the JSON keeps its fallback
    # the frame's deltas alone (no raw heads): the served rows say why they are empty
    bare = copy.deepcopy(served)
    bare.meta.pop("delta_raw")
    md2 = evaluate(bare, Config()).to_markdown()
    for label in ("corr, Pearson", "corr, Spearman", "share predicted up, served", "EV, served",
                  "skill vs zero (1 - MSE / MSE of 0), served"):
        assert _md_row(md2, label) == [ZERO_BETA_NA] * 3, label
    # beta > 0: one correlation row, the raw heads' (served = beta x raw has the same)
    pos, raw_pos = _shrunk(frame, {"h0": 0.3, "h1": 0.05, "h2": 0.4})
    rep_pos = evaluate(pos, Config(), raw_delta=raw_pos)
    row = _md_row(rep_pos.to_markdown(), PEARSON_RAW)
    assert row == [f"{rep_pos.model['horizons'][h]['delta']['corr']:.4f}" for h in HORIZONS]
    assert ZERO_BETA_NA not in rep_pos.to_markdown()


def test_markdown_coherence_does_not_score_the_ties_of_a_served_delta_of_zero():
    """|0| <= |0| holds on every bar: 1.0000 there is not coherence (final review, finding 14)."""
    from neural_trade.evaluation.report import ZERO_BETA_NA

    frame = _frame(n=3000, seed=31)
    served, raw = _shrunk(frame, {h: 0.0 for h in HORIZONS})
    rep = evaluate(served, Config(), raw_delta=raw, delta_scale={h: 0.0 for h in HORIZONS})
    c = rep.model["coherence"]
    assert c["mag_order_full"] == 1.0                                          # ties: the JSON keeps the computed value
    md = rep.to_markdown()
    for label, key in (("abs(d h0) <= abs(d h1)", "mag_h0_le_h1"), ("full chain h0 <= h1 <= h2", "mag_order_full")):
        raw_col, served_col, _ = _md_row(md, label)
        assert raw_col == f"{c[key + '_raw']:.4f}" and served_col == ZERO_BETA_NA
    assert "1.0000" not in "".join(s for s in md.splitlines() if s.startswith("| abs(d") or s.startswith("| full"))
    assert _md_row(md, "agree")[0] == f"{c['delta_dir_align_h0']:.4f}"          # the raw heads' signs
    # only h2 served nothing: the h0 / h1 check is still measured; without raw heads its sign checks are n/a
    part = {"h0": 0.3, "h1": 0.05, "h2": 0.0}
    served2, _ = _shrunk(frame, part)
    md2 = evaluate(served2, Config(), delta_scale=part).to_markdown()
    assert _md_row(md2, "abs(d h0) <= abs(d h1)")[0].startswith("0.")
    assert _md_row(md2, "abs(d h1) <= abs(d h2)")[0] == ZERO_BETA_NA
    agree = _md_row(md2, "agree")
    assert agree[2] == agree[3] == ZERO_BETA_NA and agree[0] != ZERO_BETA_NA
    assert "beta = 0 for h2:" in md2


def _coherence_lines(md: str) -> str:
    return "".join(s for s in md.splitlines() if s.startswith("| abs(d") or s.startswith("| full")
                   or s.startswith("| agree") or s.startswith("| expected if"))


def test_a_served_delta_of_zero_is_found_in_the_data_when_no_beta_is_recorded():
    """No delta_scale and no raw heads, so no beta to read: the served delta is still 0 on every sample. Its
    correlation, sign share, ordering (1.0 by ties), sign agreement (equal to its own independence value) and
    Gaussian readout were printed as measured (final review, round 2)."""
    from neural_trade.evaluation.report import GAUSS_ZERO_NA, ZERO_BETA_NA, ZERO_DELTA_NA

    frame = _frame(n=3000, seed=40)
    served, _ = _shrunk(frame, {h: 0.0 for h in HORIZONS})
    rep = evaluate(served, Config())
    assert "delta_scale" not in rep.meta and rep.meta["served_delta_zero"] == list(HORIZONS)
    md = rep.to_markdown()
    for label in ("corr, Pearson", "corr, Spearman", "share predicted up, served", "EV, served",
                  "skill vs zero (1 - MSE / MSE of 0), served", "agree", "expected if the two signs were independent"):
        cells = _md_row(md, label)
        assert set(cells) == {ZERO_DELTA_NA}, label
    for label in ("abs(d h0) <= abs(d h1)", "abs(d h1) <= abs(d h2)", "full chain h0 <= h1 <= h2"):
        served_col, realised = _md_row(md, label)
        assert served_col == ZERO_DELTA_NA and realised.startswith("0.")
    for name in ("calls up", "MCC", "AUC", "Brier", "ECE"):
        assert _md_row(md, f"Gaussian readout: {name}") == [GAUSS_ZERO_NA] * 3
    assert "1.0000" not in _coherence_lines(md) and ZERO_BETA_NA not in md     # no beta = 0 claimed: none recorded
    assert "The served delta is 0 on every sample for h0, h1, h2 (no beta = 0 recorded)" in md
    assert _md_row(md, "RMSE ($), served") == _md_row(md, "RMSE ($), zero prediction")   # real errors: kept
    # only h2 is 0: the h0 / h1 statistics are measured
    part, _ = _shrunk(frame, {"h0": 0.3, "h1": 0.05, "h2": 0.0})
    rep2 = evaluate(part, Config())
    assert rep2.meta["served_delta_zero"] == ["h2"]
    md2 = rep2.to_markdown()
    corr = _md_row(md2, "corr, Pearson")
    assert corr[2] == ZERO_DELTA_NA and corr[:2] == [f"{rep2.model['horizons'][h]['delta']['corr']:.4f}"
                                                      for h in ("h0", "h1")]
    assert _md_row(md2, "abs(d h0) <= abs(d h1)")[0].startswith("0.")
    assert _md_row(md2, "full chain h0 <= h1 <= h2")[0] == ZERO_DELTA_NA
    # every served delta varies: nothing recorded, nothing n/a
    rep3 = evaluate(_frame(n=3000, seed=41), Config())
    assert "served_delta_zero" not in rep3.meta
    assert ZERO_DELTA_NA not in rep3.to_markdown() and GAUSS_ZERO_NA not in rep3.to_markdown()


def test_the_gaussian_readout_of_a_served_delta_of_zero_is_na_and_the_raw_heads_readout_is_scored():
    """beta = 0: the served delta is 0, so its Gaussian readout is the constant 0.5 (calls up 0, MCC 0, AUC
    0.5, Brier 0.25 by construction), which the report printed as measured (final review, round 2)."""
    import copy

    from sklearn.metrics import roc_auc_score

    from neural_trade.evaluation.report import GAUSS_CONST_NA
    from neural_trade.metrics.direction_labels import direction_labels_np, gaussian_up_prob_given_move_np

    frame = _frame(n=3000, seed=42)
    betas = {h: 0.0 for h in HORIZONS}
    served, raw = _shrunk(frame, betas)
    rep = evaluate(served, Config(), raw_delta=raw, delta_scale=betas)
    md = rep.to_markdown()
    for name in ("calls up", "MCC", "AUC", "Brier", "ECE"):
        assert _md_row(md, f"Gaussian readout: {name}") == [GAUSS_CONST_NA] * 3
    g_json = rep.model["horizons"]["h1"]["gauss_direction"]
    assert g_json["auc"] == 0.5 and g_json["pred_up_rate"] == 0.0              # the JSON keeps the constant's values
    labels = direction_labels_np(frame.y, frame.last_close, rep.deadband_bps)
    auc = _md_row(md, "Gaussian readout of the raw heads: AUC")
    for i, h in enumerate(HORIZONS):
        lab, mask = labels[h]
        g = gaussian_up_prob_given_move_np(raw[h], served.variance_scaled[h], served.last_close, rep.deadband_bps,
                                           served.pred_scale)
        assert auc[i] == f"{roc_auc_score(lab[mask], g[mask]):.4f}" != "0.5000"
        assert rep.model["horizons"][h]["gauss_direction_raw"]["n_masked"] == int(mask.sum())
    assert "beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout" in md
    # the same report re-rendered from an older JSON without the raw readout: n/a, and says how to get it
    old = copy.deepcopy(rep)
    for h in HORIZONS:
        old.model["horizons"][h].pop("gauss_direction_raw")
    md_old = old.to_markdown()
    assert "Gaussian readout of the raw heads" not in md_old and "re-score it with evaluate()" in md_old
    # beta > 0: the served readout is measured and the raw readout rows are not repeated
    pos, raw_pos = _shrunk(frame, {"h0": 0.3, "h1": 0.05, "h2": 0.4})
    md_pos = evaluate(pos, Config(), raw_delta=raw_pos).to_markdown()
    assert GAUSS_CONST_NA not in md_pos and "Gaussian readout of the raw heads" not in md_pos
    assert _md_row(md_pos, "Gaussian readout: AUC")[1].startswith("0.")


def test_the_coherence_note_claims_no_served_ordering_when_no_served_delta_varies():
    frame = _frame(n=2000, seed=43)
    zero = {h: 0.0 for h in HORIZONS}
    served, raw = _shrunk(frame, zero)
    md = evaluate(served, Config(), raw_delta=raw, delta_scale=zero).to_markdown()
    assert "The served ordering mostly reflects" not in md and "there is no served ordering" in md
    pos, raw_pos = _shrunk(frame, {"h0": 0.3, "h1": 0.05, "h2": 0.4})
    md_pos = evaluate(pos, Config(), raw_delta=raw_pos).to_markdown()
    assert "The served ordering mostly reflects" in md_pos and "there is no served ordering" not in md_pos


def test_a_saved_report_re_renders_from_its_json(tmp_path):
    """EvalReport.from_json: a run's markdown can be rewritten with the current code, without evaluate()."""
    import json

    from neural_trade.evaluation.report import EvalReport

    train, test = _frame(n=2000, seed=44), _frame(n=2000, seed=45)
    betas = {"h0": 0.2, "h1": 0.0, "h2": 0.3}
    served, raw = _shrunk(test, betas)
    base = BaselineSet.fit(train.X_raw, train.y, train.last_close, 5.0)
    rep = evaluate(served, Config(), baselines=base, raw_delta=raw, delta_scale=betas)
    path = tmp_path / "eval_report_test.json"
    rep.to_json(path)
    assert EvalReport.from_json(path).to_markdown() == rep.to_markdown()
    assert EvalReport.from_json(str(path)).to_markdown() == rep.to_markdown()
    data = json.loads(rep.to_json())
    data["written_by_a_later_version"] = 1                                     # unknown keys are ignored
    again = EvalReport.from_json(json.dumps(data))
    assert again.to_markdown() == rep.to_markdown() and again.meta["delta_scale"] == betas


def test_legacy_report_keys_keep_their_meaning():
    frame = _frame(n=2000, seed=9)
    served, raw = _shrunk(frame, {"h0": 0.2, "h1": 0.02, "h2": 0.25})
    rep = evaluate(served, Config(), raw_delta=raw)
    legacy_direction = {"mcc", "auc", "brier", "ece_pos", "acc", "bal_acc", "pred_up_rate", "true_up_rate", "n_masked"}
    legacy_delta = {"rmse", "mae", "ev", "corr", "skill_vs_zero"}
    for h in HORIZONS:
        row = rep.model["horizons"][h]
        assert legacy_direction <= set(row["direction"]) and legacy_delta <= set(row["delta"])
    c = rep.model["coherence"]
    assert {"mag_order_full", "unanimity", "delta_dir_align_all", "coherence_primary"} <= set(c)
    d = np.abs(np.stack([served.delta[h] for h in HORIZONS], 1))
    assert math.isclose(c["mag_order_full"], np.mean((d[:, 0] <= d[:, 1]) & (d[:, 1] <= d[:, 2])))  # still served


def test_baseline_margins_carry_both_values_and_flag_wins_inside_the_noise():
    train, test = _frame(seed=11), _frame(seed=12)
    base = BaselineSet.fit(train.X_raw, train.y, train.last_close, 5.0)
    rep = evaluate(test, Config(), baselines=base)
    mg = rep.baseline_margins["zero_delta"]["delta/rmse"]["h1"]
    assert mg["model"] == rep.model["horizons"]["h1"]["delta"]["rmse"]
    assert mg["baseline"] == rep.baselines["zero_delta"]["horizons"]["h1"]["delta"]["rmse"]
    assert math.isclose(mg["margin"], mg["baseline"] - mg["model"]) and mg["margin"] > 0   # lower is better
    assert mg["dm_z"] > 3                                                                  # a real edge
    auc = rep.baseline_margins["class_prior"]["direction/auc"]["h1"]
    assert math.isclose(auc["margin"], auc["model"] - auc["baseline"]) and auc["dm_z"] is None  # no per-sample loss
    # a "model" that is the zero prediction plus a whisper: it beats or loses by nothing, and says so
    tiny = _frame(seed=12)
    rng = np.random.default_rng(3)
    tiny.delta = {h: rng.normal(0, 0.5, len(tiny)) for h in HORIZONS}
    tiny_rep = evaluate(tiny, Config(), baselines=base)
    z = tiny_rep.baseline_margins["zero_delta"]["delta/rmse"]
    assert all(abs(z[h]["dm_z"]) < 1.96 for h in HORIZONS)
    assert "noise (DM z" in tiny_rep.to_markdown()


def test_markdown_shows_the_classification_rates_dollar_errors_and_baseline_values():
    import re

    train, test = _frame(seed=13), _frame(seed=14)
    served, raw = _shrunk(test, {"h0": 0.3, "h1": 0.05, "h2": 0.4})
    base = BaselineSet.fit(train.X_raw, train.y, train.last_close, 5.0)
    md = evaluate(served, Config(), baselines=base, raw_delta=raw).to_markdown()
    for label in ("n scored (outside the deadband)", "true up-rate", "calls up (predicted up-rate)", "accuracy",
                  "balanced accuracy", "precision (up)", "recall / sensitivity (up)", "specificity (down)",
                  "F1 (up)", "| Brier |", "TP / FP / TN / FN", "RMSE ($), served", "RMSE ($), raw heads",
                  "RMSE ($), zero prediction", "MAE ($), zero prediction", "mean predicted ($), raw heads",
                  "mean realised ($)", "shrink beta", "raw price heads (the trained ordering)",
                  "expected if the two signs were independent", "Gaussian readout: ECE"):
        assert label in md, label
    rmse_row = next(line for line in md.splitlines() if line.startswith("| RMSE ($), served |"))
    assert re.fullmatch(r"\| RMSE \(\$\), served \|( \d+\.\d{2} \|){3}", rmse_row)   # dollars, 2 decimals
    tp_row = next(line for line in md.splitlines() if line.startswith("| TP / FP / TN / FN |"))
    assert re.search(r"\| \d+ / \d+ / \d+ / \d+ \|", tp_row)
    base_row = next(line for line in md.splitlines() if line.startswith("| logreg_lags | direction/auc |"))
    assert base_row.count(" vs ") == 3 and "beat" in base_row          # values, not only a verdict
    assert "| zero_delta | delta/ev |" not in md                         # restates the RMSE verdict
    assert "| zero_delta | delta/rmse |" in md


def test_markdown_of_an_older_report_without_the_new_fields_still_renders():
    from neural_trade.evaluation.report import EvalReport

    old_direction = {"mcc": 0.02, "auc": 0.51, "brier": 0.25, "ece_pos": 0.01, "acc": 0.51, "bal_acc": 0.51,
                     "pred_up_rate": 0.5, "true_up_rate": 0.5, "n_masked": 900}
    row = {"direction": old_direction, "gauss_direction": old_direction,
           "delta": {"rmse": 200.0, "mae": 150.0, "ev": 0.0, "corr": 0.01, "skill_vs_zero": 0.0},
           "variance": {"crps": 100.0, "nll": 6.0, "pit_ks": 0.05, "corr_var_err2_spearman": 0.2},
           "n": 1000, "n_eff": 100, "confidence_gap": {"gap": 0.0, "ci": [-0.01, 0.01], "verdict": "NOISE"}}
    rep = EvalReport("old", "test", 5.0, 1000, {"horizons": {h: row for h in HORIZONS},
                                                "coherence": {"mag_order_full": 0.07, "unanimity": 0.3,
                                                              "delta_dir_align_all": 0.2,
                                                              "coherence_primary": 0.6}},
                     baselines={"zero_delta": {"horizons": {h: {"delta": {"rmse": 201.0}} for h in HORIZONS}}},
                     beats_baseline={"zero_delta": {"delta/rmse": {h: True for h in HORIZONS}}})
    md = rep.to_markdown()
    assert "| precision (up) | n/a | n/a | n/a |" in md
    assert "200.00 vs 201.00 (+1.00, +0.50%): beats" in md


# ------------------------------------------------------------------ noise tests of the baseline margins
def test_dm_z_lag_keeps_the_newey_west_rule_of_reports_scored_before_nt127():
    """The rule before NT-127, still callable with ``lag``: overlapping h-bar targets make the loss difference an
    MA(h-1), and a Bartlett long-run variance with lag 2h reproduces the z of the reports scored with it."""
    from neural_trade.evaluation.report import DM_LAG_PER_STEP, dm_z, long_run_variance

    rng = np.random.default_rng(20)
    n, h = 8000, 15
    e = rng.normal(0, 1, n + h)
    diff = 0.02 + np.convolve(e, np.ones(h) / h, mode="valid")[:n]      # overlapping sums, a small real edge
    base, model = diff, np.zeros(n)                                      # loss_base - loss_model = diff
    lag = DM_LAG_PER_STEP * h
    z_c = diff - diff.mean()
    lrv = z_c @ z_c / n + 2 * sum((1 - k / (lag + 1)) * (z_c[k:] @ z_c[:-k]) / n for k in range(1, lag + 1))
    assert math.isclose(long_run_variance(diff, lag), lrv)
    assert math.isclose(dm_z(model, base, h, lag=lag), diff.mean() / math.sqrt(lrv / n))
    naive = diff.mean() / (diff.std(ddof=1) / math.sqrt(n))             # pretends the samples are independent
    on_n_eff = diff.mean() / (diff.std(ddof=1) / math.sqrt(n // h))     # the oldest, conservative statistic
    assert on_n_eff < dm_z(model, base, h, lag=lag) < naive
    # iid differences: the long-run variance is the plain variance, whatever the lag
    iid = rng.normal(0.05, 1, n)
    assert dm_z(np.zeros(n), iid, 1, lag=0) == pytest.approx(iid.mean() / (iid.std() / math.sqrt(n)), rel=1e-9)
    assert dm_z(np.zeros(n), iid, 10, lag=20) == pytest.approx(iid.mean() / (iid.std() / math.sqrt(n)), rel=0.1)
    # unscored bars (NaN) keep their place in time instead of pulling distant bars together
    gappy = diff.copy()
    gappy[::3] = np.nan
    ok = np.isfinite(gappy)
    zc = np.where(ok, gappy - np.nanmean(gappy), 0.0)
    m = ok.sum()
    lrv_gap = zc @ zc / m + 2 * sum((1 - k / (lag + 1)) * (zc[k:] @ zc[:-k]) / m for k in range(1, lag + 1))
    assert math.isclose(dm_z(model, gappy, h, lag=lag), np.nanmean(gappy) / math.sqrt(lrv_gap / m))
    assert dm_z(np.zeros(20), np.ones(20), 15, lag=30) is None           # < 2 non-overlapping outcomes
    assert dm_z(np.zeros(100), np.ones(100), 1, lag=2) is None           # a constant difference
    with pytest.raises(ValueError):
        dm_z(model, base, h, lag=lag, chunks=10)                         # one rule at a time


def test_dm_z_is_a_batch_means_t_test_given_on_the_normal_scale():
    """NT-127: the default rule cuts the scored bars into at most DM_CHUNKS contiguous chunks of at least DM_MIN_CHUNK
    bars; the mean difference over the standard error of the chunk means is a t on chunks - 1 degrees of freedom,
    returned as the normal z with the same two-sided p-value."""
    from scipy import stats

    from neural_trade.evaluation.report import DM_CHUNKS, dm_z
    from neural_trade.metrics.statistics import DM_MIN_CHUNK, batch_means_t, dm_chunks, t_to_normal_z

    rng = np.random.default_rng(21)
    n, h = 8000, 15
    e = rng.normal(0, 1, n + h)
    diff = 0.02 + np.convolve(e, np.ones(h) / h, mode="valid")[:n]
    K = DM_CHUNKS
    means = np.array([c.mean() for c in np.array_split(diff, K)])
    t = diff.mean() / (means.std(ddof=1) / math.sqrt(K))
    assert batch_means_t(diff, K) == pytest.approx((t, K - 1))
    p = 2 * stats.t.sf(abs(t), K - 1)                                    # the t test's two-sided p-value
    want = math.copysign(stats.norm.isf(p / 2), t)
    assert dm_z(np.zeros(n), diff, h) == pytest.approx(want, rel=1e-9)
    assert dm_z(diff, np.zeros(n), h) == pytest.approx(-want, rel=1e-9)  # the sign: > 0 when the model is better
    # |z| >= 1.96 exactly when the t test rejects at 5%
    t975 = stats.t.ppf(0.975, K - 1)
    assert t_to_normal_z(t975, K - 1) == pytest.approx(1.959964, abs=1e-6)
    assert t_to_normal_z(-t975, K - 1) == pytest.approx(-1.959964, abs=1e-6)
    assert t_to_normal_z(0.0, K - 1) == 0.0
    # a far tail keeps its order instead of overflowing to inf
    far = [t_to_normal_z(x, K - 1) for x in (1e3, 1e8, 1e40, 1e200)]
    assert all(math.isfinite(z) for z in far) and far == sorted(far) and far[0] > 8
    # unscored bars (NaN) are left out; the chunks are contiguous runs of the scored bars, in time order, and the
    # chunk floor counts scored bars: 5,333 of them make 7 chunks of at least 720
    gappy = diff.copy()
    gappy[::3] = np.nan
    kept = gappy[np.isfinite(gappy)]
    Kg = dm_chunks(kept.size, h)
    assert Kg == kept.size // DM_MIN_CHUNK == 7
    gm = np.array([c.mean() for c in np.array_split(kept, Kg)])
    tg = kept.mean() / (gm.std(ddof=1) / math.sqrt(Kg))
    assert dm_z(np.zeros(n), gappy, h) == pytest.approx(t_to_normal_z(tg, Kg - 1), rel=1e-9)
    # the number of chunks: at most DM_CHUNKS, each at least DM_MIN_CHUNK bars and one horizon long; under 2, no z
    assert (DM_CHUNKS, DM_MIN_CHUNK) == (10, 720)
    assert [dm_chunks(m, 15) for m in (100_000, 7236, 7199, 4500, 3000, 1440, 1439)] == [10, 10, 9, 6, 4, 2, 1]
    assert dm_chunks(43_200, 1440) == 10 and dm_chunks(4000, 1440) == 2  # a chunk never shorter than a horizon
    assert dm_chunks(7236, 15, chunks=5) == 5 and dm_chunks(75, 15, min_chunk=1) == 5
    assert dm_z(np.zeros(1439), diff[:1439], h) is None                  # too short for two 720-bar chunks
    t2 = batch_means_t(diff[:1440], 2)[0]
    assert dm_z(np.zeros(1440), diff[:1440], h) == pytest.approx(t_to_normal_z(t2, 1), rel=1e-9)
    # without the floor (min_chunk=1): one chunk per non-overlapping outcome when fewer outcomes than chunks
    short = diff[:75]                                                    # 5 outcomes of 15 bars
    sm = np.array([c.mean() for c in np.array_split(short, 5)])
    ts = short.mean() / (sm.std(ddof=1) / math.sqrt(5))
    assert dm_z(np.zeros(75), short, h, min_chunk=1) == pytest.approx(t_to_normal_z(ts, 4), rel=1e-9)
    assert dm_z(np.zeros(75), short, h) is None
    assert dm_z(np.zeros(n), diff, h, chunks=5) == pytest.approx(t_to_normal_z(batch_means_t(diff, 5)[0], 4))
    assert dm_z(np.zeros(20), np.ones(20), 15, min_chunk=1) is None      # < 2 non-overlapping outcomes
    assert dm_z(np.zeros(2000), np.ones(2000), 1) is None                # a constant difference
    with pytest.raises(ValueError):
        dm_z(np.zeros(n), diff, h, lag=30, min_chunk=720)                # one rule at a time


def _sv_block(rng, draws, n, h, phi_forecast=0.995):
    """``draws`` test blocks of n overlapping h-bar targets of a stochastic-volatility random walk (t5 shocks; log
    sigma a mix of AR(1) 0.99 and 0.999, sd 0.47: the bundled file's realised-volatility persistence), with the
    oracle sigma (the targets' true conditional sd), the constant sigma (their unconditional sd) and two independent
    forecasts sigma = c exp(0.25 z), z unit AR(1) ``phi_forecast``, independent of the targets."""
    from scipy.signal import lfilter

    def ar1(m, phi):
        e = rng.standard_normal((draws, m))
        x0 = rng.standard_normal(draws)
        return lfilter([math.sqrt(1 - phi * phi)], [1.0, -phi], e, axis=1, zi=(phi * x0)[:, None])[0]

    m, s0, sv = n + h + 1, 6.4e-4, 0.47
    v = sv * (math.sqrt(0.4) * ar1(m, 0.99) + math.sqrt(0.6) * ar1(m, 0.999))
    sig = s0 * np.exp(v)
    r = sig * rng.standard_t(5, (draws, m)) / math.sqrt(5 / 3)
    t = np.arange(n)
    C, V = np.cumsum(r, axis=1), np.cumsum(sig ** 2, axis=1)
    y = C[:, t + h] - C[:, t]                                            # r[t+1] + ... + r[t+h]
    oracle = np.sqrt(V[:, t + h] - V[:, t])
    const = math.sqrt(h) * s0 * math.exp(sv * sv)
    fa, fb = (const * np.exp(0.25 * ar1(n, phi_forecast)) for _ in range(2))
    return y, oracle, const, fa, fb


def test_dm_z_holds_its_size_under_persistent_volatility_and_still_finds_an_oracle_sigma():
    """NT-127 criteria 1 and 2 (seeded; the study with the other rules and settings is
    runs/impl_logs/nt-127/dm_rule_study.py, the chunk floor's check dm_floor_check.py). Two independent persistent
    variance forecasts are equally good, so a 5% test may reject in about 5% of the draws; the Bartlett lag-2h rule
    rejected in about a third of them. An oracle sigma must still beat a constant one. A shorter block (3,000 bars:
    4 chunks of 750) must hold the size too."""
    from neural_trade.evaluation.report import DM_LAG_PER_STEP, dm_z, gaussian_crps, gaussian_nll

    draws, h = 400, 15
    for n, seed in ((7236, 127), (3000, 1271)):
        y, oracle, const, fa, fb = _sv_block(np.random.default_rng(seed), draws, n, h)
        for loss in (gaussian_crps, gaussian_nll):
            d = loss(y, 0.0, fb) - loss(y, 0.0, fa)                     # base B minus model A: E[d] = 0
            z = np.array([dm_z(np.zeros(n), row, h) for row in d])
            z_old = np.array([dm_z(np.zeros(n), row, h, lag=DM_LAG_PER_STEP * h) for row in d])
            size, size_old = np.mean(np.abs(z) >= 1.96), np.mean(np.abs(z_old) >= 1.96)
            assert size <= 0.08, (n, loss.__name__, size)                # criterion 1
            assert size_old > 0.2, (n, loss.__name__, size_old)          # the defect this replaces
            if n == 7236:
                gain = loss(y, 0.0, np.full_like(y, const)) - loss(y, 0.0, oracle)
                power = np.mean([dm_z(np.zeros(n), row, h) >= 1.96 for row in gain])
                assert power >= 0.8, (loss.__name__, power)              # criterion 2


def test_block_bootstrap_metrics_reproduce_the_report_at_unit_weights():
    """With every bar once, each resampled metric equals the report's value: the bootstrap scores the same thing."""
    from neural_trade.evaluation.report import _boot_metric, block_bootstrap_counts, score_frame
    from neural_trade.metrics.direction_labels import direction_labels_np

    train, test = _frame(n=3000, seed=21), _frame(n=3000, seed=22)
    rng = np.random.default_rng(0)
    test.direction_prob = {h: np.round(test.direction_prob[h], 2) for h in HORIZONS}   # ties in P(up) and ranks
    test.variance_scaled = {h: np.round(test.variance_scaled[h], 1) + 0.05 for h in HORIZONS}
    frames = {"model": test, **BaselineSet.fit(train.X_raw, train.y, train.last_close, 5.0).predict(test)}
    labels = direction_labels_np(test.y, test.last_close, 5.0)
    ones = np.ones((1, len(test)))
    for name, fr in frames.items():
        scored = score_frame(fr, 5.0)
        for i, h in enumerate(HORIZONS):
            for group, metric in (("direction", "mcc"), ("direction", "auc"), ("direction", "bal_acc"),
                                  ("direction", "ece_pos"), ("delta", "corr"), ("delta", "ev"),
                                  ("variance", "pit_ks"), ("variance", "corr_var_err2_spearman")):
                want = scored["horizons"][h][group][metric]
                got = float(_boot_metric(fr, i, group, metric, labels, ones)[0])
                assert got == pytest.approx(want, abs=1e-9), (name, h, group, metric)
    W = block_bootstrap_counts(1000, block=80, n_boot=50, seed=rng.integers(100))
    assert W.shape == (50, 1000) and (W.sum(1) == 1000).all()
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, W[0] > 0, 0])))      # resamples are made of whole blocks
    assert runs.max() >= 80


def test_ranked_metrics_get_a_paired_bootstrap_noise_flag():
    train, test = _frame(seed=23), _frame(seed=24)
    base = BaselineSet.fit(train.X_raw, train.y, train.last_close, 5.0)
    rep = evaluate(test, Config(), baselines=base)
    auc = rep.baseline_margins["class_prior"]["direction/auc"]["h1"]
    assert auc["dm_z"] is None and auc["boot_z"] > 5 and auc["boot_se"] > 0      # a real edge (AUC ~0.75)
    for key in ("direction/mcc", "direction/bal_acc"):
        assert rep.baseline_margins["logreg_lags"][key]["h1"]["boot_se"] > 0
    # NT-446: ECE is a sum of absolute values, which the delete-a-chunk jackknife cannot test: no z, "not resolved"
    assert all(rep.baseline_margins[name]["direction/ece_pos"][h]["boot_z"] is None
               for name in ("logreg_lags", "class_prior") for h in HORIZONS)
    ece_row = next(ln for ln in rep.to_markdown().splitlines() if ln.startswith("| logreg_lags | direction/ece_pos |"))
    assert ece_row.count("not resolved (no noise test)") == len(HORIZONS) and "chunk z" not in ece_row
    assert rep.meta["noise_tests"]["dm_z"].startswith("Diebold-Mariano")
    # a model that is the logreg baseline plus a whisper: every ranked margin is inside the noise
    twin = base.predict(test)["logreg_lags"]
    twin.direction_prob = {h: np.clip(twin.prob(h) + np.random.default_rng(1).normal(0, 1e-3, len(twin)), 0, 1)
                           for h in HORIZONS}
    twin_rep = evaluate(twin, Config(), baselines=base)
    for key in ("direction/mcc", "direction/auc", "direction/bal_acc"):
        for h in HORIZONS:
            z = twin_rep.baseline_margins["logreg_lags"][key][h]["boot_z"]
            assert z is None or abs(z) < 1.96, (key, h, z)
    assert "noise (chunk z" in twin_rep.to_markdown()     # NT-446: the delete-a-chunk jackknife


def test_a_significant_loss_is_called_significantly_worse():
    train, test = _frame(seed=25), _frame(seed=26)
    base = BaselineSet.fit(train.X_raw, train.y, train.last_close, 5.0)
    worse = _frame(seed=26)
    worse.delta = {h: -2 * test.delta[h] for h in HORIZONS}              # confidently wrong prices
    rep = evaluate(worse, Config(), baselines=base)
    assert rep.baseline_margins["zero_delta"]["delta/rmse"]["h1"]["dm_z"] < -1.96
    row = next(line for line in rep.to_markdown().splitlines() if line.startswith("| zero_delta | delta/rmse |"))
    assert "does not beat, significantly worse (DM z -" in row


def test_plain_report_labels_the_frame_deltas_served_and_says_the_raw_heads_are_missing():
    rep = evaluate(_frame(n=2000, seed=27), Config())
    md = rep.to_markdown()
    assert "| RMSE ($), served |" in md and "| mean predicted ($), served |" in md
    assert "predicted ($), predicted" not in md and "), predicted |" not in md
    assert "raw_delta=" in md and "RMSE ($), raw heads" not in md


def test_a_frame_can_carry_its_raw_heads_and_betas_to_evaluate():
    frame = _frame(n=2000, seed=28)
    betas = {"h0": 0.4, "h1": 0.05, "h2": 0.3}
    served, raw = _shrunk(frame, betas)
    served.meta["delta_raw"], served.meta["delta_scale"] = raw, betas
    rep = evaluate(served, Config())
    assert rep.meta["delta_scale"] == betas
    assert math.isclose(rep.model["horizons"]["h1"]["delta_raw"]["rmse"],
                        math.sqrt(np.mean((frame.y[:, 1] - raw["h1"]) ** 2)))
    assert "mag_order_full_raw" in rep.model["coherence"]


def test_markdown_direction_table_counts_the_effective_size_of_the_scored_moves():
    frame = _frame(n=3000, seed=29)
    rep = evaluate(frame, Config())
    md = rep.to_markdown()
    row = next(line for line in md.splitlines() if line.startswith("| n_eff of the scored moves"))
    want = [rep.model["horizons"][h]["direction"]["n_masked"] // s for h, s in zip(HORIZONS, (10, 15, 20))]
    assert row == "| n_eff of the scored moves (n scored // bars ahead) | " + " | ".join(map(str, want)) + " |"
    assert "| n_eff (non-overlapping outcomes) |" not in md


# ---------------------------------------------------------------------------- NT-037 (D-026): health_block


def test_health_block_empty_without_rows():
    assert health_block([]) == {}


def test_health_block_aggregates_grad_health_and_dead_zones():
    rows = [
        {"epoch": 0, "grad_norm_max_main": 5.0, "grad_norm_max_indicator": 0.1,
         "grad_clip_steps_main": 2.0, "grad_clip_steps_indicator": 0.0, "nonfinite_grad_steps": 0.0,
         "masked_crps_loss": 1.0, "period/ma_fast": 60.0},
        {"epoch": 1, "grad_norm_max_main": 30.0, "grad_norm_max_indicator": 0.2,
         "grad_clip_steps_main": 0.0, "grad_clip_steps_indicator": 1.0, "nonfinite_grad_steps": 1.0,
         "masked_crps_loss": 0.0, "period/ma_fast": 1440.0},
    ]
    cfg = Config(GRAD_CLIP_NORM=20.0, MOMENTUM_CLIP_MIN=1.5, MOMENTUM_CLIP_MAX=1440.0)
    h = health_block(rows, cfg)
    assert h["n_epochs"] == 2
    assert h["grad_norm_max_main"] == 30.0
    assert h["grad_clip_steps_main_total"] == 2.0
    assert h["nonfinite_grad_steps_total"] == 1.0
    assert h["masked_terms_total"] == {"masked_crps_loss": 1.0}
    assert h["periods_at_bound"] == {"period/ma_fast": 1440.0}  # the LAST epoch's period, at MOMENTUM_CLIP_MAX


def test_health_block_per_epoch_carries_n_steps_and_clip_share():
    """QA repair round 1 fix 2: a per-epoch clip SHARE, from JsonlEpochLogger's n_steps."""
    rows = [
        {"epoch": 0, "n_steps": 10, "grad_clip_steps_main": 4.0, "grad_clip_steps_indicator": 0.0},
        {"epoch": 1, "n_steps": 8, "grad_clip_steps_main": 0.0, "grad_clip_steps_indicator": 2.0},
    ]
    h = health_block(rows)
    assert h["per_epoch"][0]["grad_clip_share_main"] == pytest.approx(0.4)
    assert h["per_epoch"][1]["grad_clip_share_indicator"] == pytest.approx(0.25)


def test_health_section_renders_in_the_markdown_report():
    frame = _frame(n=2000, seed=41)
    rep = evaluate(frame, Config())
    rep.health = health_block([
        {"epoch": 0, "grad_norm_max_main": 5.0, "grad_norm_max_indicator": 0.1,
         "grad_clip_steps_main": 0.0, "grad_clip_steps_indicator": 0.0, "nonfinite_grad_steps": 0.0},
    ], Config())
    md = rep.to_markdown()
    assert "## Training health" in md
    assert "Non-finite training steps" in md


def test_health_section_renders_the_per_epoch_table_and_the_numbers():
    """QA repair round 1 fix 2: an actual per-epoch table (not just the run-total summary), and
    (when present) the DIRECTION_SKIP variance share - assert the NUMBERS, not only the heading."""
    frame = _frame(n=2000, seed=42)
    rep = evaluate(frame, Config())
    rows = [
        {"epoch": 0, "n_steps": 10, "grad_norm_max_main": 5.0, "grad_norm_max_indicator": 0.1,
         "grad_clip_steps_main": 4.0, "grad_clip_steps_indicator": 0.0, "nonfinite_grad_steps": 0.0,
         "dir_n_h0": 100.0, "dir_n_h1": 90.0, "dir_n_h2": 80.0,
         "var_at_floor_h0": 3.0, "var_at_floor_h1": 0.0, "var_at_floor_h2": 0.0},
        {"epoch": 1, "n_steps": 10, "grad_norm_max_main": 6.0, "grad_norm_max_indicator": 0.2,
         "grad_clip_steps_main": 0.0, "grad_clip_steps_indicator": 0.0, "nonfinite_grad_steps": 0.0,
         "dir_n_h0": 100.0, "dir_n_h1": 90.0, "dir_n_h2": 80.0,
         "var_at_floor_h0": 0.0, "var_at_floor_h1": 0.0, "var_at_floor_h2": 0.0},
    ]
    h = health_block(rows, Config(GRAD_CLIP_NORM=20.0))
    h["direction_skip_share"] = {
        "h0": {"skip_share": 0.321, "tower_share": 0.679, "corr_skip_tower": -0.8},
        "h1": {"skip_share": 0.5, "tower_share": 0.5, "corr_skip_tower": -0.9},
        "h2": {"skip_share": 0.099, "tower_share": 0.901, "corr_skip_tower": -0.5},
    }
    rep.health = h
    md = rep.to_markdown()
    assert "## Training health" in md
    # the per-epoch table: an actual row with the actual max-norm and clip-share numbers
    assert "| 0 | 5.0000 / 0.1000 | 4.0000 / 0.0000" in md
    assert "40.0%" in md                                   # epoch 0's clip share (4/10)
    assert "100.0000 / 90.0000 / 80.0000" in md             # dir_n_h0/h1/h2, epoch 0
    assert "3.0000 / 0.0000 / 0.0000" in md                 # var_at_floor_h0/h1/h2, epoch 0
    assert "DIRECTION_SKIP" in md and "covariance share" in md
    assert "h0=0.321" in md and "h1=0.500" in md and "corr skip/tower=-0.800" in md


SHARE_ABS_TOL = 1e-6   # float32 logits: about 10x the observed absolute error of a share (1e-7)


def test_direction_skip_share_matches_a_direct_numpy_computation():
    """D-045 A4, redefined by NT-110: cov(skip_logit, logit) / var(logit) (skip_share + tower_share
    == 1), on the (already-scaled) validation block - the close-only case."""
    import numpy as np
    import tensorflow as tf

    from neural_trade.evaluation.report import direction_skip_share
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel

    # NT-202: unseeded weights made the tower share (1 - skip share) whatever the draw gave; seed 71 gives -1.1e-3, where
    # the float32 logits (error ~1e-7 on sd ~1) leave a 1.7e-5 RELATIVE error (the old rel=1e-5 failed): cancellation. Shares are compared by absolute error.
    tf.keras.utils.set_random_seed(71)
    cfg = Config(DIRECTION_SKIP=True, INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, VARIANCE_CONTEXT=False,
                 DIRECTION_SKIP_INIT="glorot", DIRECTION_SKIP_STANDARDIZE=False, DIRECTION_DEEP_ZERO_INIT=False)  # NT-323: a zero-initialised deep logit has no variance to share
    base = Models.build(cfg.MODEL_NAME, cfg)
    m = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg,
                         inputs=base.inputs, outputs=base.outputs)
    rng = np.random.default_rng(3)
    X = rng.normal(110_000.0, 500.0, size=(128, cfg.LOOKBACK)).astype(np.float32)
    lc = X[:, -1]
    x_scaled = ((X.astype(np.float64) - lc.astype(np.float64)[:, None]) / float(m.pred_scale.numpy())).astype(np.float32)
    out = direction_skip_share(m, x_scaled)
    assert set(out) == {"h0", "h1", "h2"}

    tower = base.get_layer("direction_h0_logit")
    skip = base.get_layer("direction_h0_skip")
    sub = tf.keras.Model(base.inputs, [tower.output, skip.output])
    t, s = sub.predict(x_scaled, verbose=0)
    t, s = np.asarray(t, dtype=np.float64).reshape(-1), np.asarray(s, dtype=np.float64).reshape(-1)
    logit = t + s
    var_logit = np.var(logit)
    ref_skip = float(np.cov(s, logit, ddof=0)[0, 1] / var_logit)
    ref_tower = float(np.cov(t, logit, ddof=0)[0, 1] / var_logit)
    ref_corr = float(np.corrcoef(s, t)[0, 1])
    assert out["h0"]["skip_share"] == pytest.approx(ref_skip, abs=SHARE_ABS_TOL)
    assert out["h0"]["tower_share"] == pytest.approx(ref_tower, abs=SHARE_ABS_TOL)
    assert out["h0"]["corr_skip_tower"] == pytest.approx(ref_corr, rel=1e-5)
    assert out["h0"]["skip_share"] + out["h0"]["tower_share"] == pytest.approx(1.0)


def test_direction_skip_share_matches_a_direct_numpy_computation_on_ohlcv():
    """QA repair round 2, fix A4: the OHLCV default (NT-047, [N, LOOKBACK, C], the volume channel
    on its train-fit vol_scale) through the run's real WindowNormalizer.transform, not a hand
    reconstruction - matches a direct numpy computation exactly like the close-only case."""
    import numpy as np
    import tensorflow as tf

    from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler
    from neural_trade.evaluation.report import direction_skip_share
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel

    cfg = Config(DIRECTION_SKIP=True, VARIANCE_CONTEXT=False,
                 DIRECTION_SKIP_INIT="glorot", DIRECTION_SKIP_STANDARDIZE=False, DIRECTION_DEEP_ZERO_INIT=False)  # NT-323: 5 OHLCV channels, old skip; default INPUT_SERIES: all 5 OHLCV channels
    base = Models.build(cfg.MODEL_NAME, cfg)
    m = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg,
                         inputs=base.inputs, outputs=base.outputs)

    rng = np.random.default_rng(4)
    n, c = 96, len(cfg.INPUT_SERIES)
    X_model = rng.normal(110_000.0, 500.0, size=(n, cfg.LOOKBACK, c)).astype(np.float32)
    vol_idx = cfg.INPUT_SERIES.index("volume")
    X_model[..., vol_idx] = rng.gamma(2.0, 20.0, size=(n, cfg.LOOKBACK)).astype(np.float32)
    lc = X_model[:, -1, cfg.INPUT_SERIES.index("close")]

    target_scaler = fit_target_scaler(rng.normal(0, 250.0, size=(500, 3)))
    normalizer = WindowNormalizer.fit("window_relative", X_model, target_scaler,
                                      input_series=tuple(cfg.INPUT_SERIES))
    x_scaled = normalizer.transform(X_model, lc)
    assert x_scaled.shape == X_model.shape  # still [N, LOOKBACK, C]: this is the real run shape

    out = direction_skip_share(m, x_scaled)
    assert set(out) == {"h0", "h1", "h2"}

    tower = base.get_layer("direction_h0_logit")
    skip = base.get_layer("direction_h0_skip")
    sub = tf.keras.Model(base.inputs, [tower.output, skip.output])
    t, s = sub.predict(x_scaled, verbose=0)
    t, s = np.asarray(t, dtype=np.float64).reshape(-1), np.asarray(s, dtype=np.float64).reshape(-1)
    logit = t + s
    ref_skip = float(np.cov(s, logit, ddof=0)[0, 1] / np.var(logit))
    assert out["h0"]["skip_share"] == pytest.approx(ref_skip, rel=1e-5)
    assert out["h0"]["skip_share"] + out["h0"]["tower_share"] == pytest.approx(1.0)


def test_direction_skip_share_is_empty_when_the_flag_is_off():
    from neural_trade.evaluation.report import direction_skip_share
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel

    cfg = Config(DIRECTION_SKIP=False, INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, VARIANCE_CONTEXT=False,
                 DIRECTION_SKIP_INIT="glorot", DIRECTION_SKIP_STANDARDIZE=False)
    base = Models.build(cfg.MODEL_NAME, cfg)
    m = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg,
                         inputs=base.inputs, outputs=base.outputs)
    assert direction_skip_share(m, np.zeros((4, cfg.LOOKBACK), np.float32)) == {}
