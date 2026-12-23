"""evaluate(): the evaluation protocol (plan section C2).

Every direction metric uses the neutral mask (|return| <= deadband is excluded). Reported per
horizon:

    direction        (head; temperature-calibrated when a CalibrationPipeline was fit)
                     mcc auc brier ece_pos acc bal_acc pred_up_rate true_up_rate n_masked, and the
                     confusion matrix of P(up) > 0.5 with UP as the positive class: tp fp tn fn
                     precision recall (= sensitivity) specificity f1
    gauss_direction  the same for the Gaussian readout P(up | move leaves the deadband)
    delta            rmse mae ev corr skill_vs_zero      (never price-level EV: it is ~0.999
                                                          for "no change" and says nothing)
                     rmse_zero mae_zero (predicting 0 on the same block), corr_spearman,
                     mean_pred mean_true (dollars), share_pred_up share_true_up (share of deltas > 0)
    delta_raw        the same for the raw price heads, before the calibration's delta shrink (only
                     when evaluate() is given them: ``raw_delta=``, or ``frame.meta["delta_raw"]``)
    gauss_direction_raw  the Gaussian readout of the raw price heads (with the served variance), when
                     they are known: at beta = 0 the served readout is the constant 0.5
    variance         crps nll (dollars) pit_ks corr_var_err2_spearman coverage90 width90 crpss
    confidence_gap   accuracy(high confidence) - accuracy(low confidence) with a moving-block
                     bootstrap CI (block = 80 bars); WORKS only when the CI excludes 0 and
                     the gap is at least 1 pp
    n_eff            N // horizon_steps: non-overlapping outcomes, the honest sample size

Across horizons (``coherence``; with N horizons there is one ``mag_<a>_le_<b>`` per neighbouring pair,
NT-042; the names below are the reference N = 3):

    mag_h0_le_h1 mag_h1_le_h2 mag_order_full   share of samples with |d_h0| <= |d_h1| (<= |d_h2|) on the
                                               deltas in the frame: the SERVED deltas, whose ordering
                                               after a per-horizon shrink beta mostly reflects the betas
    ..._raw                                    the same on the raw price heads, the ordering the loss
                                               trains (when the raw heads are known)
    delta_dir_align_h0/h1/h2, _all             sign(delta) agrees with calibrated P(up) > 0.5 (raw heads
                                               when known; the same as the served deltas while beta > 0)
    delta_dir_align_indep_h0/h1/h2, _all       the agreement two independent signs would show
    coherence_primary                          = delta_dir_align of the primary horizon (h1 at N = 3;
                                               core.horizons.primary_key), kept for older readers
    unanimity                                  all P(up) on the same side of 0.5

A shrink beta = 0 serves the constant 0: its correlation, sign share, magnitude ordering (1.0 by ties), sign
agreement and Gaussian readout (the constant 0.5: AUC 0.5, Brier 0.25 by construction) are not statistics of a
prediction. The JSON keeps the computed fallback values; the markdown prints ZERO_BETA_NA (GAUSS_CONST_NA) for
them. A horizon counts as such when its recorded beta is 0, or when its served delta was 0 on every sample
(``meta["served_delta_zero"]``, recorded by evaluate() also when no beta is known). Its price-head table shows
the raw heads' correlations and signs whenever the raw heads are known (served = beta x raw has the same while
beta > 0), and the direction table the raw heads' Gaussian readout where the served one is constant.

Baselines (fit on train, see evaluation.baselines) are scored with the same code.
``beats_baseline`` records, per baseline and relevant metric, whether the model is better;
``baseline_margins`` keeps both values, the margin (positive = the model is better) and a noise test
of the margin (|z| < 1.96: the win, or the loss, is inside the noise):

    dm_z        metrics that are means of a per-sample loss (rmse and skill_vs_zero: squared error,
                mae, brier, acc: error rate, crps, nll): the Diebold-Mariano z of the paired loss
                difference by batch means (NT-127): its mean over the standard error of the means of
                at most DM_CHUNKS contiguous chunks of at least DM_MIN_CHUNK scored bars, a t test on
                chunks - 1 degrees of freedom, stored as the normal z with the same p-value (None on a
                block too short for two chunks). Consecutive targets overlap for bars-ahead - 1 bars and
                volatility regimes last hundreds of bars; a Bartlett lag of 2 x bars ahead, the rule before
                NT-127, covered only the first, and a report scored with it names that rule in
                meta["noise_tests"]
    boot_z      the other ranked metrics (mcc auc bal_acc ece_pos, ev corr, pit_ks
    boot_se     corr_var_err2_spearman): since NT-446 the margin over its delete-a-chunk jackknife standard
    boot_df     error: the block is cut into the same chunks as dm_z (at most DM_CHUNKS contiguous chunks of at
                least DM_MIN_CHUNK bars), the model and the baseline are rescored with each chunk left out,
                and the margin over the jackknife se is a t on chunks - 1 degrees of freedom (boot_df),
                stored as the normal z with the same p-value; none on a block under 2 x DM_MIN_CHUNK bars.
                Before NT-446 it was a paired moving-block bootstrap of max(BLOCK, BLOCK_PER_HORIZON x the
                longest horizon) bars and BOOT_N resamples on a normal reference (meta["boot_block"]), which
                under persistent volatility rejected a true null of the var / err^2 Spearman in about 0.11 of
                the real blocks (runs/impl_logs/nt-446/interval_rule_study.md); a report scored with it names
                that rule in meta["noise_tests"]. A z, not a percentile interval: ECE and PIT KS are biased
                upward in subsamples, which shifts a percentile interval but hardly changes the spread.

The markdown verdict: "beats" / "does not beat" (the point values), then "noise" when |z| < 1.96,
"significantly worse" when the model loses with z <= -1.96, or "not resolved" when the report has noise tests but
this cell got no z (a block too short for two chunks).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.special import ndtr
from scipy.stats import spearmanr

from neural_trade.core.horizons import REFERENCE_HORIZONS, keys_of, primary_index, primary_key
from neural_trade.evaluation.frame import HORIZONS, PredictionFrame  # noqa: F401  (HORIZONS re-exported)
from neural_trade.evaluation import unsigned as _unsigned
from neural_trade.metrics import numpy_metrics as npm
from neural_trade.metrics.direction_labels import direction_labels_np, gaussian_up_prob_given_move_np
from neural_trade.metrics.statistics import BLOCK, BLOCK_PER_HORIZON, BOOT_N, DM_CHUNKS, DM_MIN_CHUNK, Z95, auc_score
from neural_trade.metrics.statistics import chunk_jackknife_weights, jackknife_se, t_to_normal_z, time_chunks
from neural_trade.metrics.statistics import block_bootstrap_counts, bootstrap_block, dm_z  # noqa: F401  (re-exported)
from neural_trade.metrics.statistics import DM_LAG_PER_STEP, long_run_variance  # noqa: F401  (re-exported: callers used them here)
from neural_trade.metrics.statistics import ties, w_group_midranks, w_pearson, w_spearman
from neural_trade.metrics.statistics import short_block_note

# precision / recall / specificity / f1 are deliberately NOT here: a constant baseline (class_prior
# calls one side only) has recall 0 or 1 and an undefined precision, so a "beats" on them is empty.
HIGHER_IS_BETTER = {"mcc", "auc", "acc", "bal_acc", "ev", "corr", "skill_vs_zero", "corr_var_err2_spearman", "crpss"}
LOWER_IS_BETTER = {"brier", "ece_pos", "rmse", "mae", "crps", "nll", "pit_ks"}
DOLLAR_METRICS = {"rmse", "mae", "crps", "rmse_zero", "mae_zero", "mean_pred", "mean_true", "width90"}
# BLOCK, Z95, DM_CHUNKS, DM_MIN_CHUNK, BOOT_N: the shared statistics module (neural_trade.metrics.statistics,
# NT-027) is their one home now; kept as names here since NOISE_TESTS below and confidence_gap's
# default read them under these names.
#: The noise tests a report is scored with, written into its meta["noise_tests"]: the markdown and the baseline
#: table name a report's tests from there, so a report scored with an older rule keeps that rule's name (NT-127).
NOISE_TESTS = {"dm_z": f"Diebold-Mariano, batch means: the mean loss difference over the standard error of the "
                       f"means of at most {DM_CHUNKS} contiguous chunks of at least {DM_MIN_CHUNK} scored bars, a t test "
                       "on chunks - 1 degrees of freedom, shown as the normal z with the same p-value (no z on a block "
                       f"under {2 * DM_MIN_CHUNK} bars). On a short block \"noise\" is weak evidence: an oracle sigma "
                       "against a constant one is told apart in 0.12 of the draws at 1,500 bars, 0.52 at 3,000 and "
                       "0.86 at 4,500 (runs/impl_logs/nt-127/dm_floor_check.md)",
               "boot_z": f"paired delete-a-chunk jackknife: the block cut into at most {DM_CHUNKS} contiguous chunks of "
                         f"at least {DM_MIN_CHUNK} bars, the model and the baseline rescored with each chunk left out, "
                         "margin / its jackknife standard error as a t on chunks - 1 degrees of freedom, shown as the "
                         f"normal z with the same p-value (no z on a block under {2 * DM_MIN_CHUNK} bars; none for ECE, a "
                         "sum of absolute values, which the jackknife cannot test). It has less power than the "
                         "bootstrap it replaced: NT-446's simulation tells a real margin apart in 0.16 of the draws "
                         "instead of 0.735 for Spearman at 1,500 bars, and 0.16 instead of 0.90 for PIT KS at 7,236"}
#: The rule of the ranked metrics before NT-446 (moving-block bootstrap on a normal reference): the name a report
#: scored with it carries in meta["noise_tests"]["boot_z"] (kept here for tests and re-scoring).
BOOT_Z_MBB_RULE = (f"paired moving-block bootstrap, block max({BLOCK}, {BLOCK_PER_HORIZON} x the longest horizon) bars, "
                   f"{BOOT_N} resamples: margin / its bootstrap standard error")
#: A cell of a report with noise tests that got no z (NT-446 (6)): it must not read like an established win.
NOT_RESOLVED_CELL = ", not resolved (no noise test)"
#: NT-446: the ranked metrics the delete-a-chunk jackknife cannot test, so their cells read "not resolved". ECE is a sum
#: of absolute bin deviations: when the model and a baseline sit on the same side of every bin's up-rate in every
#: leave-a-chunk-out rescoring, the margin does not move and its jackknife se is 0 (z +10.8 on class_prior h0 of run
#: 20261202T223511Z, against +0.8 under the bootstrap: runs/impl_logs/nt-446/rescore_boot_latest.md).
JACKKNIFE_UNTESTED = frozenset({"ece_pos"})
#: NT-446 (5): what a "noise" verdict is worth on a short block (runs/impl_logs/nt-127/dm_floor_check.md).
WEAK_EVIDENCE = ("On a short block \"noise\" is weak evidence: an oracle sigma is told apart from a constant one in 0.12 "
                 "of 1,500-bar blocks and 0.52 of 3,000-bar ones (runs/impl_logs/nt-127/dm_floor_check.md).")
#: (meta["noise_tests"] key, the markdown's name for its z, the metrics it tests)
NOISE_TEST_CELLS = (("dm_z", "DM z", "the per-sample loss difference of RMSE and skill, MAE, Brier, accuracy, CRPS, NLL"),
                    ("boot_z", "boot z", "MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman"))

# Baseline rows that only restate the RMSE verdict for a constant prediction (its EV and corr are 0 and
# its skill is a monotone function of its RMSE): left out of the markdown, kept in beats_baseline.
RESTATED_BASELINE_ROWS = {("zero_delta", "delta/ev"), ("zero_delta", "delta/corr"), ("zero_delta", "delta/skill_vs_zero"),
                          ("mean_delta", "delta/ev"), ("mean_delta", "delta/corr"),
                          ("mean_delta", "delta/skill_vs_zero")}
BASELINE_ORDER = ("logreg_lags", "contrarian", "class_prior", "zero_delta", "mean_delta", "const_var", "rv_gauss", "har")
#: Baselines scored on the variance head with the CRPSS against const_var too, and the ones whose
#: network-minus-baseline gaps the scorer writes as flat keys (NT-309).
VARIANCE_REFERENCES = ("rv_gauss", "har")
# A served delta of beta x raw with beta = 0 is the constant 0: it has no correlation, no sign and no magnitude
# ordering (|0| <= |0| holds on every bar by ties). Statistics of it print this instead of the 0.0 / 1.0 fallback.
ZERO_BETA_NA = "n/a (beta = 0: served delta is 0)"
# The Gaussian readout P(up | the move leaves the deadband) of a delta of 0 is 0.5 on every bar: it calls up on no
# bar and has AUC 0.5, Brier 0.25 and the constant-0.5 ECE by construction.
GAUSS_CONST_NA = "n/a (beta = 0: readout is the constant 0.5)"
# The keys those two rules cover (the markdown's n/a cells; the control panel imports them, NT-034): the served
# delta's statistics a constant 0 does not have, and the Gaussian readout's rows that a constant 0.5 fixes.
SERVED_DELTA_NA_KEYS = ("skill_vs_zero", "ev", "corr", "corr_spearman", "share_pred_up")
GAUSS_CONST_ROWS = (("calls up", "pred_up_rate"), ("MCC", "mcc"), ("AUC", "auc"), ("Brier", "brier"), ("ECE", "ece_pos"))
GAUSS_CONST_NA_KEYS = tuple(key for _, key in GAUSS_CONST_ROWS)
SERVED_ZERO_NA = ZERO_BETA_NA          # alias: both names are imported
# the same, for a served delta found 0 on every sample with no beta = 0 recorded
ZERO_DELTA_NA = "n/a (served delta is 0)"
GAUSS_ZERO_NA = "n/a (served delta is 0: readout is the constant 0.5)"
def mag_checks(keys=REFERENCE_HORIZONS):
    """(label, coherence key, horizons involved) of the magnitude-ordering checks for these horizon keys:
    one per neighbouring pair, then the full chain (NT-042). The reference three give ``MAG_CHECKS``."""
    keys = tuple(keys)
    out = [(f"abs(d {a}) <= abs(d {b})", f"mag_{a}_le_{b}", (a, b)) for a, b in zip(keys, keys[1:])]
    out.append((f"full chain {' <= '.join(keys)}", "mag_order_full", keys))
    return tuple(out)


MAG_CHECKS = mag_checks()


def _count_word(n: int) -> str:
    return {2: "two", 3: "three", 4: "four", 5: "five"}.get(int(n), str(n))


def _ratio(num, den) -> float:
    return float(num) / float(den) if den else float("nan")


def direction_block(labels, mask, prob) -> Dict[str, float]:
    t, p = labels[mask], np.asarray(prob)[mask]
    pb, up = p > 0.5, t > 0.5
    tp, tn = int(np.sum(pb & up)), int(np.sum(~pb & ~up))
    fp, fn = int(np.sum(pb & ~up)), int(np.sum(~pb & up))
    sens, spec = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    rates = [v for v in (sens, spec) if math.isfinite(v)]
    return {
        "mcc": npm.mcc(t, p), "auc": auc_score(t, p), "brier": npm.brier(t, p), "ece_pos": npm.ece_pos(t, p),
        "acc": npm.direction_accuracy(t, p), "bal_acc": float(np.mean(rates)) if rates else float("nan"),
        "pred_up_rate": float(pb.mean()) if len(pb) else float("nan"),
        "true_up_rate": float(t.mean()) if len(t) else float("nan"), "n_masked": int(mask.sum()),
        "precision": _ratio(tp, tp + fp), "recall": sens, "specificity": spec,
        "f1": _ratio(2 * tp, 2 * tp + fp + fn), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def _spearman(a, b) -> float:
    """Rank correlation; 0.0 when either side is constant (like numpy_metrics.corr)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    return float(spearmanr(a, b).correlation)


def delta_block(y, delta) -> Dict[str, float]:
    y, delta = np.asarray(y, float), np.asarray(delta, float)
    mse = float(np.mean((y - delta) ** 2))
    mse0 = float(np.mean(y ** 2))
    return {"rmse": math.sqrt(mse), "mae": float(np.mean(np.abs(y - delta))),
            "ev": npm.explained_variance(y, delta), "corr": npm.corr(y, delta),
            "skill_vs_zero": 1.0 - mse / mse0 if mse0 > 0 else float("nan"),
            "rmse_zero": math.sqrt(mse0), "mae_zero": float(np.mean(np.abs(y))),
            "corr_spearman": _spearman(y, delta),
            "mean_pred": float(np.mean(delta)), "mean_true": float(np.mean(y)),
            "share_pred_up": float(np.mean(delta > 0)), "share_true_up": float(np.mean(y > 0))}


def gaussian_crps(y, mu, sigma):
    """Closed-form CRPS of N(mu, sigma^2) at y (same units as y)."""
    s = np.maximum(sigma, 1e-12)
    z = (y - mu) / s
    return s * (z * (2 * ndtr(z) - 1) + 2 * np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))


def gaussian_nll(y, mu, sigma):
    """Per-sample negative log-likelihood of N(mu, sigma^2) at y (sigma in the units of y)."""
    s = np.maximum(sigma, 1e-12)
    return 0.5 * np.log(2 * math.pi * s ** 2) + (y - mu) ** 2 / (2 * s ** 2)


def variance_block(y, mu, sigma, interval=None) -> Dict[str, float]:
    s = np.maximum(sigma, 1e-12)
    err2 = (y - mu) ** 2
    out = {
        "crps": float(np.mean(gaussian_crps(y, mu, s))),
        "nll": float(np.mean(gaussian_nll(y, mu, s))),
        "pit_ks": npm.pit_ks(y, mu, variance=s ** 2),
        # (0.0 when either side is constant: e.g. a constant-variance baseline, or zero served deltas)
        "corr_var_err2_spearman": (float(spearmanr(s ** 2, err2).correlation)
                                   if np.ptp(s ** 2) > 0 and np.ptp(err2) > 0 else 0.0),
        "sigma_dispersion": float(np.std(s) / np.mean(s)) if np.mean(s) > 0 else 0.0,
    }
    if interval is not None:
        lo, hi = (np.asarray(interval[0], float), np.asarray(interval[1], float))
        out["coverage90"] = float(np.mean((y >= lo) & (y <= hi)))
        out["width90"] = float(np.mean(hi - lo))
    return out


def confidence_gap(correct, confidence, threshold, *, block=BLOCK, n_boot=1000, seed=0) -> Dict[str, Any]:
    """accuracy(conf > threshold) - accuracy(conf <= threshold), moving-block bootstrap 95% CI."""
    correct = np.asarray(correct, dtype=float)
    hi = np.asarray(confidence) > threshold
    n = len(correct)
    if n < 2 * block or hi.all() or (~hi).all():
        return {"gap": float("nan"), "ci": [float("nan"), float("nan")], "verdict": "INSUFFICIENT",
                "threshold": float(threshold)}
    gap = correct[hi].mean() - correct[~hi].mean()
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    c, h = correct[idx], hi[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        gaps = (c * h).sum(1) / h.sum(1) - (c * ~h).sum(1) / (~h).sum(1)
    lo, up = np.nanpercentile(gaps, [2.5, 97.5])
    if lo > 0 and gap >= 0.01:
        verdict = "WORKS"
    elif up < 0 and gap <= -0.01:
        verdict = "INVERTED"
    else:
        verdict = "NOISE"
    return {"gap": float(gap), "ci": [float(lo), float(up)], "verdict": verdict, "threshold": float(threshold),
            "acc_high": float(correct[hi].mean()), "acc_low": float(correct[~hi].mean()), "n_high": int(hi.sum())}


def _delta_dict(delta, n: int) -> Dict[str, np.ndarray]:
    return {h: np.asarray(delta[h], dtype=float).reshape(-1)[:n] for h in keys_of(delta)}


def magnitude_ordering(d: np.ndarray):
    """(share |d0| <= |d1|, ..., share |d_{H-2}| <= |d_{H-1}|, share of the full chain) for an [N, H]
    array: one share per neighbouring pair, then the chain (H = 3: the reference three numbers)."""
    a = np.abs(np.asarray(d, float))
    le = [a[:, i] <= a[:, i + 1] for i in range(a.shape[1] - 1)]
    full = np.logical_and.reduce(le) if le else np.ones(len(a), bool)
    return tuple(float(x.mean()) for x in le) + (float(full.mean()),)


def independent_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Share of rows where the boolean [N, k] arrays ``a`` and ``b`` agree on every column, expected if the
    rows of ``a`` and ``b`` were paired at random: the sum over the 2^k patterns of P_a(pattern) P_b(pattern)."""
    from itertools import product

    a, b = np.asarray(a, bool), np.asarray(b, bool)
    total = 0.0
    for pattern in product((False, True), repeat=a.shape[1]):
        pat = np.array(pattern)
        total += float((a == pat).all(1).mean()) * float((b == pat).all(1).mean())
    return total


def coherence_block(frame: PredictionFrame, raw_delta: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, float]:
    """Cross-horizon checks over the frame's N horizons (NT-042). ``raw_delta``: the price heads before the
    calibration's delta shrink."""
    keys = frame.horizons
    pair_keys = [key for _label, key, _inv in mag_checks(keys)[:-1]]
    served = np.stack([frame.delta[h] for h in keys], 1)
    raw = None if raw_delta is None else np.stack([_delta_dict(raw_delta, len(frame))[h] for h in keys], 1)
    p = np.stack([frame.prob(h) for h in keys], 1)
    head_up = p > 0.5
    delta_up = (raw if raw is not None else served) > 0  # a positive shrink keeps the sign; beta = 0 would not
    agree = head_up == delta_up
    shares = magnitude_ordering(served)
    out = {
        "mag_order_full": shares[-1],
        "unanimity": float(np.mean(head_up.all(1) | (~head_up).all(1))),
        "delta_dir_align_all": float(np.mean(agree.all(1))),
        "coherence_primary": float(np.mean(agree[:, primary_index(len(keys))])),
    }
    out.update(zip(pair_keys, shares[:-1]))
    for i, h in enumerate(keys):
        out[f"delta_dir_align_{h}"] = float(np.mean(agree[:, i]))
    for i, h in enumerate(keys):
        pd_, ph = float(delta_up[:, i].mean()), float(head_up[:, i].mean())
        out[f"delta_dir_align_indep_{h}"] = pd_ * ph + (1 - pd_) * (1 - ph)
    out["delta_dir_align_indep_all"] = independent_agreement(delta_up, head_up)
    if raw is not None:
        rshares = magnitude_ordering(raw)
        out.update({f"{k}_raw": v for k, v in zip(pair_keys, rshares[:-1])})
        out["mag_order_full_raw"] = rshares[-1]
    return out


def score_frame(frame: PredictionFrame, deadband_bps: float, conf_threshold=None, *,
                raw_delta: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Any]:
    labels = direction_labels_np(frame.y, frame.last_close, deadband_bps)
    labels0 = direction_labels_np(frame.y, frame.last_close, 0.0)   # NT-309: no deadband mask (exact zero moves only)
    raw = None if raw_delta is None else _delta_dict(raw_delta, len(frame))
    out: Dict[str, Any] = {"horizons": {}, "coherence": coherence_block(frame, raw)}
    for i, h in enumerate(frame.horizons):
        lab, mask = labels[h]
        yt = frame.y[:, i]
        prob = frame.prob(h)
        gauss = frame.gauss_prob(h, deadband_bps)
        row = {
            "direction": direction_block(lab, mask, prob),
            "gauss_direction": direction_block(lab, mask, gauss),
            "delta": delta_block(yt, frame.delta[h]),
            "variance": variance_block(yt, frame.delta[h], frame.sigma(h),
                                       frame.intervals.get(h) if frame.intervals else None),
            "n": len(frame), "n_eff": len(frame) // max(1, int(frame.horizon_steps[i])),
        }
        if raw is not None:
            row["delta_raw"] = delta_block(yt, raw[h])
            row["gauss_direction_raw"] = direction_block(lab, mask, gaussian_up_prob_given_move_np(
                raw[h], frame.variance_scaled[h], frame.last_close, deadband_bps, frame.pred_scale))
        lab0, mask0 = labels0[h]
        row["direction"]["auc_unmasked"] = auc_score(lab0[mask0], np.asarray(prob)[mask0])
        conf = np.abs(prob - 0.5)
        thr = (conf_threshold or {}).get(h, float(np.median(conf[mask]))) if mask.any() else 0.0
        correct = ((prob > 0.5) == (lab > 0.5)).astype(float)
        row["confidence_gap"] = confidence_gap(correct[mask], conf[mask], thr,
                                                block=bootstrap_block(frame.horizon_steps[i]))
        row["confidence_gap"]["threshold_source"] = "cal" if conf_threshold else "self"
        out["horizons"][h] = row
    return out


# ------------------------------------------------------------------ paired loss differences (baselines)
def _sample_loss(frame: PredictionFrame, i: int, group: str, metric: str, labels) -> Optional[np.ndarray]:
    """Per-sample loss whose mean orders the model and a baseline like ``metric`` does (None: no such loss).

    One value per bar; direction losses are NaN inside the deadband (unscored), so the array keeps time."""
    h = frame.horizons[i]
    y = frame.y[:, i]
    if group == "delta" and metric in ("rmse", "skill_vs_zero"):
        return (y - frame.delta[h]) ** 2
    if group == "delta" and metric == "mae":
        return np.abs(y - frame.delta[h])
    if group == "direction" and metric in ("brier", "acc"):
        lab, mask = labels[h]
        p = np.asarray(frame.prob(h), float)
        loss = (p - lab) ** 2 if metric == "brier" else ((p > 0.5) != (lab > 0.5)).astype(float)
        return np.where(mask, loss, np.nan)
    if group == "variance" and metric in ("crps", "nll"):
        fn = gaussian_crps if metric == "crps" else gaussian_nll
        return fn(y, frame.delta[h], np.maximum(frame.sigma(h), 1e-12))
    return None


def _boot_metric(frame: PredictionFrame, i: int, group: str, metric: str, labels, W: np.ndarray):
    """``metric`` of ``frame`` on every bootstrap resample (rows of W), computed like the report computes it
    (with W = 1 it equals the report's value); None for metrics without a bootstrap here."""
    h = frame.horizons[i]
    y = frame.y[:, i]
    if group == "direction" and metric in ("mcc", "auc", "bal_acc", "ece_pos"):
        lab, mask = labels[h]
        p = np.asarray(frame.prob(h), float)
        Wm = W * mask
        up = lab > 0.5
        if metric == "ece_pos":
            pc = np.clip(p, 0.0, 1.0)
            idx = np.clip(np.floor(pc * 10).astype(int), 0, 9)
            onehot = (idx[:, None] == np.arange(10)) * (up.astype(float) - pc)[:, None]
            return np.abs(Wm @ onehot).sum(1) / Wm.sum(1)
        if metric == "auc":  # Mann-Whitney U on the mid-ranks of P(up) among the scored bars of each resample
            npos, nneg = Wm @ up, Wm @ ~up
            order, starts, _ = ties(p)
            _, mid = w_group_midranks(Wm, starts, order)
            gpos = np.add.reduceat(np.take(Wm * up, order, axis=1), starts, axis=1)
            u = (gpos * mid).sum(1) - npos * (npos + 1.0) / 2.0
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where((npos > 0) & (nneg > 0), u / (npos * nneg), np.nan)
        pb = p > 0.5
        tp, tn = Wm @ (pb & up), Wm @ (~pb & ~up)
        fp, fn = Wm @ (pb & ~up), Wm @ (~pb & up)
        if metric == "mcc":
            den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(den > 0, (tp * tn - fp * fn) / np.sqrt(np.where(den > 0, den, 1.0)), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            sens, spec = tp / (tp + fn), tn / (tn + fp)
        return np.where(np.isfinite(sens) & np.isfinite(spec), (sens + spec) / 2.0,
                        np.where(np.isfinite(sens), sens, spec))
    if group == "delta" and metric in ("corr", "ev"):
        d = np.asarray(frame.delta[h], float)
        if metric == "corr":
            return np.zeros(len(W)) if np.ptp(d) == 0 or np.ptp(y) == 0 else w_pearson(W, y, d)
        sw = W.sum(1)
        e, yc = y - d, y - y.mean()
        e = e - e.mean()
        ve = (W @ (e * e)) / sw - ((W @ e) / sw) ** 2
        vy = (W @ (yc * yc)) / sw - ((W @ yc) / sw) ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            return 1.0 - ve / vy
    if group == "variance" and metric in ("pit_ks", "corr_var_err2_spearman"):
        s = np.maximum(frame.sigma(h), 1e-12)
        mu = frame.delta[h]
        if metric == "pit_ks":
            u = ndtr((y - mu) / np.sqrt(np.maximum(s ** 2, 1e-12)))
            order = np.argsort(u, kind="mergesort")
            us, Ws = u[order], np.take(W, order, axis=1)
            sw = Ws.sum(1)[:, None]
            after = np.cumsum(Ws, axis=1) / sw
            return np.maximum((after - us).max(1), (us - after + Ws / sw).max(1))
        v, err2 = s ** 2, (y - mu) ** 2
        return np.zeros(len(W)) if np.ptp(v) == 0 or np.ptp(err2) == 0 else w_spearman(W, v, err2)
    return None


def _boot_margin(metric: str, bm: np.ndarray, bb: np.ndarray, margin) -> Dict[str, Any]:
    """The margin's bootstrap standard error and z (margin / se) from paired resampled metric values: the rule
    before NT-446 (moving-block resamples, normal reference); kept for re-scoring a report scored with it."""
    diffs = (bm - bb) if metric in HIGHER_IS_BETTER else (bb - bm)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) < 20 or margin is None or not math.isfinite(margin):
        return {}
    se = float(diffs.std(ddof=1))
    return {"boot_se": se, "boot_z": float(margin / se) if se > 0 else None}


def _jackknife_margin(metric: str, bm: np.ndarray, bb: np.ndarray, margin) -> Dict[str, Any]:
    """NT-446: the margin's delete-a-chunk jackknife standard error from the paired metric values with each chunk
    left out (rows of ``chunk_jackknife_weights``), and its z: margin / se is a t on chunks - 1 degrees of freedom,
    stored as the normal z with the same two-sided p-value (``t_to_normal_z``), so |z| >= 1.96 keeps meaning p <= 0.05.
    Empty when the margin is not finite; boot_z None when the se is 0 or fewer than two chunks are finite."""
    if margin is None or not math.isfinite(margin):
        return {}
    diffs = (bm - bb) if metric in HIGHER_IS_BETTER else (bb - bm)
    se, df = jackknife_se(diffs)
    if df < 1 or not math.isfinite(se):
        return {"boot_z": None}
    z = t_to_normal_z(margin / se, df) if se > 0 else None
    return {"boot_se": se, "boot_df": int(df), "boot_z": None if z is None else float(z)}


def baseline_margin(metric: str, m, b) -> Dict[str, Any]:
    finite = m is not None and b is not None and math.isfinite(m) and math.isfinite(b)
    out: Dict[str, Any] = {"model": m, "baseline": b,
                           "margin": ((m - b) if metric in HIGHER_IS_BETTER else (b - m)) if finite else float("nan")}
    if metric in DOLLAR_METRICS and finite and b != 0:
        out["margin_pct"] = 100.0 * out["margin"] / abs(b)
    return out


def health_block(rows: List[Dict[str, Any]], config=None) -> Dict[str, Any]:
    """Per-run gradient/stability health from ``metrics.jsonl`` rows (D-026, NT-037).

    Aggregates the per-epoch health numbers ``CustomTrainModel``/``JsonlEpochLogger`` write: the
    per-group pre-clip gradient norm maximum and clip-step counts (train only), the non-finite
    step count, the dead-zone counters (direction sample counts per horizon, variance-at-floor
    counts) and the per-term non-finite mask counters (``masked_*``, NT-036). ``config``, if
    given, supplies ``GRAD_CLIP_NORM`` and the learned-period bounds so the report can flag a
    period sitting at its bound. An empty/missing ``rows`` returns ``{}`` (no health section).
    """
    if not rows:
        return {}

    def _col(key):
        return [r[key] for r in rows if r.get(key) is not None]

    def _sum(key):
        vals = _col(key)
        return float(sum(vals)) if vals else None

    def _max(key):
        vals = _col(key)
        return float(max(vals)) if vals else None

    def _share(num, den):
        return float(num) / float(den) if num is not None and den else None

    # the horizons the rows carry dir_n_* / var_at_floor_* for (the reference three for a row without
    # them, as before NT-042)
    import re as _re
    found = {k.rsplit("_", 1)[1] for r in rows for k in r
             if _re.fullmatch(r"(dir_n|var_at_floor)_h\d+", str(k))}
    hkeys = keys_of(dict.fromkeys(found)) if found else REFERENCE_HORIZONS
    per_epoch = [{
        "epoch": r.get("epoch"),
        "n_steps": r.get("n_steps"),
        "grad_norm_max_main": r.get("grad_norm_max_main"),
        "grad_norm_max_indicator": r.get("grad_norm_max_indicator"),
        "grad_clip_steps_main": r.get("grad_clip_steps_main"),
        "grad_clip_steps_indicator": r.get("grad_clip_steps_indicator"),
        "grad_clip_share_main": _share(r.get("grad_clip_steps_main"), r.get("n_steps")),
        "grad_clip_share_indicator": _share(r.get("grad_clip_steps_indicator"), r.get("n_steps")),
        "nonfinite_grad_steps": r.get("nonfinite_grad_steps"),
        **{f"dir_n_{h}": r.get(f"dir_n_{h}") for h in hkeys},
        **{f"var_at_floor_{h}": r.get(f"var_at_floor_{h}") for h in hkeys},
    } for r in rows]

    masked: Dict[str, float] = {}
    for r in rows:
        for k, v in r.items():
            if k.startswith("masked_") and v:
                masked[k] = masked.get(k, 0.0) + float(v)

    periods_at_bound: Dict[str, float] = {}
    if config is not None and rows:
        lo = float(getattr(config, "MOMENTUM_CLIP_MIN", 0.0))
        hi = float(getattr(config, "momentum_clip_max", None) or getattr(config, "MOMENTUM_CLIP_MAX", None) or 1e9)
        tol = 1e-3
        for k, v in rows[-1].items():
            if k.startswith("period/") and v is not None:
                if abs(v - lo) <= tol * max(abs(lo), 1.0) or abs(v - hi) <= tol * max(abs(hi), 1.0):
                    periods_at_bound[k] = v

    # NT-333: the thresholds file the run's training monitor read (Config.MONITOR_THRESHOLDS: a version or a path;
    # a stored config without the key reads as v1), for the caption of the alarms section
    thresholds = getattr(config, "MONITOR_THRESHOLDS", None) if config is not None else None
    if thresholds is not None:
        from neural_trade.core.config import MONITOR_THRESHOLDS_FILES
        thresholds_file = MONITOR_THRESHOLDS_FILES.get(str(thresholds), str(thresholds))
    else:
        thresholds_file = None

    return {
        "n_epochs": len(rows),
        "grad_norm_max_main": _max("grad_norm_max_main"),
        "grad_norm_max_indicator": _max("grad_norm_max_indicator"),
        "grad_clip_norm": float(getattr(config, "GRAD_CLIP_NORM", 0.0) or 0.0) if config is not None else None,
        "grad_clip_steps_main_total": _sum("grad_clip_steps_main"),
        "grad_clip_steps_indicator_total": _sum("grad_clip_steps_indicator"),
        "nonfinite_grad_steps_total": _sum("nonfinite_grad_steps"),
        "masked_terms_total": masked,
        "periods_at_bound": periods_at_bound,
        "per_epoch": per_epoch,
        "monitor_thresholds_file": thresholds_file,
    }


def direction_skip_share(model, x_scaled: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Each direction head's logit covariance decomposition between the DIRECTION_SKIP linear path
    and the deep tower path (NT-037, D-045 recommendation A4; redefined by NT-110), on ``x_scaled``
    (the validation block, already through the model's actual fitted input transform - QA repair
    round 2: the caller passes ``result.normalizer.transform(val["X_model"], val["last_close"])``,
    the same ``data.scaling.WindowNormalizer`` the run trained on, so this works for the OHLCV
    default (``Config.INPUT_SERIES``, NT-047: ``[N, LOOKBACK, C]``, the volume channel on its
    train-fit ``vol_scale``) exactly as for a legacy close-only run (``[N, LOOKBACK]``)).

    A thin wrapper around :func:`neural_trade.models.direction_diagnostics
    .direction_skip_covariance_share` (NT-110: one implementation): unwraps
    ``CustomTrainModel.base_model`` and never raises (a report is worth more without this number
    than not at all). Returns ``{}`` when ``Config.DIRECTION_SKIP`` is off or the model has no such
    named sub-layers (an older run, or an architecture without a skip path); otherwise
    ``{horizon: {"skip_share": .., "tower_share": .., "corr_skip_tower": ..}}`` - ``skip_share +
    tower_share == 1`` (NT-110: ``var(skip) / var(skip + tower)`` alone is not bounded by 1 once the
    two paths are correlated, which they were found to be on a real run, corr -0.76 to -0.92).
    """
    cfg = getattr(model, "config", None)
    if not bool(getattr(cfg, "DIRECTION_SKIP", False)):
        return {}
    base = getattr(model, "base_model", None)
    if base is None or len(x_scaled) == 0:
        return {}
    try:
        from neural_trade.models.direction_diagnostics import direction_skip_covariance_share

        return direction_skip_covariance_share(base, np.asarray(x_scaled, dtype=np.float32))
    except Exception:
        return {}


@dataclass
class EvalReport:
    run_id: Optional[str]
    split: str
    deadband_bps: float
    n: int
    model: Dict[str, Any]
    baselines: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    beats_baseline: Dict[str, Dict[str, Dict[str, bool]]] = field(default_factory=dict)
    backtest: Optional[Dict[str, Any]] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    baseline_margins: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = field(default_factory=dict)
    #: Training-time gradient/stability health (D-026, NT-037), from :func:`health_block`. None
    #: for a report built without a metrics.jsonl (e.g. a baseline-only or legacy run).
    health: Optional[Dict[str, Any]] = None
    #: NT-320: the unsigned head's scores against its baseline (``evaluation.unsigned.report_block``); None without
    #: the head
    unsigned: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ views
    @property
    def horizons(self) -> tuple:
        """The report's horizon keys, h0 .. h{H-1} (NT-042; the reference three for an empty report)."""
        return keys_of(self.model.get("horizons") if isinstance(self.model, dict) else None)

    def metric(self, h: str, group: str, name: str) -> float:
        return self.model["horizons"][h][group][name]

    def flat(self) -> Dict[str, float]:
        out = {}
        for h, row in self.model["horizons"].items():
            for group in ("direction", "gauss_direction", "delta", "delta_raw", "variance"):
                for k, v in (row.get(group) or {}).items():
                    out[f"{h}/{group}/{k}"] = v
            out[f"{h}/confidence_gap/gap"] = row["confidence_gap"]["gap"]
            out[f"{h}/n_eff"] = row["n_eff"]
        for k, v in self.model["coherence"].items():
            out[f"coherence/{k}"] = v
        if self.backtest:
            for k, v in (self.backtest.get("summary") or {}).items():
                out[f"backtest/{k}"] = v
        out.update(_unsigned.flat_scores(self.unsigned))   # NT-320: <h>/unsigned/<event>/<key>
        return out

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        if out.get("unsigned") is None:   # NT-320: no head, no block: the report JSON is the one before the head
            out.pop("unsigned", None)
        return out

    def to_json(self, path=None) -> str:
        text = json.dumps(self.to_dict(), indent=2, default=_jsonable)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source) -> "EvalReport":
        """The report ``to_json`` wrote (a path to it, or its text), e.g. to re-render a saved run's markdown
        with the current code: ``EvalReport.from_json(p).to_markdown(p.with_suffix(".md"))``. Keys this
        version does not know are ignored."""
        text = str(source)
        if not text.lstrip().startswith("{"):
            text = Path(source).read_text(encoding="utf-8")
        data = json.loads(text)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def margin(self, name: str, key: str, h: str) -> Dict[str, Any]:
        """Model value, baseline value, margin (> 0: the model is better) and noise test (dm_z or boot_z) for one cell."""
        got = ((self.baseline_margins.get(name) or {}).get(key) or {}).get(h)
        if got is not None:
            return got
        group, metric = key.split("/", 1)
        m = ((self.model["horizons"].get(h) or {}).get(group) or {}).get(metric)
        b = ((((self.baselines.get(name) or {}).get("horizons") or {}).get(h) or {}).get(group) or {}).get(metric)
        return baseline_margin(metric, m, b)

    # ------------------------------------------------------------------ markdown
    def to_markdown(self, path=None) -> str:
        steps = list(self.meta.get("horizon_steps") or [])
        head = [f"{h} ({steps[i]} bars)" if i < len(steps) else h for i, h in enumerate(self.horizons)]
        L = [f"# Evaluation report - {self.split} split" + (f" - run `{self.run_id}`" if self.run_id else ""),
             "", f"n = {self.n} samples, one per 1-minute bar. Direction metrics count only moves beyond "
             f"{self.deadband_bps:g} bps (the neutral mask). Consecutive samples share most of their target "
             "window, so n_eff = n // bars ahead counts the non-overlapping outcomes.", ""]
        L += self._md_direction(head) + self._md_delta(head) + self._md_variance(head)
        short = short_block_note("confidence gap", self.n)        # NT-446 rule 4: '' from 3,000 bars on
        L += ["## Confidence gap (accuracy of the more confident half minus the less confident half)", "",
              f"95% CI: paired moving-block bootstrap, blocks of max({BLOCK}, {BLOCK_PER_HORIZON} x the horizon) "
              "bars." + (f" The {short}." if short else ""), "",
              "| horizon | gap | 95% CI | verdict |", "|---|---|---|---|"]
        for h in self.horizons:
            g = self.model["horizons"][h]["confidence_gap"]
            v = f"{g['verdict']} (not established: under 3,000 bars)" if short else g["verdict"]
            L.append(f"| {h} | {_fmt(g['gap'])} | [{_fmt(g['ci'][0])}, {_fmt(g['ci'][1])}] | {v} |")
        L += [""] + self._md_coherence()
        if self.beats_baseline:
            L += self._md_baselines(head)
        if self.backtest:
            L += ["", "## Backtest (costs included)", ""]
            L += [f"- {k}: {_fmt(v)}" for k, v in (self.backtest.get("summary") or {}).items()]
        if self.health:
            L += self._md_health()
        if self.unsigned:   # NT-320
            L += [""] + _unsigned.markdown(self.unsigned, steps)
        text = "\n".join(L) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def _get(self, h, group, key):
        row = self.model["horizons"].get(h) or {}
        return row.get(key) if group is None else (row.get(group) or {}).get(key)

    def _table(self, head, rows):
        L = ["| metric | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
        for label, fn in rows:
            L.append(f"| {label} | " + " | ".join(fn(h) for h in self.horizons) + " |")
        return L + [""]

    def _cell(self, group, key, fmt=None):
        fmt = fmt or _fmt
        return lambda h: fmt(self._get(h, group, key))

    def _beta_zero(self) -> list:
        """Horizons whose recorded shrink beta is 0 (or below)."""
        betas = self.meta.get("delta_scale") or {}
        out = []
        for h in self.horizons:
            try:
                if betas.get(h) is not None and float(betas[h]) <= 0:
                    out.append(h)
            except (TypeError, ValueError):
                continue
        return out

    def _zero_beta(self) -> list:
        """Horizons whose served delta is the constant 0: a recorded shrink beta of 0 (or below), or a served
        delta that evaluate() found 0 on every sample (``meta["served_delta_zero"]``: no beta recorded, e.g.
        a frame without ``delta_scale`` and without the raw heads)."""
        zero = set(self._beta_zero()) | set(self.meta.get("served_delta_zero") or ())
        return [h for h in self.horizons if h in zero]

    def _zero_lead(self, zero) -> str:
        """The opening of a note on the horizons ``zero`` whose served delta is 0."""
        hs = ", ".join(zero)
        if set(zero) <= set(self._beta_zero()):
            return f"beta = 0 for {hs}: the served delta is 0 there"
        return f"The served delta is 0 on every sample for {hs} (no beta = 0 recorded)"

    def _na(self, zero, gauss: bool = False) -> str:
        """The cell text for a served-delta statistic that the horizons ``zero`` (served delta 0) leave undefined:
        ZERO_BETA_NA / GAUSS_CONST_NA when their beta = 0 is recorded, else ZERO_DELTA_NA / GAUSS_ZERO_NA."""
        if set(zero) <= set(self._beta_zero()):
            return GAUSS_CONST_NA if gauss else ZERO_BETA_NA
        return GAUSS_ZERO_NA if gauss else ZERO_DELTA_NA

    def _served_cell(self, key, zero_beta):
        """A statistic of the served delta that a constant 0 does not have (a correlation, a sign share)."""
        if key not in SERVED_DELTA_NA_KEYS:
            raise KeyError(f"{key} is not in SERVED_DELTA_NA_KEYS")
        return lambda h: self._na([h]) if h in zero_beta else _fmt(self._get(h, "delta", key))

    def _md_direction(self, head):
        d, g = "direction", "gauss_direction"

        def counts(h):
            r = self.model["horizons"][h].get(d) or {}
            vals = [r.get(k) for k in ("tp", "fp", "tn", "fn")]
            return "n/a" if any(v is None for v in vals) else " / ".join(str(int(v)) for v in vals)

        def const_ece(h):
            u = self._get(h, d, "true_up_rate")
            return _fmt(abs(u - 0.5)) if u is not None and math.isfinite(u) else "n/a"

        steps = list(self.meta.get("horizon_steps") or [])

        def n_eff_scored(h):
            i, n = self.horizons.index(h), self._get(h, d, "n_masked")
            return "n/a" if n is None or i >= len(steps) else str(int(n) // max(1, int(steps[i])))

        rows = [("n scored (outside the deadband)", self._cell(d, "n_masked")),
                ("n_eff of the scored moves (n scored // bars ahead)", n_eff_scored),
                ("true up-rate", self._cell(d, "true_up_rate")),
                ("calls up (predicted up-rate)", self._cell(d, "pred_up_rate")),
                ("accuracy", self._cell(d, "acc")), ("balanced accuracy", self._cell(d, "bal_acc")),
                ("precision (up)", self._cell(d, "precision")),
                ("recall / sensitivity (up)", self._cell(d, "recall")),
                ("specificity (down)", self._cell(d, "specificity")), ("F1 (up)", self._cell(d, "f1")),
                ("MCC", self._cell(d, "mcc")), ("AUC", self._cell(d, "auc")),
                ("AUC unmasked (every bar that moved, no deadband)", self._cell(d, "auc_unmasked")),
                ("Brier", self._cell(d, "brier")),
                ("ECE (positive class)", self._cell(d, "ece_pos")),
                ("ECE of a constant 0.5 (= distance of the up-rate from 0.5)", const_ece),
                ("TP / FP / TN / FN", counts)]
        # a served delta of 0 has the constant readout 0.5: its rates are fixed by construction, not measured
        zero = self._zero_beta()
        gauss = list(GAUSS_CONST_ROWS)
        rows += [(f"Gaussian readout: {name}",
                  lambda h, key=key: self._na([h], gauss=True) if h in zero else _fmt(self._get(h, g, key)))
                 for name, key in gauss]
        raw_gauss = bool(zero) and any(self._get(h, "gauss_direction_raw", "auc") is not None for h in self.horizons)
        rows += [(f"Gaussian readout of the raw heads: {name}", self._cell("gauss_direction_raw", key))
                 for name, key in gauss] if raw_gauss else []
        L = [f"## Direction heads: P(up) > 0.5 on moves beyond {self.deadband_bps:g} bps", "",
             "Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the "
             "counts and rates are the same before and after calibration; Brier and ECE are not.", ""] \
            + self._table(head, rows)
        nosig = [h for h in self.horizons if h in (self.meta.get("direction_signal_none") or ())]
        if nosig:
            L += ["", f"**No usable direction signal on {', '.join(nosig)}**: the temperature fit ended at a search "
                  "bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the "
                  "calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066)."]
        if zero:
            if raw_gauss:
                how = ("The rows \"Gaussian readout of the raw heads\" score the raw price heads' readout (with the "
                       "served variance).")
            elif any(self._get(h, "delta_raw", "rmse") is not None for h in self.horizons):
                how = "This report predates the raw heads' readout: re-score it with evaluate() to show it."
            else:
                how = "Pass raw_delta to evaluate() to score the raw heads' readout."
            L += [self._zero_lead(zero) + ", so its Gaussian readout P(up | the move leaves the deadband) is the "
                  "constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those "
                  "cells are n/a. " + how, ""]
        return L

    def _md_delta(self, head):
        has_raw = any(self.model["horizons"][h].get("delta_raw") for h in self.horizons)
        betas = self.meta.get("delta_scale") or {}
        s, r = "delta", "delta_raw"
        sv = "served"  # the frame's deltas: PredictionFrame.from_result holds what the predictor serves
        rows = [(f"RMSE ($), {sv}", self._cell(s, "rmse", _usd))]
        rows += [("RMSE ($), raw heads", self._cell(r, "rmse", _usd))] if has_raw else []
        rows += [("RMSE ($), zero prediction", self._cell(s, "rmse_zero", _usd)),
                 (f"MAE ($), {sv}", self._cell(s, "mae", _usd))]
        rows += [("MAE ($), raw heads", self._cell(r, "mae", _usd))] if has_raw else []
        zero_beta = self._zero_beta()
        # the served delta of a zero-beta horizon is the zero prediction: its skill vs zero and EV are 0 by
        # construction (its RMSE / MAE are real: the zero prediction's)
        rows += [("MAE ($), zero prediction", self._cell(s, "mae_zero", _usd)),
                 (f"skill vs zero (1 - MSE / MSE of 0), {sv}", self._served_cell("skill_vs_zero", zero_beta))]
        rows += [("skill vs zero, raw heads", self._cell(r, "skill_vs_zero"))] if has_raw else []
        rows += [(f"EV, {sv}", self._served_cell("ev", zero_beta))]
        rows += [("EV, raw heads", self._cell(r, "ev"))] if has_raw else []
        # served = beta x raw: the same correlations and signs as the raw heads while beta > 0, none at beta = 0
        # (a constant). So with the raw heads known, these rows are the raw heads'.
        if has_raw:
            rows += [("corr, Pearson, raw heads (the same for served while beta > 0)", self._cell(r, "corr")),
                     ("corr, Spearman, raw heads", self._cell(r, "corr_spearman"))]
        else:
            rows += [("corr, Pearson", self._served_cell("corr", zero_beta)),
                     ("corr, Spearman", self._served_cell("corr_spearman", zero_beta))]
        rows += [(f"mean predicted ($), {sv}", self._cell(s, "mean_pred", _usd))]
        rows += [("mean predicted ($), raw heads", self._cell(r, "mean_pred", _usd))] if has_raw else []
        rows += [("mean realised ($)", self._cell(s, "mean_true", _usd)),
                 ("share predicted up, raw heads", self._cell(r, "share_pred_up")) if has_raw
                 else (f"share predicted up, {sv}", self._served_cell("share_pred_up", zero_beta)),
                 ("share realised up", self._cell(s, "share_true_up"))]
        if betas:
            rows.append(("shrink beta (served = beta x raw, fit on cal)",
                         lambda h: _fmt(betas.get(h)) if betas.get(h) is not None else "n/a"))
        note = [] if has_raw else [
            "Scored on the deltas in the frame, as served: beta x the raw price head when the calibration fits a "
            "delta shrink, the raw head otherwise. The raw heads were not passed to evaluate() (raw_delta=), so "
            "their errors are not shown.", ""]
        after = []
        if has_raw:
            after.append("Correlations and the share predicted up are the raw heads': the served delta, beta x raw, "
                         "has the same while beta > 0.")
        if zero_beta:
            after.append(self._zero_lead(zero_beta) + ", the zero prediction (its errors are the zero "
                         "prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation "
                         "and no sign" + (" of its own." if has_raw else "; those cells are n/a. Pass raw_delta to "
                                                                          "evaluate() for the raw heads."))
        return ["## Price heads (dollars)", ""] + note + self._table(head, rows) + ([" ".join(after), ""] if after else [])

    def _md_variance(self, head):
        v = "variance"
        rows = [("CRPS ($)", self._cell(v, "crps", _usd)), ("CRPSS vs constant variance", self._cell(v, "crpss")),
                ("NLL", self._cell(v, "nll")), ("PIT KS", self._cell(v, "pit_ks")),
                ("var / err^2 Spearman", self._cell(v, "corr_var_err2_spearman")),
                ("coverage of the 90% interval", self._cell(v, "coverage90")),
                ("width of the 90% interval ($)", self._cell(v, "width90", _usd))]
        for ref, label in (("rv_gauss", "trailing-volatility Gaussian (rv_gauss)"), ("har", "HAR forecast (har)")):
            if ref in self.baselines:        # NT-309: the references' skill on the same yardstick, fitted on cal
                rows.insert(2, (f"CRPSS of the {label} vs constant variance",
                                lambda h, ref=ref: _fmt(((self.baselines[ref]["horizons"].get(h) or {})
                                                         .get("variance") or {}).get("crpss"))))
        return ["## Variance heads", ""] + self._table(head, rows)

    def _md_coherence(self):
        c = self.model["coherence"]
        hs = self.horizons
        checks = mag_checks(hs)
        betas = self.meta.get("delta_scale") or {}
        has_raw = "mag_order_full_raw" in c
        served_head = "served deltas" + (" (beta-shrunk: " + " / ".join(
            f"{h} {betas[h]:.3f}" for h in hs if betas.get(h) is not None) + ")" if betas else "")
        cols = (["raw price heads (the trained ordering)"] if has_raw else []) + [served_head, "realised moves"]
        L = ["## Coherence across horizons", "",
             "Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss "
             "asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.", "",
             "| check | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        realised = list(self.meta.get("realised_ordering") or [])
        realised += [None] * (len(checks) - len(realised))
        zero_beta = self._zero_beta()
        for j, (label, key, involved) in enumerate(checks):
            # a zero-beta horizon's served delta is 0 on every bar: |0| <= |x| holds by ties, |x| <= |0| almost never
            hit = [h for h in involved if h in zero_beta]
            served = self._na(hit) if hit else _fmt(c.get(key))
            vals = ([_fmt(c.get(f"{key}_raw"))] if has_raw else []) + [served, _fmt(realised[j])]
            L.append(f"| {label} | " + " | ".join(vals) + " |")
        if zero_beta:
            L += ["", self._zero_lead(zero_beta) + ", so it has no magnitude ordering (|0| <= |0| holds on every bar "
                  "by ties) and no sign; the served checks that involve "
                  + ("it are n/a" if len(zero_beta) == 1 else "them are n/a")
                  + ("; the sign checks below use the raw heads." if has_raw else ", the sign checks below too.")]
        if has_raw and len(zero_beta) == len(hs):
            L += ["", "No served delta varies, so there is no served ordering: judge the trained constraint on the "
                  "raw heads."]
        elif has_raw:
            L += ["", "The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the "
                  "trained constraint on the raw heads."]
        else:
            L += ["", "Scored on the deltas in the frame (the served deltas when the calibration shrinks them); "
                  "pass raw_delta to evaluate() to score the raw heads."]
        # without the raw heads the signs are the served deltas': none where beta = 0
        na = set() if has_raw else set(zero_beta)

        def sign_cell(key, h=None):
            if h in na or (h is None and na):
                return self._na([h] if h is not None else na)
            return _fmt(c.get(key, c.get("coherence_primary") if key == f"delta_dir_align_{primary_key(hs)}" else None))

        L += ["", "Sign agreement: " + ("sign(raw price head) against calibrated P(up) > 0.5 (the served delta, "
                                        "beta x raw, has the same sign while beta > 0)." if has_raw else
                                        "sign(delta in the frame) against calibrated P(up) > 0.5."), "",
              "| | " + " | ".join(hs) + f" | all {len(hs)} |", "|---|" + "---|" * (len(hs) + 1),
              "| agree | " + " | ".join(sign_cell(f"delta_dir_align_{h}", h) for h in hs)
              + f" | {sign_cell('delta_dir_align_all')} |",
              "| expected if the two signs were independent | "
              + " | ".join(sign_cell(f"delta_dir_align_indep_{h}", h) for h in hs)
              + f" | {sign_cell('delta_dir_align_indep_all')} |", "",
              f"- P(up) unanimity (all {_count_word(len(hs))} horizons call the same side): {_fmt(c.get('unanimity'))}"]
        return L

    def _md_health(self):
        """Per-run gradient/stability health (D-026, NT-037): see :func:`health_block`.

        QA repair round 1 fix 2: an actual per-epoch table (per group: max norm vs the clip, the
        SHARE of steps clipped, non-finite steps), not only the run-total summary line.
        """
        h = self.health or {}
        gcn = h.get("grad_clip_norm")
        L = ["", "## Training health", "",
             f"{h.get('n_epochs', 0)} epoch(s). Pre-clip gradient norm maximum over the run: main "
             f"{_fmt(h.get('grad_norm_max_main'))}, indicator {_fmt(h.get('grad_norm_max_indicator'))}"
             + (f" (clip {gcn:g})" if gcn else "") + ".",
             f"Clipped steps over the run: main {_fmt(h.get('grad_clip_steps_main_total'))}, "
             f"indicator {_fmt(h.get('grad_clip_steps_indicator_total'))}.",
             f"Non-finite training steps over the run (the finite-gradient guard fired): "
             f"{_fmt(h.get('nonfinite_grad_steps_total'))}.", ""]

        per_epoch = h.get("per_epoch") or []
        if per_epoch:

            def pct(v):
                return f"{100 * v:.1f}%" if v is not None else "n/a"

            hk = keys_of({k[len("dir_n_"):]: None for k in per_epoch[0] if str(k).startswith("dir_n_h")})
            L += ["| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | "
                 f"clipped share (main / indicator) | non-finite steps | dir_n ({'/'.join(hk)}) | "
                 f"var@floor ({'/'.join(hk)}) |",
                 "|---|---|---|---|---|---|---|"]
            for r in per_epoch:
                L.append(
                    f"| {r.get('epoch')} | {_fmt(r.get('grad_norm_max_main'))} / "
                    f"{_fmt(r.get('grad_norm_max_indicator'))} | {_fmt(r.get('grad_clip_steps_main'))} / "
                    f"{_fmt(r.get('grad_clip_steps_indicator'))} | {pct(r.get('grad_clip_share_main'))} / "
                    f"{pct(r.get('grad_clip_share_indicator'))} | {_fmt(r.get('nonfinite_grad_steps'))} | "
                    + " / ".join(_fmt(r.get(f'dir_n_{x}')) for x in hk) + " | "
                    + " / ".join(_fmt(r.get(f'var_at_floor_{x}')) for x in hk) + " |")
            L.append("")

        masked = h.get("masked_terms_total") or {}
        if masked:
            L.append("Masked (non-finite) loss-term steps: " +
                    ", ".join(f"{k}={v:g}" for k, v in sorted(masked.items())) + ".")
        else:
            L.append("No loss term ever masked a non-finite value.")
        bound = h.get("periods_at_bound") or {}
        if bound:
            L.append("Learned periods sitting at their configured bound: " +
                    ", ".join(f"{k}={v:g}" for k, v in sorted(bound.items())) + ".")
        al = h.get("alarms")
        if al is not None:
            # NT-333: the file in use, from the run's Config (health_block); a health block built without the Config
            # cannot name it, and the run's monitor.json does
            where = (f"`{h['monitor_thresholds_file']}`" if h.get("monitor_thresholds_file")
                     else "the frozen file named in the run's monitor.json")
            L += ["", f"### Training alarms (the monitor of NT-327; thresholds {where})", ""]
            recs = [r for r in al.get("records") or [] if r.get("severity") in ("hard", "soft")]
            if not recs:
                L.append("No detector fired" + (f"; skipped (could not be evaluated): {', '.join(al['skipped'])}"
                                                if al.get("skipped") else "") + ".")
            else:
                L += ["| epoch | detector | severity | value | threshold | likely cause | check |", "|---|---|---|---|---|---|---|"]
                for r in recs:
                    op = ">" if r.get("op") == "gt" else "<"
                    L.append(f"| {r.get('epoch')} | {r.get('detector')} | {r.get('severity')} | {_fmt(r.get('value'))} | "
                             f"{op} {_fmt(r.get('threshold'))} | {r.get('cause')} | {r.get('check')} |")
                if al.get("skipped"):
                    L += ["", f"Skipped (could not be evaluated): {', '.join(al['skipped'])}."]
            L.append("")
        skip = h.get("direction_skip_share") or {}
        if skip:
            parts = ", ".join(
                f"{h_}={v.get('skip_share', float('nan')):.3f} "
                f"(corr skip/tower={v.get('corr_skip_tower', float('nan')):.3f})"
                for h_, v in skip.items())
            L.append("DIRECTION_SKIP logit's covariance share of the direction-logit variance "
                    "(validation block, skip_share + tower_share = 1, NT-110): " + parts + ".")
        return L

    def _md_baselines(self, head):
        names = [n for n in BASELINE_ORDER if n in self.beats_baseline] + \
                [n for n in self.beats_baseline if n not in BASELINE_ORDER]
        tests = self.meta.get("noise_tests")
        if tests:
            # the tests this report was scored with, in their own words (NT-127: a report scored before the
            # batch-means rule keeps the name of the Bartlett rule its z came from)
            how = "".join(f"\"{_cell_label(key, label, self.meta)}\" ({cells}): {tests[key]}. "
                          for key, label, cells in NOISE_TEST_CELLS if tests.get(key))
            if "weak evidence" not in how:      # NT-446 (5): a report scored before the note was added
                how += WEAK_EVIDENCE + " "
        elif any(mg.get("dm_z") is not None for per_key in self.baseline_margins.values()
                 for per_h in per_key.values() for mg in per_h.values()):
            how = ("This report predates the current noise tests: its z divides the loss difference's sd by "
                   "sqrt(n // bars ahead), which is conservative (it calls some real differences noise), and the "
                   "ranked metrics have none; re-score it with evaluate(). ")
        else:
            how = "This report has no noise test (written before it existed); re-score it with evaluate(). "
        why = ("a block too short for two chunks, or ECE, which the jackknife cannot test"      # NT-446 (6)
               if "boot_chunks" in self.meta else "a block too short for its test")
        L = ["", "## Against baselines (fit on the training block)", "",
             "Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "
             "\"noise\": |z| < 1.96, so the ordering is not established; \"significantly worse\": the model "
             "loses with z <= -1.96; \"not resolved\": no noise test could be run on this cell (" + why
             + "), so \"beats\" there is only the point values. " + how
             + "Rows that only restate the RMSE verdict for a constant prediction (EV, corr and "
             "skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.", "",
             "| baseline | metric | " + " | ".join(head) + " |", "|---|---|" + "---|" * len(head)]
        for name in names:
            for key, per_h in self.beats_baseline[name].items():
                if (name, key) in RESTATED_BASELINE_ROWS:
                    continue
                metric = key.split("/", 1)[1]
                cells = [_margin_cell(metric, self.margin(name, key, h), bool(per_h.get(h)),
                                      untested=NOT_RESOLVED_CELL if tests else "") for h in self.horizons]
                L.append(f"| {name} | {key} | " + " | ".join(cells) + " |")
        return L


def _cell_label(key: str, label: str, meta: Dict[str, Any]) -> str:
    """The markdown's name for a test's z: "chunk z" for the ranked metrics of a report scored since NT-446 (its
    meta records boot_chunks), else the name in NOISE_TEST_CELLS."""
    return "chunk z" if key == "boot_z" and "boot_chunks" in (meta or {}) else label


def margin_z(mg: Dict[str, Any]):
    """(z, test) of one baseline margin: the Diebold-Mariano z ("DM") when the metric is a mean per-sample loss,
    else the ranked metric's z: "chunk" for the delete-a-chunk jackknife (NT-446; the margin carries boot_df), "boot"
    for the moving-block bootstrap of a report scored before it; (None, "") when none was computed (e.g. an older
    report, or a block too short for two chunks)."""
    mg = mg or {}
    for key, test in (("dm_z", "DM"), ("boot_z", "chunk" if mg.get("boot_df") is not None else "boot")):
        z = mg.get(key)
        if z is not None and math.isfinite(float(z)):
            return float(z), test
    return None, ""


def _margin_cell(metric: str, mg: Dict[str, Any], beats: bool, *, untested: str = "") -> str:
    fmt = _usd if metric in DOLLAR_METRICS else _fmt
    m, b, margin = mg.get("model"), mg.get("baseline"), mg.get("margin")
    verdict = "beats" if beats else "does not beat"
    if margin is None or not math.isfinite(margin):
        return f"{fmt(m)} vs {fmt(b)}: {verdict}"
    pct = mg.get("margin_pct")
    size = f"{margin:+.2f}" if metric in DOLLAR_METRICS else f"{margin:+.4f}"
    if pct is not None and math.isfinite(pct):
        size += f", {pct:+.2f}%"
    return f"{fmt(m)} vs {fmt(b)} ({size}): {verdict}{noise_suffix(*margin_z(mg), untested=untested)}"


def noise_suffix(z: Optional[float], test: str, *, untested: str = "") -> str:
    """', noise (DM z -1.23)' inside the noise, ', significantly worse (DM z -2.07)' for a real loss, else
    ' (DM z +5.76)'; without a z ``untested``: '' for a report without noise tests, NOT_RESOLVED_CELL for a cell of a
    report that has them but could not test this one (NT-446 (6): it must not read like an established win)."""
    if z is None:
        return untested
    tag = f"({test} z {z:+.2f})"
    if abs(z) < Z95:
        return f", noise {tag}"
    return f", significantly worse {tag}" if z < 0 else f" {tag}"


def _fmt(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{v:.4f}"


def _usd(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    return f"{float(v):.2f}"


def _jsonable(o):
    if isinstance(o, (np.generic,)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _metric_groups(name):
    from neural_trade.evaluation.baselines import RELEVANT

    return RELEVANT.get(name, ())


def _frame_extra(frame: PredictionFrame, name: str):
    """``frame.<name>`` or ``frame.meta[name]``: how a frame can carry its raw heads / betas to evaluate()."""
    got = getattr(frame, name, None)
    if got is None:
        got = (getattr(frame, "meta", None) or {}).get(name)
    return got


def _resolve_raw(frame: PredictionFrame, raw_delta, delta_scale) -> Optional[Dict[str, np.ndarray]]:
    """The raw price heads: given, carried by the frame (``delta_raw``), or served / beta when every beta > 0."""
    if raw_delta is None:
        raw_delta = _frame_extra(frame, "delta_raw")
    if raw_delta is not None:
        return _delta_dict(raw_delta, len(frame))
    if delta_scale and all(float(delta_scale.get(h, 0.0)) > 0 for h in frame.horizons):
        return {h: frame.delta[h] / float(delta_scale[h]) for h in frame.horizons}
    return None


def _betas(frame: PredictionFrame, raw, delta_scale) -> Dict[str, float]:
    if delta_scale:
        return {h: float(delta_scale[h]) for h in frame.horizons if h in delta_scale}
    if raw is None:
        return {}
    out = {}
    for h in frame.horizons:
        dd = float(np.dot(raw[h], raw[h]))
        out[h] = float(np.dot(frame.delta[h], raw[h]) / dd) if dd > 0 else float("nan")
    return out


def evaluate(frame: PredictionFrame, config, *, baselines=None, cal_frame: Optional[PredictionFrame] = None,
             run_id: Optional[str] = None, backtest: Optional[Dict[str, Any]] = None,
             raw_delta: Optional[Dict[str, np.ndarray]] = None,
             delta_scale: Optional[Dict[str, float]] = None) -> EvalReport:
    """Score ``frame`` (and every fitted baseline) under the protocol above.

    ``raw_delta``: the price heads before the calibration's delta shrink (e.g. ``result.predictions["delta"]``);
    with it the report also scores the raw heads (``delta_raw``) and the magnitude ordering the loss trains.
    ``delta_scale``: the calibration's per-horizon beta (served = beta x raw); recorded in ``meta`` and, when
    every beta > 0 and no raw heads are given, used to recover them. Both default to what the frame carries
    (``frame.delta_raw`` / ``frame.delta_scale`` or the same keys of ``frame.meta``).
    """
    deadband = float(getattr(config, "DIR_DEADBAND_BPS", 0.0))
    if delta_scale is None:
        delta_scale = _frame_extra(frame, "delta_scale")
    conf_thr = None
    if cal_frame is not None:  # confidence threshold from the CALIBRATION split, not the test split
        labels = direction_labels_np(cal_frame.y, cal_frame.last_close, deadband)
        conf_thr = {h: float(np.median(np.abs(cal_frame.prob(h) - 0.5)[labels[h][1]])) for h in cal_frame.horizons
                    if labels[h][1].any()}
    raw = _resolve_raw(frame, raw_delta, delta_scale)
    model = score_frame(frame, deadband, conf_thr, raw_delta=raw)
    meta: Dict[str, Any] = {"horizon_steps": list(frame.horizon_steps), "pred_scale": frame.pred_scale,
                            "realised_ordering": list(magnitude_ordering(frame.y[:, :len(frame.horizons)]))}
    betas = _betas(frame, raw, delta_scale)
    if betas:
        meta["delta_scale"] = betas
    # a served delta of 0 on every sample (beta = 0, recorded or not): its statistics are fixed by construction
    zero = [h for h in frame.horizons if len(frame) and not np.any(np.asarray(frame.delta[h], float))]
    if zero:
        meta["served_delta_zero"] = zero
    nosig = [h for h, v in ((getattr(frame, "meta", None) or {}).get("direction_signal") or {}).items() if v == "none"]
    if nosig:
        meta["direction_signal_none"] = nosig     # D-066: temperature fit at a bound
    report = EvalReport(run_id, frame.split, deadband, len(frame), model, backtest=backtest, meta=meta)
    if (getattr(frame, "meta", None) or {}).get("unsigned"):   # NT-320: the unsigned head's block
        report.unsigned = _unsigned.report_block(frame.meta["unsigned"], frame.horizon_steps)
    if baselines is not None:
        labels = direction_labels_np(frame.y, frame.last_close, deadband)
        # NT-446: the ranked metrics' noise test is the delete-a-chunk jackknife over dm_z's chunks (cut over the
        # block's bars in time order; a chunk is at least one longest horizon long), the same chunks for the model and
        # every baseline. A block too short for two chunks gets no z, nor does ECE (JACKKNIFE_UNTESTED): their cells
        # read "not resolved".
        chunk = time_chunks(len(frame), int(max(frame.horizon_steps)))
        W = chunk_jackknife_weights(len(frame), chunk) if chunk is not None else None
        boot_model: Dict[Any, Any] = {}
        meta["noise_tests"] = dict(NOISE_TESTS)
        meta["boot_chunks"] = int(chunk.max()) + 1 if chunk is not None else 0
        for name, bframe in baselines.predict(frame).items():
            scored = score_frame(bframe, deadband)
            report.baselines[name] = scored
            beats: Dict[str, Dict[str, bool]] = {}
            margins: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for group in _metric_groups(name):
                for metric in (model["horizons"][primary_key(frame.horizons)][group] or {}):
                    if metric not in HIGHER_IS_BETTER | LOWER_IS_BETTER:
                        continue
                    key = f"{group}/{metric}"
                    beats[key], margins[key] = {}, {}
                    for i, h in enumerate(frame.horizons):
                        m, b = model["horizons"][h][group].get(metric), scored["horizons"][h][group].get(metric)
                        ok = (m is not None and b is not None and math.isfinite(m) and math.isfinite(b)
                              and ((m > b) if metric in HIGHER_IS_BETTER else (m < b)))
                        beats[key][h] = bool(ok)
                        mg = baseline_margin(metric, m, b)
                        lm = _sample_loss(frame, i, group, metric, labels)
                        lb = _sample_loss(bframe, i, group, metric, labels)
                        mg["dm_z"] = (dm_z(lm, lb, int(frame.horizon_steps[i]))
                                      if lm is not None and lb is not None else None)
                        if lm is None and W is not None and metric not in JACKKNIFE_UNTESTED:
                            if (i, group, metric) not in boot_model:
                                boot_model[(i, group, metric)] = _boot_metric(frame, i, group, metric, labels, W)
                            bm = boot_model[(i, group, metric)]
                            bb = _boot_metric(bframe, i, group, metric, labels, W) if bm is not None else None
                            if bb is not None:
                                mg.update(_jackknife_margin(metric, bm, bb, mg["margin"]))
                        elif lm is None:
                            mg["boot_z"] = None    # a block too short for two chunks, or a metric the jackknife cannot test
                        margins[key][h] = mg
            report.beats_baseline[name] = beats
            report.baseline_margins[name] = margins
        if "const_var" in report.baselines:
            for h in frame.horizons:
                c_m = model["horizons"][h]["variance"]["crps"]
                c_b = report.baselines["const_var"]["horizons"][h]["variance"]["crps"]
                model["horizons"][h]["variance"]["crpss"] = 1.0 - c_m / c_b if c_b > 0 else float("nan")
                for ref in VARIANCE_REFERENCES:      # NT-309: the references' CRPSS on the same const_var yardstick
                    if ref in report.baselines:
                        v = report.baselines[ref]["horizons"][h]["variance"]
                        v["crpss"] = 1.0 - v["crps"] / c_b if c_b > 0 else float("nan")
    return report
