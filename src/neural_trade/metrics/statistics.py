"""The shared metrics and statistics module (NT-027): one AUC, one DeLong variance, one block
bootstrap, one long-run variance, one set of effective-sample helpers (and, since NT-127, the batch-means
Diebold-Mariano test of the report's loss cells).

Before this module, the same statistics were computed independently in several places (survey of
2026-09-28): AUC in ``evaluation/report.py``, ``visualization/analytics_common.py`` (``roc_curve``)
and ``visualization/analytics_direction.py`` (``roc_points``, the DeLong placements); the
effective-sample helpers (``n_eff``, Wilson, the AUC CI) in ``visualization/stats.py``; the paired
block bootstrap and the Diebold-Mariano long-run variance in ``evaluation/report.py``. Every one of
those moved here verbatim (the numbers are unchanged - see ``scripts/golden_run.py`` and the
figure/report tests); their old modules re-export what they used to define, so no caller's import
path breaks. ``evaluation/report.py`` and the figure modules (``visualization/analytics_common.py``,
``visualization/analytics_direction.py``) now call this module instead of computing their own.

NT-015 moved the remaining interval helpers of the figure modules here (``lrv_factor``, the circular block
bootstrap, the Newey-West variance of a mean, ``skill_half_width``, ``design_effect``, the reliability bins), and
NT-446 gave the report and the figures one rule that holds its size when volatility regimes last: NT-127's chunks
(section "chunk intervals" below; the study: runs/impl_logs/nt-446/interval_rule_study.md).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from neural_trade.core.horizons import horizon_index

Z95 = 1.959964

# ------------------------------------------------------------------------- effective-sample helpers
# Consecutive 1-minute samples are not independent: the target of the sample at bar t and of the
# sample at bar t+1 share ``h - 1`` of their ``h`` bars (h = the horizon in bars). Treating the N
# samples as independent makes every interval about sqrt(h) times too narrow; every helper below
# counts ``N / steps`` effective samples instead.


def n_eff(n, steps: int = 1) -> float:
    """Effective number of independent samples among ``n`` samples whose targets span ``steps`` bars."""
    return max(1.0, float(n) / max(1, int(steps)))


def wilson(k, n, *, steps: int = 1, z: float = Z95):
    """(p, lo, hi): the observed proportion k/n and its Wilson interval on n / steps effective samples."""
    k = np.asarray(k, float)
    n = np.maximum(np.asarray(n, float), 1.0)
    p = k / n
    ne = np.maximum(n / max(1, int(steps)), 1.0)
    den = 1 + z * z / ne
    centre = (p + z * z / (2 * ne)) / den
    half = z * np.sqrt(p * (1 - p) / ne + z * z / (4 * ne * ne)) / den
    return p, centre - half, centre + half


def mean_ci(y, *, steps: int = 1, z: float = Z95) -> Tuple[float, float, float]:
    """(mean, lo, hi) of ``y`` with the standard error on len(y) / steps effective samples."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if len(y) < 2:
        m = float(y.mean()) if len(y) else np.nan
        return m, np.nan, np.nan
    se = y.std(ddof=1) / np.sqrt(n_eff(len(y), steps))
    m = float(y.mean())
    return m, m - z * se, m + z * se


def corr_null(n, *, steps: int = 1, z: float = Z95) -> float:
    """Half-width, on the Fisher-z scale (atanh r), of the band a sample correlation stays inside by chance
    when there is no relationship: z / sqrt(n_eff - 3).

    This is NOT a threshold for r itself: for 19 samples it is 0.49 where the r-scale value is 0.45, and
    for 7 samples 0.98 where it is 0.75. Compare an r, a Spearman rho or an MCC with :func:`corr_null_r`.
    Use this value only on the z scale, e.g. times (1 - r^2) for the delta-method interval of an r."""
    return float(z / np.sqrt(max(n_eff(n, steps) - 3.0, 1.0)))


def corr_null_r(n, *, steps: int = 1, z: float = Z95) -> float:
    """95% no-relation half-width on the r scale: the band a sample correlation r (Pearson, Spearman rho,
    or an MCC) stays inside by chance, on n / steps effective samples.

    The Fisher-z half-width :func:`corr_null` back-transformed with tanh, so it is always below 1: 0.45
    for 19 samples (exact t test 0.456), 0.63 for 10 (0.632), 0.75 for 7 (0.754)."""
    return float(np.tanh(corr_null(n, steps=steps, z=z)))


def auc_ci(auc: float, n_pos: int, n_neg: int, *, steps: int = 1, z: float = Z95) -> Tuple[float, float]:
    """Hanley-McNeil 95% interval for an AUC, on effective class counts."""
    a = float(auc)
    npos, nneg = n_eff(n_pos, steps), n_eff(n_neg, steps)
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    var = (a * (1 - a) + (npos - 1) * (q1 - a * a) + (nneg - 1) * (q2 - a * a)) / (npos * nneg)
    se = float(np.sqrt(max(var, 0.0)))
    return a - z * se, a + z * se


def thin(n: int, max_points: int = 1500) -> np.ndarray:
    """Evenly spaced indices keeping at most ``max_points`` of ``n`` (first and last always kept)."""
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).round().astype(int))


def horizon_steps(frame_or_config, h: str) -> int:
    """Bars ahead for horizon ``h`` from a PredictionFrame (``horizon_steps``) or a Config (``HORIZON_STEPS``)."""
    steps = getattr(frame_or_config, "horizon_steps", None) or getattr(frame_or_config, "HORIZON_STEPS", None)
    i = horizon_index(h)
    return int(steps[i]) if steps is not None and i < len(steps) else 1


# --------------------------------------------------------------------------------------------- AUC
def auc_score(labels, scores) -> float:
    """ROC AUC (NaN if a class is missing or fewer than 2 labelled samples): the one AUC implementation
    in src/neural_trade (the frozen D-023 scripts are exempt; see tests/test_layering.py)."""
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels)
    if len(labels) < 2 or labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def roc_curve(labels, scores, max_points: int = 400):
    """(fpr, tpr, auc) with ties handled; thinned to ``max_points`` for plotting."""
    labels = np.asarray(labels, float)
    scores = np.asarray(scores, float)
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[distinct]
    fps = (distinct + 1) - tps
    P, N = max(y.sum(), 1), max(len(y) - y.sum(), 1)
    tpr, fpr = np.r_[0, tps / P], np.r_[0, fps / N]
    auc = float(np.trapz(tpr, fpr))
    if len(fpr) > max_points:
        idx = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
        fpr, tpr = fpr[idx], tpr[idx]
    return fpr, tpr, auc


_trapz = getattr(np, "trapezoid", None) or np.trapz


def roc_points(labels, scores, max_points: int = 400):
    """(fpr, tpr, threshold, auc): the ROC with ties handled, thinned to ``max_points`` for plotting.

    ``threshold[k]`` is the score at or above which a sample is called up at point k (inf at the origin).
    The AUC is computed on the full curve before thinning (equal to the Mann-Whitney AUC); it is NaN when
    one class is missing.
    """
    labels = np.asarray(labels, float)
    scores = np.asarray(scores, float)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.zeros(1), np.zeros(1), np.full(1, np.inf), float("nan")
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(y)[distinct]
    fps = (distinct + 1) - tps
    tpr, fpr = np.r_[0.0, tps / n_pos], np.r_[0.0, fps / n_neg]
    thr = np.r_[np.inf, s[distinct]]
    auc = float(_trapz(tpr, fpr))
    keep = thin(len(fpr), max_points)
    return fpr[keep], tpr[keep], thr[keep], auc


def delong_placements(labels, scores):
    """DeLong placement values: per positive, the share of negatives it outranks; per negative, the
    share of positives that outrank it (ties count one half). Both average to the AUC."""
    from scipy.stats import rankdata

    pos = np.asarray(labels) > 0.5
    n1, n0 = int(pos.sum()), int((~pos).sum())
    r = rankdata(scores)
    v10 = (r[pos] - rankdata(scores[pos])) / n0
    v01 = 1.0 - (r[~pos] - rankdata(scores[~pos])) / n1
    return v10, v01


def auc_difference(labels, scores_a, scores_b, *, steps: int = 1):
    """(AUC_a - AUC_b, lo, hi): paired DeLong 95% interval on n / steps effective samples per class."""
    labels = np.asarray(labels, float)
    n1 = int((labels > 0.5).sum())
    n0 = len(labels) - n1
    if n1 < 2 or n0 < 2:
        return float("nan"), float("nan"), float("nan")
    a10, a01 = delong_placements(labels, np.asarray(scores_a, float))
    b10, b01 = delong_placements(labels, np.asarray(scores_b, float))
    d = float(a10.mean() - b10.mean())
    var = np.var(a10 - b10, ddof=1) / n_eff(n1, steps) + np.var(a01 - b01, ddof=1) / n_eff(n0, steps)
    half = Z95 * float(np.sqrt(max(var, 0.0)))
    return d, d - half, d + half


# ----------------------------------------------------------------- Diebold-Mariano (the report's loss cells)
# NT-127: the report's Diebold-Mariano z used a Bartlett (Newey-West) long-run variance with a lag of
# DM_LAG_PER_STEP x bars ahead. That covers the overlap of the h-bar targets, not the volatility regimes:
# variance forecasts (and the losses of any forecast) follow regimes that last hundreds of bars, so the loss
# difference stays autocorrelated far beyond 2h, its variance was under-stated and a 5% test rejected a true null
# in a third to a half of the draws (runs/impl_logs/nt-127/dm_rule_study.md). The default is now batch means with
# a Student t reference; the old rule stays callable (``lag=``) so that reports scored with it can be re-scored.
# Batch means holds its size only when each chunk is long against the memory of the loss difference: in the study,
# 724-bar chunks rejected a true null in 3-5% of the draws, 300-bar chunks in 8-10%, 150-bar chunks in 18%. So the
# block is cut into at most DM_CHUNKS chunks of at least DM_MIN_CHUNK scored bars each, and a block too short for
# two such chunks gets no z. The floor was added after the pre-registered study, in which no rule held the size at
# both 1,500 and 3,000 bars and the power at 7,236; it was checked on fresh draws (runs/impl_logs/nt-127/
# dm_floor_check.md). It is set on 1-minute bars: another bar size needs its own check.
DM_LAG_PER_STEP = 2      # the rule before NT-127: Bartlett lag in multiples of bars ahead (dm_z(..., lag=2 x steps))
DM_CHUNKS = 10           # NT-127: at most this many contiguous chunks in the batch-means Diebold-Mariano test ...
DM_MIN_CHUNK = 720       # ... each of at least this many scored bars (12 hours of 1-minute bars); t on chunks - 1 df


def long_run_variance(x: np.ndarray, lag: int) -> float:
    """Bartlett (Newey-West) long-run variance of a time-ordered series; NaN entries (unscored bars) keep their
    place in time and add nothing. Divide by the number of finite entries for the variance of their mean."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    n = int(ok.sum())
    if n < 2:
        return float("nan")
    z = np.where(ok, x - x[ok].mean(), 0.0)
    lrv = float(z @ z) / n
    for k in range(1, min(int(lag), len(z) - 1) + 1):
        lrv += 2.0 * (1.0 - k / (lag + 1.0)) * float(z[k:] @ z[:-k]) / n
    return lrv


def t_to_normal_z(t: float, df: float) -> float:
    """The standard normal z with the same two-sided p-value as a Student t statistic ``t`` on ``df`` degrees of
    freedom, with the sign of t: |z| >= 1.96 exactly when the t test rejects at 5%, so every reader that compares
    a z with 1.96 keeps its meaning. Computed in log space, so a far tail keeps its order instead of overflowing."""
    from scipy.special import betaln, ndtri_exp
    from scipy.stats import t as student_t

    t = float(t)
    if t == 0.0 or not math.isfinite(t):
        return t
    logp = float(student_t.logsf(abs(t), df))           # log P(T > |t|): half the two-sided p-value
    if not math.isfinite(logp):
        # beyond a double: the tail's leading term, P(T > t) ~ x^(df/2) / (2 (df/2) B(df/2, 1/2)), x = df / (df + t^2)
        log_x = math.log(df) - 2.0 * math.log(abs(t)) - math.log1p(df / (t * t))
        logp = math.log(0.5) + 0.5 * df * log_x - math.log(0.5 * df) - float(betaln(0.5 * df, 0.5))
    return math.copysign(-float(ndtri_exp(logp)), t)


def batch_means_t(x: np.ndarray, chunks: int) -> Tuple[float, int]:
    """(t, df) of the mean of a time-ordered series by batch means: the finite entries, in time order, are cut
    into ``chunks`` contiguous chunks of equal size (+-1), and t = mean / (sd of the chunk means / sqrt(chunks)),
    on chunks - 1 degrees of freedom. (nan, df) when the chunk means do not vary or fewer than 2 chunks fit."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    k = int(min(int(chunks), len(x)))
    if k < 2:
        return float("nan"), max(k - 1, 0)
    means = np.array([c.mean() for c in np.array_split(x, k)])
    sd = float(means.std(ddof=1))
    if not sd > 0:
        return float("nan"), k - 1
    return float(x.mean() / (sd / math.sqrt(k))), k - 1


def dm_chunks(n: int, steps: int, *, chunks: Optional[int] = None, min_chunk: Optional[int] = None) -> int:
    """The number of batch-means chunks :func:`dm_z` cuts ``n`` scored bars into: at most ``chunks`` (default
    DM_CHUNKS), each at least ``min_chunk`` (default DM_MIN_CHUNK) bars and one horizon (``steps`` bars) long.
    Below 2 there is no test."""
    k_max = int(DM_CHUNKS if chunks is None else chunks)
    floor = max(1, int(steps), int(DM_MIN_CHUNK if min_chunk is None else min_chunk))
    return int(min(k_max, int(n) // floor))


def dm_z(loss_model: np.ndarray, loss_base: np.ndarray, steps: int, *, lag: Optional[int] = None,
         chunks: Optional[int] = None, min_chunk: Optional[int] = None) -> Optional[float]:
    """Diebold-Mariano z of mean(loss_base - loss_model) (> 0: the model is better), on the standard normal scale.

    Both arrays are per bar, time-ordered (NaN = unscored). The rule (NT-127): batch means. The scored bars are cut
    into contiguous chunks, at most ``chunks`` (default DM_CHUNKS) and each at least ``min_chunk`` (default
    DM_MIN_CHUNK) bars and one horizon long (:func:`dm_chunks`), and the mean difference over the standard error of
    the chunk means is a t statistic on chunks - 1 degrees of freedom. Overlapping h-bar targets and volatility
    regimes make the differences autocorrelated over hundreds of bars, which chunks of this length absorb; the t
    test stays valid when the chunks' variances differ (Ibragimov and Mueller 2010), as they do across regimes. The
    t is returned as the normal z with the same two-sided p-value (:func:`t_to_normal_z`), so |z| >= 1.96 keeps
    meaning p <= 0.05. None when fewer than 2 chunks fit (fewer than 2 x DM_MIN_CHUNK scored bars by default) or
    the difference does not vary.

    ``lag``: the rule before NT-127 instead: the Bartlett (Newey-West) long-run variance with ``lag`` bars and a
    normal reference (None below 2 non-overlapping outcomes). ``lag = DM_LAG_PER_STEP x steps`` reproduces the z of
    a report scored before NT-127; under persistent volatility it under-states the noise (runs/impl_logs/nt-127/).
    """
    if lag is not None and (chunks is not None or min_chunk is not None):
        raise ValueError("dm_z: give lag (the Bartlett rule) or chunks / min_chunk (batch means), not both")
    diff = np.asarray(loss_base, float) - np.asarray(loss_model, float)
    steps = max(1, int(steps))
    n = int(np.isfinite(diff).sum())
    if lag is not None:
        if n // steps < 2:
            return None
        lrv = long_run_variance(diff, int(lag))
        if not lrv > 0:
            return None
        return float(np.nanmean(diff) / math.sqrt(lrv / n))
    k = dm_chunks(n, steps, chunks=chunks, min_chunk=min_chunk)
    if k < 2:
        return None
    t, df = batch_means_t(diff, k)
    if not math.isfinite(t):
        return None
    return t_to_normal_z(t, df)


# ------------------------------------------------------------------- chunk intervals (NT-446, NT-015: one toolkit)
# NT-127's chunks, for every interval that is not a Diebold-Mariano cell. The time-ordered bars are cut into
# K = dm_chunks(n) contiguous chunks (at most DM_CHUNKS, each at least DM_MIN_CHUNK bars); a mean's standard error
# comes from the chunk sums of its residuals (cluster-robust, the chunks as clusters), a smooth statistic's (AUC, a
# correlation, a ratio) from the delete-a-chunk jackknife, and both are read against a Student t on K - 1 degrees of
# freedom. For a mean over all bars this is exactly the batch-means test of dm_z. Short-memory rules (a Bartlett lag
# of a few horizons, 80-bar blocks) cover the overlap of the h-bar targets but not the volatility regimes, which last
# hundreds of bars; under them those intervals were too narrow (runs/impl_logs/nt-446/interval_rule_study.md). A
# block shorter than 2 x DM_MIN_CHUNK bars gets no interval: "not resolved".
CHUNK_RULE = (f"chunks: the block cut into at most {DM_CHUNKS} contiguous chunks of at least {DM_MIN_CHUNK} bars, "
              "standard error from the chunks, Student t on chunks - 1 degrees of freedom")
NOT_RESOLVED = "not resolved"


def chunk_labels(n: int, k: int) -> np.ndarray:
    """[n] int: the chunk (0 .. k - 1) of each of ``n`` time-ordered bars cut into ``k`` contiguous chunks of equal
    size (+-1), as :func:`batch_means_t` cuts them (``np.array_split``)."""
    n, k = int(n), max(1, int(k))
    sizes = [len(c) for c in np.array_split(np.arange(n), k)]
    return np.repeat(np.arange(len(sizes)), sizes)


def time_chunks(n: int, steps: int = 1, *, chunks: Optional[int] = None,
                min_chunk: Optional[int] = None) -> Optional[np.ndarray]:
    """The chunk label of each of ``n`` time-ordered bars under NT-127's rule (:func:`dm_chunks`), or None when fewer
    than two chunks fit: the interval is then not resolved."""
    k = dm_chunks(n, steps, chunks=chunks, min_chunk=min_chunk)
    return chunk_labels(n, k) if k >= 2 else None


def t_critical(df, alpha: float = 0.05) -> float:
    """Two-sided critical value of a Student t on ``df`` degrees of freedom (Z95 when ``df`` is None); NaN below 1."""
    if df is None:
        return Z95
    if not df >= 1:
        return float("nan")
    from scipy.stats import t as student_t

    return float(student_t.ppf(1.0 - alpha / 2.0, df))


def chunk_mean_se(x, chunk, members=None) -> Tuple[float, float, int]:
    """(mean, se, df) of the mean of ``x`` over ``members`` (a boolean mask over the bars; default: the finite ones),
    with the cluster-robust standard error over the chunks (``chunk``: each bar's chunk label, :func:`time_chunks`):
    se^2 = G / (G - 1) x sum_c (sum of the residuals x - mean in chunk c)^2 / m^2 over the G chunks that hold members,
    df = G - 1. For members = every bar and equal chunks this is the batch-means variance of :func:`batch_means_t`.
    (nan, nan, 0) when fewer than two chunks hold members."""
    x = np.asarray(x, float)
    ok = np.isfinite(x) if members is None else (np.asarray(members, bool) & np.isfinite(x))
    m = int(ok.sum())
    if m == 0 or chunk is None:
        return float("nan"), float("nan"), 0
    mean = float(x[ok].mean())
    lab = np.asarray(chunk)[ok]
    sums = np.bincount(lab, weights=x[ok] - mean)
    g = int((np.bincount(lab) > 0).sum())
    if g < 2:
        return mean, float("nan"), 0
    se = math.sqrt(g / (g - 1.0) * float(sums @ sums)) / m
    return mean, se, g - 1


def chunk_factor(x, chunk, members=None) -> Tuple[float, int]:
    """(factor, df): how many times larger the chunk variance of the mean of ``x`` over ``members`` is than the
    independent-sample one (``m x se^2 / var``), floored at 1, so ``m / factor`` is the effective number of samples;
    (nan, 0) when not resolved. The drop-in for a Bartlett long-run-variance factor."""
    x = np.asarray(x, float)
    ok = np.isfinite(x) if members is None else (np.asarray(members, bool) & np.isfinite(x))
    m = int(ok.sum())
    _, se, df = chunk_mean_se(x, chunk, ok)
    v = float(np.var(x[ok])) if m else 0.0
    if not (df >= 1 and math.isfinite(se)):
        return float("nan"), 0
    if v <= 0:
        return 1.0, df
    return max(1.0, m * se * se / v), df


def chunk_jackknife_weights(n: int, chunk) -> np.ndarray:
    """[K, n] weights of the delete-a-chunk jackknife: row k is 1 on every bar but chunk k's, which get 0. Fed to the
    report's resample metrics (``evaluation.report._boot_metric``) in place of bootstrap multiplicities."""
    lab = np.asarray(chunk)
    k = int(lab.max()) + 1
    return (lab[None, :] != np.arange(k)[:, None]).astype(float)


def jackknife_se(theta_del) -> Tuple[float, int]:
    """(se, df) of a statistic from its K delete-a-chunk values: sqrt((K - 1) / K x sum (theta_k - mean)^2), df = K - 1
    (the non-finite values dropped); (nan, 0) below two."""
    t = np.asarray(theta_del, float)
    t = t[np.isfinite(t)]
    k = len(t)
    if k < 2:
        return float("nan"), 0
    return math.sqrt((k - 1.0) / k * float(((t - t.mean()) ** 2).sum())), k - 1


def chunk_jackknife_ci(theta: float, theta_del, *, alpha: float = 0.05) -> Tuple[float, float, float, int]:
    """(lo, hi, se, df): the interval theta +- t_{K-1} x the delete-a-chunk jackknife se; NaN when not resolved."""
    se, df = jackknife_se(theta_del)
    if df < 1 or not math.isfinite(se):
        return float("nan"), float("nan"), float("nan"), 0
    half = t_critical(df, alpha) * se
    return float(theta) - half, float(theta) + half, se, df


def chunk_mean_band(x, chunk, members=None, *, floor_se: float = 0.0,
                    alpha: float = 0.05) -> Tuple[float, float, float, int]:
    """(mean, half-width, se, df) of the mean of ``x`` over ``members`` under the chunk rule: the chunk se
    (:func:`chunk_mean_se`), never below ``floor_se`` (the i.i.d. error of the members, as every band's rule before),
    times the t on chunks - 1 df. The half-width is NaN when the interval is not resolved (fewer than two chunks)."""
    mean, se, df = chunk_mean_se(x, chunk, members)
    if df < 1 or not math.isfinite(se):
        return mean, float("nan"), float("nan"), 0
    se = max(se, float(floor_se))
    return mean, t_critical(df, alpha) * se, se, df


def chunk_wilson(indicator, chunk, *, alpha: float = 0.05) -> Tuple[float, float, float, float, int]:
    """(rate, lo, hi, n_eff, df): the Wilson interval of the rate of a 0/1 ``indicator`` on n / the chunk factor
    effective samples (:func:`chunk_factor`), with the t on chunks - 1 df as its critical value; NaN when not
    resolved."""
    x = np.asarray(indicator, float)
    n = int(np.isfinite(x).sum())
    rate = float(np.nanmean(x)) if n else float("nan")
    f, df = chunk_factor(x, chunk)
    if df < 1 or not math.isfinite(f):
        return rate, float("nan"), float("nan"), float("nan"), 0
    ne = n / f
    _, lo, hi = wilson(rate * ne, ne, z=t_critical(df, alpha))
    return rate, float(lo), float(hi), float(ne), df


def rms_jackknife_ci(e2, chunk, *, alpha: float = 0.05) -> Tuple[float, float, float]:
    """(rms, lo, hi) of sqrt(mean(``e2``)) (squared errors, in time order, NaN = not in the set) with the
    delete-a-chunk jackknife: each chunk's members left out in turn, the t on chunks - 1 df; NaN bounds when not
    resolved."""
    e2 = np.asarray(e2, float)
    ok = np.isfinite(e2)
    cnt = int(ok.sum())
    if cnt == 0:
        return float("nan"), float("nan"), float("nan")
    rms = math.sqrt(float(e2[ok].sum()) / cnt)
    if chunk is None:
        return rms, float("nan"), float("nan")
    lab = np.asarray(chunk)[ok]
    k = int(np.asarray(chunk).max()) + 1
    s_c = np.bincount(lab, weights=e2[ok], minlength=k)
    n_c = np.bincount(lab, minlength=k)
    with np.errstate(invalid="ignore", divide="ignore"):
        th = np.sqrt((float(e2[ok].sum()) - s_c) / (cnt - n_c))
    lo, hi, _, _ = chunk_jackknife_ci(rms, th, alpha=alpha)     # a chunk without members leaves the rms as it is
    return rms, lo, hi


def chunk_corr_band(a, b, chunk, *, alpha: float = 0.05) -> Tuple[float, float, int]:
    """(r, half-width, df): the Pearson correlation of ``a`` and ``b`` and the half-width of its chunk interval:
    r - r_true ~ mean(u), u = a_s b_s - r (a_s^2 + b_s^2) / 2 for the standardised series (the delta method), so the
    half-width is the t on chunks - 1 df times the chunk standard error of mean(u) (:func:`chunk_mean_se`). With no
    relationship it is the band a correlation stays inside by chance; NaN when not resolved."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or not (np.std(a) > 0 and np.std(b) > 0):
        return float("nan"), float("nan"), 0
    sa, sb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    r = float(np.mean(sa * sb))
    _, se, df = chunk_mean_se(sa * sb - r * (sa * sa + sb * sb) / 2.0, chunk)
    if df < 1 or not math.isfinite(se):
        return r, float("nan"), 0
    return r, t_critical(df, alpha) * se, df


def chunk_gap_ci(correct, high, chunk, *, alpha: float = 0.05) -> Tuple[float, float, float, int]:
    """(gap, lo, hi, df): accuracy where ``high`` minus accuracy elsewhere, with the delete-a-chunk jackknife
    interval (each chunk's samples left out in turn, the t on chunks - 1 df); NaN bounds when not resolved."""
    c, hi_ = np.asarray(correct, float), np.asarray(high, bool)
    if not (hi_.any() and (~hi_).any()):
        return float("nan"), float("nan"), float("nan"), 0
    gap = float(c[hi_].mean() - c[~hi_].mean())
    if chunk is None:
        return gap, float("nan"), float("nan"), 0
    lab = np.asarray(chunk)
    th = []
    for k in range(int(lab.max()) + 1):
        keep = lab != k
        a, b = keep & hi_, keep & ~hi_
        th.append(c[a].mean() - c[b].mean() if a.any() and b.any() else np.nan)
    lo, up, _, df = chunk_jackknife_ci(gap, th, alpha=alpha)
    return gap, lo, up, df


# ------------------------------------------------------- the figures' interval helpers (NT-015: moved here verbatim)
# They lived in the figure modules (analytics_delta, analytics_variance, analytics_direction); those re-export them.
def acf(v: np.ndarray, lags: int) -> np.ndarray:
    """Autocorrelations of ``v`` at lags 0 .. ``lags`` (lag 0 = 1; all lags 0 for a constant)."""
    v = np.asarray(v, float) - np.mean(v)
    den = float(v @ v)
    if den <= 0:
        return np.r_[1.0, np.zeros(lags)]
    return np.r_[1.0, [float(v[:-k] @ v[k:]) / den for k in range(1, lags + 1)]]


def design_effect(a, b, steps: int) -> float:
    """Variance inflation of a correlation (or of a mean of a*b) between two autocorrelated series.

    Bartlett: var(r) ~ (1 + 2 sum_k acf_a(k) acf_b(k)) / n under no relationship, so the effective
    sample count is n / deff. For a prediction that stays fully persistent over the target's span
    this equals the report's n / steps; a less persistent prediction gives a smaller deff.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    lags = int(min(10 * max(1, steps), max(1, len(a) // 4)))
    if len(a) < 8 or np.std(a) == 0 or np.std(b) == 0:
        return float(max(1, steps))
    return float(max(1.0, 1.0 + 2.0 * np.sum(acf(a, lags)[1:] * acf(b, lags)[1:])))


def newey_west_var_of_mean(z, lag: int) -> float:
    """Newey-West (Bartlett kernel) variance of the mean of the time-ordered series ``z``."""
    z = np.asarray(z, float)
    n = len(z)
    if n < 2:
        return np.nan
    z = z - z.mean()
    lag = int(min(max(lag, 0), n - 1))
    v = float(z @ z)
    for k in range(1, lag + 1):
        v += 2.0 * (1.0 - k / (lag + 1)) * float(z[:-k] @ z[k:])
    return max(v, 0.0) / (n * n)


def skill_vs_zero(y, pred) -> float:
    """1 - MSE(pred) / MSE(0): > 0 means the prediction beats predicting no move."""
    den = float(np.mean(np.square(y)))
    return 1.0 - float(np.mean(np.square(y - pred))) / den if den > 0 else np.nan


def _skill_z(y, pred):
    """z_t of the linearised loss ratio of :func:`skill_vs_zero` (see :func:`skill_half_width`); None when
    undefined."""
    y, p = np.asarray(y, float), np.asarray(pred, float)
    ey2 = float(np.mean(np.square(y))) if len(y) else 0.0
    if len(y) < 2 or ey2 <= 0:
        return None
    loss = p * p - 2.0 * y * p
    r = float(np.mean(loss)) / ey2
    return (loss - r * y * y) / ey2


def skill_half_width(y, pred, *, steps: int = 1) -> float:
    """95% half-width of ``skill_vs_zero``: a HAC interval on the loss ratio.

    skill = -R with R = mean(L) / mean(y^2) and L_t = pred_t^2 - 2 y_t pred_t. Linearising the ratio,
    R_hat - R ~ mean(z) with z_t = (L_t - R y_t^2) / mean(y^2), so every source of noise enters: the
    cross term E[y pred], the prediction's own spread E[pred^2] (dominated by a few extreme predictions
    when the head is heavy-tailed) and the denominator E[y^2]. The variance of mean(z) is Newey-West
    (Bartlett kernel, lag 2 x steps) because the h-bar targets overlap. It matches a moving-block
    bootstrap of the skill within about 5-15% on the real blocks. The rule before NT-446: it ignores volatility
    regimes (:func:`chunk_skill_half_width`, ``runs/impl_logs/nt-446/interval_rule_study.md``).
    """
    z = _skill_z(y, pred)
    if z is None:
        return np.nan
    lag = 2 * int(steps) if steps > 1 else 0
    return float(Z95 * np.sqrt(newey_west_var_of_mean(z, lag)))


def chunk_skill_half_width(y, pred, chunk, *, alpha: float = 0.05) -> float:
    """The half-width of :func:`skill_vs_zero` under the chunk rule (NT-446): the chunk standard error of mean(z)
    (:func:`chunk_mean_se`, z as in :func:`skill_half_width`) times the t on chunks - 1 df; NaN when not resolved
    (``chunk`` None: fewer than two chunks)."""
    z = _skill_z(y, pred)
    if z is None or chunk is None:
        return float("nan")
    _, se, df = chunk_mean_se(z, chunk)
    return float(t_critical(df, alpha) * se) if df >= 1 and math.isfinite(se) else float("nan")


def lrv_factor(indicator, lags: int) -> float:
    """How many times larger the variance of a mean of ``indicator`` is than for independent samples:
    ``1 + 2 * sum_k (1 - k / (L + 1)) * acf(k)`` over ``L = lags`` lags (Bartlett weights), floored at 1."""
    x = np.asarray(indicator, float)
    x = x[np.isfinite(x)]
    x = x - x.mean()
    n, v = len(x), float(x @ x)
    if n < 3 or v <= 0:
        return 1.0
    L = int(min(max(lags, 0), n - 2))
    s = sum((1.0 - k / (L + 1.0)) * float(x[:-k] @ x[k:]) / v for k in range(1, L + 1))
    return max(1.0, 1.0 + 2.0 * s)


def circular_block_indices(n: int, block: int, reps: int, rng) -> np.ndarray:
    """[reps, n] indices of a circular block bootstrap."""
    block = int(max(1, min(block, n)))
    nb = -(-n // block)
    starts = rng.integers(0, n, size=(reps, nb))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]


def cluster_mean_se(y, groups) -> float:
    """Cluster-robust standard error of mean(``y``), the clusters given by ``groups`` (an int label per value):
    sqrt(sum over clusters of (the sum of y - mean)^2) / n, never below the i.i.d. sqrt(var / n) of a 0/1 series
    (sqrt(m (1 - m) / n)). The reliability bars' rule before NT-446 (80-bar clusters)."""
    y = np.asarray(y, float)
    n = len(y)
    if n == 0:
        return float("nan")
    m = float(y.mean())
    sums = np.bincount(np.asarray(groups).astype(np.int64), weights=y - m)
    return max(float(np.sqrt(np.sum(sums * sums))) / n, float(np.sqrt(max(m * (1 - m), 0.0) / n)))


def reliability_bins(labels, probs, t_index=None, *, n_bins: int = 10, steps: int = 1, n_bars: Optional[int] = None,
                     independent: bool = False, alpha: float = 0.05) -> np.ndarray:
    """Equal-count bins of P(up): rows of (mean P(up), observed up-rate, n, lo, hi, se, df). The one reliability table
    of the calibration explorer (``calibration_plots.reliability_table``) and the direction figure
    (``analytics_direction.reliability_rows``) since NT-015 (2).

    ``labels`` / ``probs``: the scored samples (outside the deadband) in time order; ``t_index``: each one's bar in the
    block (default 0, 1, ...); ``n_bars``: the block's length in bars (default the last t_index + 1); ``steps``: the
    horizon in bars. The rule (NT-446, interval_rule_study.md): the block's bars are cut into NT-127's chunks
    (:func:`time_chunks`); a bin's standard error is the chunk-clustered error of its members' up-rate
    (:func:`chunk_mean_se`), never below the binomial sqrt(m (1 - m) / n), and its interval the t on chunks - 1 df,
    clipped to [0, 1]. A bin whose labels are all equal has the Wilson interval on n / steps effective samples. On a
    block too short for two chunks every lo / hi / se is NaN and df 0: the bars are "not resolved".
    ``independent=True``: samples whose outcomes do not overlap; the binomial band m +- 1.96 sqrt(m (1 - m) / n)."""
    labels, probs = np.asarray(labels, float), np.asarray(probs, float)
    t_index = np.arange(len(labels)) if t_index is None else np.asarray(t_index, np.int64)
    n_bars = int(t_index[-1] + 1) if n_bars is None and len(t_index) else int(n_bars or 0)
    chunk = time_chunks(n_bars, steps) if n_bars > 0 else None
    lab_chunk = chunk[t_index] if chunk is not None else None
    order = np.argsort(probs, kind="mergesort")
    rows = []
    for idx in np.array_split(order, n_bins):
        n = len(idx)
        if n == 0:
            continue
        y = labels[idx]
        m = float(y.mean())
        if independent:
            se, df = math.sqrt(max(m * (1 - m), 1e-12) / n), 0
            lo, hi = m - Z95 * se, m + Z95 * se
        elif lab_chunk is None:
            lo = hi = se = float("nan")
            df = 0
        elif 0.0 < m < 1.0:
            _, se, df = chunk_mean_se(y, lab_chunk[idx])
            if df >= 1 and math.isfinite(se):
                se = max(se, math.sqrt(m * (1 - m) / n))
                half = t_critical(df, alpha) * se
                lo, hi = max(0.0, m - half), min(1.0, m + half)
            else:
                lo = hi = se = float("nan")
                df = 0
        else:
            _, lo, hi = wilson(y.sum(), n, steps=steps)
            lo, hi = float(lo), float(hi)
            se, df = (hi - lo) / (2 * Z95), 0
        rows.append((float(probs[idx].mean()), m, n, lo, hi, se, df))
    return np.array(rows, float).reshape(-1, 7)


# --------------------------------------------------------------------- paired block bootstrap (ranked metrics)
BLOCK = 80
BLOCK_PER_HORIZON = 4    # the block covers at least this many of the longest horizon's overlap lengths (80 at h = 20)
BOOT_N = 500             # resamples of the paired block bootstrap of the ranked baseline metrics


def bootstrap_block(horizon_steps, *, base: int = BLOCK) -> int:
    """The moving-block length for targets ``horizon_steps`` bars ahead (NT-041): consecutive targets share
    h - 1 bars, so a block shorter than a few horizons understates the noise (80 bars at h = 240 gave
    intervals 44% too narrow). ``max(base, BLOCK_PER_HORIZON x the longest horizon)``: 80 for the
    reference horizons (up to 20 bars), so today's numbers do not move."""
    steps = [int(h) for h in np.atleast_1d(horizon_steps)] or [1]
    return int(max(int(base), BLOCK_PER_HORIZON * max(steps)))


def block_bootstrap_counts(n: int, *, block: int = BLOCK, n_boot: int = BOOT_N, seed: int = 0) -> np.ndarray:
    """[n_boot, n] multiplicities of each bar in moving-block bootstrap resamples of a length-n series."""
    block = max(1, min(int(block), n))
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    flat = (idx + (np.arange(n_boot) * n)[:, None]).ravel()
    return np.bincount(flat, minlength=n_boot * n).reshape(n_boot, n).astype(float)


def ties(x: np.ndarray):
    """(order, starts, group): the sort order of x, where each tie group starts in it, and each sorted item's group."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    return order, starts, np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(x)]))


def w_group_midranks(W: np.ndarray, starts: np.ndarray, order: np.ndarray):
    """(G, mid): per resample (rows of W: multiplicities), the weight of each tie group and its mid-rank."""
    G = np.add.reduceat(np.take(W, order, axis=1), starts, axis=1)
    return G, np.cumsum(G, axis=1) - G + (G + 1.0) / 2.0


def w_pearson(W: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Weighted Pearson correlation of two [n] series per row of W; 0 where either side is constant."""
    a, b = a - a.mean(), b - b.mean()
    sw = W.sum(1)
    ma, mb = W @ a / sw, W @ b / sw
    cov, va, vb = W @ (a * b) / sw - ma * mb, W @ (a * a) / sw - ma * ma, W @ (b * b) / sw - mb * mb
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(va * vb)
    return np.where((va > 0) & (vb > 0), r, 0.0)


# ------------------------------------------------------------------- paired comparisons (NT-032, D-025)
# Building blocks for the paired comparator (neural_trade.experiments.comparator): a t-based paired
# interval, the Hodges-Lehmann estimator with its Wilcoxon-signed-rank interval (D-037's "robust
# estimator" amendment: the mean is sensitive to a single bad (seed, fold) pair; HL is not), and the
# Pocock two-look boundary for a pre-registered interim analysis.


def paired_t_ci(diffs, *, alpha: float = 0.05) -> Tuple[float, float, float, float]:
    """(mean, lo, hi, t_stat) of a paired sample on its own n - 1 degrees of freedom (n = len(diffs)
    finite pairs). NaN entries are dropped. Unlike :func:`mean_ci`, pairs are already one independent
    unit each (one seed x one judgement fold), so no ``steps`` correction applies here."""
    from scipy import stats as _st

    d = np.asarray(diffs, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2:
        m = float(d.mean()) if n else float("nan")
        return m, float("nan"), float("nan"), float("nan")
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    if se == 0.0:
        return m, m, m, float("inf") if m != 0 else 0.0
    t_stat = m / se
    tcrit = float(_st.t.ppf(1.0 - alpha / 2.0, n - 1))
    return m, m - tcrit * se, m + tcrit * se, t_stat


def hodges_lehmann(diffs) -> float:
    """The Hodges-Lehmann estimator: the median of the Walsh averages (d_i + d_j) / 2, i <= j.

    A robust alternative to the paired mean: unaffected by one extreme (seed, fold) pair the way a
    mean is, and consistent for the median of the paired-difference distribution under symmetry."""
    d = np.asarray(diffs, float)
    d = np.sort(d[np.isfinite(d)])
    n = len(d)
    if n == 0:
        return float("nan")
    i, j = np.triu_indices(n)
    walsh = (d[i] + d[j]) / 2.0
    return float(np.median(walsh))


def wilcoxon_hl_ci(diffs, *, alpha: float = 0.05) -> Tuple[float, float]:
    """(lo, hi): the EXACT distribution-free confidence interval for the Hodges-Lehmann estimator,
    from the exact null distribution of the Wilcoxon signed-rank statistic (no ties / zeros assumed).

    NaN, NaN when there are fewer than 4 finite pairs, OR when no interval at this confidence level
    exists at this n (an exact two-sided 1 - alpha interval needs n large enough that some subset sum
    has null probability <= alpha / 2; n = 5 cannot reach 95%, the smallest attainable two-sided level
    there being 1 - 2/32 = 93.75%). Reporting a 93.75% interval as "95%" would be worse than refusing
    it (NT-032 QA repair, D-046): a caller (:func:`neural_trade.experiments.comparator._estimate`)
    falls back to the t interval around the mean instead of mislabelling the confidence level."""
    d = np.asarray(diffs, float)
    d = np.sort(d[np.isfinite(d)])
    n = len(d)
    if n < 4:
        return float("nan"), float("nan")
    i, j = np.triu_indices(n)
    walsh = np.sort((d[i] + d[j]) / 2.0)
    N = len(walsh)
    # exact null distribution of W+ = sum of the ranks 1..n assigned a positive sign (2^n equally
    # likely sign patterns): counts[s] = the number of sign patterns summing to s.
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1.0
    for k in range(1, n + 1):
        shifted = counts.copy()
        shifted[k:] += counts[:-k]
        counts = shifted
    cdf = np.cumsum(counts / counts.sum())
    below = np.flatnonzero(cdf <= alpha / 2.0)
    if len(below) == 0:
        return float("nan"), float("nan")          # no exact interval reaches this confidence at this n
    c = int(below[-1]) + 1
    lo, hi = walsh[c - 1], walsh[N - c]
    return float(min(lo, hi)), float(max(lo, hi))


# Standard one-sided nominal per-look significance levels for a Pocock group-sequential boundary
# (equal information fractions, the classic O'Brien / Pocock tables; Pocock 1977). Two-sided alpha
# 0.05 gives a one-sided per-look alpha of about 0.0294 at two looks, matching the window-free plan's
# "about 0.030 per look" (D-037).
_POCOCK_TWO_SIDED = {1: {0.05: 0.05, 0.01: 0.01}, 2: {0.05: 0.0294, 0.01: 0.0056},
                    3: {0.05: 0.0221, 0.01: 0.0039}, 4: {0.05: 0.0182, 0.01: 0.0031},
                    5: {0.05: 0.0158, 0.01: 0.0026}}


def pocock_alpha(alpha: float, looks: int, *, one_sided: bool = True) -> float:
    """The per-look significance level of a Pocock group-sequential design with ``looks`` equally
    spaced interim analyses at overall two-sided ``alpha`` (0.05 or 0.01; nearest table value
    otherwise, looks 1-5). ``one_sided``: the per-look alpha for a one-sided test (half the two-sided
    table value, as the window-free plan uses for its t-test / coverage looks)."""
    looks = max(1, min(int(looks), 5))
    table = _POCOCK_TWO_SIDED[looks]
    key = min(table, key=lambda k: abs(k - alpha))
    two_sided = table[key]
    return two_sided / 2.0 if one_sided else two_sided


def w_spearman(W: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman correlation (Pearson on tie-averaged ranks) per weighted resample; 0 where a side is constant."""
    ox, sx, gx = ties(x)
    oy, sy, gy = ties(y)
    Gx, mx = w_group_midranks(W, sx, ox)
    Gy, my = w_group_midranks(W, sy, oy)
    group_x = np.empty(len(x), int)
    group_x[ox] = gx
    sw = W.sum(1)
    m = (sw + 1.0) / 2.0                                       # the mean rank of every resample
    cross = (np.take(W, oy, axis=1) * my[:, gy] * np.take(mx, group_x[oy], axis=1)).sum(1) / sw - m * m
    vx, vy = (Gx * mx * mx).sum(1) / sw - m * m, (Gy * my * my).sum(1) / sw - m * m
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cross / np.sqrt(vx * vy)
    return np.where((vx > 1e-9) & (vy > 1e-9), r, 0.0)
