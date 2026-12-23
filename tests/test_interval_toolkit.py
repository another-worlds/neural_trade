"""NT-446 and NT-015: the overlap- and regime-aware interval toolkit of the shared statistics module (numpy only).

The rule (runs/impl_logs/nt-446/interval_rule_study.md): NT-127's chunks for every interval that is not a
Diebold-Mariano cell. The block is cut into K = min(10, n // 720) contiguous chunks; a mean's standard error comes from
the chunk sums of its residuals, a smooth statistic's from the delete-a-chunk jackknife, and both are read against a
Student t on K - 1 degrees of freedom. Fewer than two chunks: no interval ("not resolved").
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats
from scipy.special import gammaln, ndtri_exp

from neural_trade.metrics import statistics as ST


# ------------------------------------------------------------------------------- NT-446 (7): t_to_normal_z's tail
def _student_t_log_tail(t: float, df: float) -> float:
    """log P(T > t) for a huge t from the density's leading term, written independently of the module:
    f(t) ~ K t^-(df+1), K = Gamma((df+1)/2) / (sqrt(df pi) Gamma(df/2)) df^((df+1)/2), so P(T > t) ~ K t^-df / df."""
    log_k = gammaln((df + 1) / 2) - 0.5 * math.log(df * math.pi) - gammaln(df / 2) + (df + 1) / 2 * math.log(df)
    return log_k - math.log(df) - df * math.log(t)


@pytest.mark.parametrize("df", [4, 9])
@pytest.mark.parametrize("t", [1e100, 1e300])
def test_t_to_normal_z_far_tail_fallback_matches_the_density_leading_term(t, df):
    """Beyond a double scipy's log tail is -inf and the module falls back to the tail's leading term; its constants
    (the log(0.5), the power df / 2 of x = df / (df + t^2)) are pinned against an independent formula."""
    assert not math.isfinite(float(stats.t.logsf(t, df)))           # the fallback branch is the one exercised
    want = -float(ndtri_exp(_student_t_log_tail(t, df)))
    assert ST.t_to_normal_z(t, df) == pytest.approx(want, rel=1e-10)
    assert ST.t_to_normal_z(-t, df) == pytest.approx(-want, rel=1e-10)


def test_t_to_normal_z_fallback_joins_the_exact_tail_where_both_exist():
    """Where scipy's tail is still finite the leading term is already exact to many digits: the two branches meet."""
    df, t = 9, 1e30
    exact = float(stats.t.logsf(t, df))
    assert math.isfinite(exact)
    assert _student_t_log_tail(t, df) == pytest.approx(exact, rel=1e-12)


# ------------------------------------------------------------------- NT-446 (7): chunks are cut over scored bars
def test_batch_means_chunks_are_cut_over_the_scored_bars_when_unscored_bars_bunch():
    """NaN (unscored) bars bunched in one stretch: the chunks are equal runs of the SCORED bars in time order, not
    equal stretches of time averaged with nanmean (the two differ when the NaN bunch)."""
    rng = np.random.default_rng(7)
    n = 6000
    x = rng.normal(0.05, 1.0, n) + np.repeat(rng.normal(0, 0.5, 12), n // 12)   # level shifts: chunk means differ
    x[: n // 2][rng.random(n // 2) < 0.8] = np.nan                   # 80% unscored in the first half only
    kept = x[np.isfinite(x)]
    k = 6
    means = np.array([c.mean() for c in np.array_split(kept, k)])
    want = kept.mean() / (means.std(ddof=1) / math.sqrt(k))
    t, df = ST.batch_means_t(x, k)
    assert (t, df) == (pytest.approx(want, rel=1e-12), k - 1)
    by_time = np.array([np.nanmean(c) for c in np.array_split(x, k)])  # the other cut: equal stretches of time
    t_time = np.nanmean(x) / (by_time.std(ddof=1) / math.sqrt(k))
    assert abs(t_time - want) > 0.05 * abs(want)                     # the test tells the two cuts apart
    # dm_z counts the scored bars for its chunks and cuts them the same way
    k_dm = ST.dm_chunks(kept.size, 15)
    t_dm, _ = ST.batch_means_t(x, k_dm)
    assert ST.dm_z(np.zeros(n), x, 15) == pytest.approx(ST.t_to_normal_z(t_dm, k_dm - 1), rel=1e-12)


# --------------------------------------------------------------------------------------------- the toolkit
def test_chunk_labels_cut_like_batch_means_and_time_chunks_follow_the_dm_rule():
    lab = ST.chunk_labels(7236, 10)
    assert lab.shape == (7236,) and lab.min() == 0 and lab.max() == 9
    assert (np.diff(lab) >= 0).all()                                 # contiguous, in time order
    sizes = np.bincount(lab)
    assert sizes.max() - sizes.min() <= 1 and sizes.sum() == 7236
    assert [len(c) for c in np.array_split(np.arange(7236), 10)] == sizes.tolist()
    assert ST.time_chunks(1439, 15) is None                         # fewer than two 720-bar chunks: not resolved
    assert ST.time_chunks(1440, 15).max() == 1
    assert ST.time_chunks(3000, 15).max() == 3
    assert ST.time_chunks(100_000, 15).max() == ST.DM_CHUNKS - 1


def test_chunk_mean_se_is_batch_means_over_all_bars_and_cluster_robust_over_a_subset():
    rng = np.random.default_rng(3)
    n = 7200                                                         # ten equal chunks: exactly batch means
    x = rng.normal(0, 1, n) + np.repeat(rng.normal(0, 0.3, 36), n // 36 + 1)[:n]
    lab = ST.time_chunks(n, 15)
    k = lab.max() + 1
    mean, se, df = ST.chunk_mean_se(x, lab)
    cm = np.array([c.mean() for c in np.array_split(x, k)])
    assert mean == pytest.approx(x.mean())
    assert df == k - 1
    assert se == pytest.approx(cm.std(ddof=1) / math.sqrt(k), rel=1e-6)   # the batch-means standard error
    t, _ = ST.batch_means_t(x, k)
    assert mean / se == pytest.approx(t, rel=1e-6)
    # a subset (a bin): residual sums per chunk, G / (G - 1) small-sample factor over the chunks that hold members
    members = rng.random(n) < 0.1
    m, se_b, df_b = ST.chunk_mean_se(x, lab, members)
    r = np.bincount(lab[members], weights=x[members] - x[members].mean(), minlength=k)
    want = math.sqrt(k / (k - 1) * float(r @ r)) / members.sum()
    assert (m, se_b, df_b) == (pytest.approx(x[members].mean()), pytest.approx(want), k - 1)
    # not resolved: no chunks, or members in one chunk only
    assert math.isnan(ST.chunk_mean_se(x, None)[1])
    one = np.zeros(n, bool)
    one[:50] = True
    assert ST.chunk_mean_se(x, lab, one)[2] == 0 and math.isnan(ST.chunk_mean_se(x, lab, one)[1])


def test_chunk_factor_is_one_for_independent_samples_and_large_for_regimes():
    rng = np.random.default_rng(11)
    n = 14_400
    lab = ST.time_chunks(n, 15)
    iid = rng.normal(0, 1, (200, n))
    f = np.array([ST.chunk_factor(row, lab)[0] for row in iid])
    assert 0.9 < np.mean(f) < 1.4                                    # about 1, floored at 1
    regime = rng.normal(0, 1, n) + np.repeat(rng.normal(0, 1, 20), n // 20)   # 720-bar level regimes
    assert ST.chunk_factor(regime, lab)[0] > 50
    assert ST.chunk_factor(np.ones(n), lab) == (1.0, lab.max())
    assert math.isnan(ST.chunk_factor(regime, None)[0])


def test_jackknife_of_a_mean_equals_batch_means_and_the_t_interval_uses_k_minus_1_df():
    rng = np.random.default_rng(5)
    n = 7200
    x = rng.normal(0.1, 1, n)
    lab = ST.time_chunks(n, 15)
    W = ST.chunk_jackknife_weights(n, lab)
    assert W.shape == (10, n) and set(np.unique(W)) == {0.0, 1.0}
    assert (W.sum(1) == n - np.bincount(lab)).all()
    theta_del = (W @ x) / W.sum(1)
    se, df = ST.jackknife_se(theta_del)
    _, se_bm, df_bm = ST.chunk_mean_se(x, lab)
    assert (se, df) == (pytest.approx(se_bm, rel=1e-9), df_bm)      # equal chunks: the jackknife is batch means
    lo, hi, se2, df2 = ST.chunk_jackknife_ci(x.mean(), theta_del)
    half = stats.t.ppf(0.975, 9) * se
    assert (lo, hi) == (pytest.approx(x.mean() - half), pytest.approx(x.mean() + half))
    assert ST.t_critical(9) == pytest.approx(2.2621571627)
    assert ST.t_critical(None) == ST.Z95 and math.isnan(ST.t_critical(0))
    assert math.isnan(ST.chunk_jackknife_ci(1.0, [0.5])[0])         # one chunk: not resolved


def test_chunk_intervals_hold_their_size_where_short_bandwidths_do_not():
    """The point of NT-446 in one seeded check: a mean of a series with a persistent component (a unit AR(1) with phi
    0.995, the forecasts' persistence in NT-127's simulator) that carries half the long-run variance. A Bartlett lag
    of 2 x 15 bars misses the true mean in about 15% of the draws; the chunk interval in about 6%. (When such a
    component carries 80-97% of the long-run variance, 723-bar chunks reach 0.08-0.10 too, and Bartlett 0.32-0.56.)"""
    from scipy.signal import lfilter

    from neural_trade.metrics.statistics import long_run_variance

    rng = np.random.default_rng(446)
    n, draws, phi = 7236, 300, 0.995
    miss_chunks = miss_bartlett = 0
    lab = ST.time_chunks(n, 15)
    for _ in range(draws):
        level = lfilter([math.sqrt(1 - phi * phi)], [1.0, -phi], rng.normal(0, 1, n), zi=[phi * rng.normal()])[0]
        x = 0.05 * level + rng.normal(0, 1, n)
        m, se, df = ST.chunk_mean_se(x, lab)
        miss_chunks += abs(m) > ST.t_critical(df) * se
        miss_bartlett += abs(m) > 1.96 * math.sqrt(long_run_variance(x, 30) / n)
    assert miss_chunks / draws <= 0.08
    assert miss_bartlett / draws > 0.12
