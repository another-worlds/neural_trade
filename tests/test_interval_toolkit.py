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


# ------------------------------------------------------------------------- the band helpers the figures call
def test_chunk_mean_band_is_the_t_interval_of_the_chunk_se_with_a_floor_and_says_not_resolved_when_short():
    rng = np.random.default_rng(11)
    x = rng.normal(size=7200)
    chunk = ST.time_chunks(len(x), 15)
    mean, half, se, df = ST.chunk_mean_band(x, chunk)
    k_means = x.reshape(10, 720).mean(1)
    assert df == 9 and se == pytest.approx(k_means.std(ddof=1) / math.sqrt(10), rel=1e-9)
    assert half == pytest.approx(stats.t.ppf(0.975, 9) * se, rel=1e-9) and mean == pytest.approx(x.mean())
    assert ST.chunk_mean_band(x, chunk, floor_se=1.0)[2] == 1.0          # the i.i.d. floor wins when larger
    short = ST.time_chunks(1439, 15)
    assert short is None and math.isnan(ST.chunk_mean_band(x[:1439], short)[1])


def test_chunk_wilson_widens_with_regimes_and_rms_jackknife_brackets_the_rms():
    rng = np.random.default_rng(12)
    n = 7236
    chunk = ST.time_chunks(n, 15)
    iid = (rng.random(n) < 0.1).astype(float)
    regime = (rng.random(n) < np.repeat([0.02, 0.18], n // 2 + 1)[:n]).astype(float)   # two volatility regimes
    r0, lo0, hi0, ne0, df0 = ST.chunk_wilson(iid, chunk)
    r1, lo1, hi1, ne1, df1 = ST.chunk_wilson(regime, chunk)
    assert df0 == df1 == 9 and lo0 < r0 < hi0 and lo1 < r1 < hi1
    assert ne1 < 0.2 * n and (hi1 - lo1) > 2 * (hi0 - lo0)
    assert all(math.isnan(v) for v in ST.chunk_wilson(iid[:1000], ST.time_chunks(1000, 15))[1:4])
    e2 = rng.standard_t(4, n) ** 2
    rms, lo, hi = ST.rms_jackknife_ci(e2, chunk)
    assert rms == pytest.approx(math.sqrt(e2.mean())) and lo < rms < hi
    # the jackknife by hand: the rms with each chunk left out
    th = np.array([math.sqrt(e2[chunk != k].mean()) for k in range(10)])
    se = math.sqrt(0.9 * ((th - th.mean()) ** 2).sum())
    assert hi - rms == pytest.approx(stats.t.ppf(0.975, 9) * se, rel=1e-9)


# ------------------------------------------------------------------- NT-015 (1): the helpers live in the module
def test_the_figure_helpers_live_in_the_shared_module_and_the_figures_import_them_from_there():
    """NT-015 (1): one definition of each helper, in metrics.statistics; the figure modules' names are that object."""
    import inspect

    from neural_trade.visualization import analytics_delta as AD
    from neural_trade.visualization import analytics_direction as ADir
    from neural_trade.visualization import analytics_variance as AV
    from neural_trade.visualization import calibration_plots as CP

    assert AD._acf is ST.acf and AD.design_effect is ST.design_effect
    assert AD.newey_west_var_of_mean is ST.newey_west_var_of_mean
    assert AD.skill_half_width is ST.skill_half_width and AD.skill_vs_zero is ST.skill_vs_zero
    assert AV.lrv_factor is ST.lrv_factor and AV._circular_blocks is ST.circular_block_indices
    assert CP.reliability_bins is ST.reliability_bins and ADir.reliability_bins is ST.reliability_bins
    for mod in (AD, AV):
        src = inspect.getsource(mod)
        for name in ("def _acf(", "def design_effect(", "def newey_west_var_of_mean(", "def lrv_factor(",
                     "def _circular_blocks(", "def skill_half_width(", "def skill_vs_zero("):
            assert name not in src, f"{mod.__name__} still defines {name}"


def test_moved_helpers_unit():
    """acf, design_effect, newey_west_var_of_mean, lrv_factor, circular_block_indices and cluster_mean_se against
    closed forms."""
    rng = np.random.default_rng(15)
    x = rng.standard_normal(20000)
    r = ST.acf(x, 3)
    assert r[0] == 1.0 and np.all(np.abs(r[1:]) < 0.03)
    assert np.all(ST.acf(np.ones(50), 2) == 0)                         # a constant: all lags 0, lag 0 too
    ar = np.zeros(20000)
    e = rng.standard_normal(20000)
    for i in range(1, 20000):
        ar[i] = 0.5 * ar[i - 1] + e[i]
    assert ST.acf(ar, 2)[1:] == pytest.approx([0.5, 0.25], abs=0.03)
    # the Bartlett design effect of two AR(1)s with phi 0.5 over 3 lags: 1 + 2 sum (1 - k/4) 0.25^k
    ar2 = np.zeros(20000)
    e2 = rng.standard_normal(20000)
    for i in range(1, 20000):
        ar2[i] = 0.5 * ar2[i - 1] + e2[i]
    want = 1 + 2 * sum((1 - k / 4) * 0.25 ** k for k in (1, 2, 3))
    assert ST.design_effect(ar, ar2, 3) == pytest.approx(want, abs=0.1)
    # Newey-West variance of a mean: iid -> var / n; lag 0 the same
    assert ST.newey_west_var_of_mean(x, 0) == pytest.approx(np.var(x) / len(x), rel=1e-9)
    assert ST.newey_west_var_of_mean(x, 5) == pytest.approx(np.var(x) / len(x), rel=0.1)
    # lrv_factor of an indicator in runs of 10: about 10 at a lag of 3 runs; 1 for iid
    runs = np.repeat(rng.random(2000) < 0.3, 10)
    assert 5.0 < ST.lrv_factor(runs, 30) < 12.0
    assert 0.9 < ST.lrv_factor(rng.random(20000) < 0.3, 30) < 1.15
    # circular blocks: contiguous runs of `block` (mod n), reps rows of n
    idx = ST.circular_block_indices(103, 10, 4, np.random.default_rng(0))
    assert idx.shape == (4, 103) and idx.min() >= 0 and idx.max() < 103
    d = np.diff(idx, axis=1) % 103
    assert np.all(d[:, :9] == 1)                                       # the first block is contiguous
    # cluster_mean_se: the cluster sums; never below the binomial floor
    y = np.repeat([1.0, 0.0, 1.0, 0.0], 25)
    g = np.repeat(np.arange(4), 25)
    m = 0.5
    assert ST.cluster_mean_se(y, g) == pytest.approx(math.sqrt(4 * (25 * 0.5) ** 2) / 100)
    assert ST.cluster_mean_se(y, np.arange(100)) == pytest.approx(math.sqrt(m * (1 - m) / 100))


# ------------------------------------------------------------------ NT-015 (2): one reliability function
def test_reliability_table_and_the_direction_rows_call_one_function_with_identical_half_widths(monkeypatch):
    """NT-015 (2): the calibration explorer's table and the direction figure's rows are the same rows on the same
    input, and both go through metrics.statistics.reliability_bins."""
    from neural_trade.visualization import analytics_direction as ADir
    from neural_trade.visualization import calibration_plots as CP

    rng = np.random.default_rng(21)
    n = 5000
    p = 0.5 + 0.1 * np.tanh(rng.standard_normal(n))
    lab = np.repeat(rng.random(n // 20) < 0.5, 20).astype(float)       # overlapping outcomes: runs
    for steps in (1, 15):
        table = CP.reliability_table(lab, p, 10, lag=steps)
        rows = ADir.reliability_rows(lab, p, None, n_bins=10, steps=steps)
        np.testing.assert_array_equal(table, rows[:, :5])               # identical half-widths, bit for bit
        assert np.all(np.isfinite(table[:, 3:5]))
    calls = []

    def spy(*a, **k):
        calls.append(k.get("steps"))
        return ST.reliability_bins(*a, **k)

    monkeypatch.setattr(CP, "reliability_bins", spy)
    monkeypatch.setattr(ADir, "reliability_bins", spy)
    CP.reliability_table(lab, p, 10, lag=15)
    ADir.reliability_rows(lab, p, None, steps=15)
    assert calls == [15, 15]


# ------------------------------------------------------------------ NT-015 (3): the PIT band per bin
def test_pit_band_is_per_bin_and_wider_at_the_edges_on_overlapping_heavy_tailed_data():
    """NT-015 (3): on overlapping (h = 15) heavy-tailed errors whose volatility comes in regimes, a calibrated-looking
    sigma's PIT tails come in bursts, so the edge bins' half-width is at least the centre bins'."""
    from scipy.signal import lfilter
    from scipy.stats import norm

    from neural_trade.visualization.analytics_variance import pit_band

    rng = np.random.default_rng(3)
    n, h = 14851, 15
    lv = lfilter([math.sqrt(1 - 0.999 ** 2)], [1, -0.999], rng.standard_normal(n + h))
    r1 = np.exp(0.8 * lv) * rng.standard_t(4, n + h)                  # 1-bar moves, heavy tails, vol regimes
    y = np.convolve(r1, np.ones(h), "valid")[:n]                       # overlapping 15-bar targets
    sig = np.sqrt(h) * np.sqrt(np.mean(r1 * r1))                       # one constant sigma (regimes not seen)
    pit = norm.cdf(y / sig)
    edges = np.linspace(0, 1, 21)
    chunk = ST.time_chunks(n, h)
    hw = pit_band(pit, edges, chunk)
    assert hw.shape == (20,) and np.all(np.isfinite(hw))
    assert min(hw[0], hw[-1]) >= max(hw[9], hw[10])
    # each bin's half-width is the chunk t band of its share, in density units
    inside0 = (pit < edges[1]).astype(float)
    assert hw[0] == pytest.approx(ST.chunk_mean_band(inside0, chunk)[1] / 0.05, rel=1e-12)
    assert np.all(np.isnan(pit_band(pit[:1400], edges, ST.time_chunks(1400, h))))   # short block: not resolved


# --------------------------------------------------------- NT-446 (2): the chunk rule of each figure interval
def test_reliability_bins_never_go_below_the_binomial_band():
    """Bin b holds the bars t with t mod 10 = b (72 in each of the 10 chunks), and their labels alternate, so every
    chunk's residual sum is 0 and the chunk standard error is 0: the band is the binomial one times the t, never
    narrower (as both rules before NT-446)."""
    n = 7200
    t = np.arange(n)
    p = (t % 10) / 10 + 0.05
    lab = ((t // 10) % 2).astype(float)
    rows = ST.reliability_bins(lab, p, steps=15)
    assert np.all(rows[:, 1] == 0.5) and np.all(rows[:, 6] == 9)
    assert rows[:, 5] == pytest.approx(np.sqrt(0.25 / rows[:, 2]), rel=1e-12)
    assert rows[:, 4] - rows[:, 1] == pytest.approx(stats.t.ppf(0.975, 9) * rows[:, 5], rel=1e-12)


def test_chunk_corr_band_is_the_t_band_of_the_delta_method_mean():
    rng = np.random.default_rng(31)
    n = 7236
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    chunk = ST.time_chunks(n, 15)
    r, half, df = ST.chunk_corr_band(a, b, chunk)
    sa, sb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    u = sa * sb - r * (sa * sa + sb * sb) / 2
    assert r == pytest.approx(np.corrcoef(a, b)[0, 1], abs=1e-12) and df == 9
    assert half == pytest.approx(stats.t.ppf(0.975, 9) * ST.chunk_mean_se(u, chunk)[1], rel=1e-12)
    assert 0.5 * 1.96 / math.sqrt(n) < half < 3.0 * 1.96 / math.sqrt(n)        # iid: near the textbook band
    # a shared volatility regime: the product a * b is heteroskedastic and persistent, the band widens
    vol = np.repeat(np.exp(rng.normal(0, 1, n // 200 + 1)), 200)[:n]
    _, half_v, _ = ST.chunk_corr_band(a * vol, b * vol, chunk)
    assert half_v > 1.5 * half
    assert math.isnan(ST.chunk_corr_band(a[:1000], b[:1000], ST.time_chunks(1000, 15))[1])


def test_chunk_skill_half_width_is_the_chunk_t_band_of_the_linearised_ratio():
    rng = np.random.default_rng(32)
    n = 7236
    y = rng.standard_normal(n)
    pred = 0.1 * y + 0.3 * rng.standard_normal(n)
    chunk = ST.time_chunks(n, 15)
    ey2 = np.mean(y * y)
    loss = pred * pred - 2 * y * pred
    z = (loss - np.mean(loss) / ey2 * y * y) / ey2
    want = stats.t.ppf(0.975, 9) * ST.chunk_mean_se(z, chunk)[1]
    assert ST.chunk_skill_half_width(y, pred, chunk) == pytest.approx(want, rel=1e-12)
    assert math.isnan(ST.chunk_skill_half_width(y, pred, None))
    assert ST.skill_half_width(y, pred, steps=1) == pytest.approx(1.959964 * math.sqrt(np.var(z) / n), rel=1e-3)


def test_chunk_gap_ci_is_the_delete_a_chunk_jackknife_of_the_accuracy_gap():
    rng = np.random.default_rng(33)
    n = 7236
    correct = (rng.random(n) < 0.52).astype(float)
    high = rng.random(n) < 0.5
    chunk = ST.time_chunks(n, 15)
    gap, lo, hi, df = ST.chunk_gap_ci(correct, high, chunk)
    th = np.array([correct[(chunk != k) & high].mean() - correct[(chunk != k) & ~high].mean() for k in range(10)])
    se = math.sqrt(0.9 * ((th - th.mean()) ** 2).sum())
    assert gap == pytest.approx(correct[high].mean() - correct[~high].mean()) and df == 9
    assert hi - gap == pytest.approx(stats.t.ppf(0.975, 9) * se, rel=1e-12) and lo < gap < hi
    assert math.isnan(ST.chunk_gap_ci(correct, high, None)[1])


def test_the_variance_rows_chunk_helpers_match_a_hand_jackknife():
    from neural_trade.visualization.analytics_variance import binned_rms, binned_rms_chunked, spearman_diff_chunk_ci

    rng = np.random.default_rng(34)
    n = 7236
    sig = np.exp(rng.normal(0, 0.3, n))
    e = sig * rng.standard_t(5, n)
    chunk = ST.time_chunks(n, 15)
    t = binned_rms_chunked(sig, e, chunk, 12)
    np.testing.assert_array_equal(t[:, [0, 1, 2, 3, 6]], binned_rms(sig, e, 12, reps=0)[:, [0, 1, 2, 3, 6]])
    order = np.argsort(sig, kind="mergesort")
    p0 = np.array_split(order, 12)[0]
    e2 = np.full(n, np.nan)
    e2[p0] = e[p0] ** 2
    assert (t[0, 4], t[0, 5]) == pytest.approx(ST.rms_jackknife_ci(e2, chunk)[1:], rel=1e-12)
    u = sig * np.exp(rng.normal(0, 0.5, n))
    lo, hi = spearman_diff_chunk_ci(sig, u, e ** 2, chunk)
    d0 = stats.spearmanr(u, e ** 2).correlation - stats.spearmanr(sig, e ** 2).correlation
    th = np.array([stats.spearmanr(u[chunk != k], e[chunk != k] ** 2).correlation
                   - stats.spearmanr(sig[chunk != k], e[chunk != k] ** 2).correlation for k in range(10)])
    se = math.sqrt(0.9 * ((th - th.mean()) ** 2).sum())
    q = stats.t.ppf(0.975, 9)
    assert (lo, hi) == pytest.approx((d0 - q * se, d0 + q * se), rel=1e-9)
    assert all(math.isnan(v) for v in spearman_diff_chunk_ci(sig, u, e ** 2, None))
