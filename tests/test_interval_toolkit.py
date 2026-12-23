"""NT-446 and NT-015: the overlap- and regime-aware interval toolkit of the shared statistics module (numpy only).

The choices (runs/impl_logs/nt-446/interval_rule_study.md, by the rule committed before the run): the report's ranked
metrics and the rank-correlation difference use NT-127's chunks (K = min(10, n // 720) contiguous chunks, the
delete-a-chunk jackknife, a Student t on K - 1 degrees of freedom; fewer than two chunks: "not resolved"); the
reliability bars keep their clusters and the decile means their Newey-West band; the other bands keep their rules.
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
    se_bm = x.reshape(10, 720).mean(1).std(ddof=1) / math.sqrt(10)
    assert (se, df) == (pytest.approx(se_bm, rel=1e-9), 9)          # equal chunks: the jackknife is batch means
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
    k = ST.dm_chunks(n, 15)
    for _ in range(draws):
        level = lfilter([math.sqrt(1 - phi * phi)], [1.0, -phi], rng.normal(0, 1, n), zi=[phi * rng.normal()])[0]
        x = 0.05 * level + rng.normal(0, 1, n)
        t, df = ST.batch_means_t(x, k)
        miss_chunks += abs(t) > ST.t_critical(df)
        miss_bartlett += abs(x.mean()) > 1.96 * math.sqrt(long_run_variance(x, 30) / n)
    assert miss_chunks / draws <= 0.08
    assert miss_bartlett / draws > 0.12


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
    """acf, design_effect, newey_west_var_of_mean, lrv_factor, circular_block_indices and skill_half_width against
    closed forms."""
    rng = np.random.default_rng(15)
    x = rng.standard_normal(20000)
    r = ST.acf(x, 3)
    assert r[0] == 1.0 and np.all(np.abs(r[1:]) < 0.03)
    assert np.array_equal(ST.acf(np.ones(50), 2), [1.0, 0.0, 0.0])     # a constant: lag 0 is 1, the others 0
    ar = np.zeros(20000)
    e = rng.standard_normal(20000)
    for i in range(1, 20000):
        ar[i] = 0.5 * ar[i - 1] + e[i]
    assert ST.acf(ar, 2)[1:] == pytest.approx([0.5, 0.25], abs=0.03)
    # the design effect of two independent AR(1)s with phi 0.5: 1 + 2 sum_k 0.25^k over 10 x steps = 30 lags, unweighted
    ar2 = np.zeros(20000)
    e2 = rng.standard_normal(20000)
    for i in range(1, 20000):
        ar2[i] = 0.5 * ar2[i - 1] + e2[i]
    want = 1 + 2 * sum(0.25 ** k for k in range(1, 31))                # about 5 / 3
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
    # skill_half_width: Z95 x the Newey-West se of the linearised loss ratio z (lag 2 x steps; 0 at one step)
    y = rng.standard_normal(7236)
    pred = 0.1 * y + 0.3 * rng.standard_normal(7236)
    ey2 = np.mean(y * y)
    loss = pred * pred - 2 * y * pred
    z = (loss - np.mean(loss) / ey2 * y * y) / ey2
    assert ST.skill_half_width(y, pred, steps=1) == pytest.approx(ST.Z95 * math.sqrt(np.var(z) / len(z)), rel=1e-9)
    assert ST.skill_half_width(y, pred, steps=15) == pytest.approx(
        ST.Z95 * math.sqrt(ST.newey_west_var_of_mean(z, 30)), rel=1e-12)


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
    hw, fac = pit_band(pit, edges, 3 * h)
    assert hw.shape == fac.shape == (20,) and np.all(np.isfinite(hw))
    assert min(hw[0], hw[-1]) >= max(hw[9], hw[10])
    # each bin's half-width: the binomial variance of a 0.05 share times that bin's own Bartlett factor, density units
    f0 = ST.lrv_factor(pit < edges[1], 3 * h)
    assert fac[0] == pytest.approx(f0, rel=1e-12)
    assert hw[0] == pytest.approx(1.96 * math.sqrt(0.05 * 0.95 * f0 / n) / 0.05, rel=1e-12)
    # the mean factor over the bins gives the one band the figure drew before NT-015 (3)
    one = 1.96 * math.sqrt(0.05 * 0.95 * fac.mean() / n) / 0.05
    assert hw.min() < one < hw.max()


# --------------------------------------------------------- NT-446 (2): the chunk rule of each figure interval
def test_reliability_bins_never_go_below_the_binomial_band_and_cluster_by_max_80_2h():
    """Bin b holds the bars t with t mod 10 = b (8 in each 80-bar cluster), and their labels alternate every 10 bars,
    so every cluster's residual sum is 0: the band is the binomial one, never narrower. Labels in runs of 400 bars
    widen it (sqrt(8): 8 shared outcomes per cluster); the cluster length is max(80, 2 x steps), the rule NT-446's study kept."""
    n = 7200
    t = np.arange(n)
    p = (t % 10) / 10 + 0.05
    lab = ((t // 10) % 2).astype(float)
    rows = ST.reliability_bins(lab, p, steps=15)
    assert rows.shape == (10, 6) and np.all(rows[:, 1] == 0.5)
    assert rows[:, 5] == pytest.approx(np.sqrt(0.25 / rows[:, 2]), rel=1e-12)
    assert rows[:, 4] - rows[:, 1] == pytest.approx(ST.Z95 * rows[:, 5], rel=1e-12)
    runs = ((t // 400) % 2).astype(float)
    wide = ST.reliability_bins(runs, p, steps=15)
    assert wide[:, 5] == pytest.approx(math.sqrt(8) * np.sqrt(0.25 / wide[:, 2]), rel=1e-12)
    # the cluster sums by hand, for bin 0 at steps 15 (80-bar clusters) and steps 60 (120-bar clusters)
    for steps, blk in ((15, 80), (60, 120)):
        y = runs[t % 10 == 0]
        sums = np.bincount(t[t % 10 == 0] // blk, weights=y - y.mean())
        want = max(math.sqrt(float(sums @ sums)) / len(y), math.sqrt(0.25 / len(y)))
        assert ST.reliability_bins(runs, p, steps=steps)[0, 5] == pytest.approx(want, rel=1e-12)
    # independent samples: the binomial band with 1.96, unclipped (the calibration explorer's lag=0 before NT-015)
    ind = ST.reliability_bins(lab, p, independent=True)
    assert ind[:, 4] - ind[:, 1] == pytest.approx(1.96 * np.sqrt(0.25 / ind[:, 2]), rel=1e-12)


def test_the_rank_correlation_difference_is_the_hand_jackknife():
    from neural_trade.visualization.analytics_variance import spearman_diff_chunk_ci

    rng = np.random.default_rng(34)
    n = 7236
    sig = np.exp(rng.normal(0, 0.3, n))
    e = sig * rng.standard_t(5, n)
    chunk = ST.time_chunks(n, 15)
    u = sig * np.exp(rng.normal(0, 0.5, n))
    lo, hi = spearman_diff_chunk_ci(sig, u, e ** 2, chunk)
    d0 = stats.spearmanr(u, e ** 2).correlation - stats.spearmanr(sig, e ** 2).correlation
    th = np.array([stats.spearmanr(u[chunk != k], e[chunk != k] ** 2).correlation
                   - stats.spearmanr(sig[chunk != k], e[chunk != k] ** 2).correlation for k in range(10)])
    se = math.sqrt(0.9 * ((th - th.mean()) ** 2).sum())
    q = stats.t.ppf(0.975, 9)
    assert (lo, hi) == pytest.approx((d0 - q * se, d0 + q * se), rel=1e-9)
    assert all(math.isnan(v) for v in spearman_diff_chunk_ci(sig, u, e ** 2, None))


# ------------------------------------------------------------------------------- NT-446 rule 4: a block too short
RULE4 = [("reliability bars", 7236), ("decile bars", 7236), ("confidence gap", 3000)]


@pytest.mark.parametrize("interval, length", RULE4)
def test_short_block_note_is_given_just_under_the_held_length_and_not_at_it(interval, length):
    """NT-446 rule 4: one helper decides, from the lengths at which the study measured each rule-2 interval holding
    its size (runs/impl_logs/nt-446/interval_rule_study.md, "The selection rule applied")."""
    assert ST.SIZE_HELD_FROM[interval] == length
    note = ST.short_block_note(interval, length - 1)
    assert note.startswith(f"{interval} too narrow at this length when vol regimes last (NT-446): do not read ")
    assert note.endswith(f" outside its band as established; judge on a block of at least {length:,} bars")
    assert "sample" not in note                                   # the study measured blocks of bars
    assert ST.short_block_note(interval, length - 1, sep="<br>") == note.replace("(NT-446): ", "(NT-446):<br>", 1)
    assert ST.short_block_note(interval, length) == "" == ST.short_block_note(interval, 2 * length)


def _rule4_frame(n, seed=0):
    """conftest's viz_frame (a weak, real edge) at ``n`` samples."""
    from neural_trade.evaluation.frame import PredictionFrame

    rng = np.random.default_rng(seed)
    hs = ("h0", "h1", "h2")
    sigma = rng.uniform(60, 240, (n, 3))
    signal = rng.normal(0, 1, (n, 3))
    y = 0.2 * signal * sigma + rng.normal(0, 1, (n, 3)) * sigma
    p = 1 / (1 + np.exp(-0.4 * signal))
    d = {h: 0.3 * signal[:, i] * sigma[:, i] for i, h in enumerate(hs)}
    return PredictionFrame(
        y=y, last_close=np.full(n, 100_000.0), delta=d, direction_prob={h: p[:, i] for i, h in enumerate(hs)},
        variance_scaled={h: (sigma[:, i] / 100.0) ** 2 for i, h in enumerate(hs)}, pred_scale=100.0,
        direction_prob_calibrated={h: 0.5 + 0.8 * (p[:, i] - 0.5) for i, h in enumerate(hs)},
        intervals={h: (d[h] - 1.645 * sigma[:, i], d[h] + 1.645 * sigma[:, i]) for i, h in enumerate(hs)})


def test_direction_figure_says_its_reliability_bars_are_too_narrow_under_7236_bars():
    """NT-446 rule 4: under 7,236 bars one visible note under the reliability row says so (a static render shows
    it), and so does the bars' hover; no row moves, and a block of 7,236 bars gets neither. The bars stay (D-014)."""
    from neural_trade.visualization.analytics_direction import direction_analytics_figure

    note = ST.short_block_note("reliability bars", 7235, sep="<br>")
    figs = {n: direction_analytics_figure(_rule4_frame(n)) for n in (7235, 7236)}
    for n, fig in figs.items():
        says = n < 7236
        bars = [t for t in fig.data if t.type == "scatter" and t.legendgroup == "cal" and t.error_y.array is not None]
        assert len(bars) == 3
        assert all((note in t.hovertemplate) is says for t in bars)
        assert [a.text for a in fig.layout.annotations if a.text == note] == ([note] if says else [])
    short, ref = figs[7235].layout, figs[7236].layout
    assert (short.height, short.margin.t, short.margin.b) == (ref.height, ref.margin.t, ref.margin.b)
    assert short.title.text.count("<br>") == ref.title.text.count("<br>")
    assert [d.domain.y for d in figs[7235].data if d.type == "table"] == [d.domain.y for d in figs[7236].data
                                                                          if d.type == "table"]


@pytest.mark.parametrize("n, says", [(7235, True), (7236, False)])
def test_delta_figure_says_its_decile_bars_are_too_narrow_under_7236_samples(n, says):
    """NT-446 rule 4: under 7,236 samples the figure says so under its table, where a saved picture shows it, and in the
    decile bars' hover; the bars stay (D-014) and no panel gets shorter."""
    from neural_trade.visualization.analytics_delta import BINNED_NAME, delta_analytics_figure

    note = ST.short_block_note("decile bars", 7235, sep="<br>")
    fig = delta_analytics_figure(_rule4_frame(n))
    bars = [t for t in fig.data if t.name == BINNED_NAME and t.error_y.array is not None]
    assert len(bars) == 3
    assert all((note in t.hovertemplate) is says for t in bars)
    foot = [a.text for a in fig.layout.annotations if "Magnitude ordering" in (a.text or "")]
    assert len(foot) == 1 and foot[0].endswith("<br>" + note) is says and foot[0].count(note) == int(says)
    lay = fig.layout
    plot = lay.height - lay.margin.t - lay.margin.b
    panels = {ax: round(plot * (getattr(lay, ax).domain[1] - getattr(lay, ax).domain[0])) for ax in
              ("yaxis", "yaxis4", "yaxis7", "yaxis10")}
    ref = delta_analytics_figure(_rule4_frame(7236)).layout
    ref_plot = ref.height - ref.margin.t - ref.margin.b
    for ax, px in panels.items():
        assert abs(px - ref_plot * (getattr(ref, ax).domain[1] - getattr(ref, ax).domain[0])) <= 1.0, ax


@pytest.mark.parametrize("n, says", [(2999, True), (3000, False)])
def test_confidence_figure_says_its_gap_is_too_narrow_under_3000_bars(n, says, tmp_path):
    """NT-446 rule 4: under 3,000 bars two more subtitle lines say so and what to do, once, and the top margin makes
    room for them; the note about the eval report's gaps (here: no report at the path given) stays beside it."""
    from neural_trade.visualization.analytics_confidence import confidence_analytics_figure

    fig = confidence_analytics_figure(_rule4_frame(n), report=tmp_path / "absent_report.json")
    text = fig.layout.title.text
    assert text.count(ST.short_block_note("confidence gap", 2999, sep="<br>")) == (1 if says else 0)
    assert "(no eval report at absent_report.json)" in text
    assert fig.layout.margin.t == (268 if says else 232)


@pytest.mark.parametrize("n, says", [(7235, True), (7236, False)])
def test_calibration_explorer_says_its_clustered_bars_are_too_narrow_under_7236_samples(n, says):
    """NT-446 rule 4 for the explorer's clustered band (overlapping outcomes); its binomial band for independent
    samples was not measured and gets no note."""
    from neural_trade.visualization.calibration_plots import reliability_figure

    rng = np.random.default_rng(3)
    p = rng.uniform(0.3, 0.7, n)
    y = (rng.uniform(size=n) < p).astype(float)
    note = ST.short_block_note("reliability bars", 7235, sep="<br>")
    assert (note in reliability_figure(y, p, horizon_steps=15).layout.title.text) is says
    assert note not in reliability_figure(y, p).layout.title.text


def test_calibration_explorer_judges_the_block_by_its_bars_not_by_the_samples_outside_the_deadband():
    """QA of NT-446: the reference block has 7,236 bars but about 5,700 labelled samples at h1. The note's length is in
    bars, so the explorer takes the block's bars (n_bars; the notebook passes len(labels before the mask))."""
    from neural_trade.visualization.calibration_plots import reliability, reliability_figure

    rng = np.random.default_rng(4)
    p = rng.uniform(0.3, 0.7, 5697)
    y = (rng.uniform(size=5697) < p).astype(float)
    note = ST.short_block_note("reliability bars", 7235, sep="<br>")
    assert note not in reliability_figure(y, p, horizon_steps=15, n_bars=7236).layout.title.text
    assert note in reliability_figure(y, p, horizon_steps=15, n_bars=7235).layout.title.text
    assert note in reliability_figure(y, p, horizon_steps=15).layout.title.text     # no length given: the samples
    data = {"labels": y, "p_raw": p, "n_bars": 7236}
    assert note not in reliability(data, horizon_steps=15).layout.title.text


def test_calibration_ui_passes_the_blocks_bars_to_the_explorer():
    """The notebook's explorer gives reliability_figure the block's length in bars (len of the unmasked labels)."""
    import inspect

    from neural_trade.notebook import calibration_ui

    src = inspect.getsource(calibration_ui)
    assert "n_bars=len(lab)" in src and "lab, mask = direction_labels_np(" in src


@pytest.mark.parametrize("n, says", [(2999, True), (3000, False)])
def test_report_confidence_gap_table_names_its_rule_and_says_when_it_is_too_narrow(n, says):
    """NT-446 rule 4 in the evaluation report: the table names its interval, and under 3,000 bars says what to do and
    marks each verdict as not established."""
    from neural_trade.core.config import Config
    from neural_trade.evaluation.report import evaluate

    md = evaluate(_rule4_frame(n), Config()).to_markdown()
    sec = md.split("## Confidence gap", 1)[1].split("\n## ", 1)[0]
    assert "95% CI: paired moving-block bootstrap, blocks of max(80, " in sec
    assert (ST.short_block_note("confidence gap", 2999) in sec) is says
    rows = [r for r in sec.splitlines() if r.startswith("| h") and not r.startswith("| horizon")]
    assert len(rows) == 3 and all(r.endswith("(not established: under 3,000 bars) |") is says for r in rows)


def test_delta_table_corr_band_row_carries_the_rule_5_caveat():
    from neural_trade.visualization.analytics_tables import CORR_BAND_ROW, delta_quality_table

    df = delta_quality_table(_rule4_frame(2000))
    assert CORR_BAND_ROW in df.index and "too narrow when vol regimes last" in CORR_BAND_ROW


def test_boot_z_rule_states_the_chunk_z_power_loss():
    from neural_trade.evaluation.report import NOISE_TESTS

    text = NOISE_TESTS["boot_z"]
    assert "0.16 of the draws instead of 0.735 for Spearman at 1,500 bars" in text
    assert "0.16 instead of 0.90 for PIT KS at 7,236" in text
