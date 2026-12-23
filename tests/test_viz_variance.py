"""Variance-head analytics: the numbers, the noise bands, the baseline and the encoding."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from neural_trade.visualization import theme as T

H = ("h0", "h1", "h2")
STEPS = (10, 15, 20)


def _frame(y, delta, sigma, *, intervals=None, X_raw=None, split="test"):
    from neural_trade.evaluation.frame import PredictionFrame

    n = len(y)
    scale = 100.0
    return PredictionFrame(
        y=y, last_close=np.full(n, 100_000.0), delta={h: delta[:, i] for i, h in enumerate(H)},
        direction_prob={h: np.full(n, 0.5) for h in H},
        variance_scaled={h: (sigma[:, i] / scale) ** 2 for i, h in enumerate(H)}, pred_scale=scale,
        horizon_steps=STEPS, split=split, intervals=intervals, X_raw=X_raw)


@pytest.fixture(scope="module")
def market():
    """Consecutive 1-minute samples of a random walk with slowly varying volatility, so the targets
    overlap (y at bar t and t+1 share h - 1 bars), as in the real blocks. sigma is the true scale
    times a little noise; the intervals are the served delta +/- 1.645 sigma; X_raw are the 60-bar
    close windows ending at each sample."""
    rng = np.random.default_rng(7)
    n, lookback = 7236, 60
    total = n + lookback + max(STEPS)
    vol = 20.0 * np.exp(0.5 * np.sin(np.arange(total) / 900.0) + 0.3 * rng.normal(size=total).cumsum() / 60)
    close = 100_000 + np.cumsum(vol * rng.normal(size=total))
    t = np.arange(lookback - 1, lookback - 1 + n)          # sample i ends at bar t[i]
    y = np.column_stack([close[t + k] - close[t] for k in STEPS])
    sigma = np.column_stack([vol[t] * np.sqrt(k) * np.exp(0.15 * rng.normal(size=n)) for k in STEPS])
    delta = 0.02 * y + rng.normal(0, 5, (n, 3))
    iv = {h: (delta[:, i] - 1.645 * sigma[:, i], delta[:, i] + 1.645 * sigma[:, i]) for i, h in enumerate(H)}
    windows = np.stack([close[i - lookback + 1:i + 1] for i in t])
    return dict(y=y, delta=delta, sigma=sigma, intervals=iv, windows=windows,
                frame=_frame(y, delta, sigma, intervals=iv, X_raw=windows))


def _row_col(tr):
    xi = int((tr.xaxis or "x")[1:] or 1)
    return (xi - 1) // 3 + 1, (xi - 1) % 3 + 1


def _has_data(tr):
    """A drawn trace (not a legend-only key, whose x is [None])."""
    if tr.x is None:
        return getattr(tr, "x0", None) is not None
    return len(tr.x) > 0 and tr.x[0] is not None


def _colors(tr):
    line, marker = getattr(tr, "line", None), getattr(tr, "marker", None)
    return {getattr(line, "color", None), getattr(marker, "color", None)} - {None}


def _traces(fig, row, col=None, name=None):
    return [t for t in fig.data if _has_data(t) and _row_col(t)[0] == row
            and (col is None or _row_col(t)[1] == col) and (name is None or (t.name or "").startswith(name))]


def _title(fig, row, col):
    return fig.layout.annotations[(row - 1) * 3 + (col - 1)].text


def _fig(frame, **kw):
    from neural_trade.visualization.analytics_variance import variance_analytics_figure

    return variance_analytics_figure(frame, None, **kw)


def _s(v):
    """A signed number as the figure prints it (3 decimals, a real minus sign)."""
    return f"{v:+.3f}".replace("-", "−")


@pytest.fixture(scope="module")
def raw_heads(market):
    return {h: 5 * market["delta"][:, i] for i, h in enumerate(H)}


@pytest.fixture(scope="module")
def plain_fig(market):
    """The notebook call: frame only (windows from frame.X_raw), default 500-sample window."""
    return _fig(market["frame"])


@pytest.fixture(scope="module")
def raw_fig(market, raw_heads):
    return _fig(market["frame"], raw_delta=raw_heads)


# ------------------------------------------------------------------ statistics helpers
def test_lrv_factor_matches_the_overlap_of_a_moving_sum():
    from neural_trade.visualization.analytics_variance import lrv_factor

    rng = np.random.default_rng(0)
    iid = rng.normal(size=40_000)
    assert lrv_factor(iid, 30) == pytest.approx(1.0, abs=0.15)
    ma = np.convolve(rng.normal(size=40_010), np.ones(10), mode="valid")   # a 10-bar moving sum
    # the long-run variance of an h-bar moving sum is h times its variance (Bartlett, 3h lags: ~8.9)
    assert 7.5 < lrv_factor(ma, 30) < 10.5


def test_spearman_difference_interval_is_exact_when_every_resample_is_the_whole_series():
    from scipy.stats import spearmanr

    from neural_trade.visualization.analytics_variance import spearman_diff_ci

    rng = np.random.default_rng(1)
    t = rng.normal(size=500) ** 2
    a, b = t + rng.normal(0, 2, 500), t + rng.normal(0, 1, 500)
    exact = spearmanr(b, t).correlation - spearmanr(a, t).correlation
    lo, hi = spearman_diff_ci(a, b, t, block=500, reps=20)     # one block = a rotation of all samples
    assert lo == pytest.approx(exact, abs=1e-12) and hi == pytest.approx(exact, abs=1e-12)


def test_binned_rms_intervals_widen_with_overlapping_targets(market):
    """The per-bin RMS interval is a block bootstrap: with 20-bar overlapping targets it is well
    wider than the iid delta-method interval (which treats every sample as independent)."""
    from neural_trade.visualization.analytics_variance import binned_rms

    sig, e = market["sigma"][:, 2], market["y"][:, 2] - market["delta"][:, 2]
    t = binned_rms(sig, e, 12, block=60)
    assert np.all((t[:, 4] <= t[:, 3]) & (t[:, 3] <= t[:, 5]))
    order = np.array_split(np.argsort(sig, kind="mergesort"), 12)
    assert np.allclose(t[:, 3], [np.sqrt(np.mean(e[p] ** 2)) for p in order])
    iid = np.array([1.96 * (e[p] ** 2).std() / np.sqrt(len(p)) / (2 * np.sqrt(np.mean(e[p] ** 2))) for p in order])
    assert np.median((t[:, 5] - t[:, 4]) / 2 / iid) > 1.3
    assert np.isnan(binned_rms(sig, e, 12, reps=0)[:, 4:6]).all()


# ------------------------------------------------------------------ finding 40: heavy tails vs scale
def test_heavy_tails_are_reported_as_tails_not_as_a_too_wide_sigma():
    """Student-t(4) errors with the right overall scale: std(z) ~ 1, but |z| > 3 far above 0.27%."""
    rng = np.random.default_rng(3)
    n = 6000
    sigma = rng.uniform(80, 240, (n, 3))
    z = rng.standard_t(4, (n, 3)) / np.sqrt(2.0)          # unit variance, heavy tails
    fig = _fig(_frame(sigma * z, np.zeros((n, 3)), sigma))
    for j in (1, 2, 3):
        std = float(re.search(r"std z ([0-9.]+)", _title(fig, 2, j)).group(1))
        assert abs(std - 1) < 0.1
        # shape with the scale removed: well below the Gaussian 0.80 for a peaked, heavy-tailed error
        shape = float(re.search(r"mean \|z\| ÷ std z ([0-9.]+) \(Gaussian 0.80\)", _title(fig, 2, j)).group(1))
        assert shape < 0.78
        p3 = float(re.search(r"\|z\| > 3: ([0-9.]+)%", _title(fig, 3, j)).group(1))
        assert p3 > 0.27 * 2
        tail = _traces(fig, 3, j, "observed")[0]
        k3 = list(np.round(tail.x, 2)).index(3.0)
        assert tail.y[k3] > 2                                # the tail row shows the excess directly
    sub = fig.layout.title.text
    assert "hump in the middle = sigma too wide" not in sub
    assert "tails heavier than a Gaussian, not a too-wide" in sub


def test_summary_numbers_match_a_direct_computation(market):
    from scipy.stats import kurtosis

    from neural_trade.visualization.analytics_variance import variance_summary

    fr = market["frame"]
    s = variance_summary(fr)
    for i, h in enumerate(H):
        e = market["y"][:, i] - market["delta"][:, i]
        z = e / market["sigma"][:, i]
        lo, hi = market["intervals"][h]
        assert s[h]["std_z"] == pytest.approx(z.std())
        assert s[h]["mean_abs_z_over_std"] == pytest.approx(np.abs(z).mean() / z.std())
        assert s[h]["excess_kurtosis"] == pytest.approx(kurtosis(z))
        assert s[h]["p_z3"] == pytest.approx(np.mean(np.abs(z) > 3))
        assert s[h]["cov_conf"] == pytest.approx(np.mean((market["y"][:, i] >= lo) & (market["y"][:, i] <= hi)))
        assert s[h]["width_gauss"] == pytest.approx(np.mean(2 * 1.6448536 * market["sigma"][:, i]), rel=1e-6)


# ------------------------------------------------------------------ finding 41: realised-vol baseline
def test_realised_vol_baseline_is_drawn_and_scored_from_the_input_windows(market, plain_fig):
    from scipy.stats import spearmanr

    from neural_trade.calibration.conformal import interval_scale

    fr, fig = market["frame"], plain_fig                    # windows default to frame.X_raw
    u = interval_scale("realized_vol", windows=market["windows"], horizon_steps=STEPS)
    for j, h in enumerate(H, start=1):
        e = market["y"][:, j - 1] - market["delta"][:, j - 1]
        rho = spearmanr(u[h], e ** 2).correlation
        head = spearmanr(market["sigma"][:, j - 1], e ** 2).correlation
        title = _title(fig, 1, j)
        assert f"60-bar vol {_s(rho)}" in title
        assert f"head {_s(head)}" in title
        assert "95% CI" in title
        base = _traces(fig, 1, j, "baseline")
        assert len(base) == 1 and base[0].line.color == T.NEUTRAL
    # explicit windows win over X_raw; rv_bars keeps the last bars of each window only
    fig2 = _fig(fr, windows=market["windows"], rv_bars=20)
    u20 = interval_scale("realized_vol", windows=market["windows"][:, -20:], horizon_steps=STEPS)["h0"]
    e0 = market["y"][:, 0] - market["delta"][:, 0]
    assert f"20-bar vol {_s(spearmanr(u20, e0 ** 2).correlation)}" in _title(fig2, 1, 1)


def test_no_baseline_without_windows(viz_frame):
    fig = _fig(viz_frame)
    assert not any((t.name or "").startswith("baseline") for t in fig.data)
    assert "no realised-vol baseline" in _title(fig, 1, 1)


def test_windows_of_the_wrong_length_are_rejected(market):
    with pytest.raises(ValueError):
        _fig(market["frame"], windows=market["windows"][:100])


# ------------------------------------------------------------------ finding 42: noise bands
def test_coverage_band_accounts_for_overlapping_targets(market, plain_fig):
    from neural_trade.visualization.analytics_variance import lrv_factor

    fig = plain_fig
    rects = {s.yref: s for s in fig.layout.shapes if s.type == "rect"}
    for j, (h, k) in enumerate(zip(H, STEPS), start=1):
        band = rects[f"y{9 + j}"]                         # row 4
        lo, hi = market["intervals"][h]
        y = market["y"][:, j - 1]
        inside = (y >= lo) & (y <= hi)
        gauss = np.abs(y - market["delta"][:, j - 1]) <= 1.6448536269514722 * market["sigma"][:, j - 1]
        # one band for both lines: the wider of the two indicators' overlap factors
        vif = max(lrv_factor(inside, 3 * k), lrv_factor(gauss, 3 * k))
        half = 1.96 * np.sqrt(0.09 * vif / 500)
        assert band.y0 == pytest.approx(0.9 - half)
        assert half > 1.5 * 1.96 * np.sqrt(0.09 / 500)       # wider than for independent samples
        edges = _traces(fig, 2, j, "noise range")            # the PIT row has its band too (as edges)
        assert len(edges) == 1
        pts = _traces(fig, 1, j, "RMS error per")[0]
        assert pts.error_y.array is not None and np.all(np.asarray(pts.error_y.array) > 0)
    assert "trailing 500 samples (1-min bars, ~8 h)" in fig.layout.legend4.title.text


# ------------------------------------------------------------------ finding 107: which mean
def test_errors_are_labelled_as_served_and_raw_heads_are_an_extra_view(market, raw_heads, raw_fig, plain_fig):
    raw, fig = raw_heads, raw_fig
    names = {t.name for t in fig.data}
    assert not any("raw Gaussian" in (n or "") for n in names)
    assert "served delta" in fig.layout.xaxis4.title.text and "served delta" in fig.layout.yaxis.title.text
    assert any("around served delta" in (n or "") for n in names)
    sig, y = market["sigma"][:, 1], market["y"][:, 1]
    tr = _traces(fig, 1, 2, "RMS error around the raw")[0]
    order = np.array_split(np.argsort(sig, kind="mergesort"), 12)
    assert np.allclose(tr.y, [np.sqrt(np.mean((y[p] - raw["h1"][p]) ** 2)) for p in order])
    # the served-mean metrics do not move when raw_delta is given (they match eval_report)
    assert [a.text for a in fig.layout.annotations[:15]] == [a.text for a in plain_fig.layout.annotations[:15]]


# ------------------------------------------------------------------ finding 108: overall numbers + width
def test_overall_coverage_and_width_are_stated_and_width_is_drawn(market, plain_fig):
    fig = plain_fig
    for j, h in enumerate(H, start=1):
        lo, hi = market["intervals"][h]
        y = market["y"][:, j - 1]
        cov = np.mean((y >= lo) & (y <= hi))
        assert f"conformal {cov:.3f}" in _title(fig, 4, j)
        assert f"conformal {np.mean(hi - lo):,.0f} · Gaussian" in _title(fig, 5, j)
        wtr = _traces(fig, 5, j, "conformal width")[0]
        roll = np.convolve(hi - lo, np.ones(500) / 500, mode="valid")
        step = wtr.dx
        assert wtr.x0 == 499 and np.allclose(wtr.y, roll[::step], rtol=1e-5)


# ------------------------------------------------------------------ findings 109 / 110: encoding
def test_no_misleading_mean_abs_error_line_and_no_dotted_lines(raw_fig, plain_fig):
    """This figure has no training series, so no trace or key may be dotted (dotted means training
    in this package, final review finding 6)."""
    horizon_colors = set(T.HORIZON_COLORS.values())
    for fig in (raw_fig, plain_fig):
        assert not any((t.name or "").startswith("mean |error|") for t in fig.data)
        for t in fig.data:
            assert getattr(getattr(t, "line", None), "dash", None) != T.TRAIN_DASH, t.name
            if not _has_data(t):                              # legend keys show the style in neutral ink
                assert not _colors(t) & horizon_colors, t.name
            else:                                             # a horizon colour only in its own column
                assert _colors(t) & horizon_colors <= {T.HORIZON_COLORS[H[_row_col(t)[1] - 1]]}, t.name
        assert not [s for s in fig.layout.shapes if s.line is not None and s.line.dash == T.TRAIN_DASH]


def test_reference_lines_use_the_package_patterns_and_their_keys_match(raw_fig):
    """Final review finding 6: the diagonal uses analytics_delta's y = x pattern, ratio 1 and the 90%
    target use calibration_plots' reference pattern (the calibration explorer draws the same 90%
    target), and the uniform PIT density is a solid grey line apart from the dashed noise-range edges.
    Each key shows the drawn style."""
    from neural_trade.visualization import analytics_delta as AD
    from neural_trade.visualization import analytics_variance as AV
    from neural_trade.visualization import calibration_plots as CP

    assert AV.DIAG_DASH == AD.DIAG_DASH and AV.REF_DASH == CP.REF_DASH
    fig = raw_fig
    expected = {"diag": (1, AV.DIAG_DASH), "uniform": (2, None), "gauss1": (3, AV.REF_DASH),
                "target": (4, AV.REF_DASH)}
    for group, (row, dash) in expected.items():
        drawn = [t for t in fig.data if t.legendgroup == group and _has_data(t)]
        keys = [t for t in fig.data if t.legendgroup == group and not _has_data(t)]
        assert sorted(_row_col(t) for t in drawn) == [(row, c) for c in (1, 2, 3)], group
        assert len(keys) == 1, group
        for t in drawn + keys:
            assert t.line.color == T.NEUTRAL and t.line.width == 1, (group, t.name)
            assert (t.line.dash or "solid") == (dash or "solid"), (group, t.name, t.line.dash)
    band = next(t for t in fig.data if t.legendgroup == "pit-band" and _has_data(t))
    uniform = next(t for t in fig.data if t.legendgroup == "uniform" and _has_data(t))
    assert (uniform.line.dash or "solid") != band.line.dash          # the uniform line reads apart from the edges


# ------------------------------------------------------------------ beta = 0: the served delta is 0
def _beta_frame(market, betas, *, split="test"):
    """The market block served with delta shrinkage ``betas`` (a horizon at 0 serves a delta of 0)."""
    b = np.array([betas[h] for h in H], float)
    fr = _frame(market["y"], market["delta"] * b, market["sigma"], intervals=market["intervals"],
                X_raw=market["windows"], split=split)
    fr.meta["delta_scale"] = dict(betas)
    return fr


def _sub_lines(fig):
    return _plain(fig.layout.title.text.replace("<br>", "\n")).split("\n")[1:]


def test_beta_zero_is_stated_in_the_subtitle_and_errors_are_y(market, raw_heads, plain_fig):
    """The real run of the final review: shrinkage set beta = 0 on every horizon, so the served delta
    is 0 and the error around it is y itself. The subtitle says so (the numbers are still measured:
    std z = std(y / sigma)); the layout keeps its fixed row gaps with the extra line."""
    from neural_trade.visualization import analytics_variance as AV

    fig = _fig(_beta_frame(market, {h: 0.0 for h in H}), raw_delta=raw_heads)
    note = [s for s in _sub_lines(fig) if s.startswith("β = 0")]
    assert note == ["β = 0 on every horizon (delta shrinkage): the served delta is 0, so error = y · "
                    "row 1 adds the raw heads"]
    assert all(len(s) <= 110 for s in _sub_lines(fig))
    for j in (1, 2, 3):
        z = market["y"][:, j - 1] / market["sigma"][:, j - 1]
        assert f"std z {z.std():.2f}" in _title(fig, 2, j)
    assert fig.layout.margin.t == plain_fig.layout.margin.t + AV._SUB_LINE_PX
    assert fig.layout.height == plain_fig.layout.height + AV._SUB_LINE_PX
    plot_h = fig.layout.height - fig.layout.margin.t - fig.layout.margin.b
    for r, lid in enumerate(("legend", "legend2", "legend3", "legend4"), start=1):
        top = fig.layout[f"yaxis{'' if r == 1 else (r - 1) * 3 + 1}"].domain[1]
        assert (fig.layout[lid].y - top) * plot_h == pytest.approx(AV._TITLES_PX + 2, abs=0.01)
    # without raw heads the note stays, without the row-1 pointer; on the cal block it joins that line
    bare = _fig(_beta_frame(market, {h: 0.0 for h in H}, split="cal"))
    lines = _sub_lines(bare)
    assert "β = 0 on every horizon (delta shrinkage): the served delta is 0, so error = y" in lines
    assert any("by construction" in s for s in lines) and len(lines) == 7     # + the interval line (NT-015 (4))


def test_beta_zero_note_names_only_the_zero_horizons_and_needs_evidence(market, raw_heads, plain_fig):
    """Beta > 0 (the previous run: h0 0.21, h1 0.023, h2 0.25) gives no note; a zero on one horizon
    names it; a frame without shrinkage metadata gets the note only when its served delta is 0 while
    the raw heads given are not (a delta that is 0 for another reason is not called beta = 0)."""
    pos = _fig(_beta_frame(market, {"h0": 0.21, "h1": 0.023, "h2": 0.25}), raw_delta=raw_heads)
    assert not [s for s in _sub_lines(pos) if "β = 0" in s]
    assert not [s for s in _sub_lines(plain_fig) if "β = 0" in s]
    one = _fig(_beta_frame(market, {"h0": 0.21, "h1": 0.0, "h2": 0.25}), raw_delta=raw_heads)
    assert [s for s in _sub_lines(one) if s.startswith("β = 0")] == [
        "β = 0 on h1 (delta shrinkage): the served delta is 0 there, so error = y · row 1 adds the raw heads"]
    zero = _frame(market["y"], np.zeros_like(market["y"]), market["sigma"], X_raw=market["windows"])
    assert not zero.meta                                            # no shrinkage metadata
    assert [s for s in _sub_lines(_fig(zero, raw_delta=raw_heads)) if s.startswith("β = 0 on every horizon")]
    assert not [s for s in _sub_lines(_fig(zero)) if "β = 0" in s]  # no raw heads: no evidence of shrinkage


# ------------------------------------------------------------------ the committed notebook outputs
NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"
_PLOTLY = "application/vnd.plotly.v1+json"


def _output_text(o):
    """Every text an output shows (stream text, Markdown, plain text, HTML), as one string."""
    parts = [o.get("text", "")] + [v for k, v in o.get("data", {}).items() if k.startswith("text/")]
    return "".join("".join(p) if isinstance(p, list) else str(p) for p in parts)


def _saved_variance_cells():
    """(notebook, cell index, saved variance figures, the notebook's saved output text) for every code
    cell that builds the variance figure and was saved with outputs."""
    out = []
    for path in sorted(NB_DIR.glob("*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        text = "\n".join(_output_text(o) for c in cells for o in c.get("outputs", []))
        for i, c in enumerate(cells):
            if c["cell_type"] == "code" and '"variance_analytics"' in "".join(c["source"]) and c.get("outputs"):
                figs = [o["data"][_PLOTLY] for o in c["outputs"] if _PLOTLY in o.get("data", {})
                        and o["data"][_PLOTLY]["layout"]["title"]["text"].startswith("<b>Variance heads</b>")]
                out.append((path.name, i, figs, text))
    return out


def test_saved_notebook_outputs_carry_the_current_encoding():
    """The notebooks are committed with the outputs of their last real run and are read without a
    kernel, so a saved variance figure must look like one the module draws now: no dotted line, the
    reference patterns of finding 6, and, when the notebook's own saved evaluation report says beta = 0,
    the subtitle's beta = 0 line naming the same horizons. Notebooks 01 (cell 17) and 04 (cell 8) were
    saved with dotted references and without that line before the fix."""
    from neural_trade.visualization import analytics_variance as AV

    cells = _saved_variance_cells()
    if not cells:
        pytest.skip("no notebook was saved with a variance figure")
    expected = {"diag": AV.DIAG_DASH, "uniform": None, "gauss1": AV.REF_DASH, "target": AV.REF_DASH}
    for nb, i, figs, text in cells:
        where = f"{nb} cell {i}"
        assert len(figs) == 1, where
        fig = figs[0]
        groups = set()
        for t in fig["data"]:
            dash = (t.get("line") or {}).get("dash")
            assert dash != T.TRAIN_DASH, (where, t.get("name"))
            if t.get("legendgroup") in expected:
                groups.add(t["legendgroup"])
                assert (dash or "solid") == (expected[t["legendgroup"]] or "solid"), (where, t.get("name"), dash)
        assert groups == set(expected), where
        assert not [s for s in fig["layout"].get("shapes", []) if (s.get("line") or {}).get("dash") == T.TRAIN_DASH]
        m = re.search(r"beta = 0 for ((?:h\d, )*h\d): the served delta is 0 there", text)
        subtitle = fig["layout"]["title"]["text"]
        if m is None:
            assert "β = 0" not in subtitle, where
        else:
            zero = m.group(1).split(", ")
            named = "every horizon" if len(zero) == len(H) else ", ".join(zero)
            assert f"β = 0 on {named} (delta shrinkage): the served delta is 0" in subtitle, where


# ------------------------------------------------------------------ finding 111: axes
def test_every_row_has_a_y_title_and_rows_2_to_4_share_a_scale(plain_fig):
    fig = plain_fig
    for r in range(1, 6):
        assert fig.layout[f"yaxis{'' if r == 1 else (r - 1) * 3 + 1}"].title.text
    for r in (2, 4):
        first = (r - 1) * 3 + 1
        for c in (2, 3):
            assert fig.layout[f"yaxis{first + c - 1}"].matches == f"y{first}"
        assert fig.layout[f"yaxis{first}"].range is None       # autorange (row 4 once broke: see below)
    # row 3: one fixed log range on all three axes, and no `matches` (plotly.js 3.5 switches off the
    # row-4 autorange when a matched group has a fixed range)
    rng = [tuple(fig.layout[f"yaxis{a}"].range) for a in (7, 8, 9)]
    assert rng[0] == rng[1] == rng[2]
    assert all(fig.layout[f"yaxis{a}"].matches is None for a in (7, 8, 9))
    assert all(fig.layout[f"yaxis{a}"].type == "log" for a in (7, 8, 9))


def test_tail_axis_has_a_tick_below_one_and_every_point_inside_its_range(market, plain_fig):
    """The sub-Gaussian rates at k ~ 1 (a peaked centre) must read off a tick below 1x."""
    fig = plain_fig
    ax = fig.layout.yaxis7
    lo, hi = (10 ** v for v in ax.range)
    ticks = list(ax.tickvals)
    assert 1 in ticks and min(ticks) < 1 and all(lo <= t <= hi for t in ticks)
    assert list(ax.ticktext) == [f"{t:g}×" for t in ticks]
    for j in (1, 2, 3):
        tail = _traces(fig, 3, j, "observed")[0]
        ok = np.isfinite(np.asarray(tail.y, float))
        top = np.asarray(tail.y, float)[ok] + np.asarray(tail.error_y.array)[ok]
        bot = np.asarray(tail.y, float)[ok] - np.asarray(tail.error_y.arrayminus)[ok]
        assert top.max() <= hi and bot[bot > 0].min() >= lo      # no clipped point or interval


def test_log_ticks_never_overprint_on_a_short_panel():
    from neural_trade.visualization.analytics_variance import _log_ticks

    tall, short = _log_ticks(0.43, 26, 220), _log_ticks(0.43, 26, 120)
    assert 0.75 in tall and 0.75 not in short and 0.5 in short and 1 in short
    for ticks, px in ((tall, 220), (short, 120)):
        per_decade = px / np.log10(26 / 0.43)
        assert np.all(np.diff(np.log10(ticks)) * per_decade >= 14 - 1e-9)


# ------------------------------------------------------------------ finding 113: size
def test_figure_stays_within_the_size_budget(raw_fig):
    import plotly.io as pio

    fig = raw_fig
    assert len(pio.to_json(fig)) < 600_000
    for t in fig.data:
        assert t.type != "histogram"                          # PIT pre-binned, not 7k raw values
        if t.y is not None:
            assert len(t.y) <= 1500


# ------------------------------------------------------------------ finding 114: which block
def test_subtitle_names_the_block_and_the_sample_count(market, plain_fig, viz_frame):
    import copy

    assert f"test block, {len(market['frame']):,} samples" in plain_fig.layout.title.text
    cal = copy.copy(viz_frame)
    cal.split = "cal"
    assert "by construction" in _fig(cal).layout.title.text


# ------------------------------------------------------------------ layout: height and width
@pytest.mark.parametrize("height", [None, 900, 1300, 1500, 2600])
def test_row_headings_keep_a_fixed_pixel_gap_whatever_the_height(market, height):
    """Each row's heading (legend title + keys) and the two-line panel titles sit in a gap fixed in
    pixels, so a caller's height can never put a heading on the previous row's x-axis title."""
    from neural_trade.visualization import analytics_variance as AV

    fig = _fig(market["frame"], height=height)
    H_px = fig.layout.height
    assert H_px == max(height or AV.DEFAULT_HEIGHT, AV.MIN_HEIGHT)
    plot_h = H_px - fig.layout.margin.t - fig.layout.margin.b
    doms = [fig.layout[f"yaxis{'' if r == 1 else (r - 1) * 3 + 1}"].domain for r in range(1, 6)]
    tops = [fig.layout[lid].y for lid in ("legend", "legend2", "legend3", "legend4")]
    tops.append(next(a.y for a in fig.layout.annotations if (a.text or "").startswith("<b>5 ·")))
    for r in range(1, 6):
        lift = (tops[r - 1] - doms[r - 1][1]) * plot_h            # heading bottom above the panel top
        assert lift == pytest.approx(AV._TITLES_PX + 2, abs=0.01)  # room for the two-line panel titles
        if r > 1:
            gap = (doms[r - 2][0] - doms[r - 1][1]) * plot_h        # previous panel bottom to this panel top
            assert gap == pytest.approx(AV._GAP_PX, abs=0.01)
            free = gap - lift - AV._HEAD_PX                         # left for ticks + x title below the row above
            assert free >= AV._AX_BELOW_PX
    for r in range(1, 6):                                          # no panel squeezed below 120 px
        assert (doms[r - 1][1] - doms[r - 1][0]) * plot_h > 120
    assert fig.layout.margin.t >= AV._HEAD_PX + AV._TITLES_PX + 16 * 4


def _plain(text):
    return re.sub(r"<[^>]+>", "", text)


def test_text_fits_a_1000_px_output(market, raw_heads):
    """Proxy for the rendered width (checked on screenshots at 1000 and 1500 px): the panel-title lines,
    subtitle lines and each row's keys stay within a character budget that fits 1000 px."""
    import copy

    fig = _fig(market["frame"], raw_delta=raw_heads)
    cal = copy.copy(market["frame"])
    cal.split = "cal"
    for f in (fig, _fig(cal, raw_delta=raw_heads)):
        for a in f.layout.annotations[:15]:
            first, second = (_plain(s) for s in a.text.split("<br>"))
            assert len(first) <= 50, first                 # 12 px, a 1000 px output leaves ~320 px a column
            assert len(second) <= 54, second               # 11 px
        for line in _plain(f.layout.title.text.replace("<br>", "\n")).split("\n")[1:]:
            assert len(line) <= 110, line
    # keys of one row: ~5.8 px a character at 11 px + ~40 px of swatch and gap each, within the
    # 912 px plot width of a 1000 px output
    for lid in ("legend", "legend2", "legend3", "legend4"):
        names = [t.name for t in fig.data if t.legend == lid and not _has_data(t)]
        assert sum(5.8 * len(nm) + 40 for nm in names) <= 912, (lid, names)
        assert fig.layout[lid].title.side == "top"          # heading on its own line: plotly wraps
                                                             # side-left headings wrongly and cuts keys


# ------------------------------------------------------------------ row 2: the band does not tint the bars
def test_pit_band_is_drawn_as_edges_and_its_key_matches(market, plain_fig):
    from scipy.stats import norm

    from neural_trade.metrics import statistics as ST

    fig = plain_fig
    assert not any(s.layer == "above" for s in fig.layout.shapes)
    assert not any(s.yref in ("y4", "y5", "y6") for s in fig.layout.shapes)
    for j, k in enumerate(STEPS, start=1):
        e = market["y"][:, j - 1] - market["delta"][:, j - 1]
        pit = norm.cdf(e / market["sigma"][:, j - 1])
        edges = np.linspace(0, 1, 21)
        hw = np.array([1.96 * np.sqrt(0.05 * 0.95 * ST.lrv_factor((pit >= a) & (pit < b), 3 * k) / len(pit)) / 0.05
                       for a, b in zip(edges[:-1], edges[1:])])  # each bin's own overlap factor (NT-015 (3))
        tr = _traces(fig, 2, j, "noise range")[0]
        assert None in tr.y                                  # two separate edges, nothing filled
        want = list(np.repeat(np.maximum(0, 1 - hw), 2)) + list(np.repeat(1 + hw, 2))
        assert [v for v in tr.y if v is not None] == pytest.approx(want, abs=2e-5)   # one step per bin (NT-015 (3))
        assert [v for v in tr.x if v is not None] == pytest.approx(2 * list(np.repeat(edges, 2)[1:-1]))
        assert len(set(np.round(hw, 4))) > 1                 # a band per bin, not one width
        assert tr.line.color == T.NEUTRAL and tr.line.width <= 1.25
        bars = [t for t in _traces(fig, 2, j) if t.type == "bar"]
        assert len(bars) == 1 and bars[0].marker.color == T.HORIZON_COLORS[H[j - 1]]
    key = next(t for t in fig.data if t.legendgroup == "pit-band" and not _has_data(t))
    drawn = _traces(fig, 2, 1, "noise range")[0]
    assert (key.line.dash, key.line.color, key.line.width) == (drawn.line.dash, drawn.line.color, drawn.line.width)
    # keys drawn at the traces' own widths (plotly's "constant" sizing makes every key line 5 px wide)
    assert all(fig.layout[lid].itemsizing == "trace" for lid in ("legend", "legend2", "legend3", "legend4"))


# ------------------------------------------------------------------ general readability
def test_no_empty_panel_with_and_without_intervals(plain_fig, viz_frame):
    import copy

    bare = copy.copy(viz_frame)
    bare.intervals = None
    for fig in (plain_fig, _fig(viz_frame), _fig(bare)):
        assert T.empty_panels(fig) == []
        assert len({_row_col(t) for t in fig.data if _has_data(t)}) == 15


def test_registry_passes_the_new_options_through(viz_frame):
    from neural_trade.registries.visualizations import Visualizations

    rng = np.random.default_rng(5)
    windows = 100_000 + np.cumsum(rng.normal(0, 20, (len(viz_frame), 60)), axis=1)
    fig = Visualizations.build("variance_analytics", viz_frame, None, raw_delta=viz_frame.delta, windows=windows)
    assert any((t.name or "").startswith("RMS error around the raw") for t in fig.data)
    assert any((t.name or "").startswith("baseline") for t in fig.data)


# ------------------------------------------------------------------ degenerate blocks (NT-139, NT-213)
Z = 1.6448536269514722


def _plain_frame(n, *, sigma=None, seed=3, intervals="gauss"):
    """n samples of a Gaussian error with sigma 60-240 and intervals served delta +/- 1.645 sigma
    (``intervals``: "gauss", "full" on h2 only, "nan" on every horizon, or None)."""
    rng = np.random.default_rng(seed)
    sig = rng.uniform(60, 240, (n, 3)) if sigma is None else np.broadcast_to(np.asarray(sigma, float), (n, 3)).copy()
    delta = rng.normal(0, 20, (n, 3))
    y = delta + rng.normal(0, 1, (n, 3)) * np.maximum(sig, 1.0)
    iv = {h: (delta[:, i] - Z * sig[:, i], delta[:, i] + Z * sig[:, i]) for i, h in enumerate(H)} if intervals else None
    if intervals == "full":
        iv["h2"] = (delta[:, 2] - 1e9, delta[:, 2] + 1e9)
    elif intervals == "nan":
        iv = {h: (np.full(n, np.nan), np.full(n, np.nan)) for h in H}
    return _frame(y, delta, sig, intervals=iv)


def test_full_conformal_coverage_builds_with_a_finite_positive_tail_range():
    """NT-139 (1): a conformal interval that covers every sample has a miss ratio of 0, which used to
    become the lower end of row 3's log range (ZeroDivisionError in _log_ticks)."""
    from neural_trade.visualization.analytics_variance import variance_summary

    frame = _plain_frame(3000, intervals="full")
    assert variance_summary(frame)["h2"]["cov_conf"] == 1.0
    fig = _fig(frame)
    for col in (1, 2, 3):
        lo, hi = fig.get_subplot(3, col).yaxis.range
        assert np.isfinite(lo) and np.isfinite(hi) and 10 ** lo > 0 and hi > lo
        assert fig.get_subplot(3, col).yaxis.type == "log"
    # the zero ratio is a gap, not a point at the axis' end, and the title says why
    conf = [t for t in _traces(fig, 3, 3) if t.name == "conformal 90% interval"]
    assert len(conf) == 1 and not np.isfinite(np.asarray(conf[0].y, float)).any()
    assert "no miss" in _title(fig, 3, 3) and "no miss" not in _title(fig, 3, 1)


def test_variance_analytics_registry_entry_survives_full_coverage_on_a_short_block():
    """NT-213: model_analytics.variance_analytics raised ZeroDivisionError on qa-deep's NT-042 variants
    A and C, whose 333-sample test blocks have conformal coverage 1.000 on h0 and h2 (the same row-3
    log range as NT-139)."""
    from neural_trade.visualization.model_analytics import variance_analytics

    frame = _plain_frame(333, intervals="gauss", seed=11)
    lo, hi = frame.intervals["h0"]
    frame.intervals["h0"] = (lo - 1e6, hi + 1e6)
    frame.intervals["h2"] = (frame.intervals["h2"][0] - 1e6, frame.intervals["h2"][1] + 1e6)
    fig = variance_analytics(frame, None)
    assert "no miss" in _title(fig, 3, 1) and "no miss" in _title(fig, 3, 3)
    assert "no miss" not in _title(fig, 3, 2)


@pytest.mark.parametrize("n", [1, 2, 7])
def test_tiny_blocks_build_and_say_they_are_too_short(n):
    """NT-139 (2): frames of 1, 2 and 7 samples build; the subtitle says the block is too short."""
    fig = _fig(_plain_frame(n))
    assert f"too few samples ({n})" in fig.layout.title.text
    assert "nan" not in " ".join(a.text for a in fig.layout.annotations).lower()
    assert "too few samples" not in _fig(_plain_frame(40)).layout.title.text


def test_zero_first_half_width_prints_n_a_not_a_made_up_change():
    """NT-139 (3): a mean width of 0 on the first half has no relative change: n/a."""
    from neural_trade.visualization.analytics_variance import variance_summary

    n = 400
    frame = _plain_frame(n)
    sig = np.sqrt(frame.variance_scaled["h1"]) * frame.pred_scale
    sig[: n // 2] = 0.0
    frame.variance_scaled["h1"] = (sig / frame.pred_scale) ** 2
    lo, hi = frame.intervals["h1"]
    mid = (lo + hi) / 2
    frame.intervals["h1"] = (np.where(np.arange(n) < n // 2, mid, lo), np.where(np.arange(n) < n // 2, mid, hi))
    r = variance_summary(frame)["h1"]
    assert r["width_gauss_halves"][0] == 0.0 and r["width_conf_halves"][0] == 0.0
    t = _title(_fig(frame), 5, 2)
    assert "conformal n/a · Gaussian n/a" in t
    assert "n/a" not in _title(_fig(frame), 5, 1)


def test_all_nan_intervals_show_no_conformal_coverage():
    """NT-139 (4): NaN bounds are not misses: no conformal coverage, no conformal lines or marker."""
    from neural_trade.visualization.analytics_variance import variance_summary

    frame = _plain_frame(600, intervals="nan")
    summ = variance_summary(frame)
    assert all("cov_conf" not in summ[h] and "width_conf" not in summ[h] for h in H)
    fig = _fig(frame)
    for col in (1, 2, 3):
        assert "no conformal intervals" in _title(fig, 4, col)
    names = {t.name for t in fig.data if _has_data(t)}
    assert not names & {"conformal interval", "conformal width", "conformal 90% interval"}


def test_partly_nan_intervals_score_coverage_on_the_finite_samples_only():
    from neural_trade.visualization.analytics_variance import variance_summary

    frame = _plain_frame(600)
    full = variance_summary(frame)["h0"]
    lo, hi = (np.array(a) for a in frame.intervals["h0"])
    y = frame.y[:, 0]
    lo[::3] = np.nan
    frame.intervals["h0"] = (lo, hi)
    r = variance_summary(frame)["h0"]
    ok = np.isfinite(lo)
    assert r["n_conf"] == ok.sum() == 400
    assert r["cov_conf"] == pytest.approx(np.mean((y >= lo)[ok] & (y <= hi)[ok]))
    assert full["n_conf"] == 600
    assert "(400 of 600 finite)" in _title(_fig(frame), 4, 1)


def test_constant_variance_builds_with_n_a_rank_correlations():
    fig = _fig(_plain_frame(500, sigma=100.0))
    for col in (1, 2, 3):
        assert "head n/a" in _title(fig, 1, col)


def test_log_ticks_refuse_a_range_a_log_axis_cannot_show():
    from neural_trade.visualization.analytics_variance import _log_ticks

    for lo, hi in ((0.0, 2.0), (np.nan, 2.0), (0.5, np.inf), (2.0, 2.0)):
        with pytest.raises(ValueError):
            _log_ticks(lo, hi, 200)
    assert 1.0 in _log_ticks(0.5, 2.0, 200)


def test_subtitle_names_the_interval_methods_and_that_their_size_is_not_held(market, plain_fig):
    """NT-015 (4), NT-446: the subtitle names rows 1-4's rules and says that their size is not held when volatility
    regimes last (no rule tried held it on NT-446's blocks), and, when the realised-vol baseline is drawn, the chunk
    rule of the rank-correlation difference (7,236 samples = 10 chunks; "not resolved" under 1,440)."""
    base = "intervals: bootstrap / Bartlett, too narrow when vol regimes last (NT-446)"
    lines = [s for s in _sub_lines(plain_fig) if s.startswith("intervals:")]
    assert lines == [base + " · ρ difference: chunk t, 10 chunks"]       # the realised-vol baseline from X_raw
    bare = _fig(_frame(market["y"], market["delta"], market["sigma"]))
    assert [s for s in _sub_lines(bare) if s.startswith("intervals:")] == [base]   # no baseline, no ρ difference
    short = _fig(_frame(market["y"][:1400], market["delta"][:1400], market["sigma"][:1400],
                        X_raw=market["windows"][:1400]))
    assert [s for s in _sub_lines(short) if s.startswith("intervals:")] == [base + " · ρ difference: not resolved"]
    assert _traces(short, 2, 1, "noise range")                           # the PIT band needs no chunks


# ------------------------------------------------------------------ missing and extreme values (NT-443)
def _qa_frame(n=2000, *, sigma=None, seed=5, y=None, delta=None):
    """QA's frames of NT-139 (qa139/degen.py): sigma 60-240 (or constant), error N(0, max(sigma, 50)),
    intervals served delta +/- 1.645 sigma; ``y``/``delta`` scalars make them constant."""
    rng = np.random.default_rng(seed)
    sig = rng.uniform(60, 240, (n, 3)) if sigma is None else np.full((n, 3), float(sigma))
    d = rng.normal(0, 20, (n, 3)) if delta is None else np.full((n, 3), float(delta))
    yy = d + rng.normal(0, 1, (n, 3)) * np.maximum(sig, 50) if y is None else np.full((n, 3), float(y))
    iv = {h: (d[:, i] - Z * sig[:, i], d[:, i] + Z * sig[:, i]) for i, h in enumerate(H)}
    return _frame(yy, d, sig, intervals=iv)


def _nan_part(frame, h="h0"):
    lo, hi = (np.array(a, float) for a in frame.intervals[h])
    lo[::4] = np.nan
    hi[1::5] = np.nan
    frame.intervals[h] = (lo, hi)
    return frame


def _row3_ticks(fig):
    ax = fig.get_subplot(3, 1).yaxis
    return list(ax.tickvals), ax.range


@pytest.mark.parametrize("case", ["const_sigma", "nan_part", "nan_all", "zero_width", "deadband"])
def test_tail_axis_ignores_lower_bounds_no_exceedance_supports(case):
    """NT-443 (1): a level with no exceedance has a Wilson lower bound of about 1e-17 (a rounding residue);
    it used to set row 3's log range (17 decades, the single tick 1x). Now only levels with an exceedance
    give the axis its lower limit: the range stays within a few decades and shows at least two ticks."""
    frame = {"const_sigma": lambda: _qa_frame(sigma=100.0),
             "nan_part": lambda: _nan_part(_qa_frame()),
             "nan_all": lambda: _plain_frame(2000, intervals="nan"),
             "zero_width": lambda: _qa_frame(),
             "deadband": lambda: _qa_frame(y=0.0, delta=0.0)}[case]()
    if case == "zero_width":
        frame.intervals = {h: (frame.delta[h].copy(), frame.delta[h].copy()) for h in H}
    with np.errstate(all="ignore"):
        fig = _fig(frame)
    ticks, (lo, hi) = _row3_ticks(fig)
    assert len(ticks) >= 2, ticks
    assert lo >= np.log10(0.5) - 3 and hi - lo <= 4, (lo, hi)
    for col in (1, 2, 3):
        assert tuple(fig.get_subplot(3, col).yaxis.range) == (lo, hi)


def test_tail_levels_without_an_exceedance_show_their_upper_bound(plain_fig):
    """NT-443 (1): the upper bound of a level with no exceedance is information: an open triangle at it,
    inside the axis, with a key; no triangle where every level has an exceedance."""
    from scipy.stats import norm

    from neural_trade.visualization.analytics_variance import K_GRID

    frame = _qa_frame(sigma=100.0)             # z ~ N(0, 1) on 2,000 samples: k = 3.5 is rarely exceeded
    fig = _fig(frame)
    tri = [t for t in fig.data if _has_data(t) and t.name == "no exceedance: 95% upper bound"]
    lo, hi = fig.get_subplot(3, 1).yaxis.range
    expected = {}
    for i, h in enumerate(H):
        z = np.abs(frame.y[:, i] - frame.delta[h]) / 100.0
        empty = [round(float(k), 2) for k in K_GRID if not np.any(z > k)]
        if empty:
            expected[i + 1] = empty
    assert expected, "the frame must have a level without an exceedance"
    assert {_row_col(t)[1]: [round(float(k), 2) for k in t.x] for t in tri} == expected
    for t in tri:
        assert all(10 ** lo <= v <= 10 ** hi for v in t.y)
        assert all(v > 1.0 / (2 * norm.sf(k)) / 2000 for k, v in zip(t.x, t.y))   # above a one-sample rate
        assert "no sample" in t.hovertemplate and "upper bound" in t.hovertemplate
    assert any(t.name == "no exceedance: 95% upper bound" and not _has_data(t) for t in fig.data)   # the key
    assert not any(t.name == "no exceedance: 95% upper bound" for t in plain_fig.data)   # every level seen


def test_trailing_lines_average_the_finite_samples_and_break_only_on_sparse_windows():
    """NT-443 (2): with NaN bounds scattered through the block the trailing coverage and width lines are the
    means over each window's finite samples (one NaN used to blank the whole line), and break only where
    fewer than MIN_FINITE_SHARE of the window is finite."""
    from neural_trade.visualization.analytics_common import _rolling_mean
    from neural_trade.visualization.analytics_variance import MIN_FINITE_SHARE

    n, w = 2000, 500
    frame = _nan_part(_qa_frame(n))
    lo, hi = frame.intervals["h0"]
    y = frame.y[:, 0]
    ok = np.isfinite(lo) & np.isfinite(hi)
    lo2, hi2 = lo.copy(), hi.copy()
    lo2[1200:1500] = np.nan                  # a stretch where windows fall below the finite share
    frame.intervals["h0"] = (lo2, hi2)
    ok = np.isfinite(lo2) & np.isfinite(hi2)
    fig = _fig(frame, window=w)
    cov = [t for t in _traces(fig, 4, 1) if t.name == "conformal interval"][0]
    wid = [t for t in _traces(fig, 5, 1) if t.name == "conformal width"][0]
    inside = ((y >= lo2) & (y <= hi2)).astype(float)
    need = int(np.ceil(MIN_FINITE_SHARE * w))
    exp_c, exp_w, cnt = [], [], []
    for end in range(w - 1, n):
        s = slice(end - w + 1, end + 1)
        k = ok[s].sum()
        cnt.append(k)
        exp_c.append(inside[s][ok[s]].mean() if k >= need else np.nan)
        exp_w.append((hi2 - lo2)[s][ok[s]].mean() if k >= need else np.nan)
    step = cov.dx
    got_c, got_w = np.asarray(cov.y, float), np.asarray(wid.y, float)
    np.testing.assert_allclose(got_c, np.asarray(exp_c)[::step], rtol=1e-5, equal_nan=True)
    np.testing.assert_allclose(got_w, np.asarray(exp_w)[::step], rtol=1e-5, equal_nan=True)
    assert np.isfinite(got_c).mean() > 0.5 and np.isnan(got_c).any()    # drawn, with a break
    # the rule and the finite-only reading are stated where the numbers are read
    assert f"at least {need} of {w}" in cov.hovertemplate and "finite" in wid.hovertemplate
    assert "(finite only)" in _title(fig, 5, 1) and "finite" in _title(fig, 4, 1)
    miss = [t for t in _traces(fig, 3, 1) if t.name == "conformal 90% interval"][0]
    assert f"of the {ok.sum():,} samples with a finite interval" in miss.hovertemplate
    # untouched horizons say nothing of it
    assert "finite" not in _title(fig, 5, 2) and "finite" not in [t for t in _traces(fig, 4, 2)
                                                                   if t.name == "conformal interval"][0].hovertemplate
    # the helper: without a missing value both forms give the same numbers, bit for bit
    v = np.random.default_rng(0).normal(size=900)
    assert np.array_equal(_rolling_mean(v, 50)[1], _rolling_mean(v, 50, min_finite=25)[1])


def test_intervals_on_some_horizons_only_draw_conformal_lines_there_only():
    """NT-443 (2), QA's mutant has_iv_shared: a frame whose intervals are usable on h0 and h2 and missing
    (all NaN) or absent on h1 draws rows 4-5's conformal lines on h0 and h2 only."""
    for absent in (False, True):
        frame = _plain_frame(1500)
        if absent:
            frame.intervals = {h: v for h, v in frame.intervals.items() if h != "h1"}
        else:
            frame.intervals["h1"] = (np.full(1500, np.nan), np.full(1500, np.nan))
        fig = _fig(frame)
        for row, name in ((4, "conformal interval"), (5, "conformal width")):
            cols = sorted(_row_col(t)[1] for t in _traces(fig, row) if t.name == name)
            assert cols == [1, 3], (absent, row, cols)
        assert "no conformal intervals" in _title(fig, 4, 2) and "conformal" in _title(fig, 4, 1)


@pytest.mark.parametrize("share_zero", [1.0, 0.25])
def test_sigma_at_the_clamp_gives_no_standardised_number(share_zero):
    """NT-443 (3): with sigma 0 the title printed "std z 50425368539601.43", the 1e-12 clamp's number.
    A sigma at the floor gives no z: n/a with the reason when every sample has it, else the z readouts are
    over the other samples and say so."""
    from neural_trade.visualization.analytics_variance import variance_summary

    n = 2000
    frame = _qa_frame(n)
    sig = np.sqrt(frame.variance_scaled["h1"]) * frame.pred_scale
    zero = np.arange(n) < int(share_zero * n)
    sig[zero] = 0.0
    frame.variance_scaled["h1"] = (sig / frame.pred_scale) ** 2
    r = variance_summary(frame)["h1"]
    fig = _fig(frame)
    t2, t3 = _title(fig, 2, 2), _title(fig, 3, 2)
    sub = fig.layout.title.text
    if share_zero == 1.0:
        assert r["n_z"] == 0 and not np.isfinite(r["std_z"])
        assert "std z n/a" in t2 and "no z: σ ≤ 1e-12 on every sample (n/a)" in t2 and "no z: σ ≤ 1e-12" in t3
        assert "h1 has no z (n/a)" in sub and "z = error / σ is not computed where σ ≤ 1e-12" in sub
        assert not [t for t in _traces(fig, 2, 2) if t.name == "PIT density"]
        assert not [t for t in _traces(fig, 3, 2) if t.name == "observed ÷ Gaussian"]
    else:
        e = frame.y[~zero, 1] - frame.delta["h1"][~zero]
        z = e / sig[~zero]
        assert r["n_z"] == (~zero).sum()
        assert r["std_z"] == pytest.approx(z.std()) and r["p_z3"] == pytest.approx(np.mean(np.abs(z) > 3))
        assert f"h1: z over {(~zero).sum():,} of {n:,} samples" in sub and "no z" not in t2
    assert "h0" not in sub.split("not computed")[-1] and "no z" not in _title(fig, 2, 1)
    assert "not computed" not in _fig(_qa_frame(n)).layout.title.text
    ticks, (lo, hi) = _row3_ticks(fig)
    assert hi <= np.log10(200)                # no clamp-made 2,579x point stretches the axis


@pytest.mark.parametrize("n", [1, 2, 7])
def test_tiny_blocks_carry_the_warning_in_every_panel(n):
    """NT-443 (5): at 1-7 samples the curves are drawn, so every panel (row 1 included) says the block is
    too short, not the subtitle only."""
    fig = _fig(_plain_frame(n))
    notes = [a for a in fig.layout.annotations if (a.text or "").startswith(f"too few samples ({n})")]
    where = {(a.xref, a.yref) for a in notes}
    assert len(notes) == 15 and len(where) == 15
    assert ("x domain", "y domain") in where           # row 1, column 1
    assert not [a for a in _fig(_plain_frame(40)).layout.annotations if "too few samples" in (a.text or "")]
