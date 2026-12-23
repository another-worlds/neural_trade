"""Variance heads: does the predicted sigma size and rank the error, is the error shape Gaussian,
and do the 90% intervals hold their coverage and width over time.

One column per horizon, five rows:

1. **Size and rank.** RMS error per equal-count bin of the predicted sigma, with 95% block-bootstrap
   intervals, against the diagonal (a calibrated sigma has RMS error = sigma) and against a free
   baseline: the trailing realised volatility of the raw input window times sqrt(horizon bars), the
   same scale the conformal intervals use (``interval_scale("realized_vol")``). The panel title gives
   both rank correlations with the squared error and a chunk-jackknife interval of their difference.
2. **Shape.** The PIT histogram with the range a calibrated sigma would still show from noise, one step per
   bin (two thin grey step edges over the bars). The titles separate scale (``std z``) from shape
   (``mean |z| / std z``, 0.80 for any Gaussian; excess kurtosis).
3. **Tails.** How often ``|error| > k sigma``, as a multiple of the Gaussian rate, on a log axis that
   always reaches below 1x. A PIT hump with ``std(z)`` near 1 comes from heavy tails, which this row
   shows directly. A level with no exceedance has rate 0 (a gap on the log axis): its 95% upper bound
   is drawn as an open triangle, and only levels with an exceedance set the axis' lower end.
4. **Coverage over time.** Trailing coverage of the conformal interval and of the Gaussian
   +/-1.645 sigma interval, with the range expected from noise.
5. **Width over time.** The trailing mean width of both intervals (sharpness).

Missing and extreme values (NT-443): a sample whose interval has a NaN bound is left out of the conformal
numbers, never counted as a miss; the trailing lines average the finite samples of each window and break
where fewer than :data:`MIN_FINITE_SHARE` of the window is finite, and every readout that skips samples
says so. A sigma at the :data:`SIGMA_FLOOR` clamp gives no z: the z readouts (rows 2-3) are over the other
samples, or n/a with the reason.

Errors are measured around the SERVED delta (``frame.delta``: beta x raw head), as ``eval_report``
does, so the numbers match the report. The variance head was trained on the raw head's errors; pass
``raw_delta`` to add that view to row 1. When delta shrinkage set beta = 0 (``frame.meta['delta_scale']``)
the served delta is 0, so the error is y itself; the subtitle says so for those horizons.

Encoding: grey reference lines use explicit dash patterns (:data:`DIAG_DASH`, :data:`REF_DASH`) or are
solid (the uniform PIT density); none is dotted, because dotted means training in this package.

Uncertainty: consecutive 1-minute samples have overlapping targets (a horizon of h bars shares h - 1
bars with its neighbour), so nothing here treats the N samples as independent.

* Row 1: circular block bootstrap (blocks of :data:`BOOT_BLOCK_HORIZONS` horizons; sigma bins held
  fixed).
* Rows 2-4: the variance of a mean of 0/1 indicators is inflated by a Bartlett long-run-variance
  factor estimated from the indicator's own autocorrelation over :data:`LRV_LAG_HORIZONS` horizons
  of lags (a HAC estimate). Row 2 takes each PIT bin's own factor, one step per bin (NT-015 (3)), so a bin whose
  hits come in bursts (the tails, in volatility regimes) gets the wider band. Row 4 uses the wider of the two
  indicators' factors for its one band, and the band is pointwise: over a long block the trailing line leaves it
  now and then by chance alone.
* These rules do not hold their size when volatility regimes last for hours: NT-446's study
  (``runs/impl_logs/nt-446/interval_rule_study.md``) measured every one of them, and the chunk rule tried beside
  them, above 8% at a nominal 5% on its blocks, so the figure keeps them and its subtitle says so.
* The rank-correlation difference in row 1's titles: the delete-a-chunk jackknife over NT-127's chunks
  (``metrics.statistics``: at most 10 contiguous chunks of at least 720 samples, a t on chunks - 1 df; NT-446),
  "not resolved" on a block under 1,440 samples.

Layout: the gap between rows is fixed in pixels (row heading, keys and two-line panel titles above
each panel), so any ``height`` keeps the headings clear of the previous row's axis titles; the text
fits an output area of 1000 px or wider.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from neural_trade.visualization import labels as L
from neural_trade.visualization import stats as S
from neural_trade.visualization import theme as T
from neural_trade.visualization.analytics_common import _grid, _rolling_mean, resolve_raw_heads
from neural_trade.metrics.statistics import circular_block_indices as _circular_blocks  # noqa: F401  (NT-015)
from neural_trade.metrics.statistics import lrv_factor  # noqa: F401  (moved to metrics.statistics in NT-015)
from neural_trade.metrics.statistics import (chunk_jackknife_ci, chunk_jackknife_weights, dm_chunks, time_chunks,
                                             w_spearman)

Z90 = 1.6448536269514722            # two-sided 90% Gaussian quantile
BOOT_BLOCK_HORIZONS = 3              # block length of the per-bin RMS bootstrap, in horizons
RANK_BOOT_BLOCK = 200                # block length (samples) of the rank-correlation bootstrap: the
                                     # ranking depends on volatility regimes, which last hours
LRV_LAG_HORIZONS = 3                 # lags of the long-run-variance factor, in horizons
BOOT_REPS = 300
K_GRID = np.round(np.arange(0.5, 3.51, 0.25), 2)   # |z| thresholds of the tail row
MAX_LINE_POINTS = 1500               # rolling lines are thinned to at most this many points
MIN_SAMPLES = 10                     # below this the subtitle and every panel say the block is too short
SIGMA_FLOOR = 1e-12                  # z = error / max(sigma, SIGMA_FLOOR): a sigma at the floor gives no z
MIN_FINITE_SHARE = 0.5               # rows 4-5: a trailing window needs at least this share of finite
                                     # samples (samples whose interval has both bounds); fewer: a break

_BAND = T.rgba(T.NEUTRAL, 0.28)      # "range expected from noise" fill (row 4, drawn below the lines)
_BAND_EDGE_DASH = "dash"             # row 2: the noise range as two thin grey edges over the bars
# Grey reference lines use explicit dash patterns, never dotted: dotted (T.TRAIN_DASH) means training
# in this package. Row 2's uniform density is a solid 1-px grey line, apart from the dashed band edges.
REF_DASH = "5px,4px"                 # rows 3-4: ratio 1 and the 90% target (= calibration_plots.REF_DASH)
DIAG_DASH = "6px,3px"                # row 1: the diagonal RMS = sigma (= analytics_delta.DIAG_DASH, y = x)
_LOG_TICKS = (0.1, 0.25, 0.5, 0.75, 1, 2, 5, 10, 20, 50, 100)
_ROWS = 5

# Vertical layout in pixels, so the row headings never depend on the figure height: under each
# panel its tick labels and x title; above it the row heading (legend title + one line of keys) and
# the two-line panel titles.
_AX_BELOW_PX = 46
_HEAD_PX = 40
_TITLES_PX = 32
_AIR_PX = 12
_GAP_PX = _AX_BELOW_PX + _AIR_PX + _HEAD_PX + _TITLES_PX
_TITLE_PX = 40                       # figure title
_SUB_LINE_PX = 16                    # each subtitle line
_MARGIN_T = _TITLE_PX + 5 * _SUB_LINE_PX + _HEAD_PX + _TITLES_PX + 8   # with the usual five lines
_MARGIN_B = 50
_ROW_HEIGHTS = (1.15, 1.0, 1.0, 1.0, 0.85)
DEFAULT_HEIGHT = 1840
MIN_HEIGHT = 1500                    # below this the panels get too short; smaller heights are raised


# ------------------------------------------------------------------ statistics
def pit_band(pit, edges, lags: int) -> tuple:
    """([bins] half-width in density units, [bins] factor): the band a calibrated sigma keeps each PIT bin of
    ``edges`` inside (95%), from the bin's binomial variance inflated by its own indicator's Bartlett factor over
    ``lags`` lags (:func:`lrv_factor`), so a bin whose hits come in bursts (the tails, in volatility regimes) gets a
    wider band than the centre (NT-015 (3)). The figure before NT-015 used one band, from the mean factor over the
    bins. Its size is not held when volatility regimes last (NT-446's study): the subtitle says so."""
    pit = np.asarray(pit, float)
    n = max(len(pit), 1)
    hw, fac = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        w = b - a
        f = lrv_factor((pit >= a) & (pit < b), lags)
        fac.append(f)
        hw.append(1.96 * np.sqrt(w * (1 - w) * f / n) / w)
    return np.array(hw, float), np.array(fac, float)


def binned_rms(x, e, n_bins: int = 12, *, block: int = 1, reps: int = BOOT_REPS, seed: int = 0) -> np.ndarray:
    """Equal-count bins of ``x``: rows of (mean x, min x, max x, RMS of e, CI lo, CI hi, n).

    The 95% interval of each bin's RMS comes from a circular block bootstrap of the samples in time
    order (blocks of ``block`` samples), with the bin of every sample held fixed; ``reps=0`` skips it
    (CI columns NaN).
    """
    x, e = np.asarray(x, float), np.asarray(e, float)
    order = np.argsort(x, kind="mergesort")
    parts = [p for p in np.array_split(order, n_bins) if len(p)]
    k = len(parts)
    lab = np.empty(len(x), dtype=np.int64)
    for b, p in enumerate(parts):
        lab[p] = b
    e2 = e ** 2
    cnt = np.bincount(lab, minlength=k)
    rms = np.sqrt(np.bincount(lab, e2, k) / np.maximum(cnt, 1))
    lo = hi = np.full(k, np.nan)
    if reps > 0:
        idx = _circular_blocks(len(x), block, reps, np.random.default_rng(seed))
        key = (np.arange(reps)[:, None] * k + lab[idx]).ravel()
        s = np.bincount(key, e2[idx].ravel(), reps * k).reshape(reps, k)
        c = np.bincount(key, minlength=reps * k).reshape(reps, k)
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = np.sqrt(np.where(c > 0, s / np.maximum(c, 1), np.nan))
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return np.column_stack([[x[p].mean() for p in parts], [x[p].min() for p in parts],
                            [x[p].max() for p in parts], rms, lo, hi, cnt])


def spearman_diff_chunk_ci(a, b, target, chunk):
    """95% delete-a-chunk jackknife interval of ``spearman(b, target) - spearman(a, target)`` (average ranks
    recomputed without each chunk, the t on chunks - 1 df; NT-446); (nan, nan) when ``chunk`` is None."""
    if chunk is None:
        return float("nan"), float("nan")
    a, b, target = (np.asarray(v, float) for v in (a, b, target))
    ones = np.ones((1, len(target)))
    d0 = float(w_spearman(ones, b, target)[0] - w_spearman(ones, a, target)[0])
    W = chunk_jackknife_weights(len(target), chunk)
    lo, hi, _, _ = chunk_jackknife_ci(d0, w_spearman(W, b, target) - w_spearman(W, a, target))
    return float(lo), float(hi)


def spearman_diff_ci(a, b, target, *, block: int, reps: int = 200, seed: int = 0):
    """95% circular-block-bootstrap interval of ``spearman(b, target) - spearman(a, target)``.

    Ranks are recomputed inside every resample (average ranks for the repeated samples)."""
    from scipy.stats import rankdata

    target = np.asarray(target, float)
    n = len(target)
    ga, gb, gt = (rankdata(np.asarray(v, float), method="dense").astype(np.int64) - 1 for v in (a, b, target))
    idx = _circular_blocks(n, block, reps, np.random.default_rng(seed))
    off = np.arange(reps)[:, None] * n

    def ranks(g):
        # average rank inside the resample = cum - (cnt - 1) / 2, whose mean is always (n + 1) / 2;
        # returned doubled and centred (a correlation does not see the scale)
        flat = (off + g[idx]).ravel()
        cnt = np.bincount(flat, minlength=reps * n)
        cum = np.cumsum(cnt.reshape(reps, n), axis=1).ravel()
        return (cum[flat] * 2.0 - cnt[flat] - n).reshape(reps, n)

    def corr(p, q):
        den = np.sqrt(np.einsum("ij,ij->i", p, p) * np.einsum("ij,ij->i", q, q))
        return np.where(den > 0, np.einsum("ij,ij->i", p, q) / np.where(den > 0, den, 1), np.nan)

    rt = ranks(gt)
    d = corr(ranks(gb), rt) - corr(ranks(ga), rt)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def realised_vol_scale(frame, windows=None, rv_bars: Optional[int] = None):
    """(u per horizon, closes per window) of the trailing realised-vol baseline, or (None, 0).

    ``u = std(1-bar close changes over the window) * sqrt(horizon bars)`` from the raw input windows
    (``windows``, default ``frame.X_raw``); only bars up to the sample's own close, so it is causal.
    ``rv_bars``: use only the last ``rv_bars`` closes of each window (default: the whole window).
    """
    explicit = windows is not None
    W = windows if explicit else getattr(frame, "X_raw", None)
    if W is None:
        return None, 0
    W = np.asarray(W, float)
    if W.ndim == 3 and W.shape[2] == 1:
        W = W[..., 0]
    if W.ndim != 2 or len(W) != len(frame) or W.shape[1] < 3:
        if explicit:
            raise ValueError(f"windows must be [N={len(frame)}, bars] raw close windows, got shape {W.shape}")
        return None, 0
    if rv_bars:
        if int(rv_bars) < 3:
            raise ValueError(f"rv_bars must be at least 3, got {rv_bars}")
        W = W[:, -int(rv_bars):]
    from neural_trade.calibration.conformal import interval_scale

    return interval_scale("realized_vol", windows=W, horizon_steps=frame.horizon_steps), int(W.shape[1])


def _mean(v) -> float:
    """Mean of ``v``, NaN (not a warning) when ``v`` is empty."""
    v = np.asarray(v, float)
    return float(v.mean()) if v.size else np.nan


def _z_scores(e, sig):
    """(z, n_z): ``e / sigma`` over the samples whose sigma is finite and above :data:`SIGMA_FLOOR`, in time
    order, and how many there are. A sigma at the floor gives no z (``e / 1e-12`` is the clamp's number, not
    a measurement), so those samples are left out, never filled in."""
    e, sig = np.asarray(e, float), np.asarray(sig, float)
    ok = np.isfinite(sig) & (sig > SIGMA_FLOOR)
    if ok.all():
        return e / np.maximum(sig, SIGMA_FLOOR), int(len(e))
    return e[ok] / sig[ok], int(ok.sum())


_NO_Z = f"no z: σ ≤ {SIGMA_FLOOR:g} on every sample (n/a)"     # a panel line (rows 2-3) where no sample has a z


def _z_subtitle(summ, hs, n: int) -> str:
    """The subtitle line naming the horizons whose sigma sits at the clamp ('' when none does)."""
    parts = []
    for h in hs:
        n_z = summ[h]["n_z"]
        if n_z == 0:
            parts.append(f"{h} has no z (n/a)")
        elif n_z < n:
            parts.append(f"{h}: z over {n_z:,} of {n:,} samples")
    if not parts:
        return ""
    return f"z = error / σ is not computed where σ ≤ {SIGMA_FLOOR:g} (rows 2-3): " + "; ".join(parts)


def _rel_change(after: float, before: float) -> float:
    """``after / before - 1``, NaN when ``before`` is 0 or not finite (a change from 0 is undefined)."""
    if not (np.isfinite(after) and np.isfinite(before)) or before <= 0:
        return np.nan
    return after / before - 1


def conformal_interval(frame, h: str):
    """``(lo, hi, usable)`` of horizon ``h``'s conformal interval, or None when the frame has none for ``h``
    or no sample has a finite interval. ``usable`` marks the samples whose bounds are both finite; the
    coverage and width are taken over those only, so NaN bounds never count as misses."""
    if frame.intervals is None or h not in frame.intervals:
        return None
    lo, hi = (np.asarray(a, float) for a in frame.intervals[h])
    usable = np.isfinite(lo) & np.isfinite(hi)
    if not usable.any():
        return None
    return lo, hi, usable


def variance_summary(frame, *, raw_delta: Optional[Dict[str, np.ndarray]] = None, windows=None,
                     rv_bars: Optional[int] = None, seed: int = 0) -> Dict[str, dict]:
    """The numbers the variance figure prints, per horizon.

    ``z = (y - served delta) / sigma``. Coverage and width are over the whole block and its two
    halves (first, second). ``spearman_*`` are rank correlations with the squared error, as in
    ``eval_report`` (``corr_var_err2_spearman``). A number that cannot be computed (a constant input,
    an empty half, a half whose mean width is 0, intervals with no finite bound) is NaN or absent,
    never filled in. ``n_conf``: samples with a finite conformal interval (``cov_conf`` is over them).
    """
    from scipy.stats import kurtosis, norm, spearmanr

    n = len(frame)
    u, rv_len = realised_vol_scale(frame, windows, rv_bars)
    half = n // 2
    first = np.arange(n) < half
    out = {}
    for i, h in enumerate(T.horizons_of(frame)):
        steps = S.horizon_steps(frame, h)
        sig, mu, y = frame.sigma(h), np.asarray(frame.delta[h], float), frame.y[:, i]
        e = y - mu
        # z is a measurement only where sigma is above the clamp; elsewhere it is error / 1e-12
        z, n_z = _z_scores(e, sig)
        std_z = float(z.std()) if n_z else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            # the kurtosis of a constant is undefined: NaN, printed as n/a
            kurt = float(kurtosis(z)) if std_z > 0 else np.nan
        r = dict(steps=steps, n=n, n_z=n_z, std_z=std_z, mean_abs_z=_mean(np.abs(z)),
                 # shape alone (scale removed): sqrt(2 / pi) = 0.798 for any Gaussian
                 mean_abs_z_over_std=_mean(np.abs(z)) / std_z if std_z > 0 else np.nan,
                 excess_kurtosis=kurt, p_z3=_mean(np.abs(z) > 3),
                 p_z258=_mean(np.abs(z) > 2.5758293),
                 gauss_p_z3=float(2 * norm.sf(3)), gauss_p_z258=0.01)
        r["spearman_head"] = float(spearmanr(sig, e ** 2).correlation) if np.ptp(sig) > 0 else np.nan
        if raw_delta is not None:
            er = y - np.asarray(raw_delta[h], float)
            r["spearman_raw"] = float(spearmanr(sig, er ** 2).correlation) if np.ptp(sig) > 0 else np.nan
        if u is not None:
            r["rv_bars"] = rv_len
            r["spearman_rv"] = float(spearmanr(u[h], e ** 2).correlation) if np.ptp(u[h]) > 0 else np.nan
            if np.ptp(sig) > 0 and np.ptp(u[h]) > 0:
                r["rv_minus_head_ci"] = spearman_diff_chunk_ci(sig, u[h], e ** 2, time_chunks(n, steps))
        g_in = np.abs(e) <= Z90 * sig
        g_w = 2 * Z90 * sig
        r.update(cov_gauss=_mean(g_in), cov_gauss_halves=(_mean(g_in[:half]), _mean(g_in[half:])),
                 width_gauss=_mean(g_w), width_gauss_halves=(_mean(g_w[:half]), _mean(g_w[half:])))
        iv = conformal_interval(frame, h)
        if iv is not None:
            lo, hi, ok = iv
            c_in, c_w = (y >= lo) & (y <= hi), hi - lo
            r.update(n_conf=int(ok.sum()), cov_conf=_mean(c_in[ok]),
                     cov_conf_halves=(_mean(c_in[ok & first]), _mean(c_in[ok & ~first])),
                     width_conf=_mean(c_w[ok]),
                     width_conf_halves=(_mean(c_w[ok & first]), _mean(c_w[ok & ~first])))
        out[h] = r
    return out


def _interval_line(n: int, hs, summ) -> str:
    """The subtitle line that names the intervals' methods (NT-015 (4)) and says that rows 1-4's do not hold their size
    when volatility regimes last (NT-446's study); the rank-correlation difference's chunk rule when it is shown."""
    line = "intervals: bootstrap / Bartlett, too narrow when vol regimes last (NT-446)"
    if any("rv_minus_head_ci" in summ[h] for h in hs):
        k = max(dm_chunks(n, summ[h]["steps"]) for h in hs)
        line += f" · ρ difference: {f'chunk t, {k} chunks' if k >= 2 else 'not resolved'}"
    return line


def _zero_beta_horizons(frame, raw_delta=None) -> list:
    """Horizons whose served delta is 0 because delta shrinkage set beta = 0.

    From ``frame.meta['delta_scale']`` when the frame carries it; otherwise a horizon counts only when
    its served delta is 0 on every sample while the raw head given in ``raw_delta`` is not."""
    betas = (getattr(frame, "meta", None) or {}).get("delta_scale") or {}
    out = []
    for h in T.horizons_of(frame):
        if h in betas:
            if betas[h] is not None and float(betas[h]) == 0.0:
                out.append(h)
        elif raw_delta is not None and h in raw_delta and h in frame.delta:
            served, raw = np.asarray(frame.delta[h], float), np.asarray(raw_delta[h], float)
            if len(served) and not np.any(served) and np.any(raw[np.isfinite(raw)]):
                out.append(h)
    return out


# ------------------------------------------------------------------ drawing helpers
def _thin_line(x, y):
    """x0 / dx / float32 y of an evenly spaced series, keeping at most MAX_LINE_POINTS points."""
    x, y = np.asarray(x), np.asarray(y, float)
    step = max(1, -(-len(y) // MAX_LINE_POINTS))
    return dict(x0=int(x[0]) if len(x) else 0, dx=step, y=y[::step].astype(np.float32))


def _key(fig, row, legend, name, group, *, line=None, marker=None, mode="lines"):
    """A legend-only entry in neutral ink: the key shows the style, not one horizon's colour."""
    import plotly.graph_objects as go

    fig.add_trace(go.Scatter(x=[None], y=[None], mode=mode, name=name, legendgroup=group, legend=legend,
                             line=line, marker=marker, hoverinfo="skip"), row, 1)


def _signed(v, fmt="+.3f"):
    """Signed number with a real minus sign; a value that rounds to zero carries no sign."""
    if v is None or not np.isfinite(v):
        return "n/a"
    s = format(v, fmt)
    if set(ch for ch in s if ch.isdigit()) <= {"0"}:
        s = s.lstrip("+-")
    return s.replace("-", "−")


def _pct(v):
    return "n/a" if not np.isfinite(v) else f"{100 * v:.2f}%"


def _num(v, fmt=".3f"):
    """``format(v, fmt)``, or "n/a" for a value that could not be computed."""
    return "n/a" if v is None or not np.isfinite(v) else format(v, fmt)


def _log_ticks(lo: float, hi: float, panel_px: float, min_px: float = 14.0) -> list:
    """Tick values of :data:`_LOG_TICKS` inside [lo, hi] on a log axis ``panel_px`` tall, at least
    ``min_px`` apart (so the labels never overprint on a short panel); 1 is always kept.

    A log axis needs ``0 < lo < hi``: anything else raises ValueError (the caller keeps 0 and NaN
    out of the range)."""
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi):
        raise ValueError(f"a log axis needs 0 < lo < hi, got lo={lo!r}, hi={hi!r}")
    per_decade = panel_px / max(float(np.log10(hi / lo)), 1e-9)
    cand = [v for v in _LOG_TICKS if lo <= v <= hi]
    keep = [1.0] if lo <= 1 <= hi else []
    for side in (sorted(v for v in cand if v > 1), sorted((v for v in cand if v < 1), reverse=True)):
        last = 1.0
        for v in side:
            if abs(np.log10(v / last)) * per_decade >= min_px:
                keep.append(v)
                last = v
    return sorted(keep)


# ------------------------------------------------------------------ figure
@L.labelled
def variance_analytics_figure(frame, config=None, *, window: int = 500, height: Optional[int] = None,
                              raw_delta: Optional[Dict[str, np.ndarray]] = None, windows=None,
                              rv_bars: Optional[int] = None, n_bins: int = 12, seed: int = 0):
    """Variance heads on one block (see the module docstring for the five rows).

    ``raw_delta``: the price heads before delta shrinkage (the variance head's training target); adds
    the RMS error around them to row 1. ``windows``: raw close windows [N, bars] for the trailing
    realised-vol baseline (default ``frame.X_raw``; no baseline when neither is present).
    ``rv_bars``: closes of each window the baseline uses (default: all). ``window``: trailing samples of
    rows 4-5. ``height``: figure height in px (default :data:`DEFAULT_HEIGHT`); values below
    :data:`MIN_HEIGHT` are raised, because the row headings keep a fixed pixel gap between the rows.
    The text is laid out to fit an output area of 1000 px or wider.
    """
    import plotly.graph_objects as go
    from scipy.stats import norm

    n = len(frame)
    # the raw heads as every analytics figure resolves them: given, carried by the frame, or served / beta
    raw_delta, _ = resolve_raw_heads(frame, raw_delta)
    summ = variance_summary(frame, raw_delta=raw_delta, windows=windows, rv_bars=rv_bars, seed=seed)
    u, rv_len = realised_vol_scale(frame, windows, rv_bars)
    hs = T.horizons_of(frame)           # one column per horizon (NT-042)
    n_h = len(hs)
    ivs = {h: conformal_interval(frame, h) for h in hs}   # None: no usable conformal interval for h
    has_iv = any(v is not None for v in ivs.values())
    w = int(min(window, max(2, n // 2)))
    bar_min = int(getattr(config, "RESAMPLE_MINUTES", 1) or 1) if config is not None else 1
    hours = w * bar_min / 60.0
    span = f"~{hours:.0f} h" if hours >= 1.5 else f"~{w * bar_min:.0f} min"

    # ---- panel titles: two short lines each (they must fit a 1000 px output area), horizon in colour
    def head(h, text, sub):
        c = T.HORIZON_COLORS[h]
        return (f"<span style='color:{c}'><b>{h}</b></span> {text}"
                f"<br><span style='font-size:11px;color:{T.MUTED}'>{sub}</span>")

    titles = []
    for h in hs:
        r = summ[h]
        lab = f"<span style='color:{T.HORIZON_COLORS[h]}'>({r['steps']} bars)</span>"
        if "spearman_rv" in r:
            ci = r.get("rv_minus_head_ci", (np.nan, np.nan))
            titles.append(head(h, f"{lab} ρ: head {_signed(r['spearman_head'])} · "
                                  f"{r['rv_bars']}-bar vol {_signed(r['spearman_rv'])}",
                               f"vol − head {_signed(r['spearman_rv'] - r['spearman_head'])}, "
                               + (f"95% CI {_signed(ci[0])} to {_signed(ci[1])}" if np.isfinite(ci).all()
                                  else "95% CI not resolved")))
        else:
            titles.append(head(h, f"{lab} ρ: head {_signed(r['spearman_head'])}",
                               "no raw input windows: no realised-vol baseline"))
    for h in hs:
        r = summ[h]
        titles.append(head(h, f"std z {_num(r['std_z'], '.2f')} · excess kurtosis {_signed(r['excess_kurtosis'], '+.2f')}",
                           _NO_Z if r["n_z"] == 0 else
                           f"shape: mean |z| ÷ std z {_num(r['mean_abs_z_over_std'], '.2f')} (Gaussian 0.80)"))
    for h in hs:
        r = summ[h]
        ratio = r["p_z3"] / r["gauss_p_z3"]
        # a conformal interval that never misses has ratio 0, which a log axis cannot show: say so
        no_miss = " · conformal: no miss (ratio 0, off the log axis)" if r.get("cov_conf") == 1.0 else ""
        titles.append(head(h, f"|z| > 3: {_pct(r['p_z3'])} vs {_pct(r['gauss_p_z3'])} Gaussian ({_num(ratio, '.1f')}×)",
                           _NO_Z + no_miss if r["n_z"] == 0 else f"|z| > 2.58: {_pct(r['p_z258'])} vs 1.00%{no_miss}"))
    for h in hs:
        r = summ[h]
        g0, g1 = r["cov_gauss_halves"]
        if "cov_conf" in r:
            c0, c1 = r["cov_conf_halves"]
            part = "" if r["n_conf"] == n else f" ({r['n_conf']:,} of {n:,} finite)"
            titles.append(head(h, f"coverage: conformal {_num(r['cov_conf'])}{part} · Gaussian {_num(r['cov_gauss'])}",
                               f"halves: conformal {_num(c0)}→{_num(c1)} · Gaussian {_num(g0)}→{_num(g1)}"))
        else:
            titles.append(head(h, f"coverage: Gaussian {_num(r['cov_gauss'])}",
                               f"halves: {_num(g0)}→{_num(g1)} (no conformal intervals)"))
    for h in hs:
        r = summ[h]
        g0, g1 = r["width_gauss_halves"]
        if "width_conf" in r:
            c0, c1 = r["width_conf_halves"]
            part = "" if r["n_conf"] == n else " (finite only)"
            titles.append(head(h, f"mean width: conformal {_num(r['width_conf'], ',.0f')}{part} · Gaussian "
                                  f"{_num(r['width_gauss'], ',.0f')} {L.quote()}",
                               f"2nd half vs 1st: conformal {_signed(_rel_change(c1, c0), '+.0%')} · Gaussian "
                               f"{_signed(_rel_change(g1, g0), '+.0%')}"))
        else:
            titles.append(head(h, f"mean width: Gaussian {_num(r['width_gauss'], ',.0f')} {L.quote()}",
                               f"2nd half vs 1st: {_signed(_rel_change(g1, g0), '+.0%')}"))

    # ---- figure subtitle: short lines (each fits a 1000 px output area)
    sub_lines = [
        f"{frame.split} block, {n:,} samples · error = y − served delta (β × raw head), as in eval_report "
        "· z = error / σ",
        "σ was trained on the raw head's errors · ρ = rank correlation (Spearman) with the squared error",
        "RMS on the diagonal + PIT hump + tail ratio above 1 = tails heavier than a Gaussian, not a too-wide σ.",
        "σ too wide: RMS below the diagonal and std z < 1 · too narrow: U-shaped PIT and std z > 1",
        _interval_line(n, T.horizons_of(frame), summ)]
    if frame.split == "cal":
        sub_lines.insert(1, "conformal coverage is 90% by construction on this block (the conformal scale "
                            "was fitted on it)")
    if n < MIN_SAMPLES:
        sub_lines.insert(1, f"too few samples ({n}) for these statistics: every number and band below is "
                            "noise; n/a where it cannot be computed")
    z_line = _z_subtitle(summ, hs, n)
    if z_line:
        sub_lines.insert(1, z_line)
    zero = _zero_beta_horizons(frame, raw_delta)
    if zero:
        where = "every horizon" if len(zero) == len(hs) else ", ".join(zero)
        sub_lines.insert(1, f"β = 0 on {where} (delta shrinkage): the served delta is 0"
                            f"{'' if len(zero) == len(hs) else ' there'}, so error = y"
                            + (" · row 1 adds the raw heads" if raw_delta is not None else ""))

    # ---- vertical layout in pixels: the gap between rows is fixed, whatever the height
    margin_t = _TITLE_PX + _SUB_LINE_PX * len(sub_lines) + _HEAD_PX + _TITLES_PX + 8
    extra = margin_t - _MARGIN_T                   # a fifth subtitle line on the cal block
    height = max(int(height) if height else DEFAULT_HEIGHT + extra, MIN_HEIGHT + extra)
    plot_h = height - margin_t - _MARGIN_B
    fig = _grid(_ROWS, titles, vspace=_GAP_PX / plot_h, row_heights=list(_ROW_HEIGHTS), cols=n_h)
    for a in fig.layout.annotations:
        a.update(font=dict(color=T.INK_2, size=12))

    rv_name = f"baseline: {rv_len}-bar realised vol × √horizon"
    tail_lo, tail_hi = [], []
    upper_only = False                  # some level of row 3 has no exceedance in some column
    for j, h in enumerate(hs, start=1):
        i, c = j - 1, T.HORIZON_COLORS[h]
        r = summ[h]
        steps = r["steps"]
        sig, mu, y = frame.sigma(h), np.asarray(frame.delta[h], float), frame.y[:, i]
        e = y - mu
        z, n_z = _z_scores(e, sig)          # rows 2-3: only samples whose sigma is above the floor
        block = BOOT_BLOCK_HORIZONS * steps
        lags = LRV_LAG_HORIZONS * steps

        # 1: RMS error per sigma bin (+ baseline, + raw-head view)
        t = binned_rms(sig, e, n_bins, block=block, seed=seed + j)
        xs = [t[:, 0]]
        fig.add_trace(go.Scatter(
            x=t[:, 0], y=t[:, 3], mode="lines+markers", name="RMS error per σ bin", legendgroup="rms",
            showlegend=False, line=dict(color=c, width=2), marker=dict(size=6, color=c),
            error_y=dict(type="data", symmetric=False, array=t[:, 5] - t[:, 3], arrayminus=t[:, 3] - t[:, 4],
                         thickness=1, width=3, color=c),
            customdata=np.column_stack([t[:, 1], t[:, 2], t[:, 4], t[:, 5], t[:, 6]]),
            hovertemplate="predicted σ bin %{customdata[0]:,.0f}" + L.amount_suffix() + " to %{customdata[1]:,.0f}" + L.amount_suffix() + " "
                          "(mean %{x:,.0f}" + L.amount_suffix() + ")<br>RMS error %{y:,.1f}" + L.amount_suffix() + " (95% CI %{customdata[2]:,.0f}" + L.amount_suffix() + " to "
                          "%{customdata[3]:,.0f}" + L.amount_suffix() + ", block bootstrap)<br>n %{customdata[4]:,.0f}<extra></extra>"),
            1, j)
        if raw_delta is not None:
            tr = binned_rms(sig, y - np.asarray(raw_delta[h], float), n_bins, reps=0)
            fig.add_trace(go.Scatter(
                x=tr[:, 0], y=tr[:, 3], mode="lines+markers", name="RMS error around the raw price head",
                legendgroup="raw", showlegend=False, line=dict(color=c, width=1.5, dash=T.ALT_DASH),
                marker=dict(size=7, symbol="diamond-open", color=c),
                hovertemplate="predicted σ %{x:,.0f}" + L.amount_suffix() + "<br>RMS of y − raw head %{y:,.1f}" + L.amount_suffix() + "<br>"
                              f"rank corr(σ, err²) around the raw head {_signed(r['spearman_raw'])}"
                              "<extra></extra>"), 1, j)
        if u is not None:
            tb = binned_rms(u[h], e, n_bins, reps=0)
            xs.append(tb[:, 0])
            fig.add_trace(go.Scatter(
                x=tb[:, 0], y=tb[:, 3], mode="lines+markers", name=rv_name, legendgroup="rv", showlegend=False,
                line=dict(color=T.NEUTRAL, width=1.25), marker=dict(size=5, symbol="square", color=T.NEUTRAL),
                customdata=np.column_stack([tb[:, 1], tb[:, 2]]),
                hovertemplate=f"trailing {rv_len}-bar realised vol × √{steps} bars<br>"
                              "forecast bin %{customdata[0]:,.0f}" + L.amount_suffix() + " to %{customdata[1]:,.0f}" + L.amount_suffix() + " "
                              "(mean %{x:,.0f}" + L.amount_suffix() + ")<br>RMS error %{y:,.1f}" + L.amount_suffix() + "<extra></extra>"), 1, j)
        lo_x = float(min(a.min() for a in xs))
        hi_x = float(max(a.max() for a in xs))
        fig.add_trace(go.Scatter(x=[lo_x, hi_x], y=[lo_x, hi_x], mode="lines", name="calibrated: RMS error = σ",
                                 legendgroup="diag", showlegend=False,
                                 line=dict(color=T.NEUTRAL, dash=DIAG_DASH, width=1), hoverinfo="skip"), 1, j)

        # 2: PIT, pre-binned, with the range a calibrated sigma shows from noise as two thin grey edges
        # over the bars (a filled band over opaque bars would tint them two-tone)
        pit = norm.cdf(z)
        counts, edges = np.histogram(pit, bins=20, range=(0.0, 1.0))
        width = edges[1] - edges[0]
        dens = counts / max(n_z, 1) / width
        if n_z:      # without a single z there is no histogram and no band to draw; the title says why
            fig.add_trace(go.Bar(x=(edges[:-1] + width / 2).astype(np.float32), y=dens.astype(np.float32),
                                 width=width, name="PIT density", legendgroup="pit", showlegend=False,
                                 marker=dict(color=c, line=dict(width=0)),
                                 customdata=np.column_stack([edges[:-1], edges[1:], counts]),
                                 hovertemplate="PIT %{customdata[0]:.2f} to %{customdata[1]:.2f}<br>density %{y:.2f}"
                                               "<br>n %{customdata[2]:,.0f}<extra></extra>"), 2, j)
        fig.add_trace(go.Scatter(x=[0, 1], y=[1, 1], mode="lines", name="uniform", legendgroup="uniform",
                                 showlegend=False, line=dict(color=T.NEUTRAL, width=1),
                                 hovertemplate="uniform density 1<extra></extra>"), 2, j)
        if n_z:
            # step lines over the bin edges, two separate edges: each bin's own band (wider where its hits come
            # in bursts, as the tails' do in volatility regimes)
            hwb, fac = pit_band(pit, edges, lags)              # one step per bin (NT-015 (3))
            sx = np.round(np.repeat(edges, 2)[1:-1], 6).tolist()
            lo_b = np.round(np.repeat(np.maximum(0.0, 1 - hwb), 2), 5).tolist()
            hi_b = np.round(np.repeat(1 + hwb, 2), 5).tolist()
            cd = np.round(np.repeat(np.c_[hwb, fac], 2, axis=0), 4).tolist()
            fig.add_trace(go.Scatter(
                x=sx + [None] + sx, y=lo_b + [None] + hi_b, customdata=cd + [[None, None]] + cd,
                mode="lines", name="noise range if calibrated", legendgroup="pit-band", showlegend=False,
                line=dict(color=T.NEUTRAL, dash=_BAND_EDGE_DASH, width=1),
                hovertemplate="a calibrated σ keeps this bin inside 1 ± %{customdata[0]:.2f} (95%, overlap factor "
                              "%{customdata[1]:.1f}; too narrow when volatility regimes last)<extra></extra>"), 2, j)

        # 3: tails - observed rate of |z| > k over the Gaussian rate, with 95% CIs on the effective count
        p0 = 2 * norm.sf(K_GRID)
        obs = np.array([np.mean(np.abs(z) > k) if n_z else np.nan for k in K_GRID])
        ne = np.array([n_z / lrv_factor(np.abs(z) > k, lags) for k in K_GRID])
        _, wlo, whi = S.wilson(obs * ne, ne)
        ratio = T.positive(obs / p0)
        if n_z:
            fig.add_trace(go.Scatter(
                x=K_GRID, y=ratio, mode="lines+markers", name="observed ÷ Gaussian", legendgroup="tail",
                showlegend=False, line=dict(color=c, width=2), marker=dict(size=6, color=c),
                error_y=dict(type="data", symmetric=False, array=np.maximum(whi / p0 - obs / p0, 0),
                             arrayminus=np.maximum(obs / p0 - np.maximum(wlo, 1e-12) / p0, 0),
                             thickness=1, width=3, color=c),
                customdata=np.column_stack([100 * obs, 100 * p0, wlo / p0, whi / p0]),
                hovertemplate="|z| > %{x:.2f}: %{customdata[0]:.2f}% of samples vs %{customdata[1]:.2f}% Gaussian"
                              "<br>ratio %{y:.2f} (95% CI %{customdata[2]:.2f} to %{customdata[3]:.2f})"
                              "<extra></extra>"), 3, j)
            # Axis rule: a level with no exceedance has ratio 0 (a gap on the log axis) and a lower bound of 0;
            # its Wilson lower bound is then a rounding residue (about 1e-17), not a measurement, so only levels
            # with at least one exceedance give the axis a lower limit. Their upper bounds always count: an
            # upper bound without a lower one is information, drawn as an open triangle below.
            seen = obs > 0
            tail_lo += [float(v) for v in (wlo / p0)[seen] if v > 0 and np.isfinite(v)]
            tail_hi += [float(v) for v in (whi / p0) if v > 0 and np.isfinite(v)]
            if not seen.all():
                upper_only = True
                kz, ub = K_GRID[~seen], (whi / p0)[~seen]
                fig.add_trace(go.Scatter(
                    x=kz, y=ub, mode="markers", name="no exceedance: 95% upper bound", legendgroup="tail-ub",
                    showlegend=False, marker=dict(size=8, symbol="triangle-down-open", color=c, line=dict(width=1.5)),
                    customdata=np.column_stack([ne[~seen]]),
                    hovertemplate=f"|z| > %{{x:.2f}}: no sample of {n_z:,} (rate 0, below the log axis)"
                                  "<br>95% upper bound: ratio %{y:.2f} (Wilson, %{customdata[0]:,.0f} effective "
                                  "samples)<extra></extra>"), 3, j)
        fig.add_trace(go.Scatter(x=[float(K_GRID[0]), float(K_GRID[-1])], y=[1, 1], mode="lines",
                                 name="Gaussian rate (ratio 1)", legendgroup="gauss1", showlegend=False,
                                 line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1), hoverinfo="skip"), 3, j)
        partial = "cov_conf" in r and r["n_conf"] < n      # some samples have no finite interval
        if "cov_conf" in r:
            miss = 1 - r["cov_conf"]
            if miss > 0:      # no miss: ratio 0 has no place on a log axis; the panel title says so
                tail_lo.append(miss / 0.10)
                tail_hi.append(miss / 0.10)
            over = f" of the {r['n_conf']:,} samples with a finite interval (of {n:,})" if partial else ""
            fig.add_trace(go.Scatter(
                x=[Z90], y=T.positive([miss / 0.10]), mode="markers", name="conformal 90% interval", legendgroup="conf",
                showlegend=False, marker=dict(size=10, symbol="diamond", color=c, line=dict(color=T.PAPER, width=1)),
                hovertemplate=f"conformal 90% interval misses {100 * miss:.2f}%{over} (nominal 10%)<br>"
                              "ratio %{y:.2f}<extra></extra>"), 3, j)

        # 4: trailing coverage with the range expected from noise around 0.90
        g_in = (np.abs(e) <= Z90 * sig).astype(float)
        c_in = c_w = None
        if ivs[h] is not None:
            # samples without a finite interval are gaps (NaN), never misses
            lo, hi, ok = ivs[h]
            c_in = np.where(ok, ((y >= lo) & (y <= hi)).astype(float), np.nan)
            c_w = np.where(ok, hi - lo, np.nan)
        # one band for both lines: the wider of the two indicators' overlap factors
        vif_c = max(lrv_factor(v, lags) for v in ((g_in,) if c_in is None else (c_in, g_in)))
        hw_c = 1.96 * np.sqrt(0.09 * vif_c / w)
        fig.add_hrect(y0=0.9 - hw_c, y1=min(1.0, 0.9 + hw_c), fillcolor=_BAND, line_width=0, layer="below",
                      exclude_empty_subplots=False, row=4, col=j)
        fig.add_trace(go.Scatter(x=[w - 1, n - 1], y=[0.9, 0.9], mode="lines", name="90% target", legendgroup="target",
                                 showlegend=False, line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1),
                                 hovertemplate=f"90% target; noise range ±{hw_c:.3f} (overlap factor {vif_c:.1f}). "
                                               "Pointwise 95%: over a long block the<br>trailing line leaves "
                                               "it now and then by chance alone<extra></extra>"), 4, j)
        # Trailing lines with missing bounds: the mean over the window's finite samples, and a break where
        # fewer than MIN_FINITE_SHARE of the w samples are finite (one NaN would otherwise blank the line)
        min_fin = int(np.ceil(MIN_FINITE_SHARE * w))
        fin_note = (f"<br>over the window's samples with a finite interval (drawn where at least {min_fin} of "
                    f"{w} are)") if partial else ""
        if c_in is not None:
            x, cov = _rolling_mean(c_in, w, min_finite=min_fin)
            fig.add_trace(go.Scatter(**_thin_line(x, cov), mode="lines", name="conformal interval", legendgroup="conf-cov",
                                     showlegend=False, line=dict(color=c, width=1.5),
                                     hovertemplate="sample %{x}<br>conformal coverage %{y:.3f}" + fin_note
                                                   + "<extra></extra>"), 4, j)
        x, covg = _rolling_mean(g_in, w)
        fig.add_trace(go.Scatter(**_thin_line(x, covg), mode="lines", name="Gaussian ±1.645σ",
                                 legendgroup="gauss-cov", showlegend=False,
                                 line=dict(color=c, width=1.5, dash=T.ALT_DASH),
                                 hovertemplate="sample %{x}<br>Gaussian coverage %{y:.3f}<extra></extra>"), 4, j)

        # 5: trailing mean interval width
        if c_w is not None:
            x, wc = _rolling_mean(c_w, w, min_finite=min_fin)
            fig.add_trace(go.Scatter(**_thin_line(x, wc), mode="lines", name="conformal width", legendgroup="conf-cov",
                                     showlegend=False, line=dict(color=c, width=1.5),
                                     hovertemplate="sample %{x}<br>conformal width %{y:,.0f}" + L.amount_suffix()
                                                   + fin_note + "<extra></extra>"), 5, j)
        x, wg = _rolling_mean(2 * Z90 * sig, w)
        fig.add_trace(go.Scatter(**_thin_line(x, wg), mode="lines", name="Gaussian width", legendgroup="gauss-cov",
                                 showlegend=False, line=dict(color=c, width=1.5, dash=T.ALT_DASH),
                                 hovertemplate="sample %{x}<br>Gaussian width 2×1.645σ %{y:,.0f}" + L.amount_suffix() + ""
                                               "<extra></extra>"), 5, j)
        fig.update_xaxes(matches=f"x{4 * n_h + j}", row=4, col=j)

        fig.update_xaxes(title_text=f"predicted σ or baseline forecast ({L.quote()}), bin mean" if u is not None
                         else f"predicted σ ({L.quote()}), bin mean", row=1, col=j)
        fig.update_xaxes(title_text="PIT = Φ((y − served delta) / σ)", range=[0, 1], row=2, col=j)
        fig.update_xaxes(title_text="k (multiples of σ)", row=3, col=j)
        fig.update_xaxes(title_text="sample (time order)", row=4, col=j)
        fig.update_xaxes(title_text="sample (time order)", row=5, col=j)

    # ---- axes: y titles in column 1, one shared scale per row where horizons are comparable
    fig.update_yaxes(title_text=f"RMS of y − served delta ({L.quote()})", row=1, col=1)
    fig.update_yaxes(title_text="density", row=2, col=1)
    fig.update_yaxes(title_text="observed ÷ Gaussian", row=3, col=1)
    fig.update_yaxes(title_text="share inside interval", row=4, col=1)
    fig.update_yaxes(title_text=f"mean width ({L.quote()})", row=5, col=1)
    for row in (2, 4):
        for col in range(2, n_h + 1):
            fig.update_yaxes(matches=f"y{(row - 1) * n_h + 1}", row=row, col=col)
    # row 3: one fixed log range for all columns (the shared scale), always reaching below 1x so
    # the sub-Gaussian rates at k ~ 1 (a peaked centre) read off a tick. No `matches` here: in
    # plotly.js 3.5 a fixed range on a matched group switches off the autorange of the row-4 group.
    lo_r = min([0.5] + [0.85 * v for v in tail_lo])
    hi_r = max([2.0] + [1.2 * v for v in tail_hi])
    yd3 = fig.get_subplot(3, 1).yaxis.domain
    ticks = _log_ticks(lo_r, hi_r, (yd3[1] - yd3[0]) * plot_h)
    for col in range(1, n_h + 1):
        fig.update_yaxes(type="log", range=[float(np.log10(lo_r)), float(np.log10(hi_r))], autorange=False,
                         tickvals=ticks, ticktext=[f"{v:g}×" for v in ticks], row=3, col=col)
    fig.update_xaxes(title_standoff=6)

    # ---- per-row legends (neutral swatches, the key names the style); the legend title is the row
    # heading, on its own line above the keys (a heading beside the keys is not counted when plotly
    # wraps the keys, which cut them off in narrow outputs)
    ink = T.INK_2
    _key(fig, 1, "legend", "RMS error per σ bin, 95% CI", "rms", mode="lines+markers",
         line=dict(color=ink, width=2), marker=dict(size=6, color=ink))
    if u is not None:
        _key(fig, 1, "legend", rv_name, "rv", mode="lines+markers", line=dict(color=T.NEUTRAL, width=1.25),
             marker=dict(size=5, symbol="square", color=T.NEUTRAL))
    if raw_delta is not None:
        _key(fig, 1, "legend", "RMS around raw head (training target)", "raw", mode="lines+markers",
             line=dict(color=ink, width=1.5, dash=T.ALT_DASH), marker=dict(size=7, symbol="diamond-open", color=ink))
    _key(fig, 1, "legend", "calibrated: RMS = σ", "diag", line=dict(color=T.NEUTRAL, dash=DIAG_DASH, width=1))
    _key(fig, 2, "legend2", "PIT density (20 bins)", "pit", mode="markers",
         marker=dict(symbol="square", size=11, color=ink))
    _key(fig, 2, "legend2", "noise range if calibrated (95% per bin)", "pit-band",
         line=dict(color=T.NEUTRAL, dash=_BAND_EDGE_DASH, width=1))
    _key(fig, 2, "legend2", "uniform", "uniform", line=dict(color=T.NEUTRAL, width=1))
    _key(fig, 3, "legend3", "observed ÷ Gaussian, 95% CI", "tail", mode="lines+markers",
         line=dict(color=ink, width=2), marker=dict(size=6, color=ink))
    if has_iv:
        _key(fig, 3, "legend3", "conformal 90% interval: miss rate ÷ 10%", "conf", mode="markers",
             marker=dict(size=10, symbol="diamond", color=ink))
    if upper_only:
        _key(fig, 3, "legend3", "no exceedance: 95% upper bound", "tail-ub", mode="markers",
             marker=dict(size=8, symbol="triangle-down-open", color=ink, line=dict(width=1.5)))
    _key(fig, 3, "legend3", "Gaussian rate (ratio 1)", "gauss1", line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1))
    if has_iv:
        _key(fig, 4, "legend4", "conformal interval", "conf-cov", line=dict(color=ink, width=1.5))
    _key(fig, 4, "legend4", "Gaussian ±1.645σ around served delta", "gauss-cov",
         line=dict(color=ink, width=1.5, dash=T.ALT_DASH))
    _key(fig, 4, "legend4", "noise range (pointwise 95%)", "cov-band", mode="markers",
         marker=dict(symbol="square", size=11, color=_BAND))
    _key(fig, 4, "legend4", "90% target", "target", line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1))
    # every trace joins its row's legend, so a key toggles that series in all three columns (row 5
    # shares row 4's keys)
    for tr in fig.data:
        row = (int((tr.yaxis or "y")[1:] or 1) - 1) // n_h + 1
        tr.legend = ("legend", "legend2", "legend3", "legend4", "legend4")[row - 1]

    T.apply(fig, title="Variance heads", subtitle="<br>".join(sub_lines), height=height)
    fig.update_layout(bargap=0, margin=dict(t=margin_t, b=_MARGIN_B))

    # row headings: each row's legend (heading on top, keys below) sits just above its panel titles
    headings = {
        "legend": "1 · Does σ size and rank the error? (95% CIs: block bootstrap)",
        "legend2": "2 · Error shape: PIT histogram (flat = calibrated; Gaussian z: std 1, excess kurtosis 0)",
        "legend3": "3 · Tails: rate of |z| > k relative to a Gaussian (log scale)",
        "legend4": f"4 · 90% interval coverage, trailing {w} samples ({bar_min}-min bars, {span})",
    }
    lift = (_TITLES_PX + 2) / plot_h
    for row, lid in enumerate(("legend", "legend2", "legend3", "legend4"), start=1):
        yd = fig.get_subplot(row, 1).yaxis.domain
        fig.update_layout({lid: dict(
            title=dict(text=f"<b>{headings[lid]}</b>", side="top", font=dict(color=T.INK, size=12)),
            orientation="h", x=0.0, xanchor="left", y=yd[1] + lift, yanchor="bottom",
            # itemsizing "trace": each key shows the drawn line width and dash (with "constant" plotly
            # draws every key line 5 px wide, which turns a thin dashed edge into a solid bar)
            font=dict(size=11, color=T.INK_2), bgcolor="rgba(0,0,0,0)", itemsizing="trace", itemwidth=30,
            groupclick="togglegroup", tracegroupgap=0)})
    yd = fig.get_subplot(5, 1).yaxis.domain
    styles = ("solid = conformal (hi − lo) · dash-dot = Gaussian 2 × 1.645σ" if has_iv
              else "dash-dot = Gaussian 2 × 1.645σ (no conformal intervals)")
    fig.add_annotation(x=0.0, xref="paper", xanchor="left", y=yd[1] + lift, yref="paper", yanchor="bottom",
                       showarrow=False, align="left",
                       text=f"<b>5 · Interval width, trailing {w} samples</b><br>"
                            f"<span style='font-size:11px;color:{T.INK_2}'>line styles as in row 4: {styles}</span>",
                       font=dict(color=T.INK, size=12))
    if n < MIN_SAMPLES:
        # the curves are drawn, so every panel carries the warning, not only the subtitle
        for row in range(1, _ROWS + 1):
            for col in range(1, n_h + 1):
                fig.add_annotation(text=f"too few samples ({n}): noise", x=0.5, y=0.92, xref="x domain",
                                   yref="y domain", xanchor="center", yanchor="top", showarrow=False,
                                   font=dict(color=T.INK_2, size=11), bgcolor=T.rgba(T.PAPER, 0.8), row=row, col=col)
    return fig
