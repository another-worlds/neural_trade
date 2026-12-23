"""Direction confidence and cross-horizon coherence (one column per horizon).

* :func:`confidence_analytics_figure` - accuracy by decile of |P(up) - 0.5|, selective accuracy
  (keep only the most decided x%), accuracy by decile of the strategies' variance confidence
  exp(-var / var_scale), and the confusion matrices with recall / precision / MCC.
* :func:`coherence_analytics_figure` - how the horizons agree: P(up) correlation, the eight
  vote patterns, the realised up-rate by number of horizons voting up, direction head vs price
  head sign agreement (raw heads, as the eval report), |delta| ordering (raw heads), and the
  strategies' vote agreement. Where beta = 0 the served delta is identically 0: its sign and
  ordering are drawn as n/a, never as a measured share.

Uncertainty. Consecutive 1-minute samples have overlapping targets (a 20-bar outcome shares 19
bars with its neighbour), so the correctness of neighbouring calls is strongly correlated. Every
interval here is a 95% moving-block bootstrap over the time-ordered block (80-bar blocks: the
method, block length and draw the evaluation report uses for its confidence gap), applied to each
subset through prefix sums over the resampled blocks, so a decile scattered in time and a
contiguous stretch are both treated honestly, and memory stays small at any block length. A
block too short for it falls back to a Wilson interval on N / steps effective samples
(``stats.wilson``).

Chance references. Accuracy is read against what no skill would score on the same samples:
random calls with the model's own up/down mix, q * b + (1 - q) * (1 - b) (q = share of up calls,
b = share of up moves), and against the test block's majority class ("always up").
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from neural_trade.metrics.statistics import short_block_note
from neural_trade.visualization import labels as L
from neural_trade.visualization import stats as S
from neural_trade.visualization import theme as T
from neural_trade.visualization.analytics_common import DESIGN_PX, _grid, _labels, resolve_raw_heads
from neural_trade.visualization.analytics_direction import calibration_applied

H = T.HORIZONS                  # the reference three; each figure draws its frame's own (NT-042)
PATTERNS = ("UUU", "UUD", "UDU", "UDD", "DUU", "DUD", "DDU", "DDD")


def _patterns(n: int) -> tuple:
    """The 2^n vote patterns, all-up first, h0 the most significant letter (n = 3: ``PATTERNS``)."""
    return tuple("".join("D" if (c >> (n - 1 - k)) & 1 else "U" for k in range(n)) for c in range(2 ** n))
CI_NOTE = "95% CI: 80-bar moving-block bootstrap (neighbouring outcomes overlap)"
REF_DASH = "6px,4px"            # reference lines (an explicit pattern: the legend draws "dash" as one block)
TICK = dict(symbol="line-ew-open", size=18, line=dict(color=T.NEUTRAL, width=2), color=T.NEUTRAL)
NOSKILL_W = 1.25                # the no-skill curve: thin grey, against the 2.5 px horizon-coloured accuracy line
NOSKILL_KEY = "no skill: the same up/down mix at random"
KEY_ROW_PX = 23                 # the row of legend keys under a legend-title heading
# the coherence figure, in px: five subtitle lines over row 1's headings; row 1's tick labels (patterns at an
# angle) and x title under it; a panel's height (NT-020: the headings set the top margin and the row gap)
SUBTITLE_PX, X_BLOCK_PX, PANEL_PX = 136, 87, 288
MAJORITY_KEY = "this block's majority (hindsight)"   # a rate known only after the block: not a forecast
TITLE_PX = 17                   # one line of a 13 px panel title (the titles have two lines, NT-020)
GAP_PX = 176                    # between rows: ticks (3 lines), x title (2 lines), heading (2 lines), titles
REF_TICK_INKS = (T.INK, T.PAPER)    # a reference tick on a bar: whichever contrasts more with that bar
# a reference tick on a bar is drawn in the ink that contrasts most with it (WCAG >= 3:1, NT-020)
TICK_ON_BAR = dict(symbol="line-ew-open", size=18)


# ------------------------------------------------------------------ uncertainty
def _boot_plan(n: int, *, n_boot: int = 1000, seed: int = 0, block: Optional[int] = None):
    """A moving-block bootstrap over ``n`` time-ordered bars, or None when ``n`` is shorter than two blocks.

    The evaluation report's draw (the same generator call: nb = ceil(n / block) blocks of ``block``
    bars, the last one cut so a resample holds n bars). Resample r concatenates the bars
    [starts[r, j], ends[r, j]) over the blocks j. Returned as the sparse [n_boot, n + 1] operator
    ``B`` with +1 at every block end and -1 at every block start: for prefix sums c (c[0] = 0,
    c[i] = sum of the first i bars), ``B @ c`` is each resample's sum. Memory O(n_boot * n / block),
    never an [n_boot, n] matrix.
    """
    from scipy import sparse

    from neural_trade.evaluation.report import BLOCK

    block = int(BLOCK if block is None else block)
    if n_boot <= 0 or n < 2 * block:
        return None
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    lens = np.full(nb, block)
    lens[-1] = n - (nb - 1) * block
    rows = np.repeat(np.arange(n_boot), nb)
    vals = np.r_[np.ones(starts.size), -np.ones(starts.size)]
    return sparse.csr_matrix((vals, (np.r_[rows, rows], np.r_[(starts + lens).ravel(), starts.ravel()])),
                             shape=(n_boot, n + 1))


def _resample_sums(sub, x, plan, *, budget: int = 2_000_000):
    """[k, n_boot]: in every bootstrap resample, the sum of ``x`` over each row of the boolean [k, N]
    ``sub`` (``x`` None: the number of the subset's bars in the resample).

    Prefix sums over the bars, one column per subset, in chunks of about ``budget`` elements, so peak
    memory does not grow with n_boot * N; a block [s, e) adds c[e] - c[s] (``plan @ c``).
    """
    sub = np.atleast_2d(sub)
    k, n = sub.shape
    out = np.empty((k, plan.shape[0]))
    step = max(1, int(budget) // (n + 1))
    for a in range(0, k, step):
        v = sub[a:a + step].astype(float)
        if x is not None:
            v *= x
        c = np.zeros((n + 1, len(v)))
        np.cumsum(v.T, axis=0, out=c[1:])
        out[a:a + step] = (plan @ c).T
    return out


def _subset_rates(x, subsets, plan, steps: int = 1):
    """Share of ``x`` (0/1 over all N bars) inside each subset (rows of a boolean [k, N] matrix).

    Returns (rate, lo, hi, n): the 95% interval is the percentile interval of the block-bootstrap
    rate when ``plan`` (``_boot_plan``) is given, else a Wilson interval on n / steps effective samples.
    """
    sub = np.atleast_2d(np.asarray(subsets, bool))
    x = np.asarray(x, float)
    n = sub.sum(1).astype(float)
    k = np.array([x[row].sum() for row in sub])
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(n > 0, k / np.maximum(n, 1.0), np.nan)
    if plan is None:
        _, lo, hi = S.wilson(k, n, steps=steps)
    else:
        num, den = _resample_sums(sub, x, plan), _resample_sums(sub, None, plan)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
        ok = np.isfinite(r).any(1)
        lo, hi = np.full(len(n), np.nan), np.full(len(n), np.nan)
        if ok.any():
            lo[ok], hi[ok] = np.nanpercentile(r[ok], [2.5, 97.5], axis=1)
    lo, hi = np.where(n > 0, lo, np.nan), np.where(n > 0, hi, np.nan)
    return rate, np.minimum(lo, rate), np.maximum(hi, rate), n.astype(int)


def _confidence_gap(correct, confidence, threshold, *, n_boot: int = 1000, seed: int = 0):
    """``evaluation.report.confidence_gap`` with the same draw and the same numbers (tested), without
    its [n_boot, n] resample matrices (about 1 GB at a month of 1-minute bars)."""
    from neural_trade.evaluation.report import confidence_gap

    correct = np.asarray(correct, float)
    hi = np.asarray(confidence) > threshold
    plan = _boot_plan(len(correct), n_boot=n_boot, seed=seed)
    if plan is None or hi.all() or not hi.any():            # the report's INSUFFICIENT row (it returns early)
        return confidence_gap(correct, confidence, threshold, n_boot=n_boot, seed=seed)
    sub = np.stack([hi, ~hi])
    num, den = _resample_sums(sub, correct, plan), _resample_sums(sub, None, plan)
    with np.errstate(invalid="ignore", divide="ignore"):
        gaps = num[0] / den[0] - num[1] / den[1]
    lo, up = np.nanpercentile(gaps, [2.5, 97.5])
    gap = correct[hi].mean() - correct[~hi].mean()
    if lo > 0 and gap >= 0.01:
        verdict = "WORKS"
    elif up < 0 and gap <= -0.01:
        verdict = "INVERTED"
    else:
        verdict = "NOISE"
    return {"gap": float(gap), "ci": [float(lo), float(up)], "verdict": verdict, "threshold": float(threshold),
            "acc_high": float(correct[hi].mean()), "acc_low": float(correct[~hi].mean()), "n_high": int(hi.sum())}


def _noskill(q, b):
    """Accuracy of random calls that say up with probability q when a share b of the moves is up."""
    return q * b + (1 - q) * (1 - b)


# ------------------------------------------------------------------ small helpers
def _rho_text(v) -> str:
    """A rank correlation as the title prints it; "n/a" when it is undefined (a constant input)."""
    return "n/a" if v is None or not np.isfinite(v) else f"{v:+.2f}"


def _gap_text(g) -> str:
    if not g or not np.isfinite(g.get("gap", np.nan)):
        return "gap n/a"
    lo, hi = g["ci"]
    return f"gap {g['gap']:+.3f} [{lo:+.3f}, {hi:+.3f}] {g['verdict']}"


def _report_gaps(report, n: int):
    """{h: confidence_gap row} from an EvalReport, its dict, or an eval_report_*.json path; ({}, reason)
    when absent or when the report scored a different number of samples than this frame."""
    if report is None:
        return {}, None
    if isinstance(report, (str, Path)):
        if not Path(report).is_file():
            return {}, f"no eval report at {Path(report).name}"
        report = json.loads(Path(report).read_text(encoding="utf-8"))
    if hasattr(report, "model") and hasattr(report, "n"):
        d = {"n": report.n, "model": report.model}
    else:
        d = dict(report)
    if d.get("n") is not None and int(d["n"]) != int(n):
        return {}, f"the report given scored {int(d['n']):,} samples, this block has {int(n):,}"
    horizons = (d.get("model") or d).get("horizons", {})
    return {h: horizons[h]["confidence_gap"] for h in T.horizons_of(horizons)
            if "confidence_gap" in horizons.get(h, {})}, None


def _dec(v: float, digits: int) -> str:
    """A share in [0, 1] without its leading zero ('.504'), so ten decile edges fit under a narrow panel."""
    return f"{v:.{digits}f}".replace("0.", ".", 1) if 0 <= v < 1 else f"{v:.{digits}f}"


TICK_EDGE_FONT = 9      # the decile edge under each tick: ten of them share a ~236 px panel at 900 px (NT-020)


def _tick(values, fmt):
    """Decile number, and under it the decile's lower edge in a smaller font. The x title says what the second
    line is (a "&#8805;" before each edge made ten labels wider than their slots at 900 px)."""
    return [f"{k + 1}<br><span style='font-size:{TICK_EDGE_FONT}px'>{fmt(v)}</span>" for k, v in enumerate(values)]


def _legend(fig, legend_id: str, row: int, col: int, title: str, *, y_px: float, plot_h: float, lead: str = ""):
    """A legend drawn as a heading above the subplot titles of ``row``: the bold title, then ``lead``
    (plain text introducing the first keys), then the keys."""
    sp = fig.get_subplot(row, col)
    fig.update_layout({legend_id: dict(
        # the title on top of the keys: plotly wraps the keys to the width (a title on their left is not
        # counted when it wraps them, so the last keys were cut at notebook widths, NT-020)
        title=dict(text=f"<b>{title}</b>   {lead}", side="top", font=dict(color=T.INK_2, size=12)),
        orientation="h", x=sp.xaxis.domain[0], xanchor="left", y=sp.yaxis.domain[1] + y_px / plot_h,
        yanchor="bottom", font=dict(size=11, color=T.INK_2), bgcolor="rgba(0,0,0,0)", itemsizing="constant",
        itemwidth=30, traceorder="normal", tracegroupgap=0)})


KEY_GAP_PX = 40                 # a legend key's swatch (itemwidth 30) and the space after its text
HEAD_LINE, NOTE_LINE = 12 * 1.3, 11 * 1.3      # px per line of a heading's bold title and of its note


def _heading_keys(fig, legend_id: Optional[str]):
    """Names of the keys ``legend_id`` shows (one per legend group)."""
    if legend_id is None:
        return []
    seen, out = set(), []
    for t in fig.data:
        if t.type == "table" or (t.legend or "legend") != legend_id or t.showlegend is False or not t.name:
            continue
        g = t.legendgroup or t.name
        if g not in seen:
            seen.add(g)
            out.append(t.name)
    return out


def _heading_text(fig, legend_id: Optional[str], title: str, note: str, width_px: float, *, last: bool = False):
    """(title, note, vertical, height px) of a panel heading laid out within ``width_px``: title and note
    wrapped at spaces, the keys in one row when they fit the width, else one per row; in the ``last`` column
    plotly's own wrapping at the figure's edge keeps them in the column (NT-020: a heading wider than its
    column ran into the next column's heading at 900 px)."""
    from neural_trade.visualization.analytics_common import text_px, wrap_br

    t = wrap_br(title, 12 * 1.08, width_px)         # bold: about 8% wider than the regular estimate
    n = wrap_br(note, 11, width_px) if note else ""
    keys = _heading_keys(fig, legend_id)
    widths = [text_px(k, 11) + KEY_GAP_PX for k in keys]
    vertical = sum(widths) > width_px and not last
    rows, used = (1, 0.0) if keys else (0, 0.0)
    for w in widths:                    # plotly's horizontal wrapping: a key that does not fit starts a row
        if used and used + w > width_px:
            rows, used = rows + 1, 0.0
        used += w
    key_rows = len(keys) if vertical else rows
    h = HEAD_LINE * (t.count("<br>") + 1) + (NOTE_LINE * (n.count("<br>") + 1) if n else 0) + KEY_ROW_PX * key_rows
    return t, n, vertical, h


def _heading(fig, legend_id: Optional[str], row: int, col: int, title: str, *, plot_h: float, note: str = "",
             lift: float = 0.0, shown: Optional[str] = None, vertical: bool = False):
    """A panel heading at the panel's top-left: the bold title (plus a note), then that panel's legend keys
    on the line below (one per row when ``vertical``). Replaces the subplot title ``title`` (``shown``: the
    text drawn instead, e.g. wrapped). ``lift``: px above the panel's top, beyond the default 2-4 px."""
    sp = fig.get_subplot(row, col)
    x0, y0 = sp.xaxis.domain[0], sp.yaxis.domain[1]
    fig.layout.annotations = [a for a in (fig.layout.annotations or ()) if a.text != title]
    shown = title if shown is None else shown
    text = f"<b>{shown}</b>" + (f"<br><span style='font-size:11px;color:{T.MUTED}'>{note}</span>" if note else "")
    if legend_id is None:
        fig.add_annotation(x=x0, y=y0 + (4 + lift) / plot_h, xref="paper", yref="paper", xanchor="left",
                           yanchor="bottom", align="left", showarrow=False, text=text,
                           font=dict(size=12, color=T.INK_2))
        return
    fig.update_layout({legend_id: dict(
        title=dict(text=text, side="top", font=dict(color=T.INK_2, size=12)),
        orientation="v" if vertical else "h", x=x0, xanchor="left", y=y0 + (2 + lift) / plot_h,
        yanchor="bottom", font=dict(size=11, color=T.INK_2), bgcolor="rgba(0,0,0,0)", itemsizing="constant",
        itemwidth=30, traceorder="normal", tracegroupgap=0)})


def _key(fig, row, col, legend, name, **kw):
    """A legend-only key (no data) for a mark drawn in several panels, or for a colour inside one trace."""
    import plotly.graph_objects as go

    fig.add_trace(go.Scatter(x=[None], y=[None], name=name, legend=legend, hoverinfo="skip", **kw), row, col)


def _majority(b):
    return ("always up", b) if b >= 0.5 else ("always down", 1 - b)


def tick_ink(under) -> str:
    """The reference-tick ink for a tick drawn over the colours ``under`` (its bar, and the panel when the tick
    may sit at the bar's top): the ink of REF_TICK_INKS whose lowest contrast with them is highest."""
    from neural_trade.visualization.analytics_common import contrast_ratio

    return max(REF_TICK_INKS, key=lambda ink: min(contrast_ratio(ink, u) for u in under))


def _ref_ticks(fig, row, col, x, y, marker, *, name, legend, showlegend=True, hovertemplate):
    """Reference ticks drawn with per-tick inks (``_ticks_on_bars``); their legend key is a separate INK tick,
    so a key never takes the colour of the first tick (PAPER would vanish on the legend's background)."""
    import plotly.graph_objects as go

    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name=name, legend=legend, legendgroup=name,
                             showlegend=False, marker=marker, hovertemplate=hovertemplate), row, col)
    if showlegend:
        _key(fig, row, col, legend, name, mode="markers", legendgroup=name,
             marker=dict(TICK_ON_BAR, color=T.INK, line=dict(color=T.INK, width=2)))


TICK_EDGE_PX = 2.0              # a tick this close to a bar's top is drawn across the edge (its line is 2 px)


def _edge(fig, row: int, col: int, span: float, plot_h: float) -> float:
    """TICK_EDGE_PX in data units of the panel's y axis (``span`` = its range from 0)."""
    d = fig.get_subplot(row, col).yaxis.domain
    return TICK_EDGE_PX * span / max((d[1] - d[0]) * plot_h, 1.0)


def _under_tick(color, bar: float, tick: float, edge: float):
    """The colour a reference tick at ``tick`` must stand out against: its bar when the tick is on it (a tick
    across the bar's top, within ``edge``, counts as on it), else the panel."""
    if not (np.isfinite(bar) and np.isfinite(tick)) or tick > bar + edge:
        return {T.SURFACE}
    return {color}


def _ticks_on_bars(bar_colors, bar_vals, tick_vals, edge: float):
    """A marker dict for reference ticks at ``tick_vals`` over bars of ``bar_colors`` and heights ``bar_vals``:
    a tick on its bar (or across its top, within ``edge`` data units) takes the bar's contrasting ink; a tick
    above its bar, the panel's."""
    inks = []
    for col, bar, tv in zip(bar_colors, bar_vals, tick_vals):
        inks.append(tick_ink(sorted(_under_tick(col, bar, tv, edge))))
    return dict(TICK_ON_BAR, color=inks, line=dict(color=inks, width=2))


def _vote_lines():
    """(up, down): SignalFrame counts a horizon's vote when P(up) > up or P(up) < down.

    The module constants when ``strategy.signals`` defines them (VOTE_UP / VOTE_DOWN), else read off
    ``SignalFrame.build`` itself on an exact 0.001 grid of P(up) for h0 (h1 and h2 at 0.5 cast no vote),
    so the figure states the lines the strategies really apply. (None, None) if that fails.
    """
    from neural_trade.evaluation.frame import PredictionFrame
    from neural_trade.strategy import signals

    up, dn = getattr(signals, "VOTE_UP", None), getattr(signals, "VOTE_DOWN", None)
    if up is not None and dn is not None:
        return float(up), float(dn)
    try:
        g = np.arange(1001) / 1000.0                 # exact decimals: 550 / 1000 == 0.55
        n, half, zero = len(g), np.full(len(g), 0.5), np.zeros(len(g))
        fr = PredictionFrame(y=np.zeros((n, 3)), last_close=np.ones(n), delta={h: zero for h in H},
                             direction_prob={"h0": g, "h1": half, "h2": half},
                             variance_scaled={h: np.ones(n) for h in H}, pred_scale=1.0)
        cons = signals.SignalFrame.build(fr, 1.0).consensus
        if not ((cons > 0).any() and (cons < 0).any()):
            return None, None
        return float(g[cons < 1].max()), float(g[cons > -1].min())
    except Exception:                                # a changed SignalFrame must not break the figure
        return None, None


# ------------------------------------------------------------------ confidence
def _horizon_stats(frame, config, h, labels, plan, var_scale, gap_from_report):
    """Everything the confidence figure draws for one horizon."""
    from scipy.stats import spearmanr

    N = len(frame)
    lab, mask = labels[h]
    p = np.asarray(frame.prob(h, True), float)
    steps = S.horizon_steps(frame, h)
    up = (np.asarray(lab) > 0.5)
    pred = p > 0.5
    correct = (pred == up).astype(np.float32)
    conf = np.abs(p - 0.5)
    midx = np.flatnonzero(mask)
    n_m = len(midx)
    out: Dict[str, Any] = dict(h=h, n=n_m, N=N, steps=steps, ok=n_m >= 20)
    if not out["ok"]:
        return out
    b = float(up[midx].mean())
    out["b"], out["acc"] = b, float(correct[midx].mean())
    # -- deciles of |P(up) - 0.5| over the scored samples (the eval report's confidence)
    order = midx[np.argsort(conf[midx], kind="mergesort")]
    chunks = [c for c in np.array_split(order, 10) if len(c)]
    sub = np.zeros((len(chunks), N), bool)
    for r, c in enumerate(chunks):
        sub[r, c] = True
    acc, lo, hi, n = _subset_rates(correct, sub, plan, steps)
    q = np.array([pred[c].mean() for c in chunks])
    bu = np.array([up[c].mean() for c in chunks])
    out["dec"] = dict(acc=acc, lo=lo, hi=hi, n=n, q=q, b=bu, noskill=_noskill(q, bu),
                      expected=np.array([0.5 + conf[c].mean() for c in chunks]),
                      edge_lo=np.array([0.5 + conf[c].min() for c in chunks]),
                      edge_hi=np.array([0.5 + conf[c].max() for c in chunks]))
    # -- selective accuracy: the most decided k samples, on a log grid of k
    desc = order[::-1]
    ks = np.unique(np.geomspace(max(1, math.ceil(0.02 * n_m)), n_m, 200).astype(int))
    rank = np.full(N, np.iinfo(np.int64).max)
    rank[desc] = np.arange(n_m)
    top = rank[None, :] < ks[:, None]
    s_acc, s_lo, s_hi, _ = _subset_rates(correct, top, plan, steps)
    cq, cb = np.cumsum(pred[desc])[ks - 1] / ks, np.cumsum(up[desc])[ks - 1] / ks
    out["sel"] = dict(share=ks / n_m, k=ks, acc=s_acc, lo=s_lo, hi=s_hi, q=cq, b=cb, noskill=_noskill(cq, cb),
                      expected=np.cumsum(0.5 + conf[desc])[ks - 1] / ks)
    # -- the eval report's confidence gap (or the same function, split at this block's median)
    if gap_from_report is not None:
        out["gap"], out["gap_src"] = gap_from_report, "report"
    else:
        out["gap"] = _confidence_gap(correct[midx], conf[midx], float(np.median(conf[midx])))
        out["gap_src"] = "self"
    # -- the strategies' confidence exp(-var / var_scale), deciles over ALL bars (what a strategy sees)
    v = np.clip(np.asarray(frame.variance_scaled[h], float), 0, 1e4)
    sig = frame.sigma(h)
    cv = np.exp(-v / var_scale) if var_scale else -v          # ranking only when var_scale is unknown
    vorder = np.argsort(cv, kind="mergesort")                 # decile 1 = least confident = highest variance
    vchunks = [c for c in np.array_split(vorder, 10) if len(c)]
    vsub = np.zeros((len(vchunks), N), bool)
    for r, c in enumerate(vchunks):
        vsub[r, c[mask[c]]] = True
    vacc, vlo, vhi, vn = _subset_rates(correct, vsub, plan, steps)
    vq = np.array([pred[c[mask[c]]].mean() if mask[c].any() else np.nan for c in vchunks])
    vb = np.array([up[c[mask[c]]].mean() if mask[c].any() else np.nan for c in vchunks])
    out["var"] = dict(acc=vacc, lo=vlo, hi=vhi, n=vn, q=vq, b=vb, noskill=_noskill(vq, vb),
                      deadband=np.array([1 - mask[c].mean() for c in vchunks]),
                      conf_lo=np.array([cv[c].min() for c in vchunks]) if var_scale else None,
                      conf_mean=np.array([cv[c].mean() for c in vchunks]) if var_scale else None,
                      sig_lo=np.array([sig[c].min() for c in vchunks]),
                      sig_hi=np.array([sig[c].max() for c in vchunks]))
    out["var_gap"] = _confidence_gap(correct[midx], cv[midx], float(np.median(cv[midx])))
    rho = spearmanr(cv[midx], conf[midx]).correlation if np.ptp(cv[midx]) > 0 and np.ptp(conf[midx]) > 0 else np.nan
    out["rho"] = float(rho)
    # -- confusion matrix (float counts: the int64 MCC product overflows)
    t, pr = up[midx], pred[midx]
    tp, tn = float(np.sum(pr & t)), float(np.sum(~pr & ~t))
    fp, fn = float(np.sum(pr & ~t)), float(np.sum(~pr & t))
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    rec_up, rec_dn = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    out["cm"] = dict(counts=np.array([[tn, fp], [fn, tp]]), mcc=(tp * tn - fp * fn) / den if den > 0 else 0.0,
                     bal=(rec_up + rec_dn) / 2, rec_up=rec_up, rec_dn=rec_dn,
                     prec_up=tp / max(tp + fp, 1), prec_dn=tn / max(tn + fn, 1), pred_up=(tp + fp) / n_m)
    return out


@L.labelled
def confidence_analytics_figure(frame, config=None, *, height: Optional[int] = None,
                                var_scale: Optional[float] = None, report=None, n_boot: int = 1000,
                                seed: int = 0):
    """Is a more decided call a more accurate one? Four rows, one column per horizon.

    ``var_scale``: the strategies' confidence scale from the CALIBRATION block (the run bundle's
    ``meta['var_scale']`` or ``strategy.var_scale_from(cal_frame)``); without it row 3 ranks by
    predicted sigma (the same deciles) and labels them in dollars. ``report``: the run's
    EvalReport (or its dict / ``eval_report_test.json`` path) so the confidence gap in row 1 is
    the report's own (threshold from the calibration block); without it the same function is
    applied with a median split on this block. ``n_boot``: bootstrap resamples (0 = Wilson on
    N / steps effective samples).
    """
    import plotly.graph_objects as go

    labels = _labels(frame, config)
    N = len(frame)
    plan = _boot_plan(N, n_boot=n_boot, seed=seed)
    gaps, gap_note = _report_gaps(report, N)
    hs = T.horizons_of(frame)           # one column per horizon (NT-042)
    n_h = len(hs)
    st = {h: _horizon_stats(frame, config, h, labels, plan, var_scale, gaps.get(h)) for h in hs}
    hl = {h: T.horizon_label(h, config) for h in hs}
    deadband = float(getattr(config, "DIR_DEADBAND_BPS", 0.0) or 0.0) if config is not None else 0.0

    def _t(h, text):
        return f"{hl[h]}: {text}" if st[h]["ok"] else f"{hl[h]}: fewer than 20 scored samples<br> "

    def _vs(h):
        """'accuracy 51.6% vs always up 51.4%' (the test block's majority class)."""
        name, base = _majority(st[h]["b"])
        return f"accuracy {st[h]['acc']:.1%} vs {name} {base:.1%}"

    # two short lines per title: a column is ~300 px wide in an 1100 px notebook, ~240 px at 900 (NT-020)
    titles = [_t(h, _gap_text(st[h].get("gap")).replace(" [", "<br>[", 1)) for h in hs]
    titles += [_t(h, f"{st[h]['n']:,} scored<br>{_vs(h)}" if st[h]["ok"] else "") for h in hs]
    titles += [_t(h, f"{_gap_text(st[h].get('var_gap'))}<br>&#961; vs |P&#8722;0.5| {_rho_text(st[h].get('rho'))}")
               for h in hs]
    titles += [_t(h, _vs(h) if st[h]["ok"] else "") for h in hs]
    # rows 2-4: the short horizon name (row 1 carries the horizon length)
    titles = titles[:n_h] + [t.replace(hl[h] + ":", h + ":", 1) for t, h in zip(titles[n_h:], tuple(hs) * 3)]
    # px layout: the subtitle's lines and row 1's heading in the top margin; between rows the tick labels, the
    # x title, the next row's heading (its title above its keys) and the two-line panel titles
    height = int(height or 2100)
    held_note = short_block_note("confidence gap", N, sep="<br>")  # NT-446 rule 4: '' from 3,000 bars on; two lines
    margin = dict(t=232 + (36 if held_note else 0), b=70, l=64, r=24)
    plot_h = height - margin["t"] - margin["b"]
    fig = _grid(4, titles, row_heights=[0.27, 0.27, 0.27, 0.19], vspace=GAP_PX / plot_h, cols=n_h)
    for a in fig.layout.annotations:
        a.font = dict(size=13, color=T.INK_2)

    rng = {1: [], 2: []}            # y extents: rows 1 + 3 share one range, row 2 its own
    for j, h in enumerate(hs, start=1):
        s, c = st[h], T.HORIZON_COLORS[h]
        if not s["ok"]:
            continue
        base = _majority(s["b"])[1]
        for row, key in ((1, "dec"), (3, "var")):
            d = s[key]
            cats = [str(k + 1) for k in range(len(d["acc"]))]
            legend = "legend" if row == 1 else "legend3"
            if row == 1:
                ticks = _tick(d["edge_lo"], lambda v: _dec(v, 3))
                extra = [f"max(P, 1&#8722;P) {a:.3f}&#8211;{b_:.3f}" for a, b_ in zip(d["edge_lo"], d["edge_hi"])]
                ex = d["expected"]
            else:
                if d["conf_lo"] is not None:
                    ticks = _tick(d["conf_lo"], lambda v: _dec(v, 2))
                    extra = [f"confidence &#8805; {a:.3f} (mean {m:.3f}), &#963; {lo_:,.0f}&#8211;{hi_:,.0f} {L.quote()}"
                             for a, m, lo_, hi_ in zip(d["conf_lo"], d["conf_mean"], d["sig_lo"], d["sig_hi"])]
                else:
                    ticks = _tick(d["sig_lo"], lambda v: f"{v:,.0f}")       # the unit is in the x title
                    extra = [f"&#963; {lo_:,.0f}&#8211;{hi_:,.0f} {L.quote()}" for lo_, hi_ in zip(d["sig_lo"], d["sig_hi"])]
                extra = [f"{e}<br>{100 * db:.0f}% of these bars move inside the deadband (not scored)"
                         for e, db in zip(extra, d["deadband"])]
                ticks = [f"{t}<br><span style='color:{T.MUTED}'>{100 * db:.0f}%</span>"
                         for t, db in zip(ticks, d["deadband"])]
                ex = None
            cd = np.column_stack([d["n"], d["lo"], d["hi"], d["q"], d["b"], d["noskill"]])
            fig.add_trace(go.Scatter(
                x=cats, y=d["acc"], mode="markers", name=h, legend=legend, showlegend=False,
                marker=dict(color=c, size=9, symbol="circle", line=dict(color=T.PAPER, width=1)),
                error_y=dict(type="data", symmetric=False, array=d["hi"] - d["acc"], arrayminus=d["acc"] - d["lo"],
                             color=c, thickness=1.5, width=4),
                customdata=cd, text=extra,
                hovertemplate=f"{h} decile %{{x}}: %{{text}}<br>accuracy %{{y:.3f}} "
                              "[%{customdata[1]:.3f}, %{customdata[2]:.3f}] (n %{customdata[0]:,})<br>"
                              "called up %{customdata[3]:.0%} · moves up %{customdata[4]:.0%} · "
                              "no skill %{customdata[5]:.3f}<extra></extra>"), row, j)
            fig.add_trace(go.Scatter(x=cats, y=d["noskill"], mode="markers", name="no skill", legend=legend,
                                     showlegend=False, marker=TICK,
                                     hovertemplate="decile %{x}: random calls with this up/down mix score "
                                                   "%{y:.3f}<extra></extra>"), row, j)
            if ex is not None:
                fig.add_trace(go.Scatter(x=cats, y=ex, mode="markers", name="expected if calibrated", legend=legend,
                                         showlegend=False,
                                         marker=dict(symbol="diamond-open", size=9, color=T.INK,
                                                     line=dict(color=T.INK, width=1.5)),
                                         hovertemplate="decile %{x}: a calibrated P(up) would be right "
                                                       "%{y:.3f}<extra></extra>"), row, j)
            fig.add_hline(y=base, line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1), row=row, col=j)
            fig.update_xaxes(type="category", tickmode="array", tickvals=cats, ticktext=ticks, tickangle=0,
                             tickfont=dict(size=10), row=row, col=j)
            rng[1] += [np.nanmin(d["lo"]), np.nanmax(d["hi"]), np.nanmin(d["noskill"]), np.nanmax(d["noskill"]),
                       base]
            if ex is not None:
                rng[1] += [ex.min(), ex.max()]
        # -- selective accuracy: the horizon-coloured line (its own legend key) and band; no skill thin grey
        d = s["sel"]
        x = d["share"].astype(np.float32)
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[d["hi"], d["lo"][::-1]].astype(np.float32),
                                 fill="toself", fillcolor=T.rgba(c, 0.18), line=dict(width=0), name="95% CI",
                                 legend="legend2", legendgroup=f"sel-{h}", showlegend=False, hoverinfo="skip"), 2, j)
        fig.add_trace(go.Scatter(x=x, y=d["noskill"].astype(np.float32), mode="lines", name="no skill",
                                 legend="legend2", showlegend=False, line=dict(color=T.NEUTRAL, width=NOSKILL_W),
                                 customdata=np.column_stack([d["q"], d["b"]]).astype(np.float32),
                                 hovertemplate="top %{x:.1%}: random calls with the same mix score %{y:.3f}"
                                               "<br>(called up %{customdata[0]:.0%}, moves up "
                                               "%{customdata[1]:.0%})<extra></extra>"), 2, j)
        fig.add_trace(go.Scatter(x=x, y=d["acc"].astype(np.float32), mode="lines", name=h, legend="legend2",
                                 legendgroup=f"sel-{h}", showlegend=True, line=dict(color=c, width=2.5),
                                 customdata=np.column_stack([d["k"], d["lo"], d["hi"], d["expected"]]).astype(
                                     np.float32),
                                 hovertemplate="most decided %{x:.1%} (n %{customdata[0]:,.0f})<br>accuracy %{y:.3f} "
                                               "[%{customdata[1]:.3f}, %{customdata[2]:.3f}]<br>a calibrated P(up) "
                                               "would be right %{customdata[3]:.3f}<extra></extra>"), 2, j)
        fig.add_hline(y=base, line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1), row=2, col=j)
        fig.update_xaxes(type="log", range=[math.log10(0.02), 0], tickvals=[0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
                         tickformat=".0%", row=2, col=j)
        rng[2] += [np.nanmin(d["lo"]), np.nanmax(d["hi"]), np.nanmin(d["noskill"]), np.nanmax(d["noskill"]), base]
        # -- confusion matrix: rows = real class (down on top), colour = share of the real class
        m = s["cm"]
        cnt = m["counts"]
        rows_share = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
        tot = cnt / max(cnt.sum(), 1)
        ylab = ["real down", "real up"]
        xlab = [f"pred down · {1 - m['pred_up']:.0%} of calls<br>precision {m['prec_dn']:.1%}",
                f"pred up · {m['pred_up']:.0%} of calls<br>precision {m['prec_up']:.1%}"]
        text = [[f"{cnt[r, k]:,.0f}<br>{100 * rows_share[r, k]:.1f}% of {ylab[r]}" for k in range(2)]
                for r in range(2)]
        fig.add_trace(go.Heatmap(z=rows_share, x=xlab, y=ylab, zmin=0, zmax=1, showscale=False,
                                 colorscale=[[0, T.SURFACE], [1, c]], text=text, texttemplate="%{text}",
                                 textfont=dict(color=T.INK, size=12), customdata=tot,
                                 hovertemplate="%{y}, %{x}<br>%{text}<br>%{customdata:.1%} of all scored samples"
                                               "<extra></extra>"), 4, j)
        for k in range(2):     # outline the correct calls (the main diagonal)
            fig.add_shape(type="rect", x0=k - 0.5, x1=k + 0.5, y0=k - 0.5, y1=k + 0.5, row=4, col=j,
                          line=dict(color=T.INK, width=2), fillcolor="rgba(0,0,0,0)")
        fig.update_yaxes(autorange="reversed", showgrid=False, row=4, col=j)
        fig.update_xaxes(showgrid=False, tickfont=dict(size=10), title_standoff=6, row=4, col=j,
                         title_text=f"balanced accuracy {m['bal']:.1%} · MCC {m['mcc']:+.3f}")

    # shared y ranges (one scale per row, so the columns compare by eye)
    for row, key in ((1, 1), (3, 1), (2, 2)):
        v = np.asarray(rng[key], float)
        v = v[np.isfinite(v)]
        if len(v):
            pad = 0.1 * (v.max() - v.min() + 1e-3)
            fig.update_yaxes(range=[max(0.0, v.min() - pad), min(1.0, v.max() + pad)], row=row)
    for row in (1, 2, 3):
        fig.update_yaxes(tickformat=".0%", row=row)
    fig.update_yaxes(title_text="accuracy", title_standoff=4, row=1, col=1)
    fig.update_yaxes(title_text="accuracy of the kept", title_standoff=4, row=2, col=1)
    fig.update_yaxes(title_text="accuracy", title_standoff=4, row=3, col=1)
    fig.update_xaxes(title_text="decile of max(P, 1&#8722;P), 1 = closest to 0.5<br>"
                                f"<span style='color:{T.MUTED}'>under it: the decile's lower edge</span>",
                     title_standoff=4, row=1)
    fig.update_xaxes(title_text="share of scored samples kept (log),<br>most decided first", title_standoff=4, row=2)
    vs_txt = (f"decile of exp(&#8722;var / {var_scale:.3g}) over all bars<br>"
              f"<span style='color:{T.MUTED}'>under it: lower edge,<br>grey: share inside the deadband</span>"
              if var_scale else
              "decile of predicted &#963; over all bars,<br>highest first · "
              f"<span style='color:{T.MUTED}'>under it: lower &#963; edge ({L.quote()}),<br>grey: share inside "
              "the deadband</span>")
    fig.update_xaxes(title_text=vs_txt, title_standoff=4, row=3)

    # legends as row headings (keys drawn once, on the first panel of the row)
    ok = next((h for h in hs if st[h]["ok"]), None)
    if ok is not None:
        # the dashed line is the block's own majority rate, known only in hindsight; its values per horizon
        # are in the row-2 and row-4 panel titles ("vs always up 50.9%")
        maj_key = maj_name = MAJORITY_KEY
        acc_key = dict(mode="markers", marker=dict(color=T.INK_2, size=9),
                       error_y=dict(type="constant", value=0, color=T.INK_2))
        for row, legend in ((1, "legend"), (3, "legend3")):
            _key(fig, row, 1, legend, "accuracy &#177; 95% CI", **acc_key)
            if row == 1:
                _key(fig, row, 1, legend, "expected if calibrated",
                     mode="markers", marker=dict(symbol="diamond-open", size=9, color=T.INK,
                                                 line=dict(color=T.INK, width=1.5)))
            _key(fig, row, 1, legend, NOSKILL_KEY, mode="markers",
                 marker=TICK)
            _key(fig, row, 1, legend, maj_key, mode="lines", line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1))
        # row 2: the three horizon-coloured accuracy lines are their own keys (after the heading's lead text)
        _key(fig, 2, 1, "legend2", NOSKILL_KEY, mode="lines",
             line=dict(color=T.NEUTRAL, width=NOSKILL_W))
        _key(fig, 2, 1, "legend2", maj_name, mode="lines",           # its values are in the row's panel titles
             line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1))
    src = {"report": "row 1 gap = the eval report's: accuracy of the more decided half minus the less decided half, "
                     "split at the calibration-block median",
           "self": "row 1 gap: accuracy of the more decided half minus the less decided half, split at this block's "
                   "median (pass report= for the eval report's own)"}[st[ok]["gap_src"] if ok else "self"]
    if gap_note:
        src += f" ({gap_note})"
    heads = {1: "Accuracy by decile of |P(up) &#8722; 0.5|",
             2: "Selective accuracy",
             3: "Accuracy by decile of the strategies' confidence exp(&#8722;var / var_scale)"}
    leads = {2: "of the most decided x% (shaded: 95% CI):"}
    for row, legend in ((1, "legend"), (2, "legend2"), (3, "legend3")):
        _legend(fig, legend, row, 1, heads[row], y_px=10 + 2 * TITLE_PX, plot_h=plot_h, lead=leads.get(row, ""))
    sp4 = fig.get_subplot(4, 1)
    fig.add_annotation(x=sp4.xaxis.domain[0], y=sp4.yaxis.domain[1] + (9 + TITLE_PX) / plot_h, xref="paper",
                       yref="paper",
                       xanchor="left", yanchor="bottom", showarrow=False, align="left",
                       text="<b>Confusion matrix</b>   scored samples only · colour and % = share of the real class<br>"
                            f"<span style='color:{T.MUTED}'>the outlined diagonal is the recall · precision under "
                            "each column</span>",
                       font=dict(size=12, color=T.INK_2))
    neff = " / ".join(f"{st[h]['N'] // max(1, st[h]['steps']):,}" for h in hs)
    scored = " / ".join(f"{st[h]['n']:,}" for h in hs)
    served = "calibrated P(up)" if calibration_applied(frame) else "raw P(up) (no calibration applied)"
    sub = (f"{frame.split} block, N = {N:,} bars (n_eff = N / steps: {neff}) · {served}<br>"
           f"moves inside the {deadband:g} bps deadband are not scored (scored: {scored})<br>"
           + (CI_NOTE if plan is not None else "95% CI: Wilson on N / steps effective samples")
           + f" · 10 deciles x {n_h} horizons at 95%: {max(1, n_h // 2)}-{n_h - 1} outside a reference by chance is "
             "expected<br>"
           + src.replace(", split at", ",<br>split at", 1)
           + "; row 3 gap: the same for the strategies' confidence, split at this block's median"
           + (f"<br>{held_note}" if held_note else ""))
    T.note_on_empty(fig, "fewer than 20 samples outside the deadband")
    T.apply(fig, title="Direction confidence: is a more decided call a more accurate one?", subtitle=sub,
            height=height, legend_top=False)
    fig.update_layout(margin=margin)
    return fig


# ------------------------------------------------------------------ coherence
NA_BETA0 = "n/a (beta = 0: served delta is 0)"


def _served_betas(D, raw, delta_scale) -> Dict[str, float]:
    """{h: beta} for served = beta x raw: as given (``delta_scale`` / the frame's), else read off the frame
    when served is exactly a multiple of the raw head, else 0 where the served column is identically 0."""
    hs = T.horizons_of(delta_scale) if delta_scale else tuple(f"h{i}" for i in range(D.shape[1]))
    if delta_scale:
        return {h: float(delta_scale[h]) for h in hs if delta_scale.get(h) is not None}
    out = {}
    for i, h in enumerate(hs):
        d = D[:, i]
        if not np.any(d):
            out[h] = 0.0
        elif raw is not None and np.any(raw[:, i]):
            r = raw[:, i]
            b = float(d @ r / (r @ r))
            if np.max(np.abs(d - b * r)) <= 1e-5 * np.max(np.abs(d)):
                out[h] = b
    return out


@L.labelled
def coherence_analytics_figure(frame, config=None, *, height: Optional[int] = None,
                               raw_delta: Optional[Dict[str, np.ndarray]] = None, n_boot: int = 1000,
                               seed: int = 0, delta_scale: Optional[Dict[str, float]] = None):
    """How the horizons (three in the reference setup) agree with each other and with the price heads.

    ``raw_delta``: the price heads before the per-horizon delta shrinkage ({h: array} in dollars,
    e.g. ``result.predictions["delta"]``, or the raw PredictionFrame); default: what the frame carries
    (``frame.meta["delta_raw"]``), else served / beta when every beta > 0, the way ``evaluate`` resolves
    them. The served delta is beta x raw with a beta per horizon, which reorders |delta|, and beta = 0
    makes it identically 0. The sign check compares P(up) with the raw heads (the eval report's
    ``delta_dir_align``); without them it uses the served deltas, and a horizon whose served delta is 0
    reads n/a. ``delta_scale``: the per-horizon betas (default: the frame's ``meta["delta_scale"]``, else
    read off served / raw), printed in the notes. Every served-delta statistic is n/a where the served
    delta is 0, and a series with nothing measured leaves the legend. ``n_boot``: bootstrap resamples
    (0 = Wilson on N / steps).
    """
    import plotly.graph_objects as go

    from neural_trade.strategy.signals import SignalFrame

    labels = _labels(frame, config)
    N = len(frame)
    plan = _boot_plan(N, n_boot=n_boot, seed=seed)
    H = T.horizons_of(frame)            # the frame's horizons (NT-042); three in the reference setup
    n_h = len(H)
    pats = _patterns(n_h)
    P = np.column_stack([np.asarray(frame.prob(h, True), float) for h in H])
    U = P > 0.5
    votes = U.sum(1)
    q = U.mean(0)
    steps = max(S.horizon_steps(frame, h) for h in H)
    # 1. correlation
    corr = np.corrcoef(P.T) if np.all(P.std(0) > 0) else np.eye(n_h)
    band = S.corr_null_r(N, steps=steps)                     # r units, not Fisher z
    # 2. vote patterns
    code = sum((~U[:, k]).astype(int) << (n_h - 1 - k) for k in range(n_h))   # all up = 0 ... all down, the pats order
    share = np.bincount(code, minlength=2 ** n_h) / max(N, 1)
    indep = np.array([np.prod([q[k] if pat[k] == "U" else 1 - q[k] for k in range(n_h)]) for pat in pats])
    unanimous = share[0] + share[-1]
    # the price heads: served (beta x raw) and, when known, raw (resolved as evaluate() does)
    raw_d, delta_scale = resolve_raw_heads(frame, raw_delta, delta_scale)   # a raw PredictionFrame works too
    raw = None if raw_d is None else np.column_stack([raw_d[h] for h in H])
    D = np.column_stack([np.asarray(frame.delta[h], float) for h in H])
    zero = ~np.any(D, axis=0)                  # served delta identically 0 (beta = 0): its statistics are n/a
    betas = _served_betas(D, raw, delta_scale)
    zero_h = [h for h, z in zip(H, zero) if z]
    # 4. direction head vs price head: the sign of the raw head (a positive beta keeps it, beta = 0 does not),
    #    as evaluation.report.coherence_block and analytics_tables.alignment_table
    DU = (raw if raw is not None else D) > 0
    sign_na = np.zeros(n_h, bool) if raw is not None else zero
    align = np.where(sign_na, np.nan, (U == DU).mean(0))
    qd = DU.mean(0)
    align_indep = np.where(sign_na, np.nan, _noskill(q, qd))
    dcode = sum((~DU[:, k]).astype(int) << (n_h - 1 - k) for k in range(n_h))
    all3 = np.nan if sign_na.any() else float((U == DU).all(1).mean())
    all3_indep = np.nan if sign_na.any() else float(np.sum(share * (np.bincount(dcode, minlength=2 ** n_h)
                                                                     / max(N, 1))))
    # 5. |delta| ordering: every neighbouring pair, then the whole chain
    def order_rates(A):
        a = np.abs(np.asarray(A, float))[:, :n_h]
        le = [a[:, k] <= a[:, k + 1] for k in range(n_h - 1)]
        return np.array([x.mean() for x in le] + [np.logical_and.reduce(le).mean()])

    order_na = np.array([zero[k] | zero[k + 1] for k in range(n_h - 1)] + [zero.any()])   # 0 <= 0 holds trivially
    served_order = np.where(order_na, np.nan, order_rates(D))
    realised = order_rates(frame.y)
    # 6. the strategies' votes (SignalFrame's own rule)
    # D-051: the two flags follow the raw heads when this figure has them. Agreement does not.
    sf = SignalFrame.build(frame, 1.0, raw_delta=raw)
    agr = np.round(sf.agreement * n_h).astype(int)
    agr_levels = range(1, n_h + 1)
    agr_share = np.array([(agr == a).mean() for a in agr_levels])
    agr_up = np.array([((agr == a) & (sf.consensus > 0)).mean() for a in agr_levels])
    agr_dn = np.array([((agr == a) & (sf.consensus < 0)).mean() for a in agr_levels])
    gate = float(sf.direction_aligned.mean())
    mag_gate = float(sf.magnitude_coherent.mean())
    vote_up, vote_dn = _vote_lines()

    zero_txt = ", ".join(zero_h)
    beta_txt = " / ".join(f"{h} {betas[h]:.3g}" for h in H if h in betas)
    if zero.any():
        # beta = 0 on h0 or h2 alone leaves one comparison measured; on h1 (or on two) none is
        if zero.all():
            order_note = f"beta = 0 on {zero_txt}: served delta = 0, ordering n/a"
        else:
            order_note = (f"beta {beta_txt}" if len(betas) == n_h else f"beta = 0 on {zero_txt}") + ": served ordering n/a"
            if not order_na.all():
                order_note += f" where it involves {zero_txt}"
        if raw is None:
            order_note += " · pass raw_delta"
    elif raw is None:
        order_note = "served deltas are shrunk per horizon: pass raw_delta for the raw heads"
    elif len(betas) == n_h:
        order_note = f"served = beta x raw · beta {beta_txt}"
    else:
        order_note = "served = beta x raw, with a beta per horizon"
    if raw is not None:
        sign_note = "P(up) &gt; 0.5 vs raw price head &gt; 0 per bar (eval report)"
    elif zero.all():
        sign_note = f"beta = 0 on {zero_txt}: served delta = 0, sign n/a · pass raw_delta"
    elif zero.any():
        sign_note = f"P(up) &gt; 0.5 vs served delta &gt; 0 · n/a on {zero_txt} (beta = 0) · pass raw_delta"
    else:
        sign_note = "P(up) &gt; 0.5 vs served delta &gt; 0, per bar"
    heads = ["P(up) correlation between horizons",
             f"Vote pattern {' '.join(H)} (U = P(up) &gt; 0.5)",
             "Realised up-rate by number of horizons voting up",
             "Direction head and price head give the same sign",
             "Does |delta| grow with the horizon?",
             "Strategy vote agreement (SignalFrame.agreement)"]
    notes = [f"shade = |r| · |r| &lt; {band:.2f} is within chance (n_eff = N / {steps} = {N // steps:,})",
             f"light = unanimous {pats[0]} / {pats[-1]}: {unanimous:.1%} of bars · grey = split",
             "skill = the up-rate rising from left to right",
             sign_note,
             order_note,
             (f"a horizon votes only when P(up) &gt; {vote_up:g} or &lt; {vote_dn:g}" if vote_up is not None
              else "a horizon votes only beyond the strategies' P(up) lines")]
    margin = dict(t=192, b=64, l=64, r=24)          # t: set below from the subtitle and the headings
    n_cols = 3
    fig = _grid(2, heads, vspace=0.2)
    panel_px = float(PANEL_PX if height is None else max((height - 192 - 64 - X_BLOCK_PX - 53) / 2, 120))
    d1 = fig.get_subplot(1, 1).yaxis.domain
    plot_h = panel_px / (d1[1] - d1[0])     # provisional, for the ticks' px edges: the rows end up panel_px tall

    # (1, 1) correlation: shade by |r| on a neutral ramp, signed value in the cell, diagonal blank
    z = np.where(np.eye(n_h, dtype=bool), np.nan, np.abs(corr))
    text = [["" if r == k else f"{corr[r, k]:+.2f}" for k in range(n_h)] for r in range(n_h)]
    fig.add_trace(go.Heatmap(z=z, x=list(H), y=list(H), zmin=0, zmax=1, showscale=False,
                             colorscale=[[0, T.SURFACE], [1, T.MUTED]], text=text, texttemplate="%{text}",
                             textfont=dict(color=T.INK, size=13), hoverongaps=False,
                             hovertemplate="%{y} vs %{x}: r = %{text}<extra></extra>"), 1, 1)
    fig.update_yaxes(autorange="reversed", showgrid=False, row=1, col=1)
    fig.update_xaxes(showgrid=False, row=1, col=1)

    # (1, 2) the 2^N vote patterns vs what independent votes would give
    def _dissent(p):
        ups, downs = p.count("U"), p.count("D")
        if not downs or not ups:
            return "unanimous up" if not downs else "unanimous down"
        lone = "D" if downs == 1 else ("U" if ups == 1 else None)
        if lone is not None and (n_h > 2 or lone == "D"):
            return f"{H[p.index(lone)]} dissents"
        return f"{ups} up / {downs} down"

    diss = {p: _dissent(p) for p in pats}
    counts = np.bincount(code, minlength=2 ** n_h)
    fig.add_trace(go.Bar(x=list(pats), y=share, name="share of bars", legend="legend", showlegend=False,
                         marker=dict(color=[T.INK_2 if p in (pats[0], pats[-1]) else T.MUTED for p in pats]),
                         text=[f"{v:.0%}" for v in share], textposition="outside", textfont=dict(size=10),
                         customdata=np.column_stack([counts, indep]), hovertext=[diss[p] for p in pats],
                         hovertemplate="%{x} (%{hovertext}): %{y:.1%} of bars (n %{customdata[0]:,})<br>"
                                       "independent votes would give %{customdata[1]:.1%}<extra></extra>"), 1, 2)
    top = max(share.max(), indep.max()) * 1.2 + 0.01
    bar_cols = [T.INK_2 if p in (pats[0], pats[-1]) else T.MUTED for p in pats]
    _ref_ticks(fig, 1, 2, list(pats), indep, _ticks_on_bars(bar_cols, share, indep, _edge(fig, 1, 2, top, plot_h)),
               name="if the horizons voted independently", legend="legend",
               hovertemplate="%{x}: %{y:.1%} if independent<extra></extra>")
    fig.update_xaxes(type="category", row=1, col=2)
    fig.update_yaxes(tickformat=".0%", range=[0, top], title_text="share of bars", title_standoff=4, row=1, col=2)

    # (1, 3) realised up-rate by number of horizons voting up: skill = rising left to right
    base_all = []
    for i, h in enumerate(H):
        lab, mask = labels[h]
        up = (np.asarray(lab) > 0.5).astype(np.float32)
        sub = np.array([mask & (votes == v) for v in range(n_h + 1)])
        rate, lo, hi, n = _subset_rates(up, sub, plan, S.horizon_steps(frame, h))
        base_all.append(float(up[mask].mean()) if mask.any() else np.nan)
        xs = np.arange(n_h + 1) + (i - (n_h - 1) / 2) * 0.16
        fig.add_trace(go.Scatter(x=xs, y=rate, mode="markers", name=h, legend="legend2",
                                 marker=dict(color=T.HORIZON_COLORS[h], size=9, line=dict(color=T.PAPER, width=1)),
                                 error_y=dict(type="data", symmetric=False, array=hi - rate, arrayminus=rate - lo,
                                              color=T.HORIZON_COLORS[h], thickness=1.5, width=3),
                                 customdata=np.column_stack([np.arange(n_h + 1), n, lo, hi]),
                                 hovertemplate=f"{h}: %{{customdata[0]}} horizons vote up<br>realised up-rate "
                                               "%{y:.3f} [%{customdata[2]:.3f}, %{customdata[3]:.3f}] "
                                               "(n %{customdata[1]:,})<extra></extra>"), 1, 3)
    # no scored move on any horizon (every move inside the deadband): no up-rate, so no reference line
    if np.isfinite(base_all).any():
        base = float(np.nanmean(base_all))
        fig.add_trace(go.Scatter(x=[-0.4, n_h + 0.4], y=[base, base], mode="lines", name="test-block up-rate",
                                 legend="legend2", line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1),
                                 hovertemplate="up-rate of scored test moves: " +
                                               " · ".join(f"{h} {v:.1%}" if np.isfinite(v) else f"{h} n/a"
                                                          for h, v in zip(H, base_all)) +
                                               "<extra></extra>"), 1, 3)
    fig.update_xaxes(tickmode="array", tickvals=list(range(n_h + 1)),
                     ticktext=["0 (all down)"] + [str(k) for k in range(1, n_h)] + [f"{n_h} (all up)"],
                     range=[-0.5, n_h + 0.5], title_text="horizons with P(up) > 0.5", title_standoff=4, row=1, col=3)
    fig.update_yaxes(tickformat=".0%", title_text="realised up-rate", title_standoff=4, row=1, col=3)

    def _pct(v):
        return "" if not np.isfinite(v) else f"{v:.0%}"

    def _na_marks(row, col, xs):
        """'n/a' on the zero line where a served-delta statistic is undefined (beta = 0), never a measured 0%."""
        sp = fig.get_subplot(row, col)
        for x in xs:
            fig.add_annotation(x=x, y=0, xref=sp.xaxis.plotly_name.replace("axis", ""),
                               yref=sp.yaxis.plotly_name.replace("axis", ""), yanchor="bottom", yshift=2,
                               showarrow=False, text="n/a", font=dict(size=10, color=T.MUTED),
                               hovertext=NA_BETA0)

    # (2, 1) direction head vs price head sign agreement, against independent heads
    cats = list(H) + [f"all {n_h}"]
    vals = np.r_[align, all3]
    ind = np.r_[align_indep, all3_indep]
    head_name = "raw price head" if raw is not None else "served delta"
    sign_keys = bool(np.isfinite(vals).any())      # nothing measured (beta = 0, no raw heads): no keys to explain
    fig.add_trace(go.Bar(x=cats, y=vals, name="share of bars", legend="legend3", showlegend=False,
                         marker=dict(color=[T.HORIZON_COLORS[h] for h in H] + [T.INK_2]),
                         text=[_pct(v) for v in vals], textposition="outside", textfont=dict(size=10),
                         customdata=ind, hovertemplate=f"%{{x}}: P(up) > 0.5 and {head_name} > 0 give the "
                                                       "same sign on %{y:.1%} of bars<br>independent heads would "
                                                       "agree on %{customdata:.1%}<extra></extra>"), 2, 1)
    # no swatch for the bars: each bar has its horizon's colour (the last one grey), so one swatch would match
    # only one bar (NT-020); the x categories name them
    _ref_ticks(fig, 2, 1, cats, ind,
               _ticks_on_bars([T.HORIZON_COLORS[h] for h in H] + [T.INK_2], vals, ind, _edge(fig, 2, 1, 1.08, plot_h)),
               name="if independent", legend="legend3", showlegend=sign_keys,
               hovertemplate="%{x}: independent heads would agree on %{y:.1%}<extra></extra>")
    _na_marks(2, 1, [k for k, v in enumerate(vals) if not np.isfinite(v)])
    fig.update_xaxes(type="category", row=2, col=1)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.08], title_text="share of bars", title_standoff=4, row=2, col=1)

    # (2, 2) |delta| ordering on the raw heads (served deltas are shrunk per horizon; n/a where beta = 0)
    ocats = [f"|{a}| &#8804; |{b}|" for a, b in zip(H, H[1:])] + (["both"] if n_h == 3 else ["all"])
    series = [("raw price heads", order_rates(raw), T.INK_2)] if raw is not None else []
    series.append(("served deltas (shrunk)" if raw is not None else "deltas as given", served_order, T.MUTED))
    width = 0.8 / len(series)                  # explicit geometry: the 'n/a' marks sit on the served slots
    for i, (name, vals_, color) in enumerate(series):
        fig.add_trace(go.Bar(x=ocats, y=vals_, name=name, legend="legend4", marker=dict(color=color),
                             showlegend=bool(np.isfinite(vals_).any()),     # no swatch for bars never drawn
                             width=width, offset=-0.4 + i * width,
                             text=[_pct(v) for v in vals_], textposition="outside", textfont=dict(size=10),
                             hovertemplate=f"{name}<br>%{{x}} on %{{y:.1%}} of bars<extra></extra>"), 2, 2)
    _na_marks(2, 2, [k + 0.4 - width / 2 for k in np.flatnonzero(order_na)])
    # the tick spans the category's bars: its ink contrasts with each bar it crosses, and with the panel
    # where it is drawn over a bar's top or above the bars
    edge, inks = _edge(fig, 2, 2, 1.08, plot_h), []
    for k, rv in enumerate(realised):
        under = set().union(*(_under_tick(color, vals_[k], rv, edge) for _, vals_, color in series))
        inks.append(tick_ink(sorted(under)))
    _ref_ticks(fig, 2, 2, ocats, realised, dict(TICK_ON_BAR, color=inks, line=dict(color=inks, width=2)),
               name="realised |y|", legend="legend4",
               hovertemplate="realised moves: %{x} on %{y:.1%} of bars"
                             f"<br>(unordered magnitudes: {' / '.join(['50%'] * (n_h - 1) + [f'{100 / math.factorial(n_h):.0f}%'])})"
                             "<extra></extra>")
    fig.update_xaxes(type="category", row=2, col=2)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.08], title_text="share of bars", title_standoff=4, row=2, col=2)
    fig.update_layout(barmode="group")

    # (2, 3) the strategies' votes: SignalFrame.agreement (a horizon votes only beyond its thresholds)
    acats = [f"1 of {n_h} or none"] + [f"{a} of {n_h}" for a in range(2, n_h + 1)]
    fig.add_trace(go.Bar(x=acats, y=agr_share, name="share of bars", legend="legend5", marker=dict(color=T.MUTED),
                         text=[f"{v:.1%}" for v in agr_share], textposition="outside", textfont=dict(size=10),
                         customdata=np.column_stack([agr_up, agr_dn]),
                         hovertemplate="agreement %{x}: %{y:.1%} of bars<br>consensus up %{customdata[0]:.1%}, "
                                       "down %{customdata[1]:.1%}<extra></extra>"), 2, 3)
    fig.update_xaxes(type="category", title_text="largest group of horizons<br>voting the same side", title_standoff=4,
                     row=2, col=3)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.08], title_text="share of bars", title_standoff=4, row=2, col=3)

    # headings: each wrapped to its column (the last one may use the right margin), then the rows placed so the
    # tallest heading of each row fits above it: the top margin holds the subtitle and row 1's headings, the
    # gap row 1's ticks and x title and row 2's headings (NT-020)
    plot_w = DESIGN_PX - margin["l"] - margin["r"]
    slots = ((None, (1, 1)), ("legend", (1, 2)), ("legend2", (1, 3)), ("legend3", (2, 1)), ("legend4", (2, 2)),
             ("legend5", (2, 3)))
    laid = []
    for k, (legend, (r, c_)) in enumerate(slots):
        if legend == "legend3" and not sign_keys:
            legend = None           # a legend with no visible key is not drawn, title included: an annotation
        d = fig.get_subplot(r, c_).xaxis.domain
        nxt = min((fig.get_subplot(r, c2).xaxis.domain[0] for c2 in range(c_ + 1, n_cols + 1)), default=None)
        width = ((nxt if nxt is not None else 1.0) - d[0]) * plot_w - (12 if nxt is not None else 4 - margin["r"])
        laid.append((legend, r, c_, *_heading_text(fig, legend, heads[k], notes[k], width, last=nxt is None)))
    row_head = {r: max(x[-1] for x in laid if x[1] == r) for r in (1, 2)}
    margin["t"] = int(math.ceil(SUBTITLE_PX + row_head[1] + 4))
    gap = X_BLOCK_PX + row_head[2] + 4
    height = int(math.ceil(margin["t"] + margin["b"] + 2 * panel_px + gap))
    plot_h = height - margin["t"] - margin["b"]
    for r, (lo, hi) in ((1, (panel_px + gap, plot_h)), (2, (0, panel_px))):
        for c_ in range(1, n_cols + 1):
            fig.update_yaxes(domain=[lo / plot_h, hi / plot_h], row=r, col=c_)
    for k, (legend, r, c_, title_w, note_w, vertical, h_px) in enumerate(laid):
        lift = row_head[r] - h_px + (2 if legend is None else 0)        # top-aligned across the row
        _heading(fig, legend, r, c_, heads[k], plot_h=plot_h, note=note_w, lift=lift, shown=title_w,
                 vertical=vertical)
    chain = " &#8804; ".join(f"|{h}|" for h in H)
    if np.isfinite(all3):
        heads_line = (f"P(up) and the {head_name} give the same sign on all {n_h} horizons: {all3:.1%} "
                      f"({all3_indep:.1%} if independent)")
    else:
        heads_line = f"P(up) and the served delta give the same sign on all {n_h} horizons: {NA_BETA0}"
    if raw is not None:
        heads_line += f" · {chain} on the raw price heads: {order_rates(raw)[-1]:.1%}"
    if raw is not None:
        # The flags are the raw heads. A served delta of 0 does not decide them (D-051).
        gate_line = (f"raw heads: SignalFrame.direction_aligned {gate:.1%} · "
                     f"SignalFrame.magnitude_coherent ({chain}) {mag_gate:.1%}")
        if zero.any():
            gate_line += f" · a served delta of 0 on {zero_txt} does not decide these flags"
    elif zero.any():
        # No raw heads: the served delta is 0, so the flags are the tie / P(up) rule, not an alignment.
        live = ", ".join(h for h, z in zip(H, zero) if not z)
        passes = (f"P(up) &#8804; 0.5 on all {n_h}: the {pats[-1]} share" if not live
                  else f"P(up) &#8804; 0.5 on {zero_txt} and sign match on {live}")
        gate_line = (f"SignalFrame direction_aligned, magnitude_coherent: n/a (beta = 0 on {zero_txt}: served delta is "
                     f"0) · direction_aligned then passes {gate:.1%} of bars ({passes})")
    else:
        gate_line = (f"served deltas{f' (beta {beta_txt})' if betas else ''}: SignalFrame.direction_aligned "
                     f"{gate:.1%} · SignalFrame.magnitude_coherent ({chain}) {mag_gate:.1%}")
    served = "calibrated P(up)" if calibration_applied(frame) else "raw P(up) (no calibration applied)"
    subtitle = (f"{frame.split} block, N = {N:,} bars · {served} · a horizon votes up when P(up) &gt; 0.5 "
                f"(the eval report's unanimity)<br>{heads_line}<br>{gate_line}<br>"
                + (CI_NOTE if plan is not None else "95% CI: Wilson on N / steps effective samples")
                + "<br>ticks: what independent votes or heads would give; in the |delta| panel, "
                  "how often the realised moves |y| are so ordered")
    T.apply(fig, title="Cross-horizon coherence", height=height, subtitle=subtitle, legend_top=False)
    fig.update_layout(margin=margin)
    return fig
