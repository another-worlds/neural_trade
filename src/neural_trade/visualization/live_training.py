"""The live training panel's views: spot an anomaly in the first minutes of a run (NT-328, D-074).

Each function takes a :class:`neural_trade.telemetry.run_view.RunView` (a running or a finished run directory) and
returns a plotly figure, or HTML for the compact strips. They draw what the run logs and nothing else: a view whose
signal the run does not log says so in the panel, with the reason ("not logged: ..."), never as an empty frame.

* :func:`loss_figure` - the total loss every ``every_steps`` batches, training and validation, and each loss term
  per horizon (training dotted, validation solid);
* :func:`gradient_figure` - gradient norms and the clip level, the share of steps clipped against the monitor's
  oscillation threshold, the learning rates, the gradient shares per term (when ``PROBE_GRADIENTS`` is on) beside
  the terms' value shares, and the loss weights against the calibration clamp;
* :func:`saturation_figure` - Bi-GRU saturation, the share of up calls, the variance head at its floor, the spread
  of P(up), sigma against the target's spread, non-finite gradient steps;
* :func:`distribution_figure` - the distributions of P(up) and of sigma per horizon on the fixed validation probe
  batch, first epoch against the latest, and their quantiles epoch by epoch;
* :func:`baseline_figure` - validation direction metrics against the simple baselines (the base-rate predictor,
  the 0.5 constant) with the noise bands of D-012;
* :func:`alarm_figure` / :func:`alarm_strip_html` - every detector of the monitor on a step axis with each
  alarm's likely cause and what to check; :func:`status_html` - the run's state in one line.

Horizon colours are the theme's (h0 blue, h1 orange, h2 green); dotted lines are training, solid are validation.
"""
from __future__ import annotations

import html
import math
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neural_trade.visualization import stats as S
from neural_trade.visualization import theme as T

LN2 = math.log(2.0)
_MIN_N_EFF = 10
_SEV_COLOR = {"hard": T.CRITICAL, "soft": T.WARNING, "skipped": T.MUTED}
#: for anything that is not a horizon (terms, groups, weights): never the horizon colours (D-014)
_PAL = T.OTHER_SERIES
_MAIN, _IND = _PAL[0], _PAL[3]
#: Every loss term has ONE colour in every figure and every run (never by magnitude or position). Terms are in three
#: groups of at most 7 so a panel never needs more colours than the theme has; the groups are never mixed in one panel.
_CORE_TERMS = ("point", "dir", "nll", "crps", "soft_ece", "trend", "coherence")
_PHYSICS_TERMS = ("t_perp", "casimir", "hd", "ife", "vac", "vac_overflow")
_REG_TERMS = ("vol", "reg", "inter_reg")
TERM_COLOR = {t: _PAL[i] for grp in (_CORE_TERMS, _PHYSICS_TERMS, _REG_TERMS) for i, t in enumerate(grp)}
#: the metrics.jsonl column of each physics / regulariser term (validation)
_PHYSICS_COLS = {"t_perp": "val_t_perp_loss", "casimir": "val_casimir_loss", "hd": "val_hd_loss", "ife": "val_ife_loss",
                 "vac": "val_vac_loss", "vac_overflow": "val_vac_overflow_loss"}
_REG_COLS = {"vol": "val_vol_loss", "reg": "val_reg_loss", "inter_reg": "val_inter_reg"}
#: The summed "other terms" bar of the stacked share panels: a dark warm grey, CIE76 dE >= 21 from every core term's
#: colour (the nearest, coherence #8a8984, 21.4; the theme's NEUTRAL #9a9890 was 6.0 from it, NT-342) and 30 from the
#: paper. It is also hatched, so it reads as an aggregate and not as one more term.
OTHER_TERMS_COLOR = "#55544f"
#: A reference line's label box, for choosing the side where no line crosses it (NT-342): the share of the panel's
#: width the label takes (about 30 characters at 10 px in a 300 px panel), and its height in units of a 0-1 axis.
_LABEL_FRAC, _LABEL_H = 0.6, 0.07


# ----------------------------------------------------------------------------- helpers
def _arr(rows: Sequence[Dict[str, Any]], key: str) -> Optional[np.ndarray]:
    """One column of the epoch rows (NaN where absent); None when the run never logged it."""
    vals = []
    for r in rows:
        try:
            v = float(r.get(key))
        except (TypeError, ValueError):
            v = float("nan")
        vals.append(v)
    a = np.asarray(vals, dtype=float)
    return a if np.isfinite(a).any() else None


def _epochs(rows) -> np.ndarray:
    return np.asarray([int(r.get("epoch", i)) + 1 for i, r in enumerate(rows)], dtype=float)


def _epoch_end_steps(view) -> Optional[np.ndarray]:
    """The optimizer step at each epoch's end (cumulative ``n_steps``), None when the rows lack it."""
    n = _arr(view.rows, "n_steps")
    if n is None or np.isnan(n).any():
        return None
    return np.cumsum(n)


def _threshold(view, name: str) -> Optional[float]:
    try:
        return float(view.thresholds[name]["threshold"])
    except (KeyError, TypeError, ValueError):
        return None


def _thr_spec(view, name: str):
    """(threshold, severity, op) of a detector from the run's thresholds file; None when the file lacks it."""
    try:
        spec = view.thresholds[name]
        return float(spec["threshold"]), str(spec.get("severity", "soft")), str(spec.get("op", "gt"))
    except (KeyError, TypeError, ValueError):
        return None


def _thr_text(view, name: str, label: Optional[str] = None) -> Optional[str]:
    """'<detector>: soft alarm above 0.9' or '<detector>: stops the run below 0.01', worded by the detector's severity
    in the thresholds file (never typed by hand, D-074)."""
    sp = _thr_spec(view, name)
    if sp is None:
        return None
    thr, sev, op = sp
    what = "stops the run" if sev == "hard" else "soft alarm"
    return f"{label or name}: {what} {'above' if op == 'gt' else 'below'} {thr:g}"


def _epoch_axes(fig, n_epochs: int, *, rows=None) -> None:
    """Whole-epoch ticks (no 1.5, 2.5 on a short run)."""
    kw = dict(tickformat="d", dtick=1 if n_epochs <= 12 else None)
    if rows is None:
        fig.update_xaxes(**kw)
    else:
        for r in rows:
            fig.update_xaxes(row=r, **kw)


def _note(fig, row: int, col: int, text: str) -> None:
    """Put the reason a panel is empty in the panel (a hidden trace keeps the axes alive)."""
    import plotly.graph_objects as go

    fig.add_trace(go.Scatter(x=[None], y=[None], showlegend=False, hoverinfo="skip"), row=row, col=col)
    sp = fig.get_subplot(row, col)
    xd, yd = sp.xaxis.domain, sp.yaxis.domain
    fig.add_annotation(x=(xd[0] + xd[1]) / 2, y=(yd[0] + yd[1]) / 2, xref="paper", yref="paper",
                       text="<br>".join(textwrap.wrap(f"not logged: {text}", 44)), showarrow=False,
                       font=dict(color=T.MUTED, size=12), xanchor="center", yanchor="middle")
    fig.update_xaxes(visible=False, row=row, col=col)
    fig.update_yaxes(visible=False, row=row, col=col)


def _add(fig, row, col, x, y, *, name, color, dash=T.VAL_DASH, width=2, group=None, show=True, marker=False,
         hover=None, mode=None, legend="legend", grouptitle=None):
    import plotly.graph_objects as go

    fig.add_trace(go.Scatter(
        x=x, y=y, mode=mode or ("lines+markers" if marker else "lines"), name=name, legendgroup=group or name,
        legend=legend, showlegend=show, line=dict(color=color, dash=dash, width=width), marker=dict(size=5, color=color),
        **({"legendgrouptitle_text": grouptitle} if grouptitle else {}),
        connectgaps=False, hovertemplate=hover or f"{name}: %{{y:.4g}}<extra></extra>"), row=row, col=col)


def _label_place(lines, y: float, *, frac: float = _LABEL_FRAC, h: float = _LABEL_H) -> Tuple[str, str]:
    """``(xanchor, yanchor)`` of a reference line's label at ``y`` on a linear axis so the panel's ``lines`` (a list of
    ``(x, y)`` arrays) cross its box least: right above the line first, then left above, right below, left below. The
    box spans ``frac`` of the x range on its side and ``h`` above (or below) the line."""
    cands = (("right", "bottom"), ("left", "bottom"), ("right", "top"), ("left", "top"))
    xs = [np.asarray(x, float) for x, _ in lines]
    finite = [x[np.isfinite(x)] for x in xs]
    if not lines or not any(len(x) for x in finite):
        return cands[0]
    lo, hi = min(float(x.min()) for x in finite if len(x)), max(float(x.max()) for x in finite if len(x))
    span = hi - lo or 1.0
    best, best_hits = cands[0], None
    for xa, ya in cands:
        hits = 0
        for x, yv in lines:
            x, yv = np.asarray(x, float), np.asarray(yv, float)
            ok = np.isfinite(x) & np.isfinite(yv)
            if ok.sum() == 0:
                continue
            fx = np.linspace(x[ok].min(), x[ok].max(), 400) if ok.sum() > 1 else x[ok]
            fy = np.interp(fx, x[ok], yv[ok])
            u = (fx - lo) / span
            inx = (u >= 1 - frac) if xa == "right" else (u <= frac)
            iny = ((fy >= y) & (fy <= y + h)) if ya == "bottom" else ((fy <= y) & (fy >= y - h))
            hits += int(np.sum(inx & iny))
        if best_hits is None or hits < best_hits:
            best, best_hits = (xa, ya), hits
    return best


def _ref_line(fig, row, col, y, text, *, color=T.NEUTRAL, dash="dash", log=False, place=("right", "bottom"),
              backdrop=False):
    """A horizontal reference line with its label inside the panel. The label is placed by hand because an
    annotation on a log axis is positioned in log10 units: ``add_hline(annotation_text=...)`` would stretch the axis.
    ``place`` is the label's ``(xanchor, yanchor)``: at the right or left end, above or below the line; ``backdrop``
    puts a translucent panel-coloured box behind the label, for a panel whose lines cannot all keep clear of it."""
    fig.add_hline(y=y, line=dict(color=color, dash=dash, width=1), row=row, col=col)
    if not text:
        return
    sp = fig.get_subplot(row, col)
    xid, yid = sp.xaxis.plotly_name.replace("xaxis", "x"), sp.yaxis.plotly_name.replace("yaxis", "y")
    xa, ya = place
    fig.add_annotation(x=1 if xa == "right" else 0, y=math.log10(y) if log and y > 0 else y, xref=f"{xid} domain",
                       yref=yid, text=text, showarrow=False, xanchor=xa, yanchor=ya, font=dict(size=10, color=T.MUTED),
                       **({"bgcolor": T.rgba(T.SURFACE, 0.8)} if backdrop else {}))


def _legend_key(fig, row, col, entries):
    """Two grey keys that say what the dashes mean (solid validation, dotted training)."""
    import plotly.graph_objects as go

    for name, dash in entries:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name, legendgroup="key-" + name,
                                 line=dict(color=T.NEUTRAL, dash=dash, width=2)), row=row, col=col)


def _horizon_color(h: str) -> str:
    return T.horizon_color(h)


def _hlabel(view, h: str) -> str:
    return T.horizon_label(h, view.display_config)


def _title(fig, view, title: str, subtitle: str, height: int) -> None:
    T.apply(fig, title=title, subtitle=subtitle, height=height, legend_top=False)
    fig.update_layout(hovermode="x unified", margin=dict(t=90, b=50, l=60, r=30),
                      legend=dict(orientation="v", x=1.01, xanchor="left", y=1, yanchor="top"))


def _empty_figure(view, title: str, reason: str, height: int = 260):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=1)
    fig.add_trace(go.Scatter(x=[None], y=[None], showlegend=False, hoverinfo="skip"))
    fig.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(color=T.MUTED, size=13),
                       text="<br>".join(textwrap.wrap(f"not logged: {reason}", 90)))
    T.apply(fig, title=title, height=height)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


# ----------------------------------------------------------------------------- 1. losses
_HORIZON_TERMS = (("point_h{i}", "point (Huber)", "linear"), ("dir_loss_h{i}", "direction BCE (dashed: ln 2)", "linear"),
                  ("nll_h{i}", "Gaussian NLL", "linear"), ("crps_h{i}", "CRPS", "linear"),
                  ("soft_ece_h{i}", "soft ECE", "linear"))


def loss_figure(view, *, height: int = 1180):
    """The total loss in training steps (the monitor's window losses, the epoch means and the validation loss) and every
    loss term per horizon, validation solid and training dotted; the physics terms and the regularisers each in their own
    panel, every term in its own fixed colour."""
    from plotly.subplots import make_subplots

    rows, why = view.rows, view.not_logged()["losses"]
    if why:
        return _empty_figure(view, "Losses", why)

    def live_terms(cols):
        used = [(t, c) for t, c in cols.items() if _arr(rows, c) is not None and np.nanmax(np.abs(_arr(rows, c))) > 0]
        zero = [t for t in cols if t not in dict(used)]
        return used, zero

    phys, phys_zero = live_terms(_PHYSICS_COLS)
    regs, regs_zero = live_terms(_REG_COLS)

    def title(base, zero):
        return base + (f"; exactly 0 or absent: {', '.join(zero)}" if zero else "")

    titles = (["Total loss against training steps"] + [t for _, t, _ in _HORIZON_TERMS]
              + [title("regularisers (validation, log)", regs_zero), title("physics terms (validation, log)", phys_zero)])
    fig = make_subplots(rows=4, cols=3, subplot_titles=titles, vertical_spacing=0.085, horizontal_spacing=0.07,
                        specs=[[{"colspan": 3}, None, None], [{}, {}, {}], [{}, {}, {}], [{"colspan": 3}, None, None]])
    # -- total loss
    st = view.steps
    ends = _epoch_end_steps(view)
    ep = _epochs(rows)
    xs_end = ends if ends is not None else ep
    if st:
        _add(fig, 1, 1, [s_["step"] for s_ in st], [s_.get("loss") for s_ in st], name="window loss (train, every N batches)",
             color=T.MUTED, dash=T.TRAIN_DASH, width=1.5, group="total", grouptitle="total loss", hover="step %{x}: %{y:.4g}<extra>train window</extra>")
    loss, val = _arr(rows, "loss"), _arr(rows, "val_loss")
    if loss is not None:
        _add(fig, 1, 1, xs_end, loss, name="train loss (epoch mean)", color=T.INK_2, dash=T.TRAIN_DASH, marker=True, group="total",
             grouptitle="total loss")
    if val is not None:
        _add(fig, 1, 1, xs_end, val, name="validation loss", color=T.INK, marker=True, width=2.5, group="total",
             grouptitle="total loss")
    if not (st or loss is not None or val is not None):
        _note(fig, 1, 1, "no step losses and no epoch loss yet")
    fig.update_xaxes(title_text="optimizer step" if (st or ends is not None) else "epoch", row=1, col=1)
    # -- terms per horizon
    first = T.legend_once()
    for n, (key, _title_text, _) in enumerate(_HORIZON_TERMS):
        r, c = n // 3 + 2, n % 3 + 1
        drawn = False
        for h in view.horizons:
            i = int(h[1:])
            v, t = _arr(rows, "val_" + key.format(i=i)), _arr(rows, key.format(i=i))
            if v is not None:
                _add(fig, r, c, ep, v, name=_hlabel(view, h), color=_horizon_color(h), group=h, show=first(h),
                     marker=True)
                drawn = True
            if t is not None:
                _add(fig, r, c, ep, t, name=f"{h} train", color=_horizon_color(h), dash=T.TRAIN_DASH, group=h,
                     show=False, width=1.5)
                drawn = True
        if key.startswith("dir_loss"):
            fig.add_hline(y=LN2, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=r, col=c)
        if not drawn:
            _note(fig, r, c, f"no {key.format(i='N')} in metrics.jsonl")
        fig.update_xaxes(title_text="epoch" if r == 3 else None, row=r, col=c)
    # -- regularisers and physics terms: one panel each, every term in its own fixed colour
    for (r, c), terms, what, gt in (((3, 3), regs, "regulariser", "regularisers"), ((4, 1), phys, "physics", "physics terms")):
        if terms:
            for t, col in terms:
                _add(fig, r, c, ep, T.positive(_arr(rows, col)), name=t, color=TERM_COLOR[t], marker=True, group=gt,
                     grouptitle=gt)
            fig.update_yaxes(type="log", row=r, col=c)
        else:
            _note(fig, r, c, f"every {what} term is 0 or absent in this run")
    fig.update_xaxes(title_text="epoch", row=4, col=1)
    _legend_key(fig, 1, 1, [("validation (solid)", T.VAL_DASH), ("training (dotted)", T.TRAIN_DASH)])
    sub = ("a loss that jumps, stops falling from the first epoch, or leaves its validation twin far behind is the "
           "first sign of a bad run; direction BCE above ln 2 (dashed) is worse than a constant 0.5")
    _title(fig, view, "Losses per term", sub, height)
    fig.update_layout(legend=dict(groupclick="toggleitem"))
    _epoch_axes(fig, len(rows))
    fig.update_xaxes(tickformat=None, dtick=None, row=1, col=1)
    return fig


# ----------------------------------------------------------------------------- 2. gradients
def _term_shares(row: Dict[str, Any], prefix: str, group: Optional[str] = None) -> Dict[str, float]:
    out = {}
    for k, v in row.items():
        if not str(k).startswith(prefix):
            continue
        name = str(k)[len(prefix):]
        if group is not None:
            if not name.endswith("_" + group):
                continue
            name = name[: -len(group) - 1]
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out[name] = abs(f)
    return out


def _stack(fig, row, col, ep, rows, prefix, group, label, shown):
    """Stacked bars of each core term's share in its fixed colour; every other term (physics, regularisers, ...) is summed
    into one hatched dark-grey 'other terms' bar (:data:`OTHER_TERMS_COLOR`)."""
    import plotly.graph_objects as go

    names = sorted({n for r in rows for n in _term_shares(r, prefix, group)})
    series = {n: np.asarray([_term_shares(r, prefix, group).get(n, np.nan) for r in rows], float) for n in names}
    if not series:
        return False
    tot = np.nansum(np.vstack(list(series.values())), axis=0)
    share = {n: np.divide(y, tot, out=np.full_like(y, np.nan), where=(tot > 0)) for n, y in series.items()}
    keep = [t for t in _CORE_TERMS if t in share]
    rest = [n for n in names if n not in keep]
    parts = [(n, share[n], TERM_COLOR[n]) for n in keep]
    if rest:
        parts.append(("other terms", np.nansum(np.vstack([share[n] for n in rest]), axis=0), OTHER_TERMS_COLOR))
    for n, y, c in parts:
        what = f"other terms ({len(rest)}: {', '.join(rest)})" if n == "other terms" else n
        pattern = dict(shape="/", fgcolor=T.MUTED, size=6, solidity=0.25) if n == "other terms" else None
        fig.add_trace(go.Bar(x=ep, y=y, name=n, marker=dict(color=c, pattern=pattern), legend="legend2",
                             legendgroup="bar-" + n, showlegend=n not in shown,
                             hovertemplate=f"{what}: %{{y:.1%}}<extra></extra>"), row=row, col=col)
        shown.add(n)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title_text=label, row=row, col=col)
    return True


def gradient_figure(view, *, height: int = 1000):
    """Gradient norms against the clip level, the clipped share against the monitor's oscillation threshold, the
    learning rates, the gradient shares per term and the terms' value shares, and the loss weights."""
    from plotly.subplots import make_subplots

    rows, why = view.rows, view.not_logged()["gradients"]
    if why or not rows:
        return _empty_figure(view, "Gradients, learning rate and clipping", why or "no epoch finished yet")
    ep = _epochs(rows)
    fig = make_subplots(rows=2, cols=3, vertical_spacing=0.17, horizontal_spacing=0.08, subplot_titles=(
        "gradient norm (log) and the clip level", "share of steps clipped", "learning rate used (log)",
        "gradient share per term (probe)", "value share per term (|weight x term|)", "loss weights (log)"))
    cfg = view.config
    # (1,1) norms
    drawn = False
    for key, name, color, dash in (("grad_global_norm", "global norm (epoch mean)", T.INK, T.VAL_DASH),
                                   ("grad_norm_max_main", "max, main group", _MAIN, T.TRAIN_DASH),
                                   ("grad_norm_max_indicator", "max, indicator group", _IND, T.TRAIN_DASH)):
        a = _arr(rows, key)
        if a is not None:
            _add(fig, 1, 1, ep, T.positive(a), name=name, color=color, dash=dash, marker=True, group="gnorm",
                 grouptitle="gradient norm")
            drawn = True
    clip = cfg.get("GRAD_CLIP_NORM")
    if drawn:
        if clip:
            _ref_line(fig, 1, 1, float(clip), f"clip {float(clip):g}", log=True)
        fig.update_yaxes(type="log", row=1, col=1)
    else:
        _note(fig, 1, 1, "no grad_global_norm / grad_norm_max_* (NT-037) in metrics.jsonl")
    # (1,2) clipped share
    n_steps = _arr(rows, "n_steps")
    clipped = []
    for key, name, color in (("grad_clip_steps_main", "main", _MAIN), ("grad_clip_steps_indicator", "indicator", _IND)):
        c = _arr(rows, key)
        if c is not None and n_steps is not None:
            share = c / np.maximum(n_steps, 1)
            _add(fig, 1, 2, ep, share, name=f"clipped, {name}", color=color, marker=True,
                 group="clip", grouptitle="share of steps clipped")
            clipped.append((ep, share))
    drawn = bool(clipped)
    thr = _threshold(view, "oscillation_clipped")
    if drawn:
        if thr is not None:      # the label goes where no clipped-share line crosses it (NT-342)
            _ref_line(fig, 1, 2, thr, _thr_text(view, "oscillation_clipped", "monitor"),
                      place=_label_place(clipped, thr))
        fig.update_yaxes(range=[0, 1.02], tickformat=".0%", row=1, col=2)
    else:
        _note(fig, 1, 2, "no grad_clip_steps_* or n_steps in metrics.jsonl")
    # (1,3) learning rates
    drawn = False
    for key, name, color in (("lr_used", "main", _MAIN), ("lr_indicator_used", "indicator", _IND)):
        a = _arr(rows, key)
        if a is not None:
            _add(fig, 1, 3, ep, T.positive(a), name=f"lr {name}", color=color, marker=True, group="lr",
                 grouptitle="learning rate")
            drawn = True
    if drawn:
        fig.update_yaxes(type="log", row=1, col=3)
    else:
        _note(fig, 1, 3, "no lr_used / lr_indicator_used in metrics.jsonl")
    # (2,1) gradient shares
    last = rows[-1]
    shown = set()
    groups = sorted({k.rsplit("_", 1)[-1] for k in last if str(k).startswith("probe_grad_share_")})
    if groups:
        group = "trunk" if "trunk" in groups else groups[0]
        _stack(fig, 2, 1, ep, rows, "probe_grad_share_", group, f"share of the {group} gradient", shown)
        fig.layout.annotations[3].text = f"gradient share per term ({group} group)"
    else:
        _note(fig, 2, 1, "per-term gradient shares need PROBE_GRADIENTS: true (on the CPU about 1.7-2x slower, "
                         "NT-340); this run has it off")
    # (2,2) value shares
    if not _stack(fig, 2, 2, ep, rows, "contrib_", None, "share of the loss value", shown):
        _note(fig, 2, 2, "no contrib_* in metrics.jsonl")
    fig.update_layout(barmode="stack")
    # (2,3) loss weights: all drawn; the ones that moved or sit at the calibration clamp are highlighted. A core term keeps
    # its fixed colour; every other weight is one neutral group (named in the hover).
    import plotly.graph_objects as go

    drawn = False
    lo, hi = cfg.get("CALIB_LAMBDA_MIN"), cfg.get("CALIB_LAMBDA_MAX")
    n_other = 0
    for key in sorted(k_ for k_ in last if str(k_).startswith("lambda_")):
        a = _arr(rows, key)
        if a is None or not np.nanmax(np.abs(a)) > 0:
            continue
        name = key[len("lambda_"):]
        term = name[:-len("_outer")] if name.endswith("_outer") else name
        at_clamp = any(c is not None and np.isfinite(a).any() and np.nanmin(np.abs(a - float(c)) / float(c)) < 1e-3
                       for c in (lo, hi))
        moved = np.nanmax(a) / max(np.nanmin(a), 1e-12) > 1.1
        if (at_clamp or moved) and term in _CORE_TERMS:
            _add(fig, 2, 3, ep, T.positive(a), name=name + (" (at clamp)" if at_clamp else ""), color=TERM_COLOR[term],
                 marker=True, group="l" + key, legend="legend3")
        elif at_clamp or moved:
            n_other += 1
            _add(fig, 2, 3, ep, T.positive(a), name=name + (" (at clamp)" if at_clamp else ""), color=T.INK_2, width=1.5,
                 marker=True, group="l" + key, show=False, legend="legend3")
        else:
            _add(fig, 2, 3, ep, T.positive(a), name=name, color=T.MUTED, width=1, group="l" + key, show=False)
        drawn = True
    if n_other:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"other weights that moved or sit at the clamp "
                                 f"({n_other}; names in the hover)", line=dict(color=T.INK_2, width=1.5), legend="legend3", showlegend=True),
                      row=2, col=3)
    if drawn:
        for key, name in (("CALIB_LAMBDA_MIN", "clamp min"), ("CALIB_LAMBDA_MAX", "clamp max")):
            if cfg.get(key):
                _ref_line(fig, 2, 3, float(cfg[key]), f"{name} {float(cfg[key]):g}", log=True)
        fig.update_yaxes(type="log", row=2, col=3)
    else:
        _note(fig, 2, 3, "no lambda_* loss weights in metrics.jsonl")
    for c in (1, 2, 3):
        fig.update_xaxes(title_text="epoch", row=2, col=c)
    sub = ("a norm above the clip level on most steps, a clipped share above the monitor's line, or one term holding "
           "nearly all the gradient means the learning rate or a loss weight is wrong")
    _title(fig, view, "Gradients, learning rate and clipping", sub, height)
    fig.update_layout(
        legend=dict(orientation="v", x=1.01, xanchor="left", y=1.0, yanchor="top", title=dict(text="norms, clipping, LR"),
                    groupclick="toggleitem"),
        legend2=dict(orientation="v", x=1.01, xanchor="left", y=0.66, yanchor="top", font=dict(size=10),
                     title=dict(text="loss terms")),
        legend3=dict(orientation="v", x=1.01, xanchor="left", y=0.30, yanchor="top", font=dict(size=9),
                     title=dict(text="weights that moved or sit at the clamp (grey: the others, in the hover)")))
    _epoch_axes(fig, len(rows))
    return fig


# ----------------------------------------------------------------------------- 3. saturation
def _probe_series(view, key: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(epochs 1-based, values) of a probe statistic; (None, None) when no probe line carries it."""
    xs, ys = [], []
    for p in view.probe:
        stats = p.get("stats") or {}
        if key in stats:
            xs.append(int(p.get("epoch", len(xs))) + 1)
            ys.append(float("nan") if stats[key] is None else float(stats[key]))   # null = non-finite that epoch: a gap
    return (np.asarray(xs, float), np.asarray(ys, float)) if xs else (None, None)


def saturation_figure(view, *, height: int = 760):
    """GRU saturation, the share of up calls (collapse zones), the variance head at its floor, the spread of P(up),
    sigma against the target's spread, non-finite gradient steps; the monitor's thresholds drawn where it has one."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rows = view.rows
    why = view.not_logged()["saturation"]
    if why:
        return _empty_figure(view, "Saturation and collapse", why)
    ep = _epochs(rows)
    fig = make_subplots(rows=2, cols=3, vertical_spacing=0.17, horizontal_spacing=0.08, subplot_titles=(
        "Bi-GRU output saturation", "share of up calls (collapse zones)", "variance head at its floor",
        "spread of P(up) (probe batch)", "sigma against the target's spread (log)", "non-finite gradient steps"))
    # (1,1)
    x, y = _probe_series(view, "probe/gru_saturation")
    if x is not None:
        _add(fig, 1, 1, x, y, name="share of |h| > bound", color=T.INK, marker=True, group="gru", grouptitle="Bi-GRU output")
        q = [p.get("gru_abs_q") for p in view.probe if p.get("gru_abs_q")]
        if q:
            qx = [int(p["epoch"]) + 1 for p in view.probe if p.get("gru_abs_q")]
            for k, lab in enumerate(("median |h|", "q90 |h|", "q99 |h|")):
                _add(fig, 1, 1, qx, [v[k] for v in q], name=lab, color=(T.MUTED, T.INK_2, _PAL[0])[k], dash=T.ALT_DASH,
                     width=1.5, group="gru", grouptitle="Bi-GRU output")
        thr = _threshold(view, "gru_saturation")
        if thr is not None:      # the detector reads the share line only; the |h| quantiles may cross it (NT-342)
            gru_lines = [(x, y)] + ([(qx, [v[k] for v in q]) for k in range(3)] if q else [])
            _ref_line(fig, 1, 1, thr, _thr_text(view, "gru_saturation", "share of |h| > bound"), backdrop=True,
                      place=_label_place(gru_lines, thr))
            fig.layout.annotations[0].text = "Bi-GRU output saturation (the monitor reads the share line only)"
        fig.update_yaxes(range=[0, 1.02], row=1, col=1)
    else:
        _note(fig, 1, 1, "no probe/gru_saturation: no probe.jsonl (the monitor's output probe did not run)")
    # (1,2) up calls
    drawn = False
    first = T.legend_once()
    for h in view.horizons:
        for pre, dash, nm in (("val_", T.VAL_DASH, ""), ("train_", T.TRAIN_DASH, " train")):
            a = _arr(rows, f"{pre}pred_up_rate_{h}")
            if a is not None:
                _add(fig, 1, 2, ep, a, name=_hlabel(view, h) + nm, color=_horizon_color(h), dash=dash, group=h,
                     show=first(h + nm), marker=(pre == "val_"), width=2 if pre == "val_" else 1.5)
                drawn = True
    if drawn:
        spec = _thr_spec(view, "p_up_collapsed")           # the detector's own threshold: the minority call below it
        if spec is not None:     # filled in its severity's colour, as in the alarm figure (soft amber, hard red; NT-342)
            zone, sev = spec[0], spec[1]
            for y0, y1 in ((0.0, zone), (1.0 - zone, 1.0)):
                fig.add_hrect(y0=y0, y1=y1, fillcolor=_SEV_COLOR.get(sev, T.WARNING), opacity=0.18, line_width=0,
                              row=1, col=2)
        fig.add_hline(y=0.5, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=1, col=2)
        fig.update_yaxes(range=[0, 1], row=1, col=2)
    else:
        _note(fig, 1, 2, "no *_pred_up_rate_h* in metrics.jsonl")
    # (1,3) variance floor (the legend keys of (1,2) are shared)
    drawn = False
    for h in view.horizons:
        for pre, dash, nm in (("val_", T.VAL_DASH, ""), ("", T.TRAIN_DASH, " train")):
            a = _arr(rows, f"{pre}var_at_floor_{h}")
            if a is not None:
                _add(fig, 1, 3, ep, a, name=_hlabel(view, h) + nm, color=_horizon_color(h), dash=dash, group=h,
                     show=first(h + nm), marker=(pre == "val_"), width=2 if pre == "val_" else 1.5)
                drawn = True
    if drawn:
        fig.update_yaxes(range=[0, 1.02], tickformat=".0%", row=1, col=3)
    else:
        _note(fig, 1, 3, "no var_at_floor_h* in metrics.jsonl")
    # (2,1) spread of P(up)
    drawn = False
    for h in view.horizons:
        x, y = _probe_series(view, f"probe/p_up_std_{h}")
        if x is not None:
            _add(fig, 2, 1, x, y, name=_hlabel(view, h), color=_horizon_color(h), group="s" + h, marker=True, show=False)
            drawn = True
    if drawn:
        thr = _threshold(view, "p_up_constant")
        if thr is not None:
            _ref_line(fig, 2, 1, thr, _thr_text(view, "p_up_constant", "monitor"))
    else:
        _note(fig, 2, 1, "no probe/p_up_std_h*: no probe.jsonl")
    # (2,2) sigma ratio
    drawn = False
    for h in view.horizons:
        x, y = _probe_series(view, f"probe/sigma_ratio_{h}")
        if x is not None:
            _add(fig, 2, 2, x, T.positive(y), name=_hlabel(view, h), color=_horizon_color(h), group="r" + h, marker=True,
                 show=False)
            drawn = True
    if drawn:
        for nm in ("sigma_collapse", "sigma_explode"):
            thr = _threshold(view, nm)
            if thr is not None:
                _ref_line(fig, 2, 2, thr, _thr_text(view, nm), log=True)
        fig.update_yaxes(type="log", row=2, col=2)
    else:
        _note(fig, 2, 2, "no probe/sigma_ratio_h*: no probe.jsonl")
    # (2,3) non-finite gradient steps
    a = _arr(rows, "nonfinite_grad_steps")
    if a is not None:
        _add(fig, 2, 3, ep, a, name="non-finite steps", color=T.INK_2, marker=True, group="nonfinite",
              grouptitle="non-finite gradient steps")
        bad = np.where(a > 0, a, np.nan)
        if np.isfinite(bad).any():      # a status colour only as a shaped marker on the epochs that had one
            ok = np.isfinite(bad)
            fig.add_trace(go.Scatter(x=ep[ok], y=bad[ok], mode="markers", name="epoch with non-finite steps",
                                     legendgroup="nonfinite", legendgrouptitle_text="non-finite gradient steps",
                                     marker=dict(symbol="x", size=11, color=T.CRITICAL, line=dict(width=2, color=T.CRITICAL)),
                                     hovertemplate="epoch %{x}: %{y:.0f} non-finite steps<extra></extra>"), row=2, col=3)
    else:
        _note(fig, 2, 3, "no nonfinite_grad_steps in metrics.jsonl")
    for c in (1, 2, 3):
        fig.update_xaxes(title_text="epoch", row=2, col=c)
    _epoch_axes(fig, len(rows))
    sub = ("saturation near 1, up calls pinned to 0% or 100%, a constant P(up) or sigma far from the target's spread "
           "are the collapse signatures; dashed lines are the monitor's frozen thresholds, worded by their severity")
    _title(fig, view, "Saturation and collapse", sub, height)
    return fig


# ----------------------------------------------------------------------------- 4. distributions
def _centres(edges: Sequence[float]) -> np.ndarray:
    e = np.asarray(edges, float)
    return (e[:-1] + e[1:]) / 2


def distribution_figure(view, *, height: int = 1000):
    """P(up) and sigma/spread on the probe batch: the histogram at the first and the latest epoch, and the 5-50-95%
    quantiles epoch by epoch. One column per horizon."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    why = view.not_logged()["distributions"]
    if why:
        return _empty_figure(view, "Distributions of P(up) and sigma", why)
    probe = [p for p in view.probe if p.get("p_up")]
    if not probe:
        return _empty_figure(view, "Distributions of P(up) and sigma", "probe.jsonl has no histograms (written by the "
                             "monitor from NT-328 on)")
    hs = view.horizons or tuple(sorted(probe[-1]["p_up"]))
    n = len(hs)
    fig = make_subplots(rows=4, cols=n, vertical_spacing=0.09, horizontal_spacing=0.06, subplot_titles=(
        [f"P(up), {_hlabel(view, h)}" for h in hs] + [f"sigma / target spread, {_hlabel(view, h)}" for h in hs]
        + [f"P(up) quantiles, {h}" for h in hs] + [f"sigma ratio quantiles, {h}" for h in hs]))
    p_c = _centres(probe[-1].get("p_up_edges") or [i / 20 for i in range(21)])
    s_c = _centres(probe[-1].get("log10_sigma_edges") or [-2 + i * 0.1 for i in range(31)])
    first, last = probe[0], probe[-1]
    for c, h in enumerate(hs, start=1):
        col = _horizon_color(h)
        for r, key, cen in ((1, "p_up", p_c), (2, "log10_sigma_ratio", s_c)):
            hl = (last.get(key) or {}).get(h)
            hf = (first.get(key) or {}).get(h)
            if hl is None:
                _note(fig, r, c, f"no {key} histogram for {h}")
                continue
            tot = max(sum(hl), 1)
            if hf is not None and first is not last:
                tf = max(sum(hf), 1)
                fig.add_trace(go.Scatter(x=cen, y=np.asarray(hf) / tf, mode="lines", name=f"epoch {int(first['epoch']) + 1}",
                                         legendgroup="first", showlegend=(c == 1 and r == 1), line=dict(color=T.INK_2, width=1.5),
                                         hovertemplate="first epoch: %{y:.1%}<extra></extra>"), row=r, col=c)
            fig.add_trace(go.Bar(x=cen, y=np.asarray(hl) / tot, name=f"epoch {int(last['epoch']) + 1}", legendgroup="latest",
                                 showlegend=(c == 1 and r == 1), marker_color=T.rgba(col, 0.55),
                                 hovertemplate="latest: %{y:.1%}<extra></extra>"), row=r, col=c)
            if r == 1:
                fig.add_vline(x=0.5, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=r, col=c)
                fig.update_xaxes(range=[0, 1], title_text="P(up)", row=r, col=c)
            else:
                fig.add_vline(x=0.0, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=r, col=c,
                              annotation_text="sigma = target spread", annotation_font=dict(size=10, color=T.MUTED))
                fig.update_xaxes(title_text="log10 (sigma / target spread)", row=r, col=c)
            fig.update_yaxes(tickformat=".0%", row=r, col=c)
        for r, key in ((3, "p_up_q"), (4, "sigma_ratio_q")):
            qs = [(int(p["epoch"]) + 1, (p.get(key) or {}).get(h)) for p in probe
                  if (p.get(key) or {}).get(h) and None not in (p.get(key) or {}).get(h)]
            if not qs:
                _note(fig, r, c, f"no {key} for {h}")
                continue
            x = [e for e, _ in qs]
            fig.add_trace(go.Scatter(x=x + x[::-1], y=[q[2] for _, q in qs] + [q[0] for _, q in qs][::-1], fill="toself",
                                     fillcolor=T.rgba(col, 0.2), line=dict(width=0), hoverinfo="skip", showlegend=False,
                                     mode="lines"), row=r, col=c)
            _add(fig, r, c, x, [q[1] for _, q in qs], name="median", color=col, marker=True, show=False)
            if r == 3:
                fig.add_hline(y=0.5, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=r, col=c)
                fig.update_yaxes(range=[0, 1], row=r, col=c)
            else:
                fig.add_hline(y=1.0, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=r, col=c)
                fig.update_yaxes(type="log", row=r, col=c)
            fig.update_xaxes(title_text="epoch" if r == 4 else None, row=r, col=c)
    fig.update_layout(barmode="overlay", bargap=0.02)
    _epoch_axes(fig, len(probe), rows=(3, 4))
    sub = (f"{int(probe[-1].get('step', 0))} optimizer steps in; one fixed batch of validation windows (the monitor's probe), "
           "so the epochs are comparable; bands are the 5% to 95% range, the line the median")
    _title(fig, view, "Distributions of P(up) and sigma", sub, height)
    fig.update_layout(hovermode="closest")
    return fig


# ----------------------------------------------------------------------------- 5. validation against baselines
def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def _n_eff(view, h: str, rows) -> Optional[int]:
    steps = view.config.get("HORIZON_STEPS")
    n = _arr(rows, f"val_dir_n_{h}")
    if not steps or n is None:
        return None
    try:
        e = int(S.n_eff(int(np.nanmax(n)), int(steps[int(h[1:])])))
    except (IndexError, TypeError, ValueError):
        return None
    return e if e >= _MIN_N_EFF else None


def baseline_figure(view, *, height: int = 820):
    """Validation direction quality against the simple baselines: the base-rate BCE (always predict the block's
    up-rate), the 0.5 constant, no skill. Noise bands use n_eff = validation samples // horizon bars (D-012)."""
    from plotly.subplots import make_subplots

    rows, why = view.rows, view.not_logged()["baselines"]
    if why or not rows:
        return _empty_figure(view, "Validation against the simple baselines", why or "no epoch finished yet")
    ep = _epochs(rows)
    fig = make_subplots(rows=2, cols=3, vertical_spacing=0.17, horizontal_spacing=0.08, subplot_titles=(
        "direction BCE and the base-rate BCE", "BCE skill: base-rate BCE minus the head's (above 0 is better)",
        "Brier skill against the base rate", "balanced accuracy (0.5 is no skill)", "MCC (0 is no skill)",
        "share of up calls and the true up-rate"))
    first = T.legend_once()
    any_band = False
    for h in view.horizons:
        col, lab = _horizon_color(h), _hlabel(view, h)
        loss, rate = _arr(rows, f"val_dir_loss_{h}"), _arr(rows, f"val_true_up_rate_{h}")
        if loss is not None and rate is not None:
            base = _entropy(rate)
            _add(fig, 1, 1, ep, loss, name=lab, color=col, group=h, show=first(h), marker=True)
            _add(fig, 1, 1, ep, base, name=f"{h} base rate", color=col, dash="dash", group=h, show=False, width=1.2)
            _add(fig, 1, 2, ep, base - loss, name=lab, color=col, group=h, show=False, marker=True)
        brier, rate = _arr(rows, f"val_dir_brier_{h}"), _arr(rows, f"val_true_up_rate_{h}")
        if brier is not None and rate is not None:
            bs = rate * (1 - rate)
            skill = 1 - brier / np.where(bs > 0, bs, np.nan)
            _add(fig, 1, 3, ep, skill, name=lab, color=col, group=h, show=False, marker=True)
            n = _n_eff(view, h, rows)
            if n:
                fig.add_hline(y=S.Z95 ** 2 / n, line=dict(color=col, dash="dash", width=1), row=1, col=3)
                any_band = True
        bal = _arr(rows, f"val_dir_bal_acc_{h}")
        if bal is not None:
            _add(fig, 2, 1, ep, bal, name=lab, color=col, group=h, show=False, marker=True)
            n = _n_eff(view, h, rows)
            if n:
                z = S.Z95 * math.sqrt(0.25 / n)
                fig.add_hrect(y0=0.5 - z, y1=0.5 + z, fillcolor=col, opacity=0.08, line_width=0, row=2, col=1)
                any_band = True
        mcc = _arr(rows, f"val_dir_mcc_{h}")
        if mcc is not None:
            _add(fig, 2, 2, ep, mcc, name=lab, color=col, group=h, show=False, marker=True)
            n = _n_eff(view, h, rows)
            if n:
                z = min(1.0, S.corr_null_r(n))
                fig.add_hrect(y0=-z, y1=z, fillcolor=col, opacity=0.08, line_width=0, row=2, col=2)
                any_band = True
        up = _arr(rows, f"val_pred_up_rate_{h}")
        if up is not None:
            _add(fig, 2, 3, ep, up, name=f"{h} up calls", color=col, group=h, show=False, marker=True)
        if rate is not None:
            _add(fig, 2, 3, ep, rate, name=f"{h} true up-rate", color=col, dash="dash", group=h, show=False, width=1.2)
    fig.add_hline(y=LN2, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=1, col=1)
    fig.add_hline(y=0.0, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=1, col=2)
    fig.add_hline(y=0.0, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=1, col=3)
    fig.add_hline(y=0.5, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=2, col=1)
    fig.add_hline(y=0.0, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=2, col=2)
    fig.add_hline(y=0.5, line=dict(color=T.NEUTRAL, dash="dash", width=1), row=2, col=3)
    for c in (1, 2, 3):
        fig.update_xaxes(title_text="epoch", row=2, col=c)
    _legend_key(fig, 1, 1, [("solid: validation", T.VAL_DASH), ("dashed: the baseline or a no-skill ceiling", "dash")])
    _epoch_axes(fig, len(rows))
    band = ("shaded bands: where a head without skill lands 95% of the time on this validation block (n_eff = "
            "samples // horizon bars); dashed horizon-coloured lines in Brier skill: the ceiling of no skill" if any_band else
            "no noise bands: the validation size or the horizon steps are not in this run's logs")
    sub = ("the question of the first minutes: is the head at or above the base-rate predictor? " + band)
    _title(fig, view, "Validation against the simple baselines", sub, height)
    # panels whose signal is missing say so
    for (r, c), key in (((1, 1), "val_dir_loss_h"), ((1, 3), "val_dir_brier_h"), ((2, 1), "val_dir_bal_acc_h"),
                        ((2, 2), "val_dir_mcc_h"), ((2, 3), "val_pred_up_rate_h")):
        if not any(str(k).startswith(key) for k in rows[-1]):
            _note(fig, r, c, f"no {key}* in metrics.jsonl")
    return fig


# ----------------------------------------------------------------------------- 6. alarms
def _detector_names(view) -> List[str]:
    names = list(view.thresholds)
    for a in view.alarms:
        d = str(a.get("detector"))
        if d not in names:
            names.append(d)
    return names


def alarm_figure(view, *, height: Optional[int] = None):
    """Every detector of the monitor against the optimizer step, each alarm a marker (hard cross, soft diamond, a
    skipped detector a hollow circle at the step it was skipped), and under it the table of alarms with the likely
    cause and what to check."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    why = view.not_logged()["alarms"]
    if why:
        return _empty_figure(view, "Alarms", why)
    names = _detector_names(view)
    alarms = view.alarms
    fired = [a for a in alarms if a.get("severity") in ("hard", "soft")]
    n_tab = max(1, len(fired))
    plot_px, table_px = 120 + 24 * len(names), 70 + 48 * min(n_tab, 8)
    h = height or (plot_px + table_px + 150)
    fig = make_subplots(rows=2, cols=1, row_heights=[plot_px / (plot_px + table_px), table_px / (plot_px + table_px)], vertical_spacing=0.08,
                        specs=[[{"type": "xy"}], [{"type": "table"}]])
    max_step = max([float(a.get("step") or 0) for a in alarms] + [float((view.steps[-1] if view.steps else {}).get("step", 0)),
                                                                  float(_epoch_end_steps(view)[-1]) if _epoch_end_steps(view) is not None else 0.0, 1.0])
    # every detector on its own row, so a clear one is visible as clear
    fig.add_trace(go.Scatter(x=[0] * len(names), y=names, mode="markers", marker=dict(size=1, opacity=0),
                             hoverinfo="skip", showlegend=False), row=1, col=1)
    for sev, sym in (("hard", "x"), ("soft", "diamond"), ("skipped", "circle-open")):
        sel = [a for a in alarms if a.get("severity") == sev]
        if not sel:
            continue
        fig.add_trace(go.Scatter(
            x=[a.get("step") or 0 for a in sel], y=[a.get("detector") for a in sel], mode="markers",
            name=f"{sev} alarm" if sev != "skipped" else "skipped (not evaluable on this run)",
            marker=dict(symbol=sym, size=13, color=_SEV_COLOR[sev], line=dict(width=2, color=_SEV_COLOR[sev])),
            customdata=[[a.get("epoch"), a.get("value"), a.get("threshold"), a.get("op"), a.get("cause"), a.get("check"),
                         a.get("detail")] for a in sel],
            hovertemplate=("<b>%{y}</b> (" + sev + ")<br>step %{x}, epoch %{customdata[0]}<br>value %{customdata[1]:.4g} "
                           "(%{customdata[3]} %{customdata[2]:.4g})<br>cause: %{customdata[4]}<br>check: %{customdata[5]}"
                           "<br>%{customdata[6]}<extra></extra>")), row=1, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=names[::-1], row=1, col=1)
    fig.update_xaxes(title_text="optimizer step", range=[-0.02 * max_step, max_step * 1.03], row=1, col=1)
    wrap = lambda s, w: "<br>".join(textwrap.wrap(str(s or ""), w)) or "-"      # noqa: E731
    if fired:
        cols = list(zip(*[[
            f"{a.get('step')} / {a.get('epoch')}", a.get("detector"), a.get("severity"),
            f"{a.get('value'):.4g} {'>' if a.get('op') == 'gt' else '<'} {a.get('threshold'):.4g}"
            if a.get("value") is not None and a.get("threshold") is not None else f"{a.get('value')}",
            wrap(a.get("cause"), 52), wrap(a.get("check"), 52)] for a in fired]))
        fill = [[T.rgba(_SEV_COLOR[a["severity"]], 0.18) for a in fired]] * 6
        fig.add_trace(go.Table(
            columnwidth=[0.9, 1.5, 0.8, 1.5, 3, 3],
            header=dict(values=["step / epoch", "detector", "severity", "value vs threshold", "likely cause", "what to check"],
                        fill_color=T.SURFACE, font=dict(color=T.INK, size=12), align="left"),
            cells=dict(values=[list(c) for c in cols], fill_color=fill, font=dict(color=T.INK_2, size=11), align="left",
                       height=44)), row=2, col=1)
        title_sub = f"{len([a for a in fired if a['severity'] == 'hard'])} hard and {len([a for a in fired if a['severity'] == 'soft'])} soft alarm(s)"
    else:
        fig.add_trace(go.Table(header=dict(values=["no alarm fired"], fill_color=T.SURFACE, font=dict(color=T.GOOD, size=13),
                                           align="left"),
                               cells=dict(values=[["every detector listed above has stayed under its threshold so far"]],
                                          fill_color=T.PAPER, font=dict(color=T.INK_2, size=12), align="left")), row=2, col=1)
        title_sub = "no alarm so far"
    # NT-333: the file the run's monitor read (monitor.json; v1 for a record from before the field), never one by hand
    thresholds = f"{view.thresholds_file} (frozen)" if view.thresholds_file else "not recorded"
    T.apply(fig, title="Alarms of the training monitor", subtitle=title_sub + f"; thresholds: {thresholds}; a hard alarm "
            "stops the run, a soft one is recorded", height=h)
    fig.update_layout(margin=dict(t=100, b=30, l=60, r=30))
    return fig


def alarm_strip_html(view) -> str:
    """Compact strip: one chip per fired detector (red hard, amber soft) with the hint under it; green when clear."""
    why = view.not_logged()["alarms"]
    if why:
        return f"<div style='color:{T.MUTED};font:12px {T.FONT}'>Alarms: not logged ({html.escape(why)})</div>"
    fired = [a for a in view.alarms if a.get("severity") in ("hard", "soft")]
    if not fired:
        return (f"<div style='font:13px {T.FONT};color:{T.GOOD}'>&#10003; no alarm so far "
                f"<span style='color:{T.MUTED}'>({len(view.thresholds) or 'the'} detectors watching)</span></div>")
    chips = []
    seen = set()
    for a in sorted(fired, key=lambda a: (a["severity"] != "hard", a.get("step") or 0)):
        key = (a["detector"], a["severity"])
        if key in seen:
            continue
        seen.add(key)
        col = _SEV_COLOR[a["severity"]]
        chips.append(
            f"<div style='margin:3px 0;font:12px {T.FONT}'><b style='color:{col}'>"
            f"{'&#10006;' if a['severity'] == 'hard' else '&#9888;'} {html.escape(str(a['detector']))}</b> "
            f"<span style='color:{T.MUTED}'>step {a.get('step')}, epoch {a.get('epoch')}</span><br>"
            f"<span style='color:{T.INK_2}'>cause: {html.escape(str(a.get('cause') or ''))}. "
            f"Check: {html.escape(str(a.get('check') or ''))}.</span></div>")
    return "".join(chips)


def status_html(view, *, state: Optional[Tuple[str, str]] = None) -> str:
    """The run's state, progress and counts in one line. ``state`` overrides ``view.state()`` (the live panel passes the
    state of a run it launched, e.g. "evaluating" while its session still runs)."""
    state, text = state if state is not None else view.state()
    # status colours are for bad outcomes only, with a shape; every other state is neutral text
    bad = state in ("stopped by alarm", "failed", "stalled")
    col = T.CRITICAL if bad else T.INK
    mark = "&#10006; " if bad else ""
    c = view.alarm_counts()
    last = view.rows[-1] if view.rows else {}
    bits = [f"<b style='color:{col}'>{mark}{html.escape(state)}</b> - {html.escape(text)}"]
    if last.get("val_loss") is not None:
        bits.append(f"val loss {float(last['val_loss']):.4g}")
    if last.get("sec_per_step"):
        bits.append(f"{float(last['sec_per_step']):.3f} s/step")
    bits.append(f"alarms: {c['hard']} hard, {c['soft']} soft")
    bits.append(f"<span style='color:{T.MUTED}'>{html.escape(str(view.run_dir.name))}</span>")
    return f"<div style='font:13px {T.FONT};color:{T.INK_2}'>" + " &nbsp;|&nbsp; ".join(bits) + "</div>"


__all__ = ["alarm_figure", "alarm_strip_html", "baseline_figure", "distribution_figure", "gradient_figure",
           "loss_figure", "saturation_figure", "status_html"]
