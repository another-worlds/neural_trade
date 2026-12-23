"""The 18 learned indicator periods: how training moved them, and what the model applies.

The indicator layer (``models/layers/learnable_indicators.py``) learns 18 EWMA periods: three
copies (#0 / #1 / #2) each of a moving average, a MACD (fast / slow / signal), an RSI and a
Bollinger band. Every copy starts from its own configured period (``MA_SPANS``, ``MACD_SETTINGS``,
``RSI_PERIODS``, ``BB_PERIODS``). What training learns is one *base* logit per period, and
metrics.jsonl logs its period (``period/*``). The model does not apply the base period as it is:
each window shifts every logit by ``0.5 * tanh(Dense(mean, max of the normalised window))``, so
the period applied to a window differs from the base (about x0.6 to x1.6 on long periods).

* :func:`indicator_evolution` (registry entry) - base periods per family over the epochs on a log
  scale, starting at the recorded or configured start; the change of every period from its start;
  and each period's correlation with the validation loss (epoch-to-epoch changes against a noise
  band, with the level correlation the old notebook printed kept as a hollow marker).
* :func:`indicator_family_periods` - one panel per family whose periods are in the log, including the
  families beyond the original four. The 3x2 figure above is unchanged.
* :func:`indicator_summary` - the table behind it: start, after epoch 1, last, min, max, change %,
  recent slope, distance to the clip bounds, CV and the three correlations (plus the applied
  percentiles when ``applied`` is given).
* :func:`applied_periods` - the periods a model applies to a block of windows. It is cheap: one
  2x18 Dense on the mean and max of each window.
* :func:`indicator_applied_periods` - base against applied periods, one row per period of every family.

Applied periods longer than the window (NT-058). An EWMA whose period is longer than the window (``LOOKBACK``
bars) has not warmed up by the window's last bar, because the layer starts it at the window's first bar. Every
figure and table here that shows applied periods flags such a copy with :data:`BEYOND_MARK` (a triangle in the
status colour ``WARNING``) and gives the share of windows it happens in (:func:`beyond_window`). The model's RSI
smooths its gains and losses with an EWMA of alpha 2 / (p + 1), not Wilder's 1 / p, and every figure that shows
an RSI period says so (:data:`RSI_NOTE`).

``data``: a metrics.jsonl / indicator_params_history.csv path, a list of metrics rows, or a
DataFrame with the period columns (ma_period_*, macd_*_{fast,slow,signal}, rsi_period_*, bb_period_*).
The start of each period comes from, in order: ``start=``; ``period_init.json`` next to the
metrics file (written by the JSONL epoch logger when training begins, so it is right after a warm
start too); the config's periods (the start when training from scratch) - ``config=``, or the
run's ``config.yaml`` next to the metrics file when no config is passed, so the figure and the
table agree however they are called. Without any of these, changes are measured from the end of
epoch 1 and the figure says so.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from neural_trade.core.indicator_periods import MACD_ROLES, PERIOD_INIT_FILE, configured_periods
from neural_trade.visualization import stats as S
from neural_trade.visualization import theme as T

__all__ = ["applied_periods", "clip_bounds", "configured_periods", "indicator_applied_periods",
           "indicator_evolution", "indicator_family_periods", "indicator_summary", "label"]

PREFIXES = ("ma_period_", "macd_", "rsi_period_", "bb_period_")
FAMILY = {"ma_period_": "MA", "macd_": "MACD", "rsi_period_": "RSI", "bb_period_": "BB"}
PANEL_TITLES = {"ma_period_": "Moving-average periods", "macd_": "MACD periods",
                "rsi_period_": "RSI periods", "bb_period_": "Bollinger-band periods"}
# Copy #0 / #1 / #2 inside a family: the non-horizon categorical slots, in order.
COPY_COLORS = tuple(T.OTHER_SERIES[:3])
INDEX_COLORS = COPY_COLORS                      # the old name
# Dotted means "training" in every figure, so the MACD signal line is dash-dot.
MACD_DASH = {"fast": "solid", "slow": "dash", "signal": "dashdot"}
# The applied-median diamond of each MACD role (keyed with the role's line in the top legend).
ROLE_SYMBOL = {"fast": "diamond", "slow": "diamond-wide", "signal": "diamond-tall", None: "diamond"}
CHANGE_COLOR = T.OTHER_SERIES[5]                # change bars: one plain colour (the label names the period)
BEYOND_NOISE_COLOR = T.OTHER_SERIES[3]          # correlation bars outside the noise band
WITHIN_NOISE_COLOR = T.rgba(T.NEUTRAL, 0.55)
SERVED_LINE = dict(color=T.rgba(T.INK_2, 0.55), width=1.5)     # solid: the clip bounds are dashed
STRIP_FILL = T.rgba(T.NEUTRAL, 0.08)            # the applied-median strip right of the last epoch
RUN_CONFIG_FILE = "config.yaml"                 # the run's config, next to metrics.jsonl
MIN_EPOCHS_FOR_CORR = 8                         # fewer epochs: every correlation is NaN (n=2 always gives +/-1)
NEAR_BOUND = 0.05                               # "near a clip bound": within 5% of it
MIN_PANEL_PX = 430                              # a panel's width in a 1100 px wide output: text must fit it
#: NT-058: a copy whose applied period is longer than the window (``LOOKBACK`` bars) in some windows: its EWMA has not
#: warmed up by the window's last bar there. Tables mark it with this sign, figures with :data:`BEYOND_WINDOW`.
BEYOND_MARK = "\u25b2"
BEYOND_WINDOW = dict(symbol="triangle-up", size=11, color=T.WARNING, line=dict(color=T.PAPER, width=1))
WINDOW_LINE = dict(color=T.NEUTRAL, width=1, dash="dash")     # the window length, across the applied strip
#: NT-058: the model's RSI is not Wilder's (``indicators/families.RSIFamily``): said by every figure with an RSI period.
RSI_NOTE = "RSI smooths by an EWMA, alpha 2/(p+1), not Wilder's 1/p"
#: Display names of the original four families; a later family reads ``ATR``, ``Keltner`` (:func:`display_name`).
FAMILY_DISPLAY = {"ma": "Moving average", "bb": "Bollinger", "rsi": "RSI", "macd": "MACD"}

_NAME = re.compile(r"^(ma_period_|macd_|rsi_period_|bb_period_)(\d+)(?:_(fast|slow|signal))?$")
# Logged names from IndicatorFamily.learned_name that the four-prefix pattern does not cover:
# ``atr_period_0`` and ``keltner_0_atr_period``. The four historical names stay on ``_NAME`` so the
# 3x2 figure's parse (prefix ``ma_period_`` / ``macd_`` / ...) is unchanged.
_PERIOD_NAME = re.compile(r"^([a-z][a-z0-9]*)_period_(\d+)$")
_ROLE_NAME = re.compile(r"^([a-z][a-z0-9]*)_(\d+)_([a-z][a-z0-9_]*)$")
_PREFIX_FAMILY = {"ma_period_": "ma", "macd_": "macd", "rsi_period_": "rsi", "bb_period_": "bb"}
_FAMILY_TITLE = {"ma": "Moving-average periods", "macd": "MACD periods",
                 "rsi": "RSI periods", "bb": "Bollinger-band periods"}
_ROLE_DASH = ("solid", "dash", "dashdot", "6px,4px")
_ROLE_SYMBOLS = ("diamond", "diamond-wide", "diamond-tall", "diamond-open")    # a copy's roles in the applied strip
_START_TEXT = {"config": "configured start",
               "logged": "start (recorded when training began)",
               "warm": "start (recorded: warm start, not the config)",
               "given": "start (as given)"}
_TICKS_1 = (1, 2, 5, 10, 20, 50, 100, 200, 500)
_TICKS_2 = (1.5, 3, 4, 6, 8, 15, 30, 40, 60, 80, 150, 300)


# ---------------------------------------------------------------------------------- data
# The helpers below without a leading underscore are shared with ``discovered_indicators`` (NT-058: no module of
# this package imports another module's private names; tests/test_viz_private_imports.py).
def path_of(data) -> Optional[Path]:
    """The metrics file as a Path when ``data`` is a path (a str, a Path or anything with ``read_text``), else None."""
    if isinstance(data, (str, Path)) or hasattr(data, "read_text"):
        return Path(str(data))
    return None


def period_frame(data) -> pd.DataFrame:
    """The logged periods as a DataFrame (one row per epoch; ``period/`` dropped from the names) from a
    metrics.jsonl or CSV path, a list of metrics rows or a frame."""
    if isinstance(data, (str, Path)) or hasattr(data, "read_text"):
        path = str(data)
        if path.endswith(".jsonl"):
            from neural_trade.telemetry.epoch_logger import read_metrics

            data = read_metrics(path)
        else:
            return pd.read_csv(path)
    if isinstance(data, list):
        rows = []
        for r in data:
            row = {k.split("/", 1)[1]: v for k, v in r.items() if k.startswith("period/")}
            row.update({k: r.get(k) for k in ("epoch", "val_loss", "loss") if k in r})
            rows.append(row)
        return pd.DataFrame(rows)
    df = pd.DataFrame(data).copy()
    return df.rename(columns={c: c.split("/", 1)[1] for c in df.columns if c.startswith("period/")})


def parse_name(col: str) -> Tuple[Optional[str], int, Optional[str]]:
    """(prefix, copy index, MACD role) of one of the four historical names (``ma_period_0``, ``macd_1_slow``,
    ...); ``(None, 0, None)`` for any other name."""
    m = _NAME.match(col)
    return (m.group(1), int(m.group(2)), m.group(3)) if m else (None, 0, None)


def parse_family_name(col: str) -> Tuple[Optional[str], int, Optional[str]]:
    """(family, copy index, role) for any logged period name. The four historical names resolve
    through ``_NAME`` first, so ``macd_1_slow`` stays the MACD role and not a new family."""
    m = _NAME.match(str(col))
    if m:
        return _PREFIX_FAMILY[m.group(1)], int(m.group(2)), m.group(3)
    m = _PERIOD_NAME.match(str(col))
    if m:
        return m.group(1), int(m.group(2)), None
    m = _ROLE_NAME.match(str(col))
    if m:
        return m.group(1), int(m.group(2)), m.group(3)
    return None, 0, None


def _period_cols(df):
    return [c for c in df.columns if _NAME.match(str(c))]


def family_columns(df):
    """The columns of ``df`` that are learned periods of any family."""
    return [c for c in df.columns if parse_family_name(str(c))[0] is not None]


def _family_title(family: str) -> str:
    if family in _FAMILY_TITLE:
        return _FAMILY_TITLE[family]
    return f"{family.upper() if len(family) <= 4 else family.replace('_', ' ').title()} periods"


def _registry_family_order() -> List[str]:
    """Indicators registry order, or [] when the registry cannot be imported."""
    try:
        import neural_trade.indicators  # noqa: F401  (registers the families)
        from neural_trade.indicators.registry import Indicators
        return list(Indicators.registry)
    except Exception:  # noqa: BLE001 - a figure still draws from the column names
        return []


def order_key(col):
    """Sort key of the four historical names: MA, MACD, RSI, BB; copy; MACD role."""
    prefix, idx, role = parse_name(col)
    return (PREFIXES.index(prefix) if prefix in PREFIXES else 9, idx,
            MACD_ROLES.index(role) if role in MACD_ROLES else 0)


def label(col: str) -> str:
    """Readable name of a period column: 'MA #0', 'MACD #1 slow', 'RSI #2', 'BB #0'."""
    prefix, idx, role = parse_name(col)
    if prefix is None:
        return str(col)
    return f"{FAMILY[prefix]} #{idx}" + (f" {role}" if role else "")


def display_name(fam: str) -> str:
    """A family's name in headings: 'Moving average', 'MACD', 'ATR', 'Keltner'."""
    if fam in FAMILY_DISPLAY:
        return FAMILY_DISPLAY[fam]
    return fam.upper() if len(fam) <= 4 else fam.replace("_", " ").title()


def row_label(name: str) -> str:
    """A period's row label for any family: the original four keep :func:`label` ('MACD #1 slow'); a later family
    reads 'ATR #0', 'Keltner #0 atr_period'."""
    text = label(name)
    if text != str(name):
        return text
    fam, idx, role = parse_family_name(name)
    if not fam:
        return str(name)
    return f"{display_name(fam)} #{idx}" + (f" {role}" if role else "")


def name_key(col):
    """Sort key of any period name: the original four in :func:`order_key` order, then the registry's order."""
    if parse_name(str(col))[0] is not None:
        return order_key(col)
    fam, idx, role = parse_family_name(str(col))
    reg = _registry_family_order()
    return (10 + (reg.index(fam) if fam in reg else 100), idx, role or "")


def beyond_window(values, lookback) -> float:
    """NT-058: the share (%) of the finite applied periods in ``values`` that are longer than the window
    (``lookback`` bars); NaN without a lookback or a finite value."""
    a = np.asarray(values, dtype=float).reshape(-1)
    a = a[np.isfinite(a)]
    if not lookback or not len(a):
        return float("nan")
    return 100.0 * float(np.mean(a > float(lookback)))


def share_text(share) -> str:
    """A share of windows (%) in a label: '81%', 'under 1%' (above 0), 'over 99%' (below 100), 'n/a'. In words, not
    '<1%' / '>99%': plotly reads '<' and '>' in a text as the ends of a tag (a note holding both could lose the text
    between them), and a table cell '<1%' made its row stand taller than the others in notebook 07's render. A share
    of exactly 0.5 is 'under 1%': it would print '0%', as format rounds a half to the even digit."""
    if share is None or not np.isfinite(share):
        return "n/a"
    if 0.0 < share <= 0.5:
        return "under 1%"
    if 99.5 <= share < 100.0:
        return "over 99%"
    return f"{share:.0f}%"


def beyond_text(share) -> str:
    """A table cell for :func:`beyond_window`: '81% \u25b2' when some windows are beyond the window, else '0%' or
    'n/a'."""
    text = share_text(share)
    return f"{text} {BEYOND_MARK}" if share is not None and np.isfinite(share) and share > 0.0 else text


def numeric(s) -> np.ndarray:
    """Floats of a column (anything that is not a number is NaN)."""
    return pd.to_numeric(pd.Series(s), errors="coerce").to_numpy(float)


def _val_loss(df):
    for k in ("val_loss", "log_val_loss"):
        if k in df.columns:
            return numeric(df[k])
    return None


def epoch_numbers(df) -> np.ndarray:
    """1-based epoch numbers (metrics.jsonl and the CSV log 0-based epochs)."""
    if "epoch" in df.columns:
        e = numeric(df["epoch"]) + 1
        if np.all(np.isfinite(e)):
            return e
    return np.arange(1, len(df) + 1, dtype=float)


def _last_finite(v) -> float:
    f = np.asarray(v, float)
    f = f[np.isfinite(f)]
    return float(f[-1]) if len(f) else np.nan


def _corr(a, b, min_n: int = MIN_EPOCHS_FOR_CORR) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _slope_pct(v, k: int = 5) -> float:
    """Least-squares slope over the last ``k`` logged epochs, in % of the last value per epoch."""
    f = np.asarray(v, float)
    f = f[np.isfinite(f)][-k:]
    if len(f) < 3 or f[-1] == 0:
        return np.nan
    return float(100 * np.polyfit(np.arange(len(f)), f, 1)[0] / f[-1])


def _fmt(v) -> str:
    """A start in a key: 5, 12, 5.5 (3 significant digits, no trailing zeros)."""
    return f"{v:.3g}" if v is not None and np.isfinite(v) else "?"


def _bars(v) -> str:
    """A period in the change-bar labels: always one decimal, so start and end read alike."""
    return f"{v:.1f}" if v is not None and np.isfinite(v) else "?"


# ---------------------------------------------------------------------------------- config / start
def _run_config(path: Optional[Path]):
    """The run's own config.yaml next to the metrics file (what it trained with), or None."""
    if path is None:
        return None
    f = path.with_name(RUN_CONFIG_FILE)
    if not f.exists():
        return None
    try:
        from neural_trade.core.config import Config

        return Config.from_stored_yaml(f)
    except Exception:  # noqa: BLE001 - a config from another version must not break a figure
        return None


def config_for(data, config):
    """``config``, else the run's config.yaml next to the metrics path ``data`` (None when neither)."""
    return config if config is not None else _run_config(path_of(data))


def clip_bounds(config) -> Tuple[Optional[float], Optional[float]]:
    """(floor, ceiling) the base periods are clipped to after every step (MOMENTUM_CLIP_MIN / _MAX)."""
    if config is None:
        return None, None
    lo = getattr(config, "MOMENTUM_CLIP_MIN", None)
    hi = (getattr(config, "momentum_clip_max", None) or getattr(config, "MOMENTUM_CLIP_MAX", None)
          or getattr(config, "LOOKBACK", None))
    return (float(lo) if lo else None), (float(hi) if hi else None)


def find_start(path: Optional[Path], config, start) -> Tuple[Dict[str, float], Optional[str]]:
    """(start period per column, source): ``start=``, else period_init.json, else the config."""
    if start:
        return {k: float(v) for k, v in dict(start).items()}, "given"
    if path is not None:
        f = path.with_name(PERIOD_INIT_FILE)
        if f.exists():
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
                per = {k: float(v) for k, v in rec["periods"].items() if v is not None}
                if per:
                    return per, ("warm" if rec.get("matches_config") is False else "logged")
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
    per = configured_periods(config)
    return (per, "config") if per else ({}, None)


def applied_frame(applied) -> Optional[pd.DataFrame]:
    """The applied periods (:func:`applied_periods`, or a dict of arrays) as a DataFrame, or None."""
    if applied is None:
        return None
    if isinstance(applied, pd.DataFrame):
        return applied
    return pd.DataFrame({k: np.asarray(v, float).reshape(-1) for k, v in dict(applied).items()})


# ---------------------------------------------------------------------------------- table
def _summary(df, config, init, source, app) -> pd.DataFrame:
    cols = _period_cols(df)
    vl = _val_loss(df)
    ep = np.arange(len(df), dtype=float)
    lo, hi = clip_bounds(config)
    lookback = getattr(config, "LOOKBACK", None) if config is not None else None
    base = (app.attrs.get("base") or {}) if app is not None else {}
    rows, n_changes = {}, 0
    for c in cols:
        v = numeric(df[c])
        s0 = float(init.get(c, np.nan))
        first = float(v[0]) if len(v) else np.nan
        last = _last_finite(v)
        ref = s0 if np.isfinite(s0) and s0 > 0 else first
        both = np.concatenate([[s0], v])
        row = {"indicator": label(c)}
        if init:
            row["start"] = s0
        row.update({"after epoch 1": first, "last": last,
                    "min": float(np.nanmin(both)) if np.isfinite(both).any() else np.nan,
                    "max": float(np.nanmax(both)) if np.isfinite(both).any() else np.nan,
                    "change %": 100 * (last - ref) / ref if np.isfinite(ref) and ref else np.nan,
                    "slope %/epoch (last 5)": _slope_pct(v)})
        if lo and hi:
            ok = np.isfinite(last) and last > 0
            row["headroom %"] = 100 * min(last / lo - 1, hi / last - 1) if ok else np.nan
            row["near bound"] = ("ceiling" if ok and hi / last - 1 <= NEAR_BOUND
                                 else "floor" if ok and last / lo - 1 <= NEAR_BOUND else "")
        mean = np.nanmean(v) if np.isfinite(v).any() else np.nan
        row["CV"] = float(np.nanstd(v) / mean) if np.isfinite(mean) and mean else np.nan
        row["corr with val loss"] = _corr(v, vl) if vl is not None else np.nan
        row["r with epoch"] = _corr(v, ep)
        if vl is not None and len(v) > 1:
            dv, dl = np.diff(v), np.diff(vl)
            n_changes = max(n_changes, int((np.isfinite(dv) & np.isfinite(dl)).sum()))
            row["r of changes"] = _corr(dv, dl, MIN_EPOCHS_FOR_CORR - 1)
        else:
            row["r of changes"] = np.nan
        if app is not None and c in app.columns:
            a = app[c].to_numpy(float)
            a = a[np.isfinite(a)]
            if len(a):
                p5, p50, p95 = np.percentile(a, [5, 50, 95])
                b = float(base.get(c, np.nan))
                row.update({"served base": b, "applied p5": p5, "applied p50": p50, "applied p95": p95,
                            "applied p50 vs base %": 100 * (p50 / b - 1) if np.isfinite(b) and b else np.nan})
                if lookback:
                    share = beyond_window(a, lookback)
                    row.update({"applied > lookback, % of windows": share,
                                "beyond window": BEYOND_MARK if share > 0 else ""})
        rows[c] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    if len(out):
        out = out.sort_values("change %", key=np.abs, ascending=False, na_position="last")
    out.attrs.update(change_from=source or "epoch 1", n_changes=n_changes)
    return out


def indicator_summary(data, config=None, *, start=None, applied=None) -> pd.DataFrame:
    """One row per learned period (index = the metrics name), sorted by |change %|.

    Columns: readable ``indicator`` name; ``start`` (see the module docstring; absent when unknown);
    ``after epoch 1``, ``last``, ``min`` / ``max`` (start included); ``change %`` from the start
    (from the end of epoch 1 when no start is known - ``df.attrs["change_from"]`` says which);
    ``slope %/epoch (last 5)``; with a config, ``headroom %`` to the nearer clip bound and
    ``near bound`` (within 5%); ``CV``; ``corr with val loss`` (levels, the old notebook's statistic,
    mostly a shared trend with training time), ``r with epoch`` and ``r of changes`` (epoch-to-epoch
    changes of the period against those of val loss: the one not driven by the shared trend).
    Correlations are NaN below 8 epochs. With ``applied`` (see :func:`applied_periods`): the served
    base period and the 5 / 50 / 95th percentiles of the applied periods; with the config's lookback,
    ``applied > lookback, % of windows`` and ``beyond window`` (:data:`BEYOND_MARK` when some windows'
    applied period is longer than the window: its EWMA has not warmed up there, NT-058).

    Without ``config``, a metrics path uses the run's config.yaml next to it (the same start the
    figure uses when the notebook passes the config).
    """
    df = period_frame(data)
    config = config_for(data, config)
    init, source = find_start(path_of(data), config, start)
    return _summary(df, config, init, source, applied_frame(applied))


# ---------------------------------------------------------------------------------- applied periods
def _resolve_model(obj, normalizer):
    """(functional model, window normaliser or None) from a Predictor, a TrainResult or a Keras model."""
    net, norm = obj, normalizer
    if hasattr(obj, "bundle") and hasattr(obj, "model"):                     # serving.Predictor
        net, norm = obj.model, normalizer or obj.bundle.normalizer
    elif hasattr(obj, "target_scaler") and hasattr(obj, "model"):            # training.TrainResult
        net, norm = obj.model, normalizer or getattr(obj, "normalizer", None)
        if norm is None:
            from neural_trade.data.scaling import WindowNormalizer

            s = float(obj.target_scaler.scale_[0])
            norm = WindowNormalizer("window_relative", s if s > 0 else 1.0)  # as ArtifactBundle.from_result
    return getattr(net, "base_model", None) or net, norm


def _indicator_layer(net):
    try:
        return net.get_layer("learnable_indicators")
    except (ValueError, AttributeError):
        pass
    for layer in getattr(net, "layers", ()):
        if hasattr(layer, "get_learned_parameters") and hasattr(layer, "get_indicator_trainable_variables"):
            return layer
    raise ValueError("the model has no learnable-indicators layer")


def applied_periods(model, windows, *, normalizer=None, block: Optional[str] = None,
                    batch_size: int = 4096) -> pd.DataFrame:
    """The period each window actually gets, per learned period: ``[N windows, n periods]``.

    ``model``: a :class:`~neural_trade.serving.Predictor` (the served weights), a ``TrainResult``
    or a Keras model holding the ``learnable_indicators`` layer. ``windows``: the raw MODEL-INPUT
    windows: close windows ``[N, LOOKBACK]`` for a close-only model, ``[N, LOOKBACK, C]`` for a
    multi-series one (``Config.INPUT_SERIES``, NT-047; ``split_arrays(cfg)[block]["X_model"]`` gives
    either); they are normalised as the model saw them (the predictor's / result's window
    normaliser, or ``normalizer=``). A bare Keras model without ``normalizer=`` takes the windows as
    already normalised. Runs only the meta-adjust Dense on the window mean and max, so it is cheap
    on the CPU.

    Per window and period: the layer's own transform (``LearnableIndicators.applied_period_samples``,
    NT-403), so ``ADAPTIVE_INDICATORS``, ``INDICATOR_BOUND_APPLIED`` and a family's own reporting
    (``MACD_PARAM = "ratio"``: fast = 1 + r (slow - 1)) act as they do in the model; in the default
    setup ``period = 2 / sigmoid(logit + meta_scale * meta_adjust) - 1``. ``attrs``: ``base`` (the
    base periods, meta_adjust = 0, what metrics.jsonl logs), ``n`` windows, ``block`` name,
    ``meta_scale``, ``normalizer`` (the window normaliser's record, ``WindowNormalizer.to_dict``, or
    None: the discovered-indicators view puts its lines in the model's units with it).
    """
    import tensorflow as tf

    net, norm = _resolve_model(model, normalizer)
    layer = _indicator_layer(net)
    X = np.asarray(windows, dtype="float32")
    series = tuple(getattr(getattr(layer, "config", None), "INPUT_SERIES", None) or ["close"])
    multi = len(net.inputs[0].shape) == 3               # the model reads [N, L, C] windows (NT-047)
    if X.ndim == (2 if multi else 1):
        X = X[None, ...]                                 # one window
    if multi and X.ndim != 3:
        raise ValueError(f"this model reads multi-series windows [N, LOOKBACK, {len(series)}] "
                         f"(INPUT_SERIES {list(series)}), got {X.shape}: pass the model-input windows, "
                         "e.g. split_arrays(cfg)[block]['X_model'], not the close windows")
    if not multi and X.ndim != 2:
        raise ValueError(f"this model reads close windows [N, LOOKBACK], got {X.shape}")
    last_close = X[:, -1] if X.ndim == 2 else X[:, -1, series.index("close")]
    Xn = norm.transform(X, last_close) if norm is not None else X
    meta = tf.keras.Model(net.inputs, layer.input[1])
    adj = np.asarray(meta.predict(Xn, batch_size=int(batch_size), verbose=0), dtype="float32")
    base = {k: float(v) for k, v in layer.get_learned_parameters().items()}
    n_logits = len(layer.get_indicator_trainable_variables())
    if adj.ndim != 2 or adj.shape[1] != n_logits:
        raise ValueError(f"meta_adjust has {adj.shape[-1]} columns for {n_logits} learned logits")
    # NT-403: the layer's own transform. The old copy here ignored ADAPTIVE_INDICATORS and INDICATOR_BOUND_APPLIED
    # and paired the logits with the reported names by position, which MACD_PARAM "ratio" breaks (logits slow,
    # ratio, signal; reported fast, slow, signal).
    samples = layer.applied_period_samples(tf.constant(adj, dtype=tf.float32))
    cols = [k for k in base if k in samples] + [k for k in samples if k not in base]
    out = pd.DataFrame({k: np.asarray(samples[k], dtype="float32").reshape(-1) for k in cols})
    to_dict = getattr(norm, "to_dict", None)
    out.attrs.update(base=base, n=int(len(out)), block=block or "input",
                     meta_scale=float(getattr(layer, "meta_scale", 0.5)),
                     normalizer=to_dict() if callable(to_dict) else None)
    return out


def served_epoch(df, cols, x, app) -> Optional[float]:
    """The logged epoch whose base periods equal the applied frame's base (the served weights)."""
    base = (app.attrs.get("base") or {}) if app is not None else {}
    common = [c for c in cols if c in base and base[c]]
    if not common:
        return None
    b = np.array([base[c] for c in common], float)
    vals = np.column_stack([numeric(df[c]) for c in common])
    rel = np.nanmax(np.abs(vals - b) / np.abs(b), axis=1)
    rel = np.where(np.isfinite(rel), rel, np.inf)
    # The closest epoch, and the first of equal ones: EarlyStopping restores the best weights before the last epoch is
    # logged, so that row repeats the served epoch's periods (NT-502).
    i = int(np.argmin(rel)) if len(rel) else 0
    return float(x[i]) if len(rel) and rel[i] < 1e-3 else None


def status_epoch(path: Optional[Path]) -> Optional[float]:
    """The served epoch (1-based) from the run's status.json next to metrics.jsonl, or None."""
    if path is None:
        return None
    f = path.with_name("status.json")
    try:
        e = json.loads(f.read_text(encoding="utf-8")).get("weights_epoch")
        return float(e) if e is not None else None
    except (OSError, ValueError, AttributeError, TypeError):
        return None


# ---------------------------------------------------------------------------------- figure helpers
def log_ticks(lo: float, hi: float, px: float, min_px: float = 20.0):
    """Tick values for a log axis spanning [lo, hi] over ``px`` pixels, at least ``min_px`` apart
    (explicit ticks: Plotly's own minor labels read '2' for 20 on short ranges)."""
    per_dec = px / max(math.log10(hi) - math.log10(lo), 1e-9)
    chosen = []
    for t in list(_TICKS_1) + list(_TICKS_2):
        if lo <= t <= hi and all(abs(math.log10(t) - math.log10(c)) * per_dec >= min_px for c in chosen):
            chosen.append(t)
    if len(chosen) < 2:
        chosen = sorted(set(chosen) | {float(f"{v:.2g}") for v in np.geomspace(lo * 1.02, hi / 1.02, 3)})
    return sorted(chosen)


def log_range(lo: float, hi: float, px: float, above=(), below=(), pad_px: float = 8.0) -> Tuple[float, float]:
    """log10 range of a log axis ``px`` high that shows [lo, hi] with ``pad_px`` to spare (markers are
    not cut at the edges) and keeps ``(value, px)`` free above each value of ``above`` / below each
    of ``below`` (room for a reference line's label)."""
    top = [(math.log10(hi), pad_px)] + [(math.log10(v), p) for v, p in above]
    bot = [(math.log10(lo), pad_px)] + [(math.log10(v), p) for v, p in below]
    a, b = min(t for t, _ in bot), max(t for t, _ in top)
    if b - a < 1e-3:                            # a flat panel: show about a factor of 1.3 around it
        a, b = a - 0.06, b + 0.06
    for _ in range(30):                         # fixed point: the pads are a share of the range they widen
        per_dec = max(px, 60.0) / (b - a)
        a = min(t - p / per_dec for t, p in bot)
        b = max(t + p / per_dec for t, p in top)
    return a, b


def epoch_ticks(last: int, with_start: bool):
    """Epoch ticks 1, step, 2*step ... (plus the last epoch) and 'start' at 0."""
    vals = []
    if last >= 1:
        step = next((s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500) if last / s <= 7), 1000)
        vals = sorted(({1} if step == 1 or not with_start else set()) | set(range(step, last + 1, step))) or [last]
        if last - vals[-1] >= step / 2:
            vals.append(last)
    return ([0] if with_start else []) + vals, (["start"] if with_start else []) + [str(v) for v in vals]


def _panel_px(fig, row, col, height, margin_tb):
    yd = fig.get_subplot(row, col).yaxis.domain
    return (yd[1] - yd[0]) * max(height - margin_tb, 100)


# ---------------------------------------------------------------------------------- the figure
_GRID = {"ma_period_": (1, 1), "macd_": (1, 2), "rsi_period_": (2, 1), "bb_period_": (2, 2)}
_LEGEND = {"ma_period_": "legend2", "macd_": "legend3", "rsi_period_": "legend4", "bb_period_": "legend5"}
_CORR_TITLE = "r with val loss"


def _strip(last_x: float) -> Tuple[float, Dict[Optional[str], float], float]:
    """The applied-median strip right of the last epoch: (left edge, x of each MACD role's column,
    right end of the axis). It scales with the epoch count, so the columns stay apart on long runs."""
    u = max(1.0, last_x / 20.0)
    xs = {"fast": last_x + 0.9 * u, "slow": last_x + 1.7 * u, "signal": last_x + 2.5 * u}
    xs[None] = xs["slow"]                       # MA / RSI / BB: one column, in the middle
    return last_x + 0.45 * u, xs, last_x + 3.0 * u


def _near_bound_flags(summary, fcols) -> Dict[str, list]:
    """{'ceiling' | 'floor': [(label, % of the bound)]} for the base periods within 5% of a clip bound."""
    out: Dict[str, list] = {}
    if "near bound" not in summary.columns:
        return out
    for c in fcols:
        where = summary.at[c, "near bound"] if c in summary.index else ""
        if where:
            out.setdefault(where, []).append((summary.at[c, "indicator"], float(summary.at[c, "last"])))
    return out


def indicator_evolution(data, config=None, *, height: Optional[int] = None, start=None, applied=None,
                        title: Optional[str] = None, **_):
    """Base periods over training (log scale), change from the start, correlation with val loss.

    ``config`` gives the configured start, the clip bounds and the lookback (without it, a metrics
    path uses the run's config.yaml next to it). ``start``: explicit start periods ({name: period}).
    ``applied``: the :func:`applied_periods` of the served model on some windows; adds each period's
    median applied period as a diamond in a strip right of the last epoch (MACD: one column and one
    diamond shape per role).
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    df = period_frame(data)
    config = config_for(data, config)
    cols = sorted(_period_cols(df), key=order_key)
    init, source = find_start(path_of(data), config, start)
    app = applied_frame(applied)
    summary = _summary(df, config, init, source, app)
    x = epoch_numbers(df)
    n = len(x)
    last_x = float(x[-1]) if n else 0.0
    height = int(height or 1216)
    margin_t, margin_b = 206, 70                  # four subtitle lines, the figure-wide keys, the first panels' headings
    lo_b, hi_b = clip_bounds(config)
    lookback = getattr(config, "LOOKBACK", None) if config is not None else None
    served = served_epoch(df, cols, x, app)
    diamonds = app is not None and served is not None
    recorded = status_epoch(path_of(data)) if app is None else None    # without applied periods: the run's own record
    strip_lo, strip_x, strip_hi = _strip(last_x)
    u = max(1.0, last_x / 20.0)
    x_lo = -0.6 * u if init else 1 - 0.6 * u
    x_hi = strip_hi if diamonds else last_x + 0.6 * u
    start_word = {"config": "configured start", "logged": "recorded start", "warm": "recorded start",
                  "given": "start"}.get(source, "end of epoch 1")
    change_title = f"Change of each base period, {start_word} to epoch {int(last_x) if n else '?'} (%)"
    titles = (PANEL_TITLES["ma_period_"], PANEL_TITLES["macd_"], PANEL_TITLES["rsi_period_"],
              PANEL_TITLES["bb_period_"], change_title, _CORR_TITLE)
    fig = make_subplots(rows=3, cols=2, subplot_titles=titles, row_heights=[0.28, 0.28, 0.44],
                        vertical_spacing=0.085, horizontal_spacing=0.1)

    used_bounds = any_beyond = False
    has_rsi = any(parse_name(c)[0] == "rsi_period_" for c in cols)
    for prefix, (r, k) in _GRID.items():
        fcols = [c for c in cols if parse_name(c)[0] == prefix]
        if not fcols:
            continue
        legend_id = _LEGEND[prefix]
        span, base_span = [], []
        for c in fcols:
            _, idx, role = parse_name(c)
            color = COPY_COLORS[idx % 3]
            v = T.positive(numeric(df[c]))
            s0 = init.get(c)
            has0 = s0 is not None and np.isfinite(s0) and s0 > 0
            xs = ([0.0] if has0 else []) + [float(e) for e in x]
            ys = np.concatenate([[s0] if has0 else [], v]).astype("float32")
            span.extend(ys[np.isfinite(ys)].tolist())
            base_span.extend(ys[np.isfinite(ys)].tolist())
            text = ([start_word] if has0 else []) + [f"epoch {int(e)}" for e in x]
            symbols = (["circle-open"] if has0 else []) + ["circle"] * n
            sizes = ([10] if has0 else []) + [5 if n <= 40 else 0] * n
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines+markers", name=_copy_name(prefix, idx, init), legend=legend_id,
                legendgroup=f"{prefix}{idx}", showlegend=role in (None, "fast"),
                line=dict(color=color, width=2, dash=MACD_DASH.get(role, "solid")),
                marker=dict(symbol=symbols, size=sizes, color=color, line=dict(color=color, width=1.5)),
                text=text, hovertemplate=f"{label(c)} base period<br>%{{text}}: %{{y:.2f}} bars<extra></extra>"),
                r, k)
        if diamonds:
            dc = [c for c in fcols if c in app.columns]
            vals = [app[c].to_numpy(float) for c in dc]
            p50 = [float(np.nanmedian(v)) for v in vals]
            q = [np.nanpercentile(v, [5, 95]) for v in vals]
            roles = [parse_name(c)[2] for c in dc]
            span.extend(p50)
            n_app, blk = app.attrs.get("n", len(app)), app.attrs.get("block", "input")
            fig.add_vrect(x0=strip_lo, x1=x_hi, fillcolor=STRIP_FILL, line_width=0, layer="below", row=r, col=k)
            fig.add_trace(go.Scatter(
                x=[strip_x[ro] for ro in roles], y=np.asarray(p50, "float32"), mode="markers", showlegend=False,
                legendgroup="applied", name="applied median",
                marker=dict(symbol=[ROLE_SYMBOL[ro] for ro in roles], size=11, color=[COPY_COLORS[parse_name(c)[1] % 3]
                                                                                        for c in dc],
                            line=dict(color=T.PAPER, width=1)),
                text=[f"{label(c)}: median applied period {m:.2f} bars (5-95%: {a:.1f}-{b:.1f}) over "
                      f"{n_app:,} {blk} windows<br>served weights (epoch {int(served)}): base "
                      f"{app.attrs['base'].get(c, np.nan):.2f} bars" for c, m, (a, b) in zip(dc, p50, q)],
                hovertemplate="%{text}<extra></extra>"), r, k)
            # NT-058: the copies applied beyond the window in some windows, one mark per strip column
            hits: Dict[Optional[str], List[str]] = {}
            for c, v in zip(dc, vals):
                share = beyond_window(v, lookback)
                if share > 0:
                    hits.setdefault(parse_name(c)[2], []).append(f"{label(c)} in {share_text(share)}")
            if hits:
                any_beyond = True
                span.append(float(lookback))
                fig.add_trace(go.Scatter(x=[strip_lo, x_hi], y=[float(lookback)] * 2, mode="lines", showlegend=False,
                                         legendgroup="beyond", name="window", hoverinfo="skip", line=WINDOW_LINE),
                              r, k)
                fig.add_trace(go.Scatter(
                    x=[strip_x[ro] + 0.3 * u for ro in hits], y=np.full(len(hits), float(lookback), "float32"),
                    mode="markers", showlegend=False, legendgroup="beyond", name="applied > window",
                    marker=BEYOND_WINDOW,
                    text=[f"applied period longer than the {lookback:g}-bar window (not warmed up): "
                          + ", ".join(h) + f" of the {n_app:,} {blk} windows" for h in hits.values()],
                    hovertemplate="%{text}<extra></extra>"), r, k)
        # clip bounds of the BASE period (the applied periods are not clipped): drawn only when the
        # panel's base periods come near one, over the epochs only; the label names any base period
        # that ends within 5% of it
        pmin, pmax = (min(base_span), max(base_span)) if base_span else (1.0, 10.0)
        flags = _near_bound_flags(summary, fcols)
        room = {"ceiling": [], "floor": []}         # (bound, px) kept free above / below a bound for its label
        for bound, near, word in ((hi_b, pmax >= 0.8 * hi_b if hi_b else False, "ceiling"),
                                  (lo_b, pmin <= 1.5 * lo_b if lo_b else False, "floor")):
            if not near:
                continue
            used_bounds = True
            room[word].append((bound, 19.0))
            fig.add_trace(go.Scatter(x=[x_lo, last_x + 0.3 * u], y=[bound, bound], mode="lines", showlegend=False,
                                     legendgroup="bound", name=f"clip {word}", hoverinfo="skip",
                                     line=dict(color=T.NEUTRAL, width=1, dash="dash")), r, k)
            what = f"clip {word} {bound:g} bars" + (" = lookback" if lookback and bound == lookback else "")
            hits = flags.get(word, [])
            if hits:
                what += " · " + ", ".join(f"{lab} ends at {100 * v / bound:.0f}%" for lab, v in hits) + " of it"
            xr, yr = _axis_refs(fig, r, k)
            # in the free band beyond the bound (no base period passes a bound; the applied diamonds sit
            # in the strip, right of the label's end), on the panel colour so a served-epoch line
            # crossing it does not strike through the text
            fig.add_annotation(x=last_x, y=math.log10(bound), xref=xr, yref=yr, text=what, showarrow=False,
                               xanchor="right", yanchor="bottom" if word == "ceiling" else "top",
                               yshift=2 if word == "ceiling" else -2, bgcolor=T.SURFACE, borderpad=1,
                               font=dict(size=10, color=T.INK if hits else T.MUTED))
        px = _panel_px(fig, r, k, height, margin_t + margin_b)
        lo_v, hi_v = (min(span), max(span)) if span else (1.0, 10.0)
        lo_l, hi_l = log_range(lo_v, hi_v, px, room["ceiling"], room["floor"])
        ticks = log_ticks(10 ** lo_l, 10 ** hi_l, px)
        fig.update_yaxes(type="log", range=[lo_l, hi_l], tickvals=ticks,
                         ticktext=[f"{t:g}" for t in ticks], title_text="base period, bars (log)", row=r, col=k)
        tv, tt = epoch_ticks(int(last_x), bool(init))
        fig.update_xaxes(range=[x_lo, x_hi], tickvals=tv, ticktext=tt, title_text="epoch", title_standoff=4,
                         row=r, col=k)
        if served is not None and served != last_x:
            fig.add_vline(x=served, line=SERVED_LINE, row=r, col=k)

    order = summary.dropna(subset=["change %"]).sort_values("change %") if len(summary) else summary
    labels = order["indicator"].tolist() if len(order) else []
    _change_panel(fig, go, order, labels, init)
    _corr_panel(fig, go, summary, order, labels)

    # figure-wide keys (the per-copy keys head each family panel); legend-only traces, parked on the
    # change panel's axes so they never make an empty family panel look drawn
    keys = []
    if init and cols:
        keys.append(go.Scatter(mode="markers", name=_START_TEXT[source], legendgroup="start",
                               marker=dict(symbol="circle-open", size=10, color=T.INK_2, line=dict(width=1.5))))
    if any(parse_name(c)[0] == "macd_" for c in cols):
        for role in MACD_ROLES:                 # the line dash and the applied diamond of each MACD role
            keys.append(go.Scatter(mode="lines+markers" if diamonds else "lines", name=f"MACD {role}",
                                   legendgroup=f"role-{role}", line=dict(color=T.INK_2, width=2, dash=MACD_DASH[role]),
                                   marker=dict(symbol=ROLE_SYMBOL[role], size=11, color=T.INK_2)))
    if diamonds:
        keys.append(go.Scatter(mode="markers", legendgroup="applied",
                               marker=dict(symbol="diamond", size=11, color=T.INK_2),
                               name=f"median applied period, epoch {int(served)} weights, "
                                    f"{app.attrs.get('n', len(app)):,} {app.attrs.get('block', 'input')} windows"))
    if any_beyond:
        keys.append(go.Scatter(mode="lines+markers", name=f"applied > the {lookback:g}-bar window in some windows",
                               legendgroup="beyond", line=WINDOW_LINE, marker=BEYOND_WINDOW))
    if served is not None and served != last_x:
        keys.append(go.Scatter(mode="lines", name=f"served weights (epoch {int(served)})", legendgroup="served",
                               line=SERVED_LINE))
    if used_bounds:
        keys.append(go.Scatter(mode="lines", name="clip bound (base periods)", legendgroup="bound",
                               line=dict(color=T.NEUTRAL, width=1, dash="dash")))
    for key in keys:
        key.update(x=[None], y=[None], hoverinfo="skip")
        fig.add_trace(key, 3, 1)

    _notes(fig, {(r, k): "not in this log" for (r, k) in _GRID.values()} | {
        (3, 1): "no learned periods in this log",
        (3, 2): f"needs {MIN_EPOCHS_FOR_CORR}+ epochs with val loss" if cols else "no learned periods in this log"})
    T.apply(fig, title=title or "Learned indicator periods (base values)", height=height,
            subtitle=_subtitle(n, served, app, last_x, lookback if any_beyond else None, has_rsi, recorded))
    for prefix, (r, k) in _GRID.items():
        if any(parse_name(c)[0] == prefix for c in cols):
            T.panel_legend(fig, _LEGEND[prefix], r, k, PANEL_TITLES[prefix])
    if any(getattr(t, "legend", None) == "legend6" for t in fig.data):
        T.panel_legend(fig, "legend6", 3, 2, _CORR_TITLE)
    xd = fig.get_subplot(3, 1).xaxis.domain                  # the change panel has no keys: same heading style
    for a in fig.layout.annotations or ():
        if a.text == change_title:
            a.update(text=f"<b>{change_title}</b>", x=xd[0], xanchor="left", font=dict(size=12, color=T.INK_2))
    plot_px = max(height - margin_t - margin_b, 100)
    # the figure-wide legend draws keys at their trace sizes, with room for the MACD dash patterns
    # either side of the role's diamond
    fig.update_layout(margin=dict(t=margin_t, b=margin_b, r=24), barmode="overlay",
                      legend=dict(y=1 + 50 / plot_px, yanchor="bottom", x=0, xanchor="left", itemsizing="trace",
                                  itemwidth=44))
    return fig


def indicator_family_periods(data, config=None, *, applied=None, start=None, title: Optional[str] = None):
    """One panel per family whose periods are in the log, including families beyond the original four.

    The 3x2 ``indicator_evolution`` figure is unchanged. This figure is the rest of the acceptance:
    every logged ``period/<learned_name>`` is drawn. Copies use ``COPY_COLORS``. A second parameter
    of the same copy (MACD fast/slow/signal, Keltner period and atr_period) is a second dash and
    one legend entry per copy. A registered family with no column is named in the subtitle, not
    given an empty panel.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    df = period_frame(data)
    config = config_for(data, config)
    cols = family_columns(df)
    init, _source = find_start(path_of(data), config, start)
    x = epoch_numbers(df)
    grouped: Dict[str, List[str]] = {}
    for c in cols:
        fam, _idx, _role = parse_family_name(c)
        grouped.setdefault(fam, []).append(c)
    if not grouped:
        fig = make_subplots(rows=1, cols=1, subplot_titles=("Learned periods",))
        T.apply(fig, title=title or "Learned indicator periods, every family", height=280,
                subtitle="no learned periods in this log")
        T.note_on_empty(fig, "no learned periods in this log")
        return fig
    order = [f for f in _registry_family_order() if f in grouped]
    order += [f for f in sorted(grouped) if f not in order]
    # NT-058: right of the last epoch, each copy's median applied period over the block's windows (served weights),
    # and a flag where the applied period is longer than the window in some windows
    app = applied_frame(applied)
    if app is not None and not app.attrs.get("base"):
        app = None
    served = served_epoch(df, cols, x, app) if app is not None and len(x) else None
    strip = app is not None and served is not None
    lookback = getattr(config, "LOOKBACK", None) if config is not None else None
    last_x = float(x[-1]) if len(x) else 0.0
    u = max(1.0, last_x / 20.0)
    strip_lo = last_x + 0.45 * u
    any_beyond = False

    n = len(order)
    margin_t, margin_b = 96, 36
    row_px = 188
    height = margin_t + margin_b + n * row_px
    # make_subplots rejects vertical_spacing on a single row.
    spacing = {} if n == 1 else {"vertical_spacing": min(0.04, 0.6 / (n - 1))}
    fig = make_subplots(rows=n, cols=1, subplot_titles=[_family_title(f) for f in order], **spacing)
    for r, fam in enumerate(order, start=1):
        fcols = sorted(grouped[fam], key=lambda c: (parse_family_name(c)[1], parse_family_name(c)[2] or ""))
        roles = []
        for c in fcols:
            role = parse_family_name(c)[2]
            if role not in roles:
                roles.append(role)
        shown = set()
        row_beyond = False
        span: List[float] = []                      # every value the panel draws: its log axis shows them all
        for c in fcols:
            _fam, idx, role = parse_family_name(c)
            color = COPY_COLORS[idx % 3]
            role_i = roles.index(role)
            dash = "solid" if role is None else (MACD_DASH.get(role) or _ROLE_DASH[role_i % len(_ROLE_DASH)])
            y = T.positive(numeric(df[c]))
            span += [float(v) for v in np.asarray(y, float) if np.isfinite(v) and v > 0]
            show = idx not in shown
            shown.add(idx)
            hover = (f"{fam} #{idx}" + (f" {role}" if role else "")
                     + "<br>epoch %{x}: %{y:.2f} bars<extra></extra>")
            fig.add_trace(go.Scatter(
                x=x, y=y, mode="lines+markers", name=f"#{idx}", legend=f"legend{r + 1}",
                legendgroup=f"{fam}-{idx}", showlegend=show,
                line=dict(color=color, width=2, dash=dash),
                marker=dict(size=5, color=color),
                hovertemplate=hover,
            ), row=r, col=1)
            s0 = init.get(c)
            if s0 is not None and np.isfinite(s0) and s0 > 0 and len(x):
                span.append(float(s0))
                fig.add_trace(go.Scatter(
                    x=[float(x[0]), float(x[-1])], y=[s0, s0], mode="lines", showlegend=False,
                    legend=f"legend{r + 1}", line=dict(color=color, width=1, dash="6px,4px"),
                    hovertemplate=f"textbook {s0:.2f} bars<extra></extra>",
                ), row=r, col=1)
            if strip and c in app.columns:
                a = app[c].to_numpy(float)
                a = a[np.isfinite(a) & (a > 0)]
                if len(a):
                    q5, q50, q95 = np.percentile(a, [5, 50, 95])
                    span.append(float(q50))
                    xk = last_x + u * (1.0 + 0.9 * idx + 0.28 * role_i)
                    share = beyond_window(a, lookback)
                    b = float((app.attrs.get("base") or {}).get(c, np.nan))
                    what = f"{display_name(fam)} #{idx}" + (f" {role}" if role else "")
                    text = (f"{what}: median applied period {q50:.2f} bars (5-95%: {q5:.1f}-{q95:.1f}) over "
                            f"{len(a):,} {app.attrs.get('block', 'input')} windows<br>served weights (epoch "
                            f"{int(served)}): base {b:.2f} bars"
                            + (f"<br>longer than the {lookback:g}-bar window in {share_text(share)} of them "
                               "(not warmed up)" if share > 0 else ""))
                    fig.add_trace(go.Scatter(
                        x=[xk], y=np.asarray([q50], "float32"), mode="markers", showlegend=False,
                        legend=f"legend{r + 1}", legendgroup=f"{fam}-{idx}", name="applied median",
                        marker=dict(symbol=_ROLE_SYMBOLS[role_i % len(_ROLE_SYMBOLS)], size=10, color=color,
                                    line=dict(color=T.PAPER, width=1)),
                        text=[text], hovertemplate="%{text}<extra></extra>"), row=r, col=1)
                    if share > 0:
                        any_beyond = row_beyond = True
                        span.append(float(lookback))
                        fig.add_trace(go.Scatter(
                            x=[xk], y=np.asarray([lookback], "float32"), mode="markers", showlegend=False,
                            legend=f"legend{r + 1}", legendgroup=f"{fam}-{idx}", name="applied > window",
                            marker=BEYOND_WINDOW, text=[text], hovertemplate="%{text}<extra></extra>"),
                            row=r, col=1)
        if strip:
            n_cols = max(parse_family_name(c)[1] for c in fcols) + 1
            hi = last_x + u * (1.0 + 0.9 * (n_cols - 1) + 0.28 * (len(roles) - 1) + 0.55)
            fig.add_vrect(x0=strip_lo, x1=hi, fillcolor=STRIP_FILL, line_width=0, layer="below", row=r, col=1)
            if row_beyond:
                fig.add_trace(go.Scatter(x=[strip_lo, hi], y=[float(lookback)] * 2, mode="lines", showlegend=False,
                                         legend=f"legend{r + 1}", name="window", hoverinfo="skip", line=WINDOW_LINE),
                              row=r, col=1)
            if served != last_x:
                fig.add_vline(x=served, line=SERVED_LINE, row=r, col=1)
            # the epoch ticks stop at the last epoch; the strip carries its own label (no epoch is drawn there)
            tv, tt = epoch_ticks(int(last_x), False)
            fig.update_xaxes(range=[float(x[0]) - 0.6 * u, hi], tickvals=tv + [(strip_lo + hi) / 2],
                             ticktext=tt + ["applied"], row=r, col=1)
        T.panel_legend(fig, f"legend{r + 1}", r, 1, _family_title(fam))
        # explicit log ticks at least 20 px apart: Plotly's own minor labels read '2' for 20 on a short panel
        px = _panel_px(fig, r, 1, height, margin_t + margin_b)
        lo_l, hi_l = log_range(*((min(span), max(span)) if span else (1.0, 10.0)), px)
        ticks = log_ticks(10 ** lo_l, 10 ** hi_l, px)
        fig.update_yaxes(type="log", range=[lo_l, hi_l], tickvals=ticks, ticktext=[f"{v:g}" for v in ticks],
                         row=r, col=1)
    configured = configured_periods(config) if config is not None else {}
    missing = []
    for name in configured:
        fam, _, _ = parse_family_name(name)
        if fam and fam not in grouped and fam not in missing:
            missing.append(fam)
    lines = [f"{len(x)} epochs" + (". Not in this log: " + ", ".join(missing) if missing else "")]
    if strip:
        lines.append(f"right of the last epoch: each copy's median applied period over {len(app):,} "
                     f"{app.attrs.get('block', 'input')} windows (served weights, epoch {int(served)}), "
                     "beside its base period (the line)")
    elif app is not None and len(x):
        lines.append("the applied periods' base matches no logged epoch, so they are not drawn")
    notes = ([f"{BEYOND_MARK} = applied longer than the {lookback:g}-bar window in some windows: the EWMA has not "
              "warmed up there"] if any_beyond else []) + ([RSI_NOTE] if "rsi" in grouped else [])
    if notes:
        lines.append(" · ".join(notes))
    # the first panel's heading is two lines high (T.panel_legend, NT-023): margin_t holds the title, one subtitle line
    # and that heading, and each further subtitle line adds its own height
    extra = 20 * (len(lines) - 1)
    T.apply(fig, title=title or "Learned indicator periods, every family", height=height + extra,
            subtitle="<br>".join(lines))
    fig.update_layout(margin=dict(t=margin_t + extra, b=margin_b))
    return fig


def _notes(fig, texts):
    """A panel-specific note in the middle of every panel that has no trace."""
    empty = set(T.empty_panels(fig))
    for (r, k), text in texts.items():
        sp = fig.get_subplot(r, k)
        if "y" + sp.yaxis.plotly_name[5:] in empty:
            xd, yd = sp.xaxis.domain, sp.yaxis.domain
            fig.add_annotation(x=(xd[0] + xd[1]) / 2, y=(yd[0] + yd[1]) / 2, xref="paper", yref="paper",
                               text=text, showarrow=False, font=dict(color=T.MUTED, size=12))


def _copy_name(prefix, idx, init) -> str:
    """A copy's key in its panel heading: '#0: 5', MACD '#0: 12/26/9' (copy, then its start)."""
    if prefix == "macd_":
        vals = [init.get(f"macd_{idx}_{r}") for r in MACD_ROLES]
        if all(v is not None and np.isfinite(v) for v in vals):
            return f"#{idx}: {'/'.join(_fmt(v) for v in vals)}"
        return f"#{idx}"
    s0 = init.get(f"{prefix}{idx}")
    return f"#{idx}: {_fmt(s0)}" if s0 is not None and np.isfinite(s0) else f"#{idx}"


def _axis_refs(fig, r, k):
    sp = fig.get_subplot(r, k)
    return sp.xaxis.plotly_name.replace("axis", ""), sp.yaxis.plotly_name.replace("axis", "")


def _text_px(s: str, size: float = 10.0) -> float:
    """Rough rendered width of a short label (digits and letters ~0.56 em, an arrow ~1 em)."""
    return size * (0.56 * len(s) + 0.45 * s.count("→"))


def _outside_text_room(texts, lo0, hi0, panel_px=MIN_PANEL_PX):
    """(left pad, right pad) in data units so every outside bar label fits inside the panel at
    ``panel_px`` wide: a label of w px needs w / panel_px of the axis span past its bar's end."""
    span = max(hi0 - lo0, 1.0)
    a = b = 0.04 * span
    for _ in range(40):                          # fixed point: the pads widen the span they are a share of
        w = span + a + b
        a = max([0.04 * span] + [min(0.4, (_text_px(t) + 10) / panel_px) * w - (hi0 - v) for v, t in texts if v >= 0])
        b = max([0.04 * span] + [min(0.4, (_text_px(t) + 10) / panel_px) * w - (v - lo0) for v, t in texts if v < 0])
    return b, a


def _change_panel(fig, go, order, labels, init):
    if not len(order):
        return
    ch = order["change %"].to_numpy(float)
    texts = []
    for (c, row), v in zip(order.iterrows(), ch):
        s0 = row.get("start", np.nan) if init else np.nan
        frm = s0 if np.isfinite(s0) else row["after epoch 1"]
        txt = f"{_bars(frm)} → {_bars(row['last'])}"
        where = row.get("near bound") or ""
        if where:
            txt += f" at {where}"
        texts.append((float(v), txt))
        fig.add_trace(go.Bar(
            x=[float(v)], y=[row["indicator"]], orientation="h", name=c, showlegend=False,
            marker=dict(color=CHANGE_COLOR), text=[txt], textposition="outside", cliponaxis=False,
            textfont=dict(size=10, color=T.INK_2),
            hovertemplate=f"{row['indicator']} ({c})<br>{frm:.2f} → {row['last']:.2f} bars"
                          + (f" (within 5% of the clip {where})" if where else "")
                          + "<br>change %{x:>+.1f}%<extra></extra>"), 3, 1)
    lo0, hi0 = min(0.0, float(np.nanmin(ch))), max(0.0, float(np.nanmax(ch)))
    pad_lo, pad_hi = _outside_text_room(texts, lo0, hi0)
    fig.add_vline(x=0, line=dict(color=T.NEUTRAL, width=1), row=3, col=1)
    fig.update_xaxes(range=[lo0 - pad_lo, hi0 + pad_hi], title_text="% change of the base period", ticksuffix="%",
                     row=3, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=labels, row=3, col=1)


def _corr_panel(fig, go, summary, order, labels):
    """Bars: r of epoch-to-epoch changes (period vs val loss) against the no-relation band.
    Hollow circles: r of the levels, which mostly repeats the shared trend with training time."""
    if not len(order) or "r of changes" not in order.columns:
        return None, 0
    m = int(summary.attrs.get("n_changes", 0))
    rc = order["r of changes"].to_numpy(float)
    lev = order["corr with val loss"].to_numpy(float)
    labs = np.asarray(labels, dtype=object)
    if not np.isfinite(rc).any() and not np.isfinite(lev).any():
        return None, m
    # r units, not Fisher z (19 changes: 0.45, not 0.49; 7 changes: 0.75, not 0.98): bars, shading and title
    band = S.corr_null_r(m)
    inside = np.isfinite(rc) & (np.abs(rc) <= band)
    outside = np.isfinite(rc) & ~inside
    for sel, name, color in ((inside, "Δ in noise", WITHIN_NOISE_COLOR),
                             (outside, "Δ beyond noise", BEYOND_NOISE_COLOR)):
        if sel.any():
            fig.add_trace(go.Bar(x=rc[sel].astype("float32"), y=labs[sel].tolist(), orientation="h", name=name,
                                 legend="legend6", legendgroup=name, marker=dict(color=color),
                                 hovertemplate="%{y}: r of epoch-to-epoch changes = %{x:>+.2f}<extra></extra>"),
                          3, 2)
    if np.isfinite(lev).any():
        ok = np.isfinite(lev)
        fig.add_trace(go.Scatter(x=lev[ok].astype("float32"), y=labs[ok].tolist(), mode="markers",
                                 name="levels (shared trend)", legend="legend6",
                                 marker=dict(symbol="circle-open", size=9, color=T.INK, line=dict(width=1.5)),
                                 hovertemplate="%{y}: r of levels = %{x:>+.2f} (mostly the trend both share with "
                                               "training time)<extra></extra>"), 3, 2)
    fig.add_vrect(x0=-band, x1=band, fillcolor=T.rgba(T.NEUTRAL, 0.16), line_width=0, layer="below", row=3, col=2)
    fig.add_vline(x=0, line=dict(color=T.NEUTRAL, width=1), row=3, col=2)
    fig.update_xaxes(range=[-1.05, 1.05], row=3, col=2,
                     title_text=f"Pearson r across epochs · bars: epoch-to-epoch changes (Δ) · ○: levels<br>"
                                f"shaded ±{band:.2f} = no relation at 95% ({m} epoch-to-epoch changes)")
    fig.update_yaxes(categoryorder="array", categoryarray=labels, row=3, col=2)
    return band, m


def _subtitle(n, served, app, last_x, beyond=None, rsi=False, recorded=None) -> str:
    line1 = ("Base period = the trainable logit alone (meta_adjust = 0); the model shifts each window's logit "
             "by 0.5·tanh(Dense(mean, max of the window)),")
    shift = "so the period it applies differs per window (about ×0.6 to ×1.6)"
    if app is not None and served is not None:
        line2 = (f"{shift}: ◆ = median applied period, served weights = epoch {int(served)}"
                 + (" (the last)" if served == last_x else "") + ", in the strip right of the last epoch")
    elif app is not None:
        line2 = f"{shift}; the applied periods' base matches no logged epoch, so they are not drawn"
    else:
        line2 = f"{shift}: see the applied-periods figure"
        if recorded is not None:                     # status.json weights_epoch (NT-502)
            line2 += f" · served weights = epoch {int(recorded)}" + (" (the last)" if recorded == last_x else "")
    line3 = (f"{n} epochs · colour = copy #0 / #1 / #2 inside a family (not linked across families); "
             "key = copy: start · log scale: equal slope = equal % change")
    notes = ([f"{BEYOND_MARK} = applied longer than the {beyond:g}-bar window in some windows: the EWMA has not "
              "warmed up there"] if beyond else []) + ([RSI_NOTE] if rsi else [])
    return "<br>".join((line1, line2, line3) + ((" · ".join(notes),) if notes else ()))


# ---------------------------------------------------------------------------------- applied figure
def indicator_applied_periods(data, config=None, *, metrics=None, start=None, height: Optional[int] = None,
                              title: Optional[str] = None):
    """Base period against the periods the model applies, one row per learned period.

    ``data``: :func:`applied_periods` output (its ``attrs["base"]`` gives the served base periods).
    ``config``: the configured start and the lookback / clip reference lines (without it, the run's
    config.yaml next to ``metrics``). ``metrics``: the run's metrics.jsonl path, so a recorded
    ``period_init.json`` start is used; ``start``: explicit starts.
    """
    import plotly.graph_objects as go

    app = applied_frame(data)
    names = sorted([c for c in app.columns if parse_family_name(str(c))[0]], key=name_key)
    base = app.attrs.get("base") or {}
    config = config_for(metrics, config)
    init, source = find_start(path_of(metrics), config, start)
    labs = [row_label(c) for c in names]
    q = np.nanpercentile(app[names].to_numpy(float), [5, 25, 50, 75, 95], axis=0) if names else np.zeros((5, 0))
    fig = go.Figure()
    for idx in range(3):
        sel = [j for j, c in enumerate(names) if parse_family_name(c)[1] % 3 == idx]
        if not sel:
            continue
        color = COPY_COLORS[idx]
        for lo_q, hi_q, width in ((0, 4, 2), (1, 3, 8)):
            xs, ys = [], []
            for j in sel:
                xs += [q[lo_q, j], q[hi_q, j], None]
                ys += [labs[j], labs[j], None]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=color, width=width)))
        fig.add_trace(go.Scatter(
            x=q[2, sel].astype("float32"), y=[labs[j] for j in sel], mode="markers", showlegend=False,
            marker=dict(symbol="diamond", size=11, color=color, line=dict(color=T.PAPER, width=1)),
            text=[f"{labs[j]}: applied median {q[2, j]:.2f} bars, middle 50% {q[1, j]:.1f}-{q[3, j]:.1f}, "
                  f"5-95% {q[0, j]:.1f}-{q[4, j]:.1f}; base {base.get(names[j], np.nan):.2f}" for j in sel],
            hovertemplate="%{text}<extra></extra>"))
    bx = [base.get(c, np.nan) for c in names]
    if np.isfinite(bx).any():
        fig.add_trace(go.Scatter(x=np.asarray(bx, "float32"), y=labs, mode="markers",
                                 name="base period (served weights)",
                                 marker=dict(symbol="circle-open", size=11, color=T.INK, line=dict(width=2)),
                                 hovertemplate="%{y}: base %{x:.2f} bars<extra></extra>"))
    sx = [init.get(c, np.nan) for c in names]
    if np.isfinite(sx).any():
        fig.add_trace(go.Scatter(x=np.asarray(sx, "float32"), y=labs, mode="markers", name=_START_TEXT[source],
                                 marker=dict(symbol="line-ns-open", size=12, color=T.NEUTRAL, line=dict(width=2)),
                                 hovertemplate="%{y}: start %{x:.2f} bars<extra></extra>"))
    # NT-058: a row whose applied period is longer than the window in some windows, flagged on the lookback line
    lookback = getattr(config, "LOOKBACK", None) if config is not None else None
    n = app.attrs.get("n", len(app))
    shares = [beyond_window(app[c].to_numpy(float), lookback) for c in names]
    hit = [j for j, s in enumerate(shares) if s > 0]
    if hit:
        fig.add_trace(go.Scatter(
            x=np.full(len(hit), float(lookback), "float32"), y=[labs[j] for j in hit], mode="markers",
            name=f"applied > the {lookback:g}-bar window in some windows", marker=BEYOND_WINDOW,
            text=[f"{labs[j]}: applied period longer than the {lookback:g}-bar window in {share_text(shares[j])} of "
                  f"the {n:,} windows (the EWMA has not warmed up there)" for j in hit],
            hovertemplate="%{text}<extra></extra>"))
    # keys drawn at their real widths: this legend sizes items by trace (the theme's constant item
    # sizing draws every line key 5 px wide, so 8 px and 2 px bars would look the same)
    for key, nm, sym, width in (("med", "applied median", "diamond", 0), ("iqr", "middle 50% of windows", None, 8),
                                ("p90", "5-95% of windows", None, 2)):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers" if sym else "lines", name=nm, legendgroup=key,
                                 marker=dict(symbol=sym or "circle", size=11, color=T.INK_2),
                                 line=dict(color=T.INK_2, width=width or 2)))
    vals = np.concatenate([q[[0, 4]].reshape(-1), np.asarray(bx, float), np.asarray(sx, float)]
                          + ([[float(lookback)]] if hit else []))
    vals = vals[np.isfinite(vals) & (vals > 0)]
    lo_b, hi_b = clip_bounds(config)
    refs = [(lookback, f"lookback {lookback:g} bars: a longer EWMA never warms up in the window " if lookback else "",
             "right")]
    if lo_b:
        refs.append((lo_b, f" clip floor {lo_b:g} (base periods only)", "left"))
    lo_v, hi_v = (vals.min() / 1.12, vals.max() * 1.12) if len(vals) else (1.0, 100.0)
    for ref, text, anchor in refs:
        if ref and lo_v <= ref * 1.3 and ref / 1.3 <= hi_v:
            lo_v, hi_v = min(lo_v, ref / 1.12), max(hi_v, ref * 1.12)
            # shapes take data units on a log axis, annotations take log10 units
            fig.add_shape(type="line", x0=ref, x1=ref, xref="x", yref="y domain", y0=0,
                          y1=1, line=dict(color=T.NEUTRAL, width=1, dash="dash"))
            fig.add_annotation(x=math.log10(ref), y=1, xref="x", yref="y domain", text=text, showarrow=False,
                               xanchor=anchor, yanchor="bottom", font=dict(size=10, color=T.MUTED))
    for j in range(1, len(names)):                              # thin rules between the families
        if parse_family_name(names[j])[0] != parse_family_name(names[j - 1])[0]:
            fig.add_shape(type="line", xref="x domain", x0=0, x1=1, yref="y", y0=len(names) - j - 0.5,
                          y1=len(names) - j - 0.5, line=dict(color=T.AXIS, width=1))
    margin_t, margin_b = 132, 56
    height = int(height or max(440, 26 * len(names) + margin_t + margin_b + 40))
    ticks = log_ticks(lo_v, hi_v, 800.0, min_px=34)
    fig.update_xaxes(type="log", range=[math.log10(lo_v), math.log10(hi_v)], tickvals=ticks,
                     ticktext=[f"{t:g}" for t in ticks], title_text="period, bars (log)")
    fig.update_yaxes(categoryorder="array", categoryarray=labs[::-1], title_text=None)
    blk = app.attrs.get("block", "input")
    rsi = any(parse_family_name(c)[0] == "rsi" for c in names)
    T.note_on_empty(fig, "no applied periods given")
    T.apply(fig, title=title or "Applied indicator periods (served model)", height=height,
            subtitle=f"{n:,} {blk} windows · each window's period = base logit + "
                     f"{app.attrs.get('meta_scale', 0.5):g}·tanh(Dense(mean, max of the window)), turned into bars"
                     "<br>base period = the same logit with meta_adjust = 0 (the training figure's line) "
                     "· colour = copy #0 / #1 / #2" + (f" · {RSI_NOTE}" if rsi else ""))
    plot_px = max(height - margin_t - margin_b, 100)
    fig.update_layout(margin=dict(t=margin_t, b=margin_b, l=110, r=24),
                      legend=dict(y=1 + 22 / plot_px, itemsizing="trace"))
    return fig
