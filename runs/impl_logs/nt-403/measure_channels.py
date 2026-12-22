"""NT-403: what the discovered-indicators view draws, against what the model's indicator layer computes, per channel.

On real windows of the bundled CSV (its first 5,000 bars, the test block of a 3-fold split), for WINDOW_NORMALIZER
window_relative and window_sigma, and INDICATOR_RATIO_FLOOR 0 and 1e-4:

* truth: the default network (``Models.build``), its period logits set off the textbook values, its own
  ``learnable_indicators`` output on the model input (the run's normaliser on the raw windows, as
  ``DataProcessor.prepare_datasets`` builds it), at each window's applied periods (meta_adjust as built). Its channels
  are mapped into the panel's units with the model's own price unit (``scale``; window_sigma: ``scale * u``, u from
  the graph's ``window_sigma_scale`` layer) and volume unit (``vol_scale``);
* before: the base figure's paths (bb9c7c63): numpy ``indicator_lines`` on the raw close for MA, MACD, RSI and
  Bollinger, ``family_lines`` on the raw window for the other ten families, the ratio floor at F x the input's price
  unit (``input_price_unit``);
* after: ``indicator_channels.WindowIndicators`` (what the figure draws since NT-403).

Per channel, over the windows and copies: the largest difference from the truth in the panel's units (quote currency
for a level or a change, the run's volume for the OBV oscillator, the channel's own units otherwise), and the same in
the model's units relative to the scale tests/test_viz_indicators.py measures it against (``_ref``: the channel's
largest value on the window, and for a channel built from price EWMAs the window's close range in the model's units;
10 times that range for MACD's soft cross).

Run from the checkout: PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-403/measure_channels.py
Writes channels.json and prints one table per setting.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
LEVEL = {"ma", "bb_mean", "bb_upper", "bb_lower", "kelt_mid", "kelt_upper", "kelt_lower", "vwap", "don_upper",
         "don_lower", "don_mid"}
CHANGE = {"macd_line", "macd_signal", "macd_hist", "atr"}
VOLUME = {"obv_osc"}
GATED = ("plus_di", "minus_di", "adx", "mfi", "obv_osc")
OLD_NAMES = {"macd": {"line": "macd_line", "signal": "macd_signal", "hist": "macd_hist"},
             "bb": {"mid": "bb_mean", "upper": "bb_upper", "lower": "bb_lower", "pct_b": "bb_percent"},
             "ma": {"ma": "ma"}, "rsi": {"rsi": "rsi"}}
NROWS = 5_000


def _ref(ch, c, close_in):
    """tests/test_viz_indicators.py ``_ref``: the scale a channel's float32 error is measured against."""
    own = float(np.abs(c).max())
    move = float(np.ptp(close_in))
    if ch in LEVEL or ch in CHANGE:
        return max(own, move, 1e-6)
    return max(own, 10.0 * move if ch == "macd_cross" else 0.0, 1e-6)


def _setting(kind: str, floor: float, n_windows: int, seed: int):
    import tensorflow as tf

    import neural_trade.utils.math as mh
    from neural_trade.core.config import Config
    from neural_trade.data.processor import DataProcessor, split_arrays
    from neural_trade.indicators import Indicators, indicator_instances
    from neural_trade.registries.models import Models
    from neural_trade.utils.seeding import seed_everything
    from neural_trade.visualization import discovered_indicators as DI
    from neural_trade.visualization.indicator_channels import WindowIndicators
    from neural_trade.visualization.indicator_evolution import applied_periods

    cfg = Config().override(CSV_PATH=str(ROOT / "binance_btcusdt_1min_ccxt.csv"), MAX_SEQUENCE_COUNT=0, N_FOLDS=3,
                            WINDOW_NORMALIZER=kind, INDICATOR_RATIO_FLOOR=floor)
    dp = DataProcessor(cfg)
    df, close = dp.load_and_prepare_data(read_csv_kwargs={"nrows": NROWS})
    dp.prepare_datasets(df, close)
    norm = dp.normalizer
    test = split_arrays(cfg, read_csv_kwargs={"nrows": NROWS})["test"]
    Xm, lc = test["X_model"], test["last_close"]
    series = list(cfg.INPUT_SERIES)
    ci = series.index("close")
    flat = int(np.argmin(np.ptp(Xm[..., ci], axis=1)))             # the quietest window: the floor and gates matter most
    idx = sorted(set(np.linspace(0, len(Xm) - 1, n_windows - 1).round().astype(int).tolist()) | {flat})
    X_in = norm.transform(Xm[idx], lc[idx])

    tf.keras.backend.clear_session()
    seed_everything(seed)
    model = Models.build(cfg.MODEL_NAME, cfg)
    layer = model.get_layer("learnable_indicators")
    rng = np.random.default_rng(seed)
    for var in layer.get_indicator_trainable_variables():           # served-like periods, off the textbook ones
        p = float(mh.period_from_logit(var).numpy())
        if "ratio" not in var.name.split("/")[-1]:                 # a period (MACD_PARAM ratio's r is not one)
            var.assign(mh.logit_from_period(tf.constant(min(max(p * float(np.exp(rng.normal(0, 0.35))), 2.0), 60.0),
                                                        tf.float32)))
    outs = [layer.output, layer.input[0]] + ([model.get_layer("window_sigma_scale").output]
                                             if kind == "window_sigma" else [])
    sub = tf.keras.Model(model.inputs, outs)
    got = sub(X_in, training=False)
    chans = np.asarray(got[0].numpy(), dtype=np.float64)
    close_in = np.asarray(got[1].numpy(), dtype=np.float64)[..., ci]          # the close as the layer reads it
    u = np.asarray(got[2].numpy(), dtype=np.float64)[:, 0] if kind == "window_sigma" else np.ones(len(idx))
    app = applied_periods(model, X_in)                              # the model input, already normalised

    cols = []                                                       # (family, copy, channel) in the layer's order
    for name, raw in indicator_instances(cfg).items():
        fam = Indicators.get("macd_ratio" if (name == "macd" and str(cfg.MACD_PARAM) == "ratio") else name)
        cols += [(name, i, spec.name) for i in range(len(raw)) for spec in fam.channels]
    assert chans.shape[-1] == len(cols) + 1, (chans.shape, len(cols))

    errs = {}                   # channel -> lists over (window, copy): panel-unit and relative differences
    for k, w in enumerate(idx):
        win = Xm[w]
        P, last, vol = float(norm.scale) * float(u[k]), float(win[-1, ci]), float(norm.vol_scale)
        unit_of = {**{ch: P for ch in LEVEL | CHANGE}, **{ch: vol for ch in VOLUME}}
        periods = {c: float(v) for c, v in app.iloc[k].items()}
        after = WindowIndicators(win, cfg, normalizer=norm).lines(periods)
        unit, _ = DI.input_price_unit(cfg, win[:, ci], target_scale=float(norm.scale))
        old4 = DI.indicator_lines(win[:, ci].astype(float), periods, ratio_floor=floor * unit if (floor and unit) else None)
        old_rest = DI.family_lines(win, periods, cfg, price_unit=unit)
        for j, (name, i, ch) in enumerate(cols):
            c = chans[k, :, j]
            truth = (c * P + last if ch in LEVEL else c * P if ch in CHANGE else c * vol if ch in VOLUME else c)
            ref = _ref(ch, c, close_in[k]) * unit_of.get(ch, 1.0)                 # in the panel's units
            rec = errs.setdefault(ch, {"after": [], "before": [], "rel_after": [], "rel_before": []})
            d_after = float(np.abs(after[f"{name}_{i}"][ch] - truth).max())
            rec["after"].append(d_after)
            rec["rel_after"].append(d_after / ref)
            if name in OLD_NAMES:
                old = {OLD_NAMES[name].get(key, key): v for key, v in old4[f"{name}_{i}"].items()}
            else:
                old = old_rest[f"{name}_{i}"]
            d_before = float(np.abs(old[ch] - truth).max()) if ch in old else float("nan")
            rec["before"].append(d_before)
            rec["rel_before"].append(d_before / ref)

    def top(values):
        v = np.asarray(values, float)
        return float(np.nanmax(v)) if np.isfinite(v).any() else None

    summary = {ch: {"windows_x_copies": len(rec["after"]), "max_abs_after": top(rec["after"]),
                    "max_abs_before": top(rec["before"]), "rel_after": top(rec["rel_after"]),
                    "rel_before": top(rec["rel_before"])} for ch, rec in errs.items()}
    meta = {"normalizer": kind, "ratio_floor": floor, "scale": float(norm.scale), "vol_scale": float(norm.vol_scale),
            "windows": [int(w) for w in idx], "n_test_windows": int(len(Xm)), "quietest_window": flat,
            "u_min_max": [float(u.min()), float(u.max())]}
    return meta, summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=9)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(HERE / "channels.json"))
    a = ap.parse_args(argv)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip()
    print(f"git rev-parse HEAD: {head}" + (" (src has uncommitted changes)" if dirty else ""))
    import neural_trade  # noqa: F401  (CUDA DLLs and env before TensorFlow)

    report = {"head": head, "src_dirty": bool(dirty), "settings": []}
    for kind in ("window_relative", "window_sigma"):
        for floor in (0.0, 1e-4):
            meta, summary = _setting(kind, floor, a.windows, a.seed)
            report["settings"].append({**meta, "channels": summary})
            print(f"\n{kind}, INDICATOR_RATIO_FLOOR {floor:g}: scale {meta['scale']:.3f}, vol_scale "
                  f"{meta['vol_scale']:.3f}, windows {meta['windows']} of {meta['n_test_windows']} "
                  f"(quietest {meta['quietest_window']}), u {meta['u_min_max']}")
            print(f"{'channel':<12} {'n':>3} {'after: max|d| (panel)':>22} {'rel':>9} "
                  f"{'before: max|d| (panel)':>23} {'rel':>9}")
            for ch, s in summary.items():
                mark = " *" if ch in GATED else ""
                rb = f"{s['rel_before']:9.2e}" if s["rel_before"] is not None else f"{'n/a':>9}"
                mb = f"{s['max_abs_before']:23.6g}" if s["max_abs_before"] is not None else f"{'n/a':>23}"
                print(f"{ch:<12} {s['windows_x_copies']:>3} {s['max_abs_after']:22.6g} {s['rel_after']:9.2e} {mb} "
                      f"{rb}{mark}")
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {a.out}; * = a channel behind a soft gate (NT-403's five); rel = relative to the test's _ref")


if __name__ == "__main__":
    sys.exit(main())
