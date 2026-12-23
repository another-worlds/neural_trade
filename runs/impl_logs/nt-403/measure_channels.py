"""NT-403: what the discovered-indicators view draws, against what the model's indicator layer computes, per channel.

On real windows of the bundled CSV (its first 5,000 bars, the test block of a 3-fold split), for WINDOW_NORMALIZER
window_relative and window_sigma, and INDICATOR_RATIO_FLOOR 0, 1e-4 (NT-369's value) and 0.01 (the largest Config
allows, a floor that binds on these windows):

* the model: the default network (``Models.build``), its period logits set off the textbook values, its own
  ``learnable_indicators`` output on the model input (the run's normaliser on the raw windows, as
  ``DataProcessor.prepare_datasets`` builds it), at each window's applied periods (meta_adjust as built). Its channels
  are mapped into the panel's units with the model's own price unit (``scale``; window_sigma: ``scale * u``, u from
  the graph's ``window_sigma_scale`` layer) and volume unit (``vol_scale``);
* after: ``indicator_channels.WindowIndicators`` (what the figure draws since NT-403), compared two ways:
  - "same input": with the model's layer run on the very input the view builds (``model_input``), with the window's
    meta_adjust: what the view computes, apart from the input;
  - "end to end": with the model's own forward pass. The view builds its input from the raw window itself; for
    window_sigma it computes u on one window rather than on the batch, so its input differs from the model's in the
    last bits ("input ulps": the largest difference in float32 spacings of the window's largest value). A ratio of
    price differences (%K, %R) carries that up by its window's price span over its own range;
* before: the base figure's paths (bb9c7c63): numpy ``indicator_lines`` on the raw close for MA, MACD, RSI and
  Bollinger, ``family_lines`` on the raw window for the other ten families, the ratio floor at F x the input's price
  unit (``input_price_unit``), against the model's forward pass.

Per channel, over the windows and copies: the largest difference in the panel's units (quote currency for a level or
a change, the run's volume for the OBV oscillator, the channel's own units otherwise), and the same in the model's
units relative to the scale tests/test_viz_indicators.py measures it against (``_ref``: the channel's largest value on
the window, and for a channel built from price EWMAs the window's close range in the model's units; 10 times that range
for MACD's soft cross). "floor binds": with the floor on, how far the floored channels move when the view runs without
it (relative, as above): 0 means the floor never binds on these windows; "on bars": the positions in the window
(0 = its first bar) where some floored channel moves by more than 100 x the test's float32 tolerance (2e-3 of _ref).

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
FLOORED = ("rsi", "cci", "plus_di", "minus_di", "adx", "stoch_k", "stoch_d", "willr")
OLD_NAMES = {"macd": {"line": "macd_line", "signal": "macd_signal", "hist": "macd_hist"},
             "bb": {"mid": "bb_mean", "upper": "bb_upper", "lower": "bb_lower", "pct_b": "bb_percent"},
             "ma": {"ma": "ma"}, "rsi": {"rsi": "rsi"}}
NROWS = 5_000
FLOORS = (0.0, 1e-4, 0.01)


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
    from neural_trade.visualization.indicator_channels import WindowIndicators, model_input
    from neural_trade.visualization.indicator_evolution import applied_periods

    cfg = Config().override(CSV_PATH=str(ROOT / "binance_btcusdt_1min_ccxt.csv"), MAX_SEQUENCE_COUNT=0, N_FOLDS=3,
                            WINDOW_NORMALIZER=kind, INDICATOR_RATIO_FLOOR=floor)
    bare_cfg = cfg.override(INDICATOR_RATIO_FLOOR=0.0)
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
    outs = [layer.output, layer.input[0], layer.input[1]] + ([model.get_layer("window_sigma_scale").output]
                                                             if kind == "window_sigma" else [])
    sub = tf.keras.Model(model.inputs, outs)
    got = sub(X_in, training=False)
    chans = np.asarray(got[0].numpy(), dtype=np.float64)
    x_model = got[1].numpy()
    meta = got[2].numpy()
    close_in = np.asarray(x_model, dtype=np.float64)[..., ci]      # the close as the layer reads it
    u = np.asarray(got[3].numpy(), dtype=np.float64)[:, 0] if kind == "window_sigma" else np.ones(len(idx))
    app = applied_periods(model, X_in)                              # the model input, already normalised

    cols = []                                                       # (family, copy, channel) in the layer's order
    for name, raw in indicator_instances(cfg).items():
        fam = Indicators.get("macd_ratio" if (name == "macd" and str(cfg.MACD_PARAM) == "ratio") else name)
        cols += [(name, i, spec.name) for i in range(len(raw)) for spec in fam.channels]
    assert chans.shape[-1] == len(cols) + 1, (chans.shape, len(cols))

    errs = {}                   # channel -> lists over (window, copy)
    ulps, binds, bind_bars = 0.0, 0.0, set()
    for k, w in enumerate(idx):
        win = Xm[w]
        P, last, vol = float(norm.scale) * float(u[k]), float(win[-1, ci]), float(norm.vol_scale)
        unit_of = {**{ch: P for ch in LEVEL | CHANGE}, **{ch: vol for ch in VOLUME}}

        def panel(ch, c, P=P, last=last, vol=vol):
            return c * P + last if ch in LEVEL else c * P if ch in CHANGE else c * vol if ch in VOLUME else c

        x_view, _units = model_input(win, cfg, normalizer=norm)
        ulps = max(ulps, float(np.abs(x_view - x_model[k]).max()) / float(np.spacing(np.abs(x_model[k]).max())))
        same = np.asarray(layer([tf.constant(x_view[None]), tf.constant(meta[k:k + 1])]).numpy()[0], np.float64)
        periods = {c: float(v) for c, v in app.iloc[k].items()}
        after = WindowIndicators(win, cfg, normalizer=norm).lines(periods)
        bare = WindowIndicators(win, bare_cfg, normalizer=norm).lines(periods) if floor else None
        unit, _ = DI.input_price_unit(cfg, win[:, ci], target_scale=float(norm.scale))
        old4 = DI.indicator_lines(win[:, ci].astype(float), periods, ratio_floor=floor * unit if (floor and unit) else None)
        old_rest = DI.family_lines(win, periods, cfg, price_unit=unit)
        for j, (name, i, ch) in enumerate(cols):
            c = chans[k, :, j]
            ref = _ref(ch, c, close_in[k]) * unit_of.get(ch, 1.0)                 # in the panel's units
            rec = errs.setdefault(ch, {"same": [], "e2e": [], "before": [], "rel_same": [], "rel_e2e": [],
                                       "rel_before": []})
            drawn = after[f"{name}_{i}"][ch]
            d_same = float(np.abs(drawn - panel(ch, same[:, j])).max())
            d_e2e = float(np.abs(drawn - panel(ch, c)).max())
            rec["same"].append(d_same)
            rec["rel_same"].append(d_same / ref)
            rec["e2e"].append(d_e2e)
            rec["rel_e2e"].append(d_e2e / ref)
            if name in OLD_NAMES:
                old = {OLD_NAMES[name].get(key, key): v for key, v in old4[f"{name}_{i}"].items()}
            else:
                old = old_rest[f"{name}_{i}"]
            d_before = float(np.abs(old[ch] - panel(ch, c)).max()) if ch in old else float("nan")
            rec["before"].append(d_before)
            rec["rel_before"].append(d_before / ref)
            if bare is not None and ch in FLOORED:
                moved = np.abs(drawn - bare[f"{name}_{i}"][ch]) / ref
                binds = max(binds, float(moved.max()))
                bind_bars.update(int(b) for b in np.flatnonzero(moved > 100 * 2e-5))

    def top(values):
        v = np.asarray(values, float)
        return float(np.nanmax(v)) if np.isfinite(v).any() else None

    summary = {ch: {"windows_x_copies": len(rec["e2e"]), "rel_same": top(rec["rel_same"]),
                    "max_abs_same": top(rec["same"]), "max_abs_e2e": top(rec["e2e"]), "rel_e2e": top(rec["rel_e2e"]),
                    "max_abs_before": top(rec["before"]), "rel_before": top(rec["rel_before"])}
               for ch, rec in errs.items()}
    meta_out = {"normalizer": kind, "ratio_floor": floor, "scale": float(norm.scale), "vol_scale": float(norm.vol_scale),
                "windows": [int(w) for w in idx], "n_test_windows": int(len(Xm)), "quietest_window": flat,
                "u_min_max": [float(u.min()), float(u.max())], "input_ulps": ulps,
                "floor_binds": binds if floor else None, "floor_bind_bars": sorted(bind_bars) if floor else None}
    return meta_out, summary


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
        for floor in FLOORS:
            meta, summary = _setting(kind, floor, a.windows, a.seed)
            report["settings"].append({**meta, "channels": summary})
            binds = ("" if meta["floor_binds"] is None else
                     f"; floor binds: {meta['floor_binds']:.2e}, on bars {meta['floor_bind_bars']}")
            print(f"\n{kind}, INDICATOR_RATIO_FLOOR {floor:g}: scale {meta['scale']:.3f}, vol_scale "
                  f"{meta['vol_scale']:.3f}, windows {meta['windows']} of {meta['n_test_windows']} "
                  f"(quietest {meta['quietest_window']}), u {meta['u_min_max']}; input: the view's differs from the "
                  f"model's by at most {meta['input_ulps']:g} float32 spacings of the window's largest value{binds}")
            print(f"{'channel':<12} {'n':>3} {'same input rel':>15} {'end to end: max|d| (panel)':>27} {'rel':>9} "
                  f"{'before: max|d| (panel)':>23} {'rel':>9}")
            for ch, s in summary.items():
                mark = " *" if ch in GATED else ""
                rb = f"{s['rel_before']:9.2e}" if s["rel_before"] is not None else f"{'n/a':>9}"
                mb = f"{s['max_abs_before']:23.6g}" if s["max_abs_before"] is not None else f"{'n/a':>23}"
                print(f"{ch:<12} {s['windows_x_copies']:>3} {s['rel_same']:15.2e} {s['max_abs_e2e']:27.6g} "
                      f"{s['rel_e2e']:9.2e} {mb} {rb}{mark}")
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {a.out}; * = a channel behind a soft gate (NT-403's five); rel = relative to the test's _ref")


if __name__ == "__main__":
    sys.exit(main())
