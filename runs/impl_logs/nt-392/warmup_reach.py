"""NT-392 criterion 1: the warm-up's reach per indicator channel, before and after a fix.

The rules (windows, normalisation, tolerance, reach, the designs and the choice rule) were committed alone first:
runs/impl_logs/nt-392/warmup_tolerance.txt (be29c320). In short: 512 windows of the bundled file (rng 392), each with a
400-bar history before it, window_relative normalisation of the default fold; every channel of the default config at
its default period, on the window alone and on the long stretch (its last L bars); tolerance 0.1 x the channel's
long-history sd; reach = the first bar from which the window value stays within it to the window's end.

Three modes:
  --mode explore     today's values by the real family code (TF compute_reference, every family), and the candidate
                     fills by a float64 numpy prototype of the families they touch (RSI, CCI, Bollinger, ADX, ATR,
                     Keltner, MFI, OBV); the prototype's "off" is checked against the real code first.
  --mode explore_np  the same design search without TensorFlow (the machine's gate admits two TensorFlow runs at a
                     time for every agent, 2026-12-23): the prototype families alone, off and every variant, the long
                     history by the prototype's "off"; the prototype is checked against the real code in --mode final.
  --mode final       the real code with Config.INDICATOR_WARMUP off and fill (compute_reference(warmup=...)): the
                     before / after table of the switch as built, and the prototype checked against it (its "off"
                     against the real off, its chosen variant against the real fill).

Usage: python warmup_reach.py <out.json> [--mode explore|explore_np|final] [--n 512]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import neural_trade  # noqa: F401  (CUDA DLLs, TF_DETERMINISTIC_OPS; no TensorFlow import by itself)
from neural_trade.core.config import Config
from neural_trade.data.processor import split_arrays
from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler

REPO = Path(__file__).resolve().parents[3]
L, H, H_EXT = 60, 400, 64
SOFT = ("stoch", "willr", "donchian")
TOLS = (0.10, 0.05, 0.25)          # primary first (warmup_tolerance.txt)


# ------------------------------------------------------------------------------------------------ data
def windows(n: int, seed: int = 392):
    cfg = Config()
    df = pd.read_csv(REPO / cfg.CSV_PATH)
    t = pd.to_datetime(df["datetime"])
    assert (t.diff().dt.total_seconds().values[1:] == 60).all(), "a gap in the bundled file"
    ohlcv = df[["open", "high", "low", "close", "volume"]].to_numpy(np.float64)
    B = split_arrays(cfg)
    ts = fit_target_scaler(B["train"]["y"])
    series = list(cfg.INPUT_SERIES)            # X_model also carries the variance-context channels (NT-306)
    norm = WindowNormalizer.fit("window_relative", B["train"]["X_model"][..., :len(series)], ts, input_series=series)
    rng = np.random.default_rng(seed)
    ends = np.sort(rng.choice(np.arange(H + L - 1, len(df)), size=n, replace=False))
    idx = ends[:, None] + np.arange(-(H + L - 1), 1)[None, :]           # [n, H + L]
    raw = ohlcv[idx]                                                     # [n, H + L, 5]
    lc = raw[:, -1, 3]
    x = np.empty_like(raw)
    x[..., :4] = (raw[..., :4] - lc[:, None, None]) / norm.scale
    x[..., 4] = raw[..., 4] / norm.vol_scale
    return x, {"target_scale": float(norm.scale), "vol_scale": float(norm.vol_scale), "ends": ends.tolist()}


def _series(x):
    return {"open": x[..., 0], "high": x[..., 1], "low": x[..., 2], "close": x[..., 3], "volume": x[..., 4]}


def real_channels(x, warmup: str = "off"):
    """{family: [instance][channel] -> (window [n, L], long [n, L])} by the real family code."""
    from neural_trade.indicators import Indicators, compute_reference, indicator_instances

    cfg = Config()
    out = {}
    for name, insts in indicator_instances(cfg).items():
        fam = Indicators.get(name)
        hist = H_EXT if name in SOFT else H
        stretch = x[:, H - hist:]
        per = []
        for inst in insts:
            periods = fam.parse_instance(inst)
            kw = {} if warmup == "off" else {"warmup": warmup}
            s_long, s_win = _series(stretch), _series(stretch[:, -L:])
            closes = (s_long.pop("close"), s_win.pop("close"))
            lo = compute_reference(fam, closes[0].astype(np.float32), periods, series=s_long, **kw)
            wi = compute_reference(fam, closes[1].astype(np.float32), periods, series=s_win, **kw)
            per.append([(np.asarray(w, np.float64), np.asarray(lg, np.float64)[:, -L:]) for w, lg in zip(wi, lo)])
        out[name] = (fam, insts, per)
    return out


# ------------------------------------------------------------------------------------------------ prototype
def ewma(x, a):
    out = np.empty_like(x)
    out[:, 0] = x[:, 0]
    for t in range(1, x.shape[1]):
        out[:, t] = a * x[:, t] + (1.0 - a) * out[:, t - 1]
    return out


def _decay(a, n, shift=0):
    return (1.0 - a) ** (np.arange(n) + shift)


def fill_level(s, a):
    """zero-started state: s / w_t, w_t = 1 - (1 - a)^t; bar 0 unchanged."""
    w = 1.0 - _decay(a, s.shape[1])
    w[0] = 1.0
    return s / w[None, :]


def fill_pair(x, y, a):
    w = 1.0 - _decay(a, x.shape[1])
    w[0] = 1.0
    level = (x + y) / w[None, :]
    return (x - y) / 2.0 + level / 2.0, (y - x) / 2.0 + level / 2.0


def seeded_level(s, s0, a):
    """state seeded at its bar-0 observation s0: the level of bars 0..t at their EWMA weights."""
    d1 = _decay(a, s.shape[1], 1)
    return (s - d1[None, :] * s0[:, None]) / (1.0 - d1[None, :])


def observed_level(s, s0, a):
    """state seeded at s0, its level over bars 1..t only (bar 0 treated as not observed); bar 0 -> 0."""
    d = _decay(a, s.shape[1])
    w = 1.0 - d
    w[0] = 1.0
    out = (s - d[None, :] * s0[:, None]) / w[None, :]
    out[:, 0] = 0.0
    return out


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def true_range(h, lw, c):
    pc = np.concatenate([c[:, :1], c[:, :-1]], axis=1)
    return np.maximum(h - lw, np.maximum(np.abs(h - pc), np.abs(lw - pc)))


def proto(name, s, periods, variant):
    """The prototype channels of one instance on series ``s`` (float64) under ``variant``."""
    h, lw, c, v = s["high"], s["low"], s["close"], s["volume"]
    alpha = {k: 2.0 / (p + 1.0) for k, p in periods.items()}
    zero = np.zeros((c.shape[0], 1))
    if name == "rsi":
        a = alpha["period"]
        d = np.diff(c, axis=1)
        G = ewma(np.concatenate([zero, np.maximum(d, 0)], 1), a)
        Lo = ewma(np.concatenate([zero, np.maximum(-d, 0)], 1), a)
        if variant in ("fill", "fill+"):
            G, Lo = fill_pair(G, Lo, a)
        return [100.0 - 100.0 / (1.0 + G / (Lo + 1e-8))]
    if name == "cci":
        a = alpha["period"]
        tp = (h + lw + c) / 3.0
        m = ewma(tp, a)
        md = ewma(np.abs(tp - m), a)
        if variant in ("fill", "fill+"):
            md = fill_level(md, a)
        return [(tp - m) / (0.015 * md + 1e-8)]
    if name == "bb":
        a = alpha["period"]
        mean = ewma(c, a)
        var = ewma((c - mean) ** 2, a)
        if variant in ("fill", "fill+"):
            var = fill_level(var, a)
        std = np.sqrt(var + 1e-8)
        return [mean, mean + 2 * std, mean - 2 * std, (c - (mean - 2 * std)) / (4 * std + 1e-8)]
    if name == "atr":
        a = alpha["period"]
        tr = true_range(h, lw, c)
        atr = ewma(tr, a)
        if variant == "fill+":
            atr = seeded_level(atr, tr[:, 0], a)
        return [atr]
    if name == "keltner":
        tr = true_range(h, lw, c)
        mid = ewma(c, alpha["period"])
        atr = ewma(tr, alpha["atr_period"])
        if variant == "fill+":
            atr = seeded_level(atr, tr[:, 0], alpha["atr_period"])
        return [mid, mid + 2 * atr, mid - 2 * atr]
    if name == "mfi":
        a = alpha["period"]
        tp = (h + lw + c) / 3.0
        up = np.concatenate([zero + 0.5, sigmoid(10.0 * np.diff(tp, axis=1))], 1)
        pos, neg = ewma(v * up, a), ewma(v * (1 - up), a)
        if variant == "fill+":
            vhat = seeded_level(ewma(v, a), v[:, 0], a)
            extra = _decay(a, c.shape[1])[None, :] * (vhat - v[:, :1]) / 2.0
            pos, neg = pos + extra, neg + extra
        return [100.0 * pos / (pos + neg + 1e-8)]
    if name == "obv":
        a = alpha["period"]
        flow = np.concatenate([zero, np.tanh(10.0 * np.diff(c, axis=1)) * v[:, 1:]], 1)
        obv = np.cumsum(flow, axis=1)
        osc = obv - ewma(obv, a)
        if variant == "mass":
            osc = fill_level(osc, a)
        return [osc]
    if name == "adx":
        a = alpha["period"]
        udm = np.maximum(np.concatenate([zero, np.diff(h, axis=1)], 1), 0)
        ddm = np.maximum(np.concatenate([zero, -np.diff(lw, axis=1)], 1), 0)
        gate = sigmoid(10.0 * (udm - ddm))
        pdm, ndm = ewma(udm * gate, a), ewma(ddm * (1 - gate), a)
        tr0 = true_range(h, lw, c)
        tr = ewma(tr0, a)
        pair, tr_kind, adx_fill = {
            "off": (False, "seeded", False),
            "fill_A": (True, "seeded", False),          # the DM pair alone
            "fill_B": (True, "observed", True),         # + TR over the DM's observed bars, + the ADX average
            "fill_C": (True, "observed", False),        # B without the ADX average's fill
            "fill_D": (True, "level0", True),           # B with TR's level over bars 0..t
            "fill_E": ("level", "observed", True),      # B with +DM and -DM each filled by its own level
            "fill": (True, "observed", True),
            "fill+": (True, "observed", True),
        }[variant]
        if pair == "level":
            pdm, ndm = fill_level(pdm, a), fill_level(ndm, a)
        elif pair:
            pdm, ndm = fill_pair(pdm, ndm, a)
        if tr_kind == "observed":
            tr = observed_level(tr, tr0[:, 0], a)
        elif tr_kind == "level0":
            tr = seeded_level(tr, tr0[:, 0], a)
        pdi = 100.0 * pdm / (tr + 1e-8)
        ndi = 100.0 * ndm / (tr + 1e-8)
        dx = 100.0 * np.abs(pdi - ndi) / (pdi + ndi + 1e-8)
        adx = ewma(dx, a)
        if adx_fill:
            adx = fill_level(adx, a)
        return [pdi, ndi, adx]
    raise KeyError(name)


#: the prototype families' parameters and channels, as the registry declares them (the numpy mode reads no registry)
PROTO_PARAMS = {"rsi": ("period",), "bb": ("period",), "cci": ("period",), "adx": ("period",), "atr": ("period",),
                "keltner": ("period", "atr_period"), "mfi": ("period",), "obv": ("period",)}
PROTO_CHANNELS = {"rsi": ("rsi",), "bb": ("bb_mean", "bb_upper", "bb_lower", "bb_percent"), "cci": ("cci",),
                  "adx": ("plus_di", "minus_di", "adx"), "atr": ("atr",), "keltner": ("kelt_mid", "kelt_upper",
                                                                                    "kelt_lower"),
                  "mfi": ("mfi",), "obv": ("obv_osc",)}


def proto_instances(cfg):
    """{family: [periods mapping]} of the default configuration for the prototype families (indicator_instances'
    rule, without importing the registry: RSI_PERIODS, BB_PERIODS, then INDICATOR_FAMILIES)."""
    raw = {"rsi": list(cfg.RSI_PERIODS), "bb": list(cfg.BB_PERIODS)}
    raw.update({k: list(v) for k, v in (cfg.INDICATOR_FAMILIES or {}).items()})
    out = {}
    for name, params in PROTO_PARAMS.items():
        out[name] = [{k: float(v[k]) for k in params} if isinstance(v, dict) else {params[0]: float(v)}
                     for v in raw.get(name, [])]
    return out


PROTO_VARIANTS = {"rsi": ("off", "fill"), "cci": ("off", "fill"), "bb": ("off", "fill"),
                  "adx": ("off", "fill_A", "fill_B", "fill_C", "fill_D", "fill_E"), "atr": ("off", "fill+"),
                  "keltner": ("off", "fill+"), "mfi": ("off", "fill+"), "obv": ("off", "mass")}

#: the variant the switch was built from, per prototype family (the choice from warmup_reach_explore_np.json under the
#: rule of warmup_tolerance.txt); "off": measured and left alone
CHOSEN = {"rsi": "fill", "bb": "fill", "cci": "fill", "adx": "fill_B", "atr": "fill+",
          "keltner": "off", "mfi": "off", "obv": "off"}


def proto_check(x, base, fill):
    """max |prototype - real code| / the channel's long-history sd, per channel: the prototype's off against the real
    off (window and long history), its chosen variant against the real fill (window). The prototype is float64, the
    real code float32."""
    sw, sl = _series(x[:, -L:]), _series(x)
    check = {}
    for name, variant in CHOSEN.items():
        fam, insts, per_off = base[name]
        per_fill = fill[name][2]
        assert tuple(c.name for c in fam.channels) == PROTO_CHANNELS[name], name
        for i, inst in enumerate(insts):
            periods = fam.parse_instance(inst)
            p_off_w, p_off_l = proto(name, sw, periods, "off"), proto(name, sl, periods, "off")
            p_fill_w = proto(name, sw, periods, variant)
            for k, ch in enumerate(fam.channels):
                win_off, lng_off = per_off[i][k]
                sd = max(float(lng_off.std()), 1e-12)
                check[f"{name}[{i}].{ch.name}"] = {
                    "variant": variant,
                    "off_window": float(np.abs(p_off_w[k] - win_off).max()) / sd,
                    "off_long": float(np.abs(p_off_l[k][:, -L:] - lng_off).max()) / sd,
                    "fill_window": float(np.abs(p_fill_w[k] - per_fill[i][k][0]).max()) / sd}
    return check


# ------------------------------------------------------------------------------------------------ reach
def reach(win, lng, tol):
    """[n] first bar from which |win - lng| <= tol to the end (L when the last bar is outside)."""
    bad = np.abs(win - lng) > tol                                        # [n, L]
    last_bad = np.where(bad.any(axis=1), L - 1 - np.argmax(bad[:, ::-1], axis=1), -1)
    return last_bad + 1


def summary(r):
    return {"median": float(np.median(r)), "p90": float(np.percentile(r, 90)), "censored": float(np.mean(r >= L))}


def explore_np(x, meta, n):
    """The design search by the prototype alone: off and every variant of the prototype families; the long-history
    values are the prototype's off on the long stretch (checked against the real code in --mode final)."""
    sw, sl = _series(x[:, -L:]), _series(x)
    rows = {}
    for name, insts in proto_instances(Config()).items():
        for i, periods in enumerate(insts):
            lng_all = proto(name, sl, periods, "off")
            per_variant = {v: proto(name, sw, periods, v) for v in PROTO_VARIANTS[name]}
            for k, ch in enumerate(PROTO_CHANNELS[name]):
                key = f"{name}[{i}].{ch}"
                lng = lng_all[k][:, -L:]
                sd = float(lng.std())
                row = {"family": name, "periods": periods, "sd_long": sd,
                       "p99_abs_long": float(np.percentile(np.abs(lng), 99)), "bar1_max_abs": {},
                       "bar1_median_abs_err": {}, "reach": {f"tol{tol:g}": {} for tol in TOLS}}
                for variant, chans in per_variant.items():
                    win = chans[k]
                    row["bar1_max_abs"][variant] = float(np.abs(win[:, 1]).max())
                    row["bar1_median_abs_err"][variant] = float(np.median(np.abs(win[:, 1] - lng[:, 1])))
                    for tol in TOLS:
                        row["reach"][f"tol{tol:g}"][variant] = summary(reach(win, lng, tol * sd))
                rows[key] = row
    return {"meta": {k: v for k, v in meta.items() if k != "ends"}, "n_windows": int(n), "L": L, "H": H,
            "tolerances_x_sd": list(TOLS), "long_history_by": "prototype off (float64)", "rows": rows}


def main(out_path, mode, n):
    t0 = time.time()
    x, meta = windows(n)
    print(f"windows {x.shape} target_scale {meta['target_scale']:.2f} vol_scale {meta['vol_scale']:.3f}", flush=True)
    if mode == "explore_np":
        out = explore_np(x, meta, n)
        out["seconds"] = round(time.time() - t0, 1)
        Path(out_path).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"done in {out['seconds']} s -> {out_path}", flush=True)
        return
    base = real_channels(x, "off")
    print(f"real 'off' channels in {time.time() - t0:.0f} s", flush=True)
    rows, sds = {}, {}
    for name, (fam, insts, per) in base.items():
        for i, inst in enumerate(insts):
            periods = fam.parse_instance(inst)
            for k, ch in enumerate(fam.channels):
                key = f"{name}[{i}].{ch.name}"
                win, lng = per[i][k]
                sd = float(lng.std())
                sds[key] = sd
                rows[key] = {"family": name, "periods": periods, "sd_long": sd,
                             "p99_abs_long": float(np.percentile(np.abs(lng), 99)),
                             "bar1_max_abs": {"off": float(np.abs(win[:, 1]).max())},
                             "bar1_median_abs_err": {"off": float(np.median(np.abs(win[:, 1] - lng[:, 1])))},
                             "reach": {f"tol{tol:g}": {"off": summary(reach(win, lng, tol * sd))} for tol in TOLS}}
    out = {"meta": {k: v for k, v in meta.items() if k != "ends"}, "n_windows": int(n), "L": L, "H": H,
           "tolerances_x_sd": list(TOLS), "rows": rows}
    if mode == "explore":
        check = {}
        sw, sl = _series(x[:, -L:]), _series(x)
        for name, variants in PROTO_VARIANTS.items():
            fam, insts, per = base[name]
            for i, inst in enumerate(insts):
                periods = fam.parse_instance(inst)
                lng_off = proto(name, sl, periods, "off")
                for variant in variants:
                    chans = proto(name, sw, periods, variant)
                    for k, ch in enumerate(fam.channels):
                        key = f"{name}[{i}].{ch.name}"
                        win_real, lng_real = per[i][k]
                        if variant == "off":     # the prototype reproduces the real code (float32 there)
                            dw = float(np.abs(chans[k] - win_real).max()) / max(sds[key], 1e-12)
                            dl = float(np.abs(lng_off[k][:, -L:] - lng_real).max()) / max(sds[key], 1e-12)
                            check[key] = {"window_maxdiff_over_sd": dw, "long_maxdiff_over_sd": dl}
                        lng = lng_real
                        rows[key]["bar1_max_abs"][f"proto_{variant}"] = float(np.abs(chans[k][:, 1]).max())
                        for tol in TOLS:
                            rows[key]["reach"][f"tol{tol:g}"][f"proto_{variant}"] = summary(
                                reach(chans[k], lng, tol * sds[key]))
        out["prototype_check"] = check
    else:
        fill = real_channels(x, "fill")
        for name, (fam, insts, per) in fill.items():
            for i, _inst in enumerate(insts):
                for k, ch in enumerate(fam.channels):
                    key = f"{name}[{i}].{ch.name}"
                    win, _ = per[i][k]
                    lng = base[name][2][i][k][1]          # the long history is the reference either way
                    rows[key]["bar1_max_abs"]["fill"] = float(np.abs(win[:, 1]).max())
                    rows[key]["bar1_median_abs_err"]["fill"] = float(np.median(np.abs(win[:, 1] - lng[:, 1])))
                    rows[key]["unchanged_by_fill"] = bool(np.array_equal(win, base[name][2][i][k][0]))
                    for tol in TOLS:
                        rows[key]["reach"][f"tol{tol:g}"]["fill"] = summary(reach(win, lng, tol * sds[key]))
        out["prototype_check"] = proto_check(x, base, fill)
        out["prototype_chosen"] = CHOSEN
    # the masked burn-in's share of the window: each family's own M(1e-3) at the default periods
    from neural_trade.indicators import Indicators

    for row in rows.values():
        fam = Indicators.get(row["family"])
        row["burnin_M_1e-3"] = {"no_shift": int(fam.m_eps(row["periods"], 1e-3, 0.0)),
                                "max_slowing_shift": int(fam.m_eps(row["periods"], 1e-3))}
    out["seconds"] = round(time.time() - t0, 1)
    Path(out_path).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"done in {out['seconds']} s -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mode", default="explore", choices=("explore", "explore_np", "final"))
    ap.add_argument("--n", type=int, default=512)
    a = ap.parse_args()
    main(a.out, a.mode, a.n)
