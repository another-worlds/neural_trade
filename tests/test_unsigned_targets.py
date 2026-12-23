"""NT-320: the labels of the unsigned events (``data/unsigned_targets.py``) and the event list (``core/unsigned.py``).

Pinned here, against plain loops of acc_recheck_v1's definitions (``runs/experiments/acc_recheck_v1/cpu_recheck/
cpu-unsigned/unsigned.py``, ``TARG``): sigma is the 60-return RMS ending at the decision bar; each event's label; the
label reads the future only inside its own horizon (bars after t + s and before t - 60 never move it); a label that
cannot be computed is NaN, never guessed; the decision bar of a sequence is its anchor - 1; and the switch is off by
default.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from neural_trade.core.config import Config
from neural_trade.core.unsigned import (EVENT_SPECS, UNSIGNED_EVENTS, UNSIGNED_OUTPUT, events_of, head_on,
                                        output_index, split_outputs, unknown_events)
from neural_trade.data.unsigned_targets import bar_sigma, event_rates, labels_at, labels_for_anchors

EVENTS = ("end_k1", "end_k2", "path_k1", "path_k2", "big20")


def _bars(n=420, seed=0, vol=8e-4, bursts=()):
    """Bars of a log-normal walk; ``bursts`` multiplies the returns of bars ``[a, b)`` by ``f`` for each ``(a, b, f)``."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, vol, size=n)
    for a, b, f in bursts:
        r[a:b] *= f
    close = 40_000.0 * np.exp(np.cumsum(r))
    spread = np.abs(rng.normal(0.0, 6.0, size=n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame({"Close": close, "High": np.maximum(open_, close) + spread,
                         "Low": np.minimum(open_, close) - spread})


def _sigma_loop(close, t):
    if t < 60:
        return float("nan")
    return math.sqrt(np.mean([math.log(close[j] / close[j - 1]) ** 2 for j in range(t - 59, t + 1)]))


def _label_loop(df, t, s, event):
    """One label by the reference's definition (NaN where it cannot be computed)."""
    c, hi, lo = (df[k].to_numpy(dtype=float) for k in ("Close", "High", "Low"))
    if t + s >= len(c):
        return float("nan")
    rend = c[t + s] / c[t] - 1.0
    exc = max(max(hi[t + 1:t + s + 1]) / c[t] - 1.0, 1.0 - min(lo[t + 1:t + s + 1]) / c[t])
    spec = EVENT_SPECS[event]
    stat = abs(rend) if spec.kind == "end" else exc
    if spec.uses_sigma:
        sig = _sigma_loop(c, t)
        if not np.isfinite(sig):
            return float("nan")
        thr = spec.k * sig * math.sqrt(s)
    else:
        thr = spec.bps * 1e-4
    return float(stat > thr)


# ------------------------------------------------------------------------------------------------ sigma
def test_bar_sigma_is_the_rms_of_the_60_returns_ending_at_the_bar():
    close = _bars()["Close"].to_numpy()
    sig = bar_sigma(close)
    assert np.isnan(sig[:60]).all() and np.isfinite(sig[60:]).all()
    for t in (60, 61, 100, 250, 419):
        assert sig[t] == pytest.approx(_sigma_loop(close, t), rel=1e-12), t


def test_bar_sigma_is_missing_wherever_a_return_it_reads_is():
    close = _bars()["Close"].to_numpy().copy()
    close[100] = np.nan                         # the returns of bars 100 and 101 are missing
    sig = bar_sigma(close)
    assert np.isnan(sig[100:161]).all()         # every t whose 60 returns include bar 100's or 101's
    assert np.isfinite(sig[60:100]).all() and np.isfinite(sig[161:]).all()
    assert sig[161] == pytest.approx(_sigma_loop(close, 161), rel=1e-12)


# ------------------------------------------------------------------------------------------------ labels
def test_every_event_matches_its_definition_on_every_bar():
    # moves near every threshold, and two bursts of volatility beyond the trailing sigma, so both classes occur
    df = _bars(seed=1, vol=1.5e-3, bursts=((150, 158, 4.0), (300, 304, 5.0)))
    rows = np.arange(0, len(df))
    steps = (5, 10, 15)
    lab = labels_at(df, rows, steps, EVENTS)
    assert lab.shape == (len(df), 3, 5) and lab.dtype == np.float32
    for i, s in enumerate(steps):
        for e, event in enumerate(EVENTS):
            ref = np.array([_label_loop(df, t, s, event) for t in rows])
            np.testing.assert_array_equal(lab[:, i, e], ref.astype(np.float32), err_msg=f"{event} s={s}")
            known = ref[np.isfinite(ref)]
            assert 0 < known.sum() < known.size, f"{event} s={s}: one class only, the test would prove little"


def test_a_label_reads_only_bars_t_minus_60_to_t_plus_s():
    df = _bars(seed=2)
    t, s = 200, 10
    base = labels_at(df, [t], [s], EVENTS)
    moved = df.copy()
    moved.iloc[t + s + 1:] *= 1.5               # every bar after the horizon
    moved.iloc[:t - 60] *= 0.5                  # every bar before the 60 returns sigma reads
    np.testing.assert_array_equal(labels_at(moved, [t], [s], EVENTS), base)
    # and inside the horizon the future does move it: a 5% jump at t + s is a big move by every definition
    jump = df.copy()
    jump.loc[t + s, ["Close", "High", "Low"]] = df.loc[t, "Close"] * 1.05
    assert (labels_at(jump, [t], [s], EVENTS) == 1.0).all()


def _zigzag(n=300, d=1e-4):
    """Closes alternating 100 (1 + d) and 100 (1 - d), high = low = close: sigma is about 2d, every close s bars ahead
    (s even) equals today's, and the furthest excursion (about 2d) stays below one sigma times sqrt(s)."""
    close = np.where(np.arange(n) % 2 == 0, 100.0 * (1.0 + d), 100.0 * (1.0 - d))
    return pd.DataFrame({"Close": close, "High": close.copy(), "Low": close.copy()})


def test_the_end_events_read_the_close_at_t_plus_s_and_the_path_events_the_extremes_inside():
    df = _zigzag()                              # no event happens
    t, s = 150, 10
    assert (labels_at(df, [t], [s], EVENTS) == 0.0).all()
    spike = df.copy()
    spike.loc[t + 3, "High"] = df.loc[t, "Close"] * 1.01      # one high inside the horizon, the close unmoved
    got = labels_at(spike, [t], [s], EVENTS)[0, 0]
    assert dict(zip(EVENTS, got)) == {"end_k1": 0.0, "end_k2": 0.0, "path_k1": 1.0, "path_k2": 1.0, "big20": 0.0}
    dip = df.copy()
    dip.loc[t + s, "Low"] = df.loc[t, "Close"] * 0.99         # the low of the horizon's last bar counts
    assert labels_at(dip, [t], [s], ["path_k1"])[0, 0, 0] == 1.0
    after = df.copy()
    after.loc[t + s + 1, "High"] = df.loc[t, "Close"] * 1.01  # one bar later does not
    assert labels_at(after, [t], [s], ["path_k1"])[0, 0, 0] == 0.0


def test_big20_is_20_bps_of_the_end_move():
    df = pd.DataFrame({"Close": [100.0] * 30, "High": [100.0] * 30, "Low": [100.0] * 30})
    df.loc[5, "Close"] = 100.2 + 1e-6           # bar 0 to bar 5: just beyond 20 bps
    df.loc[12, "Close"] = 100.2 - 1e-6          # bar 7 to bar 12: just inside
    lab = labels_at(df, [0, 7], [5], ["big20", "end_k1"])
    assert lab[0, 0, 0] == 1.0 and lab[1, 0, 0] == 0.0
    assert np.isnan(lab[:, 0, 1]).all()         # end_k1 needs sigma: bars 0 and 7 have no 60 returns


def test_labels_that_cannot_be_computed_are_nan():
    df = _bars(seed=4)
    n = len(df)
    lab = labels_at(df, [10, 59, 60, n - 6, n - 5, n - 1], [5], EVENTS)
    sig_events = [EVENTS.index(e) for e in EVENTS if EVENT_SPECS[e].uses_sigma]
    assert np.isnan(lab[:2][:, 0, sig_events]).all()             # fewer than 60 returns before t
    assert np.isfinite(lab[:2, 0, EVENTS.index("big20")]).all()  # big20 needs no sigma
    assert np.isfinite(lab[2:4]).all()                           # t + 5 is the data's last bar at n - 6
    assert np.isnan(lab[4:]).all()                               # t + 5 beyond the data's end
    holes = df.copy()
    holes.loc[205, "High"] = np.nan
    got = labels_at(holes, [200], [10], EVENTS)[0, 0]
    assert np.isnan(got[[EVENTS.index("path_k1"), EVENTS.index("path_k2")]]).all()
    assert np.isfinite(got[[EVENTS.index("end_k1"), EVENTS.index("big20")]]).all()
    holes.loc[210, "Close"] = np.inf
    assert np.isnan(labels_at(holes, [200], [10], ["end_k1", "big20"])).all()


def test_unknown_events_and_missing_columns_are_refused():
    df = _bars()
    with pytest.raises(ValueError, match="end_k3"):
        labels_at(df, [100], [10], ["end_k3"])
    with pytest.raises(ValueError, match="High and Low"):
        labels_at(df[["Close"]], [100], [10], ["path_k1"])
    labels_at(df[["Close"]], [100], [10], ["end_k1", "big20"])  # the end events need the close only
    with pytest.raises(ValueError, match="outside"):
        labels_at(df, [len(df)], [10], ["end_k1"])
    with pytest.raises(ValueError, match="positive"):
        labels_at(df, [100], [0], ["end_k1"])


def test_labels_for_anchors_label_the_decision_bar_and_are_off_by_default():
    df = _bars()
    anchors = np.arange(100, 300)
    assert labels_for_anchors(Config(), df, anchors) is None
    cfg = Config(UNSIGNED_TARGETS=["path_k2", "end_k1"], HORIZON_STEPS=[10, 15, 20])
    got = labels_for_anchors(cfg, df, anchors)
    np.testing.assert_array_equal(got, labels_at(df, anchors - 1, [10, 15, 20], ["path_k2", "end_k1"]))
    with pytest.raises(ValueError, match="bar frame"):
        labels_for_anchors(cfg, None, anchors)


def test_event_rates_count_only_computable_labels():
    lab = np.array([[[1.0, np.nan]], [[0.0, np.nan]], [[1.0, np.nan]], [[np.nan, np.nan]]])
    np.testing.assert_array_equal(event_rates(lab)[0, 0], 2.0 / 3.0)
    assert np.isnan(event_rates(lab)[0, 1])


# ------------------------------------------------------------------------------------------------ the event list
def test_the_switch_is_off_by_default_and_names_the_five_events():
    cfg = Config()
    assert cfg.UNSIGNED_TARGETS == [] and events_of(cfg) == () and not head_on(cfg)
    assert tuple(UNSIGNED_EVENTS) == EVENTS
    assert unknown_events(["end_k1", "nope", "big20", "x"]) == ["nope", "x"]
    on = Config(UNSIGNED_TARGETS=["big20", "end_k1"])
    assert events_of(on) == ("big20", "end_k1") and head_on(on)


def test_split_outputs_finds_the_head_by_name():
    names = ["price_h0", "direction_h0", UNSIGNED_OUTPUT]
    outs, logits = split_outputs(names, ["a", "b", "c"])
    assert outs == ["a", "b"] and logits == "c" and output_index(names) == 2
    names_mid = [UNSIGNED_OUTPUT, "price_h0"]                   # by name, wherever it is
    assert split_outputs(names_mid, ["c", "a"]) == (["a"], "c")
    assert split_outputs(["price_h0", "direction_h0"], ["a", "b"]) == (["a", "b"], None)
    assert split_outputs(None, ["a"]) == (["a"], None)
    with pytest.raises(ValueError, match="outputs for"):
        split_outputs(names, ["a", "b"])
