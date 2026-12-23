"""NT-394: the volume floor under MFI's and VWAP's volume EWMA (``Config.INDICATOR_VOLUME_FLOOR``).

The defect, the same 0/0 as NT-369's on volume: MFI = 100 P / (P + N + 1e-8) and VWAP = PV / (V + 1e-8) divide by the
volume EWMA. On a stretch without volume it is exactly 0, so a volume of 1e-6 (of the training mean) swings MFI across
its range by the noise's up/down split, and a signed perturbation (a perturbed zero volume can turn negative) makes the
volume EWMA cross 0, where VWAP has no bound at all.

The floor F_v (in the model input's volume units, the training block's mean one-bar volume) adds the slack
s = relu(F_v - V) to the denominator and fills the missing flow at the neutral value: MFI = 100 (P + s/2) / (V + 1e-8 + s),
VWAP = (PV + s tp) / (V + 1e-8 + s). These tests plant zero-volume stretches in an OHLCV window, add noise bounded by
eps0 = 1e-6 to the volume (two classes: signed, uniform on [-eps0, eps0]; non-negative, uniform on [0, eps0]), and check
the bounds derived for bounded noise (``indicators/base.py``, "volume floor"): MFI moves by at most 50 eps0 / F_v points
where the floor binds and 200 eps0 / F_v at its edge; VWAP by at most eps0 R / F_v and 2 eps0 R / F_v, R the window's
typical-price range. Gaussian noise has no fixed bound to test: its largest draw grows with the number of values
perturbed.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import tensorflow as tf

from neural_trade.core.config import STORED_CONFIG_FILL, Config
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.indicators import FamilyContext, Indicators, compute_reference, indicator_instances
from neural_trade.indicators import num_learnable_logits
from neural_trade.models.layers import LearnableIndicators

L = 60
FLOOR = 1e-3              # the value NT-394 recommends: it never binds on the bundled file (smallest volume 4.8e-3)
NOISE = 1e-6              # eps0
DRAWS = 200
MFI_BIND = 50.0 * NOISE / FLOOR          # 0.05 points
MFI_EDGE = 200.0 * NOISE / FLOOR         # 0.2 points
PLANTS = {
    "zero_start": ((0, 6),),       # the first six bars have no volume
    "zero_middle": ((20, L),),     # no volume from bar 20 on: the EWMA decays toward the floor
    "zero_window": ((0, L),),      # no volume at all
}
VOLUME_FAMILIES = ("mfi", "vwap", "obv")


def _window(seed: int, zero=()):
    """One [L, 5] OHLCV window in the model input's units (a random walk of about 0.15 target-scaler units per bar,
    volume lognormal around the training mean 1); the bars of each ``zero`` range [a, b) have no volume."""
    rng = np.random.default_rng(seed)
    close = np.cumsum(np.concatenate([[0.0], rng.normal(0.0, 0.15, L - 1)]))
    up = np.abs(rng.normal(0.0, 0.1, L))
    down = np.abs(rng.normal(0.0, 0.1, L))
    volume = rng.lognormal(0.0, 0.5, L)
    for a, b in zero:
        volume[a:b] = 0.0
    open_ = np.concatenate([[close[0]], close[:-1]])
    return np.stack([open_, close + up, close - down, close, volume], axis=-1).astype(np.float32)


def _batch(plant: str, n: int = 4):
    return np.stack([_window(200 + s, PLANTS[plant]) for s in range(n)])


def _layer(floor: float):
    cfg = Config(INDICATOR_VOLUME_FLOOR=floor)
    return cfg, LearnableIndicators(cfg), num_learnable_logits(cfg)


def _run(layer, n_logits, x):
    return np.concatenate([layer([tf.constant(x[i:i + 400]), tf.zeros([len(x[i:i + 400]), n_logits])]).numpy()
                           for i in range(0, len(x), 400)])


def _columns(cfg):
    names = []
    for name, insts in indicator_instances(cfg).items():
        fam = Indicators.get(name)
        names += [f"{name}[{i}].{ch.name}" for i in range(len(insts)) for ch in fam.channels]
    return names + ["close_raw"]


def _noise(shape, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "signed":
        return rng.uniform(-NOISE, NOISE, shape).astype(np.float32)
    return rng.uniform(0.0, NOISE, shape).astype(np.float32)


def _responses(floor, plant, kind, windows=4, draws=DRAWS):
    """({column name: the largest change}, the windows, {column name: the largest |value|}) of the layer under
    ``draws`` volume-noise draws per window of the plant.

    The noiseless reference runs on the same repeated batch as the noisy one: float32 round-off of the batched EWMA
    depends on the batch's shape (a reference on the 4 windows alone moved CCI by 5e-5, one float32 step of its
    largest values, against the 800-window batch, with no volume in it)."""
    cfg, layer, n_logits = _layer(floor)
    x = _batch(plant, windows)
    rep = np.repeat(x, draws, axis=0)
    base = _run(layer, n_logits, rep)
    noisy = rep.copy()
    noisy[..., 4] += _noise(noisy[..., 4].shape, kind, 11)
    got = _run(layer, n_logits, noisy)
    names = _columns(cfg)
    diff = np.abs(got - base).max(axis=(0, 1))
    scale = np.abs(base).max(axis=(0, 1))
    return dict(zip(names, diff.tolist())), x, dict(zip(names, scale.tolist()))


# ---------------------------------------------------------------------------------------------- the defect
@pytest.mark.parametrize("kind", ["signed", "non_negative"])
def test_the_defect_off_a_zero_volume_start_lets_1e_6_volume_noise_swing_mfi(kind):
    """Floor off (the default): on a window whose first bars have no volume, 1e-6 of volume noise swings MFI by tens of
    points; signed noise also takes VWAP far outside the window's prices (its denominator crosses 0)."""
    assert Config().INDICATOR_VOLUME_FLOOR == 0.0
    resp, x, _ = _responses(0.0, "zero_start", kind, draws=50)
    assert max(v for k, v in resp.items() if k.startswith("mfi[")) > 40.0, resp
    if kind == "signed":
        tp = (x[..., 1] + x[..., 2] + x[..., 3]) / 3.0
        assert max(v for k, v in resp.items() if k.startswith("vwap[")) > 10.0 * float(np.ptp(tp)), resp


# ---------------------------------------------------------------------------------------------- the floor
@pytest.mark.parametrize("kind", ["signed", "non_negative"])
@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_the_floor_bounds_mfi_and_vwap_under_bounded_volume_noise(plant, kind):
    """Criterion: with the floor on, over 200 draws of volume noise bounded by 1e-6 per window, MFI and VWAP stay
    finite and within the derived bounds (where every bar binds, the tight ones); the channels that read no volume do
    not move (beyond float32 round-off of their own values), and the OBV oscillator moves by at most (1 - a) / a x
    eps0 (no floor needed: it never divides)."""
    resp, x, scale = _responses(FLOOR, plant, kind)
    tight = plant == "zero_window"
    tp = (x[..., 1] + x[..., 2] + x[..., 3]) / 3.0
    r = float(np.ptp(tp, axis=1).max())
    vwap_limit = (1.0 if tight else 2.0) * NOISE * r / FLOOR
    for key, v in resp.items():
        assert math.isfinite(v), (plant, kind, key)
        fam = key.split("[")[0]
        if fam == "mfi":
            assert v <= (MFI_BIND if tight else MFI_EDGE) * (1.0 + 1e-3), (plant, kind, key, v)
        elif fam == "vwap":
            assert v <= vwap_limit * 1.01 + 1e-6, (plant, kind, key, v, vwap_limit)
        elif fam == "obv":                  # (1 - a) / a < 20 at period 40, plus float32 rounding of the cumsum
            assert v <= 20.0 * NOISE + 1e-5, (plant, kind, key, v)
        else:                               # no volume read: at most a few float32 steps of the channel's values
            assert v <= 1e-6 * max(1.0, scale[key]), (plant, kind, key, v, scale[key])


def test_the_floor_reads_the_neutral_values_on_a_window_without_volume():
    """No volume at all: MFI reads 50 (no flow either way; today 0, "all outflow") and VWAP the bar's own typical
    price (today 0, the last close's level), up to the 1e-8 guard: F_v / (F_v + 1e-8)."""
    cfg, layer, n_logits = _layer(FLOOR)
    _, off, _ = _layer(0.0)
    x = _batch("zero_window")
    out, today = _run(layer, n_logits, x), _run(off, n_logits, x)
    col = {n: k for k, n in enumerate(_columns(cfg))}
    tp = (x[..., 1] + x[..., 2] + x[..., 3]) / 3.0
    keep = FLOOR / (FLOOR + 1e-8)
    for i in range(3):
        np.testing.assert_allclose(out[..., col[f"mfi[{i}].mfi"]], 50.0 * keep, atol=1e-4)
        np.testing.assert_allclose(out[..., col[f"vwap[{i}].vwap"]], tp * keep, atol=1e-5)
        assert np.all(today[..., col[f"mfi[{i}].mfi"]] == 0.0)
        assert np.all(today[..., col[f"vwap[{i}].vwap"]] == 0.0)


def test_the_floor_changes_nothing_where_the_volume_ewma_is_above_it():
    """Where the volume EWMA is at least F_v (every bar of a window whose volume is at least 0.05 of the mean) the slack
    is exactly 0 and the output is bit for bit today's."""
    x = np.stack([_window(300 + s) for s in range(6)])
    x[..., 4] = np.maximum(x[..., 4], np.float32(0.05))
    _, off, n_logits = _layer(0.0)
    _, on, _ = _layer(FLOOR)
    assert np.array_equal(_run(off, n_logits, x), _run(on, n_logits, x))


def _reference(family, w, floor):
    fam = Indicators.get(family)
    chans = compute_reference(fam, w[:, 3], {p.name: p.default for p in fam.params},
                              series={"open": w[:, 0], "high": w[:, 1], "low": w[:, 2], "volume": w[:, 4]},
                              volume_floor=floor)
    return np.asarray(chans[0][0], np.float64)


@pytest.mark.parametrize("family", ["mfi", "vwap"])
def test_below_the_floor_mfi_and_vwap_shrink_linearly_to_the_neutral_value(family):
    """The mechanism: when the volume EWMA is far below F_v (the planted window's volume times 1e-6), the distance from
    the neutral value is proportional to the volume (doubling it doubles the distance: the denominator is held at F_v).
    Today's form is scale-free instead: doubling a volume far above its 1e-8 guard keeps the ratio, which is why a
    volume of 1e-6 reads like a real one."""
    w = _window(7)
    tp = (w[:, 1].astype(np.float64) + w[:, 2] + w[:, 3]) / 3.0
    keep = FLOOR / (FLOOR + 1e-8)
    neutral = 50.0 * keep if family == "mfi" else tp * keep
    ratios = {}
    for floor, scales in ((FLOOR, (1e-6, 2e-6)), (None, (1e-3, 2e-3))):
        dev = []
        for scale in scales:
            v = w.copy()
            v[:, 4] *= np.float32(scale)
            got = _reference(family, v, floor)
            dev.append(got - (neutral if floor else (50.0 if family == "mfi" else tp)))
        sel = np.abs(dev[0]) > 1e-2 * np.abs(dev[0]).max()
        ratios[floor] = dev[1][sel] / dev[0][sel]
    np.testing.assert_allclose(ratios[FLOOR], 2.0, rtol=2e-2)
    assert np.median(np.abs(ratios[None])) < 1.2, (family, np.median(ratios[None]))


@pytest.mark.stability
def test_the_floor_keeps_gradients_finite_and_reaching_every_learnable_period():
    """D-031: with the floor on, on windows without volume at the start, in the middle and throughout, plus signed
    volume noise, the gradient of a loss on the layer's output is finite for every logit, the meta input and the window,
    and every learnable period receives one."""
    _, layer, n_logits = _layer(FLOOR)
    x0 = np.concatenate([_batch(p, 2) for p in sorted(PLANTS)] + [np.stack([_window(400), _window(401)])])
    x0[..., 4] += _noise(x0[..., 4].shape, "signed", 3)
    x = tf.Variable(x0)
    meta = tf.Variable(np.random.default_rng(5).uniform(-0.5, 0.5, (len(x0), n_logits)).astype(np.float32))
    with tf.GradientTape() as tape:
        out = layer([x, meta])
        loss = tf.reduce_mean(tf.square(out / 100.0))
    logits = layer.get_indicator_trainable_variables()
    grads = tape.gradient(loss, logits + [x, meta])
    assert all(g is not None and np.all(np.isfinite(g.numpy())) for g in grads)
    assert sum(abs(float(g)) > 0 for g in grads[:n_logits]) == n_logits


# ---------------------------------------------------------------------------------------------- the plumbing
def test_the_config_field_is_off_by_default_bounded_and_needs_no_stored_fill_row():
    assert Config().INDICATOR_VOLUME_FLOOR == 0.0
    assert "INDICATOR_VOLUME_FLOOR" not in STORED_CONFIG_FILL
    assert Config.from_stored_dict({}).INDICATOR_VOLUME_FLOOR == 0.0
    Config(INDICATOR_VOLUME_FLOOR=FLOOR).validate()
    for bad in (-1e-3, 0.5, math.nan):
        with pytest.raises(InvalidConfigurationError, match="INDICATOR_VOLUME_FLOOR"):
            Config(INDICATOR_VOLUME_FLOOR=bad).validate()


def test_the_layer_reads_the_floor_once_and_hands_it_to_the_families():
    x = tf.zeros([2, L, 5])
    _, off, _ = _layer(0.0)
    _, on, _ = _layer(FLOOR)
    assert off._context(x).volume_floor is None
    assert on._context(x).volume_floor == pytest.approx(FLOOR)
    cfg = Config()
    built = LearnableIndicators(cfg)
    cfg.override(INDICATOR_VOLUME_FLOOR=FLOOR)
    assert built._context(x).volume_floor is None


def test_family_context_volume_floor_values():
    c = tf.zeros([1, 3])
    assert FamilyContext(c).volume_floor is None
    assert FamilyContext(c, volume_floor=0.0).volume_floor is None
    assert FamilyContext(c, volume_floor=FLOOR).volume_floor == FLOOR
    for bad in (-1e-3, math.inf, math.nan):
        with pytest.raises(ValueError, match="volume_floor"):
            FamilyContext(c, volume_floor=bad)
