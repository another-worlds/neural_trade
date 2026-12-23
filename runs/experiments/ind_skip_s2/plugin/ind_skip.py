"""NT-450, the screen's plug-in: the direction skip reads 19 scale-free indicators of the 60-bar window instead of 8 trailing returns.

Loaded through ``Config.PLUGINS_DIR``; nothing in src/ changes. ``gru_attention`` builds its skip features and hands them to
``apply_direction_skip_norm``. The plug-in replaces that function: it takes the series window from which the features came, computes the
indicators from it in a layer of the SAME name (``direction_skip_features``), and calls the original function. So the frozen
standardisation and the logistic start (models/layers/direction_skip.py) work on the new features unchanged, and every other part
of the network is as before. The numbers equal ``features.indicators`` (check_plugin.py).
"""
import logging
import math

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from neural_trade.models import gru_attention as G
from neural_trade.models.layers.direction_skip import FEATURES_LAYER

logger = logging.getLogger("neural_trade.ind_skip")
L, EPS = 60, 1e-12


def _ladder(p_max, k, p_min=4.0):
    return np.exp(np.linspace(math.log(p_min), math.log(p_max), k)).round(2).tolist()


P = dict(rsi=_ladder(60, 4), dist=_ladder(60, 4), boll=_ladder(60, 3, 8.0), flow=_ladder(60, 3, 8.0), stoch=_ladder(60, 3, 8.0), va=[4.0, 15.0], vb=[30.0, 60.0])
N_FEATURES = 19


def _w(p, n):
    """EMA weights of the last ``n`` bars, oldest first, normalised to one."""
    w = (1.0 - 2.0 / (p + 1.0)) ** np.arange(n)[::-1]
    return tf.constant(w / w.sum(), tf.float32)


def indicator_features(x, series):
    """``[B, 60, S]`` (prices relative to the last close, in one common unit; volume in any unit) -> ``[B, 19]``."""
    hi, lo, c, v = (x[:, :, series.index(k)] for k in ("high", "low", "close", "volume"))
    d, last = c[:, 1:] - c[:, :-1], c[:, -1]
    v1, ema = v[:, 1:], lambda t, p: tf.linalg.matvec(t, _w(p, int(t.shape[1])))
    cols = []
    for p in P["rsi"]:
        u, n = ema(tf.nn.relu(d), p), ema(tf.nn.relu(-d), p)
        cols.append((u - n) / (u + n + EPS))
    for p in P["dist"]:
        cols.append((last - ema(c, p)) / tf.sqrt(ema(d * d, p) * p + EPS))
    for p in P["boll"]:
        m = ema(c, p)
        cols.append((last - m) / (tf.sqrt(ema(tf.square(c - m[:, None]), p)) + 1e-7))
    for p in P["flow"]:
        cols.append(ema(tf.sign(d) * v1, p) / (ema(v1, p) + 1e-6))
    for p in P["stoch"]:
        k = max(int(round(p)), 2)
        hh, ll = tf.reduce_max(hi[:, -k:], axis=1), tf.reduce_min(lo[:, -k:], axis=1)
        cols.append((last - ll) / tf.where(hh > ll, hh - ll, tf.ones_like(hh)) - 0.5)
    for a, b in zip(P["va"], P["vb"]):
        cols.append(tf.math.log(ema(d * d, a) + EPS) - tf.math.log(ema(d * d, b) + EPS))
    return tf.stack(cols, axis=1)


_original = G.apply_direction_skip_norm


def apply_direction_skip_norm(config, x):
    """The original function on the indicators of the window that ``x`` (today's skip features) was computed from."""
    old = x._keras_history.layer
    if old.name != FEATURES_LAYER:
        raise RuntimeError(f"ind_skip: expected the layer {FEATURES_LAYER!r}, got {old.name!r}")
    channel = old.input._keras_history.layer
    if channel.name != "close_channel":
        raise RuntimeError(f"ind_skip: expected the skip to read 'close_channel', got {channel.name!r}")
    window, series = channel.input, tuple(config.INPUT_SERIES)
    if tuple(window.shape[1:]) != (L, len(series)):
        raise RuntimeError(f"ind_skip: a window of {L} bars and {len(series)} series was expected, got {window.shape}")
    logger.warning("ind_skip plug-in: the direction skip reads %d indicators of the window", N_FEATURES)
    return _original(config, layers.Lambda(lambda t: indicator_features(t, series), name=FEATURES_LAYER)(window))


G.apply_direction_skip_norm = apply_direction_skip_norm
