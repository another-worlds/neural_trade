"""TrunkInputNorm: frozen per-channel standardisation of the recurrent trunk's input (NT-305).

``Config.TRUNK_INPUT_NORM = 'standardize'`` (default ``'none'``: the layer is not built at all, so
the default graph is today's, bit for bit) puts this layer directly in front of the first recurrent
layer of ``gru_attention`` / ``gru_small``:

    out[..., c] = (x[..., c] - mean_c) / std_c

``mean_c`` and ``std_c`` are non-trainable weights: no gradient reaches them, no batch statistic is
used, so training and inference apply the same affine map, and they are saved and loaded with the
model's weights (``weights.h5``). They are measured ONCE, before the first training step, by
:func:`fit_trunk_input_norm` on training-block windows only (at most ``max_windows`` of them, the
indicators at their initial periods), and stay frozen afterwards. Until measured the layer is the
identity (mean 0, std 1).

Why (acc_recheck_v1 SPEC_binance.md H1, input audit F3): the 82 indicator channels reach the Bi-GRU
with standard deviations from 0.06 to 229, which can saturate the GRU gates.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

logger = logging.getLogger(__name__)

LAYER_NAME = "trunk_input_norm"
#: The floor on std_c: a (near-)constant channel is divided by this instead of by ~0.
STD_FLOOR = 1e-3
#: The default cap on the number of training windows the statistics are measured on.
MAX_WINDOWS = 8192


class TrunkInputNorm(layers.Layer):
    """Input ``[B, L, C]``; output ``(x - mean) / std`` per channel, with frozen ``mean``/``std`` [C]."""

    def __init__(self, num_channels: Optional[int] = None, **kwargs):
        super().__init__(**kwargs)
        self.num_channels = None if num_channels is None else int(num_channels)

    def build(self, input_shape):
        c = int(input_shape[-1]) if self.num_channels is None else self.num_channels
        if int(input_shape[-1]) != c:
            raise ValueError(f"TrunkInputNorm built for {c} channels, input has {input_shape[-1]}")
        self.num_channels = c
        self.mean = self.add_weight(name="mean", shape=(c,), initializer="zeros", trainable=False)
        self.std = self.add_weight(name="std", shape=(c,), initializer="ones", trainable=False)
        super().build(input_shape)

    def call(self, inputs):
        return (inputs - self.mean) / self.std

    def set_statistics(self, mean, std, *, std_floor: float = STD_FLOOR) -> None:
        """Assign ``mean`` and ``max(std, std_floor)`` (each of length C)."""
        mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        std = np.maximum(np.asarray(std, dtype=np.float64).reshape(-1), float(std_floor))
        if mean.shape != (self.num_channels,) or std.shape != (self.num_channels,):
            raise ValueError(f"expected {self.num_channels} statistics, got {mean.shape} / {std.shape}")
        self.mean.assign(mean.astype(np.float32))
        self.std.assign(std.astype(np.float32))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_channels": self.num_channels})
        return cfg


def apply_trunk_input_norm(config, x):
    """``x`` unchanged for ``TRUNK_INPUT_NORM='none'`` (no layer is created), else ``TrunkInputNorm``."""
    mode = str(getattr(config, "TRUNK_INPUT_NORM", "none") or "none").lower()
    if mode == "none":
        return x
    if mode != "standardize":
        raise ValueError(f"TRUNK_INPUT_NORM={mode!r} is not one of none, standardize")
    return TrunkInputNorm(name=LAYER_NAME)(x)


def find_trunk_input_norm(model) -> Optional[TrunkInputNorm]:
    """The model's TrunkInputNorm layer (searched recursively), or None."""
    for layer in getattr(model, "layers", []):
        if isinstance(layer, TrunkInputNorm):
            return layer
        inner = find_trunk_input_norm(layer) if isinstance(layer, tf.keras.Model) else None
        if inner is not None:
            return inner
    return None


def fit_trunk_input_norm(model, X_train, *, max_windows: int = MAX_WINDOWS, std_floor: float = STD_FLOOR,
                         batch_size: int = 512) -> Optional[dict]:
    """Measure and freeze the TrunkInputNorm statistics of ``model`` on ``X_train`` (training-block
    windows only: the caller passes nothing else). No-op returning None when the model has no such
    layer (``TRUNK_INPUT_NORM='none'``).

    At most ``max_windows`` windows are used, evenly spaced over the block (deterministic). The
    model's current weights are used, so calling this right after the model is built measures the
    indicators at their initial periods. Statistics run over every (window, time step) of a channel,
    in float64 (batch means and M2 merged, Chan et al.), over finite values only; a channel with no
    finite value gets mean 0, std 1. Returns a summary dict (also logged)."""
    norm = find_trunk_input_norm(model)
    if norm is None:
        return None
    X = np.asarray(X_train)
    n = int(X.shape[0])
    if n == 0:
        raise ValueError("TRUNK_INPUT_NORM: no training windows to measure the statistics on")
    if n > max_windows:
        idx = np.unique(np.linspace(0, n - 1, int(max_windows)).round().astype(np.int64))
        X = X[idx]
    probe = tf.keras.Model(model.inputs, norm.input)
    c = int(norm.num_channels)
    count = np.zeros(c, dtype=np.float64)
    mean = np.zeros(c, dtype=np.float64)
    m2 = np.zeros(c, dtype=np.float64)
    for start in range(0, X.shape[0], int(batch_size)):
        out = np.asarray(probe(X[start:start + int(batch_size)], training=False), dtype=np.float64)
        out = out.reshape(-1, c)
        finite = np.isfinite(out)
        nb = finite.sum(axis=0).astype(np.float64)
        vals = np.where(finite, out, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mb = np.where(nb > 0, vals.sum(axis=0) / np.maximum(nb, 1.0), 0.0)
        m2b = (np.where(finite, out - mb, 0.0) ** 2).sum(axis=0)
        tot = count + nb
        delta = mb - mean
        safe = np.maximum(tot, 1.0)
        mean = np.where(tot > 0, mean + delta * nb / safe, mean)
        m2 = m2 + m2b + delta ** 2 * count * nb / safe
        count = tot
    std = np.where(count > 0, np.sqrt(m2 / np.maximum(count, 1.0)), 1.0)
    mean = np.where(count > 0, mean, 0.0)
    norm.set_statistics(mean, std, std_floor=std_floor)
    floored = int(np.sum(std < std_floor))
    summary = {"n_windows": int(X.shape[0]), "n_channels": c, "n_floored": floored,
               "std_min": float(std.min()), "std_max": float(std.max())}
    logger.info("TRUNK_INPUT_NORM: statistics of %d channels from %d training windows (std %.4g..%.4g, "
                "%d at the floor %.0e)", c, summary["n_windows"], summary["std_min"], summary["std_max"],
                floored, std_floor)
    return summary
