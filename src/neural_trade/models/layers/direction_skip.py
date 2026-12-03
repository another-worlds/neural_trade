"""The DIRECTION_SKIP linear logit: frozen feature standardisation and a fitted start (NT-307).

Why (acc_recheck_v1 REPORT C0): the skip reads 8 unstandardised features (scaled-dollar trailing
changes with sd 0.4-5.3 plus a log volatility), starts from a glorot kernel and, with Adam at 1e-3
over 150-800 steps, stays at its random start: an untrained, often anti-predictive logit.

Two switches, both off by default (the default graph is today's, bit for bit; golden run):

* ``Config.DIRECTION_SKIP_STANDARDIZE = True`` puts :class:`DirectionSkipNorm` between the skip
  features and the per-horizon skip Dense layers: ``(f - mean) / std`` per feature, with ``mean`` and
  ``std`` non-trainable weights (saved and loaded with ``weights.h5``), measured once before the first
  training step on the training-block windows only, by :func:`fit_direction_skip`. Until measured it is
  the identity. Same pattern as ``TrunkInputNorm`` (NT-305).
* ``Config.DIRECTION_SKIP_INIT``: ``'glorot'`` (today), ``'zero'`` (the skip kernel starts at 0) or
  ``'logistic'``: before the first step, :func:`fit_direction_skip` fits, per horizon, an L2 logistic
  regression of the training-block direction labels (the loss's rule and deadband mask,
  ``metrics.direction_labels.direction_labels_np`` with ``DIR_DEADBAND_BPS``) on the skip features as
  the head sees them (standardised when the other switch is on), and writes its coefficients into the
  ``direction_<h>_skip`` kernel and its intercept into the ``direction_<h>_logit`` bias. The skip path's
  initial logit is then exactly the fit's; with ``DIRECTION_DEEP_ZERO_INIT`` the whole head starts at
  the fitted P(up). ``Config.validate`` refuses 'logistic' without ``DIRECTION_DEEP_ZERO_INIT`` (NT-322):
  a glorot deep kernel adds a random logit that moves the initial P(up) far from the fit (up to 0.5 on the
  reference data, qa-deep on NT-307), so the fitted start would be lost.

The fit minimises ``mean BCE + DIRECTION_SKIP_L2 * ||w||^2`` over the masked training windows (the
intercept is not penalised), i.e. the direction BCE (a mean over masked samples) plus the Keras
``L2(DIRECTION_SKIP_L2)`` the skip Dense carries. In scikit-learn's parametrisation
(``C * sum(log loss) + ||w||^2 / 2``) that is ``C = 1 / (2 * n_masked * DIRECTION_SKIP_L2)``
(:func:`sklearn_c`); ``DIRECTION_SKIP_L2 = 0`` is the unpenalised fit (``penalty=None``). It is solved
by Newton's method in float64.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from neural_trade.metrics.direction_labels import direction_labels_np

logger = logging.getLogger(__name__)

FEATURES_LAYER = "direction_skip_features"
NORM_LAYER = "direction_skip_norm"
#: The floor on the standardisation's std (as TrunkInputNorm's).
STD_FLOOR = 1e-3
#: Fewer masked training windows of either class than this: no fit (kernel 0, bias 0), with a warning.
MIN_PER_CLASS = 10
INITS = ("glorot", "zero", "logistic")


class DirectionSkipNorm(layers.Layer):
    """Input ``[B, F]``; output ``(x - mean) / std`` per feature, with frozen ``mean``/``std`` [F]."""

    def __init__(self, num_features: Optional[int] = None, **kwargs):
        super().__init__(**kwargs)
        self.num_features = None if num_features is None else int(num_features)

    def build(self, input_shape):
        f = int(input_shape[-1]) if self.num_features is None else self.num_features
        if int(input_shape[-1]) != f:
            raise ValueError(f"DirectionSkipNorm built for {f} features, input has {input_shape[-1]}")
        self.num_features = f
        self.mean = self.add_weight(name="mean", shape=(f,), initializer="zeros", trainable=False)
        self.std = self.add_weight(name="std", shape=(f,), initializer="ones", trainable=False)
        super().build(input_shape)

    def call(self, inputs):
        return (inputs - self.mean) / self.std

    def set_statistics(self, mean, std, *, std_floor: float = STD_FLOOR) -> None:
        """Assign ``mean`` and ``max(std, std_floor)`` (each of length F)."""
        mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        std = np.maximum(np.asarray(std, dtype=np.float64).reshape(-1), float(std_floor))
        if mean.shape != (self.num_features,) or std.shape != (self.num_features,):
            raise ValueError(f"expected {self.num_features} statistics, got {mean.shape} / {std.shape}")
        self.mean.assign(mean.astype(np.float32))
        self.std.assign(std.astype(np.float32))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_features": self.num_features})
        return cfg


def skip_init(config) -> str:
    """``Config.DIRECTION_SKIP_INIT``, lower-cased (``'glorot'`` when absent)."""
    mode = str(getattr(config, "DIRECTION_SKIP_INIT", "glorot") or "glorot").lower()
    if mode not in INITS:
        raise ValueError(f"DIRECTION_SKIP_INIT={mode!r} is not one of {', '.join(INITS)}")
    return mode


def skip_kernel_initializer(config) -> Optional[str]:
    """The skip Dense's ``kernel_initializer``: ``None`` for ``'glorot'`` (the argument is not passed:
    Keras's own default, today's graph), ``'zeros'`` otherwise (``'logistic'`` overwrites it with the
    fit before the first step)."""
    return None if skip_init(config) == "glorot" else "zeros"


def apply_direction_skip_norm(config, x):
    """``x`` unchanged without ``Config.DIRECTION_SKIP_STANDARDIZE`` (no layer is created), else
    :class:`DirectionSkipNorm` named ``direction_skip_norm``."""
    if not bool(getattr(config, "DIRECTION_SKIP_STANDARDIZE", False)):
        return x
    return DirectionSkipNorm(name=NORM_LAYER)(x)


def needs_fit(config) -> bool:
    """Whether :func:`fit_direction_skip` has anything to do for ``config``."""
    if not bool(getattr(config, "DIRECTION_SKIP", False)):
        return False
    return bool(getattr(config, "DIRECTION_SKIP_STANDARDIZE", False)) or skip_init(config) == "logistic"


def sklearn_c(n_masked: int, l2: float) -> Optional[float]:
    """scikit-learn's ``C`` for the same objective: ``1 / (2 n l2)``; ``None`` (no penalty) at ``l2 = 0``."""
    return None if float(l2) == 0.0 else 1.0 / (2.0 * int(n_masked) * float(l2))


def fit_l2_logistic(X, y, l2: float, *, max_iter: int = 100, tol: float = 1e-10):
    """``(w, b)`` minimising ``mean(log(1 + e^z) - y z) + l2 ||w||^2``, ``z = X w + b`` (float64 Newton
    with step halving; the intercept is not penalised)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, f = X.shape
    A = np.hstack([X, np.ones((n, 1))])
    pen = np.full(f + 1, 2.0 * float(l2))
    pen[-1] = 0.0
    ridge = 1e-12  # keeps the Hessian invertible at l2 = 0 on degenerate features

    def objective(theta):
        z = A @ theta
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(pen * theta ** 2))

    theta = np.zeros(f + 1)
    base = y.mean()
    theta[-1] = np.log(base / (1.0 - base))
    obj = objective(theta)
    for _ in range(int(max_iter)):
        z = A @ theta
        p = 0.5 * (1.0 + np.tanh(0.5 * z))   # a stable sigmoid
        grad = A.T @ (p - y) / n + pen * theta
        hess = (A * (p * (1.0 - p))[:, None]).T @ A / n + np.diag(pen + ridge)
        step = np.linalg.solve(hess, grad)
        t = 1.0
        while True:
            cand = theta - t * step
            new = objective(cand)
            if new <= obj or t < 1e-8:
                break
            t *= 0.5
        theta, improvement, obj = cand, obj - new, new
        if np.max(np.abs(t * step)) < tol or abs(improvement) < tol * 1e-2:
            break
    return theta[:-1], float(theta[-1])


def _features(model, layer_name: str, X, batch_size: int) -> np.ndarray:
    probe = tf.keras.Model(model.inputs, model.get_layer(layer_name).output)
    X = np.asarray(X)
    parts = [np.asarray(probe(X[s:s + int(batch_size)], training=False), dtype=np.float64)
             for s in range(0, X.shape[0], int(batch_size))]
    return np.concatenate(parts, axis=0)


def fit_direction_skip(model, config, X_train, y_train_raw, last_close_train, *,
                       batch_size: int = 4096, std_floor: float = STD_FLOOR) -> Optional[dict]:
    """Measure the skip standardisation and/or fit the logistic start of ``model``'s DIRECTION_SKIP on
    the TRAINING windows ``X_train`` (model inputs) with their raw target deltas ``y_train_raw``
    ``[N, n_horizons]`` and last closes; the caller passes nothing else. No-op returning None when
    :func:`needs_fit` is false. Uses the model's current weights (call it right after building).
    Returns a summary dict (also logged)."""
    if not needs_fit(config):
        return None
    X = np.asarray(X_train)
    if X.shape[0] == 0:
        raise ValueError("DIRECTION_SKIP: no training windows to fit on")
    summary: dict = {"n_windows": int(X.shape[0])}
    raw = _features(model, FEATURES_LAYER, X, batch_size)
    feats = raw
    if bool(getattr(config, "DIRECTION_SKIP_STANDARDIZE", False)):
        norm = model.get_layer(NORM_LAYER)
        finite = np.isfinite(raw)
        cnt = finite.sum(axis=0)
        vals = np.where(finite, raw, 0.0)
        mean = np.where(cnt > 0, vals.sum(axis=0) / np.maximum(cnt, 1), 0.0)
        var = np.where(finite, raw - mean, 0.0) ** 2
        std = np.where(cnt > 0, np.sqrt(var.sum(axis=0) / np.maximum(cnt, 1)), 1.0)
        norm.set_statistics(mean, std, std_floor=std_floor)
        summary.update(norm_mean=[float(v) for v in mean], norm_std=[float(v) for v in std])
        logger.info("DIRECTION_SKIP_STANDARDIZE: statistics of %d features from %d training windows "
                    "(std %.4g..%.4g)", raw.shape[1], X.shape[0], float(std.min()), float(std.max()))
        feats = _features(model, NORM_LAYER, X, batch_size)   # what the skip Dense reads (float32 map)

    if skip_init(config) == "logistic":
        y = np.asarray(y_train_raw, dtype=np.float64)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if y.shape[0] != X.shape[0]:
            raise ValueError(f"DIRECTION_SKIP_INIT logistic: {X.shape[0]} windows but {y.shape[0]} targets")
        l2 = float(getattr(config, "DIRECTION_SKIP_L2", 0.0))
        labels = direction_labels_np(y, last_close_train, float(getattr(config, "DIR_DEADBAND_BPS", 0.0)))
        row_ok = np.all(np.isfinite(feats), axis=1)
        fits = {}
        for h, (lab, mask) in labels.items():
            use = mask & row_ok
            n_up = int(lab[use].sum())
            n_down = int(use.sum()) - n_up
            kernel = model.get_layer(f"direction_{h}_skip").kernel
            bias = model.get_layer(f"direction_{h}_logit").bias
            if min(n_up, n_down) < MIN_PER_CLASS:
                logger.warning("DIRECTION_SKIP_INIT logistic: %s has %d up / %d down masked training windows; "
                               "no fit, the skip kernel and bias start at 0", h, n_up, n_down)
                w, b = np.zeros(feats.shape[1]), 0.0
            else:
                w, b = fit_l2_logistic(feats[use], lab[use], l2)
            kernel.assign(w.reshape(-1, 1).astype(np.float32))
            bias.assign(np.asarray([b], dtype=np.float32))
            fits[h] = {"n_masked": int(use.sum()), "n_up": n_up, "coef": [float(v) for v in w],
                       "intercept": float(b), "sklearn_C": sklearn_c(int(use.sum()), l2)}
            logger.info("DIRECTION_SKIP_INIT logistic: %s fitted on %d masked training windows "
                        "(%d up), |w| %.4g, b %.4g", h, int(use.sum()), n_up, float(np.linalg.norm(w)), b)
        summary["logistic"] = fits
    return summary
