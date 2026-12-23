"""The unsigned head of ``gru_attention`` (NT-320): one logit per horizon and unsigned event.

With ``Config.UNSIGNED_TARGETS`` non-empty (E events, N horizons) the model gains one output, named
:data:`neural_trade.core.unsigned.UNSIGNED_OUTPUT` (``unsigned_logits``), of shape ``[B, N, E]``, after the 3N + 1
outputs it always had. For horizon ``h`` and event ``e`` the logit is

    z_he = (c @ A_h + a_h)_e + (t_h @ D_h)_e

- ``c`` ``[B, 7]``: the variance-context features of the decision bar (``Config.VARIANCE_CONTEXT``, NT-306), the layer
  ``variance_context``: standardised on the training block, the same values the variance heads read;
- ``A_h`` ``[7, E]`` and ``a_h`` ``[E]``: the linear skip ``unsigned_<h>_linear``, set before the first step to the
  coefficients of the HAR logistic fitted on the training block (``training.unsigned.fit_unsigned_head``,
  ``evaluation.unsigned.fit_unsigned_baseline``);
- ``t_h``: the horizon's tower (the 16 units every head of that horizon reads) and ``D_h`` the bias-free deep kernel
  ``unsigned_<h>_deep``, initialised at exactly 0.

So at initialisation ``z = c @ A + a``: the head's probabilities ``sigmoid(z)`` are the baseline's, and the deep part
can only add what the trunk knows beyond the seven features (the pattern of D-073's direction skip:
``DIRECTION_SKIP_INIT: logistic`` with ``DIRECTION_DEEP_ZERO_INIT``). With the deep kernel at 0, the trunk receives no
gradient from this head on the first step; it does once ``D_h`` has moved.

The layers are all named, created after every layer of the 3N + 1 outputs, and initialised with zeros (which draw no
random numbers), so building the head changes neither the auto-numbered names nor the initial weights of the rest of
the model; with the switch off nothing here is called and the graph is today's.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from neural_trade.core.horizons import horizon_keys
from neural_trade.core.unsigned import UNSIGNED_OUTPUT, events_of

#: The layer whose output is the head's linear input (``models/gru_attention._split_variance_context``).
CONTEXT_LAYER = "variance_context"


def skip_layer_name(h: str) -> str:
    """The linear skip's layer. Not ``*_skip``: the maths preflight finds the direction skip's variables by the
    marker ``_skip/`` (``training/preflight_maths.FAMILY_MARKERS``); the direction term reaches no variable here."""
    return f"unsigned_{h}_linear"


def deep_layer_name(h: str) -> str:
    return f"unsigned_{h}_deep"


def _stack_horizons(ts):
    return tf.stack(ts, axis=1)


def build_unsigned_head(config, var_context, towers: Sequence) -> tf.Tensor:
    """The ``[B, N, E]`` logits output, from the ``[B, 7]`` context and one tower tensor per horizon."""
    events = events_of(config)
    if not events:
        raise ValueError("build_unsigned_head: UNSIGNED_TARGETS is empty")
    if var_context is None:
        raise ValueError("UNSIGNED_TARGETS needs VARIANCE_CONTEXT on: the head's linear part reads its features")
    keys = horizon_keys(len(towers))
    n_e = len(events)
    per_horizon = []
    for h, tower in zip(keys, towers):
        skip = layers.Dense(n_e, kernel_initializer="zeros", bias_initializer="zeros",
                            name=skip_layer_name(h))(var_context)
        deep = layers.Dense(n_e, use_bias=False, kernel_initializer="zeros", name=deep_layer_name(h))(tower)
        per_horizon.append(layers.Add(name=f"unsigned_{h}_logit")([skip, deep]))
    return layers.Lambda(_stack_horizons, name=UNSIGNED_OUTPUT)(per_horizon)


def base_of(model: tf.keras.Model) -> tf.keras.Model:
    """The Keras model that holds the layers: a ``CustomTrainModel``'s ``base_model``, else ``model`` itself."""
    return getattr(model, "base_model", None) or model


def set_skip_weights(model: tf.keras.Model, coef: np.ndarray, intercept: np.ndarray) -> None:
    """Set every horizon's skip of ``model`` (a base model or a ``CustomTrainModel``) to ``coef`` ``[N, F, E]`` and
    ``intercept`` ``[N, E]`` (the fitted logistic)."""
    coef = np.asarray(coef, dtype=np.float32)
    intercept = np.asarray(intercept, dtype=np.float32)
    base = base_of(model)
    for i, h in enumerate(horizon_keys(coef.shape[0])):
        layer = base.get_layer(skip_layer_name(h))
        kernel, bias = layer.get_weights()
        if kernel.shape != coef[i].shape or bias.shape != intercept[i].shape:
            raise ValueError(f"{layer.name}: kernel {kernel.shape} and bias {bias.shape} against the fitted "
                             f"{coef[i].shape} and {intercept[i].shape}")
        layer.set_weights([coef[i], intercept[i]])


def context_model(model: tf.keras.Model) -> tf.keras.Model:
    """A model from ``model``'s input to its ``variance_context`` layer: the features the head's skip reads."""
    base = base_of(model)
    return tf.keras.Model(base.inputs, base.get_layer(CONTEXT_LAYER).output)


def logits_model(model: tf.keras.Model) -> tf.keras.Model:
    """A model from ``model``'s input to the head's output (the ``[B, N, E]`` logits) only."""
    base = base_of(model)
    return tf.keras.Model(base.inputs, base.get_layer(UNSIGNED_OUTPUT).output)


__all__ = ["CONTEXT_LAYER", "base_of", "build_unsigned_head", "context_model", "deep_layer_name", "logits_model",
           "set_skip_weights", "skip_layer_name"]
