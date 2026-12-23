"""The loss term of the unsigned head (NT-320, ``Config.UNSIGNED_TARGETS``): binary cross-entropy per horizon and event.

For a batch of B windows, N horizons and E events, ``labels`` ``[B, N, E]`` (1 the event happened, 0 it did not, NaN
masked: a label that cannot be computed, ``data.unsigned_targets``) and the head's logits ``z`` ``[B, N, E]``:

    BCE_he = sum_b m_bhe * ce(y_bhe, z_bhe) / sum_b m_bhe            (0 when no row of the batch is labelled)
    ce(y, z) = max(z, 0) - z y + log(1 + exp(-|z|))                    (``tf.nn.sigmoid_cross_entropy_with_logits``)
    u_h = mean over the events with at least one labelled row of BCE_he   (0 when none has)
    term = LAMBDA_UNSIGNED * (u_h0 + ... + u_h{N-1})

``m`` is 1 where the label is finite. The reduction follows the direction term's: a mean over the batch per horizon
(here also over the events, so the number of events does not scale the term), summed over the horizons, one weight.
A masked row contributes nothing to the value or the gradient: its logit is replaced by 0 before the cross-entropy,
so even a non-finite logit there cannot reach the gradient.

**At initialisation** the head's logits are the HAR logistic's (``models/unsigned_head.py``), so ``BCE_he`` is that
logistic's cross-entropy on the batch; over the training block its expectation is the logistic's in-sample mean BCE
``train_bce[h, e]`` (``evaluation.unsigned.UnsignedBaseline``): ``E[term] = LAMBDA_UNSIGNED * sum_h mean_e
train_bce[h, e]`` (``UnsignedBaseline.expected_loss``). That is below ``ln 2`` per event, by how much the features
predict it: for a rare event (``end_k2`` happens on 4-6% of the bars) the logistic's BCE is near the binary entropy
of its rate, about 0.2.

The guards are the objective's (``losses.functions._finite_or_zero``): ``unsigned_<h>`` per horizon, ``unsigned_loss``
on the weighted term and ``unsigned_total`` on the new total, each counted into the model's mask counters
(``masked_unsigned_*``). :func:`with_unsigned_term` returns the objective's components with ``total`` including the
term and two more kinds of fields: ``unsigned_val`` (the weighted term as it entered ``total``) and ``unsigned_h*``
(the per-horizon values, unweighted), so every reader that names its fields keeps working.
"""
from __future__ import annotations

import collections
import functools
from typing import Tuple

import tensorflow as tf

from neural_trade.core.horizons import horizon_keys, loss_components_type
# the module, not its names: the Losses registry imports this module while losses.functions is still loading
from neural_trade.losses import functions as _functions
from neural_trade.losses.registry import Losses

#: the term's own fields after the objective's (``unsigned_components_type``)
VALUE_FIELD = "unsigned_val"


def mask_names(n_horizons: int) -> Tuple[str, ...]:
    """The mask-counter names of the term's guards (``masked_<name>`` in the logs), for N horizons."""
    return ("unsigned_loss", "unsigned_total") + tuple(f"unsigned_{h}" for h in horizon_keys(n_horizons))


@functools.lru_cache(maxsize=None)
def unsigned_components_type(n: int):
    """``core.horizons.loss_components_type(n)`` with ``unsigned_val`` and ``unsigned_h0 .. unsigned_h{n-1}`` after its
    fields (one class per N, cached, so components of one model always share a type)."""
    base = loss_components_type(n)
    fields = tuple(base._fields) + (VALUE_FIELD,) + tuple(f"unsigned_{h}" for h in horizon_keys(n))
    return collections.namedtuple(f"UnsignedLossComponents{n}", fields)


def per_horizon_bce(labels, logits) -> list:
    """``[u_h0, ..., u_h{N-1}]``: the masked BCE of the module docstring, one scalar per horizon (unguarded)."""
    labels = tf.cast(labels, tf.float32)
    logits = tf.cast(logits, tf.float32)
    labelled = tf.math.is_finite(labels)
    y = tf.where(labelled, labels, tf.zeros_like(labels))
    z = tf.where(labelled, logits, tf.zeros_like(logits))
    ce = tf.where(labelled, tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=z), tf.zeros_like(z))
    count = tf.reduce_sum(tf.cast(labelled, tf.float32), axis=0)                 # [N, E]
    per_event = tf.math.divide_no_nan(tf.reduce_sum(ce, axis=0), count)           # [N, E]
    present = tf.cast(count > 0.0, tf.float32)
    per_h = tf.math.divide_no_nan(tf.reduce_sum(per_event * present, axis=1), tf.reduce_sum(present, axis=1))
    return tf.unstack(per_h, num=int(logits.shape[1]))


@Losses.register(name="unsigned_event_bce", tags=["classification", "unsigned", "proper"])
def unsigned_event_bce(model, labels, logits):
    """The term before its weight and its guards: ``u_h0 + ... + u_h{N-1}`` of the module docstring (the Losses
    registry's component tier; ``model`` is that tier's first parameter and is not read). The training path adds the
    weighted, guarded term through :func:`with_unsigned_term`."""
    del model
    return _functions._sum_in_order(per_horizon_bce(labels, logits))


def with_unsigned_term(model, components, labels, logits):
    """The objective's ``components`` with the unsigned term added to ``total`` (module docstring), as
    :func:`unsigned_components_type`. ``model.lambda_unsigned`` is the weight; the guards count into ``model``'s mask
    counters."""
    n = int(logits.shape[1])
    keys = horizon_keys(n)
    u_h = [_functions._finite_or_zero(model, u, f"unsigned_{h}") for u, h in zip(per_horizon_bce(labels, logits), keys)]
    term = tf.cast(model.lambda_unsigned, tf.float32) * _functions._sum_in_order(u_h)
    term = _functions._finite_or_zero(model, term, "unsigned_loss")
    total = _functions._finite_or_zero(model, components.total + term, "unsigned_total")
    return unsigned_components_type(n)(*components._replace(total=total), term, *u_h)


__all__ = ["VALUE_FIELD", "mask_names", "per_horizon_bce", "unsigned_components_type", "unsigned_event_bce",
           "with_unsigned_term"]
