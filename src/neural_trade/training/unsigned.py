"""The unsigned head in training (NT-320, ``Config.UNSIGNED_TARGETS``): its state on the training model, its start at the
HAR logistic, and its predictions.

* :func:`state_of` gives a ``CustomTrainModel`` its :class:`UnsignedState` (None without the head): the events, the
  position of the head's output (found by its name, ``core.unsigned.UNSIGNED_OUTPUT``) and the names the loss term
  uses in the logs and the mask counters. ``train_step``, ``test_step``, the gradient probe, the calibration pass and the
  preflight split the head's logits off the model's outputs with :meth:`UnsignedState.split` before they read the
  3N + 1 predictive outputs, and pass ``unsigned=(labels, logits)`` to ``custom_loss``, which adds the term
  (``losses/unsigned.py``).
* :func:`fit_unsigned_head` fits the baseline (``evaluation.unsigned.fit_unsigned_baseline``: one L2 logistic per
  horizon and event on the 7 variance-context features the head's skip reads, from the training windows and their
  labels) and sets every horizon's skip to it, before the first step; with the deep kernels at 0 the head's
  probabilities then equal the baseline's.
* :func:`unsigned_outputs` gives a ``TrainResult`` its ``unsigned`` record: the baseline, and per block (test, cal) the
  head's and the baseline's probabilities and the labels, which the stored predictions, the report and ``result.json``
  carry.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from neural_trade.core.horizons import horizon_keys
from neural_trade.core.unsigned import UNSIGNED_OUTPUT, events_of, head_on, output_index, split_outputs
from neural_trade.evaluation.unsigned import BASELINE_C, UnsignedBaseline, fit_unsigned_baseline, sigmoid

logger = logging.getLogger(__name__)

#: the batch size of the forward passes here (inference only)
PREDICT_BATCH = 4096


@dataclass(frozen=True)
class UnsignedState:
    """The unsigned head of one training model: ``events`` (E names), ``output_index`` (the position of the head's
    output among the model's outputs) and ``n_horizons`` (N)."""

    events: Tuple[str, ...]
    output_index: int
    n_horizons: int

    @property
    def keys(self) -> Tuple[str, ...]:
        return tuple(horizon_keys(self.n_horizons))

    @property
    def mask_names(self) -> Tuple[str, ...]:
        """The term's mask counters (``masked_<name>``)."""
        # here, not at the top: losses imports TensorFlow, and serving.predictor loads this module without it (NT-131)
        from neural_trade.losses.unsigned import mask_names

        return mask_names(self.n_horizons)

    @property
    def log_keys(self) -> Tuple[str, ...]:
        """The logged epoch means: ``unsigned_loss`` (the per-horizon BCEs summed, unweighted, like ``dir_loss``) and
        ``unsigned_<h>``; Keras adds ``val_`` on the validation block. The weighted term is ``contrib_unsigned``."""
        return ("unsigned_loss",) + tuple(f"unsigned_{h}" for h in self.keys)

    def split(self, outputs: Sequence[Any], labels=None) -> Tuple[list, Optional[Tuple[Any, Any]]]:
        """``(the model's other outputs, (labels, logits))``: the head's logits taken out of ``outputs`` by position (the
        position of its name), and the argument ``custom_loss`` takes as ``unsigned=``. Raises without labels: a loss
        without its term would be the wrong loss."""
        outs = list(outputs)
        if len(outs) <= self.output_index:
            raise ValueError(f"the unsigned head's output is number {self.output_index}, the model gave {len(outs)}")
        logits = outs.pop(self.output_index)
        if labels is None:
            raise ValueError("UNSIGNED_TARGETS is set but the batch carries no unsigned labels (the datasets' fifth "
                             "element, data.datasets.create_datasets(unsigned_train=..., unsigned_test=...))")
        return outs, (labels, logits)


def output_names_of(model) -> list:
    """The names of ``model``'s outputs in the order its call returns them: its ``base_model``'s (a
    ``CustomTrainModel`` calls it), else its own; [] when neither has names."""
    base = getattr(model, "base_model", None)
    names = getattr(base, "output_names", None) if base is not None else None
    return list(names or getattr(model, "output_names", None) or [])


def split_model_outputs(model, outputs: Sequence[Any]) -> Tuple[Any, Any]:
    """``(the 3N + 1 predictive outputs, the head's logits or None)`` of ``model``'s outputs (a call's or a
    ``predict``'s), the head found by its name (``core.unsigned.split_outputs``). A model without the head gives
    ``outputs`` back as the very object it was passed, untouched, and None: the path without the head reads nothing
    of them (a stand-in model's ``predict`` may return anything)."""
    names = output_names_of(model)
    if output_index(names) is None:
        return outputs, None
    return split_outputs(names, list(outputs))


def state_of(model) -> Optional[UnsignedState]:
    """The :class:`UnsignedState` of a ``CustomTrainModel`` (its ``config``, its output names (:func:`output_names_of`)
    and ``n_horizons``), or None when ``Config.UNSIGNED_TARGETS`` is empty. Refuses a model without the head's
    output."""
    events = events_of(getattr(model, "config", None))
    if not events:
        return None
    idx = output_index(output_names_of(model))
    if idx is None:
        raise ValueError(f"UNSIGNED_TARGETS={list(events)} but the model has no output named {UNSIGNED_OUTPUT!r} "
                         "(models/unsigned_head.py builds it into gru_attention)")
    return UnsignedState(events, idx, int(model.n_horizons))


def batch_labels(data: Sequence[Any]):
    """The unsigned labels of a dataset batch ``(x, y, last_close, ext[, labels])``, or None for a four-element batch."""
    return data[4] if len(data) > 4 else None


# ------------------------------------------------------------------------------------------------ the fitted start
def context_features(model, windows, batch_size: int = PREDICT_BATCH) -> np.ndarray:
    """``[n, 7]`` float64: the variance-context features ``model``'s head reads for ``windows`` (its
    ``variance_context`` layer: the standardised context channels of the window's last bar)."""
    from neural_trade.models.unsigned_head import context_model
    out = context_model(model).predict(np.asarray(windows, dtype=np.float32), batch_size=int(batch_size), verbose=0)
    return np.asarray(out, dtype=np.float64)


def fit_unsigned_head(model, config, windows, labels, *, batch_size: int = PREDICT_BATCH,
                      C: float = BASELINE_C) -> Optional[UnsignedBaseline]:
    """Fit the baseline on the training ``windows`` (model inputs, normalised) and their ``labels`` ``[n, N, E]``, set
    every horizon's skip of ``model`` (a base model or a ``CustomTrainModel``) to it, and return it. None (nothing runs)
    without ``Config.UNSIGNED_TARGETS``."""
    if not head_on(config):
        return None
    from neural_trade.models.unsigned_head import set_skip_weights
    Z = context_features(model, windows, batch_size)
    baseline = fit_unsigned_baseline(Z, np.asarray(labels, dtype=np.float64), events_of(config), C=C)
    set_skip_weights(model, baseline.coef, baseline.intercept)
    rates = np.asarray(baseline.n_pos, float) / np.maximum(np.asarray(baseline.n, float), 1.0)
    expected = {k: round(v, 4) for k, v in baseline.expected_loss().items()}
    logger.info("Unsigned head (NT-320): the HAR logistic fitted on %d training windows (events %s); event rates per "
                "horizon %s; the term's expected value at initialisation (per horizon and total, unweighted) %s",
                len(Z), list(baseline.events), np.round(rates, 4).tolist(), expected)
    return baseline


# ------------------------------------------------------------------------------------------------ predictions
def predict_logits(model, windows, batch_size: int = PREDICT_BATCH) -> np.ndarray:
    """``[n, N, E]`` float64: the head's logits for ``windows`` (one forward pass to the head's output only)."""
    from neural_trade.models.unsigned_head import logits_model
    out = logits_model(model).predict(np.asarray(windows, dtype=np.float32), batch_size=int(batch_size), verbose=0)
    return np.asarray(out, dtype=np.float64)


def block_outputs(model, baseline: UnsignedBaseline, windows, labels,
                  batch_size: int = PREDICT_BATCH) -> Dict[str, np.ndarray]:
    """One block's ``{"prob", "baseline_prob", "label"}``, each ``[n, N, E]``: the head's probabilities, the baseline's
    on the same features, and the labels (NaN masked). A non-finite logit gives a NaN probability (not 0.5)."""
    with np.errstate(invalid="ignore"):
        prob = sigmoid(predict_logits(model, windows, batch_size))
    return {"prob": prob,
            "baseline_prob": baseline.probabilities(context_features(model, windows, batch_size)),
            "label": np.asarray(labels, dtype=np.float64)}


def unsigned_outputs(model, config, baseline: Optional[UnsignedBaseline],
                     blocks: Mapping[str, Tuple[Any, Any]]) -> Optional[Dict[str, Any]]:
    """The ``TrainResult.unsigned`` record: ``events``, ``horizon_steps``, ``baseline`` (``UnsignedBaseline.to_dict``)
    and, per block name in ``blocks`` (``{name: (windows, labels)}``), :func:`block_outputs`. None without the head."""
    if baseline is None:
        return None
    out: Dict[str, Any] = {"events": list(baseline.events), "horizon_steps": [int(s) for s in config.HORIZON_STEPS],
                           "baseline": baseline.to_dict()}
    for name, (windows, labels) in blocks.items():
        if windows is None or labels is None:
            continue
        out[name] = block_outputs(model, baseline, windows, labels)
    return out


__all__ = ["PREDICT_BATCH", "UnsignedState", "batch_labels", "block_outputs", "context_features", "fit_unsigned_head",
           "output_names_of", "predict_logits", "split_model_outputs", "state_of", "unsigned_outputs"]
