"""Unsigned targets (NT-320): will the move be big, in either direction.

The size of a move is far more predictable than its sign. On the Binance BTC/USDT folds of acc_recheck_v1 a
logistic regression on seven trailing-variance and calendar features reaches an AUC of 0.57-0.64 on the
volatility-scaled events below and 0.65-0.79 on a 20 bps move, against 0.527 for direction
(``runs/experiments/acc_recheck_v1/cpu_recheck/cpu-unsigned/``: ``unsigned.py`` defines the events, ``summary_unsigned.json``
holds the AUCs). ``Config.UNSIGNED_TARGETS`` lists the events a run predicts; empty (the default) builds no head.

The events, for a decision bar t (a window's last bar, ``anchor - 1``; ``C``, ``H``, ``L`` the bars' close, high and
low) and a horizon of ``s`` bars (``Config.HORIZON_STEPS``):

* ``end_k1``, ``end_k2``: ``|C[t+s] / C[t] - 1| > k sigma_t sqrt(s)`` with k = 1, 2: the move from the decision bar's
  close to the close ``s`` bars later is beyond k trailing sigmas;
* ``path_k1``, ``path_k2``: ``max_{j=1..s} max(H[t+j] / C[t] - 1, 1 - L[t+j] / C[t]) > k sigma_t sqrt(s)``: the high or
  the low of the next ``s`` bars reaches k trailing sigmas;
* ``big20``: ``|C[t+s] / C[t] - 1| > 20 bps``.

``sigma_t`` is the root mean square of the 60 one-bar log returns ending at bar t (``r_j = ln(C_j / C_{j-1})`` for
j = t-59 .. t): it reads bars t-60 .. t only. The labels read the future only as labels
(``data.unsigned_targets``); this module holds the event table and the name of the model output that carries them,
so every layer (``core.config`` included) can import it.

The head's output is ONE extra model output, named :data:`UNSIGNED_OUTPUT`, after the 3N + 1 predictive outputs: the
logits ``[B, N, E]`` (N horizons, E events in ``Config.UNSIGNED_TARGETS`` order). Code that reads the model's outputs
recognises it by that name (:func:`output_index`, :func:`split_outputs`), never by counting: a counting reader
(``core.horizons.n_from_outputs``) refuses 3N + 2 outputs instead of misreading them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

#: the events, in the order of acc_recheck_v1's ``unsigned.py`` (``TNAMES``)
UNSIGNED_EVENTS: Tuple[str, ...] = ("end_k1", "end_k2", "path_k1", "path_k2", "big20")

#: the layer name of the head's output (logits [B, N, E])
UNSIGNED_OUTPUT = "unsigned_logits"

#: the one-bar log returns in ``sigma_t`` (bars, ending at the decision bar)
SIGMA_RETURNS = 60


@dataclass(frozen=True)
class EventSpec:
    """One event: ``kind`` "end" (the move from the decision bar's close to the close ``s`` bars later) or "path"
    (the furthest high or low within the next ``s`` bars), against ``k`` trailing sigmas times ``sqrt(s)`` or a fixed
    ``bps`` threshold (exactly one of the two is set)."""

    name: str
    kind: str
    k: Optional[float] = None
    bps: Optional[float] = None

    @property
    def uses_sigma(self) -> bool:
        return self.k is not None

    def describe(self) -> str:
        what = "|close[t+s] / close[t] - 1|" if self.kind == "end" else \
            "max over the next s bars of max(high / close[t] - 1, 1 - low / close[t])"
        thr = f"{self.k:g} sigma_t sqrt(s)" if self.uses_sigma else f"{self.bps:g} bps"
        return f"{what} > {thr}"


EVENT_SPECS = {
    "end_k1": EventSpec("end_k1", "end", k=1.0),
    "end_k2": EventSpec("end_k2", "end", k=2.0),
    "path_k1": EventSpec("path_k1", "path", k=1.0),
    "path_k2": EventSpec("path_k2", "path", k=2.0),
    "big20": EventSpec("big20", "end", bps=20.0),
}


def unknown_events(names: Sequence[Any]) -> List[str]:
    """The entries of ``names`` that are not events (:data:`UNSIGNED_EVENTS`), in order."""
    return [str(n) for n in names if str(n) not in EVENT_SPECS]


def events_of(config) -> Tuple[str, ...]:
    """``Config.UNSIGNED_TARGETS`` as a tuple of names (empty: no head; a config without the field has none)."""
    return tuple(str(n) for n in (getattr(config, "UNSIGNED_TARGETS", None) or ()))


def head_on(config) -> bool:
    """Whether ``config`` builds the unsigned head."""
    return bool(events_of(config))


def output_index(output_names: Optional[Sequence[str]]) -> Optional[int]:
    """The position of the head's output among a model's ``output_names``, or None (no head)."""
    names = list(output_names or ())
    hits = [i for i, n in enumerate(names) if str(n) == UNSIGNED_OUTPUT]
    if len(hits) > 1:
        raise ValueError(f"{len(hits)} outputs are named {UNSIGNED_OUTPUT!r}")
    return hits[0] if hits else None


def model_output_index(model) -> Optional[int]:
    """:func:`output_index` of a Keras model (its own ``output_names``, or its ``base_model``'s)."""
    names = getattr(model, "output_names", None)
    if not names and getattr(model, "base_model", None) is not None:
        names = getattr(model.base_model, "output_names", None)
    return output_index(names)


def config_problems(config) -> List[str]:
    """Why ``config``'s ``UNSIGNED_TARGETS`` cannot be built, one message per problem, each naming the field (empty:
    fine). ``Config.validate`` refuses a configuration with any: a value that is not a list of names, an unknown or a
    repeated event, a head without the variance-context features its linear part reads (``VARIANCE_CONTEXT``), and,
    with no head, a ``LOSS_WEIGHT_SCHEDULE`` or ``ABLATE_LAMBDAS`` that names its weight (nothing would read it)."""
    raw = getattr(config, "UNSIGNED_TARGETS", None)
    if raw is None:
        return []
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        return [f"UNSIGNED_TARGETS must be a list of event names (some of {list(UNSIGNED_EVENTS)}), got {raw!r}"]
    problems = []
    unknown = unknown_events(raw)
    if unknown:
        problems.append(f"UNSIGNED_TARGETS names unknown event(s) {unknown}; the events are {list(UNSIGNED_EVENTS)}")
    names = [str(n) for n in raw]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        problems.append(f"UNSIGNED_TARGETS lists {repeated} more than once")
    if names and not bool(getattr(config, "VARIANCE_CONTEXT", False)):
        problems.append("UNSIGNED_TARGETS needs VARIANCE_CONTEXT on: the head's linear part is the HAR logistic on the "
                        "7 variance-context features of the decision bar, which only VARIANCE_CONTEXT puts into the "
                        f"window (got UNSIGNED_TARGETS={names} with VARIANCE_CONTEXT off)")
    if not names:   # no head: its weight exists on no model, so a schedule or an ablation of it would do nothing
        schedule = getattr(config, "LOSS_WEIGHT_SCHEDULE", None)
        if isinstance(schedule, dict) and "lambda_unsigned" in schedule:
            problems.append("LOSS_WEIGHT_SCHEDULE schedules lambda_unsigned, but UNSIGNED_TARGETS is empty: without the "
                            "unsigned head nothing reads that weight")
        if "LAMBDA_UNSIGNED" in list(getattr(config, "ABLATE_LAMBDAS", None) or []):
            problems.append("ABLATE_LAMBDAS names LAMBDA_UNSIGNED, but UNSIGNED_TARGETS is empty: without the unsigned "
                            "head nothing reads that weight")
    return problems


def split_outputs(output_names: Optional[Sequence[str]], outputs: Sequence[Any]) -> Tuple[list, Any]:
    """``(the predictive outputs, the head's logits or None)``: ``outputs`` (a model's outputs or ``predict`` result, in
    ``output_names`` order) without the output named :data:`UNSIGNED_OUTPUT`, and that output."""
    outputs = list(outputs)
    i = output_index(output_names)
    if i is None:
        return outputs, None
    if len(outputs) != len(list(output_names)):
        raise ValueError(f"{len(outputs)} outputs for {len(list(output_names))} output names")
    return outputs[:i] + outputs[i + 1:], outputs[i]


__all__ = ["EVENT_SPECS", "EventSpec", "SIGMA_RETURNS", "UNSIGNED_EVENTS", "UNSIGNED_OUTPUT", "config_problems",
           "events_of", "head_on", "model_output_index", "output_index", "split_outputs", "unknown_events"]
