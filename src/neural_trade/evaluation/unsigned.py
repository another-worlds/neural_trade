"""The unsigned head's baseline and scores (NT-320; the events: ``core.unsigned``, the labels:
``data.unsigned_targets``).

**The baseline** is acc_recheck_v1's ``har_lr`` (``runs/experiments/acc_recheck_v1/cpu_recheck/cpu-unsigned/unsigned.py``,
``fit_lr``): per horizon and event, a logistic regression of the training block's labels on seven trailing-variance
and calendar features, standardised with the training block's mean and population standard deviation, with
scikit-learn's ``LogisticRegression(C=1)`` penalty. That penalty, ``C sum(log loss) + ||w||^2 / 2``, has the optimum of

    mean over the n fitted rows of (log(1 + e^z) - y z)  +  ||w||^2 / (2 C n),    z = Z w + b,

the intercept unpenalised, which :func:`fit_logistic_l2` solves by Newton's method in float64 (the twin of
``models.layers.direction_skip.fit_l2_logistic``, kept free of TensorFlow so that the scorer and the CPU checks can use
it). A (horizon, event) with fewer than :data:`MIN_PER_CLASS` training labels of either class has its features not
fitted (``fitted`` False): its coefficients are 0 and its intercept is the logit of the event's training rate (add-half
smoothed), the intercept-only logistic, so the head still starts at the baseline and the baseline is a constant (AUC
0.5); without any labelled row the intercept is 0 too.

The head (``models.unsigned_head``) reads the seven ``Config.VARIANCE_CONTEXT`` features as the network sees them
(``data.variance_context``: standardised with the training block's statistics, a missing value at the training mean),
and its skip starts at this fit on exactly those features (``training.unsigned``), so at initialisation the head's
probabilities are the baseline's. Those features differ from the reference script's ``HARX``
(:func:`harx_features`) in three ways: the time of day is ``hour + minute / 60`` there and the integer UTC hour in
``HARX``; the log realised variances add 1e-12 there and 1e-14 in ``HARX``; and at the data's start ``HARX``'s first
window counts a zero return before bar 0 where the network's is missing. The last changes nothing on a scored block.
The first two move the AUC: on the ten folds of the Binance forward file by up to 0.0040 from the stored ``har_lr``
(fold -1), and by at most 0.00035 once both are aligned, so the fit itself reproduces the reference (QA of NT-320). The
1e-12 matters because a quiet quarter of an hour on one-cent ticks has a realised variance of only 1e-14 to 1e-12. A
study therefore compares the head with this baseline, which the run records, and not with ``har_lr``.

**The scores** (:func:`score_unsigned`), per horizon and event over the block's computable labels: the AUC (mid-ranks
for ties), the mean binary cross-entropy (probabilities clipped to [1e-12, 1 - 1e-12]) and the Brier score, of the head
and of the baseline on the same rows, and their difference (head minus baseline: a positive AUC difference and a
negative BCE or Brier difference favour the head). Consecutive bars share most of their label window, so ``n_eff`` is
``n // s`` (``s`` the horizon's bars, D-012) and ``auc_se`` is the Hanley-McNeil standard error on those effective
samples. The per-fold differences are inputs to a verdict over folds (D-046), not verdicts themselves.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from neural_trade.core.horizons import horizon_keys

logger = logging.getLogger(__name__)

#: scikit-learn's C of the reference fit (``unsigned.py``: ``LogisticRegression(C=1.0)``)
BASELINE_C = 1.0
#: fewer computable training labels than this in either class: the features are not fitted (the intercept-only
#: logistic, :func:`fit_unsigned_baseline`)
MIN_PER_CLASS = 10
#: the probability clip of the BCE score
PROB_EPS = 1e-12


def l2_of_c(n: int, C: float = BASELINE_C) -> float:
    """The penalty ``l2`` of the mean-loss objective (module docstring) equal to scikit-learn's ``C`` on ``n`` rows."""
    return 1.0 / (2.0 * float(C) * max(int(n), 1))


def fit_logistic_l2(X, y, l2: float, *, max_iter: int = 100, tol: float = 1e-10) -> Tuple[np.ndarray, float]:
    """``(w, b)`` minimising ``mean(log(1 + e^z) - y z) + l2 ||w||^2``, ``z = X w + b`` (float64 Newton with step
    halving from the intercept at the labels' log odds; the intercept is not penalised)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, f = X.shape
    A = np.hstack([X, np.ones((n, 1))])
    pen = np.full(f + 1, 2.0 * float(l2))
    pen[-1] = 0.0
    ridge = 1e-12   # keeps the Hessian invertible on a degenerate feature

    def objective(theta):
        z = A @ theta
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(pen * theta ** 2))

    theta = np.zeros(f + 1)
    base = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    theta[-1] = math.log(base / (1.0 - base))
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


def sigmoid(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def mean_bce_of_logits(z, y) -> float:
    """``mean(log(1 + e^z) - y z)``: the mean binary cross-entropy of logits ``z`` against labels ``y`` in {0, 1}."""
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    return float(np.mean(np.logaddexp(0.0, z) - y * z)) if z.size else float("nan")


@dataclass
class UnsignedBaseline:
    """The fitted baseline of one run: per horizon (``horizons``) and event (``events``) the coefficients ``coef``
    ``[N, F, E]`` on the F standardised features and the intercepts ``intercept`` ``[N, E]``, with the training rows'
    counts ``n`` and ``n_pos`` ``[N, E]``, ``fitted`` ``[N, E]`` and the fit's mean BCE on its own rows ``train_bce``
    ``[N, E]`` (the head's expected loss at initialisation on the training block)."""

    events: Tuple[str, ...]
    horizons: Tuple[str, ...]
    coef: np.ndarray
    intercept: np.ndarray
    n: np.ndarray
    n_pos: np.ndarray
    fitted: np.ndarray
    train_bce: np.ndarray
    C: float = BASELINE_C

    def logits(self, Z) -> np.ndarray:
        """``[B, N, E]`` float64 logits of the standardised features ``Z`` ``[B, F]``."""
        Z = np.asarray(Z, dtype=np.float64)
        return np.einsum("bf,hfe->bhe", Z, np.asarray(self.coef, dtype=np.float64)) + np.asarray(
            self.intercept, dtype=np.float64)[None]

    def probabilities(self, Z) -> np.ndarray:
        return sigmoid(self.logits(Z))

    def expected_loss(self) -> Dict[str, float]:
        """The unsigned term per horizon at initialisation on the training block: the mean over the events of the
        fit's training BCE (the loss's reduction, ``losses.unsigned``), and their sum, ``total`` (before the weight)."""
        per = {h: float(np.mean(self.train_bce[i])) for i, h in enumerate(self.horizons)}
        per["total"] = float(sum(per[h] for h in self.horizons))
        return per

    def to_dict(self) -> Dict[str, Any]:
        return {"events": list(self.events), "horizons": list(self.horizons), "C": float(self.C),
                "coef": np.asarray(self.coef, dtype=np.float64).tolist(),
                "intercept": np.asarray(self.intercept, dtype=np.float64).tolist(),
                "n": np.asarray(self.n, dtype=np.int64).tolist(), "n_pos": np.asarray(self.n_pos, dtype=np.int64).tolist(),
                "fitted": np.asarray(self.fitted, dtype=bool).tolist(),
                "train_bce": np.asarray(self.train_bce, dtype=np.float64).tolist()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "UnsignedBaseline":
        return cls(tuple(d["events"]), tuple(d["horizons"]), np.asarray(d["coef"], dtype=np.float64),
                   np.asarray(d["intercept"], dtype=np.float64), np.asarray(d["n"], dtype=np.int64),
                   np.asarray(d["n_pos"], dtype=np.int64), np.asarray(d["fitted"], dtype=bool),
                   np.asarray(d["train_bce"], dtype=np.float64), float(d.get("C", BASELINE_C)))


def fit_unsigned_baseline(Z, labels, events: Sequence[str], *, C: float = BASELINE_C) -> UnsignedBaseline:
    """The baseline fitted on the training block: ``Z`` ``[n, F]`` the standardised features of its sequences (rows
    with a non-finite feature are left out), ``labels`` ``[n, N, E]`` (NaN: not computable, left out per horizon and
    event). Each (horizon, event) is fitted on its own rows with ``l2 = 1 / (2 C n_rows)``."""
    events = tuple(events)
    Z = np.asarray(Z, dtype=np.float64)
    lab = np.asarray(labels, dtype=np.float64)
    if lab.ndim != 3 or lab.shape[0] != Z.shape[0]:
        raise ValueError(f"labels of shape {lab.shape} for features of shape {Z.shape}")
    n_h, n_e, f = lab.shape[1], lab.shape[2], Z.shape[1]
    if n_e != len(events):
        raise ValueError(f"{n_e} label columns for events {list(events)}")
    row_ok = np.all(np.isfinite(Z), axis=1)
    coef = np.zeros((n_h, f, n_e))
    intercept = np.zeros((n_h, n_e))
    n = np.zeros((n_h, n_e), dtype=np.int64)
    n_pos = np.zeros((n_h, n_e), dtype=np.int64)
    fitted = np.zeros((n_h, n_e), dtype=bool)
    train_bce = np.full((n_h, n_e), np.nan)
    keys = horizon_keys(n_h)
    for i in range(n_h):
        for e in range(n_e):
            use = row_ok & np.isfinite(lab[:, i, e])
            y = lab[use, i, e]
            n[i, e], n_pos[i, e] = int(use.sum()), int(y.sum())
            if min(n_pos[i, e], n[i, e] - n_pos[i, e]) < MIN_PER_CLASS:
                # too few of a class to fit the features: the intercept-only logistic, the event's training rate
                # (add-half smoothed, so a class with no row still gives a finite logit; 0 without any labelled row)
                if n[i, e]:
                    intercept[i, e] = math.log((n_pos[i, e] + 0.5) / (n[i, e] - n_pos[i, e] + 0.5))
                logger.warning("UNSIGNED_TARGETS: %s %s has %d positive and %d negative training labels; the features "
                               "are not fitted, the baseline is the event's training rate", keys[i], events[e],
                               n_pos[i, e], n[i, e] - n_pos[i, e])
            else:
                w, b = fit_logistic_l2(Z[use], y, l2_of_c(n[i, e], C))
                coef[i, :, e], intercept[i, e], fitted[i, e] = w, b, True
            if n[i, e]:
                train_bce[i, e] = mean_bce_of_logits(Z[use] @ coef[i, :, e] + intercept[i, e], y)
    return UnsignedBaseline(events, keys, coef, intercept, n, n_pos, fitted, train_bce, float(C))


# ---------------------------------------------------------------------- scores
def auc(score, label) -> float:
    """The AUC of ``score`` for ``label`` 1 against 0, by the project's one AUC (``metrics.statistics.auc_score``: ties
    count one half); NaN when a class is empty."""
    from neural_trade.metrics.statistics import auc_score

    y = (np.asarray(label, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64)
    return auc_score(y, np.asarray(score, dtype=np.float64).reshape(-1))


def auc_se(a: float, n_pos: float, n_neg: float) -> float:
    """Hanley and McNeil's standard error of an AUC ``a`` with ``n_pos`` and ``n_neg`` (effective) cases."""
    if not (np.isfinite(a) and n_pos >= 1 and n_neg >= 1):
        return float("nan")
    q1, q2 = a / (2.0 - a), 2.0 * a * a / (1.0 + a)
    var = (a * (1.0 - a) + (n_pos - 1.0) * (q1 - a * a) + (n_neg - 1.0) * (q2 - a * a)) / (n_pos * n_neg)
    return float(math.sqrt(max(var, 0.0)))


def bce(prob, label, eps: float = PROB_EPS) -> float:
    p = np.clip(np.asarray(prob, dtype=np.float64).reshape(-1), eps, 1.0 - eps)
    y = np.asarray(label, dtype=np.float64).reshape(-1)
    return float(np.mean(-(y * np.log(p) + (1.0 - y) * np.log1p(-p)))) if p.size else float("nan")


def brier(prob, label) -> float:
    p = np.asarray(prob, dtype=np.float64).reshape(-1)
    y = np.asarray(label, dtype=np.float64).reshape(-1)
    return float(np.mean((p - y) ** 2)) if p.size else float("nan")


def _block(prob, y, step: int) -> Dict[str, float]:
    n = int(y.size)
    n_pos = int((y > 0.5).sum())
    n_eff = max(1, n // max(1, int(step)))
    a = auc(prob, y)
    k = n_eff / max(n, 1)
    return {"auc": a, "auc_se": auc_se(a, n_pos * k, (n - n_pos) * k), "bce": bce(prob, y), "brier": brier(prob, y)}


def score_unsigned(prob, labels, events: Sequence[str], horizon_steps: Sequence[int], *,
                   baseline_prob=None) -> Dict[str, Dict[str, Dict[str, float]]]:
    """``{h: {event: scores}}`` of the head's probabilities ``prob`` ``[n, N, E]`` against ``labels`` (NaN: not
    computable), and, with ``baseline_prob``, of the baseline on the same rows and the differences (module
    docstring). Rows where the head's (or the baseline's) probability is not finite are left out and counted
    (``n_nonfinite``)."""
    p = np.asarray(prob, dtype=np.float64)
    lab = np.asarray(labels, dtype=np.float64)
    q = None if baseline_prob is None else np.asarray(baseline_prob, dtype=np.float64)
    if p.shape != lab.shape or (q is not None and q.shape != lab.shape):
        raise ValueError(f"probabilities {p.shape}, labels {lab.shape}"
                         + ("" if q is None else f", baseline {q.shape}") + ": the shapes differ")
    steps = [int(s) for s in horizon_steps]
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for i, h in enumerate(horizon_keys(p.shape[1])):
        out[h] = {}
        for e, name in enumerate(events):
            has = np.isfinite(lab[:, i, e])
            ok = has & np.isfinite(p[:, i, e])
            if q is not None:
                ok &= np.isfinite(q[:, i, e])
            y = lab[ok, i, e]
            row: Dict[str, float] = {"n": int(ok.sum()), "n_eff": int(ok.sum()) // max(1, steps[i]),
                                     "n_nonfinite": int((has & ~ok).sum()),
                                     "rate": float(y.mean()) if y.size else float("nan")}
            row.update(_block(p[ok, i, e], y, steps[i]))
            if q is not None:
                base = _block(q[ok, i, e], y, steps[i])
                row.update({f"baseline_{k}": v for k, v in base.items()})
                row.update(auc_diff=row["auc"] - base["auc"], bce_diff=row["bce"] - base["bce"],
                           brier_diff=row["brier"] - base["brier"])
            out[h][name] = row
    return out


#: the scores the report and ``result.json`` carry per horizon and event, in this order
SCORE_KEYS = ("n", "n_eff", "rate", "auc", "auc_se", "bce", "brier", "baseline_auc", "baseline_auc_se",
              "baseline_bce", "baseline_brier", "auc_diff", "bce_diff", "brier_diff", "n_nonfinite")


# ---------------------------------------------------------------------- the report's block
#: the arrays of one block (``training.unsigned.block_outputs``) a PredictionFrame carries in ``meta["unsigned"]``,
#: each ``[n, N, E]``, and their names in a stored frame's ``.npz`` (``evaluation.frame``)
BLOCK_ARRAYS = ("prob", "baseline_prob", "label")


def report_block(unsigned: Mapping[str, Any], horizon_steps: Sequence[int]) -> Dict[str, Any]:
    """The report's ``unsigned`` section of a frame's ``meta["unsigned"]`` (``events`` and :data:`BLOCK_ARRAYS`):
    ``{"events": [...], "horizons": score_unsigned(...)}``."""
    events = [str(e) for e in unsigned["events"]]
    return {"events": events,
            "horizons": score_unsigned(unsigned["prob"], unsigned["label"], events, horizon_steps,
                                       baseline_prob=unsigned.get("baseline_prob"))}


def flat_scores(section: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    """``{"<h>/unsigned/<event>/<key>": value}`` of a report's ``unsigned`` section (the keys of
    :data:`SCORE_KEYS`), for ``EvalReport.flat`` and so ``result.json``'s scores; {} without one."""
    out: Dict[str, float] = {}
    for h, per_event in ((section or {}).get("horizons") or {}).items():
        for event, row in per_event.items():
            for k in SCORE_KEYS:
                if k in row:
                    out[f"{h}/unsigned/{event}/{k}"] = row[k]
    return out


def markdown(section: Optional[Mapping[str, Any]], horizon_steps: Sequence[int] = ()) -> list:
    """The report's markdown lines for its ``unsigned`` section ([] without one)."""
    if not section:
        return []

    def f(v, nd=4):
        """``v`` with ``|nd|`` decimals, signed when ``nd`` is negative; n/a when missing or not finite."""
        if v is None or not np.isfinite(v):
            return "n/a"
        return f"{v:+.{-nd}f}" if nd < 0 else f"{v:.{nd}f}"

    steps = list(horizon_steps)
    L = ["## Unsigned events (NT-320): will the move be big, in either direction", "",
         "The head's probability against the HAR logistic it started from (the baseline), on the same rows. A positive "
         "AUC difference and a negative BCE or Brier difference favour the head. Consecutive bars share most of their "
         "label window: the AUC's standard error uses n_eff = n // bars ahead. One block's differences are an input to "
         "a verdict over folds, not a verdict.", "",
         "| horizon | event | rate | AUC (se) | baseline AUC | AUC diff | BCE | baseline BCE | Brier | baseline Brier "
         "| n (n_eff) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, (h, per_event) in enumerate((section.get("horizons") or {}).items()):
        label = f"{h} ({steps[i]} bars)" if i < len(steps) else h
        for event, r in per_event.items():
            L.append(f"| {label} | {event} | {f(r.get('rate'), 3)} | {f(r.get('auc'))} ({f(r.get('auc_se'))}) | "
                     f"{f(r.get('baseline_auc'))} | {f(r.get('auc_diff'), -4)} | {f(r.get('bce'))} | "
                     f"{f(r.get('baseline_bce'))} | {f(r.get('brier'))} | {f(r.get('baseline_brier'))} | "
                     f"{r.get('n')} ({r.get('n_eff')}) |")
    return L + [""]


# ---------------------------------------------------------------------- the reference features
def harx_features(close, timestamps) -> np.ndarray:
    """``[n_bars, 7]`` float64: acc_recheck_v1 ``unsigned.py``'s ``HARX`` (for the check of NT-320 criterion 2 only):
    ``log(RV_k + 1e-14)`` for k = 15, 60, 240, 1440, with ``RV_k`` the mean of the k squared one-bar log returns ending
    at the bar and a zero return before bar 0; the sine and cosine of ``2 pi hour / 24`` of the integer UTC hour; and
    1.0 on Saturdays and Sundays. The network's features are ``data.variance_context.bar_context`` (module docstring)."""
    import pandas as pd

    c = np.asarray(close, dtype=np.float64).reshape(-1)
    lc = np.log(c)
    r1 = np.concatenate([[0.0], np.diff(lc)])

    def roll_mean(x, k):
        cs = np.concatenate([[0.0], np.cumsum(x)])
        out = np.full(len(x), np.nan)
        out[k - 1:] = (cs[k:] - cs[:-k]) / k
        return out

    ts = pd.to_datetime(pd.Series(np.asarray(timestamps)))
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC")
    hour = ts.dt.hour.to_numpy()
    return np.column_stack([np.log(roll_mean(r1 ** 2, k) + 1e-14) for k in (15, 60, 240, 1440)]
                           + [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                              (ts.dt.dayofweek.to_numpy() >= 5).astype(float)])


__all__ = ["BASELINE_C", "BLOCK_ARRAYS", "MIN_PER_CLASS", "SCORE_KEYS", "UnsignedBaseline", "auc", "auc_se", "bce",
           "brier", "fit_logistic_l2", "fit_unsigned_baseline", "flat_scores", "harx_features", "l2_of_c", "markdown",
           "mean_bce_of_logits", "report_block", "score_unsigned", "sigmoid"]
