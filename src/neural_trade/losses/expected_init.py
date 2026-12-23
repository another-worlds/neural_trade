"""The expected value of every loss term at initialisation (NT-326, D-074 "training contract", part 2).

``expected_terms`` recomputes each component of ``losses.functions.custom_loss`` from the census batch in NumPy,
independently of the TensorFlow graph, so that a term computed from the wrong quantity (the targets alone, price
units instead of scaled units, a clamp) differs from its expectation. The table of derivations is
:data:`DERIVATIONS` (one line per term); ``docs/RUNBOOK.md`` "Preflight" prints it.

What the expectation depends on:

* the heads' outputs on the batch (a Gaussian NLL at the variance head's initial value against the batch's target
  spread; BCE at the direction head's initial probability, which is ``ln 2`` exactly at a zero logit and is
  otherwise the binary entropy-style value of the fitted skip's probabilities);
* the batch's targets, past deltas, last closes and window (all synthetic and seeded in the census).

Terms that are 0 at initialisation by construction (hinges: ``LAMBDA_VAC`` while it is 0, the IFE correlation hinge
below ``RHO_MAX``, the Casimir hinge once the variance is at least 1; within the coherence penalty, its ordering hinge
when the price heads are ordered) are tabulated like the others: the expectation is the formula, which is 0 there. The
one-batch overfit (``training/preflight_maths.py``) records their values after it, which is where they can be
non-zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from neural_trade.core.horizons import (
    horizon_keys,
    neighbour_pairs,
    pair_sum_scale,
    point_weight_role,
    primary_index,
)

#: One line per term: the derivation. ``{h}`` is a horizon key (h0, h1, ...). Weights are the live
#: ``model.lambda_*`` values (``w_*`` below).
DERIVATIONS: Dict[str, str] = {
    "point_{h}": "w_role * mean(log cosh(y - p)); y the scaled target, p the price head. For y ~ N(0, 1) about "
                 "w (0.375 + 0.303 p^2) for |p| <= 1 (E[log cosh Z] = 0.375, E[sech^2 Z] / 2 = 0.303; at p = 1 it "
                 "gives 0.677, the exact value is 0.663) and about w (|p| - ln 2) for |p| >= 3",
    "extended_{h}": "w_ext * mean(log cosh(p - past_delta / pred_scale)): the price head against the scaled past move "
                    "of the horizon's period; 0 when w_ext = 0",
    "dir_{h}": "masked mean BCE(label, q) over the windows whose |return| leaves the deadband; = ln 2 at q = 0.5 "
               "(a zero logit)",
    "nll_{h}": "mean(0.5 (ln 2 pi + ln v) + 0.5 (y - p)^2 / v); at v = 1 and p = 0 about 0.919 + 0.5 E[y^2] = 1.419 "
               "(Student-t: its own density)",
    "crps_{h}": "mean(sigma (w (2 Phi(w) - 1) + 2 phi(w) - 1/sqrt(pi))), w = (y - p) / sigma; about 0.56 sigma "
                "for y ~ N(p, sigma^2)",
    "soft_ece_{h}": "sum_b |acc_b - conf_b| (sum_w_b / N_eff) with Gaussian-kernel bins; 0 at a constant head that "
                    "equals the batch accuracy",
    "vol_loss": "w_vol * min(|std(p_primary) - std(y_primary)|, 10): the price head's spread against the "
                "target's; about w_vol * 1 when the head is constant",
    "t_perp_total": "w_tp * sum_h (ln mean (y - p)^2 - ln mean v)^2; 0 where the mean variance equals the "
                    "mean squared residual",
    "casimir_val": "w_c * s_N * mean(sum_pairs relu(-s_a s_b) relu(-ln(mean(v_a, v_b)))), s = tanh(p / 0.5); 0 when "
                   "the heads agree in sign or the variance is at least 1",
    "vac_val": "mean(relu(std(p_0..p_N-1) - LAMBDA_VAC)) when LAMBDA_VAC > 0, else exactly 0 (a hinge off by construction)",
    "hd_val": "w_hd * (1 - Pearson(z(ln local_vol), z(ln mean v))); 1 for uncorrelated, in [0, 2]; local_vol the "
              "std of the window's closes (HD_LOCAL_VOL level_std) or of its one-bar changes (step_std, NT-135), a "
              "window with a non-finite bar or statistic at z = 0 (NT-089)",
    "ife_val": "w_ife * s_N * sum_pairs relu(|corr(p_a, p_b)| - RHO_MAX); 0 below RHO_MAX (a hinge)",
    "vac_overflow_val": "w_vo * (mean overflow - mean |y - p|)^2 / (mean |y - p|^2 + 1e-8); about w_vo, a constant "
                        "with no gradient, when the overflow is 0 on every window. VAC_OVERFLOW_FORM signal_energy "
                        "(NT-126): w_vo * (mean q - mean t)^2 / ((mean t)^2 + 1e-8), q = mean_d h^2 of the projection "
                        "before the noise (the head), t = c (1 - exp(-mean_h |y - p| / c)), c = min(VACUUM_E_MAX, 1)",
    "coherence_penalty_val": "(mean sign disagreement + s_N mean(sum_pairs relu(|p_a| - |p_b|)) + target sign "
                             "smoothness) / 3; only the magnitude hinge (the middle part) has a gradient",
    "unsigned_{h}": "mean over the events with a labelled window of the masked mean BCE(label, q), q the HAR "
                    "logistic's probability on the window's 7 variance-context features (at initialisation the "
                    "unsigned head's logits are the logistic's, its deep part 0: NT-320); below ln 2 by what the "
                    "features predict",
    "unsigned_val": "w_u * sum_h unsigned_{h}: the unsigned head's term as it enters the total (NT-320)",
    "total": "the weighted sum of the above exactly as the objective adds them (a term that never enters the total "
             "shows here)",
}

#: terms with no independent formula here: only finite and non-negative are checked
STRUCTURAL = ("reg_loss", "inter_reg", "dir_align_val", "pnl_val")


@dataclass
class Expected:
    name: str
    value: float
    weight: float            # the term's own weight (0: inactive, not checked)
    derivation: str
    kind: str = "formula"    # formula | structural

    def to_dict(self) -> Dict[str, Any]:
        return {"expected": float(self.value), "weight": float(self.weight), "derivation": self.derivation,
                "kind": self.kind}


def _logcosh(x):
    x = np.asarray(x, dtype=np.float64)
    return x + np.log1p(np.exp(-2.0 * x)) - math.log(2.0)


def _erf(x):
    return np.vectorize(math.erf)(np.asarray(x, dtype=np.float64))


def _std(x, axis=None):
    return np.sqrt(np.var(np.asarray(x, dtype=np.float64), axis=axis))


def _w(model, name: str) -> float:
    return float(getattr(model, name))


def expected_terms(*, model, cfg, x_window, y_scaled, y_raw, last_close, extended, heads: Sequence[np.ndarray],
                   overflow: Optional[np.ndarray], reg_loss: float,
                   pred_scale: float, pred_mean: float, unsigned=None) -> Dict[str, Expected]:
    """The expectation of every component of ``custom_loss`` for one batch.

    ``heads`` are the 3N head outputs in ``PredictiveOutputs`` order (price, direction probability, variance per
    horizon); arrays of shape ``[B]`` or ``[B, 1]``. ``y_scaled`` is ``[B, N]``, ``y_raw`` the same in quote units,
    ``last_close`` ``[B]``, ``extended`` ``[B, n_ext]``. ``unsigned`` (NT-320, a model with the unsigned head):
    ``(labels, q)``, each ``[B, N, E]``, the batch's unsigned labels (NaN masked) and the HAR logistic's probabilities
    on its features, which the head's are at initialisation; it adds ``unsigned_{h}`` and ``unsigned_val``.
    """
    from neural_trade.metrics.direction_labels import direction_labels_np

    heads = [np.asarray(h, dtype=np.float64).reshape(len(y_scaled), -1)[:, 0] for h in heads]
    n = len(heads) // 3
    keys = horizon_keys(n)
    price, prob, var = heads[0::3], heads[1::3], heads[2::3]
    y = np.asarray(y_scaled, dtype=np.float64)
    var_floor = float(getattr(cfg, "VAR_FLOOR", 1e-4))
    var_c = [np.maximum(v, var_floor) for v in var]
    out: Dict[str, Expected] = {}

    def add(name, value, weight, derivation_key=None, kind="formula"):
        out[name] = Expected(name, float(value), float(weight),
                             DERIVATIONS.get(derivation_key or name, ""), kind)

    # point
    for i, h in enumerate(keys):
        w = _w(model, f"lambda_{point_weight_role(i, n)}")
        add(f"point_{h}", w * np.mean(_logcosh(y[:, i] - price[i])), w, "point_{h}")
    # extended trend
    n_cols = int(np.asarray(extended).shape[-1]) if extended is not None else 0
    w_ext = _w(model, "lambda_extended_trend")
    for i, h in enumerate(keys):
        if n_cols == 0:
            val = 0.0
        else:
            k = min(i, n_cols - 1)
            past = (np.asarray(extended, dtype=np.float64)[:, k] - pred_mean) / (pred_scale + 1e-8)
            val = np.mean(_logcosh(price[i] - past))
        add(f"extended_{h}", w_ext * val, w_ext * _w(model, "lambda_trend_outer"), "extended_{h}")
    # direction
    labels = direction_labels_np(np.asarray(y_raw, dtype=np.float64), np.asarray(last_close, dtype=np.float64),
                                 float(getattr(cfg, "DIR_DEADBAND_BPS", 0.0)))
    w_dir = _w(model, "lambda_dir_outer") * _w(model, "lambda_dir")
    for i, h in enumerate(keys):
        lab, mask = labels[f"h{i}"]
        lab, mask = np.asarray(lab, dtype=np.float64), np.asarray(mask, dtype=np.float64)
        q = np.clip(prob[i], 1e-7, 1.0 - 1e-7)
        bce = -(lab * np.log(q) + (1.0 - lab) * np.log(1.0 - q))
        val = np.sum(bce * mask) / (np.sum(mask) + 1e-8)
        # the legacy focal + dice objective (DIRECTION_LOSS: focal_dice) has no formula here
        add(f"dir_{h}", val, w_dir, "dir_{h}",
            kind="structural" if str(getattr(cfg, "DIRECTION_LOSS", "bce")) == "focal_dice" else "formula")
    # Gaussian (or Student-t) NLL
    w_nll = _w(model, "lambda_nll_outer") * _w(model, "lambda_var")
    kind = str(getattr(cfg, "NLL_KIND", "gaussian"))
    for i, h in enumerate(keys):
        resid2 = (y[:, i] - price[i]) ** 2
        if kind == "student_t":
            dof = float(getattr(cfg, "NLL_STUDENT_DOF", 5.0))
            const = math.lgamma(dof / 2.0) - math.lgamma((dof + 1.0) / 2.0) + 0.5 * math.log(dof * math.pi)
            scale_sq = var_c[i] * (dof - 2.0) / dof
            val = np.mean(const + 0.5 * np.log(scale_sq + 1e-8)
                          + (dof + 1.0) / 2.0 * np.log1p(resid2 / ((dof - 2.0) * var_c[i] + 1e-8)))
        else:
            val = np.mean(0.5 * (1.8378770664093453 + np.log(var_c[i] + 1e-8)) + 0.5 * resid2 / (var_c[i] + 1e-8))
        add(f"nll_{h}", val, w_nll, "nll_{h}")
    # CRPS
    w_crps = _w(model, "lambda_crps")
    for i, h in enumerate(keys):
        sigma = np.sqrt(np.maximum(var_c[i], 1e-8))
        om = (y[:, i] - price[i]) / (sigma + 1e-8)
        cdf = 0.5 * (1.0 + _erf(om / math.sqrt(2.0)))
        pdf = 0.3989422804014327 * np.exp(-0.5 * om ** 2)
        per = np.clip(sigma * (om * (2.0 * cdf - 1.0) + 2.0 * pdf - 0.5641895835477563), 0.0, 100.0)
        add(f"crps_{h}", np.mean(per), w_crps, "crps_{h}")
    # soft ECE
    w_ece = _w(model, "lambda_soft_ece")
    for i, h in enumerate(keys):
        lab, mask = labels[f"h{i}"]
        lab, mask = np.asarray(lab, dtype=np.float64), np.asarray(mask, dtype=np.float64)
        n_bins = 10
        h2 = 2.0 * (1.0 / (2.0 * n_bins)) ** 2
        centers = (np.arange(n_bins) + 0.5) / n_bins
        wgt = np.exp(-((prob[i][:, None] - centers[None, :]) ** 2) / h2) * mask[:, None]
        w_sum = wgt.sum(axis=0)
        acc = (wgt * lab[:, None]).sum(axis=0) / (w_sum + 1e-8)
        conf = (wgt * prob[i][:, None]).sum(axis=0) / (w_sum + 1e-8)
        add(f"soft_ece_{h}", np.sum(w_sum / (mask.sum() + 1e-8) * np.abs(acc - conf)), w_ece, "soft_ece_{h}")
    # volatility penalty (primary horizon)
    p = primary_index(n)
    vol_diff = min(abs(_std(price[p]) - _std(y[:, p])), 10.0)
    add("vol_loss", _w(model, "lambda_vol") * vol_diff, _w(model, "lambda_vol"), "vol_loss")
    # T_perp
    w_tp = _w(model, "lambda_t_perp")
    t_perp = sum((math.log(np.mean((y[:, i] - price[i]) ** 2) + 1e-8) - math.log(np.mean(var_c[i]) + 1e-8)) ** 2
                 for i in range(n))
    add("t_perp_total", w_tp * t_perp, w_tp, "t_perp_total")
    # Casimir
    w_c = _w(model, "lambda_casimir")
    pairs = neighbour_pairs(n)
    scale = pair_sum_scale(n)
    s = [np.tanh(price[i] / 0.5) for i in range(n)]
    cas = 0.0
    if pairs:
        acc_c = 0.0
        for a, b in pairs:
            interf = np.maximum(-s[a] * s[b], 0.0)
            under = np.maximum(-np.log(0.5 * (var_c[a] + var_c[b]) + 1e-8), 0.0)
            acc_c = acc_c + interf * under
        cas = float(np.mean(acc_c)) * scale
    add("casimir_val", w_c * cas, w_c, "casimir_val")
    # vacuum bandwidth
    lam_vac = float(getattr(cfg, "LAMBDA_VAC", 0.0))
    stack_std = _std(np.stack(price, axis=1), axis=1)
    add("vac_val", float(np.mean(np.maximum(stack_std - lam_vac, 0.0))) if lam_vac > 0 else 0.0, lam_vac, "vac_val")
    # hyper-decoherence
    w_hd = _w(model, "lambda_hd")
    xw = np.asarray(x_window, dtype=np.float64)
    bars_ok = np.isfinite(xw)
    xw = np.where(bars_ok, xw, 0.0)
    series = np.diff(xw, axis=1) if str(getattr(cfg, "HD_LOCAL_VOL", "level_std")) == "step_std" else xw
    with np.errstate(over="ignore", invalid="ignore"):
        variance = np.var(series, axis=1)
    local_vol = np.sqrt(np.where(np.isfinite(variance), variance, 0.0))
    # NT-089: a bad window enters at z = 0; the graph's float32 variance overflows above float32's largest value
    ok = bars_ok.all(axis=1) & np.isfinite(variance) & (variance <= float(np.finfo(np.float32).max))
    log_vol = np.log(np.where(ok, local_vol, 1.0) + 1e-3)
    log_vol = np.where(ok, log_vol, log_vol[ok].mean() if ok.any() else 0.0)
    log_var = np.log(sum(var_c) / n + 1e-3)

    def z(a):
        return (a - a.mean()) / (a.std() + 1e-3)

    add("hd_val", w_hd * (1.0 - float(np.mean(z(log_vol) * z(log_var)))), w_hd, "hd_val")
    # information flow entropy
    w_ife = _w(model, "lambda_ife")
    rho = float(getattr(cfg, "RHO_MAX", 0.95))
    viol = 0.0
    for a, b in pairs:
        ma, mb = price[a] - price[a].mean(), price[b] - price[b].mean()
        r = np.mean(ma * mb) / ((price[a].std() + 1e-8) * (price[b].std() + 1e-8))
        viol += max(abs(r) - rho, 0.0)
    add("ife_val", w_ife * viol * (scale if pairs else 0.0), w_ife, "ife_val")
    # vacuum overflow
    w_vo = _w(model, "lambda_vac_overflow")
    if overflow is not None:
        res = sum(np.abs(y[:, i] - price[i]) for i in range(n)) / n
        ov = np.asarray(overflow, dtype=np.float64).reshape(len(y), -1)[:, 0]
        if str(getattr(cfg, "VAC_OVERFLOW_FORM", "overflow")) == "signal_energy":
            # NT-126: the head is q = mean_d h^2 before the noise; the target the saturated residual
            c = min(float(getattr(cfg, "VACUUM_E_MAX", 1.0)), 1.0)
            t = -c * np.expm1(-res / c)
            val = (ov.mean() - t.mean()) ** 2 / (t.mean() ** 2 + 1e-8)
        else:
            val = (ov.mean() - res.mean()) ** 2 / (res.mean() ** 2 + 1e-8)
    else:
        val = 0.0
    add("vac_overflow_val", w_vo * val, w_vo, "vac_overflow_val")
    # coherence
    if bool(getattr(cfg, "COHERENCE_MAGNITUDE_ONLY", False)):
        mag_only = True
    else:
        mag_only = False
    mag = 0.0
    if pairs:
        mag = float(np.mean(sum(np.maximum(np.abs(price[a]) - np.abs(price[b]), 0.0) for a, b in pairs))) * scale
    if mag_only:
        coh = mag / 3.0
    else:
        agree = [np.mean((np.sign(price[a]) == np.sign(price[b])).astype(np.float64)) for a, b in pairs]
        disagree = 1.0 - (sum(agree) / len(pairs)) if pairs else 0.0
        yr = np.asarray(y_raw, dtype=np.float64)
        interior = range(1, n - 1)
        smooth = [np.mean(np.logical_xor(np.sign(yr[:, i]) == np.sign(yr[:, i - 1]),
                                         np.sign(yr[:, i]) == np.sign(yr[:, i + 1])).astype(np.float64))
                  for i in interior]
        smoothness = (sum(smooth) / len(smooth)) if smooth else 0.0
        coh = (disagree + mag + smoothness) / 3.0
    add("coherence_penalty_val", coh, _w(model, "lambda_coherence_outer"), "coherence_penalty_val")
    # structural terms (no independent formula)
    add("reg_loss", reg_loss, 0.0, kind="structural")
    add("inter_reg", float(getattr(cfg, "LAMBDA_INTER", 1.0)) * reg_loss, float(getattr(cfg, "LAMBDA_INTER", 1.0)), kind="structural")
    if unsigned is not None:
        w_u = _w(model, "lambda_unsigned")
        u_h = unsigned_bce(*unsigned)
        for i, h in enumerate(keys):
            add(f"unsigned_{h}", u_h[i], w_u, "unsigned_{h}")
        add("unsigned_val", w_u * float(np.sum(u_h)), w_u, "unsigned_val")
    return out


def unsigned_bce(labels, q) -> np.ndarray:
    """``[N]``: the unsigned head's per-horizon BCE (``losses/unsigned.py``) of probabilities ``q`` against ``labels``
    (each ``[B, N, E]``, NaN masked), in float64: per event the mean over its labelled windows (q clipped to
    [1e-12, 1 - 1e-12]), per horizon the mean over the events with at least one labelled window (0 when none has)."""
    y = np.asarray(labels, dtype=np.float64)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    m = np.isfinite(y)
    y0 = np.where(m, y, 0.0)
    ce = np.where(m, -(y0 * np.log(q) + (1.0 - y0) * np.log1p(-q)), 0.0)
    count = m.sum(axis=0)                                            # [N, E]
    per_event = np.divide(ce.sum(axis=0), count, out=np.zeros(count.shape), where=count > 0)
    present = count > 0
    n_present = present.sum(axis=1)
    return np.divide((per_event * present).sum(axis=1), n_present, out=np.zeros(len(n_present)),
                     where=n_present > 0)


def expected_total(model, exp: Dict[str, Expected], measured: Dict[str, float], n: int) -> float:
    """The total as ``custom_loss`` adds it: the weighted sum of the expected terms. The two structural terms
    (``inter_reg``, ``dir_align_val``) enter with their measured values."""
    keys = horizon_keys(n)

    def hs(prefix):
        # a structural term (no formula here) enters with its measured value
        return sum(measured[f"{prefix}_{h}"] if exp[f"{prefix}_{h}"].kind == "structural"
                   else exp[f"{prefix}_{h}"].value for h in keys)

    return float(
        hs("point")
        + _w(model, "lambda_trend_outer") * hs("extended")
        + _w(model, "lambda_dir_outer") * _w(model, "lambda_dir") * hs("dir")
        + _w(model, "lambda_dir_align_outer") * measured.get("dir_align_val", 0.0)
        + 0.1 * exp["inter_reg"].value
        + 0.1 * exp["vol_loss"].value
        + _w(model, "lambda_coherence_outer") * exp["coherence_penalty_val"].value
        + _w(model, "lambda_nll_outer") * _w(model, "lambda_var") * hs("nll")
        + _w(model, "lambda_crps") * hs("crps")
        + _w(model, "lambda_soft_ece") * hs("soft_ece")
        + exp["t_perp_total"].value + exp["casimir_val"].value + exp["vac_val"].value
        + exp["hd_val"].value + exp["ife_val"].value + exp["vac_overflow_val"].value
        + (exp["unsigned_val"].value if "unsigned_val" in exp else 0.0))   # NT-320, added after the objective


def tolerance(expected: float, measured: float, rel_tol: float, abs_tol: float) -> Dict[str, float]:
    """``{"err", "allowed", "ok"}`` for one term: ``|measured - expected| <= abs_tol + rel_tol * max(|e|, |m|)``."""
    err = abs(measured - expected)
    allowed = abs_tol + rel_tol * max(abs(expected), abs(measured))
    return {"err": float(err), "allowed": float(allowed), "ok": bool(err <= allowed)}


def term_names(n: int, *, unsigned: bool = False) -> List[str]:
    """The component names this module tabulates, for N horizons (with ``unsigned``, the unsigned head's: NT-320)."""
    keys = horizon_keys(n)
    names: List[str] = []
    for prefix in ("point", "extended", "dir", "nll", "crps", "soft_ece"):
        names += [f"{prefix}_{h}" for h in keys]
    names += ["vol_loss", "t_perp_total", "casimir_val", "vac_val", "hd_val", "ife_val",
              "vac_overflow_val", "coherence_penalty_val", "reg_loss", "inter_reg"]
    return names + ([f"unsigned_{h}" for h in keys] + ["unsigned_val"] if unsigned else [])
