"""The training preflight, part 2 (NT-326, D-074): the mathematics at initialisation.

Four measurements on the census batch (the seeded synthetic windows of ``training/preflight.py``, CPU, in a
subprocess, never in the training process), then one judgement against a pre-registered thresholds file
(``configs/preflight_thresholds_v4.yaml``; D-064's rule: calibrated on stored healthy configurations, committed alone,
before any code blocks on it; its sha256 is in RUNBOOK and in every ``preflight.json``). Everything that decides what
blocks is in that file: the tolerances, floors and bounds, which terms are exempt and when, the (term, group) pairs
that are zero by construction, the constant-channel threshold, and the variable families a term must reach.

**One forward.** Every measurement uses ``train_step``'s forward: ``training=True``, with the census's seeded
stochastic layers reset to the census seed before each forward, so the terms, their gradients, the indicator outputs
and every overfit step see the one noise draw of what ``train_step`` optimises. (NT-037's in-training probe forwards
with ``training=False``, so that it never touches the training RNG stream; the census runs in its own process and has
no such constraint. At the default ``VAC_OVERFLOW_FORM``, the vacuum overflow is 0 on every window in the
``training=False`` forward, so vac_overflow is a constant there with no gradient; in ``train_step``'s forward it is
live. Under ``signal_energy`` (NT-126) the head is the projection's energy before the noise, live in both forwards.)

1. **Loss at initialisation.** Every active term of ``custom_loss`` against its expectation, recomputed in NumPy from
   the batch (``losses/expected_init.py``, one line of derivation per term), and the direction BCE against ``ln 2``
   (the value at a zero logit) within a band.
2. **Units.** The census rebuilt with every quote-currency quantity times 10 (prices, deltas, the target scale and
   mean; the trunk normaliser and the direction skip refitted on it): no component may move by more than a tolerance.
3. **Gradient census.** One Jacobian (NT-340) of the stacked weighted terms over all trainable variables, split into
   the groups trunk / head / indicator: every checked term's gradient norm per group against a floor, its share of the
   group's gradient against declared bounds, each group's share of the whole gradient, the variable families a term
   must reach (the direction skip for the direction term, the variance context for the NLL), and the learnable
   indicators' output channels. A term is exempt only when its differentiable part is exactly 0 on the batch: its own
   value (a weight of 0, or a hinge that is off), except coherence (its magnitude-ordering hinge: the sign-agreement
   and target-smoothness parts carry no gradient) and vac_overflow (its head, the overflow or under ``signal_energy``
   the projection's energy: the target it is compared with is under ``stop_gradient``). Exempt terms, and (term,
   group) pairs declared zero, are written to the measurement's ``gradient.checks`` with their reason. **The share
   bounds are advisory** (``SHARE_FINDING_LEVEL``): a term's or a group's share outside its bounds is a ``warning``,
   recorded with its value and bounds and logged, and it does not block; the floors, the families and the indicator
   outputs block.
4. **One-batch overfit.** K steps of the model's own ``train_step`` (its optimizers and learning rates, as configured)
   on the one fixed batch. Before each step the stochastic layers are reset (the same noise draw every step, so the
   objective is fixed) and the metrics are reset (the logged loss is that step's own, not Keras's running mean over
   the steps). The loss after the K-th update is read with the same draw. The statistic is
   ``1 - mean(loss after K-2, K-1, K updates) / |loss before the first|``. The terms are read again afterwards: that is
   where the hinge terms that are 0 at initialisation (Casimir, IFE, vacuum) can become non-zero, so it is recorded
   which of them did.

:func:`measure` returns plain numbers (this is what ``scripts/calibrate_preflight.py`` runs on every healthy
configuration and draw); :func:`judge` turns them into findings.
"""
from __future__ import annotations

import hashlib
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from neural_trade.core.config import Config

logger = logging.getLogger(__name__)

#: the measurement this module makes (the forward, the overfit statistic, the recorded parts). A thresholds file is
#: calibrated on one spec and judges only measurements of it (its ``spec``, :func:`thresholds_spec`)
SPEC = 3
#: the census windows the maths parts measure (the knob census keeps its own 12): at 12 a few windows whose
#: variance head starts small dominate the NLL's gradient and so every share (scripts/calibrate_preflight.py). A
#: budget of window-bars, 128 windows of the reference 60 bars: a longer LOOKBACK gets fewer windows (the learnable
#: indicators build batch x T x T matrices: 128 windows of 240 bars took 8 minutes and 30 GB on the CPU)
MATHS_WINDOW_BARS = 7680
MATHS_BATCH = 128
#: the windows the one-batch overfit trains on (the first of the census's): fitting one small batch is the question,
#: and 10 steps on 128 windows cost about 35 s on the CPU against about 8 on 12
OVERFIT_BATCH = 12
_CONFIGS = Path(__file__).resolve().parents[3] / "configs"
THRESHOLDS_PATH = _CONFIGS / "preflight_thresholds_v4.yaml"
#: the earlier files, frozen (D-064) and no longer judged: v1 (the training=False gradient census, a running-mean
#: overfit, the exemptions in code; spec 1), v2 (spec 2, never wired: share bounds on the near-threshold hinges)
#: and v3 (spec 2: 12 census windows, the configured weights, no share bound at all on the four hinges)
THRESHOLDS_V1_PATH = _CONFIGS / "preflight_thresholds_v1.yaml"
THRESHOLDS_V2_PATH = _CONFIGS / "preflight_thresholds_v2.yaml"
THRESHOLDS_V3_PATH = _CONFIGS / "preflight_thresholds_v3.yaml"
GROUPS = ("trunk", "head", "indicator")
#: The level of a share-bound finding (``gradient_share``, a term's share in its group; ``gradient_group``, a group's
#: share of the whole gradient). 'warning': recorded in preflight.json with its value and bounds and logged by the
#: gate, never a block. NT-326's fallback, fixed by the lead before repair round 2 and applied after qa-deep's round 2:
#: 3 of 78 fresh healthy draws were blocked by share bounds alone (trend, the layer regulariser), and NLL's and vol's
#: upper bounds are 1 in every group, so they bound nothing. The share check stays advisory until the owner decides its
#: design (the statistic, the margins); the thresholds file keeps its bounds (D-064: v4 is not edited).
SHARE_FINDING_LEVEL = "warning"
DEFAULT_STEPS = 10
INDICATOR_LAYER = "learnable_indicators"
UNITS_MULT = 10.0
#: the variable families the census measures (name marker); the thresholds file says which term must reach which
FAMILY_MARKERS = {"skip": "_skip/", "context": "_context/"}
#: hinge components whose value after the overfit the calibration tabulates
HINGES = ("casimir_val", "vac_val", "ife_val", "coherence_penalty_val")


# ------------------------------------------------------------------------------------------------- thresholds
def load_thresholds(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The thresholds file as a dict with its ``sha256``, or None when it does not exist."""
    import yaml
    p = Path(path) if path else THRESHOLDS_PATH
    if not p.exists():
        return None
    raw = p.read_bytes()
    data = yaml.safe_load(raw) or {}
    data["sha256"] = _sha256(raw)
    return data


def _sha256(raw: bytes) -> str:
    """sha256 of the file with LF line endings (what git stores: ``*.yaml text eol=lf``), so a Windows working copy
    and a Linux checkout give the same hash."""
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def thresholds_hash() -> Optional[str]:
    """sha256 of the thresholds file (part of the census cache key), None when it is absent."""
    return _sha256(THRESHOLDS_PATH.read_bytes()) if THRESHOLDS_PATH.exists() else None


def thresholds_spec(thr: Mapping[str, Any]) -> int:
    """The measurement spec a thresholds file was calibrated on: its ``spec``, else its ``version`` (v1 and v2, whose
    version and spec are the same number)."""
    return int(thr.get("spec", thr.get("version", 0)) or 0)


def _same(a, b) -> bool:
    """Config value equality for the declared rules: a bool equals only a bool (``False == 0`` is not a match)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    return a == b


def _condition_holds(cfg, condition: Mapping[str, Sequence[Any]]) -> bool:
    """Every field of ``condition`` has one of its listed values in ``cfg`` (the form of ``FieldSpec.inactive_when``)."""
    for name, allowed in condition.items():
        value = getattr(cfg, name, None)
        if not any(_same(value, a) for a in (allowed if isinstance(allowed, (list, tuple)) else [allowed])):
            return False
    return True


def declared_zero(cfg: Optional[Config], term: str, group: str,
                  rules: Optional[Sequence[Mapping[str, Any]]]) -> Optional[str]:
    """The reason the thresholds file gives for a (term, group) gradient being zero by construction in ``cfg``, or
    None. A rule lists ``terms``, ``groups``, a ``reason`` and optionally ``when``: a list of conditions (field ->
    allowed values), any one of which makes it apply; a rule without ``when`` always applies."""
    for rule in rules or ():
        if term not in rule.get("terms", ()) or group not in rule.get("groups", ()):
            continue
        when = rule.get("when")
        if not when or (cfg is not None and any(_condition_holds(cfg, c) for c in when)):
            return str(rule.get("reason", "declared zero"))
    return None


def exemption(meas_gradient: Mapping[str, Any], term: str, rules: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Whether ``term`` is exempt from its floor and share bounds in this measurement, and why: its differentiable
    part (``rules['part'][term]``, a measured quantity in ``gradient.parts``; the term's own value by default) is
    exactly 0. None when the term is checked."""
    values = meas_gradient.get("values", {})
    quantity = (rules.get("part") or {}).get(term)
    part = values.get(term) if quantity is None else (meas_gradient.get("parts") or {}).get(quantity)
    if part is None or part != 0.0:
        return None
    reasons = rules.get("reason") or {}
    return {"status": "exempt", "reason": str(reasons.get(term, reasons.get("default", "its value is 0"))),
            "value": values.get(term), "part": quantity or "value", "part_value": part}


# ------------------------------------------------------------------------------------------------- measurement
def _floats(comps) -> Dict[str, float]:
    return {k: float(v) for k, v in comps._asdict().items()}


def _loss_and_heads(census, model):
    """The components and the heads of the census's own forward (``_Census._forward``: ``training=True``, the
    stochastic layers reset to the census seed); the unsigned head's logits (NT-320) are split off by name and enter
    ``custom_loss`` as its own term."""
    from neural_trade.core.horizons import predictive_outputs_type
    from neural_trade.training.preflight import split_unsigned
    d = census.base["data"]
    pred, unsigned = split_unsigned(model, census.base["pred"], d)
    n = model.n_horizons
    heads = predictive_outputs_type(n)(*pred)
    comps = model.custom_loss(d["x"], d["y"], pred[:3 * n], d["last_close"], d["ext"],
                              vacuum_overflow=heads.vacuum_overflow, unsigned=unsigned)
    return comps, heads


def _close_window(cfg: Config, x):
    """The window ``custom_loss`` reads: the close series of a multi-series input (``CustomTrainModel.custom_loss``)."""
    series = list(getattr(cfg, "INPUT_SERIES", None) or ["close"])
    if len(series) > 1 and x.ndim == 3:
        return x[:, :, series.index("close")]
    return x


def _unsigned_expectation_inputs(census):
    """``(labels, baseline probabilities)``, each ``[B, N, E]``, of the census batch for the unsigned head's
    expectation (NT-320): the HAR logistic the census fitted (``_Census._build``) applied in NumPy to the batch's seven
    variance-context features; None without the head."""
    baseline = census.base.get("unsigned_baseline")
    if baseline is None:
        return None
    import numpy as np
    from neural_trade.training.unsigned import context_features
    d = census.base["data"]
    z = context_features(census.base["model"], d["x"].numpy())
    return np.asarray(d["unsigned"], dtype=np.float64), baseline.probabilities(z)


def _terms_check(cfg: Config, census, model, comps: Mapping[str, float], heads) -> Dict[str, Any]:
    import numpy as np
    from neural_trade.losses import expected_init as ei
    d = census.base["data"]
    n = model.n_horizons
    exp = ei.expected_terms(
        model=model, cfg=cfg, x_window=_close_window(cfg, d["x"].numpy()), y_scaled=d["y"].numpy(),
        y_raw=d["y"].numpy() * census.pred_scale + census.pred_mean, last_close=d["last_close"].numpy().reshape(-1),
        extended=d["ext"].numpy(), heads=[np.asarray(t) for t in list(heads)[:3 * n]],
        overflow=np.asarray(heads.vacuum_overflow), reg_loss=comps["reg_loss"],
        pred_scale=census.pred_scale, pred_mean=census.pred_mean, unsigned=_unsigned_expectation_inputs(census))
    rows: Dict[str, Any] = {}
    for name, e in exp.items():
        m = comps.get(name)
        row = e.to_dict()
        row["measured"] = m
        row["active"] = bool(e.weight != 0.0)
        rows[name] = row
    total_exp = ei.expected_total(model, exp, comps, n)
    rows["total"] = {"expected": total_exp, "measured": comps["total"], "weight": 1.0, "active": True,
                     "kind": "formula", "derivation": ei.DERIVATIONS["total"]}
    return rows


def _differentiable_parts(model, pred, heads) -> Dict[str, float]:
    """The measured quantities whose exact zero exempts a term (the thresholds file's ``exempt_when_zero.part``):
    the coherence penalty's magnitude-ordering hinge ``s_N mean(sum_pairs relu(|p_a| - |p_b|))`` (its only part with
    a gradient), and the largest vacuum-overflow output over the batch (vac_overflow's only input with a gradient)."""
    import numpy as np
    from neural_trade.core.horizons import neighbour_pairs, pair_sum_scale
    n = model.n_horizons
    price = [np.abs(np.asarray(pred[3 * i], dtype=np.float64).reshape(-1)) for i in range(n)]
    pairs = neighbour_pairs(n)
    mag = 0.0
    if pairs:
        mag = float(np.mean(sum(np.maximum(price[a] - price[b], 0.0) for a, b in pairs))) * pair_sum_scale(n)
    ov = heads.vacuum_overflow
    ov_max = float(np.max(np.asarray(ov))) if ov is not None else 0.0
    return {"coherence_magnitude": mag, "vacuum_overflow_max": ov_max}


def _gradient_census(census, model) -> Dict[str, Any]:
    """One persistent tape and one Jacobian over all trainable variables (the probe's own machinery, NT-340) in
    ``train_step``'s forward with the census's noise draw, then the per-term, per-group norms and shares, the
    differentiable parts, and the per-term smallest norm over each variable family."""
    import tensorflow as tf
    from neural_trade.core.horizons import predictive_outputs_type
    from neural_trade.training.preflight import split_unsigned
    from neural_trade.training.reset import reset_stateful_rngs
    d = census.base["data"]
    groups = model._probe_groups_of()
    reset_stateful_rngs(census.base["model"], census.seed)
    with tf.GradientTape(persistent=True) as tape:
        pred, unsigned = split_unsigned(model, model(d["x"], training=True), d)
        heads = predictive_outputs_type(model.n_horizons)(*pred)
        c = model.custom_loss(d["x"], d["y"], pred[:3 * model.n_horizons], d["last_close"], d["ext"],
                              vacuum_overflow=heads.vacuum_overflow, unsigned=unsigned)
        terms = model._probe_term_values(c)
        values = {k: float(terms[k]) for k in terms}
        names = [k for k in terms if values[k] != 0.0]   # a term of value 0 has no gradient (exempt, judge())
        stacked = tf.stack([tf.cast(c.total, tf.float32)] + [tf.cast(terms[k], tf.float32) for k in names])
    all_vars = list(model.trainable_variables)
    jac = tape.jacobian(stacked, all_vars, experimental_use_pfor=False)
    n_t = len(names) + 1     # the total first
    parts = [tf.reshape(j if j is not None else tf.zeros([n_t] + v.shape.as_list()), [n_t, -1])
             for j, v in zip(jac, all_vars)]
    del tape
    ids = {g: {id(v) for v in vs} for g, vs in groups.items()}
    out: Dict[str, Any] = {"forward": "training", "groups": {g: len(vs) for g, vs in groups.items()},
                           "values": values, "parts": _differentiable_parts(model, pred, heads),
                           "terms": {}, "families": {}}
    norms: Dict[str, Dict[str, float]] = {k: {} for k in names}
    total_norm: Dict[str, float] = {}
    for g in GROUPS:
        sel = [p for p, v in zip(parts, all_vars) if id(v) in ids[g]]
        if not sel:
            continue
        rows = tf.concat(sel, axis=1)
        total_norm[g] = float(tf.norm(rows[0]))
        for i, k in enumerate(names):
            norms[k][g] = float(tf.norm(rows[i + 1]))
    out["total"] = total_norm
    out["group_share"] = {g: v / (sum(total_norm.values()) + 1e-8) for g, v in total_norm.items()}
    for g in GROUPS:
        total = sum(norms[k].get(g, 0.0) for k in names) + 1e-8
        for k in names:
            if g in norms[k]:
                out["terms"].setdefault(k, {})[g] = {"norm": norms[k][g], "share": norms[k][g] / total}
    for family, marker in FAMILY_MARKERS.items():
        idx = [i for i, v in enumerate(all_vars) if marker in v.name + "/"]
        if not idx:
            continue
        per_term: Dict[str, Any] = {}
        for row, k in enumerate(names, start=1):
            per_var = {all_vars[i].name: float(tf.norm(parts[i][row])) for i in idx}
            worst = min(per_var, key=per_var.get)
            per_term[k] = {"min_norm": per_var[worst], "variable": worst}
        out["families"][family] = {"n_vars": len(idx), "terms": per_term}
    return out


def _indicator_outputs(census) -> Optional[Dict[str, Any]]:
    """The learnable-indicator layer's output on the census batch (``train_step``'s forward, the census draw): the
    standard deviation of every channel over the batch and the window. A channel that is constant is an indicator that
    carries nothing (the original's forward x20 on the indicator logits saturated the alphas and made indicators
    constant); the thresholds file says below what std a channel is constant. None for a model without the layer."""
    import numpy as np
    import tensorflow as tf
    from neural_trade.training.reset import reset_stateful_rngs
    base = census.base["model"]
    try:
        layer = base.get_layer(INDICATOR_LAYER)
    except ValueError:
        return None
    sub = tf.keras.Model(base.inputs, layer.output)
    reset_stateful_rngs(base, census.seed)
    out = np.asarray(sub(census.base["data"]["x"], training=True))
    sd = out.reshape(-1, out.shape[-1]).std(axis=0)
    return {"channels": int(sd.size), "stds": [float(s) for s in sd], "min_std": float(sd.min()),
            "median_std": float(np.median(sd))}


def _overfit(census, model, steps: int) -> Dict[str, Any]:
    """``steps`` ``train_step``s of the model's own optimizers (and the weights the first training step uses) on the
    first ``OVERFIT_BATCH`` census windows, the stochastic layers and the metrics reset before each, so ``loss[k]`` is
    the training loss after ``k`` updates under one fixed noise draw; ``loss[steps]`` and every component after the
    last update come from one more forward with the same draw."""
    from neural_trade.core.horizons import predictive_outputs_type
    from neural_trade.training.preflight import census_batch, split_unsigned
    from neural_trade.training.reset import reset_stateful_rngs
    n = OVERFIT_BATCH
    d = {key: census.base["data"][key][:n] for key in ("x", "y", "last_close", "ext", "unsigned")
         if key in census.base["data"]}
    base = census.base["model"]
    batch = census_batch(d)
    history: List[float] = []
    for _ in range(int(steps)):
        model.reset_metrics()           # the logged loss is a Keras Mean: without this it averages the steps so far
        reset_stateful_rngs(base, census.seed)
        logs = model.train_step(batch)
        history.append(float(logs["loss"]))
    reset_stateful_rngs(base, census.seed)
    pred, unsigned = split_unsigned(model, model(d["x"], training=True), d)
    heads = predictive_outputs_type(model.n_horizons)(*pred)
    comps = model.custom_loss(d["x"], d["y"], pred[:3 * model.n_horizons], d["last_close"], d["ext"],
                              vacuum_overflow=heads.vacuum_overflow, unsigned=unsigned)
    history.append(float(comps.total))
    return {"steps": int(steps), "batch": int(n), "loss": history, "after": _floats(comps)}


def reduction(history: List[float], steps: int, tail: int = 3) -> float:
    """``1 - mean(the losses after the last tail updates) / |loss before the first update|`` over ``history[:steps +
    1]`` (``history[k]`` is the loss after ``k`` updates); NaN when the history is shorter or non-finite."""
    h = history[:int(steps) + 1]
    if steps < 1 or len(h) < int(steps) + 1 or not all(math.isfinite(x) for x in h) or h[0] == 0:
        return float("nan")
    last = h[-min(tail, len(h) - 1):]
    return (h[0] - sum(last) / len(last)) / abs(h[0])


PARTS = ("terms", "units", "gradient", "overfit")


def maths_batch(cfg) -> int:
    """The census windows of the maths parts for ``cfg``: ``MATHS_WINDOW_BARS // LOOKBACK``, at most ``MATHS_BATCH``
    (128 at the reference 60 bars, 64 at 120, 32 at 240) and at least ``OVERFIT_BATCH``."""
    lookback = max(1, int(getattr(cfg, "LOOKBACK", 60) or 60))
    return int(max(OVERFIT_BATCH, min(MATHS_BATCH, MATHS_WINDOW_BARS // lookback)))


def _weight_names() -> Tuple[str, ...]:
    """Every loss weight of ``CustomTrainModel``: the variable-backed ``lambda_<key>`` properties and the plain
    ``lambda_dir_align_outer``."""
    from neural_trade.training.lambdas import _LAMBDA_VARIABLE_KEYS
    return tuple(f"lambda_{k}" for k in _LAMBDA_VARIABLE_KEYS) + ("lambda_dir_align_outer",)


def _weights(model) -> Dict[str, float]:
    return {n: float(getattr(model, n)) for n in _weight_names() if getattr(model, n, None) is not None}


def _set_training_weights(census, model, calibrated: bool) -> Dict[str, Any]:
    """Give ``model`` the loss weights the first training step of ``train_and_evaluate`` uses: the trainer builds the
    model with the configured weights, runs ``calibrate_loss_weights`` when it calibrates (its default; the gate knows
    which), then ``ablate`` with ``ABLATE_LAMBDAS``, then trains. The same two calls run here, the calibration pass on
    the census batch (one warm-up and one sampled batch). The record holds both weightings."""
    import tensorflow as tf
    from neural_trade.training.lambda_calibration import calibrate_loss_weights
    from neural_trade.training.lambdas import ablate
    from neural_trade.training.preflight import census_batch
    from neural_trade.training.reset import reset_stateful_rngs
    rec: Dict[str, Any] = {"calibrated": bool(calibrated), "configured": _weights(model)}
    if calibrated:
        ds = tf.data.Dataset.from_tensors(census_batch(census.base["data"])).repeat()
        reset_stateful_rngs(census.base["model"], census.seed)
        res = calibrate_loss_weights(model, ds, census.cfg, int(census.cfg.BATCH_SIZE))
        rec["calibration"] = None if res is None else {
            k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in res.items()}
    ablations = list(getattr(census.cfg, "ABLATE_LAMBDAS", None) or [])
    if ablations:
        rec["ablated"] = ablate(model, ablations)
    rec["trained"] = _weights(model)
    return rec


def measure(cfg: Config, *, steps: int = DEFAULT_STEPS, parts=PARTS, seed: Optional[int] = None,
            batch: Optional[int] = None, calibrated: bool = True) -> Dict[str, Any]:
    """The four measurements of the module docstring for ``cfg`` (``parts`` selects which: the preflight runs
    "terms, units, gradient" and "overfit" in two subprocesses side by side). Plain numbers, no judgement. ``seed``
    is the census draw (the model's initial weights, the batch and the noise; ``preflight.CENSUS_SEED`` by default,
    which is what the preflight uses; the calibration measures other draws too). ``batch`` is the number of census
    windows (``maths_batch(cfg)`` by default). ``calibrated``: whether the run calibrates its loss weights before training
    (``train_and_evaluate(calibrate=...)``); every part is measured with the weights the first training step uses.

    Runs in whichever process calls it (the preflight calls it in a CPU subprocess); the caller must have loaded the
    registries (``registries.load_all``) so that plugin models, losses and optimizers resolve."""
    from neural_trade.training.lambdas import ablate
    from neural_trade.training.preflight import _Census
    t0 = time.perf_counter()
    timings: Dict[str, float] = {}
    b = int(batch or maths_batch(cfg))
    census = _Census(cfg, batch=b, step=False, seed=seed)
    model, _pair = census._custom(census.cfg, census.base["model"])
    weights = _set_training_weights(census, model, calibrated)
    timings["build"] = round(time.perf_counter() - t0, 2)
    out: Dict[str, Any] = {"spec": SPEC, "seed": census.seed, "forward": "training", "batch": census.batch,
                           "horizons": model.n_horizons, "objective": str(getattr(cfg, "LOSS_NAME", "custom_loss")),
                           "parts": list(parts), "weights": weights}
    if "terms" in parts:
        comps_t, heads = _loss_and_heads(census, model)
        comps = _floats(comps_t)
        out["components"] = comps
        out["terms"] = _terms_check(census.cfg, census, model, comps, heads)
    if "units" in parts:
        t1 = time.perf_counter()
        scaled = _Census(cfg, batch=b, step=False, price_mult=UNITS_MULT, seed=seed)
        smodel, _ = scaled._custom(scaled.cfg, scaled.base["model"])
        for name, value in weights["trained"].items():   # the same weights: the units check compares one weighting
            setattr(smodel, name, value)
        if weights.get("ablated"):
            ablate(smodel, weights["ablated"])
        out["units"] = {"price_mult": UNITS_MULT, "components": _floats(_loss_and_heads(scaled, smodel)[0])}
        timings["units"] = round(time.perf_counter() - t1, 2)
    if "gradient" in parts:
        t1 = time.perf_counter()
        out["gradient"] = _gradient_census(census, model)
        out["gradient"]["indicator_output"] = _indicator_outputs(census)
        timings["gradient"] = round(time.perf_counter() - t1, 2)
    if "overfit" in parts and steps:
        t1 = time.perf_counter()
        out["overfit"] = _overfit(census, model, steps)
        timings["overfit"] = round(time.perf_counter() - t1, 2)
    out["timings"] = timings
    out["seconds"] = round(time.perf_counter() - t0, 3)
    return out


def merge(*results: Mapping[str, Any]) -> Dict[str, Any]:
    """The union of the part results of one configuration."""
    out: Dict[str, Any] = {"timings": {}}
    for r in results:
        for k, v in r.items():
            if k == "timings":
                out["timings"].update(v)
            elif k == "seconds":
                out["seconds"] = max(out.get("seconds", 0.0), v)
            elif k == "parts":
                out["parts"] = sorted(set(out.get("parts", [])) | set(v))
            else:
                out[k] = v
    return out


# ------------------------------------------------------------------------------------------------- judgement
def _family(name: str) -> str:
    """``point_h1`` -> ``point``: thresholds are per term family."""
    head, _, tail = name.rpartition("_")
    return head if head and tail.startswith("h") and tail[1:].isdigit() else name


def _finding(kind: str, field: str, message: str, detail=None, level: str = "violation"):
    from neural_trade.training.preflight import Finding
    return Finding(kind, field, message, level=level, detail=detail or {})


def judge(meas: Mapping[str, Any], thr: Mapping[str, Any], cfg: Optional[Config] = None, *,
          steps: Optional[int] = None) -> List[Any]:
    """Findings (violations and notes) of ``meas`` against the thresholds ``thr``. Every message names the term, the
    group or the path, the value and the bound. Writes what it decided back into ``meas`` (each term's ``check``,
    ``gradient.checks`` with every exemption and its reason, the overfit ``reduction``), so ``preflight.json`` shows
    it."""
    from neural_trade.losses.expected_init import tolerance
    findings: List[Any] = []
    if thresholds_spec(thr) != int(meas.get("spec", 0) or 0):
        findings.append(_finding(
            "census_error", "(maths)", f"the thresholds file (version {thr.get('version')}) was calibrated on "
            f"measurement spec {thresholds_spec(thr)} but the measurement is spec {meas.get('spec')} "
            f"(training/preflight_maths.py SPEC): its numbers do not apply, so the mathematics checks were not "
            f"judged"))
        return findings
    li = thr.get("loss_at_init", {})
    rel, ab = float(li.get("rel_tol", 1e-3)), float(li.get("abs_tol", 1e-5))
    per_term = li.get("terms", {}) or {}
    for name, row in meas.get("terms", {}).items():
        if not row.get("active") or row.get("kind") == "structural":
            continue
        if name == "total" and meas.get("objective", "custom_loss") != "custom_loss":
            continue
        t = per_term.get(_family(name), {})
        res = tolerance(row["expected"], row["measured"], float(t.get("rel_tol", rel)), float(t.get("abs_tol", ab)))
        row["check"] = res
        if not res["ok"] or not math.isfinite(row["measured"]):
            findings.append(_finding(
                "loss_at_init", name, f"loss term {name} at initialisation is {row['measured']:.6g}, its "
                f"expectation is {row['expected']:.6g} (|diff| {res['err']:.3g} > allowed {res['allowed']:.3g}): "
                f"the term is not what its derivation says ({row.get('derivation', '')[:160]})",
                detail={"measured": row["measured"], "expected": row["expected"]}))
    band = float(li.get("direction_ln2_band", 0.0))
    if band:
        ln2 = math.log(2.0)
        for name, row in meas.get("terms", {}).items():
            if name.startswith("dir_h") and row.get("active") and abs(row["measured"] - ln2) > band:
                findings.append(_finding(
                    "direction_prior", name, f"{name} at initialisation is {row['measured']:.4f}; BCE at a zero logit "
                    f"is ln 2 = {ln2:.4f} and the direction head may start at most {band:g} from it: the direction "
                    f"skip or the head starts away from 0.5 (an untrained skip, NT-307). A note, not a block: the "
                    f"band is a fixed prior, not a calibrated threshold, and the pre-D-073 configurations start "
                    f"there", detail={"measured": row["measured"], "ln2": ln2}, level="note"))
    un = thr.get("units", {})
    if "units" in meas:
        urel, uabs = float(un.get("rel_tol", 1e-2)), float(un.get("abs_tol", 1e-4))
        for name, base in meas["components"].items():
            other = meas["units"]["components"].get(name)
            if other is None:
                continue
            res = tolerance(base, other, urel, uabs)
            if not res["ok"] or not math.isfinite(other):
                findings.append(_finding(
                    "units", name, f"{name} is {base:.6g} and {other:.6g} when every price is multiplied by "
                    f"{meas['units']['price_mult']:g} (allowed |diff| {res['allowed']:.3g}): the term carries "
                    f"price units, it must be dimensionless", detail={"base": base, "scaled": other}))
    if meas.get("gradient") is not None:
        findings += _judge_gradient(meas["gradient"], thr.get("gradient", {}) or {}, cfg)
    of, ot = meas.get("overfit"), thr.get("overfit", {})
    if of is not None and ot:
        k = int(steps or ot.get("steps", of["steps"]))
        red = reduction(of["loss"], k)
        of["reduction"] = red
        need = float(ot.get("min_reduction", 0.0))
        if not (red >= need):
            findings.append(_finding(
                "overfit", "(train_step)", f"{k} optimizer steps on one fixed batch (one fixed noise draw) lowered its "
                f"training loss by {red:.4f} (from {of['loss'][0]:.4g} to {of['loss'][min(k, len(of['loss']) - 1)]:.4g} "
                f"after the last update); at least {need:g} is required: the real setup cannot even fit one batch "
                f"(learning rate, clip, a frozen or detached path)", detail={"reduction": red, "steps": k}))
    return findings


def _judge_gradient(g: Dict[str, Any], gt: Mapping[str, Any], cfg: Optional[Config]) -> List[Any]:
    """The gradient census against ``gt`` (the file's ``gradient`` section); fills ``g['checks']``."""
    findings: List[Any] = []
    floors, shares = gt.get("floor", {}) or {}, gt.get("share", {}) or {}
    exempt_rules = gt.get("exempt_when_zero", {}) or {}
    zero_rules = gt.get("declared_zero", []) or []
    hinges = gt.get("hinges", {}) or {}     # no lower share bound (their bounds start at 0); upper bound and floor apply
    checks: Dict[str, Any] = {}
    for term in g.get("values", {}):
        ex = exemption(g, term, exempt_rules)
        if ex is not None:
            checks[term] = ex
            live = {grp: rec["norm"] for grp, rec in g["terms"].get(term, {}).items() if rec["norm"] > 0.0}
            if live:   # the rule says the gradient is 0 by construction: a live one means the rule is stale
                findings.append(_finding(
                    "gradient_exemption", term, f"loss term '{term}' is exempt ({ex['reason']}), but its gradient is "
                    f"not zero ({live}): the exemption no longer describes the code", detail={"norms": live},
                    level="note"))
            continue
        groups: Dict[str, Any] = {}
        for grp, rec in g["terms"].get(term, {}).items():
            why = declared_zero(cfg, term, grp, zero_rules)
            if why:
                groups[grp] = {"status": "declared_zero", "reason": why, "norm": rec["norm"]}
                continue
            fl = (floors.get(term) or {}).get(grp)
            bnd = (shares.get(term) or {}).get(grp)
            groups[grp] = {"status": "checked" if fl is not None else "no_floor", "norm": rec["norm"],
                           "share": rec["share"], "floor": fl, "bounds": bnd}
            if term in hinges:
                groups[grp]["hinge"] = str(hinges[term])
            if fl is not None and rec["norm"] < float(fl):
                findings.append(_finding(
                    "gradient_floor", term, f"the gradient of loss term '{term}' to the {grp} group is "
                    f"{rec['norm']:.3g}, below the floor {float(fl):.3g}: the term does not reach its parameters "
                    f"(computed from targets alone, behind a stop_gradient, or saturated)",
                    detail={"group": grp, "norm": rec["norm"], "floor": float(fl)}))
            if bnd and not (float(bnd[0]) <= rec["share"] <= float(bnd[1])):
                findings.append(_finding(
                    "gradient_share", term, f"the share of loss term '{term}' in the {grp} group's gradient is "
                    f"{rec['share']:.4g}, outside the declared bounds [{float(bnd[0]):.4g}, {float(bnd[1]):.4g}] "
                    f"(advisory: the share bounds do not block, NT-326)",
                    detail={"group": grp, "share": rec["share"], "bounds": list(bnd)}, level=SHARE_FINDING_LEVEL))
        checks[term] = {"status": "active", "value": g["values"][term], "groups": groups}
        if groups and not any(s["status"] == "checked" for s in groups.values()):
            findings.append(_finding(
                "gradient_unchecked", term, f"loss term '{term}' is active (value {g['values'][term]:.4g}) but no "
                f"group of it has a calibrated floor in this configuration "
                f"({ {k: v['status'] for k, v in groups.items()} }): no check here shows that it reaches its "
                f"parameters", level="note"))
    g["checks"] = checks
    for grp, bnd in (gt.get("group_share", {}) or {}).items():
        share = (g.get("group_share") or {}).get(grp)
        if share is not None and not (float(bnd[0]) <= share <= float(bnd[1])):
            findings.append(_finding(
                "gradient_group", grp, f"the {grp} group carries {share:.4f} of the whole loss's gradient norm, "
                f"outside the declared bounds [{float(bnd[0]):.4g}, {float(bnd[1]):.4g}]: a group that learns "
                f"nothing, or all of it (a forward multiplier that saturates the indicators, a detached trunk; "
                f"advisory: the share bounds do not block, NT-326)",
                detail={"group": grp, "share": share, "bounds": list(bnd)}, level=SHARE_FINDING_LEVEL))
    io, iot = g.get("indicator_output"), gt.get("indicator_output") or {}
    if io and iot:
        constant_std = float(iot.get("constant_std", 0.0))
        io["constant_channels"] = int(sum(1 for s in io.get("stds", []) if s < constant_std))
        allowed = int(iot.get("max_constant_channels", 0))
        floor = float(iot.get("min_std_floor", 0.0))
        if io["constant_channels"] > allowed or io["min_std"] < floor:
            findings.append(_finding(
                "indicator_output", "learnable_indicators", f"{io['constant_channels']} of {io['channels']} "
                f"indicator channels are constant on the census batch (std below {constant_std:g}; smallest std "
                f"{io['min_std']:.3g}, floor {floor:.3g}, at most {allowed} constant allowed): the indicators carry "
                f"no information (a forward multiplier on the logits saturates the alphas)",
                detail={k: v for k, v in io.items() if k != "stds"}))
    for family, req in (gt.get("families", {}) or {}).items():
        term = req.get("term")
        rec = ((g.get("families") or {}).get(family) or {}).get("terms", {}).get(term)
        if rec is None or checks.get(term, {}).get("status") != "active":
            continue    # the model has no such variables, or the term is off here
        fl = req.get("floor")
        if fl is not None and rec["min_norm"] < float(fl):
            findings.append(_finding(
                "gradient_family", family, f"loss term '{term}' gives variable {rec['variable']} a gradient of "
                f"{rec['min_norm']:.3g}, below the floor {float(fl):.3g}: the {family} path does not learn "
                f"(a stop_gradient on it, or it is detached)", detail={"term": term, "variable": rec["variable"]}))
    return findings
