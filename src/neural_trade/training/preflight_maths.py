"""The training preflight, part 2 (NT-326, D-074): the mathematics at initialisation.

Four measurements on the census batch (the seeded synthetic windows of ``training/preflight.py``, CPU, in a
subprocess, never in the training process), then one judgement against a pre-registered thresholds file
(``configs/preflight_thresholds_v1.yaml``, D-064's rule: calibrated on stored healthy configurations, committed alone,
before any code blocks on it; its sha256 is in RUNBOOK and in every ``preflight.json``):

1. **Loss at initialisation.** Every active term of ``custom_loss`` against its expectation, recomputed in NumPy from
   the batch (``losses/expected_init.py``, one line of derivation per term), and the direction BCE against ``ln 2``
   (the value at a zero logit) within a band.
2. **Units.** The census rebuilt with every quote-currency quantity times 10 (prices, deltas, the target scale and
   mean; the trunk normaliser and the direction skip refitted on it): no component may move by more than a tolerance.
3. **Gradient census.** One Jacobian (NT-340) of the stacked weighted terms over all trainable variables, split into
   the groups trunk / head / indicator: every active term's gradient norm per group against a floor, its share of
   the group's gradient against declared bounds, and the variable families a term must reach (the direction skip for
   the direction term, the variance context for the NLL).
4. **One-batch overfit.** K optimizer steps of the model's own ``train_step`` (its optimizers and learning rates, as
   configured) on the one fixed batch must lower its training loss by at least a stated fraction. The terms are read
   again afterwards: that is where the hinge terms that are 0 at initialisation (Casimir, IFE, vacuum, the coherence
   ordering) can become non-zero, so it is recorded which of them did.

:func:`measure` returns plain numbers (this is what ``scripts/calibrate_preflight.py`` runs on every healthy
configuration); :func:`judge` turns them into findings.
"""
from __future__ import annotations

import hashlib
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from neural_trade.core.config import Config

logger = logging.getLogger(__name__)

THRESHOLDS_PATH = Path(__file__).resolve().parents[3] / "configs" / "preflight_thresholds_v1.yaml"
GROUPS = ("trunk", "head", "indicator")
DEFAULT_STEPS = 10
INDICATOR_LAYER = "learnable_indicators"
CONSTANT_STD = 1e-6      # a channel whose standard deviation over the batch and the window is below this is constant
UNITS_MULT = 10.0
#: terms whose gradient may be exactly zero at initialisation (a hinge that is off, a term with no weight on the
#: layers it regularises, a part-constant sum); they are exempt from the gradient floor
GRADIENT_OPTIONAL = frozenset({"casimir", "vac", "ife", "coherence", "inter_reg", "vac_overflow"})
#: the variable families a term must reach: name marker, the Config switch that creates them
REQUIRED_FAMILIES = {"dir": ("skip", "_skip/"), "nll": ("context", "_context/")}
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


def declared_zero(cfg: Optional[Config], term: str, group: str) -> Optional[str]:
    """The reason a (term, group) gradient is zero at initialisation by design, or None. With
    ``DIRECTION_DEEP_ZERO_INIT`` the direction head's deep logit kernel starts at 0, so at initialisation a loss on
    the direction probability (the direction term, its Gaussian alignment, the soft ECE) reaches only the head group
    (the logit kernel, the skip, the bias), not the trunk or the indicators."""
    if (cfg is not None and term in ("dir", "dir_align", "soft_ece") and group in ("trunk", "indicator")
            and bool(getattr(cfg, "DIRECTION_DEEP_ZERO_INIT", False))):
        return ("DIRECTION_DEEP_ZERO_INIT: the deep logit kernel starts at 0, so a loss on the direction "
                "probability reaches the head only")
    return None


# ------------------------------------------------------------------------------------------------- measurement
def _floats(comps) -> Dict[str, float]:
    return {k: float(v) for k, v in comps._asdict().items()}


def _loss_and_heads(census, model):
    from neural_trade.core.horizons import predictive_outputs_type
    d, pred = census.base["data"], census.base["pred"]
    n = model.n_horizons
    heads = predictive_outputs_type(n)(*pred)
    comps = model.custom_loss(d["x"], d["y"], pred[:3 * n], d["last_close"], d["ext"],
                              vacuum_overflow=heads.vacuum_overflow)
    return comps, heads


def _close_window(cfg: Config, x):
    """The window ``custom_loss`` reads: the close series of a multi-series input (``CustomTrainModel.custom_loss``)."""
    series = list(getattr(cfg, "INPUT_SERIES", None) or ["close"])
    if len(series) > 1 and x.ndim == 3:
        return x[:, :, series.index("close")]
    return x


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
        pred_scale=census.pred_scale, pred_mean=census.pred_mean)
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


def _gradient_census(census, model) -> Dict[str, Any]:
    """One persistent tape and one Jacobian over all trainable variables (the probe's own machinery, NT-340),
    then the per-term, per-group norms and shares."""
    import tensorflow as tf
    from neural_trade.core.horizons import predictive_outputs_type
    from neural_trade.training.reset import reset_stateful_rngs
    d = census.base["data"]
    groups = model._probe_groups_of()
    reset_stateful_rngs(census.base["model"], 20251202)
    with tf.GradientTape(persistent=True) as tape:
        pred = model(d["x"], training=False)
        heads = predictive_outputs_type(model.n_horizons)(*pred)
        c = model.custom_loss(d["x"], d["y"], pred[:3 * model.n_horizons], d["last_close"], d["ext"],
                              vacuum_overflow=heads.vacuum_overflow)
        terms = model._probe_term_values(c)
        values = {k: float(terms[k]) for k in terms}
        names = [k for k in terms if values[k] != 0.0]   # a term of value 0 has no weight (or is a hinge that is off)
        stacked = tf.stack([tf.cast(c.total, tf.float32)] + [tf.cast(terms[k], tf.float32) for k in names])
    all_vars = list(model.trainable_variables)
    jac = tape.jacobian(stacked, all_vars, experimental_use_pfor=False)
    n_t = len(names) + 1     # the total first
    parts = [tf.reshape(j if j is not None else tf.zeros([n_t] + v.shape.as_list()), [n_t, -1])
             for j, v in zip(jac, all_vars)]
    del tape
    ids = {g: {id(v) for v in vs} for g, vs in groups.items()}
    out: Dict[str, Any] = {"groups": {g: len(vs) for g, vs in groups.items()},
                           "values": values, "terms": {}, "families": {}}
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
    for term, (family, marker) in REQUIRED_FAMILIES.items():
        idx = [i for i, v in enumerate(all_vars) if marker in v.name + "/"]
        if idx and term in names:
            row = names.index(term) + 1
            per_var = {all_vars[i].name: float(tf.norm(parts[i][row])) for i in idx}
            out["families"][family] = {"term": term, "n_vars": len(idx), "min_norm": min(per_var.values()),
                                       "norms": per_var}
    return out


def _indicator_outputs(census) -> Optional[Dict[str, Any]]:
    """The learnable-indicator layer's output on the census batch: the standard deviation of every channel over the
    batch and the window. A channel that is constant is an indicator that carries nothing (the original's forward
    x20 on the indicator logits saturated the alphas and made indicators constant). None for a model without the
    layer."""
    import numpy as np
    import tensorflow as tf
    base = census.base["model"]
    try:
        layer = base.get_layer(INDICATOR_LAYER)
    except ValueError:
        return None
    sub = tf.keras.Model(base.inputs, layer.output)
    out = np.asarray(sub(census.base["data"]["x"], training=False))
    sd = out.reshape(-1, out.shape[-1]).std(axis=0)
    return {"channels": int(sd.size), "constant_channels": int((sd < CONSTANT_STD).sum()), "min_std": float(sd.min()),
            "median_std": float(np.median(sd))}


def _overfit(census, model, steps: int) -> Dict[str, Any]:
    """``steps`` ``train_step``s of the model's own optimizers on the census batch; the loss before each step, then
    every component once more (``training=False``)."""
    from neural_trade.training.reset import reset_stateful_rngs
    d = census.base["data"]
    batch = (d["x"], d["y"], d["last_close"], d["ext"])
    reset_stateful_rngs(census.base["model"], 20251202)
    history: List[float] = []
    for _ in range(int(steps)):
        logs = model.train_step(batch)
        history.append(float(logs["loss"]))
    from neural_trade.core.horizons import predictive_outputs_type
    pred = model(d["x"], training=False)
    heads = predictive_outputs_type(model.n_horizons)(*pred)
    comps = model.custom_loss(d["x"], d["y"], pred[:3 * model.n_horizons], d["last_close"], d["ext"],
                              vacuum_overflow=heads.vacuum_overflow)
    return {"steps": int(steps), "loss": history, "after": _floats(comps)}


def reduction(history: List[float], steps: int, tail: int = 3) -> float:
    """``1 - mean(last tail losses of the first steps) / first loss``; NaN when the history is shorter or non-finite."""
    h = history[:steps]
    if len(h) < max(steps, 2) or not all(math.isfinite(x) for x in h) or h[0] == 0:
        return float("nan")
    return 1.0 - (sum(h[-tail:]) / len(h[-tail:])) / h[0]


PARTS = ("terms", "units", "gradient", "overfit")


def measure(cfg: Config, *, steps: int = DEFAULT_STEPS, parts=PARTS) -> Dict[str, Any]:
    """The four measurements of the module docstring for ``cfg`` (``parts`` selects which: the preflight runs
    "terms, units, gradient" and "overfit" in two subprocesses side by side). Plain numbers, no judgement.

    Runs in whichever process calls it (the preflight calls it in a CPU subprocess); the caller must have loaded the
    registries (``registries.load_all``) so that plugin models, losses and optimizers resolve."""
    from neural_trade.training.preflight import _Census
    t0 = time.perf_counter()
    timings: Dict[str, float] = {}
    census = _Census(cfg, step=False)
    model, _pair = census._custom(census.cfg, census.base["model"])
    timings["build"] = round(time.perf_counter() - t0, 2)
    out: Dict[str, Any] = {"seed": 20251202, "batch": census.batch, "horizons": model.n_horizons,
                           "objective": str(getattr(cfg, "LOSS_NAME", "custom_loss")), "parts": list(parts)}
    if "terms" in parts:
        comps_t, heads = _loss_and_heads(census, model)
        comps = _floats(comps_t)
        out["components"] = comps
        out["terms"] = _terms_check(census.cfg, census, model, comps, heads)
    if "units" in parts:
        t1 = time.perf_counter()
        scaled = _Census(cfg, step=False, price_mult=UNITS_MULT)
        smodel, _ = scaled._custom(scaled.cfg, scaled.base["model"])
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
    """Findings (violations) of ``meas`` against the thresholds ``thr``. Every message names the term, the group
    or the path, the value and the bound."""
    from neural_trade.losses.expected_init import tolerance
    findings: List[Any] = []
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
    g, gt = meas.get("gradient"), thr.get("gradient", {})
    if g is not None:
        floors, shares = gt.get("floor", {}) or {}, gt.get("share", {}) or {}
        for term, by_group in g["terms"].items():
            if not _active_probe(meas, term):
                continue
            for grp, rec in by_group.items():
                if declared_zero(cfg, term, grp):
                    continue
                fl = (floors.get(term) or {}).get(grp)
                if fl is not None and term not in GRADIENT_OPTIONAL and rec["norm"] < float(fl):
                    findings.append(_finding(
                        "gradient_floor", term, f"the gradient of loss term '{term}' to the {grp} group is "
                        f"{rec['norm']:.3g}, below the floor {float(fl):.3g}: the term does not reach its parameters "
                        f"(computed from targets alone, behind a stop_gradient, or saturated)",
                        detail={"group": grp, "norm": rec["norm"], "floor": float(fl)}))
                bnd = (shares.get(term) or {}).get(grp)
                if bnd and not (float(bnd[0]) <= rec["share"] <= float(bnd[1])):
                    findings.append(_finding(
                        "gradient_share", term, f"the share of loss term '{term}' in the {grp} group's gradient is "
                        f"{rec['share']:.4f}, outside the declared bounds [{float(bnd[0]):.4g}, {float(bnd[1]):.4g}]",
                        detail={"group": grp, "share": rec["share"], "bounds": list(bnd)}))
        for grp, bnd in (gt.get("group_share", {}) or {}).items():
            share = (g.get("group_share") or {}).get(grp)
            if share is not None and not (float(bnd[0]) <= share <= float(bnd[1])):
                findings.append(_finding(
                    "gradient_group", grp, f"the {grp} group carries {share:.4f} of the whole loss's gradient norm, "
                    f"outside the declared bounds [{float(bnd[0]):.4g}, {float(bnd[1]):.4g}]: a group that learns "
                    f"nothing, or all of it (a forward multiplier that saturates the indicators, a detached trunk)",
                    detail={"group": grp, "share": share, "bounds": list(bnd)}))
        io, iot = g.get("indicator_output"), gt.get("indicator_output") or {}
        if io and iot:
            if io["constant_channels"] > int(iot.get("max_constant_channels", 0)) or                     io["min_std"] < float(iot.get("min_std_floor", 0.0)):
                findings.append(_finding(
                    "indicator_output", "learnable_indicators", f"{io['constant_channels']} of {io['channels']} "
                    f"indicator channels are constant on the census batch (smallest std {io['min_std']:.3g}, floor "
                    f"{float(iot.get('min_std_floor', 0.0)):.3g}, at most {int(iot.get('max_constant_channels', 0))} "
                    f"constant allowed): the indicators carry no information (a forward multiplier on the logits "
                    f"saturates the alphas)", detail=dict(io)))
        fam_floor = gt.get("family_floor", {}) or {}
        for fam, rec in g.get("families", {}).items():
            fl = fam_floor.get(fam)
            if fl is not None and rec["min_norm"] < float(fl):
                worst = min(rec["norms"], key=rec["norms"].get)
                findings.append(_finding(
                    "gradient_family", fam, f"loss term '{rec['term']}' gives variable {worst} a gradient of "
                    f"{rec['norms'][worst]:.3g}, below the floor {float(fl):.3g}: the {fam} path does not learn "
                    f"(a stop_gradient on it, or it is detached)", detail={"term": rec["term"], "variable": worst}))
    of, ot = meas.get("overfit"), thr.get("overfit", {})
    if of is not None and ot:
        k = int(steps or ot.get("steps", of["steps"]))
        red = reduction(of["loss"], k)
        of["reduction"] = red
        need = float(ot.get("min_reduction", 0.0))
        if not (red >= need):
            findings.append(_finding(
                "overfit", "(train_step)", f"{k} optimizer steps on one fixed batch lowered its training loss by "
                f"{red:.4f} (from {of['loss'][0]:.4g} to {of['loss'][min(k, len(of['loss'])) - 1]:.4g}); at least "
                f"{need:g} is required: the real setup cannot even fit one batch (learning rate, clip, a frozen or "
                f"detached path)", detail={"reduction": red, "steps": k}))
    return findings


def _active_probe(meas: Mapping[str, Any], term: str) -> bool:
    """A probe term is active when its value at initialisation is non-zero or its weight is (the value of a hinge
    that is off is 0 and so is its weight)."""
    values = (meas.get("gradient") or {}).get("values", {})
    return abs(values.get(term, 0.0)) > 0.0
