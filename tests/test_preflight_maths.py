"""NT-326 (D-074, training contract part 2): the mathematics at initialisation.

Criteria 1-6: the expectation of every loss term, the units, the gradient census, the one-batch overfit, each
check against its injected defect, and the pre-registered thresholds files (v1-v3 frozen; v4 the one judged, repair
round 2: measurement spec 3, 128 census windows, the weights the first training step uses, an upper share bound on
every term and a lower one on every term but the hinges). The share bounds are advisory (NT-326's fallback after
qa-deep's round 2, until the owner decides their design): a share outside its bounds is a warning, recorded and never
a block; every other check blocks. The measurements run in-process here on a small close-only configuration (a few
seconds each); the real preflight runs them in CPU subprocesses (``test_the_maths_run_inside_the_census_subprocesses``).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neural_trade.losses import expected_init as ei
from neural_trade.training import preflight as pf
from neural_trade.training import preflight_maths as pm

#: D-064: a thresholds file is frozen once committed. v1 (spec 1), v2 (spec 2, never wired) and v3 (spec 2) are no
#: longer judged; v4 (spec 3) is the one the preflight reads. A change is a new file (v5) named in the item that needs it.
THRESHOLDS_V1_SHA256 = "e49412bb5feac8fe0cec4ae55bb0a2547661e6e9b662f517862e0cdef93ef27c"
THRESHOLDS_V2_SHA256 = "5fa8a1962f63107d92ac80bf1c6d0bf93a55b358861f6e5ae37355ebecd3a617"
THRESHOLDS_V3_SHA256 = "3c0677ca2208dcaef072177bbdd3189fe3a9d9c5a7fc7d0d11c046317245e6c2"
THRESHOLDS_SHA256 = "4007f5746c82aee8695b396082bde7a763084274e954832caeb008e9b491f233"
FOUR = [10, 15, 20, 30]


def _tiny_close_only():
    """The ``tiny_close_only_config`` fixture of ``tests/conftest.py``, built here so that a module-scoped
    measurement can share it (a fixture of function scope cannot feed one of module scope)."""
    from neural_trade.core.config import Config
    from neural_trade.registries import load_all
    from tests.pre_d073 import PRE_D073
    cfg = Config()
    cfg.EPOCHS, cfg.BATCH_SIZE, cfg.MAX_SEQUENCE_COUNT, cfg.PATIENCE, cfg.EARLY = 1, 16, 600, 1, 1
    cfg.INPUT_SERIES = ["close"]
    for key, value in PRE_D073.items():
        setattr(cfg, key, value)
    cfg.INDICATOR_FAMILIES = {}
    cfg.MA_SPANS = [5]
    cfg.MACD_SETTINGS = [{"fast": 12, "slow": 26, "signal": 9}]
    cfg.RSI_PERIODS = [14]
    cfg.BB_PERIODS = [20]
    cfg.validate()
    load_all(cfg, strict=False)
    return cfg


@pytest.fixture(scope="module")
def thr():
    t = pm.load_thresholds()
    assert t is not None, f"{pm.THRESHOLDS_PATH.name} is missing"
    return t


@pytest.fixture
def maths_cfg(tiny_close_only_config):
    from neural_trade.registries import load_all
    cfg = tiny_close_only_config
    load_all(cfg, strict=False)
    return cfg


@pytest.fixture(scope="module")
def healthy():
    """All four measurements of the healthy tiny configuration, once per module; tests judge a deep copy."""
    pytest.importorskip("tensorflow")
    cfg = _tiny_close_only()
    return cfg, pm.measure(cfg, steps=10)


def _judged(healthy, thr):
    cfg, meas = healthy
    meas = copy.deepcopy(meas)
    return meas, pm.judge(meas, thr, cfg)


def _kinds(findings):
    return sorted({f.kind for f in findings})


def _terms_named(findings, kind):
    return sorted({f.field for f in findings if f.kind == kind})


def _violations(findings):
    return [f for f in findings if f.level == "violation"]


def _patch_objective(monkeypatch, wrapped):
    """Make every new CustomTrainModel use ``wrapped`` as its objective (it is bound at construction, from the
    registry)."""
    from neural_trade.losses import functions as F
    from neural_trade.registries.losses import Losses
    monkeypatch.setattr(F, "custom_loss", wrapped)
    monkeypatch.setattr(Losses, "get_objective", staticmethod(lambda name: wrapped))


# ------------------------------------------------------------------------------------------ 6. the thresholds files
def test_the_earlier_thresholds_files_are_unchanged():
    for path, sha in ((pm.THRESHOLDS_V1_PATH, THRESHOLDS_V1_SHA256), (pm.THRESHOLDS_V2_PATH, THRESHOLDS_V2_SHA256),
                      (pm.THRESHOLDS_V3_PATH, THRESHOLDS_V3_SHA256)):
        raw = path.read_bytes().replace(b"\r\n", b"\n")     # git stores LF (*.yaml text eol=lf)
        assert hashlib.sha256(raw).hexdigest() == sha, path.name


def test_the_thresholds_file_is_v4_frozen_and_complete(thr):
    assert pm.THRESHOLDS_PATH.name == "preflight_thresholds_v4.yaml"
    raw = pm.THRESHOLDS_PATH.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == THRESHOLDS_SHA256 == thr["sha256"]
    assert thr["version"] == 4 and thr["spec"] == pm.thresholds_spec(thr) == pm.SPEC == 3
    assert [s["sha256"] for s in thr["supersedes"]] == [THRESHOLDS_V1_SHA256, THRESHOLDS_V2_SHA256,
                                                         THRESHOLDS_V3_SHA256]
    assert {"rules", "calibration", "loss_at_init", "units", "gradient", "overfit"} <= set(thr)
    cal = thr["calibration"]
    assert cal["n_configurations"] >= 30 and cal["draws_per_configuration"] >= 5 and cal["batch"] == pm.MATHS_BATCH
    assert cal["weights"].startswith("calibrated")
    assert thr["overfit"]["steps"] >= 5 and 0 < thr["overfit"]["min_reduction"] < 1
    g = thr["gradient"]
    # what decides a block lives in the file (QA of NT-326: GRADIENT_OPTIONAL, declared_zero, CONSTANT_STD in code)
    assert g["exempt_when_zero"]["part"] == {"coherence": "coherence_magnitude", "vac_overflow": "vacuum_overflow_max"}
    assert {"default", "casimir", "coherence", "vac_overflow"} <= set(g["exempt_when_zero"]["reason"])
    assert g["declared_zero"] and all({"terms", "groups", "reason"} <= set(rule) for rule in g["declared_zero"])
    assert g["indicator_output"]["constant_std"] == 1e-6
    assert {f: v["term"] for f, v in g["families"].items()} == {"skip": "dir", "context": "nll"}
    assert "share_exempt" not in g
    for term in ("point", "nll", "crps", "t_perp", "hd", "dir", "casimir", "coherence", "vac_overflow", "vol"):
        assert term in g["floor"] and term in g["share"], term      # vol trains at 0.1 after the calibration pass
    # QA of round 1: every term has an upper share bound; only the hinges lack a lower one
    assert {"casimir", "vac_overflow", "ife", "vac"} <= set(g["hinges"])
    for term, by_group in g["share"].items():
        for grp, (lo, hi) in by_group.items():
            assert 0 < hi <= 1, (term, grp)
            assert (lo == 0) == (term in g["hinges"]), (term, grp, lo)
    assert g["share"]["casimir"]["trunk"][1] < 0.5 and g["share"]["vac_overflow"]["trunk"][1] < 0.5
    assert {"lower", "upper"} == set(g["share_margins"])
    # one lower margin for every term; the upper margin per term (one heterogeneous term must not loosen the others)
    assert g["share_margins"]["lower"] > 1 and set(g["share_margins"]["upper"]) == set(g["share"])
    assert {"horizons", "weights", "batch", "gradient_share", "hinges"} <= set(thr["rules"])
    assert set(g["floor"]["casimir"]) == {"trunk", "head", "indicator"}
    assert set(g["floor"]["vac_overflow"]) == {"trunk", "indicator"}       # head: declared zero


def test_no_exemption_or_threshold_is_decided_in_code():
    for name in ("GRADIENT_OPTIONAL", "CONSTANT_STD", "REQUIRED_FAMILIES"):
        assert not hasattr(pm, name), name
    assert pm.declared_zero(SimpleNamespace(DIRECTION_DEEP_ZERO_INIT=True), "dir", "trunk", None) is None


# ------------------------------------------------------------------------------------------ 1. loss at init
def test_the_direction_expectation_at_a_zero_logit_is_ln_2():
    """The worked example of the table: BCE at q = 0.5 is ln 2, whatever the labels."""
    n_h, b = 3, 40
    rng = np.random.RandomState(0)
    y = rng.randn(b, n_h)
    model = SimpleNamespace(**{k: 1.0 for k in (
        "lambda_short", "lambda_point", "lambda_long", "lambda_trend_outer", "lambda_dir_outer", "lambda_dir",
        "lambda_dir_align_outer", "lambda_coherence_outer", "lambda_nll_outer", "lambda_var", "lambda_crps",
        "lambda_soft_ece", "lambda_vol", "lambda_t_perp", "lambda_casimir", "lambda_hd", "lambda_ife",
        "lambda_vac_overflow", "lambda_extended_trend")})
    cfg = SimpleNamespace(DIR_DEADBAND_BPS=5.0, VAR_FLOOR=1e-4, NLL_KIND="gaussian", LAMBDA_VAC=0.0, RHO_MAX=0.95,
                          COHERENCE_MAGNITUDE_ONLY=False, LAMBDA_INTER=1.0)
    heads = []
    for _ in range(n_h):
        heads += [np.zeros(b), np.full(b, 0.5), np.ones(b)]
    exp = ei.expected_terms(
        model=model, cfg=cfg, x_window=rng.randn(b, 60), y_scaled=y, y_raw=y * 100.0 + 1.0,
        last_close=np.full(b, 40000.0), extended=np.zeros((b, 3)), heads=heads, overflow=np.zeros(b), reg_loss=0.0,
        pred_scale=100.0, pred_mean=1.0)
    for h in ("h0", "h1", "h2"):
        assert exp[f"dir_{h}"].value == pytest.approx(math.log(2.0), abs=1e-6)
    # a unit-variance head at a zero price head: NLL = 0.5 ln(2 pi) + 0.5 mean(y^2)
    assert exp["nll_h0"].value == pytest.approx(0.5 * math.log(2 * math.pi) + 0.5 * np.mean(y[:, 0] ** 2), rel=1e-6)
    assert all(e.derivation for e in exp.values() if e.kind == "formula")


def test_the_point_derivation_states_the_right_constants():
    """E[log cosh(Z - p)] for Z ~ N(0, 1): 0.375 + 0.303 p^2 near 0 (QA of NT-326: the old 0.37 (1 + p^2) gave 0.74 at
    p = 1 against the exact 0.663), |p| - ln 2 far out."""
    z, w = np.polynomial.hermite_e.hermegauss(120)
    w = w / w.sum()

    def exact(p):
        return float(np.sum(w * (np.logaddexp(z - p, p - z) - math.log(2.0))))

    assert "0.375 + 0.303 p^2" in ei.DERIVATIONS["point_{h}"] and "|p| - ln 2" in ei.DERIVATIONS["point_{h}"]
    for p in (0.0, 0.5, 1.0):
        assert 0.375 + 0.303 * p * p == pytest.approx(exact(p), rel=0.025)
    assert abs(4.0) - math.log(2.0) == pytest.approx(exact(4.0), abs=0.01)


def test_every_active_loss_term_is_at_its_expectation_and_the_table_names_each(healthy, thr):
    meas, findings = _judged(healthy, thr)
    assert [f for f in findings if f.kind == "loss_at_init"] == [], [f.message for f in findings]
    rows = meas["terms"]
    active = {n: r for n, r in rows.items() if r["active"] and r["kind"] == "formula"}
    assert {"point_h0", "dir_h1", "nll_h2", "crps_h1", "t_perp_total", "casimir_val", "hd_val", "ife_val",
            "coherence_penalty_val", "total"} <= set(active)
    for name, r in active.items():
        assert r["derivation"], name
        assert r["check"]["ok"], (name, r["check"])


def test_a_term_that_never_enters_the_total_is_found(maths_cfg, thr, monkeypatch):
    """The original's trend term never entered the total: here the total drops a weighted term."""
    from neural_trade.losses import functions as F
    real = F.custom_loss

    def drop_nll(model, *a, **k):
        c = real(model, *a, **k)
        nll = sum(getattr(c, f"nll_{h}") for h in model.horizon_keys)
        return c._replace(total=c.total - model.lambda_nll_outer * model.lambda_var * nll)

    _patch_objective(monkeypatch, drop_nll)
    meas = pm.measure(maths_cfg, parts=("terms",))
    assert "total" in _terms_named(pm.judge(meas, thr, maths_cfg), "loss_at_init")


# ------------------------------------------------------------------------------------------ 5. defects: terms
def test_a_term_computed_from_targets_only_fails_its_value_and_its_gradient(maths_cfg, thr, monkeypatch):
    import tensorflow as tf
    from neural_trade.losses import functions as F

    def targets_only(model, y_true_h, price_h, var_h):  # no price head, no variance head
        return tf.square(tf.math.log(tf.reduce_mean(tf.square(tf.cast(y_true_h, tf.float32))) + 1e-8))

    monkeypatch.setattr(F, "t_perp_calibration_loss", targets_only)
    meas = pm.measure(maths_cfg, steps=0, parts=("terms", "gradient"))
    findings = pm.judge(meas, thr, maths_cfg)
    assert "t_perp_total" in _terms_named(findings, "loss_at_init")
    assert "t_perp" in _terms_named(findings, "gradient_floor")
    message = next(f.message for f in findings if f.kind == "gradient_floor" and f.field == "t_perp")
    assert "t_perp" in message and "floor" in message


def test_a_term_in_price_units_fails_the_units_check_and_its_value(maths_cfg, thr, monkeypatch):
    import tensorflow as tf
    from neural_trade.losses import functions as F
    real = F.point_huber

    def in_dollars(model, y_true_scaled, y_pred_scaled, *a, **k):
        scale = tf.cast(model.pred_scale, tf.float32)    # the loss on the move in quote currency
        return real(model, y_true_scaled * scale, y_pred_scaled * scale)

    monkeypatch.setattr(F, "point_huber", in_dollars)
    meas = pm.measure(maths_cfg, steps=0, parts=("terms", "units"))
    findings = pm.judge(meas, thr, maths_cfg)
    assert {"point_h0", "point_h1", "point_h2"} <= set(_terms_named(findings, "units"))
    assert {"point_h0", "point_h1", "point_h2"} <= set(_terms_named(findings, "loss_at_init"))
    text = next(f.message for f in findings if f.kind == "units" and f.field == "point_h1")
    assert "price" in text and "dimensionless" in text


def test_every_component_is_dimensionless_on_a_healthy_config(healthy, thr):
    meas, findings = _judged(healthy, thr)
    assert _violations(findings) == [], [f.message for f in _violations(findings)]
    for name, base in meas["components"].items():
        assert meas["units"]["components"][name] == pytest.approx(base, rel=1e-3, abs=1e-5), name


# ------------------------------------------------------------------------------------------ 3. gradient census
def test_the_gradient_census_reads_train_steps_forward(healthy):
    """One forward everywhere (QA P3): the gradient census's term values are the terms check's components, both from
    ``train_step``'s forward with the census draw; vac_overflow is live there (its overflow is not 0 on every
    window), while the ``training=False`` forward leaves it a constant."""
    _cfg, meas = healthy
    g, comps = meas["gradient"], meas["components"]
    assert g["forward"] == meas["forward"] == "training" and meas["spec"] == pm.SPEC
    for term, comp in (("casimir", "casimir_val"), ("t_perp", "t_perp_total"), ("hd", "hd_val"),
                       ("vac_overflow", "vac_overflow_val")):
        assert g["values"][term] == comps[comp], term
    assert g["parts"]["vacuum_overflow_max"] > 0.0
    assert g["terms"]["vac_overflow"]["trunk"]["norm"] > 0.0 and g["terms"]["vac_overflow"]["head"]["norm"] == 0.0


def test_every_active_term_is_checked_in_its_groups_and_every_exemption_is_recorded(healthy, thr):
    meas, findings = _judged(healthy, thr)
    assert _violations(findings) == []
    checks = meas["gradient"]["checks"]
    rules = thr["gradient"]["declared_zero"]
    hinges = thr["gradient"]["hinges"]
    # vol is checked: the calibration pass lifts its configured 0 to CALIB_LAMBDA_MIN, and that is what trains
    assert meas["weights"]["configured"]["lambda_vol"] == 0.0 < meas["weights"]["trained"]["lambda_vol"]
    for term in ("point", "nll", "crps", "t_perp", "hd", "dir", "casimir", "coherence", "vac_overflow", "vol"):
        assert checks[term]["status"] == "active", term
        for grp, st in checks[term]["groups"].items():
            if pm.declared_zero(healthy[0], term, grp, rules):
                assert st["status"] == "declared_zero" and st["reason"]
                continue
            assert st["status"] == "checked" and st["norm"] > st["floor"] > 0, (term, grp, st)
            lo, hi = st["bounds"]                   # QA of round 1: every checked term has an upper bound
            assert lo <= st["share"] <= hi and 0 < hi <= 1, (term, grp, st)
            if term in hinges:                      # a hinge: no lower bound (its share can start near 0)
                assert lo == 0 and st["hinge"] == hinges[term], (term, grp, st)
            else:
                assert lo > 0 and "hinge" not in st, (term, grp, st)
    assert checks["vac_overflow"]["groups"]["head"]["status"] == "declared_zero"
    # the terms of value 0 here are recorded as exempt, each with the file's reason
    for term in ("ife", "vac", "soft_ece"):
        assert checks[term]["status"] == "exempt" and checks[term]["part_value"] == 0.0
        assert checks[term]["reason"] == thr["gradient"]["exempt_when_zero"]["reason"].get(
            term, thr["gradient"]["exempt_when_zero"]["reason"]["default"])
    assert set(meas["gradient"]["families"]) <= {"skip", "context"} and "skip" in meas["gradient"]["families"]


def test_an_exemption_needs_its_differentiable_part_to_be_exactly_zero(thr):
    """Unit test on a synthetic census: coherence with a zero magnitude hinge and vac_overflow with a zero overflow
    are exempt although their values are not 0; with the hinge on, they are checked, and a dead gradient fails."""
    rules = thr["gradient"]["exempt_when_zero"]
    g = {"values": {"coherence": 0.4, "vac_overflow": 0.1, "casimir": 0.0, "t_perp": 0.2},
         "parts": {"coherence_magnitude": 0.0, "vacuum_overflow_max": 0.0}, "terms": {}}
    assert pm.exemption(g, "coherence", rules)["reason"] == rules["reason"]["coherence"]
    assert pm.exemption(g, "vac_overflow", rules)["reason"] == rules["reason"]["vac_overflow"]
    assert pm.exemption(g, "casimir", rules)["reason"] == rules["reason"]["casimir"]
    assert pm.exemption(g, "t_perp", rules) is None
    g["parts"] = {"coherence_magnitude": 1e-9, "vacuum_overflow_max": 1e-9}
    assert pm.exemption(g, "coherence", rules) is None and pm.exemption(g, "vac_overflow", rules) is None
    # a hinge that is on, with a dead gradient, fails its floor in every group
    floor = thr["gradient"]["floor"]["coherence"]
    g["terms"] = {"coherence": {grp: {"norm": 0.0, "share": 0.0} for grp in floor}}
    meas = {"spec": pm.SPEC, "gradient": g}
    dead = pm.judge(meas, thr, None)
    assert {(f.kind, f.field) for f in dead} >= {("gradient_floor", "coherence")}
    assert {f.detail["group"] for f in dead if f.kind == "gradient_floor"} == set(floor)
    # an exempt term whose gradient is live is reported as a stale exemption (a note: the rule no longer holds)
    g2 = {"values": {"casimir": 0.0}, "parts": {}, "terms": {"casimir": {"trunk": {"norm": 0.5, "share": 0.1}}}}
    notes = pm.judge({"spec": pm.SPEC, "gradient": g2}, thr, None)
    assert [(f.kind, f.level) for f in notes] == [("gradient_exemption", "note")]


def test_the_declared_zero_rules_follow_the_configuration(thr):
    rules = thr["gradient"]["declared_zero"]

    def cfg(**kw):
        base = dict(DIRECTION_DEEP_ZERO_INIT=False, REG_MOMENTUM_L2=0.0, INDICATOR_L2=0.0,
                    FREEZE_INDICATOR_PERIODS=False, DIRECTION_SKIP=True, DIRECTION_SKIP_L2=0.01)
        return SimpleNamespace(**{**base, **kw})

    assert pm.declared_zero(cfg(DIRECTION_DEEP_ZERO_INIT=True), "dir", "trunk", rules)
    assert pm.declared_zero(cfg(DIRECTION_DEEP_ZERO_INIT=True), "dir", "head", rules) is None
    assert pm.declared_zero(cfg(), "dir", "trunk", rules) is None
    assert pm.declared_zero(cfg(), "vac_overflow", "head", rules)                       # always
    assert pm.declared_zero(cfg(), "vac_overflow", "trunk", rules) is None
    assert pm.declared_zero(cfg(), "inter_reg", "indicator", rules)
    assert pm.declared_zero(cfg(INDICATOR_L2=0.01), "inter_reg", "indicator", rules) is None
    assert pm.declared_zero(cfg(INDICATOR_L2=0.01, FREEZE_INDICATOR_PERIODS=True), "inter_reg", "indicator", rules)
    assert pm.declared_zero(cfg(), "inter_reg", "head", rules) is None
    assert pm.declared_zero(cfg(DIRECTION_SKIP_L2=0.0), "inter_reg", "head", rules)
    assert pm.declared_zero(cfg(REG_MOMENTUM_L2=0.001), "inter_reg", "trunk", rules) is None
    # a bool is matched only by a bool: DIRECTION_SKIP_L2 [0, 0.0] is not "False"
    assert not pm._condition_holds(SimpleNamespace(X=False), {"X": [0, 0.0]})
    assert pm._condition_holds(SimpleNamespace(X=0.0), {"X": [0, 0.0]})


def test_a_dead_casimir_fails_its_floor(maths_cfg, thr, monkeypatch):
    """qa-deep's mutation: stop_gradient on the whole Casimir term. Its value at initialisation is not 0 on the census
    batch, so it is checked, and its gradient is 0 in every group (v1 exempted it by name: 0 violations)."""
    import tensorflow as tf
    from neural_trade.losses import functions as F
    real = F.casimir_interference_loss
    monkeypatch.setattr(F, "casimir_interference_loss", lambda *a, **k: tf.stop_gradient(real(*a, **k)))
    meas = pm.measure(maths_cfg, steps=0, parts=("gradient",))
    assert meas["gradient"]["values"]["casimir"] > 0.0
    findings = pm.judge(meas, thr, maths_cfg)
    dead = [f for f in findings if f.kind == "gradient_floor" and f.field == "casimir"]
    assert {f.detail["group"] for f in dead} == {"trunk", "head", "indicator"}, [f.message for f in findings]
    assert "casimir" in dead[0].message and "floor" in dead[0].message


def test_a_dead_coherence_fails_its_floor(maths_cfg, thr, monkeypatch):
    """The coherence penalty detached (its value kept): its magnitude hinge is on, so it is checked and fails."""
    import tensorflow as tf
    from neural_trade.losses import functions as F
    real = F.custom_loss

    def detached(model, *a, **k):
        c = real(model, *a, **k)
        w = model.lambda_coherence_outer
        coh = tf.stop_gradient(c.coherence_penalty_val)
        return c._replace(coherence_penalty_val=coh, total=c.total - w * c.coherence_penalty_val + w * coh)

    _patch_objective(monkeypatch, detached)
    meas = pm.measure(maths_cfg, steps=0, parts=("gradient",))
    assert meas["gradient"]["parts"]["coherence_magnitude"] > 0.0
    dead = [f for f in pm.judge(meas, thr, maths_cfg) if f.kind == "gradient_floor" and f.field == "coherence"]
    assert {f.detail["group"] for f in dead} == {"trunk", "head", "indicator"}


def _gate_on(cfg, findings, monkeypatch, run_dir=None):
    """``preflight.gate`` under ``cfg``'s PREFLIGHT mode with a census that returns ``findings`` (Finding objects, as
    ``preflight_maths.judge`` gives them) and an effective-config check with nothing to report."""
    dicts = [f.to_dict() for f in findings]
    monkeypatch.setattr(pf, "run_census", lambda *a, **k: {"status": "done", "findings": dicts, "fields": {}})
    monkeypatch.setattr(pf, "check_effective", lambda *a, **k: {"findings": [], "checked_fields": 0,
                                                                  "live_fields": 0, "fields": {}})
    ctx = SimpleNamespace(run_dir=run_dir) if run_dir is not None else None
    return pf.gate(cfg, pf.requested_of(cfg), None, None, run_context=ctx)


@pytest.mark.parametrize("field,term", [("LAMBDA_CASIMIR", "casimir"), ("LAMBDA_VAC_OVERFLOW", "vac_overflow")])
def test_a_hinge_weighted_1000_times_is_recorded_above_its_upper_bound_as_a_warning_and_does_not_block(
        maths_cfg, thr, field, term, monkeypatch, tmp_path, caplog):
    """The lead's added defects of repair round 2: a hinge term over-weighted x1000 takes over its groups' gradient
    and lies above its upper share bound. The calibration pass leaves both weights as configured (Casimir's damping
    is 0; vac_overflow is never rescaled), so the x1000 is what trains. NT-326's fallback (qa-deep, round 2): the
    share bounds are advisory, so the finding is a warning, recorded with its value and bounds and logged, and the
    gate does not block under PREFLIGHT: block."""
    import logging
    cfg = maths_cfg.copy(**{field: 1000.0 * getattr(maths_cfg, field)})
    meas = pm.measure(cfg, steps=0, parts=("gradient",))
    assert meas["weights"]["trained"][f"lambda_{term}"] == pytest.approx(1000.0 * getattr(maths_cfg, field), rel=1e-6)
    findings = pm.judge(meas, thr, cfg)
    over = [f for f in findings if f.kind == "gradient_share" and f.field == term]
    assert over, [f.message for f in findings]
    assert all(f.detail["share"] > f.detail["bounds"][1] for f in over)
    assert {f.level for f in over} == {"warning"} and _violations(findings) == []
    assert "outside the declared bounds" in over[0].message and "advisory" in over[0].message
    assert cfg.PREFLIGHT == "block"
    log = logging.getLogger("neural_trade.training.preflight")   # the package logger does not propagate to root
    log.addHandler(caplog.handler)
    try:
        record = _gate_on(cfg, findings, monkeypatch, tmp_path)
    finally:
        log.removeHandler(caplog.handler)
    assert record["passed"] is True and record["warnings"] == len([f for f in findings if f.level == "warning"])
    saved = json.loads((tmp_path / "preflight.json").read_text(encoding="utf-8"))
    recorded = [f for f in saved["findings"] if f["kind"] == "gradient_share" and f["field"] == term]
    assert recorded and all(f["level"] == "warning" and f["detail"]["share"] > f["detail"]["bounds"][1]
                            for f in recorded)
    assert pf.status_fields(record)["preflight_warnings"] == record["warnings"] > 0
    assert "advisory" in caplog.text and term in caplog.text


def test_a_floor_defect_still_blocks_next_to_an_advisory_share_finding(maths_cfg, thr, monkeypatch, tmp_path):
    """The fallback makes only the share bounds advisory. A dead Casimir (stop_gradient on the whole term) still
    fails its floor and blocks, while T_perp weighted x100 (above its upper share bound) is only a warning: the
    error names the floor and counts the warning apart, and preflight.json records both with their levels."""
    import tensorflow as tf
    from neural_trade.losses import functions as F
    from neural_trade.training.preflight import PreflightError
    real = F.casimir_interference_loss
    monkeypatch.setattr(F, "casimir_interference_loss", lambda *a, **k: tf.stop_gradient(real(*a, **k)))
    cfg = maths_cfg.copy(LAMBDA_T_PERP=100.0 * maths_cfg.LAMBDA_T_PERP)
    meas = pm.measure(cfg, steps=0, parts=("gradient",))
    findings = pm.judge(meas, thr, cfg)
    floors = [f for f in findings if f.kind == "gradient_floor" and f.field == "casimir"]
    shares = [f for f in findings if f.kind == "gradient_share" and f.field == "t_perp"]
    assert floors and {f.level for f in floors} == {"violation"}, [f.message for f in findings]
    assert shares and {f.level for f in shares} == {"warning"}
    assert {f.kind for f in _violations(findings)} == {"gradient_floor"}
    with pytest.raises(PreflightError) as err:
        _gate_on(cfg, findings, monkeypatch, tmp_path)
    text = str(err.value)
    assert "casimir" in text and "floor" in text and "advisory finding(s) more" in text
    assert "'t_perp' in the" not in text            # the warning is not listed as a violation
    saved = json.loads((tmp_path / "preflight.json").read_text(encoding="utf-8"))
    assert saved["passed"] is False and saved["warnings"] == len(shares)
    assert {(f["kind"], f["level"]) for f in saved["findings"]} >= {("gradient_floor", "violation"),
                                                                    ("gradient_share", "warning")}


def test_a_group_share_outside_its_bounds_is_a_warning(thr):
    """The groups' shares of the whole gradient are share bounds too: outside them is a warning, not a block."""
    lo, hi = thr["gradient"]["group_share"]["head"]
    g = {"values": {}, "parts": {}, "terms": {}, "group_share": {"head": lo / 10.0, "trunk": 0.5, "indicator": 0.5}}
    findings = pm.judge({"spec": pm.SPEC, "gradient": g}, thr, None)
    group = [f for f in findings if f.kind == "gradient_group"]
    assert [(f.field, f.level) for f in group] == [("head", "warning")] and _violations(findings) == []
    assert group[0].detail == {"group": "head", "share": lo / 10.0, "bounds": [lo, hi]}


#: qa-deep's three fresh healthy draws of round 2 that v4's share bounds blocked (D:/Разобрать/nt/nt_qa/nt326_r2/,
#: fresh_judge.log): the measurement files as qa-deep stored them, its configuration and its census seed
QA_R2 = Path(__file__).resolve().parent / "fixtures" / "nt326_qa_r2"
QA_R2_DRAWS = [   # (qa-deep's measurement file, scenario, configuration, N, k, the (term, group) shares above bounds)
    ("micro_pnl_e1__db26_N3_k71.json", "micro_pnl_e1.yaml", "db26", 3, 71, {("inter_reg", "head")}),
    ("micro_pnl_e1__db26_N3_k72.json", "micro_pnl_e1.yaml", "db26", 3, 72, {("inter_reg", "head")}),
    ("funnel_attrib__hyg_noLET_N4_k72.json", "funnel_night_v1_attrib.yaml", "hyg_noLET", 4, 72,
     {("trend", "trunk"), ("trend", "indicator")}),
]


def _qa_r2_config(path, name, n):
    """qa-deep's configuration: the scenario's, with a fourth horizon at 1.5 x the last at N = 4 (its fresh_qa.py)."""
    from neural_trade.experiments.scenario import Scenario
    root = Path(__file__).resolve().parent.parent
    cfg = next(c.config for c in Scenario.from_yaml(root / "configs" / "scenarios" / path).configurations()
               if c.name == name)
    if n == 4:
        hz = list(cfg.HORIZON_STEPS) + [int(round(cfg.HORIZON_STEPS[-1] * 1.5))]
        cfg = cfg.copy(HORIZON_STEPS=hz, EXTENDED_TREND_PERIODS=hz)
    return cfg


@pytest.mark.parametrize("stored,path,name,n,k,pairs", QA_R2_DRAWS, ids=[d[0][:-5] for d in QA_R2_DRAWS])
def test_qa_deeps_false_blocks_of_round_2_now_pass_with_warnings(stored, path, name, n, k, pairs, thr, monkeypatch,
                                                                 tmp_path):
    """qa-deep's round 2 (78 fresh healthy draws, k >= 70): 3 were blocked by share bounds alone, the layer
    regulariser's share to the head (micro_pnl_e1 db26, k = 71 and 72) and the trend prior's (funnel_night_v1_attrib
    hyg_noLET at N = 4, k = 72) above their upper bounds. Judged again from qa-deep's own measurements: the shares
    are recorded as warnings with their values and bounds, nothing is a violation, and the gate passes."""
    from neural_trade.training.preflight import CENSUS_SEED
    meas = json.loads((QA_R2 / stored).read_text(encoding="utf-8"))
    assert meas["seed"] == CENSUS_SEED + 7919 * k and meas["horizons"] == n and meas["spec"] == pm.SPEC
    cfg = _qa_r2_config(path, name, n)
    findings = pm.judge(meas, thr, cfg)
    assert _violations(findings) == [], [f.message for f in _violations(findings)]
    shares = [f for f in findings if f.kind == "gradient_share"]
    assert {(f.field, f.detail["group"]) for f in shares} == pairs
    assert all(f.level == "warning" and f.detail["share"] > f.detail["bounds"][1] for f in shares)
    record = _gate_on(cfg, findings, monkeypatch, tmp_path)
    assert record["passed"] is True and record["warnings"] == len(shares)


@pytest.mark.slow
def test_one_of_qa_deeps_false_block_draws_measured_again_gives_its_record_and_a_warning(thr):
    """micro_pnl_e1 db26 under qa-deep's seed k = 71, measured again here: the same share (its stored measurement is
    this code's), above the layer regulariser's upper bound, now a warning and no violation."""
    from neural_trade.registries import load_all
    from neural_trade.training.preflight import CENSUS_SEED
    cfg = _qa_r2_config("micro_pnl_e1.yaml", "db26", 3)
    load_all(cfg, strict=False)
    meas = pm.measure(cfg, steps=0, parts=("gradient",), seed=CENSUS_SEED + 7919 * 71)
    stored = json.loads((QA_R2 / "micro_pnl_e1__db26_N3_k71.json").read_text(encoding="utf-8"))
    assert meas["gradient"]["terms"]["inter_reg"]["head"]["share"] == pytest.approx(
        stored["gradient"]["terms"]["inter_reg"]["head"]["share"], rel=1e-5)
    findings = pm.judge(meas, thr, cfg)
    assert _violations(findings) == []
    assert [(f.kind, f.field, f.detail["group"], f.level) for f in findings if f.kind == "gradient_share"] == [
        ("gradient_share", "inter_reg", "head", "warning")]


def test_vol_is_checked_at_the_weight_it_trains_with(maths_cfg, thr, monkeypatch):
    """A configured LAMBDA_VOL of 0 trains at CALIB_LAMBDA_MIN when the run calibrates (the default; D-058, NT-118).
    The census judges that weight, so vol's gradient is checked, and a detached vol fails its floor. A run that does
    not calibrate trains vol at 0, and there vol is exempt (its value is 0)."""
    import tensorflow as tf
    from neural_trade.losses import functions as F
    assert maths_cfg.LAMBDA_VOL == 0.0 and maths_cfg.CALIB_VOL_ZERO_TO_FLOOR
    cal = pm.measure(maths_cfg, steps=0, parts=("gradient",))
    unc = pm.measure(maths_cfg, steps=0, parts=("gradient",), calibrated=False)
    assert cal["weights"]["configured"]["lambda_vol"] == 0.0
    assert cal["weights"]["trained"]["lambda_vol"] == pytest.approx(maths_cfg.CALIB_LAMBDA_MIN)
    assert unc["weights"]["trained"]["lambda_vol"] == 0.0 and "calibration" not in unc["weights"]
    assert _violations(pm.judge(cal, thr, maths_cfg)) == [] and _violations(pm.judge(unc, thr, maths_cfg)) == []
    vol = cal["gradient"]["checks"]["vol"]
    assert vol["status"] == "active" and vol["groups"]
    assert all(st["status"] == "checked" and st["norm"] > st["floor"] for st in vol["groups"].values())
    assert unc["gradient"]["checks"]["vol"]["status"] == "exempt"
    real = F._finite_or_zero

    def detached(model, x, term, *a, **k):
        out = real(model, x, term, *a, **k)
        return tf.stop_gradient(out) if term == "vol_loss" else out

    monkeypatch.setattr(F, "_finite_or_zero", detached)
    dead = pm.measure(maths_cfg, steps=0, parts=("gradient",))
    assert dead["gradient"]["values"]["vol"] > 0.0
    floors = [f for f in pm.judge(dead, thr, maths_cfg) if f.kind == "gradient_floor" and f.field == "vol"]
    assert {f.detail["group"] for f in floors} == set(vol["groups"])


def test_four_horizons_pass_and_a_defect_at_four_horizons_still_fails(maths_cfg, thr, monkeypatch):
    """The regression of the first round: every 4-horizon configuration was blocked (t_perp's share outside bounds
    that one draw per 3-horizon configuration had set). A 4-horizon configuration passes every check; the same
    configuration with a dead Casimir or a targets-only T_perp still fails."""
    import tensorflow as tf
    from neural_trade.losses import functions as F
    cfg4 = maths_cfg.copy(HORIZON_STEPS=FOUR, EXTENDED_TREND_PERIODS=FOUR)
    meas = pm.measure(cfg4, steps=thr["overfit"]["steps"])
    assert meas["horizons"] == 4
    assert _violations(pm.judge(meas, thr, cfg4)) == []
    real = F.casimir_interference_loss
    monkeypatch.setattr(F, "casimir_interference_loss", lambda *a, **k: tf.stop_gradient(real(*a, **k)))
    monkeypatch.setattr(F, "t_perp_calibration_loss", lambda model, y, p, v: tf.square(
        tf.math.log(tf.reduce_mean(tf.square(tf.cast(y, tf.float32))) + 1e-8)))
    bad = pm.measure(cfg4, steps=0, parts=("terms", "gradient"))
    findings = pm.judge(bad, thr, cfg4)
    assert {"casimir", "t_perp"} <= set(_terms_named(findings, "gradient_floor"))
    assert "t_perp_total" in _terms_named(findings, "loss_at_init")


def test_a_forward_multiplier_of_20_on_the_indicator_logits_makes_indicators_constant_and_is_found(
        healthy, maths_cfg, thr, monkeypatch):
    from neural_trade.models.layers.learnable_indicators import LearnableIndicators
    from neural_trade.utils import math as mh

    meas, _ = _judged(healthy, thr)
    assert meas["gradient"]["indicator_output"]["constant_channels"] == 0
    monkeypatch.setattr(LearnableIndicators, "_alpha_from_logit", lambda self, logit: mh.alpha_from_logit(20.0 * logit))
    meas = pm.measure(maths_cfg, steps=0, parts=("terms", "gradient"))
    findings = pm.judge(meas, thr, maths_cfg)
    assert meas["gradient"]["indicator_output"]["constant_channels"] > 0
    out = [f for f in findings if f.kind == "indicator_output"]
    assert out and "indicator channels are constant" in out[0].message


def test_a_stop_gradient_on_the_direction_skip_fails_the_skip_family(maths_cfg, thr, monkeypatch):
    import tensorflow as tf
    from neural_trade.models import gru_attention as ga
    real = ga.layers

    class _Layers:
        def __getattr__(self, k):
            return getattr(real, k)

        def Dense(self, *a, name=None, **kw):  # noqa: N802 - mirrors keras.layers.Dense
            dense = real.Dense(*a, name=name, **kw)
            if name and name.endswith("_skip"):
                return lambda x: real.Lambda(tf.stop_gradient, name=f"{name}_stop")(dense(x))
            return dense

    monkeypatch.setattr(ga, "layers", _Layers())
    meas = pm.measure(maths_cfg, steps=0, parts=("terms", "gradient"))
    assert meas["gradient"]["families"]["skip"]["terms"]["dir"]["min_norm"] == 0.0
    findings = pm.judge(meas, thr, maths_cfg)
    fam = [f for f in findings if f.kind == "gradient_family"]
    assert fam and fam[0].field == "skip" and "direction_h" in fam[0].message and "dir" in fam[0].message


def test_a_thresholds_file_of_another_measurement_spec_is_not_judged(healthy, monkeypatch, tmp_path):
    v1, v3 = pm.load_thresholds(pm.THRESHOLDS_V1_PATH), pm.load_thresholds(pm.THRESHOLDS_V3_PATH)
    assert pm.thresholds_spec(v1) == 1 and pm.thresholds_spec(pm.load_thresholds(pm.THRESHOLDS_V2_PATH)) == 2
    assert pm.thresholds_spec(v3) == 2 and healthy[1]["spec"] == pm.SPEC == 3    # v3: 12 windows, configured weights
    for old in (v1, v3):
        findings = pm.judge(copy.deepcopy(healthy[1]), old, healthy[0])
        assert [(f.kind, f.level) for f in findings] == [("census_error", "violation")]
        spec = pm.thresholds_spec(old)
        assert f"measurement spec {spec}" in findings[0].message and "spec 3" in findings[0].message
    # the preflight itself: a mismatched file blocks (a violation) without running the maths subprocesses
    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path))
    monkeypatch.setattr(pm, "load_thresholds", lambda *a, **k: v1)
    started = []

    class _Ok:
        returncode = 0

        def __init__(self, cmd, **kw):
            started.append(cmd[3])
            out = cmd[5]
            from pathlib import Path
            Path(out).write_text('{"fields": {}, "findings": [], "knobs": 0, "seconds": 0.0, "used_fields": []}',
                                 encoding="utf-8")

        def communicate(self, timeout=None):
            return "", ""

    monkeypatch.setattr(subprocess, "Popen", _Ok)
    res = pf.run_census(healthy[0], workers=1, use_cache=False)
    assert started == ["--census-json"]
    assert [(f["kind"], f["field"], f["level"]) for f in res["findings"]] == [("census_error", "(maths)", "violation")]


# ------------------------------------------------------------------------------------------ 4. one-batch overfit
def test_the_one_batch_overfit_lowers_the_loss_by_the_stated_fraction(healthy, thr):
    meas, findings = _judged(healthy, thr)
    k = thr["overfit"]["steps"]
    history = meas["overfit"]["loss"]
    assert len(history) == k + 1          # the loss after 0..K updates
    # on the first OVERFIT_BATCH of the census's windows (the other parts read all of them), with the trained weights
    assert meas["overfit"]["batch"] == pm.OVERFIT_BATCH < meas["batch"] == pm.maths_batch(healthy[0])
    assert meas["overfit"]["reduction"] == pm.reduction(history, k) >= thr["overfit"]["min_reduction"]
    assert [f for f in findings if f.kind == "overfit"] == []
    assert set(pm.HINGES) <= set(meas["overfit"]["after"])     # the hinge terms are read again after it


def test_the_overfit_history_is_each_steps_own_loss_under_one_noise_draw(maths_cfg):
    """``loss[k]`` is the loss after k updates. The second step logs the loss after one update, which a one-step run
    reads in its final forward: equal only if the metric is reset before each step (Keras's Mean would log the mean of
    the two steps) and every forward uses the same noise draw (the stochastic layers are reset)."""
    one = pm.measure(maths_cfg, steps=1, parts=("overfit",))["overfit"]["loss"]
    two = pm.measure(maths_cfg, steps=2, parts=("overfit",))["overfit"]["loss"]
    assert len(one) == 2 and len(two) == 3
    # a census of OVERFIT_BATCH windows: the overfit trains on all of them, and its loss before the first update is
    # the terms check's total (one forward, one noise draw, the same trained weights)
    small = pm.measure(maths_cfg, steps=1, parts=("terms", "overfit"), batch=pm.OVERFIT_BATCH)
    assert small["batch"] == small["overfit"]["batch"] == pm.OVERFIT_BATCH
    assert small["overfit"]["loss"][0] == pytest.approx(small["components"]["total"], rel=1e-6)
    assert two[0] == pytest.approx(one[0], rel=1e-6)
    assert two[1] == pytest.approx(one[1], rel=1e-6)
    assert abs(two[1] - (one[0] + one[1]) / 2) > 1e-3 * abs(one[0])     # not the running mean of the steps


def test_a_setup_that_cannot_fit_one_batch_fails_the_overfit(maths_cfg, thr):
    k = thr["overfit"]["steps"]
    cfg = maths_cfg.copy(LR=1e-12, INDICATOR_LR_MULT=1.0)
    meas = pm.measure(cfg, steps=k, parts=("overfit",))
    findings = pm.judge(meas, thr, cfg)
    assert _kinds(findings) == ["overfit"] and "fixed batch" in findings[0].message
    assert abs(meas["overfit"]["reduction"]) < 1e-3      # one noise draw: a frozen model's loss does not drift


def test_the_reduction_is_nan_for_a_short_or_non_finite_history():
    assert math.isnan(pm.reduction([1.0, 0.9], 5))
    assert math.isnan(pm.reduction([1.0, float("nan"), 0.5, 0.4], 3))
    assert pm.reduction([10.0, 8.0, 6.0, 5.0, 4.0, 3.0], 5) == pytest.approx(1 - np.mean([5.0, 4.0, 3.0]) / 10.0)
    assert pm.reduction([-2.0, -3.0, -4.0], 2) == pytest.approx((-2.0 - np.mean([-3.0, -4.0])) / 2.0)   # a fall is > 0


# ------------------------------------------------------------------------------------------ the preflight wiring
def test_a_hinge_that_is_zero_by_construction_is_tabulated_as_zero(healthy):
    _cfg, meas = healthy
    assert meas["terms"]["vac_val"]["expected"] == 0.0 and not meas["terms"]["vac_val"]["active"]   # LAMBDA_VAC = 0
    assert "hinge" in meas["terms"]["ife_val"]["derivation"] or "RHO_MAX" in meas["terms"]["ife_val"]["derivation"]


def test_a_failed_maths_check_blocks_the_gate_by_default(tiny_close_only_config, monkeypatch):
    from neural_trade.training.preflight import Finding, PreflightError
    cfg = tiny_close_only_config
    bad = Finding("gradient_floor", "t_perp", "the gradient of loss term 't_perp' to the trunk group is 0").to_dict()
    monkeypatch.setattr(pf, "run_census", lambda *a, **k: {"status": "done", "findings": [bad], "fields": {}})
    monkeypatch.setattr(pf, "check_effective", lambda *a, **k: {"findings": [], "checked_fields": 0,
                                                                  "live_fields": 0, "fields": {}})
    with pytest.raises(PreflightError, match="t_perp"):
        pf.gate(cfg, pf.requested_of(cfg), None, None)
    warn = cfg.copy(PREFLIGHT="warn")
    assert pf.gate(warn, pf.requested_of(warn), None, None)["passed"] is False


def test_the_gate_tells_the_census_whether_the_run_calibrates(tiny_close_only_config, monkeypatch, tmp_path):
    """The maths judge the weights the first training step uses, so the census must know whether the run calibrates:
    the gate passes ``calibrated`` to ``run_census``, which caches the two apart and gives the maths subprocesses
    ``--uncalibrated`` when the run does not calibrate."""
    cfg = tiny_close_only_config.copy(PREFLIGHT="warn")
    real_census, seen = pf.run_census, []

    def census(c, **kw):
        seen.append(kw.get("calibrated"))
        return {"status": "done", "findings": [], "fields": {}}

    monkeypatch.setattr(pf, "run_census", census)
    monkeypatch.setattr(pf, "check_effective", lambda *a, **k: {"findings": [], "checked_fields": 0,
                                                                  "live_fields": 0, "fields": {}})
    for calibrated in (True, False):
        pf.gate(cfg, pf.requested_of(cfg), None, None, calibrated=calibrated)
    assert seen == [True, False]
    # NT-338: the maths have their own cache entry, keyed apart for the two; the knob census applies no calibration
    # pass, so one knob census serves both
    assert pf.maths_key(cfg, calibrated=True) != pf.maths_key(cfg, calibrated=False)
    assert pf.census_key(cfg, calibrated=True) == pf.census_key(cfg, calibrated=False)
    monkeypatch.setattr(pf, "run_census", real_census)
    cmds = []

    class _Record:
        returncode = 1

        def __init__(self, cmd, **kw):
            cmds.append(list(cmd))

        def communicate(self, timeout=None):
            return "", "not run"

    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path))
    monkeypatch.setattr(subprocess, "Popen", _Record)
    for calibrated in (True, False):
        cmds.clear()
        pf.run_census(tiny_close_only_config, workers=1, use_cache=False, calibrated=calibrated)
        maths = [c for c in cmds if "--maths-json" in c]
        assert len(maths) == 2 and all(("--uncalibrated" in c) is (not calibrated) for c in maths), maths


def test_the_first_training_step_uses_the_weights_the_census_judges(tf, tiny_close_only_config, tmp_path,
                                                                    synthetic_bars, monkeypatch):
    """Which weights does the first training step use? ``train_and_evaluate`` builds the model with the configured
    weights, runs ``calibrate_loss_weights`` (``calibrate=True``, its default), then ``ablate`` with ABLATE_LAMBDAS,
    then the gate, then ``fit`` (training/trainer.py). A callback reads the weights at the first training batch:
    they are the calibration pass's (vol lifted from 0 to CALIB_LAMBDA_MIN) with the ablated term at 0. The census
    makes the same two calls (``preflight_maths._set_training_weights``): vol, the ablated term and the weights the
    pass does not rescale come out the same; the rescaled ones differ only through the batch the pass samples."""
    from neural_trade.training.trainer import train_and_evaluate
    monkeypatch.chdir(tmp_path)
    synthetic_bars.to_csv(tmp_path / "bars.csv", index=False)
    cfg = tiny_close_only_config
    cfg.CSV_PATH = str(tmp_path / "bars.csv")
    cfg.SCALER_PATH = str(tmp_path / "scaler.joblib")
    cfg.MODEL_PATH = str(tmp_path / "weights.h5")
    cfg.ABLATE_LAMBDAS = ["LAMBDA_HD"]
    assert cfg.LAMBDA_VOL == 0.0 and cfg.LAMBDA_HD > 0.0
    first = {}

    class _FirstStep(tf.keras.callbacks.Callback):
        def on_train_batch_begin(self, batch, logs=None):
            if not first:
                first.update(self.model.get_lambda_values())
                first["lambda_dir_align_outer"] = float(self.model.lambda_dir_align_outer)

        def on_train_batch_end(self, batch, logs=None):
            self.model.stop_training = True

    result = train_and_evaluate(config=cfg, epochs=1, force=True, calibrate=True, fit_calibration=False,
                                extra_callbacks=[_FirstStep()])
    assert first, "no training batch ran"
    calibrated = {k: v for k, v in (result.calibration_lambdas or {}).items() if k.startswith("lambda_")}
    assert calibrated, "the calibration pass recorded nothing"
    for name, value in calibrated.items():
        assert first[name] == pytest.approx(0.0 if name == "lambda_hd" else value, rel=1e-6, abs=1e-12), name
    assert first["lambda_vol"] == pytest.approx(cfg.CALIB_LAMBDA_MIN) and first["lambda_hd"] == 0.0
    census = pm.measure(cfg, steps=0, parts=("terms",))["weights"]
    assert census["calibrated"] is True and census["ablated"] == ["LAMBDA_HD"]
    assert census["configured"]["lambda_vol"] == 0.0
    assert census["configured"]["lambda_hd"] == pytest.approx(cfg.LAMBDA_HD)      # a float32 variable
    for name in ("lambda_vol", "lambda_hd", "lambda_t_perp", "lambda_casimir", "lambda_ife", "lambda_vac_overflow",
                 "lambda_dir_align_outer"):
        assert census["trained"][name] == pytest.approx(first[name], rel=1e-6, abs=1e-12), name
    unc = pm.measure(cfg, steps=0, parts=("terms",), calibrated=False)["weights"]
    assert unc["trained"]["lambda_vol"] == 0.0 and unc["trained"]["lambda_hd"] == 0.0


def test_a_failed_subprocess_is_named_in_its_finding(tiny_close_only_config, monkeypatch, tmp_path):
    """QA P3: a failed maths subprocess was reported as 'the knob census subprocess failed'. Every subprocess is
    named now, one finding each."""
    class _Failed:
        returncode = 3

        def __init__(self, cmd, **kw):
            self.cmd = cmd

        def communicate(self, timeout=None):
            return "", f"boom in {' '.join(self.cmd[3:4])}"

    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path))
    monkeypatch.setattr(subprocess, "Popen", _Failed)
    res = pf.run_census(tiny_close_only_config, workers=1, use_cache=False)
    assert res["status"] == "error"
    by_field = {f["field"]: f["message"] for f in res["findings"]}
    assert set(by_field) == {"(maths: terms units gradient)", "(maths: overfit)", "(census)"}
    assert "maths subprocess (terms, units, gradient) failed" in by_field["(maths: terms units gradient)"]
    assert "maths subprocess (overfit) failed" in by_field["(maths: overfit)"]
    assert "knob census shard 1 of 1 failed" in by_field["(census)"] and "exited 3" in by_field["(census)"]


@pytest.mark.slow
def test_the_maths_run_inside_the_census_subprocesses(tiny_close_only_config, monkeypatch, tmp_path):
    """End to end: run_census starts the two maths subprocesses, merges their parts, judges them against the
    thresholds file and returns the table in ``maths``; an impossible overfit fraction becomes a finding."""
    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path))
    cfg = tiny_close_only_config
    res = pf.run_census(cfg, workers=2)
    assert res["status"] == "done" and "maths" in res
    assert [f for f in res["findings"] if f.get("level", "violation") == "violation"] == [], res["findings"]
    m = res["maths"]
    assert {"terms", "units", "gradient", "overfit", "thresholds_sha256"} <= set(m)
    assert m["thresholds_sha256"] == THRESHOLDS_SHA256 and m["spec"] == pm.SPEC
    assert m["gradient"]["checks"]["casimir"]["status"] == "active"
    real = pm.load_thresholds()
    impossible = dict(real, overfit=dict(real["overfit"], min_reduction=0.999))
    monkeypatch.setattr(pm, "load_thresholds", lambda *a, **k: impossible)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path / "second"))
    res2 = pf.run_census(cfg, workers=2)
    assert any(f["kind"] == "overfit" for f in res2["findings"])
    # NT_PREFLIGHT_CENSUS=skip skips the maths too
    monkeypatch.setenv(pf.CENSUS_ENV, "skip")
    assert pf.run_census(cfg)["status"] == "skipped"


@pytest.mark.slow
def test_the_default_at_four_horizons_passes_and_a_dead_casimir_there_fails(thr, monkeypatch):
    """The regression qa-deep found, on the reference default: with HORIZON_STEPS [10, 15, 20, 30] no check fails;
    the same configuration with a dead Casimir fails its floor."""
    import tensorflow as tf
    from pathlib import Path

    from neural_trade.core.config import Config
    from neural_trade.losses import functions as F
    from neural_trade.registries import load_all
    cfg = Config.from_yaml(Path(__file__).resolve().parent.parent / "configs" / "default.yaml")
    cfg = cfg.copy(HORIZON_STEPS=FOUR, EXTENDED_TREND_PERIODS=FOUR)
    load_all(cfg, strict=False)
    meas = pm.measure(cfg, steps=thr["overfit"]["steps"])
    assert _violations(pm.judge(meas, thr, cfg)) == []
    real = F.casimir_interference_loss
    monkeypatch.setattr(F, "casimir_interference_loss", lambda *a, **k: tf.stop_gradient(real(*a, **k)))
    bad = pm.measure(cfg, steps=0, parts=("gradient",))
    assert "casimir" in _terms_named(pm.judge(bad, thr, cfg), "gradient_floor")
