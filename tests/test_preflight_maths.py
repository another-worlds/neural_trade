"""NT-326 (D-074, training contract part 2): the mathematics at initialisation.

Criteria 1-6: the expectation of every loss term, the units, the gradient census, the one-batch overfit, each
check against its injected defect, and the pre-registered thresholds file. The measurements run in-process here on
a small close-only configuration (a few seconds each); the real preflight runs them in CPU subprocesses
(``test_the_maths_run_inside_the_census_subprocesses``).
"""
from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pytest

from neural_trade.losses import expected_init as ei
from neural_trade.training import preflight as pf
from neural_trade.training import preflight_maths as pm

#: D-064: the thresholds file is frozen. A change is a new file (v2) named in the item that needs it.
THRESHOLDS_SHA256 = "e49412bb5feac8fe0cec4ae55bb0a2547661e6e9b662f517862e0cdef93ef27c"


@pytest.fixture(scope="module")
def thr():
    t = pm.load_thresholds()
    assert t is not None, "configs/preflight_thresholds_v1.yaml is missing"
    return t


@pytest.fixture
def maths_cfg(tiny_close_only_config):
    from neural_trade.registries import load_all
    cfg = tiny_close_only_config
    load_all(cfg, strict=False)
    return cfg


def _kinds(findings):
    return sorted({f.kind for f in findings})


def _terms_named(findings, kind):
    return sorted({f.field for f in findings if f.kind == kind})


# ------------------------------------------------------------------------------------------ 6. the thresholds file
def test_the_thresholds_file_is_frozen_and_complete(thr):
    raw = pm.THRESHOLDS_PATH.read_bytes().replace(b"\r\n", b"\n")     # git stores LF (*.yaml text eol=lf)
    assert hashlib.sha256(raw).hexdigest() == THRESHOLDS_SHA256 == thr["sha256"]
    assert {"rules", "calibration", "loss_at_init", "units", "gradient", "overfit"} <= set(thr)
    assert thr["overfit"]["steps"] >= 5 and 0 < thr["overfit"]["min_reduction"] < 1
    assert thr["calibration"]["n_configurations"] >= 30
    for term in ("point", "nll", "crps", "t_perp", "hd", "dir"):
        assert term in thr["gradient"]["floor"] and term in thr["gradient"]["share"]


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
    assert all(e.derivation for name, e in exp.items() if e.kind == "formula" and name != "total"
               if not name.startswith(("point", "extended", "nll", "crps", "soft_ece", "dir")) or e.derivation)


def test_every_active_loss_term_is_at_its_expectation_and_the_table_names_each(maths_cfg, thr):
    meas = pm.measure(maths_cfg, parts=("terms",))
    findings = pm.judge(meas, thr, maths_cfg)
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

    monkeypatch.setattr(F, "custom_loss", drop_nll)
    # the objective is bound at model construction from the registry: patch the registry's function too
    from neural_trade.registries.losses import Losses
    monkeypatch.setattr(Losses, "get_objective", staticmethod(lambda name: drop_nll))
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


def test_every_component_is_dimensionless_on_a_healthy_config(maths_cfg, thr):
    meas = pm.measure(maths_cfg, steps=0, parts=("terms", "units"))
    assert pm.judge(meas, thr, maths_cfg) == [] or all(f.level == "note" for f in pm.judge(meas, thr, maths_cfg))
    for name, base in meas["components"].items():
        assert meas["units"]["components"][name] == pytest.approx(base, rel=1e-3, abs=1e-5), name


# ------------------------------------------------------------------------------------------ 3. gradient census
def test_the_gradient_census_lists_every_active_term_in_every_group(maths_cfg, thr):
    meas = pm.measure(maths_cfg, steps=0, parts=("terms", "gradient"))
    g = meas["gradient"]
    assert set(g["groups"]) == {"trunk", "head", "indicator"} and all(n > 0 for n in g["groups"].values())
    for term in ("point", "nll", "crps", "t_perp", "hd", "dir"):
        for grp in ("head", "trunk", "indicator"):
            if pm.declared_zero(maths_cfg, term, grp):
                continue
            assert g["terms"][term][grp]["norm"] > thr["gradient"]["floor"][term][grp], (term, grp)
            lo, hi = thr["gradient"]["share"][term][grp]
            assert lo <= g["terms"][term][grp]["share"] <= hi
    assert set(g["families"]) <= {"skip", "context"} and "skip" in g["families"]
    assert [f for f in pm.judge(meas, thr, maths_cfg) if f.level == "violation"] == []


def test_a_forward_multiplier_of_20_on_the_indicator_logits_makes_indicators_constant_and_is_found(maths_cfg, thr,
                                                                                                     monkeypatch):
    from neural_trade.models.layers.learnable_indicators import LearnableIndicators
    from neural_trade.utils import math as mh

    healthy = pm.measure(maths_cfg, steps=0, parts=("terms", "gradient"))
    assert healthy["gradient"]["indicator_output"]["constant_channels"] == 0
    monkeypatch.setattr(LearnableIndicators, "_alpha_from_logit", lambda self, logit: mh.alpha_from_logit(20.0 * logit))
    meas = pm.measure(maths_cfg, steps=0, parts=("terms", "gradient"))
    assert meas["gradient"]["indicator_output"]["constant_channels"] > 0
    findings = pm.judge(meas, thr, maths_cfg)
    out = [f for f in findings if f.kind == "indicator_output"]
    assert out and "indicator channels are constant" in out[0].message
    assert any(f.kind == "gradient_group" and f.field == "indicator" for f in findings)   # no gradient reaches them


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
    assert meas["gradient"]["families"]["skip"]["min_norm"] == 0.0
    findings = pm.judge(meas, thr, maths_cfg)
    fam = [f for f in findings if f.kind == "gradient_family"]
    assert fam and fam[0].field == "skip" and "direction_h" in fam[0].message and "dir" in fam[0].message


# ------------------------------------------------------------------------------------------ 4. one-batch overfit
def test_the_one_batch_overfit_lowers_the_loss_by_the_stated_fraction(maths_cfg, thr):
    k = thr["overfit"]["steps"]
    meas = pm.measure(maths_cfg, steps=k, parts=("overfit",))
    red = pm.reduction(meas["overfit"]["loss"], k)
    assert red >= thr["overfit"]["min_reduction"], red
    assert pm.judge(meas, thr, maths_cfg) == []
    assert set(pm.HINGES) <= set(meas["overfit"]["after"])     # the hinge terms are read again after it


def test_a_setup_that_cannot_fit_one_batch_fails_the_overfit(maths_cfg, thr):
    k = thr["overfit"]["steps"]
    cfg = maths_cfg.copy(LR=1e-12, INDICATOR_LR_MULT=1.0)
    meas = pm.measure(cfg, steps=k, parts=("overfit",))
    findings = pm.judge(meas, thr, cfg)
    assert _kinds(findings) == ["overfit"] and "fixed batch" in findings[0].message


def test_the_reduction_is_nan_for_a_short_or_non_finite_history():
    assert math.isnan(pm.reduction([1.0, 0.9], 5))
    assert math.isnan(pm.reduction([1.0, float("nan"), 0.5, 0.4], 4))
    assert pm.reduction([10.0, 8.0, 6.0, 5.0, 4.0], 5) == pytest.approx(1 - np.mean([6.0, 5.0, 4.0]) / 10.0)


# ------------------------------------------------------------------------------------------ the preflight wiring
def test_a_hinge_that_is_zero_by_construction_is_tabulated_as_zero(maths_cfg):
    meas = pm.measure(maths_cfg, steps=0, parts=("terms",))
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
    assert m["thresholds_sha256"] == THRESHOLDS_SHA256
    real = pm.load_thresholds()
    impossible = dict(real, overfit=dict(real["overfit"], min_reduction=0.999))
    monkeypatch.setattr(pm, "load_thresholds", lambda *a, **k: impossible)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path / "second"))
    res2 = pf.run_census(cfg, workers=2)
    assert any(f["kind"] == "overfit" for f in res2["findings"])
    # NT_PREFLIGHT_CENSUS=skip skips the maths too
    monkeypatch.setenv(pf.CENSUS_ENV, "skip")
    assert pf.run_census(cfg)["status"] == "skipped"
