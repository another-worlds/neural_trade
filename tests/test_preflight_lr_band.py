"""NT-329 criterion 2: the preflight's LR-band check (``training.preflight.check_lr_band``; rules in
``runs/experiments/lr_range_v2/SPEC.md`` section 5); NT-404 point 3: the same check on the v3 rule's band file
(``configs/lr_bands_v2.yaml``, ``runs/experiments/lr_range_v3/SPEC.md`` sections 5-6).

The configured main LR and indicator LR against the band the frozen file holds for the configuration's identity: a
value outside is a ``warning`` (recorded, counted, never blocking); no band (a placeholder, a missing file, no entry
for this identity) is a ``note``; an unreadable file is a ``warning``. A version-1 file is read by v2's rule, as
before. A version-2 file is read by the v3 rule: a warning only when the order-statistic bound ``L*`` or ``U*`` lies
more than the rule block's margin (1.5 grid steps) beyond the LR, compared at full precision with a tolerance of 1e-9
steps; any other version of a measured file is a ``warning`` that it could not be used. No TensorFlow here.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from neural_trade.core.config import Config
from neural_trade.experiments import lr_range as lr
from neural_trade.training import preflight as pf

REPO = Path(__file__).resolve().parents[1]
#: sha256 (LF bytes) of configs/lr_bands_v2.yaml, the v3 rule's band file (NT-404; D-064: frozen once committed).
#: Pinned by the lead on 2026-12-05 after reviewing the file against today's defaults (NT-404 criterion 4). The file is
#: a0967b09 on nt-404, written by `band --rule v3` from lr_range_v3's 12 band tests, test 9 re-run on NT-414's code.
PINNED_SHA256 = "67a2ebc228651ac3a26ac082309f95366588bc81dd060a0c3459a171b802e1bc"


def _band_file(tmp_path, cfg, *, main=(5e-4, 4e-3), indicator=(1e-3, 2e-2), upper_censored=False, status="measured",
               identity=None):
    entry = {"identity": identity or pf.lr_band_identity(cfg), "label": "test configuration",
             "main": {"lower": main[0], "upper": main[1], "upper_censored": upper_censored},
             "indicator": {"lower": indicator[0], "upper": indicator[1], "upper_censored": False}}
    path = tmp_path / "lr_bands_test.yaml"
    path.write_text(yaml.safe_dump({"version": 1, "status": status, "bands": [entry]}), encoding="utf-8")
    return path


def _levels(findings):
    return [(f.kind, f.field, f.level) for f in findings]


def test_the_shipped_band_file_is_a_placeholder_without_numbers_or_a_well_formed_measured_file():
    """The file the preflight reads outside the suite. Shipped as a placeholder (no invented numbers); once the
    experimenter writes it (SPEC section 6), every entry has its identity, its provenance and ordered edges."""
    doc = yaml.safe_load((REPO / "configs" / "lr_bands_v1.yaml").read_text(encoding="utf-8"))
    assert doc["version"] == 1 and doc["spec"] == "runs/experiments/lr_range_v2/SPEC.md"
    assert doc["status"] in ("placeholder", "measured")
    if doc["status"] == "placeholder":
        assert doc["bands"] == []
        rec, findings = pf.check_lr_band(Config().to_dict(), path=REPO / "configs" / "lr_bands_v1.yaml")
        assert rec["status"] == "no_band_measured" and _levels(findings) == [("lr_band", "LR", "note")]
        return
    assert doc["bands"] and doc.get("spec_sha256")
    for entry in doc["bands"]:
        assert len(entry["identity"]) == 16 and entry["runs"] and entry["n_tests"] >= 1
        for group in ("main", "indicator"):
            lo, hi = entry[group]["lower"], entry[group]["upper"]
            assert lo is None or hi is None or 0 < lo < hi


def test_the_suite_reads_a_placeholder_so_no_test_changes_when_the_band_is_measured():
    assert Path(pf.lr_bands_path()).name == "lr_bands_placeholder.yaml"
    rec, findings = pf.check_lr_band(Config().to_dict())
    assert rec["status"] == "no_band_measured" and rec["comparisons"] == []
    assert _levels(findings) == [("lr_band", "LR", "note")] and "no LR band measured yet" in findings[0].message


def test_a_missing_file_is_a_note_and_an_unreadable_file_a_warning(tmp_path):
    rec, findings = pf.check_lr_band(Config().to_dict(), path=tmp_path / "absent.yaml")
    assert rec["status"] == "no_band_measured" and _levels(findings) == [("lr_band", "LR", "note")]
    assert "missing" in findings[0].message
    bad = tmp_path / "bad.yaml"
    bad.write_text("bands: [unclosed\n", encoding="utf-8")
    rec, findings = pf.check_lr_band(Config().to_dict(), path=bad)
    assert rec["status"] == "unreadable" and _levels(findings) == [("lr_band", "LR", "warning")]


def test_a_configuration_without_an_entry_is_a_note_and_never_borrows_another_band(tmp_path):
    cfg = Config()
    path = _band_file(tmp_path, cfg)
    other = cfg.copy(BATCH_SIZE=64)                    # another identity: its own band, unmeasured
    rec, findings = pf.check_lr_band(other.to_dict(), path=path)
    assert rec["status"] == "no_band_for_configuration" and rec["comparisons"] == []
    assert _levels(findings) == [("lr_band", "LR", "note")] and pf.lr_band_identity(other) in findings[0].message


def test_inside_the_band_records_the_comparison_and_gives_no_finding(tmp_path):
    cfg = Config()                                    # LR 1e-3, indicator 5e-3
    rec, findings = pf.check_lr_band(cfg.to_dict(), path=_band_file(tmp_path, cfg))
    assert findings == [] and rec["status"] == "checked" and rec["entry"] == "test configuration"
    assert [(c["group"], c["position"]) for c in rec["comparisons"]] == [("main", "inside"), ("indicator", "inside")]
    assert rec["comparisons"][1]["value"] == pytest.approx(5e-3)


@pytest.mark.parametrize("lr,side,factor", [(1e-4, "below", 5.0), (1.2e-2, "above", 3.0)])
def test_a_main_lr_outside_its_band_is_a_warning_with_the_side_and_the_factor(tmp_path, lr, side, factor):
    cfg = Config()
    path = _band_file(tmp_path, cfg, indicator=(1e-6, 1.0))      # the indicator comparison stays inside
    rec, findings = pf.check_lr_band(cfg.copy(LR=lr).to_dict(), path=path)
    assert _levels(findings) == [("lr_band", "LR", "warning")]
    assert findings[0].detail["position"] == side and findings[0].detail["factor"] == pytest.approx(factor, rel=1e-3)
    assert side in findings[0].message and "the main LR" in findings[0].message
    assert rec["comparisons"][0]["position"] == side


def test_the_indicator_lr_is_lr_times_the_multiplier_and_has_its_own_band(tmp_path):
    cfg = Config()
    path = _band_file(tmp_path, cfg, indicator=(1e-3, 2e-2))
    rec, findings = pf.check_lr_band(cfg.copy(INDICATOR_LR_MULT=40.0).to_dict(), path=path)   # 4e-2 > 2e-2
    assert _levels(findings) == [("lr_band", "LR x INDICATOR_LR_MULT", "warning")]
    assert findings[0].detail["value"] == pytest.approx(4e-2) and findings[0].detail["position"] == "above"
    # the multiplier is not part of the identity: the same entry applies
    assert rec["status"] == "checked"


def test_frozen_periods_are_not_compared_on_the_indicator_side(tmp_path):
    cfg = Config(FREEZE_INDICATOR_PERIODS=True, INDICATOR_LR_MULT=1000.0)
    rec, findings = pf.check_lr_band(cfg.to_dict(), path=_band_file(tmp_path, cfg))
    assert findings == [] and [c["group"] for c in rec["comparisons"]] == ["main"]


def test_a_censored_null_lower_edge_never_warns_too_low(tmp_path):
    """v2: with fewer than half of the tests giving a lower edge (most sweeps ended with their minimum at the top), the
    lower edge is null and flagged lower_censored; an LR far below the upper edge is then never warned about."""
    cfg = Config()
    path = tmp_path / "bands.yaml"
    entry = {"identity": pf.lr_band_identity(cfg), "label": "censored lower",
             "main": {"lower": None, "lower_censored": True, "upper": 4e-3, "upper_censored": False},
             "indicator": {"lower": None, "lower_censored": True, "upper": 2e-2, "upper_censored": False}}
    path.write_text(yaml.safe_dump({"version": 1, "status": "measured", "bands": [entry]}), encoding="utf-8")
    rec, findings = pf.check_lr_band(cfg.copy(LR=1e-7).to_dict(), path=path)      # 4e4 times below the upper edge
    assert findings == [] and [c["position"] for c in rec["comparisons"]] == ["inside", "inside"]
    assert [c["lower_censored"] for c in rec["comparisons"]] == [True, True]
    _rec, above = pf.check_lr_band(cfg.copy(LR=1e-2).to_dict(), path=path)        # the upper edge still applies
    assert [(f.field, f.detail["position"]) for f in above] == [("LR", "above"), ("LR x INDICATOR_LR_MULT", "above")]


def test_a_null_or_censored_edge_is_never_compared(tmp_path):
    cfg = Config()
    path = _band_file(tmp_path, cfg, main=(None, None), upper_censored=True)
    rec, findings = pf.check_lr_band(cfg.copy(LR=0.9).to_dict(), path=path)
    assert [f for f in findings if f.field == "LR"] == []
    assert rec["comparisons"][0]["upper_censored"] is True and rec["comparisons"][0]["position"] == "inside"


def test_a_placeholder_file_is_never_read_as_a_band_even_with_entries(tmp_path):
    cfg = Config()
    path = _band_file(tmp_path, cfg, status="placeholder")
    rec, findings = pf.check_lr_band(cfg.copy(LR=0.5).to_dict(), path=path)
    assert rec["status"] == "no_band_measured" and _levels(findings) == [("lr_band", "LR", "note")]


def test_the_identity_ignores_the_layout_and_run_control_but_not_the_optimisation_problem():
    base = Config.from_yaml(REPO / "configs" / "default.yaml")
    ident = pf.lr_band_identity(base)
    assert pf.lr_band_identity(Config()) == ident                      # the shipped defaults are one configuration
    same = base.copy(CSV_PATH="Bitcoin_BTCUSDT.csv", DATA_END="2021-05-19T23:00:00", N_FOLDS=2, VAL_FRACTION=0.1,
                     CAL_FRACTION=0.1, MAX_SEQUENCE_COUNT=4500, FOLD_INDEX=-2, SEED=7, EPOCHS=3,
                     SEEDED_STOCHASTIC_LAYERS=True, LR=3e-3, INDICATOR_LR_MULT=2.0, PREFLIGHT="warn",
                     TRAIN_METRICS_EVERY=1, DETERMINISTIC_GRU=True)
    assert pf.lr_band_identity(same) == ident
    assert pf.lr_band_identity(same.to_dict()) == ident                # a Config or its dict
    for change in ({"BATCH_SIZE": 64}, {"LAMBDA_HD": 0.5}, {"OPTIMIZER_NAME": "adamw"}, {"GRAD_CLIP_NORM": 5.0},
                   {"ADAM_BETA2": 0.99}, {"LOOKBACK": 120}):
        assert pf.lr_band_identity(base.copy(**change)) != ident, change
    assert {"LR", "INDICATOR_LR_MULT"} <= pf.LR_BAND_EXCLUDED and set(pf.LR_BAND_EXCLUDED) <= set(Config.field_names())


def _gate(cfg, monkeypatch, run_dir):
    """``preflight.gate`` with an empty census and an effective-config check with nothing to report."""
    monkeypatch.setattr(pf, "run_census", lambda *a, **k: {"status": "done", "findings": [], "fields": {}})
    monkeypatch.setattr(pf, "check_effective", lambda *a, **k: {"findings": [], "checked_fields": 0,
                                                                  "live_fields": 0, "fields": {}})
    return pf.gate(cfg, pf.requested_of(cfg), None, None, run_context=SimpleNamespace(run_dir=run_dir))


def test_the_gate_records_an_lr_outside_its_band_as_a_warning_and_does_not_block(tmp_path, monkeypatch, caplog):
    import logging
    cfg = Config(LR=2e-2)                              # PREFLIGHT: block
    assert cfg.PREFLIGHT == "block"
    monkeypatch.setenv(pf.LR_BANDS_ENV, str(_band_file(tmp_path, cfg)))
    log = logging.getLogger("neural_trade.training.preflight")     # the project's logging does not propagate
    log.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="neural_trade.training.preflight"):
            record = _gate(cfg, monkeypatch, tmp_path)
    finally:
        log.removeHandler(caplog.handler)
    assert record["passed"] is True and record["warnings"] == 2       # main 2e-2 > 4e-3, indicator 0.1 > 2e-2
    saved = json.loads((tmp_path / "preflight.json").read_text(encoding="utf-8"))
    assert saved["lr_band"]["status"] == "checked"
    assert {(f["kind"], f["level"]) for f in saved["findings"]} == {("lr_band", "warning")}
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["preflight_passed"] is True and status["preflight_warnings"] == 2
    assert "advisory finding(s)" in caplog.text and "LR band" in caplog.text
    from neural_trade.experiments.comparator import preflight_refusal
    assert preflight_refusal(tmp_path) is None         # a warning never removes a run from a verdict


def test_the_gate_records_the_placeholder_note(tmp_path, monkeypatch):
    record = _gate(Config(), monkeypatch, tmp_path)
    assert record["passed"] is True and record["warnings"] == 0 and record["lr_band"]["status"] == "no_band_measured"
    assert [(f["kind"], f["level"]) for f in record["findings"]] == [("lr_band", "note")]


# ==================================================================================== NT-404 point 3: the v3 rule
#: the range test's grid (lr_range_v3 SPEC section 0, v2's schedule): k = 0 .. 120, lr_k = 1e-6 x 10^(k / 20); 1e-3
#: is k = 60, and 5e-3 lies at k = 73.98, 0.02 steps below k = 74
_K = [float(x) for x in lr.lr_schedule()]
_RULE ={"kind": "order_statistic", "alpha": 0.025, "margin_steps": 1.5, "steps_per_decade": 20}
_NONE = (None, None)


def _v2_file(tmp_path, cfg=None, *, main=_NONE, indicator=_NONE, medians=None, identity=None, status="measured",
             version=2, n=12, j=3, name="lr_bands_v2.yaml"):
    """A band file in the v3 rule's format (lr_range_v3 SPEC section 6) with planted bounds ``(L*, U*)`` per group,
    ``n`` test records per group and the order statistic ``j``; ``medians`` maps a group to its two medians."""
    cfg = cfg or Config()
    medians = medians or {}

    def block(group, bounds):
        return {"status_counts": {"ok": n}, "tests": [{"run": f"r{i}", "status": "ok"} for i in range(n)], "j": j,
                "level": lr.order_statistic_level(n, j), "lower_edge_bound": bounds[0], "lower_edge_bound_k": None,
                "upper_edge_bound": bounds[1], "upper_edge_bound_k": None,
                "lower_median": medians.get(group, _NONE)[0], "upper_median": medians.get(group, _NONE)[1]}
    doc = {"version": version, "status": status, "spec": lr.SPEC_V3_PATH, "rule": dict(_RULE),
           "bands": [{"identity": identity or pf.lr_band_identity(cfg), "label": "planted v3 band", "n_tests": n,
                      "main": block("main", main), "indicator": block("indicator", indicator)}]}
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def _by_side(rec):
    return {(c["group"], c["side"]): c for c in rec["comparisons"]}


def _fired(findings):
    return {(f.detail["group"], f.detail["side"]) for f in findings}


def test_the_preflight_reads_the_v3_band_file_and_the_environment_overrides_it(tmp_path, monkeypatch):
    """Point 3, criterion 1: LR_BANDS_PATH is configs/lr_bands_v2.yaml; NT_LR_BANDS still overrides it."""
    assert pf.LR_BANDS_PATH.parts[-2:] == ("configs", "lr_bands_v2.yaml")
    monkeypatch.delenv(pf.LR_BANDS_ENV, raising=False)
    assert pf.lr_bands_path() == pf.LR_BANDS_PATH
    planted = _v2_file(tmp_path, main=(_K[80], None))             # L* 20 steps above LR 1e-3: a warning
    monkeypatch.setenv(pf.LR_BANDS_ENV, str(planted))
    assert pf.lr_bands_path() == planted
    rec, findings = pf.check_lr_band(Config().to_dict())
    assert rec["file"] == planted.name and _levels(findings) == [("lr_band", "LR", "warning")]


def test_a_version_1_file_keeps_v2_s_rule_and_any_other_version_is_a_warning_that_it_could_not_be_used(tmp_path):
    """Point 3, criterion 1: a version-1 file is read by v2's rule, as before (its record unchanged); a measured file
    of any version but 1 and 2 (none, a string, a float, a bool) gives a warning that it could not be used, never a
    violation; a placeholder of any version is the note "no LR band measured yet"."""
    cfg = Config()
    rec, findings = pf.check_lr_band(cfg.copy(LR=1e-2).to_dict(), path=_band_file(tmp_path, cfg))
    assert set(rec) == {"file", "identity", "status", "entry", "comparisons"} and rec["status"] == "checked"
    assert [(f.field, f.detail["position"]) for f in findings] == [("LR", "above"), ("LR x INDICATOR_LR_MULT", "above")]
    for i, version in enumerate((3, 0, None, "2", 2.0, True)):
        path = _v2_file(tmp_path, cfg, main=(_K[80], None), version=version, name=f"version_{i}.yaml")
        rec, findings = pf.check_lr_band(cfg.to_dict(), path=path)
        assert rec["status"] == "unusable" and rec["comparisons"] == [] and rec["version"] == version, version
        assert _levels(findings) == [("lr_band", "LR", "warning")], version
        assert "could not be used" in findings[0].message and repr(version) in findings[0].message
    for version in (1, 2, 3):
        path = _v2_file(tmp_path, cfg, main=(_K[80], None), status="placeholder", version=version,
                        name=f"placeholder_{version}.yaml")
        rec, findings = pf.check_lr_band(cfg.to_dict(), path=path)
        assert rec["status"] == "no_band_measured" and _levels(findings) == [("lr_band", "LR", "note")]
        assert "no LR band measured yet" in findings[0].message and "a placeholder" in findings[0].message


@pytest.mark.parametrize("group", ["main", "indicator"])
@pytest.mark.parametrize("side", ["lower", "upper"])
@pytest.mark.parametrize("steps,fires", [(-4.0, False), (1.0, False), (1.5, False), (1.5 + 1e-10, False),
                                         (1.5 + 1e-6, True), (1.51, True), (2.0, True)],
                         ids=["inside", "one_step", "the_margin", "within_tolerance", "just_beyond", "1.51", "2_steps"])
def test_the_v3_rule_on_each_side_of_each_group(tmp_path, group, side, steps, fires):
    """Point 3, criteria 2 and 5: a bound planted ``steps`` grid steps beyond the configured LR, below it (``L*``)
    or above it (``U*``), for the main LR and for the indicator LR (LR x INDICATOR_LR_MULT). The rule warns only beyond
    the margin of 1.5 steps: one grid step (10^(1/20), the resolution of every edge) never fires, and exactly 1.5 steps
    does not. The comparison's tolerance is 1e-9 steps (LR_BAND_STEPS_TOL): a planted 1.5 + 1e-10 steps, which differs
    from 1.5 by less than float rounding could make it seem, stays quiet, and 1.5 + 1e-6 fires, so a real distance near
    the margin (0.02 steps from it or far less) is never hidden. The computed distance equals the planted one within
    1e-12 steps."""
    cfg = Config()                                                    # LR 1e-3, INDICATOR_LR_MULT 5
    value = cfg.LR if group == "main" else cfg.LR * cfg.INDICATOR_LR_MULT
    bound = value * 10 ** (steps / 20) if side == "lower" else value / 10 ** (steps / 20)
    bounds = {"main": _NONE, "indicator": _NONE}
    bounds[group] = (bound, None) if side == "lower" else (None, bound)
    rec, findings = pf.check_lr_band(cfg.to_dict(), path=_v2_file(tmp_path, cfg, **bounds))
    assert rec["status"] == "checked" and len(rec["comparisons"]) == 4
    comp = _by_side(rec)[(group, side)]
    assert comp["steps"] == pytest.approx(steps, abs=1e-12) and comp["fires"] is fires and comp["value"] == value
    assert comp["bound"] == bound and comp["margin_steps"] == 1.5      # the file's value, never rounded
    assert _fired(findings) == ({(group, side)} if fires else set())
    assert all(f.level == "warning" for f in findings)
    others = [c for key, c in _by_side(rec).items() if key != (group, side)]
    assert all(c["bound"] is None and c["steps"] is None and c["fires"] is False for c in others)


def test_today_s_lrs_on_the_sweep_s_grid(tmp_path):
    """Point 3, criterion 5 (lr_range_v3 SPEC section 5): 1e-3 is the grid point k = 60, so a bound on the grid lies a
    whole number of steps from it and warns from 2 steps on; 5e-3 lies 0.02 steps below k = 74, so the grid points
    around it are 0.98 / 1.02 steps away (quiet) or 1.98 / 2.02 (a warning). And NT-408's possible main LR of 5e-4
    against the two main L* of the measurement: by the SPEC, lr_76 / 10 = 6.31e-4, 2.02 steps (a warning); by the
    package before NT-414, lr_74 / 10 = 5.01e-4, 0.02 steps (quiet). Today's 1e-3 lies 4.0 and 6.0 steps inside them."""
    cfg = Config()

    def run(lr_value, main=_NONE, indicator=_NONE):
        rec, findings = pf.check_lr_band(cfg.copy(LR=lr_value).to_dict(),
                                         path=_v2_file(tmp_path, cfg, main=main, indicator=indicator))
        return {key: c["steps"] for key, c in _by_side(rec).items()}, _fired(findings)

    steps, fired = run(1e-3, main=(_K[61], _K[59]))
    assert fired == set() and steps[("main", "lower")] == pytest.approx(1.0, abs=1e-9)
    assert steps[("main", "upper")] == pytest.approx(1.0, abs=1e-9)
    steps, fired = run(1e-3, main=(_K[62], _K[58]))
    assert fired == {("main", "lower"), ("main", "upper")} and steps[("main", "lower")] == pytest.approx(2.0, abs=1e-9)
    k_ind = 20 * math.log10(5e-3 / 1e-6)
    assert 74 - k_ind == pytest.approx(0.0206, abs=1e-4)
    steps, fired = run(1e-3, indicator=(_K[75], _K[73]))
    assert fired == set() and steps[("indicator", "lower")] == pytest.approx(75 - k_ind, abs=1e-9)
    assert steps[("indicator", "upper")] == pytest.approx(k_ind - 73, abs=1e-9)            # 1.02 and 0.98
    steps, fired = run(1e-3, indicator=(_K[76], _K[72]))
    assert fired == {("indicator", "lower"), ("indicator", "upper")}                       # 2.02 and 1.98
    steps, fired = run(5e-4, main=(_K[76] / 10, None))
    assert fired == {("main", "lower")} and steps[("main", "lower")] == pytest.approx(2.0206, abs=1e-4)
    steps, fired = run(5e-4, main=(_K[74] / 10, None))
    assert fired == set() and steps[("main", "lower")] == pytest.approx(0.0206, abs=1e-4)
    steps, fired = run(1e-3, main=(_K[76] / 10, None))
    assert fired == set() and steps[("main", "lower")] == pytest.approx(-4.0, abs=1e-9)
    steps, fired = run(1e-3, main=(_K[74] / 10, None))
    assert fired == set() and steps[("main", "lower")] == pytest.approx(-6.0, abs=1e-9)


def test_a_null_bound_never_warns_and_every_comparison_is_listed(tmp_path):
    """Point 3, criteria 2 and 4: with every bound null (the indicator's, in the measurement) no LR warns, however far
    it lies; the record still lists the four comparisons, each with its bound (null) and its distance (null)."""
    cfg = Config()
    path = _v2_file(tmp_path, cfg)
    for lr_value in (1e-7, 1e-3, 0.9):
        rec, findings = pf.check_lr_band(cfg.copy(LR=lr_value).to_dict(), path=path)
        assert findings == [] and rec["status"] == "checked" and rec["version"] == 2 and rec["rule"] == _RULE
        assert [(c["group"], c["side"], c["bound"], c["steps"], c["fires"]) for c in rec["comparisons"]] == [
            ("main", "lower", None, None, False), ("main", "upper", None, None, False),
            ("indicator", "lower", None, None, False), ("indicator", "upper", None, None, False)]


def test_frozen_periods_leave_the_indicator_lr_uncompared_under_the_v3_rule(tmp_path):
    cfg = Config(FREEZE_INDICATOR_PERIODS=True)
    planted = {"main": (_K[50], _K[90]), "indicator": (1.0, 1e-9)}   # the indicator bounds would fire on both sides
    rec, findings = pf.check_lr_band(cfg.to_dict(), path=_v2_file(tmp_path, cfg, **planted))
    assert findings == [] and [(c["group"], c["side"]) for c in rec["comparisons"]] == [("main", "lower"),
                                                                                        ("main", "upper")]
    free = Config()
    _rec, findings = pf.check_lr_band(free.to_dict(), path=_v2_file(tmp_path, free, name="free.yaml", **planted))
    assert _fired(findings) == {("indicator", "lower"), ("indicator", "upper")}


def test_a_v2_file_without_this_identity_is_a_note_naming_it(tmp_path):
    cfg = Config()
    rec, findings = pf.check_lr_band(cfg.to_dict(), path=_v2_file(tmp_path, cfg, identity="0123456789abcdef",
                                                                  main=(_K[80], None)))
    assert rec["status"] == "no_band_for_configuration" and rec["comparisons"] == []
    assert _levels(findings) == [("lr_band", "LR", "note")]
    assert pf.lr_band_identity(cfg) in findings[0].message and lr.SPEC_V3_PATH in findings[0].message


def test_the_v3_warnings_give_the_value_the_bound_the_median_the_factor_n_and_j(tmp_path):
    """Point 3, criterion 3 (lr_range_v3 SPEC section 5's table): every warning gives the value, the bound, the
    median (for reading only), the factor, n, j and "at least n - j + 1 of n tests put the edge more than 1.5 grid
    steps beyond it"; only the indicator's "too low" adds that the periods may barely move and that this evidence is
    weaker (measured at initialisation with every network weight fixed, blind to the direction loss)."""
    cfg = Config()
    medians = {"main": (_K[64], 0.25), "indicator": (_K[82], None)}
    path = _v2_file(tmp_path, cfg, main=(_K[62], _K[58]), indicator=(_K[80], None), medians=medians)
    rec, findings = pf.check_lr_band(cfg.to_dict(), path=path)
    by = {(f.detail["group"], f.detail["side"]): f for f in findings}
    assert set(by) == {("main", "lower"), ("main", "upper"), ("indicator", "lower")}
    for (group, side), f in by.items():
        m, d = f.message, f.detail
        assert (f.kind, f.level, f.field) == ("lr_band", "warning", "LR" if group == "main" else "LR x INDICATOR_LR_MULT")
        assert "at least 10 of 12 tests put the edge more than 1.5 grid steps beyond it" in m, m
        assert "n = 12" in m and "j = 3" in m and "for reading only" in m and f"{d['steps']:.2f} grid steps" in m
        assert f"{'L*' if side == 'lower' else 'U*'} = {pf._fmt_lr(d['bound'])}" in m and pf._fmt_lr(d["value"]) in m
        assert f"by a factor of {d['factor']:.3g}" in m and d["factor"] == pytest.approx(10 ** (d["steps"] / 20))
        median = medians[group][0 if side == "lower" else 1]
        assert f"the median {side} edge {pf._fmt_lr(median) if median is not None else 'none'}" in m
        weaker = ("periods may barely move" in m and "weaker" in m and "initialisation" in m
                  and "every network weight fixed" in m and "direction loss" in m)
        assert weaker == ((group, side) == ("indicator", "lower")), m
        assert lr.SPEC_V3_PATH in m and "planted v3 band" in m
    assert "the 3rd smallest lower edge" in by[("main", "lower")].message
    assert "the 3rd largest upper edge" in by[("main", "upper")].message
    assert [c["fires"] for c in rec["comparisons"]] == [True, True, True, False]


@pytest.mark.parametrize("damage", ["no_rule", "kind", "margin", "grid", "bound", "j"])
def test_a_malformed_v2_file_is_a_warning_that_it_could_not_be_used(tmp_path, damage):
    cfg = Config()
    path = _v2_file(tmp_path, cfg, main=(_K[80], None))
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = doc["bands"][0]["main"]
    if damage == "no_rule":
        del doc["rule"]
    elif damage == "kind":
        doc["rule"]["kind"] = "median"
    elif damage == "margin":
        doc["rule"]["margin_steps"] = -1.0
    elif damage == "grid":
        doc["rule"]["steps_per_decade"] = 0
    elif damage == "bound":
        block["lower_edge_bound"] = -1e-3
    else:
        block["j"] = None
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    rec, findings = pf.check_lr_band(cfg.to_dict(), path=path)
    assert rec["status"] == "unusable" and rec["comparisons"] == [] and rec["reason"]
    assert _levels(findings) == [("lr_band", "LR", "warning")] and "could not be used" in findings[0].message


def test_a_median_is_only_read_and_never_breaks_the_check(tmp_path):
    """The medians of v2's rule are for reading only: one that is not a number never stops the check or its warning
    (the gate must never fail on the band file's reading aid)."""
    cfg = Config()
    path = _v2_file(tmp_path, cfg, main=(_K[80], None), medians={"main": ("n/a", float("nan"))})
    rec, findings = pf.check_lr_band(cfg.to_dict(), path=path)
    assert rec["status"] == "checked" and _fired(findings) == {("main", "lower")}
    assert "the median lower edge 'n/a'" in findings[0].message


def test_the_gate_records_a_v3_warning_and_does_not_block(tmp_path, monkeypatch):
    cfg = Config()                                                    # PREFLIGHT: block
    monkeypatch.setenv(pf.LR_BANDS_ENV, str(_v2_file(tmp_path, cfg, main=(_K[80], None))))
    record = _gate(cfg, monkeypatch, tmp_path)
    assert record["passed"] is True and record["warnings"] == 1
    saved = json.loads((tmp_path / "preflight.json").read_text(encoding="utf-8"))
    assert saved["lr_band"]["status"] == "checked" and saved["lr_band"]["version"] == 2
    assert [c["fires"] for c in saved["lr_band"]["comparisons"]] == [True, False, False, False]
    assert {(f["kind"], f["level"]) for f in saved["findings"]} == {("lr_band", "warning")}


# ------------------------------------------------------------------------------------ the shipped v2 band file
def _package_band_file(tmp_path, identity):
    """A band file as the package writes it (``band --rule v3``) from 12 synthetic range tests, one per slice."""
    lrs = lr.lr_schedule()

    def group(k_min, k_div, status):
        return {"status": status, "k_min": k_min, "k_diverge": k_div,
                "band": lr._band_of_v3(status, k_min, None if k_min is None else lrs[k_min], k_div,
                                       None if k_div is None else lrs[k_div], lrs[-1])}
    sweep = {"lr_lo": 1e-6, "lr_hi": 1.0, "steps_per_decade": 20, "beta": 0.9, "diverge_rise": 3.0,
             "min_descent": 0.01, "lower_divisor": 10.0, "upper_divisor": 3.0, "other_group": "frozen",
             "curve": "eval", "deterministic_gru": True}
    summaries = [{"identity": identity, "run_id": f"run{i:02d}", "seed": i, "calibrated": True,
                  "config_label": "configs/default.yaml",
                  "layout": {"name": "screen", "DATA_END": f"20{18 + i // 3}-{1 + 4 * (i % 3):02d}-01T00:00:00"},
                  "sweep": dict(sweep),
                  "groups": {"main": group(76 + i % 5, None if i % 2 else 108 + i, "ok"),
                             "indicator": group(120, None, "min_at_end")}} for i in range(12)]
    return lr.write_band_file_v3([lr.derive_band_v3(summaries)], tmp_path / "lr_bands_v2.yaml")


def _assert_well_formed_v2(doc):
    """configs/lr_bands_v2.yaml as lr_range_v3 SPEC section 6 writes it: version 2, measured, the v3 SPEC and its
    sha256, the rule block, and per entry its identity, sweep, slices, seeds and runs, and per group the tests whose
    order statistics give the bounds (recomputed here by the package's own rule) with no v2 edge keys."""
    assert (doc["version"], doc["status"], doc["spec"]) == (2, "measured", lr.SPEC_V3_PATH)
    assert doc["spec_sha256"] == lr.spec_v3_sha256() and doc["created_utc"]
    assert doc["rule"] == _RULE and doc["bands"]
    for entry in doc["bands"]:
        assert re.fullmatch(r"[0-9a-f]{16}", entry["identity"]) and entry["label"]
        assert entry["n_tests"] >= lr.RULE_V3_MIN_TESTS
        assert len(entry["runs"]) == len(entry["slices"]) == len(entry["seeds"]) == entry["n_tests"]
        sweep = entry["sweep"]
        assert (sweep["other_group"], sweep["curve"], sweep["steps_per_decade"]) == ("frozen", "eval", 20)
        for group in ("main", "indicator"):
            block = entry[group]
            assert "lower" not in block and "upper" not in block
            assert 0 < len(block["tests"]) <= entry["n_tests"]
            again = lr.edge_bounds_v3(block["tests"])
            for key in ("status_counts", "j", "level", "lower_edge_bound", "lower_edge_bound_k", "upper_edge_bound",
                        "upper_edge_bound_k", "lower_median", "upper_median"):
                assert block[key] == again[key], (group, key)
            for key in ("lower_edge_bound", "upper_edge_bound"):
                assert block[key] is None or (isinstance(block[key], float) and 0 < block[key] < 1), (group, key)


def test_a_band_file_the_package_writes_is_well_formed_and_the_check_reads_it(tmp_path):
    cfg = Config()
    path = _package_band_file(tmp_path, pf.lr_band_identity(cfg))
    _assert_well_formed_v2(yaml.safe_load(path.read_text(encoding="utf-8")))
    rec, findings = pf.check_lr_band(cfg.to_dict(), path=path)
    assert rec["status"] == "checked" and findings == []
    comps = _by_side(rec)
    assert comps[("main", "lower")]["bound"] == _K[76] / 10 and comps[("main", "lower")]["bound_k"] == 76
    assert comps[("main", "lower")]["steps"] == pytest.approx(-4.0, abs=1e-9)
    assert comps[("main", "upper")]["bound"] is None and comps[("indicator", "lower")]["bound"] is None


def test_the_shipped_v2_band_file_is_missing_or_well_formed_and_pinned():
    """NT-404 criterion 2 and point 3's criterion 6: the file the preflight reads outside the suite,
    configs/lr_bands_v2.yaml. While it is missing (its measurement waits for NT-414), the check gives the note "no LR
    band measured yet", naming it missing. Once the experimenter commits it, it must be well formed
    (:func:`_assert_well_formed_v2`), the check must read it, and the sha256 of its LF bytes must equal PINNED_SHA256,
    which the lead set after reviewing the file against today's defaults (NT-404 criterion 4). When the band applies
    to today's defaults, they get no warning from it, so a later default LR that the band warns on fails here and no
    warning reaches a default run unreviewed."""
    path = REPO / "configs" / "lr_bands_v2.yaml"
    if not path.exists():
        rec, findings = pf.check_lr_band(Config().to_dict(), path=path)
        assert rec["status"] == "no_band_measured" and _levels(findings) == [("lr_band", "LR", "note")]
        assert "no LR band measured yet" in findings[0].message and "missing" in findings[0].message
        return
    _assert_well_formed_v2(yaml.safe_load(path.read_text(encoding="utf-8")))
    rec, findings = pf.check_lr_band(Config().to_dict(), path=path)
    assert rec["status"] in ("checked", "no_band_for_configuration"), rec
    # The lead's review (2026-12-05): today's defaults, identity 7dce833ad9a3a9b5, are checked and get no warning. The
    # main LR 1e-3 is 4.0 grid steps above L* 6.31e-4, U* is null, and the indicator has no bound.
    assert [f for f in findings if f.level == "warning"] == [], findings
    sha = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert PINNED_SHA256 is not None, f"configs/lr_bands_v2.yaml has landed: pin its sha256 {sha} here (the lead)"
    assert sha == PINNED_SHA256
