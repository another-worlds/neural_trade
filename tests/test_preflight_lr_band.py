"""NT-329 criterion 2: the preflight's LR-band check (``training.preflight.check_lr_band``; rules in
``runs/experiments/lr_range_v2/SPEC.md`` section 5).

The configured main LR and indicator LR against the band the frozen file holds for the configuration's identity: a
value outside is a ``warning`` (recorded, counted, never blocking); no band (a placeholder, a missing file, no entry
for this identity) is a ``note``; an unreadable file is a ``warning``. No TensorFlow here.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

REPO = Path(__file__).resolve().parents[1]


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
