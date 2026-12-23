"""NT-431: a thresholds file's optional detector params are checked when the file loads, and the calibration script
writes the LR-clock gate.

1. ``load_thresholds`` refuses a file whose ``min_lr_sum`` (NT-426) is malformed on any detector that carries it, before
   any training: the trainer's ``build_monitor`` and a ``TrainingMonitor`` load the file before ``fit``. The same holds
   for NT-382's ``grace_epochs``. Each detector function raised the same error before, but only at the first epoch
   that reached the param. A value the detectors accept loads.
2. ``scripts/calibrate_monitor.py`` takes the gate (``build_yaml(min_lr_sum=...)``, ``--min-lr-sum``) and writes it into
   the params of ``grad_share_low`` and ``grad_share_high``, and nowhere else; a bad gate is refused before anything is
   written.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import yaml

from neural_trade.core.config import Config
from neural_trade.training.monitor import (
    ALL_DETECTORS, EPOCH_DETECTORS, TrainingMonitor, build_monitor, check_params, load_thresholds,
)

REPO = Path(__file__).resolve().parents[1]
V6 = "configs/monitor_thresholds_v6.yaml"

BAD_GATES = [-0.1, float("nan"), float("inf"), float("-inf"), True, False, "a", [0.125], {"x": 1}]
GOOD_GATES = [0, 0.0, 0.125, 1e-9, "0.125", None]          # a numeric text reads as its number (NT-426's rule)
BAD_GRACE = [-1, 1.5, 0.5, True, False, "6", float("nan"), float("inf"), [6]]
GOOD_GRACE = [0, 6, 6.0, None]


def _calibrate_monitor():
    spec = importlib.util.spec_from_file_location("calibrate_monitor_nt431", REPO / "scripts" / "calibrate_monitor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _file_with(tmp_path: Path, detector: str, key: str, value) -> Path:
    """v6 with ``detector``'s param ``key`` set to ``value`` (v6 is the file that carries ``min_lr_sum``)."""
    data = yaml.safe_load((REPO / V6).read_text(encoding="utf-8"))
    params = dict(data["detectors"][detector].get("params") or {})
    params[key] = value
    data["detectors"][detector]["params"] = params
    path = tmp_path / f"bad_{detector}_{key}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_v6_loads_and_every_frozen_file_passes_the_check():
    for spec in ("v1", "v2", "v3", "configs/monitor_thresholds_v4.yaml", "configs/monitor_thresholds_v5.yaml", V6):
        th = load_thresholds(spec)
        check_params(th.data)
    assert load_thresholds(V6).spec("grad_share_low")["params"]["min_lr_sum"] == 0.125


@pytest.mark.parametrize("bad", BAD_GATES, ids=repr)
@pytest.mark.parametrize("detector", ["grad_share_low", "grad_share_high", "loss_flat"])
def test_a_malformed_gate_is_refused_when_the_file_loads(tmp_path, detector, bad):
    """Every detector that carries the param is checked, the two gated ones and any other (``loss_flat`` here)."""
    path = _file_with(tmp_path, detector, "min_lr_sum", bad)
    with pytest.raises(ValueError, match=r"min_lr_sum must be a finite number >= 0") as err:
        load_thresholds(str(path))
    assert str(path) in str(err.value) and f"detector {detector}" in str(err.value)


@pytest.mark.parametrize("good", GOOD_GATES, ids=repr)
def test_a_gate_the_detectors_accept_loads(tmp_path, good):
    th = load_thresholds(str(_file_with(tmp_path, "grad_share_high", "min_lr_sum", good)))
    assert th.spec("grad_share_high")["params"]["min_lr_sum"] == good


@pytest.mark.parametrize("bad", BAD_GRACE, ids=repr)
@pytest.mark.parametrize("detector", ["gap_growth", "val_far_below_baseline"])
def test_a_malformed_grace_is_refused_when_the_file_loads(tmp_path, detector, bad):
    path = _file_with(tmp_path, detector, "grace_epochs", bad)
    with pytest.raises(ValueError, match=r"grace_epochs must be a whole number of epochs >= 0") as err:
        load_thresholds(str(path))
    assert str(path) in str(err.value) and f"detector {detector}" in str(err.value)


@pytest.mark.parametrize("good", GOOD_GRACE, ids=repr)
def test_a_grace_the_detectors_accept_loads(tmp_path, good):
    th = load_thresholds(str(_file_with(tmp_path, "gap_growth", "grace_epochs", good)))
    assert th.spec("gap_growth")["params"]["grace_epochs"] == good


def test_the_check_uses_the_detectors_own_readers():
    """``check_params`` refuses exactly what the detectors' param readers refuse (``_min_lr_sum``, NT-426;
    ``_grace_epochs``, NT-382), and passes a file whose entries have no params or none of the two."""
    from neural_trade.training import monitor as mon

    for key, reader, bad_values, good_values in (("min_lr_sum", mon._min_lr_sum, BAD_GATES, GOOD_GATES),
                                                 ("grace_epochs", mon._grace_epochs, BAD_GRACE, GOOD_GRACE)):
        for bad in bad_values:
            with pytest.raises(ValueError, match=key):
                reader({key: bad})
            with pytest.raises(ValueError, match=key):
                check_params({"detectors": {"gap_growth": {"params": {key: bad}}}})
        for good in good_values:
            reader({key: good})
            check_params({"detectors": {"gap_growth": {"params": {key: good}}}})
    check_params({"detectors": {"grad_share_low": None, "gap_growth": {"params": None}, "x": {"params": {}}}})
    check_params({})
    check_params({"detectors": None})
    assert set(EPOCH_DETECTORS) >= {"grad_share_low", "grad_share_high", "gap_growth", "val_far_below_baseline"}


def test_a_malformed_file_stops_the_trainer_before_fit(tmp_path):
    """The trainer builds the monitor (``build_monitor``) from ``MONITOR_THRESHOLDS`` before ``fit``: the file is
    refused there, not at the epoch that would have reached the param."""
    path = _file_with(tmp_path, "grad_share_low", "min_lr_sum", -1.0)
    cfg = Config(MONITOR_THRESHOLDS=str(path))                  # the config layer checks only that the file exists
    with pytest.raises(ValueError, match="min_lr_sum"):
        build_monitor(cfg)
    with pytest.raises(ValueError, match="min_lr_sum"):
        TrainingMonitor(None, thresholds_path=str(path))


# ------------------------------------------------------------------------------- the calibration script writes the gate
def _inputs():
    derived = {n: {"threshold": 1.0, "rule": "test", "n_runs": 1, "median": 0.5} for n in ALL_DETECTORS}
    return derived, {}, {"calibration": 1, "control_like": 1, "hygiene": 0}


@pytest.mark.parametrize("gate", [0.125, 0.0, 2e-4])
def test_build_yaml_writes_the_gate_into_both_grad_share_detectors(tmp_path, gate):
    cm = _calibrate_monitor()
    out = tmp_path / "with_gate.yaml"
    cm.build_yaml(*_inputs(), out, min_lr_sum=gate)
    th = load_thresholds(str(out))
    for name in ALL_DETECTORS:
        params = th.spec(name).get("params") or {}
        if name in ("grad_share_low", "grad_share_high"):
            assert params["min_lr_sum"] == gate and math.isfinite(params["min_lr_sum"])
        else:
            assert "min_lr_sum" not in params, name
    assert th.spec("grad_share_low")["params"]["group"] == "trunk"           # the other params are kept
    assert th.spec("grad_share_low")["params"]["core_terms"] == ["point", "dir", "crps", "nll"]


def test_build_yaml_without_a_gate_writes_none(tmp_path):
    cm = _calibrate_monitor()
    out = tmp_path / "no_gate.yaml"
    cm.build_yaml(*_inputs(), out)
    th = load_thresholds(str(out))
    assert all("min_lr_sum" not in (th.spec(n).get("params") or {}) for n in ALL_DETECTORS)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), True])
def test_build_yaml_refuses_a_bad_gate_before_writing(tmp_path, bad):
    cm = _calibrate_monitor()
    out = tmp_path / "bad_gate.yaml"
    with pytest.raises(ValueError, match="--min-lr-sum: detector grad_share_low: min_lr_sum"):
        cm.build_yaml(*_inputs(), out, min_lr_sum=bad)
    assert not out.exists()


def test_the_cli_offers_the_gate(capsys):
    cm = _calibrate_monitor()
    with pytest.raises(SystemExit) as ex:
        cm.main(["--help"])
    assert ex.value.code == 0
    text = capsys.readouterr().out
    assert "--min-lr-sum" in text and "NT-426" in text
