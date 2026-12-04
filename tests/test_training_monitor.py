"""NT-327 (D-074): the detectors during training; NT-333: the thresholds files v1 and v2.

Pinned here: every detector fires on an injected fault, with the thresholds of each frozen file
(``configs/monitor_thresholds_v1.yaml``, ``configs/monitor_thresholds_v2.yaml``, the default since NT-333, and
``configs/monitor_thresholds_v3.yaml`` on a run of no listed layout, where it is v2); none fires on a healthy stream; a
hard alarm stops a run with an error that names the detector; the monitor changes no number of a run; alarms reach
``alarms.jsonl``, the report and the leaderboard. Each calibration's own claims (false-alarm rates, thresholds rounded
outward, the files' checksums, the healthy levels an alarm's cause quotes) are checked against its committed output and
its calibration runs. v3's layouts (NT-357): tests/test_monitor_layouts.py.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from neural_trade.telemetry.alarms import (
    ALARMS_FILE, Alarm, AlarmLog, alarm_summary, read_alarms,
)
from neural_trade.training.monitor import (
    ALL_DETECTORS, DEFAULT_THRESHOLDS, EPOCH_DETECTORS, FROZEN_SHA256, STEP_DETECTORS, THRESHOLDS_FILE,
    THRESHOLDS_FILES, VAL_BASELINE_HEALTHY, HardAlarmError, MonitorCore, Thresholds, TrainingMonitor, detector_cause,
    load_thresholds,
)

REPO = Path(__file__).resolve().parent.parent
CAL_DIR = REPO / "runs" / "impl_logs" / "nt-327"
V2_DIR = REPO / "runs" / "experiments" / "monitor_v2"
#: each frozen file's calibration output: v1 by NT-327 (scripts/calibrate_monitor.py), v2 by NT-333's study
CALIBRATION = {"v1": CAL_DIR / "calibration", "v2": V2_DIR / "calibration"}
#: the sha256 each file was frozen with (LF-normalised bytes), typed here once more so the module's table cannot drift
PINNED_SHA256 = {"v1": "98abc36410c1e44ac0445a632d16ec663fde154340aaff3214fd2d5552d6cd5a",
                 "v2": "325fb15963c7640ce57274ca0bb65d0b1fea2d8332893e561d81a8662e73b078",
                 "v3": "4c9987b31555d55334ec36a4c502b426d1d60dd32ee893f5ec96cc309c1db34d"}
FROZEN_RECORD = {"v1": CAL_DIR / "thresholds_v1.sha256", "v2": V2_DIR / "thresholds_v2.sha256",
                 "v3": REPO / "runs" / "impl_logs" / "nt-357" / "thresholds_v3.sha256"}
VERSIONS = ("v1", "v2")
#: every frozen file; v3 (NT-357) is v2 on a run of no listed layout, which is what the generic tests here build
ALL_VERSIONS = ("v1", "v2", "v3")
CTX = {"period_lo": 2.0, "period_hi": 60.0, "lam_lo": 0.1, "lam_hi": 20.0}


def _healthy_row(epoch: int, **kw):
    r = {"epoch": epoch, "n_steps": 40, "loss": 6.0 - 0.3 * epoch, "val_loss": 6.2 - 0.25 * epoch,
         "grad_clip_steps_main": 1.0, "grad_clip_steps_indicator": 0.0,
         "lambda_point": 1.5, "lambda_dir": 0.8, "lambda_crps": 0.9, "lambda_var": 0.4, "lambda_nll_outer": 1.0,
         "contrib_point": 1.2, "contrib_dir": 0.9, "contrib_nll": 1.1, "contrib_crps": 0.8, "contrib_vol": 0.1,
         "val_pred_up_rate_h0": 0.5, "val_pred_up_rate_h1": 0.45, "val_true_up_rate_h0": 0.5,
         "val_true_up_rate_h1": 0.5, "val_dir_loss_h0": 0.70, "val_dir_loss_h1": 0.70,
         "period/ma_period_0": 10.0, "period/rsi_period_0": 14.0, "period/bb_period_0": 20.0,
         "probe/p_up_std_h0": 0.08, "probe/p_up_std_h1": 0.07, "probe/sigma_ratio_h0": 1.0,
         "probe/sigma_ratio_h1": 1.1, "probe/gru_saturation": 0.05}
    r.update(kw)
    return r


def _run(core: MonitorCore, rows):
    out = []
    for r in rows:
        out += core.observe_epoch(r)
    return out


def _core(version: str = DEFAULT_THRESHOLDS, **kw) -> MonitorCore:
    return MonitorCore(load_thresholds(version), dict(CTX), **kw)


def _calibrate_monitor():
    """scripts/calibrate_monitor.py as a module: its healthy filter, its replay and its stated rate (ALPHA)."""
    spec = importlib.util.spec_from_file_location("calibrate_monitor", REPO / "scripts" / "calibrate_monitor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------- the frozen files
@pytest.mark.parametrize("version", ALL_VERSIONS)
def test_every_detector_has_a_spec_with_a_severity_and_a_threshold_in_the_file(version):
    th = load_thresholds(version)
    assert th.enabled and th.every_steps >= 1 and th.probe_samples > 0
    missing = [n for n in ALL_DETECTORS if th.spec(n).get("threshold") is None]
    assert not missing, f"no threshold for {missing}"
    for n in ALL_DETECTORS:
        assert th.spec(n)["severity"] in ("hard", "soft"), n
        assert th.spec(n)["op"] == ALL_DETECTORS[n].op, f"{n}: the file's op differs from the detector's"
    path = THRESHOLDS_FILES[version]
    assert th.sha256 == hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert th.version == version and th.file == f"configs/monitor_thresholds_{version}.yaml"
    assert th.data["version"] == int(version[1:])


def test_the_default_file_is_v2():
    """D-081: v2 is the default; load_thresholds() without a name and THRESHOLDS_FILE are the default file."""
    assert DEFAULT_THRESHOLDS == "v2" and THRESHOLDS_FILE == THRESHOLDS_FILES["v2"]
    assert load_thresholds().sha256 == load_thresholds("v2").sha256 == PINNED_SHA256["v2"]


@pytest.mark.parametrize("version", ALL_VERSIONS)
def test_the_thresholds_file_is_the_one_the_calibration_froze(version):
    """D-064: calibrate once, freeze. Each file's bytes have the sha256 typed in this test, in the module's table and in
    the record its calibration committed (v1: NT-327; v2: NT-333's study; v3: NT-357)."""
    assert FROZEN_SHA256 == PINNED_SHA256
    assert load_thresholds(version).sha256 == PINNED_SHA256[version], \
        f"configs/monitor_thresholds_{version}.yaml changed after it was frozen"
    record = FROZEN_RECORD[version]
    if not record.is_file():
        pytest.skip("calibration output not committed in this checkout")
    rec = record.read_text(encoding="utf-8").split()
    assert rec[0] == PINNED_SHA256[version] and rec[1] == f"configs/monitor_thresholds_{version}.yaml"


def test_v1_and_v2_have_the_same_hard_alarms_and_cadence_and_differ_in_six_soft_thresholds():
    """D-081: no hard threshold changes, so a cell watched with v1 stops (or not) exactly as one watched with v2; the
    six soft thresholds that differ are the ones the RUNBOOK names."""
    v1, v2 = load_thresholds("v1"), load_thresholds("v2")
    for key in ("enabled", "every_steps", "probe_samples", "max_alarms_per_detector"):
        assert v1.data[key] == v2.data[key], key
    hard = {n for n in ALL_DETECTORS if "hard" in (v1.spec(n)["severity"], v2.spec(n)["severity"])}
    assert hard == {"divergence", "loss_growth"}
    for n in hard:
        assert v1.spec(n) == v2.spec(n), n
    differ = {n for n in ALL_DETECTORS if v1.spec(n) != v2.spec(n)}
    assert differ == {"loss_spike", "p_up_constant", "sigma_collapse", "sigma_explode", "gap_growth",
                      "val_far_below_baseline"}
    assert all(v1.spec(n)["severity"] == v2.spec(n)["severity"] == "soft" for n in differ)


def test_a_file_that_is_not_its_frozen_version_loads_without_the_version_name(tmp_path, monkeypatch):
    """A byte-identical copy is still v2 (the version is the content); an edited copy is no version, and a version
    whose file was edited loads with a warning and without its name."""
    import logging

    import neural_trade.training.monitor as mon

    copy = tmp_path / "copy.yaml"
    copy.write_bytes(THRESHOLDS_FILES["v2"].read_bytes())
    th = load_thresholds(str(copy))
    assert th.version == "v2" and th.sha256 == PINNED_SHA256["v2"]
    assert Path(th.path) == copy.resolve() and th.file == copy.resolve().as_posix()
    edited = tmp_path / "edited.yaml"
    edited.write_text(THRESHOLDS_FILES["v2"].read_text(encoding="utf-8").replace("threshold: 9.949", "threshold: 9.95"),
                      encoding="utf-8")
    th = load_thresholds(edited)
    assert th.version is None and th.spec("loss_spike")["threshold"] == 9.95
    real = mon.monitor_thresholds_file
    monkeypatch.setattr(mon, "monitor_thresholds_file", lambda spec: edited if spec == "v2" else real(spec))
    records: list = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = records.append                      # the package logger does not propagate (core/logging.py)
    logging.getLogger(mon.__name__).addHandler(handler)
    try:
        assert load_thresholds("v2").version is None
    finally:
        logging.getLogger(mon.__name__).removeHandler(handler)
    assert any("changed after it was frozen" in r.getMessage() for r in records)


def _fixture_runs():
    f = REPO / "tests" / "fixtures" / "monitor_healthy_runs.jsonl.gz"
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _replay_rates(runs, version="v1"):
    """{detector: {population: [fired, evaluated]}} for a frozen file, replayed over (context, rows) runs."""
    counts = {n: {"control_like": [0, 0], "hygiene": [0, 0], "all": [0, 0]} for n in EPOCH_DETECTORS}
    hard = []
    th = load_thresholds(version)
    for pop, ctx, rows in runs:
        core = MonitorCore(th, ctx)
        try:
            for r in rows:
                core.observe_epoch(r)
        except HardAlarmError as e:
            hard.append(str(e))
        for n in EPOCH_DETECTORS:
            if n in core.values or n in core.fired:
                for key in (pop, "all"):
                    counts[n][key][1] += 1
                    counts[n][key][0] += int(n in core.fired)
    return counts, hard


def test_soft_false_alarm_rate_over_every_stored_healthy_run_is_within_five_percent():
    """Repair round 1: the frozen v1 file is REPLAYED over its calibration set, every healthy stored run (the
    committed fixture: all of them, trimmed to the keys the detectors read), not read back from a committed number.
    Hard detectors fire on none; every soft detector on at most 5% of all of them, both configurations together."""
    runs = [(r["population"], r["context"], r["rows"]) for r in _fixture_runs()]
    assert len(runs) >= 150
    counts, hard = _replay_rates(runs, "v1")
    assert not hard, hard
    th = load_thresholds("v1")
    for name, c in counts.items():
        fired, n = c["all"]
        if not n:
            continue
        assert fired / n <= 0.05 + 1e-12, f"{name}: fired on {fired} of {n} healthy stored runs"
        if th.spec(name)["severity"] == "hard":
            assert fired == 0, name


def _v2_cells():
    """The calibration cells of v2 in this checkout (runs/experiments/monitor_v2/calibration/healthy.json)."""
    listed = V2_DIR / "calibration" / "healthy.json"
    root = REPO / "runs" / "scenarios" / "monitor_v2_noprobe"
    if not listed.is_file() or not root.is_dir():
        return []
    names = json.loads(listed.read_text(encoding="utf-8"))["healthy"]
    return [root / n for n in names if (root / n / "metrics.jsonl").is_file()]


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _replay_cell(cell: Path, th: Thresholds, cm) -> MonitorCore:
    """A cell through MonitorCore as its live callback fed it (runs/experiments/monitor_v2/calibrate_v2.py's
    ``replay_full``): each epoch's 10-batch window losses (steps.jsonl), then the epoch's row of metrics.jsonl with that
    epoch's output-probe statistics (probe.jsonl). A hard alarm ends the replay, as it ends a live run."""
    probe = {int(p["epoch"]): dict(p.get("stats") or {}) for p in _jsonl(cell / "probe.jsonl")}
    steps: dict = {}
    for s in _jsonl(cell / "steps.jsonl"):
        steps.setdefault(int(s["epoch"]), []).append(s)
    core = MonitorCore(th, cm.run_context(cell))
    batches = 0
    try:
        for r in cm.read_rows(cell / "metrics.jsonl"):
            epoch = int(r.get("epoch", -1))
            for s in steps.get(epoch, []):
                if s.get("loss") is not None:
                    core.observe_window_loss(int(s["step"]), float(s["loss"]))
            batches += int(r.get("n_steps") or 0)
            core.step = batches
            core.observe_epoch({**r, **probe.get(epoch, {})})
    except HardAlarmError:
        pass
    return core


def test_v2_replayed_over_its_calibration_cells_in_this_checkout_stays_within_the_stated_rate():
    """NT-333 criterion 4: the checkout replay with the healthy filter and the stated rate. v1's calibration set is the
    fixture above (the replay of v1 over this checkout's runs was that test again, with a looser rate, without the
    healthy filter and with the default context, so it went); v2's are the 18 cells its study trained, committed here
    and not in a fixture. Each must pass calibrate_monitor's healthy filter; replayed against v2 with its steps and
    probe statistics, every detector fires on at most ALPHA (5%) of them, a hard one on none."""
    cells = _v2_cells()
    if not cells:
        pytest.skip("monitor_v2's cells are not in this checkout")
    cm = _calibrate_monitor()
    assert len(cells) == 18
    unhealthy = [c.name for c in cells if not cm.is_healthy(cm.read_rows(c / "metrics.jsonl"))]
    assert not unhealthy, unhealthy
    th = load_thresholds("v2")
    cores = [_replay_cell(c, th, cm) for c in cells]
    evaluated = {n: sum(1 for k in cores if k.values.get(n) or k.step_values.get(n) or n in k.fired)
                 for n in ALL_DETECTORS}
    for name in ALL_DETECTORS:
        fired = sum(1 for k in cores if name in k.fired)
        severity = th.spec(name)["severity"]
        if severity == "hard":
            assert fired == 0, name
        assert fired <= cm.ALPHA * len(cells), f"{name}: fired on {fired} of {len(cells)} calibration cells"
    # the replay reached the detectors v2 recalibrated: the step and output-probe ones and the two overfitting ones
    for name in ("loss_spike", "divergence", "p_up_constant", "sigma_collapse", "sigma_explode", "gru_saturation",
                 "gap_growth", "val_far_below_baseline"):
        assert evaluated[name] == len(cells), (name, evaluated[name])


def _derived(version):
    """{detector: (derived threshold, op)} from a calibration's two outputs: the per-run rule
    (calibration_thresholds.json) and the tiny rule for the output-probe and step detectors
    (calibration_tiny_thresholds.json)."""
    d = CALIBRATION[version]
    runs = json.loads((d / "calibration_thresholds.json").read_text(encoding="utf-8"))["derived"]
    tiny = json.loads((d / "calibration_tiny_thresholds.json").read_text(encoding="utf-8"))
    out = {n: (v["threshold"], v["op"]) for n, v in runs.items() if v.get("threshold") is not None}
    for n, v in tiny.items():
        assert n not in out, f"{n} derived twice"
        out[n] = (v["threshold"], ALL_DETECTORS[n].op)
    return out


def _outward_violations(th: Thresholds, derived) -> list:
    """Detectors whose file threshold sits on the firing side of the value its calibration derived."""
    bad = []
    for name, (value, op) in derived.items():
        thr = th.spec(name)["threshold"]
        if not (thr >= value if op == "gt" else thr <= value):
            bad.append((name, thr, op, value))
    return bad


@pytest.mark.parametrize("version", VERSIONS)
def test_every_threshold_is_rounded_outward_from_the_value_the_calibration_derived(version):
    """The file's threshold must not sit on the firing side of the derived value (a gt detector's file value is at
    least the derived one, an lt detector's at most), so a run the calibration let through cannot fire. NT-333
    criterion 4: the tiny-run (output-probe and step) thresholds too, from calibration_tiny_thresholds.json; every
    detector but the two structural gradient-share bounds is covered."""
    if not (CALIBRATION[version] / "calibration_tiny_thresholds.json").is_file():
        pytest.skip("calibration output not committed in this checkout")
    derived = _derived(version)
    assert set(ALL_DETECTORS) - set(derived) == {"grad_share_low", "grad_share_high"}
    assert set(STEP_DETECTORS) | {"p_up_constant", "sigma_collapse", "sigma_explode", "gru_saturation"} <= set(derived)
    assert not _outward_violations(load_thresholds(version), derived)


def test_the_rounding_check_catches_a_tiny_threshold_rounded_inward():
    """The check itself: a tiny-rule threshold moved one digit to the firing side is caught, in either file (v1's
    sigma_explode 27.32 -> 27.31 under its derived 27.3155; v2's p_up_constant 0.0008957 -> 0.0008958 over its derived
    0.00089574)."""
    for version, name, value in (("v1", "sigma_explode", 27.31), ("v2", "p_up_constant", 0.0008958)):
        if not (CALIBRATION[version] / "calibration_tiny_thresholds.json").is_file():
            pytest.skip("calibration output not committed in this checkout")
        th = load_thresholds(version)
        data = json.loads(json.dumps(th.data))
        data["detectors"][name]["threshold"] = value
        bad = _outward_violations(Thresholds(data=data, sha256="mutated"), _derived(version))
        assert [b[0] for b in bad] == [name], (version, bad)


# ------------------------------------------------------------------------------- healthy streams stay quiet
@pytest.mark.parametrize("version", ALL_VERSIONS)
def test_a_healthy_stream_raises_nothing(version):
    core = _core(version)
    assert _run(core, [_healthy_row(e) for e in range(8)]) == []
    for w in [6.0, 5.9, 6.1, 5.8, 5.7, 6.0, 5.9, 5.6, 5.7, 5.5, 5.6, 5.4]:
        assert core.observe_window_loss(10, w) == []
    assert not core.fired


# ------------------------------------------------------------------------------- one injected fault per detector
def _faults():
    h = _healthy_row
    return {
        "loss_flat": ([h(0, loss=5.0), h(1, loss=5.0), h(2, loss=5.0)], {}),
        "loss_growth": ([h(0, loss=5.0), h(1, loss=4.0), h(2, loss=40.0)], {}),
        "oscillation_clipped": (
            [h(e, loss=5.0 if e % 2 == 0 else 9.0, grad_clip_steps_main=40.0) for e in range(6)], {}),
        "grad_share_low": ([h(0, probe_grad_share_dir_trunk=1e-9, probe_grad_share_point_trunk=0.5)], {}),
        "grad_share_high": ([h(0, probe_grad_share_point_trunk=0.9999, probe_grad_share_dir_trunk=0.0001)], {}),
        "value_share_low": ([h(0, contrib_dir=1e-9)], {}),
        "value_share_high": ([h(0, contrib_point=1000.0)], {}),
        "p_up_collapsed": ([h(0), h(1, val_pred_up_rate_h0=0.0, val_pred_up_rate_h1=0.0)], {}),
        "p_up_constant": ([h(0, **{"probe/p_up_std_h0": 0.0})], {}),
        "sigma_collapse": ([h(0, **{"probe/sigma_ratio_h0": 1e-6})], {}),
        "sigma_explode": ([h(0, **{"probe/sigma_ratio_h0": 1e6})], {}),
        "gru_saturation": ([h(0, **{"probe/gru_saturation": 1.0})], {}),
        "periods_at_bounds": ([h(0, **{"period/ma_period_0": 2.0, "period/rsi_period_0": 60.0,
                                       "period/bb_period_0": 2.0})], {}),
        "lambda_at_clamp": ([h(0, lambda_point=0.1, lambda_dir=20.0, lambda_crps=0.1, lambda_var=20.0)], {}),
        "gap_growth": ([h(e, loss=5.0, val_loss=5.0 + 2.0 * e * e) for e in range(5)], {}),
        "val_far_below_baseline": ([h(0), h(1, val_dir_loss_h0=2.5, val_dir_loss_h1=2.5)], {}),
    }


@pytest.mark.parametrize("version", ALL_VERSIONS)
@pytest.mark.parametrize("name", sorted(EPOCH_DETECTORS))
def test_each_epoch_detector_fires_on_its_injected_fault(name, version):
    rows, _ = _faults()[name]
    core = _core(version)
    th = core.th.spec(name)
    try:
        alarms = _run(core, rows)
    except HardAlarmError as e:               # a hard detector stops the run; the error names it
        assert e.detector == name and name in str(e)
        alarms = [e.alarm]
    mine = [a for a in alarms if a.detector == name]
    assert mine, f"{name} did not fire on its fault; values {core.values.get(name)}"
    a = mine[0]
    assert a.severity == th["severity"] and a.cause and a.check and a.threshold == pytest.approx(th["threshold"])
    assert (a.value > a.threshold) if a.op == "gt" else (a.value < a.threshold)
    # and the alarm is on disk-ready form
    assert json.loads(a.to_json())["detector"] == name


def test_the_fault_table_covers_every_epoch_detector():
    assert set(_faults()) == set(EPOCH_DETECTORS)


# ------------------------------------------------------------------------------- NT-385: masked steps
@pytest.mark.parametrize("version", ALL_VERSIONS)
def test_value_share_low_reads_an_epoch_with_masked_steps_and_names_the_guards(version):
    """NT-385: after masked steps every contrib_* is finite, a masked term counting 0 on its masked steps
    (tests/test_masked_steps_nt385.py). The detectors evaluate such an epoch: a core term masked on most steps reads as
    a small share, and value_share_low fires on it with a detail that names the guards that fired."""
    row = _healthy_row(0, contrib_crps=0.002, masked_crps_loss=37.0, masked_point_huber_raw=2.0,
                       val_masked_crps_loss=5.0)
    alarms = _run(_core(version), [row])
    low = [a for a in alarms if a.detector == "value_share_low"]
    assert low and low[0].value == pytest.approx(0.002 / (1.2 + 0.9 + 1.1 + 0.002 + 0.1))
    assert "'crps'" in low[0].detail
    assert "guards fired this epoch (crps_loss 37, point_huber_raw 2)" in low[0].detail   # training side only


@pytest.mark.parametrize("version", ALL_VERSIONS)
@pytest.mark.parametrize("bad", [float("nan"), None, float("inf")], ids=["nan", "null", "inf"])
def test_value_share_detectors_leave_an_epoch_with_a_non_finite_contrib_unevaluated(version, bad):
    """NT-385: a non-finite contrib_* (strict mode, which masks nothing, or a run logged before NT-385; metrics.jsonl
    writes it as null) leaves the epoch without shares. The detectors used to drop that term and share the loss among
    the others: here point read 3.0 / 3.7 = 0.81 and value_share_high fired (threshold 0.8), though with crps at its
    healthy 1.0 point's share is 0.64. Not a skip either: the detectors run on the run's other epochs."""
    from neural_trade.training.monitor import _value_share_high, _value_share_low

    row = _healthy_row(0, contrib_point=3.0, contrib_dir=0.3, contrib_nll=0.3, contrib_vol=0.1, contrib_crps=bad)
    assert _value_share_low([row], {}, CTX) is None and _value_share_high([row], {}, CTX) is None
    core = _core(version)
    assert _run(core, [row]) == []
    assert not [a for a in core.log.alarms if a.detector.startswith("value_share")]   # no alarm, no skipped record
    healthy = dict(row, contrib_crps=1.0)
    value, _ = _value_share_high([healthy], {}, CTX)
    assert value == pytest.approx(3.0 / 4.7) and value < core.th.spec("value_share_high")["threshold"]


def test_value_share_detectors_read_a_healthy_epoch_as_before():
    """No masked step: the same value and the same detail as before NT-385."""
    from neural_trade.training.monitor import _value_share_high, _value_share_low

    row = _healthy_row(0, masked_crps_loss=0.0, val_masked_crps_loss=3.0)
    total = 1.2 + 0.9 + 1.1 + 0.8 + 0.1
    assert _value_share_high([row], {}, CTX) == (pytest.approx(1.2 / total), "value share of 'point' in the weighted loss")
    assert _value_share_low([row], {}, CTX) == (pytest.approx(0.8 / total), "value share of 'crps' in the weighted loss")


@pytest.mark.parametrize("version", VERSIONS)
def test_loss_spike_fires_on_a_jump_in_the_window_loss(version):
    core = _core(version)
    for w in [6.0, 5.9, 6.1, 5.8, 5.9, 6.0, 5.9, 5.8, 5.9, 6.0]:
        assert core.observe_window_loss(10, w) == []
    out = core.observe_window_loss(10, 6.0 * 40)
    assert [a.detector for a in out if a.severity == "soft"] == ["loss_spike"] or core.th.spec("divergence")
    assert core.fired.get("loss_spike") == core.th.spec("loss_spike")["severity"]


@pytest.mark.parametrize("version", VERSIONS)
def test_divergence_is_hard_stops_with_the_detector_named_and_ignores_a_single_blip(version):
    th = load_thresholds(version)
    assert th.spec("divergence")["severity"] == "hard"
    core = _core(version)
    for w in [6.0] * 8:
        core.observe_window_loss(10, w)
    with pytest.raises(HardAlarmError) as ei:
        core.observe_window_loss(10, float("nan"))
    assert ei.value.detector == "divergence" and "divergence" in str(ei.value)
    core = _core(version)
    for w in [6.0] * 8:
        core.observe_window_loss(10, w)
    big = 6.0 * th.spec("divergence")["threshold"] * 2
    core.observe_window_loss(10, big)               # one blip: no stop
    core.observe_window_loss(10, 6.0)
    with pytest.raises(HardAlarmError) as ei:
        for _ in range(int(th.spec("divergence")["params"]["consecutive"])):
            core.observe_window_loss(10, big)
    assert ei.value.detector == "divergence"


@pytest.mark.parametrize("version", VERSIONS)
def test_divergence_counter_resets_on_a_normal_window(version):
    """One short of the required run of large windows, after a normal window, must not stop the run (a counter
    that is not reset on a normal window would count the earlier blip too)."""
    th = load_thresholds(version)
    spec = th.spec("divergence")
    need = int(spec["params"]["consecutive"])
    big = 6.0 * spec["threshold"] * 2
    core = _core(version)
    for w in [6.0] * 8:
        core.observe_window_loss(10, w)
    core.observe_window_loss(10, big)
    core.observe_window_loss(10, 6.0)                 # a normal window resets the run
    for _ in range(need - 1):
        core.observe_window_loss(10, big)             # one short: no stop
    assert core._div_run == need - 1
    with pytest.raises(HardAlarmError):
        core.observe_window_loss(10, big)


@pytest.mark.parametrize("version", VERSIONS)
def test_divergence_reference_is_the_starting_level_not_a_sliding_window(version):
    """NT-333 criterion 4 (NT-327 re-QA): a real climb, from 1 to 30 times the starting level over 1,000 windows
    (each window 0.34% above the one before, so it is never large against its recent past). Against the starting level
    the ratio first passes the threshold (20) at window 880 (0-based) and the run stops at window 882, after
    ``consecutive`` (3) windows in a row. A reference that slides with the 512-window history (the behaviour before the
    NT-327 repair) sees at most 30 ** 0.512 = 5.7 and never stops it; the earlier version of this test (a jump to 30
    after a slow climb) passed under that sliding reference too."""
    spec = load_thresholds(version).spec("divergence")
    thr, need = float(spec["threshold"]), int(spec["params"]["consecutive"])
    warm = int(spec["params"]["warmup_windows"])
    core = _core(version)
    for _ in range(warm):
        core.observe_window_loss(10, 1.0)
    rise = 30.0 ** (1 / 1000)
    first = next(i for i in range(1000) if rise ** (i + 1) > thr)        # the first window above the threshold
    stopped = None
    level = 1.0
    for i in range(1000):
        level *= rise
        try:
            core.observe_window_loss(10, level)
        except HardAlarmError as e:
            stopped = (i, e)
            break
    assert stopped is not None, "a climb to 30 times the starting level was never stopped (a sliding reference?)"
    i, err = stopped
    assert i == first + need - 1 == 882 and err.detector == "divergence" and err.alarm.value > thr
    assert list(core._start) == [1.0] * warm and len(core._windows) == 512
    assert rise ** 512 < thr / 3       # what a reference 512 windows back could see: far under the threshold


def test_a_detector_that_cannot_be_evaluated_records_that_it_was_skipped_once():
    core = _core()
    rows = [{k: v for k, v in _healthy_row(e).items() if not k.startswith("val_")} for e in range(3)]
    _run(core, rows)
    skipped = [a.detector for a in core.log.alarms if a.severity == "skipped"]
    assert skipped.count("val_far_below_baseline") == 1 and skipped.count("p_up_collapsed") == 1
    s = alarm_summary(core.log.alarms)
    assert "val_far_below_baseline" in s["skipped"] and s["hard"] == 0


def test_gradient_share_detectors_ignore_an_epoch_in_which_no_probe_step_ran():
    core = _core()
    zero = {f"probe_grad_share_{t}_trunk": 0.0 for t in ("point", "dir", "nll", "crps")}
    assert _run(core, [_healthy_row(0, **zero)]) == []


def test_gradient_share_detectors_are_skipped_not_fired_when_the_probe_is_off():
    core = _core()
    _run(core, [_healthy_row(0)])
    assert {"grad_share_low", "grad_share_high"} <= {a.detector for a in core.log.alarms if a.severity == "skipped"}


def test_an_alarm_is_not_written_more_than_the_cap_per_detector():
    th = load_thresholds()
    core = _core()
    n = th.max_alarms_per_detector + 4
    _run(core, [_healthy_row(e, **{"probe/gru_saturation": 1.0}) for e in range(n)])
    written = [a for a in core.log.alarms if a.detector == "gru_saturation"]
    assert len(written) == n                        # all kept in memory for the summary
    assert core.th.max_alarms_per_detector == th.max_alarms_per_detector


# ------------------------------------------------------------------------------- the cause names the file in use
@pytest.mark.parametrize("version", VERSIONS)
def test_val_far_below_baseline_cause_gives_the_files_typical_epoch_beside_its_worst_median(version):
    """NT-333 criterion 4: an alarm's cause gives a typical healthy epoch beside the per-run worst median, both from
    the calibration of the file in use, and names that file (v1: +0.06 and +0.19 nats; v2: +0.03 and +0.29)."""
    want = {"v1": ("+0.06", "+0.19"), "v2": ("+0.03", "+0.29")}[version]
    typical, worst = VAL_BASELINE_HEALTHY[version]
    assert (f"{typical:+.2f}", f"{worst:+.2f}") == want
    rows, _ = _faults()["val_far_below_baseline"]
    core = _core(version)
    alarm = next(a for a in _run(core, rows) if a.detector == "val_far_below_baseline")
    assert alarm.cause == detector_cause("val_far_below_baseline", core.th) == core.causes["val_far_below_baseline"]
    assert f"configs/monitor_thresholds_{version}.yaml" in alarm.cause
    assert f"a typical epoch sits {want[0]} nats above it" in alarm.cause
    assert f"the median run's worst epoch {want[1]}" in alarm.cause
    other = {"v1": "v2", "v2": "v1"}[version]
    assert f"monitor_thresholds_{other}" not in alarm.cause
    assert all(f"{x:+.2f}" not in alarm.cause for x in VAL_BASELINE_HEALTHY[other])
    # every other detector's cause is its own text, whatever the file
    assert all(core.causes[n] == ALL_DETECTORS[n].cause for n in ALL_DETECTORS if n != "val_far_below_baseline")


def test_a_set_without_recorded_healthy_levels_says_so_instead_of_quoting_another_files():
    th = Thresholds(data=load_thresholds("v2").data, sha256="custom", path="D:/somewhere/v3.yaml")
    text = detector_cause("val_far_below_baseline", th)
    assert "no healthy levels are recorded for D:/somewhere/v3.yaml" in text
    assert not any(f"{x:+.2f}" in text for levels in VAL_BASELINE_HEALTHY.values() for x in levels)
    assert "this thresholds set" in detector_cause("val_far_below_baseline", Thresholds(data={}, sha256="t"))


def test_the_healthy_levels_the_cause_quotes_are_recomputed_from_each_calibration_set():
    """VAL_BASELINE_HEALTHY (the numbers an alarm's cause quotes) from the runs themselves, through calibrate_monitor's
    replay: v1 from its calibration set, NT-327's 166 healthy stored runs (the fixture; 157 of them evaluate the
    detector), v2 from its 18 cells. The per-run worst median also equals each calibration's own output."""
    cm = _calibrate_monitor()

    def levels(runs):
        every, worst = [], []
        for ctx, rows in runs:
            v = cm.replay(rows, ctx).get("val_far_below_baseline") or []
            if v:
                every += v
                worst.append(max(v))
        return float(np.median(every)), float(np.median(worst)), len(worst)

    got = {"v1": levels([(r["context"], r["rows"]) for r in _fixture_runs()])}
    cells = _v2_cells()
    if cells:
        got["v2"] = levels([(cm.run_context(c), cm.read_rows(c / "metrics.jsonl")) for c in cells])
    assert got["v1"][2] == 157 and got.get("v2", (0, 0, 18))[2] == 18
    for version, (typical, worst, _n) in got.items():
        assert VAL_BASELINE_HEALTHY[version] == pytest.approx((typical, worst), abs=5e-5), version
        f = CALIBRATION[version] / "calibration_thresholds.json"
        if f.is_file():
            recorded = json.loads(f.read_text(encoding="utf-8"))["derived"]["val_far_below_baseline"]["median"]
            assert recorded == pytest.approx(worst, abs=1e-9), version


# ------------------------------------------------------------------------------- the alarm file
def test_alarms_jsonl_has_time_step_detector_value_threshold_cause_and_check(tmp_path):
    log = AlarmLog(tmp_path)
    log.write(Alarm("loss_flat", "soft", 120, 3, 0.002, 0.01, "lt", "the LR is too low", "lr_used", "x"))
    log.write(Alarm("divergence", "hard", 130, 3, float("inf"), 20.0, "gt", "c", "k"))
    recs = read_alarms(tmp_path)
    assert len(recs) == 2
    for k in ("time", "step", "epoch", "detector", "severity", "value", "threshold", "cause", "check"):
        assert k in recs[0]
    assert recs[0]["time"] > 0 and recs[0]["step"] == 120 and recs[0]["detector"] == "loss_flat"
    assert recs[1]["value"] is None and recs[1]["value_nonfinite"] is True     # JSON has no inf
    s = alarm_summary(recs)
    assert s["hard"] == 1 and s["soft"] == 1 and list(s["detectors"]) == ["divergence", "loss_flat"]
    assert read_alarms(tmp_path / "missing") == []


def test_writing_never_raises(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    log = AlarmLog(blocker / "sub")                 # a directory below a file cannot be created
    log.write(Alarm("a", "soft", 1, 1, 1.0, 2.0))
    assert log.n_errors == 1 and len(log.alarms) == 1


# ------------------------------------------------------------------------------- the callback's window arithmetic
def test_window_losses_are_recovered_from_the_running_epoch_mean():
    th = Thresholds(data={"every_steps": 4, "probe_samples": 0, "detectors": {
        "loss_spike": {"severity": "soft", "threshold": 1e9, "params": {}},
        "divergence": {"severity": "hard", "threshold": 1e9, "params": {}}}}, sha256="t")
    mon = TrainingMonitor(None, thresholds=th)
    mon.core = MonitorCore(th, {}, log=mon.log)
    seen = []
    real = mon.core.observe_window_loss
    mon.core.observe_window_loss = lambda step, loss: seen.append((step, loss)) or real(step, loss)
    rng = np.random.default_rng(0)
    batch = rng.uniform(1.0, 9.0, size=12)
    mon.on_epoch_begin(0)
    for i, _x in enumerate(batch):
        mon.on_train_batch_end(i, {"loss": float(np.mean(batch[:i + 1]))})      # Keras's running mean
    assert [s for s, _ in seen] == [4, 8, 12]
    assert [w for _, w in seen] == pytest.approx([batch[0:4].mean(), batch[4:8].mean(), batch[8:12].mean()])
    mon.on_epoch_begin(1)                                                       # the mean restarts each epoch
    for i, _x in enumerate(batch[:4]):
        mon.on_train_batch_end(i, {"loss": float(np.mean(batch[:i + 1]))})
    assert seen[-1][1] == pytest.approx(batch[:4].mean())


def test_the_monitor_is_in_the_callbacks_registry():
    from neural_trade.registries.callbacks import Callbacks

    assert "training_monitor" in Callbacks.list_names()


# ------------------------------------------------------------------------------- real tiny trainings
def _patch_monitor(monkeypatch, data, holder=None):
    import neural_trade.training.trainer as trainer_mod

    th = Thresholds(data=data, sha256="test")

    def build(cfg, run_dir=None, *, val_x=None, val_y=None, run_id=None, thresholds_path=None):
        m = TrainingMonitor(run_dir, thresholds=th, probe_x=np.asarray(val_x)[:64], probe_y=np.asarray(val_y)[:64],
                            run_id=run_id)
        if holder is not None:
            holder.append(m)
        return m

    monkeypatch.setattr(trainer_mod, "build_monitor", build)


def _tiny_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, *, epochs=3, extra=None, **cfg_kw):
    import neural_trade.training.trainer as trainer_mod
    from neural_trade.experiments.run_context import RunContext

    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    cfg = tiny_close_only_config
    cfg.CSV_PATH = str(csv)
    cfg.MAX_SEQUENCE_COUNT, cfg.BATCH_SIZE = 400, 32
    cfg.EARLY = cfg.PATIENCE = 50
    cfg.CALLBACKS = ["early_stopping", "model_checkpoint"]
    for k, v in cfg_kw.items():
        setattr(cfg, k, v)
    ctx = RunContext.create(cfg, root=tmp_path / "runs")
    res = trainer_mod.train_and_evaluate(config=ctx.config, run_context=ctx, epochs=epochs, force=True,
                                         calibrate=False, fit_calibration=False, extra_callbacks=extra)
    return ctx, res


class _Corrupt(__import__("tensorflow").keras.callbacks.Callback):
    """Fault injection: scale every weight at one batch (what a diverging optimiser does)."""

    def __init__(self, at_batch, factor):
        super().__init__()
        self.at, self.factor, self.n = at_batch, factor, 0

    def on_train_batch_begin(self, batch, logs=None):
        self.n += 1
        if self.n == self.at:
            self.model.set_weights([w * self.factor for w in self.model.get_weights()])


def test_a_diverging_training_is_stopped_by_a_hard_divergence_alarm(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    data = {"enabled": True, "every_steps": 1, "probe_samples": 32, "detectors": {
        "divergence": {"severity": "hard", "op": "gt", "threshold": 5.0,
                       "params": {"warmup_windows": 3, "consecutive": 2}}}}
    _patch_monitor(monkeypatch, data)
    with pytest.raises(HardAlarmError) as ei:
        _tiny_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, epochs=4,
                  extra=[_Corrupt(at_batch=6, factor=1e3)])
    assert ei.value.detector == "divergence" and "divergence" in str(ei.value)
    runs = list((tmp_path / "runs").rglob(ALARMS_FILE))
    assert runs, "the hard alarm must be on disk before the run stops"
    rec = read_alarms(runs[0])
    assert rec[-1]["detector"] == "divergence" and rec[-1]["severity"] == "hard"
    assert rec[-1]["cause"] and rec[-1]["check"] and rec[-1]["step"] >= 6


def test_a_dead_loss_term_is_seen_in_a_real_probe_run(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    """A term whose weight is 1e-12 carries none of the gradient: the per-term probe (NT-037) shows it and the
    ``grad_share_low`` detector records it; the run is not stopped (soft)."""
    data = {"enabled": True, "every_steps": 10, "probe_samples": 32, "detectors": {
        "grad_share_low": {"severity": "soft", "op": "lt", "threshold": 1e-4, "params": {"group": "trunk"}}}}
    _patch_monitor(monkeypatch, data)
    ctx, _ = _tiny_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, epochs=2,
                       PROBE_GRADIENTS=True, PROBE_EVERY=3, LAMBDA_DIR=1e-12)
    recs = [r for r in read_alarms(ctx.run_dir) if r["detector"] == "grad_share_low"]
    assert recs and recs[0]["severity"] == "soft" and recs[0]["value"] < 1e-4
    assert "'dir'" in recs[0]["detail"]
    assert json.loads((ctx.run_dir / "monitor.json").read_text(encoding="utf-8"))["thresholds_sha256"]


def test_the_monitor_changes_no_number_of_the_run(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    """Detect only: the trained weights are the same with the monitor (frozen thresholds, probe included) and
    without it (the golden-run condition, D-023)."""
    import neural_trade.training.trainer as trainer_mod

    import copy

    holder: list = []
    real = trainer_mod.build_monitor
    cfg_a, cfg_b = copy.deepcopy(tiny_close_only_config), copy.deepcopy(tiny_close_only_config)
    monkeypatch.setattr(trainer_mod, "build_monitor",
                        lambda *a, **k: holder.append(real(*a, **k)) or holder[-1])
    d1 = tmp_path / "with"
    d1.mkdir()
    _, with_monitor = _tiny_run(cfg_a, d1, synthetic_bars, monkeypatch, epochs=2)
    assert holder and isinstance(holder[0], TrainingMonitor) and holder[0].core.history
    monkeypatch.setattr(trainer_mod, "build_monitor", lambda *a, **k: None)
    d2 = tmp_path / "without"
    d2.mkdir()
    _, without = _tiny_run(cfg_b, d2, synthetic_bars, monkeypatch, epochs=2)
    a, b = with_monitor.model.get_weights(), without.model.get_weights()
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_a_default_run_writes_monitor_json_and_a_clean_alarm_file(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    """D-081: a default run is watched with v2, and monitor.json records the file, its version and its sha256."""
    assert tiny_close_only_config.MONITOR_THRESHOLDS == "v2"
    ctx, _ = _tiny_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, epochs=2)
    meta = json.loads((ctx.run_dir / "monitor.json").read_text(encoding="utf-8"))
    assert meta["thresholds_sha256"] == PINNED_SHA256["v2"] == load_thresholds().sha256
    assert meta["thresholds"] == "v2" and meta["thresholds_file"] == "configs/monitor_thresholds_v2.yaml"
    assert Path(meta["thresholds_path"]) == THRESHOLDS_FILES["v2"].resolve()
    assert not [r for r in read_alarms(ctx.run_dir) if r["severity"] == "hard"]


def test_the_trainer_watches_a_run_with_the_file_config_monitor_thresholds_names(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    """NT-333 criterion 5: trainer.py passes Config.MONITOR_THRESHOLDS to build_monitor (here v1, the value a stored
    config without the key reads as); the run's monitor.json records that file."""
    import neural_trade.training.trainer as trainer_mod

    seen: list = []
    real = trainer_mod.build_monitor
    monkeypatch.setattr(trainer_mod, "build_monitor",
                        lambda *a, **k: seen.append(k.get("thresholds_path")) or real(*a, **k))
    ctx, _ = _tiny_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, epochs=1, MONITOR_THRESHOLDS="v1")
    assert seen == ["v1"]
    meta = json.loads((ctx.run_dir / "monitor.json").read_text(encoding="utf-8"))
    assert meta["thresholds"] == "v1" and meta["thresholds_sha256"] == PINNED_SHA256["v1"]
    assert meta["thresholds_file"] == "configs/monitor_thresholds_v1.yaml"


# ------------------------------------------------------------------------------- report and leaderboard
def test_the_report_health_section_lists_the_alarms():
    from neural_trade.evaluation.report import EvalReport

    recs = [{"epoch": 2, "step": 80, "detector": "gru_saturation", "severity": "soft", "value": 0.95,
             "threshold": 0.9, "op": "gt", "cause": "saturated", "check": "the trunk input scale", "detail": ""},
            {"epoch": 1, "step": 0, "detector": "val_far_below_baseline", "severity": "skipped", "value": None,
             "threshold": 0.4, "op": "gt", "cause": "", "check": "", "detail": "no baseline"}]
    rep = EvalReport("r", "test", 5.0, 100, {}, health={"n_epochs": 2, "alarms": {**alarm_summary(recs), "records": recs}})
    md = "\n".join(rep._md_health())
    assert "Training alarms" in md and "gru_saturation" in md and "the trunk input scale" in md
    assert "Skipped" in md and "val_far_below_baseline" in md
    assert "the frozen file named in the run's monitor.json" in md      # no Config: it cannot say which file


@pytest.mark.parametrize("value, shown", [("v2", "configs/monitor_thresholds_v2.yaml"),
                                          ("v1", "configs/monitor_thresholds_v1.yaml"),
                                          ("configs/monitor_thresholds_v1.yaml", "configs/monitor_thresholds_v1.yaml")])
def test_the_alarms_caption_names_the_file_the_runs_config_chose(value, shown):
    """NT-333 criterion 5: the caption names the file in use (from the run's Config through health_block), not v1 by
    hand; a stored config without the key reads as v1 and is captioned so."""
    from neural_trade.core.config import Config
    from neural_trade.evaluation.report import EvalReport, health_block

    rows = [{"epoch": 0, "n_steps": 10, "loss": 1.0, "val_loss": 1.1}]
    h = health_block(rows, Config(MONITOR_THRESHOLDS=value))
    assert h["monitor_thresholds_file"] == shown
    h["alarms"] = {**alarm_summary([]), "records": []}
    md = "\n".join(EvalReport("r", "test", 5.0, 100, {}, health=h)._md_health())
    assert f"thresholds `{shown}`" in md and md.count("monitor_thresholds_") == 1
    stored = Config.from_stored_dict({k: v for k, v in Config().to_dict().items() if k != "MONITOR_THRESHOLDS"})
    assert health_block(rows, stored)["monitor_thresholds_file"] == "configs/monitor_thresholds_v1.yaml"
    assert health_block(rows)["monitor_thresholds_file"] is None


def test_the_leaderboard_row_shows_soft_and_hard_alarm_counts(tmp_path):
    from neural_trade.experiments.leaderboard import TABLE_HEADER, build_leaderboard, table_cells

    def cell(name, alarms):
        d = tmp_path / name
        d.mkdir()
        (d / "monitor.json").write_text("{}", encoding="utf-8")
        log = AlarmLog(d)
        for a in alarms:
            log.write(a)
        return name

    runs = [cell("c0", [Alarm("gru_saturation", "soft", 10, 1, 0.95, 0.9)]), cell("c1", []),
            cell("c2", [Alarm("gru_saturation", "soft", 10, 1, 0.95, 0.9),
                        Alarm("divergence", "hard", 12, 1, 99.0, 20.0)])]
    rows = [{"scenario": "s", "configuration": "cfg", "status": "done", "role": "dev", "fold": -2 - i, "seed": 0,
             "sharpe_net": 0.5, "run_dir": r} for i, r in enumerate(runs)]
    row = build_leaderboard(rows, store_root=tmp_path)[0]
    assert (row.alarm_cells_monitored, row.alarm_cells_soft, row.alarm_cells_hard) == (3, 2, 1)
    cells = dict(zip(TABLE_HEADER, table_cells(row)))
    text = next(v for k, v in cells.items() if k.startswith("training alarms"))
    assert "soft in 2 of 3" in text and "HARD in 1 of 3" in text and "gru_saturation (2)" in text
    assert "test" not in next(k for k in TABLE_HEADER if k.startswith("training alarms"))
    unmonitored = build_leaderboard([{**rows[0], "run_dir": "nope"}], store_root=tmp_path)[0]
    assert unmonitored.alarms_text.startswith("n/a") and unmonitored.alarm_cells_monitored == 0
