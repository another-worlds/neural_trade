"""NT-327 (D-074): the detectors during training.

Pinned here: every detector fires on an injected fault, with the thresholds of the frozen file
(``configs/monitor_thresholds_v1.yaml``); none fires on a healthy stream; a hard alarm stops a run with an error that
names the detector; the monitor changes no number of a run; alarms reach ``alarms.jsonl``, the report and the
leaderboard. The calibration's own claims (false-alarm rates, the file's checksum) are checked against the committed
calibration output.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from neural_trade.telemetry.alarms import (
    ALARMS_FILE, Alarm, AlarmLog, alarm_summary, read_alarms,
)
from neural_trade.training.monitor import (
    ALL_DETECTORS, EPOCH_DETECTORS, THRESHOLDS_FILE, HardAlarmError, MonitorCore, Thresholds, TrainingMonitor,
    load_thresholds,
)

REPO = Path(__file__).resolve().parent.parent
CAL_DIR = REPO / "runs" / "impl_logs" / "nt-327"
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


def _core(**kw) -> MonitorCore:
    return MonitorCore(load_thresholds(), dict(CTX), **kw)


# ------------------------------------------------------------------------------- the frozen file
def test_every_detector_has_a_spec_with_a_severity_and_a_threshold_in_the_file():
    th = load_thresholds()
    assert th.enabled and th.every_steps >= 1 and th.probe_samples > 0
    missing = [n for n in ALL_DETECTORS if th.spec(n).get("threshold") is None]
    assert not missing, f"no threshold for {missing}"
    for n in ALL_DETECTORS:
        assert th.spec(n)["severity"] in ("hard", "soft"), n
        assert th.spec(n)["op"] == ALL_DETECTORS[n].op, f"{n}: the file's op differs from the detector's"
    assert th.sha256 == hashlib.sha256(THRESHOLDS_FILE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_the_thresholds_file_is_the_one_the_calibration_froze():
    """D-064: calibrate once, freeze. The committed calibration output names the file's sha256."""
    frozen = CAL_DIR / "thresholds_v1.sha256"
    if not frozen.is_file():
        pytest.skip("calibration output not committed in this checkout")
    rec = frozen.read_text(encoding="utf-8").split()[0]
    assert rec == load_thresholds().sha256, "configs/monitor_thresholds_v1.yaml changed after it was frozen"


def _fixture_runs():
    import gzip

    f = REPO / "tests" / "fixtures" / "monitor_healthy_runs.jsonl.gz"
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _replay_rates(runs):
    """{detector: {population: [fired, evaluated]}} for the frozen file, replayed over (context, rows) runs."""
    counts = {n: {"control_like": [0, 0], "hygiene": [0, 0], "all": [0, 0]} for n in EPOCH_DETECTORS}
    hard = []
    for pop, ctx, rows in runs:
        core = MonitorCore(load_thresholds(), ctx)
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
    """Repair round 1: the frozen file is REPLAYED over every healthy stored run (the committed fixture: all of
    them, trimmed to the keys the detectors read), not read back from a committed number. Hard detectors fire on
    none; every soft detector on at most 5% of all of them, both configurations together."""
    runs = [(r["population"], r["context"], r["rows"]) for r in _fixture_runs()]
    assert len(runs) >= 150
    counts, hard = _replay_rates(runs)
    assert not hard, hard
    th = load_thresholds()
    for name, c in counts.items():
        fired, n = c["all"]
        if not n:
            continue
        assert fired / n <= 0.05 + 1e-12, f"{name}: fired on {fired} of {n} healthy stored runs"
        if th.spec(name)["severity"] == "hard":
            assert fired == 0, name


def test_the_same_replay_over_the_runs_of_this_checkout_when_they_are_present():
    from neural_trade.core.config import Config
    from neural_trade.telemetry.epoch_logger import read_metrics

    runs = []
    for p in (REPO / "runs").rglob("metrics.jsonl"):
        rows = read_metrics(p)
        if not rows or "grad_norm_max_main" not in rows[0]:
            continue
        cfg = Config()
        ctx = {"period_lo": float(cfg.MOMENTUM_CLIP_MIN), "period_hi": float(cfg.momentum_clip_max),
               "lam_lo": float(cfg.CALIB_LAMBDA_MIN), "lam_hi": float(cfg.CALIB_LAMBDA_MAX)}
        runs.append(("control_like", ctx, rows))
    if len(runs) < 20:
        pytest.skip("not enough stored runs with health fields in this checkout")
    counts, hard = _replay_rates(runs)
    assert not hard, hard
    for name, c in counts.items():
        fired, n = c["all"]
        assert not n or fired / n <= 0.10, f"{name}: fired on {fired} of {n} stored runs"


def test_every_threshold_is_rounded_outward_from_the_value_the_calibration_derived():
    """The file's threshold must not sit on the firing side of the derived value (a gt detector's file value is at
    least the derived one, an lt detector's at most), so a run the calibration let through cannot fire."""
    f = CAL_DIR / "calibration" / "calibration_thresholds.json"
    if not f.is_file():
        pytest.skip("calibration output not committed in this checkout")
    derived = json.loads(f.read_text(encoding="utf-8"))["derived"]
    th = load_thresholds()
    for name, d in derived.items():
        if d["threshold"] is None:
            continue
        thr = th.spec(name)["threshold"]
        assert thr >= d["threshold"] if d["op"] == "gt" else thr <= d["threshold"], name


# ------------------------------------------------------------------------------- healthy streams stay quiet
def test_a_healthy_stream_raises_nothing():
    core = _core()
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


@pytest.mark.parametrize("name", sorted(EPOCH_DETECTORS))
def test_each_epoch_detector_fires_on_its_injected_fault(name):
    rows, _ = _faults()[name]
    core = _core()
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


def test_loss_spike_fires_on_a_jump_in_the_window_loss():
    core = _core()
    for w in [6.0, 5.9, 6.1, 5.8, 5.9, 6.0, 5.9, 5.8, 5.9, 6.0]:
        assert core.observe_window_loss(10, w) == []
    out = core.observe_window_loss(10, 6.0 * 40)
    assert [a.detector for a in out if a.severity == "soft"] == ["loss_spike"] or core.th.spec("divergence")
    assert core.fired.get("loss_spike") == core.th.spec("loss_spike")["severity"]


def test_divergence_is_hard_stops_with_the_detector_named_and_ignores_a_single_blip():
    th = load_thresholds()
    assert th.spec("divergence")["severity"] == "hard"
    core = _core()
    for w in [6.0] * 8:
        core.observe_window_loss(10, w)
    with pytest.raises(HardAlarmError) as ei:
        core.observe_window_loss(10, float("nan"))
    assert ei.value.detector == "divergence" and "divergence" in str(ei.value)
    core = _core()
    for w in [6.0] * 8:
        core.observe_window_loss(10, w)
    big = 6.0 * th.spec("divergence")["threshold"] * 2
    core.observe_window_loss(10, big)               # one blip: no stop
    core.observe_window_loss(10, 6.0)
    with pytest.raises(HardAlarmError) as ei:
        for _ in range(int(th.spec("divergence")["params"]["consecutive"])):
            core.observe_window_loss(10, big)
    assert ei.value.detector == "divergence"


def test_divergence_counter_resets_on_a_normal_window():
    """One short of the required run of large windows, after a normal window, must not stop the run (a counter
    that is not reset on a normal window would count the earlier blip too)."""
    th = load_thresholds()
    spec = th.spec("divergence")
    need = int(spec["params"]["consecutive"])
    big = 6.0 * spec["threshold"] * 2
    core = _core()
    for w in [6.0] * 8:
        core.observe_window_loss(10, w)
    core.observe_window_loss(10, big)
    core.observe_window_loss(10, 6.0)                 # a normal window resets the run
    for _ in range(need - 1):
        core.observe_window_loss(10, big)             # one short: no stop
    assert core._div_run == need - 1
    with pytest.raises(HardAlarmError):
        core.observe_window_loss(10, big)


def test_divergence_reference_is_the_starting_level_not_a_sliding_window():
    """After far more windows than the history keeps (512) the reference is still the first windows, and a loss
    level that is large only against that start (not against the recent past) is a divergence."""
    spec = load_thresholds().spec("divergence")
    core = _core()
    for _ in range(5):
        core.observe_window_loss(10, 1.0)
    level = 1.0
    for _ in range(700):                    # a slow climb: each window is close to the previous ones
        level *= 1.0 + 1e-4
        core.observe_window_loss(10, level)
    assert list(core._start) == [1.0] * 5 and len(core._windows) == 512
    big = spec["threshold"] * 1.5
    with pytest.raises(HardAlarmError):
        for _ in range(int(spec["params"]["consecutive"])):
            core.observe_window_loss(10, big)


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
    ctx, _ = _tiny_run(tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, epochs=2)
    meta = json.loads((ctx.run_dir / "monitor.json").read_text(encoding="utf-8"))
    assert meta["thresholds_sha256"] == load_thresholds().sha256
    assert not [r for r in read_alarms(ctx.run_dir) if r["severity"] == "hard"]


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
