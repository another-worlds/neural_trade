"""NT-357: per-layout thresholds for the two overfitting detectors (``configs/monitor_thresholds_v3.yaml``).

Pinned here:

* v3 is v2 plus ``layout_thresholds`` on ``gap_growth`` and ``val_far_below_baseline``; every other entry, the cadence
  and the switches are v2's, and each such detector's top-level threshold (a run on no listed layout) is v2's value;
* a run's layout comes from its Config: the shipped defaults are the reference layout and NT-333's cells the Binance
  timed one; the fold index, the seed, the learning rate, the epochs and early stopping are not part of a layout; any
  change of the data, its blocks, the window, the horizons, the batch or the shuffling leaves the run on none;
* a detector uses its layout's threshold, else its top-level one; a file without layouts ignores the layout; on every
  healthy stored run of no listed layout v3 fires exactly where v2 does;
* the thresholds follow the pre-registered rule (``runs/impl_logs/nt-357/target.txt``) on the committed runs, and the
  false alarms stay within v1's rule (at most floor(0.05 n)) on NT-333's 18 cells and on every healthy stored
  reference run;
* the injected overfits on the reference layout (``runs/impl_logs/nt-357/inject``: its training block cut to its last
  2,048 windows, 30 epochs, early stopping unable to stop it, pre-registered; and post hoc the same with the windows
  spread across the block and the learning-rate schedule off) fire ``gap_growth`` under v3, live and in the replay,
  where v2 would not; the healthy full-length reference runs fire neither detector under v3. Neither injected run
  fires ``val_far_below_baseline``: the direction head stays within 0.04 nats of the base rate on validation, below
  the healthy runs' worst epochs (target_addendum.txt), and these tests pin that record.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import yaml

from neural_trade.core.config import Config
from neural_trade.telemetry.alarms import read_alarms
from neural_trade.training.monitor import (
    ALL_DETECTORS, FROZEN_SHA256, VAL_BASELINE_HEALTHY_BY_LAYOUT, HardAlarmError, MonitorCore,
    Thresholds, TrainingMonitor, detector_cause, load_thresholds, match_layout,
)

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
NT357 = RUNS / "impl_logs" / "nt-357"
V3_SHA256 = "4c9987b31555d55334ec36a4c502b426d1d60dd32ee893f5ec96cc309c1db34d"
OVERFIT = ("gap_growth", "val_far_below_baseline")
CTX = {"period_lo": 2.0, "period_hi": 60.0, "lam_lo": 0.1, "lam_hi": 20.0}
#: the default network's full-length healthy runs on the reference layout (notebook 01, 2026-12-02)
REFERENCE_NOTEBOOK_RUNS = ("20261202T122410Z-55554c6f-dirty-09778eb4", "20261202T223511Z-0d2047cd-dirty-09778eb4")


def _cm():
    """scripts/calibrate_monitor.py as a module (the replay, the healthy filter and the per-layout rule)."""
    spec = importlib.util.spec_from_file_location("calibrate_monitor", REPO / "scripts" / "calibrate_monitor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _v2_cells():
    listed = RUNS / "experiments" / "monitor_v2" / "calibration" / "healthy.json"
    root = RUNS / "scenarios" / "monitor_v2_noprobe"
    if not listed.is_file() or not root.is_dir():
        return []
    names = json.loads(listed.read_text(encoding="utf-8"))["healthy"]
    return [root / n for n in names if (root / n / "metrics.jsonl").is_file()]


def _replay(run: Path, th: Thresholds, cm) -> MonitorCore:
    core = MonitorCore(th, cm.run_context(run, thresholds=th))
    try:
        for r in cm.read_rows(run / "metrics.jsonl"):
            core.observe_epoch(r)
    except HardAlarmError:
        pass
    return core


def _row(epoch, loss, val_loss, dir_excess=0.0):
    """An epoch row with the keys the two overfitting detectors read (base rate 0.5)."""
    h = math.log(2.0)
    return {"epoch": epoch, "loss": loss, "val_loss": val_loss,
            "val_dir_loss_h0": h + dir_excess, "val_true_up_rate_h0": 0.5,
            "val_dir_loss_h1": h + dir_excess, "val_true_up_rate_h1": 0.5}


# ------------------------------------------------------------------------------- the frozen file
def test_v3_is_frozen_and_its_calibration_record_says_so():
    """D-064: v3's bytes have the sha256 typed here, in the module's table and in its record (written by
    runs/impl_logs/nt-357/calibrate_v3.py, which also checks the file against its rule)."""
    th = load_thresholds("v3")
    assert th.sha256 == FROZEN_SHA256["v3"] == V3_SHA256 and th.version == "v3"
    assert th.file == "configs/monitor_thresholds_v3.yaml" and th.data["version"] == 3
    rec = (NT357 / "thresholds_v3.sha256").read_text(encoding="utf-8").split()
    assert rec[0] == V3_SHA256 and rec[1] == "configs/monitor_thresholds_v3.yaml"


def test_v3_is_v2_plus_layout_thresholds_on_the_two_overfitting_detectors():
    v2, v3 = load_thresholds("v2"), load_thresholds("v3")
    for key in ("enabled", "every_steps", "probe_samples", "max_alarms_per_detector"):
        assert v2.data[key] == v3.data[key], key
    assert list(v3.layouts) == ["reference", "binance_timed"] and not v2.layouts
    for name in ALL_DETECTORS:
        s3 = v3.spec(name)
        by_layout = s3.pop("layout_thresholds", None)
        assert s3 == v2.spec(name), name
        assert (by_layout is not None) == (name in OVERFIT), name
    for name in OVERFIT:
        by_layout = v3.spec(name)["layout_thresholds"]
        assert set(by_layout) == set(v3.layouts)
        # a run on no listed layout keeps the outermost layout value, which is v2's
        assert v3.spec(name)["threshold"] == max(by_layout.values()) == v2.spec(name)["threshold"]
    assert v3.spec("gap_growth", layout="reference")["threshold"] == 0.5
    assert v3.spec("val_far_below_baseline", layout="reference")["threshold"] == 0.25
    assert v3.spec("gap_growth", layout="binance_timed")["threshold"] == 1.868
    assert v3.spec("val_far_below_baseline", layout="binance_timed")["threshold"] == 0.5401


# ------------------------------------------------------------------------------- which layout a run is on
def test_the_shipped_defaults_are_the_reference_layout_and_what_a_layout_leaves_out():
    layouts = load_thresholds("v3").layouts
    assert match_layout(layouts, Config()) == "reference"
    for csv in ("../binance_btcusdt_1min_ccxt.csv", "D:\\data\\binance_btcusdt_1min_ccxt.csv",
                "/mnt/data/binance_btcusdt_1min_ccxt.csv"):
        assert match_layout(layouts, Config(CSV_PATH=csv)) == "reference", csv
    # not part of a layout: a run that overfits because of these is judged against its layout
    for kw in ({"FOLD_INDEX": -3}, {"SEED": 7}, {"LR": 3e-3}, {"EPOCHS": 40, "EARLY": 40}, {"PATIENCE": 9},
               {"MONITOR_MODE": "soft"}, {"MONITOR_THRESHOLDS": "v3"}, {"GRAD_CLIP_NORM": 5.0}):
        assert match_layout(layouts, Config(**kw)) == "reference", kw
    # the data, its blocks, the window, the horizons, the batch, the shuffling: another layout (none listed)
    for kw in ({"MAX_SEQUENCE_COUNT": 2500}, {"N_FOLDS": 10}, {"VAL_FRACTION": 0.1}, {"FOLD_LAYOUT": "timed"},
               {"LOOKBACK": 120}, {"HORIZON_STEPS": [10, 15, 20, 30], "EXTENDED_TREND_PERIODS": [10, 15, 20, 30]},
               {"BATCH_SIZE": 1024}, {"SHUFFLE_BUFFER": 0}, {"CSV_PATH": "Bitcoin_BTCUSDT.csv"},
               {"RESAMPLE_MINUTES": 5}, {"WINDOW_STEP": 2}):
        assert match_layout(layouts, Config(**kw)) is None, kw
    assert match_layout(load_thresholds("v2").layouts, Config()) is None
    assert match_layout(layouts, None) is None


def test_the_binance_cells_are_the_binance_timed_layout_as_a_config_and_as_a_stored_dict():
    cells = _v2_cells()
    if not cells:
        pytest.skip("monitor_v2's cells are not in this checkout")
    layouts = load_thresholds("v3").layouts
    for c in cells:
        assert match_layout(layouts, Config.from_stored_yaml(c / "config.yaml")) == "binance_timed", c.name
        raw = yaml.safe_load((c / "config.yaml").read_text(encoding="utf-8"))
        assert match_layout(layouts, raw) == "binance_timed", c.name


def test_match_layout_compares_by_value():
    lay = {"a": {"CSV_PATH": "x.csv", "TRAIN_MINUTES": 43200, "HORIZON_STEPS": [10, 15], "DATA_END": None,
                 "FLAG": True},
           "b": {"CSV_PATH": "x.csv"}}
    base = {"CSV_PATH": "C:\\d\\x.csv", "TRAIN_MINUTES": 43200.0, "HORIZON_STEPS": (10, 15), "FLAG": True}
    assert match_layout(lay, base) == "a"                       # by file name, 43200 == 43200.0, a tuple, a missing None
    assert match_layout(lay, {**base, "DATA_END": "2026-01-01"}) == "b"     # the first layout that matches wins
    assert match_layout(lay, {**base, "FLAG": 1}) == "b"                    # a bool is not a number
    assert match_layout(lay, {**base, "HORIZON_STEPS": [10, 15, 20]}) == "b"
    assert match_layout(lay, {**base, "CSV_PATH": "x.csv.bak"}) is None
    assert match_layout({"empty": {}}, base) is None                       # a layout with no keys matches nothing
    assert match_layout({}, base) is None


# ------------------------------------------------------------------------------- thresholds follow the layout
def test_a_detector_uses_its_layouts_threshold_and_the_top_level_one_elsewhere():
    """A run whose relative gap grows by 0.6 over 3 epochs and whose direction BCE sits 0.3 nats above the base rate:
    an overfit by the reference layout's thresholds (0.5, 0.25), within the healthy range of the Binance timed layout
    (1.868, 0.5401) and of v2."""
    rows = [_row(e, 6.0, 6.0 * (1.0 + 0.2 * e), dir_excess=0.3) for e in range(5)]
    v2, v3 = load_thresholds("v2"), load_thresholds("v3")
    for th, layout, fires in ((v3, "reference", True), (v3, "binance_timed", False), (v3, None, False),
                              (v3, "no_such_layout", False), (v2, "reference", False)):
        core = MonitorCore(th, {**CTX, "layout": layout})
        alarms = [a for r in rows for a in core.observe_epoch(r)]
        fired = {a.detector for a in alarms}
        assert (set(OVERFIT) <= fired) == fires and (not fired & set(OVERFIT)) == (not fires), (th.version, layout)
        for a in alarms:
            if a.detector in OVERFIT:
                assert a.threshold == th.spec(a.detector, layout="reference")["threshold"] < a.value
                assert "[the threshold of layout 'reference']" in a.detail
            else:                                   # no layout entry: the top-level threshold, the detail as before
                assert "layout" not in a.detail


def test_v3_fires_exactly_where_v2_does_on_every_healthy_stored_run_of_no_listed_layout():
    """The fixture of NT-327's 166 healthy stored runs (other layouts, no config: no layout) replayed with both files."""
    import gzip

    with gzip.open(REPO / "tests" / "fixtures" / "monitor_healthy_runs.jsonl.gz", "rt", encoding="utf-8") as fh:
        runs = [json.loads(line) for line in fh if line.strip()]
    v2, v3 = load_thresholds("v2"), load_thresholds("v3")
    for run in runs:
        fired = []
        for th in (v2, v3):
            core = MonitorCore(th, run["context"])
            try:
                for r in run["rows"]:
                    core.observe_epoch(r)
            except HardAlarmError:
                pass
            fired.append(dict(core.fired))
        assert fired[0] == fired[1], run["run"]


def test_the_val_far_cause_quotes_the_healthy_levels_of_the_runs_layout():
    v3 = load_thresholds("v3")
    ref = detector_cause("val_far_below_baseline", v3, layout="reference")
    assert "configs/monitor_thresholds_v3.yaml on layout 'reference'" in ref
    assert "a typical epoch sits +0.02 nats above it" in ref and "the median run's worst epoch +0.03" in ref
    bt = detector_cause("val_far_below_baseline", v3, layout="binance_timed")
    assert "+0.03 nats above it" in bt and "worst epoch +0.29" in bt
    assert "no healthy levels are recorded for configs/monitor_thresholds_v3.yaml on a run of no listed layout" in \
        detector_cause("val_far_below_baseline", v3, layout=None)
    core = MonitorCore(v3, {**CTX, "layout": "reference"})
    assert core.causes["val_far_below_baseline"] == ref
    assert all(core.causes[n] == ALL_DETECTORS[n].cause for n in ALL_DETECTORS if n != "val_far_below_baseline")


# ------------------------------------------------------------------------------- the rule and the false alarms
def _reference_runs(cm, v3):
    """The reference layout's calibration runs: the healthy stored runs on it at the pre-registration, frozen in
    runs/impl_logs/nt-357/calibration/reference_runs.json (a later run on the layout, the injected one included, does
    not join them). Each is still a healthy run on the layout, and none carries an injected defect."""
    listed = NT357 / "calibration" / "reference_runs.json"
    names = json.loads(listed.read_text(encoding="utf-8"))["runs"]
    runs = [RUNS / n for n in names if (RUNS / n / "metrics.jsonl").is_file()]
    if len(runs) != len(names):
        pytest.skip("the healthy stored reference runs are not in this checkout")
    assert len(runs) == 54
    for r in runs:
        assert cm.run_context(r, thresholds=v3)["layout"] == "reference" and cm.is_healthy(cm.read_rows(r / "metrics.jsonl"))
        assert "injected-overfit" not in json.loads((r / "meta.json").read_text(encoding="utf-8")).get("tags", [])
    return runs


def test_the_per_layout_rule_gives_the_files_layout_thresholds():
    """target.txt's rule on the committed runs: reference = every healthy stored run on the layout at the
    pre-registration (54; the structural bounds bind), binance_timed = NT-333's 18 cells (their worst values bind,
    equal to v2)."""
    cm, v3 = _cm(), load_thresholds("v3")
    cells = _v2_cells()
    if len(cells) != 18:
        pytest.skip("monitor_v2's cells are not in this checkout")
    ref = _reference_runs(cm, v3)
    for layout, runs in (("reference", ref), ("binance_timed", cells)):
        assert all(cm.run_context(r, thresholds=v3)["layout"] == layout for r in runs)
        rule = cm.layout_rule(cm.per_run_worst(runs))
        for name in OVERFIT:
            assert rule[name]["threshold"] == v3.spec(name, layout=layout)["threshold"], (layout, name, rule[name])
    ref_rule = cm.layout_rule(cm.per_run_worst(ref))
    assert all(ref_rule[n]["binds"] == "structural bound" for n in OVERFIT)
    assert ref_rule["gap_growth"]["n_runs"] == 40 and ref_rule["val_far_below_baseline"]["n_runs"] == 44


def test_false_alarms_on_both_layouts_stay_within_v1s_rule():
    """Criterion 2, counted as target.txt says: per detector, the runs that evaluate it and those on which it fires at
    any epoch, replayed with each run's layout; at most floor(0.05 n) on NT-333's 18 cells and on every healthy stored
    reference run."""
    cm, v3 = _cm(), load_thresholds("v3")
    cells = _v2_cells()
    if len(cells) != 18:
        pytest.skip("monitor_v2's cells are not in this checkout")
    for runs in (cells, _reference_runs(cm, v3)):
        cores = [_replay(r, v3, cm) for r in runs]
        for name in OVERFIT:
            evaluated = [c for c in cores if c.values.get(name) or name in c.fired]
            fired = sum(1 for c in evaluated if name in c.fired)
            assert evaluated and fired <= math.floor(cm.ALPHA * len(evaluated)), (name, fired, len(evaluated))


def test_the_reference_levels_the_cause_quotes_are_recomputed_from_the_layouts_runs():
    import numpy as np

    cm, v3 = _cm(), load_thresholds("v3")
    every, worst = [], []
    for r in _reference_runs(cm, v3):
        v = cm.replay(cm.read_rows(r / "metrics.jsonl"), cm.run_context(r)).get("val_far_below_baseline") or []
        if v:
            every += v
            worst.append(max(v))
    assert len(worst) == 44
    assert VAL_BASELINE_HEALTHY_BY_LAYOUT[("v3", "reference")] == pytest.approx(
        (float(np.median(every)), float(np.median(worst))), abs=5e-5)


# ------------------------------------------------------------------------------- the injected overfit (criterion 1)
def _injected_run(name: str) -> Path:
    """The injected run whose id ends with ``name`` (runs/impl_logs/nt-357/inject_overfit.py's --name)."""
    runs = sorted(p.parent for p in (NT357 / "inject").glob(f"*-{name}/injection.json"))
    if not runs:
        pytest.skip(f"the injected run '{name}' is not in this checkout")
    run = runs[0]
    inj = json.loads((run / "injection.json").read_text(encoding="utf-8"))
    assert inj["status"] == "done" and inj["n_train_used"] == 2048 < inj["n_train_full"] and inj["epochs"] == 30
    meta = json.loads((run / "monitor.json").read_text(encoding="utf-8"))
    assert meta["thresholds"] == "v3" and meta["layout"] == "reference"
    assert meta["layout_thresholds"] == {"gap_growth": 0.5, "val_far_below_baseline": 0.25}
    return run


def _live_and_replay(run: Path, cm):
    """{detector: its last live soft alarm} and the v3 and v2 replays of the run's epoch rows."""
    live = {a["detector"]: a for a in read_alarms(run) if a["severity"] == "soft"}
    return live, _replay(run, load_thresholds("v3"), cm), _replay(run, load_thresholds("v2"), cm)


def test_the_healthy_full_length_reference_runs_fire_neither_detector_under_v3():
    """The default network's two full-length notebook runs on the reference layout (16 and 9 epochs, GPU)."""
    cm, v3 = _cm(), load_thresholds("v3")
    for name in REFERENCE_NOTEBOOK_RUNS:
        healthy = RUNS / name
        assert cm.is_healthy(cm.read_rows(healthy / "metrics.jsonl"))
        core = _replay(healthy, v3, cm)
        assert core.layout == "reference" and not set(OVERFIT) & set(core.fired), name
        assert max(core.values["gap_growth"]) < 0.5 / 2 and max(core.values["val_far_below_baseline"]) < 0.25 / 2


def test_the_pre_registered_injected_overfit_fires_gap_growth_but_not_val_far_below_baseline():
    """target.txt's injection (CPU): the reference layout with its training block cut to its last 2,048 windows, 30
    epochs, early stopping unable to stop it. gap_growth fires under v3, live (alarms.jsonl, from epoch 7) and in the
    replay, and v2 would not have fired it. val_far_below_baseline does not fire: the overfit sits in the variance and
    point heads while the direction head stays at the base rate on validation (target_addendum.txt). The pre-registered
    target "both fire" is met for gap_growth only, and this pins that record."""
    cm = _cm()
    run = _injected_run("short2048")
    live, v3_core, v2_core = _live_and_replay(run, cm)
    assert live["gap_growth"]["threshold"] == 0.5 < live["gap_growth"]["value"]
    assert min(a["epoch"] for a in read_alarms(run) if a["detector"] == "gap_growth" and a["severity"] == "soft") == 7
    assert "gap_growth" in v3_core.fired and "gap_growth" not in v2_core.fired
    assert max(v3_core.values["gap_growth"]) < load_thresholds("v2").spec("gap_growth")["threshold"]
    # the miss, as recorded: the direction head stays within 0.015 nats of the base rate
    assert "val_far_below_baseline" not in live and "val_far_below_baseline" not in v3_core.fired
    assert max(v3_core.values["val_far_below_baseline"]) < 0.015


def test_the_post_hoc_injected_overfit_also_fires_gap_growth_only():
    """target_addendum.txt's second injection, designed after the first: the same, with the 2,048 windows spread across
    the training block and PATIENCE 30 (the learning rate kept). The direction head memorises its windows (train gain
    0.29 nats per horizon) yet stays within 0.04 nats of the base rate on validation, below the healthy full-length
    runs' 0.085 and 0.099; gap_growth fires from epoch 27, live and in the replay, and v2 would not."""
    cm = _cm()
    run = _injected_run("spread2048")
    inj = json.loads((run / "injection.json").read_text(encoding="utf-8"))
    assert inj["select"] == "spread" and inj["patience"] == 30
    live, v3_core, v2_core = _live_and_replay(run, cm)
    assert live["gap_growth"]["threshold"] == 0.5 < live["gap_growth"]["value"]
    assert "gap_growth" in v3_core.fired and "gap_growth" not in v2_core.fired
    assert "val_far_below_baseline" not in live and "val_far_below_baseline" not in v3_core.fired
    worst = max(v3_core.values["val_far_below_baseline"])
    healthy = [max(_replay(RUNS / n, load_thresholds("v3"), cm).values["val_far_below_baseline"])
               for n in REFERENCE_NOTEBOOK_RUNS]
    assert worst < 0.04 < min(healthy)


# ------------------------------------------------------------------------------- live: the callback finds the layout
def test_the_live_monitor_records_the_layout_its_config_matches(tiny_close_only_config, tmp_path, synthetic_bars,
                                                                monkeypatch, run_eagerly):
    """The callback matches the model's Config at on_train_begin: monitor.json names the layout and the thresholds it
    gives (an in-memory set whose one layout is this tiny run's data and batch)."""
    import neural_trade.training.trainer as trainer_mod
    from neural_trade.experiments.run_context import RunContext

    data = json.loads(json.dumps(load_thresholds("v3").data))
    data["layouts"] = {"tiny": {"CSV_PATH": "bars.csv", "BATCH_SIZE": 32, "MAX_SEQUENCE_COUNT": 400}}
    data["detectors"]["gap_growth"]["layout_thresholds"] = {"tiny": 123.0}
    th = Thresholds(data=data, sha256="test")
    holder: list = []

    def build(cfg, run_dir=None, *, val_x=None, val_y=None, run_id=None, thresholds_path=None):
        holder.append(TrainingMonitor(run_dir, thresholds=th, run_id=run_id))
        return holder[-1]

    monkeypatch.setattr(trainer_mod, "build_monitor", build)
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    cfg = tiny_close_only_config
    cfg.CSV_PATH, cfg.MAX_SEQUENCE_COUNT, cfg.BATCH_SIZE = str(csv), 400, 32
    cfg.CALLBACKS = ["early_stopping"]
    ctx = RunContext.create(cfg, root=tmp_path / "runs")
    trainer_mod.train_and_evaluate(config=ctx.config, run_context=ctx, epochs=1, force=True, calibrate=False,
                                   fit_calibration=False)
    meta = json.loads((ctx.run_dir / "monitor.json").read_text(encoding="utf-8"))
    assert meta["layout"] == "tiny" and meta["layout_thresholds"] == {"gap_growth": 123.0}
    assert holder[0].core.layout == "tiny" and holder[0].core._spec("gap_growth")[0]["threshold"] == 123.0
    assert holder[0].core._spec("val_far_below_baseline")[0]["threshold"] == 0.5401     # no entry: the top-level one
