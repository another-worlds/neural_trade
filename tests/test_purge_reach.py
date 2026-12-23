"""NT-193 and NT-130 (4): the purge gap covers every bar a later block's inputs read (D-034, D-005).

A sequence anchored at bar ``i`` (the first bar after its window) reads ``close[i - LOOKBACK : i]`` and, for each
past-delta lag ``p`` of EXTENDED_TREND_PERIODS, ``close[i - 1 - p]``; its labels are the moves to the bars
``i + h - 1``, so the label increments occupy bars ``i .. i + max(H) - 1``. No bar of an earlier block's labels may be
an input bar of a later block, for either fold layout and any WINDOW_STEP. Before NT-193 the gap was
``LOOKBACK + max(H)``, which a lag of at least LOOKBACK bars reaches past. Numpy and pandas only (no TensorFlow).
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neural_trade.core.config import Config
from neural_trade.data.plan import make_plan

ROOT = Path(__file__).resolve().parents[1]
H = [10, 15, 20]
BLOCKS = ("train", "val", "cal", "test")


def _frame(n_bars):
    """``n_bars`` one-minute bars from 2025-01-01 (only the timestamps matter to the plan)."""
    ts = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(n_bars), unit="min")
    close = 100.0 + np.sin(np.arange(n_bars) / 50.0)
    return pd.DataFrame({"timestamp": ts, "Open": close, "High": close + 1, "Low": close - 1, "Close": close,
                         "Volume": np.ones(n_bars)})


def _config(layout, *, periods, step=1, lookback=60):
    kw = dict(LOOKBACK=lookback, HORIZON_STEPS=list(H), EXTENDED_TREND_PERIODS=list(periods), WINDOW_STEP=step,
              FOLD_LAYOUT=layout)
    if layout == "tscv":
        kw.update(N_FOLDS=3, MAX_SEQUENCE_COUNT=0)
    else:
        kw.update(N_FOLDS=2, MAX_SEQUENCE_COUNT=0, TRAIN_MINUTES=1440.0, VAL_MINUTES=360.0, CAL_MINUTES=360.0,
                  TEST_MINUTES=360.0, FOLD_SPACING_DAYS=1.0)
    return Config(**kw)


def _input_bars(anchor, cfg):
    """Every bar the sequence anchored at ``anchor`` reads (its window and its past-delta lags), as the window
    builders read them (``data.windowing.make_sequences_with_extended_trends``)."""
    bars = set(range(anchor - int(cfg.LOOKBACK), anchor))
    bars.update(anchor - 1 - int(p) for p in cfg.EXTENDED_TREND_PERIODS)
    return bars


def _label_bars(anchor, cfg):
    """The bars whose moves make up the sequence's labels: ``anchor .. anchor + max(H) - 1``."""
    return set(range(anchor, anchor + int(max(cfg.HORIZON_STEPS))))


def _leaks(plan, cfg):
    """``[(fold, earlier block, later block, shared bars)]`` for every adjacent pair of blocks in which a label bar
    of the earlier block is an input bar of the later one. Only the sequences near the boundary can share a bar
    (the anchors are increasing), so the check looks at the last and the first 400 of them."""
    out = []
    for f in plan.folds:
        for a, b in zip(BLOCKS, BLOCKS[1:]):
            labels = set().union(*(_label_bars(int(plan.anchors[k]), cfg) for k in getattr(f, a)[-400:]))
            inputs = set().union(*(_input_bars(int(plan.anchors[k]), cfg) for k in getattr(f, b)[:400]))
            shared = labels & inputs
            if shared:
                out.append((f.fold, a, b, len(shared)))
    return out


# ------------------------------------------------------------------ NT-193 (3): a lag beyond the window
@pytest.mark.parametrize("layout", ["tscv", "timed"])
def test_a_lag_beyond_the_window_never_reads_a_label_bar_of_an_earlier_block(layout):
    """EXTENDED_TREND_PERIODS [10, 15, 120] with LOOKBACK 60: the 120-bar lag reads 61 bars before the window. With
    the old gap of LOOKBACK + max(H) = 80 bars, a later block's first sequences read the earlier block's last label
    bars through that lag (failed before NT-193 on both layouts)."""
    cfg = _config(layout, periods=[10, 15, 120])
    plan = make_plan(cfg, _frame(6_000))
    assert len(plan.folds) >= 2
    assert _leaks(plan, cfg) == []
    assert {f.gap for f in plan.folds} == {141}        # W 121 + max(H) 20


@pytest.mark.parametrize("layout", ["tscv", "timed"])
def test_the_reference_reach_keeps_the_gap_of_80_bars(layout):
    cfg = _config(layout, periods=[10, 15, 20])
    plan = make_plan(cfg, _frame(6_000))
    assert _leaks(plan, cfg) == []
    assert {f.gap for f in plan.folds} == {80}


# ------------------------------------------------------------------ NT-130 (4): WINDOW_STEP > 1
@pytest.mark.parametrize("periods", [[10, 15, 20], [10, 15, 120]])
@pytest.mark.parametrize("step", [2, 3])
@pytest.mark.parametrize("layout", ["tscv", "timed"])
def test_no_label_bar_of_an_earlier_block_is_an_input_bar_of_a_later_one_at_window_step_2_and_3(layout, step,
                                                                                                 periods):
    cfg = _config(layout, periods=periods, step=step)
    plan = make_plan(cfg, _frame(6_000))
    assert len(plan.folds) >= 2
    assert np.all(np.diff(plan.anchors) == step)
    assert _leaks(plan, cfg) == []
    # and no wider than it must be: tscv keeps up to one sequence of slack, timed rounds up to the step grid
    reach = max(60, max(periods) + 1)
    for f in plan.folds:
        for a, b in zip(BLOCKS, BLOCKS[1:]):
            first_in = int(plan.anchors[getattr(f, b)[0]]) - reach
            last_label = int(plan.anchors[getattr(f, a)[-1]]) + max(H) - 1
            assert 1 <= first_in - last_label <= 2 * step


def test_the_property_check_finds_the_leak_the_old_gap_left():
    """The checker itself: on blocks cut with the old gap (LOOKBACK + max(H)) the 120-bar lag leaks."""
    from neural_trade.data.splits import make_purged_splits

    cfg = _config("tscv", periods=[10, 15, 120])
    old = functools.partial(make_purged_splits, gap=60 + 20)
    plan = make_plan(cfg, _frame(6_000))
    folds = old(len(plan.anchors), lookback=60, horizon_steps=H, n_folds=3)
    leaks = _leaks(type(plan)(plan.anchors, plan.n_total, folds, plan.gaps), cfg)
    assert len(leaks) == 3 * len(folds)          # every boundary of every fold leaks


# ------------------------------------------------------------------ NT-193 (1): one reach, both layouts
def test_the_input_reach_is_the_window_or_the_longest_lag_plus_one():
    from neural_trade.data.splits import purge_gap
    from neural_trade.data.windowing import first_anchor, input_reach

    assert input_reach(60, [10, 15, 20]) == 60
    assert input_reach(60, [10, 15, 59]) == 60
    assert input_reach(60, [10, 15, 60]) == 61                 # a lag of LOOKBACK bars already reads one bar more
    assert input_reach(60, [10, 15, 120]) == 121
    assert input_reach(240, [160, 240, 320]) == 321
    for lookback, periods in ((60, [10, 15, 20]), (60, [60, 120, 240])):
        assert first_anchor(lookback, periods) == input_reach(lookback, periods)
    assert purge_gap(Config()) == 80
    assert purge_gap(Config(EXTENDED_TREND_PERIODS=[10, 15, 120])) == 141
    assert purge_gap(Config(LOOKBACK=240, HORIZON_STEPS=[160, 240, 320], EXTENDED_TREND_PERIODS=[160, 240, 320])) == 641


def test_the_hole_policy_reads_the_same_reach():
    """``anchor_positions`` drops an anchor whose reach spans a hole: the same W the gap uses."""
    from neural_trade.data.windowing import anchor_positions, input_reach

    cfg = Config(EXTENDED_TREND_PERIODS=[10, 15, 120])
    flags = np.zeros(1_000, dtype=bool)
    flags[500] = True                          # bar 500 follows a hole
    kept = anchor_positions(cfg, 1_000, flags)
    reach = input_reach(cfg.LOOKBACK, cfg.EXTENDED_TREND_PERIODS)
    dropped = sorted(set(anchor_positions(cfg, 1_000)) - set(kept))
    assert dropped[0] == 500 - max(H) + 1 and dropped[-1] == 500 + reach - 1


# ------------------------------------------------------------------ NT-193 (4): the guard where the gap is computed
def test_a_plan_whose_blocks_are_closer_than_the_reach_is_refused(monkeypatch):
    """No Config field sets the gap; the plan checks its own blocks against W + max(H) and refuses a closer cut."""
    import neural_trade.data.plan as plan_module
    from neural_trade.data.splits import make_purged_splits

    def old_gap(*args, **kw):                   # the cut before NT-193: LOOKBACK + max(H) = 80 bars
        return make_purged_splits(*args, **dict(kw, gap=80))

    monkeypatch.setattr(plan_module, "make_purged_splits", old_gap)
    with pytest.raises(ValueError, match="purge gap"):
        make_plan(_config("tscv", periods=[10, 15, 120]), _frame(6_000))
    monkeypatch.setattr(plan_module, "purge_gap", lambda config: 80)          # the timed layout's gap, likewise
    with pytest.raises(ValueError, match="purge gap"):
        make_plan(_config("timed", periods=[10, 15, 120]), _frame(6_000))
    make_plan(_config("timed", periods=[10, 15, 20]), _frame(6_000))         # 80 is enough at the reference reach


def test_check_purge_names_the_fold_and_the_blocks():
    from neural_trade.data.splits import check_purge, make_purged_splits

    anchors = np.arange(60, 6_060)
    folds = make_purged_splits(len(anchors), lookback=60, horizon_steps=H, n_folds=3, gap=0)
    with pytest.raises(ValueError, match=r"fold \d+: the val block"):
        check_purge(anchors, folds, reach=60, max_horizon=20)
    good = make_purged_splits(len(anchors), lookback=60, horizon_steps=H, n_folds=3)
    check_purge(anchors, good, reach=60, max_horizon=20)


# ------------------------------------------------------------------ NT-193 (2): committed scenarios unchanged
#: The committed configurations whose longest past-delta lag reaches past LOOKBACK: their purge gap grows by
#: NT-193 (all on the long file, Bitcoin_BTCUSDT.csv, which is not in the repository). Every other configuration
#: keeps the gap LOOKBACK + max(H).
REACH_BEYOND_THE_WINDOW = {
    ("h4h_360d.yaml", "default"), ("micro_horizons.yaml", "h_1h"), ("micro_horizons.yaml", "h_4h"),
    ("micro_l2.yaml", "calib_low"), ("micro_l2.yaml", "clip100"), ("micro_l2.yaml", "control"),
    ("micro_l2.yaml", "ece_low"), ("micro_l2.yaml", "focal"), ("micro_lookback.yaml", "h_4h_L240"),
    ("micro_lookback_h4b.yaml", "h_4h_L240b"), ("micro_pnl_e1.yaml", "db26"), ("micro_pnl_e1.yaml", "db5"),
}


def test_every_committed_scenario_keeps_its_hashes_and_its_blocks(monkeypatch):
    """The record ``tests/fixtures/nt193_scenario_layouts.json`` was made on c217a8e9, before NT-193, by
    ``runs/impl_logs/nt-193/record_layouts.py --data repo``: every scenario's spec and settings hashes, every
    configuration's config hash, and, for the configurations whose data file is in the repository, every fold's gap
    and its blocks' first and last timestamps and sizes. All of it holds today; the gap differs only for the
    configurations of REACH_BEYOND_THE_WINDOW, where it is now W + max(H). One later re-record: since NT-366 a monitor
    thresholds file named by its path is part of a cell's identity, which moved the config hash of the eight
    monitor_v6_* configurations that name configs/monitor_thresholds_v6.yaml, and nothing else."""
    from neural_trade.data.splits import purge_gap
    from neural_trade.experiments.dataset import LayoutCache
    from neural_trade.experiments.scenario import Scenario, config_hash

    monkeypatch.chdir(ROOT)
    record = json.loads((ROOT / "tests" / "fixtures" / "nt193_scenario_layouts.json").read_text(encoding="utf-8"))
    files = sorted(p.name for p in (ROOT / "configs" / "scenarios").glob("*.yaml"))
    assert sorted(record) == files, "a scenario was added or removed: re-check NT-193's list and the record"
    cache = LayoutCache()
    beyond, n_layouts = set(), 0
    for name, entry in record.items():
        sc = Scenario.from_yaml(ROOT / "configs" / "scenarios" / name)
        assert (sc.spec_hash, sc.settings_hash) == (entry["spec_hash"], entry["settings_hash"]), name
        confs = {c.name: c.config for c in sc.configurations()}
        assert sorted(confs) == sorted(entry["configurations"]), name
        for cname, want in entry["configurations"].items():
            cfg = confs[cname]
            assert config_hash(cfg) == want["config_hash"], (name, cname)
            old_gap = want["LOOKBACK"] + want["max_horizon"]
            if want["max_period"] + 1 > want["LOOKBACK"]:
                beyond.add((name, cname))
                assert purge_gap(cfg) == want["max_period"] + 1 + want["max_horizon"] > old_gap, (name, cname)
            else:
                assert purge_gap(cfg) == old_gap, (name, cname)
            if "folds" in want:
                layout = cache.get(cfg)
                got = [{"gap": f["gap"], "blocks": {k: [b["first_timestamp"], b["last_timestamp"], b["n"]]
                                                    for k, b in f["blocks"].items()}} for f in layout.folds]
                assert got == want["folds"], (name, cname)
                assert layout.n_sequences == want["n_sequences"], (name, cname)
                n_layouts += 1
    assert beyond == REACH_BEYOND_THE_WINDOW
    assert n_layouts >= 10          # the reference, nt033_* and monitor_oos_v1_ref_* read the bundled 30-day file
