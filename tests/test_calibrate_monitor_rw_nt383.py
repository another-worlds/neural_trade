"""NT-383: rule R_W (NT-370) in ``scripts/calibrate_monitor.py``, beside ``derive``.

v4's Binance-timed values of the two overfitting detectors came from R_W in ``runs/experiments/monitor_oos_v1/``
(``oos_lib.rw_threshold``, ``calibrate_v4.py``). The calibration script now offers it: ``fold_window`` (the unit, a
training block), ``per_window_worst`` (a window's statistic: the most extreme run statistic among its runs) and
``rw_rule`` (the (k + 1)-th most extreme window, then the structural bound as a floor: for a ``gt`` detector the larger
of the two, for an ``lt`` one the smaller; rounded outward). Pinned here on NT-370's 42 calibration cells (their light
files are in git): the windows are NT-370's 23, every run statistic and window statistic is the one
``calibration_v4.json`` recorded, and the rule gives v4's thresholds as the frozen file holds them (gap_growth 2.331,
val_far_below_baseline 0.6737), read from the file, not typed here.
"""
from __future__ import annotations

import importlib.util
import json
import math
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
STUDY = RUNS / "experiments" / "monitor_oos_v1"
V4 = REPO / "configs" / "monitor_thresholds_v4.yaml"
RANK = ("gap_growth", "val_far_below_baseline")


def _calibrate_monitor():
    spec = importlib.util.spec_from_file_location("calibrate_monitor_nt383", REPO / "scripts" / "calibrate_monitor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cm():
    return _calibrate_monitor()


@pytest.fixture(scope="module")
def records():
    return json.loads((STUDY / "calibration" / "calibration_run_statistics.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cells(records):
    """run name -> its directory (scenarios/<scenario>/<run>), for the 42 calibration runs."""
    out = {}
    for r in records:
        found = [d for d in (RUNS / "scenarios").glob(f"*/{r['run']}") if (d / "metrics.jsonl").is_file()]
        if len(found) != 1:
            pytest.skip(f"the light files of calibration run {r['run']} are not in this checkout")
        out[r["run"]] = found[0]
    return out


@pytest.fixture(scope="module")
def v4_record():
    return json.loads((STUDY / "calibration" / "calibration_v4.json").read_text(encoding="utf-8"))


def test_the_calibration_set_is_nt370s(records, v4_record):
    assert len(records) == 42 and len({r["run"] for r in records}) == 42
    assert v4_record["rule"] == "R_W" and v4_record["alpha"] == 0.05
    assert all(v4_record["rank"][n]["n_runs"] == 42 for n in RANK)


def test_fold_window_partitions_the_cells_as_nt370s_windows(cm, records, cells):
    mine, theirs = defaultdict(set), defaultdict(set)
    for r in records:
        mine[cm.fold_window(cells[r["run"]])].add(r["run"])
        theirs[r["window"]].add(r["run"])
    assert None not in mine
    assert sorted(map(sorted, mine.values())) == sorted(map(sorted, theirs.values()))
    assert len(mine) == 23
    for r in records:                                  # the window is the fold's training block (its start)
        assert cm.fold_window(cells[r["run"]]) == f"timed:{r['start']}"


def test_every_run_and_window_statistic_is_the_recorded_one(cm, records, cells, v4_record):
    dirs = [cells[r["run"]] for r in records]
    per_window = cm.per_window_worst(dirs)
    by_mine = defaultdict(set)
    for r in records:
        by_mine[cm.fold_window(cells[r["run"]])].add(r["window"])
    assert all(len(v) == 1 for v in by_mine.values())
    to_theirs = {w: next(iter(v)) for w, v in by_mine.items()}
    for name in RANK:
        recorded = v4_record["rank"][name]["window_values"]
        got = {to_theirs[w]: v for w, v in per_window[name].items()}
        assert set(got) == set(recorded)
        for w, v in got.items():
            assert math.isclose(v, recorded[w], rel_tol=1e-12, abs_tol=0.0), (name, w)
    for r in records:                                  # and each run's own statistic
        values = cm.replay(cm.read_rows(cells[r["run"]] / "metrics.jsonl"), cm.run_context(cells[r["run"]]))
        for name in RANK:
            assert math.isclose(cm.run_statistic(values, name), r[name], rel_tol=1e-12, abs_tol=0.0), (r["run"], name)


def test_rule_r_w_gives_v4s_thresholds(cm, records, cells, v4_record):
    per_window = cm.per_window_worst([cells[r["run"]] for r in records])
    v4 = yaml.safe_load(V4.read_text(encoding="utf-8"))
    for name in RANK:
        got = cm.rw_rule(per_window[name], cm.op_of(name), cm.LAYOUT_STRUCTURAL[name])
        want = v4_record["rank"][name]
        for key in ("W", "k", "structural", "binds", "threshold", "expected_rate_at_most", "reaches_alpha"):
            assert got[key] == want[key], (name, key)
        assert math.isclose(got["order_statistic"], want["order_statistic"], rel_tol=1e-12, abs_tol=0.0)
        assert got["threshold"] == v4["detectors"][name]["layout_thresholds"]["binance_timed"]
    assert (v4["detectors"]["gap_growth"]["layout_thresholds"]["binance_timed"],
            v4["detectors"]["val_far_below_baseline"]["layout_thresholds"]["binance_timed"]) == (2.331, 0.6737)


def test_rule_r_w_on_small_and_edge_inputs(cm):
    """k = floor(alpha (W + 1)) - 1: below W = 19 no rank reaches alpha (k < 0) and the most extreme window binds; the
    structural bound is a floor, so for a gt detector it binds when it is the larger value; an lt detector takes the
    smaller value."""
    vals = {f"w{i}": float(i) for i in range(1, 11)}                    # W = 10: k = -1
    r = cm.rw_rule(vals, "gt", 0.5)
    assert (r["W"], r["k"], r["reaches_alpha"], r["order_statistic"], r["threshold"]) == (10, -1, False, 10.0, 10.0)
    assert r["expected_rate_at_most"] == pytest.approx(1 / 11)
    vals = {f"w{i}": float(i) for i in range(1, 21)}                    # W = 20: k = 0, the largest
    r = cm.rw_rule(vals, "gt", 0.5)
    assert (r["k"], r["order_statistic"], r["binds"], r["reaches_alpha"]) == (0, 20.0, "order statistic", True)
    vals = {f"w{i}": float(i) for i in range(1, 41)}                    # W = 40: k = 1, the second largest
    assert cm.rw_rule(vals, "gt", 0.5)["order_statistic"] == 39.0
    assert cm.rw_rule({"a": 0.1, "b": 0.2}, "gt", 0.5)["binds"] == "structural bound"
    assert cm.rw_rule({"a": 0.1, "b": 0.2}, "gt", 0.5)["threshold"] == 0.5
    low = cm.rw_rule({f"w{i}": float(i) for i in range(1, 21)}, "lt", None)
    assert low["order_statistic"] == 1.0 and low["threshold"] == 1.0
    assert cm.rw_rule({}, "gt", 0.5)["threshold"] is None
    for w in (5, 19, 23, 40, 59):                                       # the rank, at the sizes that change k
        vals = {f"w{i}": math.sin(i) + 2.0 for i in range(w)}
        r = cm.rw_rule(vals, "gt", 0.5)
        k = math.floor(0.05 * (w + 1)) - 1
        assert r["k"] == k and r["order_statistic"] == sorted(vals.values(), reverse=True)[max(k, 0)]
