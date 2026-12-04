"""NT-329 criterion 1: the LR range test (``neural-trade lr-range``, ``experiments/lr_range.py``).

Rules pre-registered in ``runs/experiments/lr_range_v2/SPEC.md``: the exponential schedule, the bias-corrected
moving average (beta 0.9), the divergence rule (``s_k > m + 3|m|``, fastai's ``4 m`` for a positive loss, or a
non-finite loss), the degenerate outcomes, the band ``[lr_at_min / 10, lr_diverge / 3]`` and its median over tests.
A toy whose answer is known: stochastic gradient descent on a quadratic of curvature ``a`` is stable only for
``lr < 2/a`` and fastest at ``lr = 1/a``. The command end to end on synthetic bars, eagerly, on the CPU.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from neural_trade.core.config import Config
from neural_trade.experiments import lr_range as lr
from neural_trade.training import preflight as pf


# ------------------------------------------------------------------------------------ the schedule and the curve
def test_the_schedule_is_exponential_from_lr_lo_to_lr_hi_at_twenty_steps_per_decade():
    lrs = lr.lr_schedule()
    assert len(lrs) == 121 and lrs[0] == pytest.approx(1e-6) and lrs[-1] == pytest.approx(1.0)
    assert np.allclose(lrs[1:] / lrs[:-1], 10 ** (1 / 20))
    assert len(lr.lr_schedule(1e-4, 1.0, 2)) == 9
    for bad in ((1.0, 1e-3, 20), (0.0, 1.0, 20), (1e-3, 1.0, 0), (0.5, 1.0, 2)):
        with pytest.raises(ValueError):
            lr.lr_schedule(*bad)


def test_the_smoothed_loss_is_the_bias_corrected_moving_average():
    t = lr.CurveTracker()
    for x in (4.0, 2.0, 6.0):
        assert not t.add(x)
    # A = 0.4, 0.56, 1.104; s = A / (1 - 0.9^(k+1))
    assert t.smoothed == pytest.approx([4.0, 0.56 / 0.19, 1.104 / 0.271])
    const = lr.CurveTracker()
    for _ in range(30):
        const.add(3.5)
    assert const.smoothed == pytest.approx([3.5] * 30) and const.diverged_at is None


def test_a_non_finite_loss_is_a_divergence_at_its_step():
    for bad in (float("nan"), float("inf")):
        t = lr.CurveTracker()
        assert [t.add(x) for x in (5.0, 4.0, bad)] == [False, False, True]
        assert t.diverged_at == 2 and t.diverged_on == "non_finite" and t.smoothed[-1] is None
        with pytest.raises(RuntimeError):
            t.add(1.0)


def test_the_divergence_fires_at_the_first_step_whose_smoothed_loss_passes_four_times_its_best():
    losses = list(5.0 * np.exp(-np.arange(30) / 8.0)) + list(np.geomspace(1.0, 1e4, 20))   # falls, then rises
    t = lr.CurveTracker()
    k_stop = next(k for k, x in enumerate(losses) if t.add(x))
    # an independent implementation of SPEC section 3
    beta, avg, best, expected = 0.9, 0.0, None, None
    for k, x in enumerate(losses):
        avg = beta * avg + (1 - beta) * x
        s = avg / (1 - beta ** (k + 1))
        if k >= 1 and s > best + 3 * abs(best):
            expected = k
            break
        best = s if best is None else min(best, s)
    assert expected is not None and k_stop == expected and t.diverged_on == "rise"
    # a step by hand: s settles at 1.0, the raw loss jumps to 40; with the bias correction
    # s_20 = (0.9 (1 - 0.9^20) + 4) / (1 - 0.9^21) = (4.9 - 0.9^21) / (1 - 0.9^21) = 5.38 > 4
    t2 = lr.CurveTracker()
    assert not any(t2.add(x) for x in [1.0] * 20)
    assert t2.add(40.0) and t2.diverged_at == 20
    assert t2.smoothed[20] == pytest.approx((4.9 - 0.9 ** 21) / (1 - 0.9 ** 21))


def test_a_rise_below_four_times_the_best_never_diverges():
    losses = [1.0] * 10 + [3.9] * 200        # s converges to 3.9 < 4 m
    t = lr.CurveTracker()
    assert not any(t.add(x) for x in losses) and t.diverged_at is None


def test_the_rule_stays_defined_when_the_best_loss_is_negative():
    # m = -2: the threshold is m + 3|m| = +4 (a rise of 6 above the best), not 4 m = -8
    t = lr.CurveTracker()
    assert not any(t.add(x) for x in [-2.0] * 15)
    assert not t.add(1.0)                                                # s_15 = -1.63 < 4
    t2 = lr.CurveTracker()
    for x in [-2.0] * 15:
        t2.add(x)
    assert t2.add(80.0)                                                  # s_15 = 8.07 > 4


def test_the_statuses_and_the_band_of_one_sweep():
    lrs = lr.lr_schedule(1e-4, 1.0, 5)                                   # 21 steps
    falling_then_diverging = [10.0 - 0.4 * k for k in range(14)] + [1e3]
    s = lr.analyse_curve(lrs, falling_then_diverging)
    assert s["status"] == "ok" and s["k_diverge"] == 14 and s["k_min"] == 13
    assert s["lr_at_min"] == pytest.approx(lrs[13]) and s["lr_diverge"] == pytest.approx(lrs[14])
    assert s["band"] == {"lower": pytest.approx(lrs[13] / 10), "lower_censored": False,
                         "upper": pytest.approx(lrs[14] / 3), "upper_censored": False}
    flat = lr.analyse_curve(lrs, [5.0] * 21)                             # never fell by 1 %, never diverged
    assert flat["status"] == "no_descent" and flat["band"]["lower"] is None and flat["band"]["lower_censored"] is False
    assert flat["band"]["upper"] == pytest.approx(1.0 / 3) and flat["band"]["upper_censored"] is True
    early = lr.analyse_curve(lrs, [5.0, float("nan")])
    assert early["status"] == "diverged_at_start" and early["band"] == {"lower": None, "lower_censored": False,
                                                                         "upper": None, "upper_censored": False}
    to_the_end = lr.analyse_curve(lrs, [10.0 - 0.4 * k for k in range(21)])
    assert to_the_end["status"] == "min_at_end" and to_the_end["lr_at_min"] == pytest.approx(1.0)
    # v2: the minimum is not interior, so the sweep gives no lower edge (v1 gave lr_hi / 10), flagged censored
    assert to_the_end["band"]["lower"] is None and to_the_end["band"]["lower_censored"] is True
    assert to_the_end["band"]["upper_censored"] is True
    with pytest.raises(ValueError):
        lr.analyse_curve(lrs[:2], [1.0, 2.0, 3.0])


# ------------------------------------------------------------------------------------ a toy with a known answer
def _noisy_quadratic(a: float, *, noise: float = 0.3, seed: int = 0, w0: float = 3.0):
    """One step of SGD on ``f(w) = a/2 w^2 + a`` with a gradient noise proportional to the curvature, so that the
    dynamics depend on ``lr * a`` only. Gradient descent on it is stable for ``lr < 2/a`` and fastest at ``1/a``."""
    rng = np.random.default_rng(seed)
    state = {"w": w0}

    def step(k, rate):
        w = state["w"]
        loss = 0.5 * a * w * w + a                    # the step's loss, before its update
        state["w"] = w - rate * a * (w + noise * rng.standard_normal())
        return {"loss": loss}
    return step


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_on_a_quadratic_the_divergence_is_found_just_above_the_stability_edge(seed):
    a = 10.0
    lrs = lr.lr_schedule(1e-4, 10.0, 20)
    rows, s = lr.run_sweep(_noisy_quadratic(a, seed=seed), lrs)
    assert s["status"] == "ok" and s["diverged_on"] == "rise" and len(rows) == s["steps"] == s["k_diverge"] + 1
    edge = 2.0 / a
    assert edge < s["lr_diverge"] <= edge * 10 ** 0.5                    # above the edge, within half a decade
    assert s["lr_at_min"] < s["lr_diverge"]
    # the band: its upper edge sits below the stability edge and near the fastest rate 1/a; its lower edge below
    assert 0.5 / a <= s["band"]["upper"] < edge and s["band"]["lower"] < 0.5 / a


def test_the_band_moves_with_the_curvature_exactly():
    """The same toy at curvatures 1 and 1000 on the same grid of lr * a: the band, in units of 1/a, is the same."""
    out = {}
    for a in (1.0, 1000.0):
        lrs = lr.lr_schedule(1e-3 / a, 100.0 / a, 20)
        _rows, s = lr.run_sweep(_noisy_quadratic(a, seed=5), lrs)
        out[a] = (s["lr_at_min"] * a, s["lr_diverge"] * a, s["band"]["lower"] * a, s["band"]["upper"] * a)
    assert out[1.0] == pytest.approx(out[1000.0], rel=1e-9)


# ------------------------------------------------------------------------------------ the band over tests
def _test(lower, upper, censored=False, status="ok"):
    return {"status": status, "band": {"lower": lower, "lower_censored": status == "min_at_end", "upper": upper,
                                       "upper_censored": censored}}


def test_the_band_is_the_median_of_each_edge_rounded_outward():
    tests = [_test(1.2345e-4, 3.33333e-3), _test(2e-4, 5e-3), _test(3e-4, 4e-3)]
    band = lr.aggregate_edges(tests)
    assert band["lower"] == 2e-4 and band["upper"] == 4e-3 and band["upper_censored"] is False
    band = lr.aggregate_edges([_test(1.2345e-4, 3.33333e-3)])
    assert band["lower"] == 1.23e-4 and band["upper"] == 3.34e-3      # down, and up
    even = lr.aggregate_edges([_test(1e-4, 1e-3), _test(4e-4, 4e-3)])
    assert even["lower"] == pytest.approx(2e-4) and even["upper"] == pytest.approx(2e-3)   # geometric mean


def test_censoring_and_missing_edges():
    top = 1.0 / 3
    five_of_nine_censored = [_test(1e-4, top, True)] * 5 + [_test(1e-4, 1e-2)] * 4
    band = lr.aggregate_edges(five_of_nine_censored)
    assert band["upper"] is None and band["upper_censored"] is True and band["n_upper_censored"] == 5
    four_of_nine = [_test(1e-4, top, True)] * 4 + [_test(1e-4, 1e-2)] * 5
    assert lr.aggregate_edges(four_of_nine)["upper"] == 1e-2
    # a no_descent test gives no lower edge; with fewer than half of the tests giving one, the edge is null and
    # flagged censored (v2)
    few_lowers = [_test(None, 1e-2, status="no_descent")] * 5 + [_test(1e-4, 1e-2)] * 4
    band = lr.aggregate_edges(few_lowers)
    assert band["lower"] is None and band["lower_censored"] is True and band["n_lower"] == 4
    assert lr.aggregate_edges([])["n_tests"] == 0


def test_min_at_end_sweeps_give_no_lower_edge_and_a_majority_of_them_censors_it():
    """v2 (the lead's decision, 2026-12-04): the indicator sweep's minimum at the top of the sweep measures the main
    group still training. Such sweeps give no lower edge; five of nine of them leave the band's lower edge null and
    flagged, where v1 would have put it at lr_hi / 10 = 0.1 and warned every default run."""
    lrs = lr.lr_schedule(1e-6, 1.0, 20)
    falling = lr.analyse_curve(lrs, [10.0 - 0.05 * k for k in range(len(lrs))])     # falls to the very last step
    assert falling["status"] == "min_at_end" and falling["band"]["lower"] is None
    assert falling["band"]["lower_censored"] is True
    interior = [_test(1e-4, 1e-2)] * 4
    band = lr.aggregate_edges([falling] * 5 + interior)
    assert band["lower"] is None and band["lower_censored"] is True and band["n_lower_censored"] == 5
    assert band["upper"] is None and band["upper_censored"] is True            # 5 of 9 did not diverge either
    band = lr.aggregate_edges([falling] * 4 + [_test(1e-4, 1e-2)] * 5)
    assert band["lower"] == 1e-4 and band["lower_censored"] is False and band["n_lower"] == 5


def _summary(identity="abc", run="r0", seed=0, main=(1e-4, 1e-2), indicator=(1e-3, 0.1)):
    return {"identity": identity, "run_id": run, "seed": seed, "calibrated": True, "config_label": "configs/x.yaml",
            "layout": {"name": "screen", "DATA_END": "2021-05-19T23:00:00"},
            "sweep": {"lr_lo": 1e-6, "lr_hi": 1.0, "steps_per_decade": 20, "beta": 0.9},
            "groups": {"main": {"status": "ok", **_test(*main)}, "indicator": {"status": "ok", **_test(*indicator)}}}


def test_derive_band_takes_one_configuration_and_refuses_a_mix():
    entry = lr.derive_band([_summary(run=f"r{i}", seed=i) for i in range(3)])
    assert entry["identity"] == "abc" and entry["n_tests"] == 3 and entry["runs"] == ["r0", "r1", "r2"]
    assert entry["main"]["lower"] == 1e-4 and entry["indicator"]["upper"] == 0.1 and entry["seeds"] == [0, 1, 2]
    with pytest.raises(ValueError, match="different configurations"):
        lr.derive_band([_summary(), _summary(identity="other")])
    other_sweep = _summary()
    other_sweep["sweep"] = {**other_sweep["sweep"], "steps_per_decade": 10}
    with pytest.raises(ValueError, match="sweep settings"):
        lr.derive_band([_summary(), other_sweep])
    with pytest.raises(ValueError):
        lr.derive_band([])


def test_the_band_file_replaces_a_placeholder_once_and_the_preflight_reads_it(tmp_path):
    cfg = Config()
    out = tmp_path / "lr_bands_v1.yaml"
    out.write_text("version: 1\nstatus: placeholder\nbands: []\n", encoding="utf-8")
    entry = lr.derive_band([_summary(identity=pf.lr_band_identity(cfg), main=(5e-4, 5e-3), indicator=(1e-3, 1.0))])
    lr.write_band_file([entry], out)
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert doc["status"] == "measured" and doc["spec"] == lr.SPEC_PATH and len(doc["bands"]) == 1
    rec, findings = pf.check_lr_band(cfg.copy(LR=1e-2).to_dict(), path=out)
    assert rec["status"] == "checked" and [(f.field, f.level) for f in findings] == [("LR", "warning")]
    with pytest.raises(FileExistsError, match="frozen"):
        lr.write_band_file([entry], out)                                   # measured: never overwritten


def test_the_spec_is_committed_and_hashed_with_lf_endings():
    sha = lr.spec_sha256()
    assert sha is not None and len(sha) == 64
    text = (Path(lr._REPO) / lr.SPEC_PATH).read_text(encoding="utf-8")
    assert lr.SPEC_PATH == "runs/experiments/lr_range_v2/SPEC.md"
    for rule in ("beta = 0.9", "m_{k-1} + 3 |m_{k-1}|", "lower = lr_at_min / 10", "upper = lr_diverge / 3",
                 "only when the minimum is interior", "lower_censored: true", "supersedes `lr_range_v1`",
                 "2021-05-19T23:00:00", "2023-07-15T00:00:00", "2024-12-05T00:00:00", "0, 1, 2"):
        assert rule in text, rule
    assert (lr.LR_LO, lr.LR_HI, lr.STEPS_PER_DECADE, lr.BETA, lr.DIVERGE_RISE, lr.MIN_DESCENT, lr.LOWER_DIVISOR,
            lr.UPPER_DIVISOR) == (1e-6, 1.0, 20, 0.9, 3.0, 0.01, 10.0, 3.0)


@pytest.mark.parametrize("name", ["adam", "adamw", "sgd_momentum", "nadam", "rmsprop"])
def test_every_registry_optimizer_is_put_back_exactly_before_a_sweep(name):
    """Both Keras optimizer APIs (OptimizerV2; the experimental one behind adamw): the snapshot holds every variable
    the first update uses, so a restored optimizer steps exactly like a fresh one."""
    import tensorflow as tf
    from neural_trade.registries import load_all
    from neural_trade.registries.optimizers import Optimizers

    load_all(None, strict=False)
    cfg = Config(OPTIMIZER_NAME=name)
    var = tf.Variable([1.0, -2.0, 3.0])
    opt = Optimizers.build(name, cfg)
    snap = lr.optimizer_snapshot(opt, [var])
    grad = tf.constant([0.5, -1.0, 2.0])

    def two_steps():
        var.assign([1.0, -2.0, 3.0])
        for _ in range(2):
            opt.apply_gradients([(grad, var)])
        return var.numpy().copy()

    first = two_steps()
    held = {id(v) for v, _ in snap}
    assert all(id(v) in held for v in opt.variables())          # nothing new appeared at the first update
    assert id(opt.iterations) in held                           # the step counter too (adamw's is not a variable())
    lr.restore_optimizer(snap)
    assert np.array_equal(two_steps(), first)                    # the restored optimizer repeats the fresh steps


# ------------------------------------------------------------------------------------ the command end to end
_TINY = {"INPUT_SERIES": ["close"], "DIRECTION_SKIP_INIT": "glorot", "DIRECTION_SKIP_STANDARDIZE": False,
         "DIRECTION_DEEP_ZERO_INIT": False, "VARIANCE_CONTEXT": False, "TRUNK_INPUT_NORM": "none",
         "LAMBDA_EXTENDED_TREND": 0.1, "INDICATOR_FAMILIES": {}, "MA_SPANS": [5],
         "MACD_SETTINGS": [{"fast": 12, "slow": 26, "signal": 9}], "RSI_PERIODS": [14], "BB_PERIODS": [20],
         "BATCH_SIZE": 32, "DATA_END_PROTECTED_DAYS": 0.2}
_SLICE = "2025-10-12T22:00:00"          # the synthetic bars run from 2025-10-11 02:30 to 2025-10-13 04:30


@pytest.fixture
def tiny_yaml(tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump({**_TINY, "CSV_PATH": str(csv)}), encoding="utf-8")
    return path


def _cli(args):
    from neural_trade.cli import main
    return main(["--log-level", "WARNING", "lr-range", *[str(a) for a in args]])


def test_the_command_writes_its_run_directory_and_both_sweeps_start_from_one_state(tiny_yaml, tmp_path, capsys):
    runs = tmp_path / "runs"
    rc = _cli([tiny_yaml, "--data-end", _SLICE, "--seeds", "3", "--lr-min", "1e-4", "--lr-max", "1.0",
               "--steps-per-decade", "2", "--runs-dir", runs, "--tag", "t"])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert len(printed) == 1 and printed[0]["seed"] == 3 and printed[0]["data_end"] == _SLICE
    run_dir = Path(printed[0]["run_dir"])
    assert run_dir.parent == runs and run_dir.name.endswith("lr-range-20251012T2200-s3")
    for name in ("config.yaml", "meta.json", "env.json", "status.json", "preflight.json", lr.SUMMARY_FILE,
                 lr.CURVE_FILE):
        assert (run_dir / name).is_file(), name
    summary = json.loads((run_dir / lr.SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["kind"] == "lr_range" and summary["spec"] == lr.SPEC_PATH and summary["seed"] == 3
    assert summary["layout"]["name"] == "screen" and summary["layout"]["DATA_END"] == _SLICE
    assert summary["layout"]["batch"] == 32 and summary["layout"]["n_train"] >= 32
    assert summary["identity"] == pf.lr_band_identity(Config.from_yaml(tiny_yaml))
    assert summary["configured"] == {"lr_main": 1e-3, "lr_indicator": pytest.approx(5e-3), "INDICATOR_LR_MULT": 5.0,
                                     "GRAD_CLIP_NORM": 20.0, "BATCH_SIZE": 32}
    assert set(summary["groups"]) == {"main", "indicator"}
    for group, g in summary["groups"].items():
        assert g["status"] in ("ok", "no_descent", "min_at_end", "diverged_at_start"), (group, g)
        assert 1 <= g["steps"] <= g["steps_planned"] == 9
        assert set(g["band"]) == {"lower", "lower_censored", "upper", "upper_censored"}
        assert g["band"]["lower"] is None or g["status"] == "ok"           # v2: only an interior minimum gives one
        assert g["lr_at_min"] is None or 1e-4 <= g["lr_at_min"] <= 1.0
    assert summary["groups"]["main"]["fixed_lr_indicator"] == pytest.approx(5e-3)
    assert summary["groups"]["indicator"]["fixed_lr_main"] == pytest.approx(1e-3)
    for key in ("load_s", "prep_s", "build_s", "calib_s", "preflight_s", "first_step_s", "sec_per_step", "total_s"):
        assert summary["timing"][key] is not None and summary["timing"][key] >= 0, key
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 3 and set(meta["tags"]) == {"lr_range", "t"} and meta["lr_range"]["spec"] == lr.SPEC_PATH
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["done"] is True and status["kind"] == "lr_range" and status["error"] is None
    assert status["steps_run"] == {g: summary["groups"][g]["steps"] for g in ("main", "indicator")}
    assert status["step"] is None and status["lr"] is None          # no stale progress fields once done
    assert status["preflight"] == "block" and status["preflight_passed"] is True
    record = json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))
    assert record["ran"] is True and record["lr_band"]["status"] == "no_band_measured"
    assert record["effective_config"]["fields"]["LR"]["status"] == "equal"      # the gate saw the configured LR
    # the curve: one row per step that ran, the swept LR in its own column and the other one fixed
    import csv as _csv
    with open(run_dir / lr.CURVE_FILE, encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    assert tuple(rows[0]) == lr.CURVE_COLUMNS
    by = {g: [r for r in rows if r["group"] == g] for g in ("main", "indicator")}
    for g in by:
        assert len(by[g]) == summary["groups"][g]["steps"]
    sched = lr.lr_schedule(1e-4, 1.0, 2)
    assert [float(r["lr_main"]) for r in by["main"]] == pytest.approx(sched[:len(by["main"])])
    assert [float(r["lr_indicator"]) for r in by["main"]] == pytest.approx([5e-3] * len(by["main"]))
    assert [float(r["lr_indicator"]) for r in by["indicator"]] == pytest.approx(sched[:len(by["indicator"])])
    # both sweeps start from the same weights, batch and noise: step 0's loss (before any update) is the same
    assert float(by["main"][0]["loss"]) == float(by["indicator"][0]["loss"])
    assert math.isfinite(float(by["main"][0]["grad_norm_main"])) and float(by["main"][0]["grad_norm_main"]) > 0


def test_the_preflight_blocks_the_range_test_before_its_first_step(tiny_yaml, tmp_path, monkeypatch):
    """A silently halved main LR (NT-325's injected defect) stops the test at the gate: exit 1, preflight.json says
    why, no curve."""
    import tensorflow as tf
    import neural_trade.training.optim as optim

    real = optim.build_optimizers

    def halved(config):
        pair = real(config)
        tf.keras.backend.set_value(pair.main.learning_rate, config.LR / 2)
        return pair

    monkeypatch.setattr(optim, "build_optimizers", halved)
    runs = tmp_path / "runs"
    assert _cli([tiny_yaml, "--data-end", _SLICE, "--steps-per-decade", "2", "--lr-min", "1e-4",
                 "--runs-dir", runs]) == 1
    (run_dir,) = list(runs.iterdir())
    record = json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))
    assert record["passed"] is False and "LR" in {f["field"] for f in record["findings"] if f["level"] == "violation"}
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["done"] is True and status["error"].startswith("PreflightError")
    assert not (run_dir / lr.SUMMARY_FILE).exists() and not (run_dir / lr.CURVE_FILE).exists()


def test_a_slice_inside_the_protected_span_is_refused_before_anything_is_written(tiny_yaml, tmp_path):
    runs = tmp_path / "runs"
    assert _cli([tiny_yaml, "--data-end", _SLICE, "2025-10-13T04:00:00", "--runs-dir", runs]) == 2
    assert not runs.exists() or not any(runs.iterdir())
