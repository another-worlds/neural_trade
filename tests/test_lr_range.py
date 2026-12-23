"""NT-329 criterion 1: the LR range test (``neural-trade lr-range``, ``experiments/lr_range.py``); NT-407: its v3
options (``runs/experiments/lr_range_v3/SPEC.md``).

Rules pre-registered in ``runs/experiments/lr_range_v2/SPEC.md``: the exponential schedule, the bias-corrected
moving average (beta 0.9), the divergence rule (``s_k > m + 3|m|``, fastai's ``4 m`` for a positive loss, or a
non-finite loss), the degenerate outcomes, the band ``[lr_at_min / 10, lr_diverge / 3]`` and its median over tests.
A toy whose answer is known: stochastic gradient descent on a quadratic of curvature ``a`` is stable only for
``lr < 2/a`` and fastest at ``lr = 1/a``. The command end to end on synthetic bars, eagerly, on the CPU.

NT-407 (the v3 SPEC's sections 2-6): the other group frozen at LR 0.0 and checked bit for bit (``frozen_moved``),
under every optimizer of the registry; the inference-mode evaluation after each step, which changes no training state
(the train columns and final weights bit-identical with and without it) and equals an independent forward pass; the
v3 curve rules and statuses; the order-statistic band (``j(n)``, ``L*``, ``U*``) and its file and refusals; the
summary naming the v3 SPEC by its pinned sha256.

NT-414 (lr_range_v3 F1): the frozen check leaves out the variables of the model's metrics, found by ownership, and
lists them apart: a step the finite-gradient guard zeroes moves its counter, a metric's variable, and no weight, so
such a sweep is not ``frozen_moved``; a real move of a frozen variable or of a fitted statistic still is.
"""
from __future__ import annotations

import csv
import json
import math
from fractions import Fraction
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
# the synthetic bars run from 2025-10-11 02:30 to 2025-10-13 04:30; the default layout's test block starts at 19:05 on
# 2025-10-12, and NT-091 protects it on a file this short
_SLICE = "2025-10-12T19:00:00"


@pytest.fixture
def tiny_yaml_file(tmp_path, synthetic_bars, monkeypatch):
    """The tiny config on the synthetic bars, with tf.functions traced as in a real run (graph mode)."""
    monkeypatch.chdir(tmp_path)
    bars = tmp_path / "bars.csv"
    synthetic_bars.to_csv(bars, index=False)
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump({**_TINY, "CSV_PATH": str(bars)}), encoding="utf-8")
    return path


@pytest.fixture
def tiny_yaml(tiny_yaml_file, run_eagerly):
    """The tiny config, every tf.function run eagerly (no trace: seconds instead of tens of seconds)."""
    return tiny_yaml_file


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
    assert run_dir.parent == runs and run_dir.name.endswith("lr-range-20251012T1900-s3")   # _SLICE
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


# ==================================================================================== NT-407: the v3 options
#: sha256 of runs/experiments/lr_range_v3/SPEC.md (LF bytes), committed alone in bd9fd577 before this code (NT-404)
V3_SHA256 = "b02a71580140d5a4efca7a2c9f7ee55fd9fce7e2436f635b9568bf64053046da"


def test_the_v3_spec_is_committed_and_pinned_by_its_sha256_with_lf_endings():
    assert lr.SPEC_V3_PATH == "runs/experiments/lr_range_v3/SPEC.md"
    assert lr.spec_v3_sha256() == V3_SHA256
    text = (Path(lr._REPO) / lr.SPEC_V3_PATH).read_text(encoding="utf-8")
    for rule in ("means LR exactly 0.0", "`masked_at_start`", "`plateau`", "`frozen_moved`", "`rebound < 0.01`",
                 "P(Bin(n, 1/2) <= j - 1)", "margin_steps: 1.5", "version: 2", "`--pair-seeds`", "seed i on slice i",
                 "no `lower` or `upper` key"):
        assert rule in text, rule
    assert (lr.MIN_REBOUND, lr.RULE_V3_ALPHA, lr.RULE_V3_MARGIN_STEPS, lr.RULE_V3_MIN_TESTS,
            lr.BAND_FILE_VERSION_V3) == (0.01, 0.025, 1.5, 6, 2)
    assert lr.STATUSES_V3 == ("frozen_moved", "masked_at_start", "diverged_at_start", "no_descent", "min_at_end",
                              "plateau", "ok")
    assert lr.CURVE_COLUMNS_EVAL == lr.CURVE_COLUMNS + ("eval_loss", "masked_train", "masked_eval",
                                                        "ind_logit_move", "eval_seconds")


# ------------------------------------------------------------------------------------ v3: j(n)
def _j_by_definition(n: int) -> "int | None":
    """``max {j >= 1 : P(Bin(n, 1/2) <= j - 1) <= 0.025}`` by brute force over every j (None when none qualifies)."""
    qualifying = [j for j in range(1, n + 1)
                  if Fraction(sum(math.comb(n, i) for i in range(j)), 2 ** n) <= Fraction(1, 40)]
    return max(qualifying) if qualifying else None


def test_the_order_statistic_j_for_4_to_20_tests():
    listed = {9: 2, 12: 3, 15: 4, 17: 5, 20: 6}                     # NT-407 criterion 3
    for n in range(4, 21):
        j = lr.order_statistic_j(n)
        if n < 6:
            assert j is None, n                                       # the rule needs at least 6 tests
            continue
        assert j == _j_by_definition(n), n
        assert j == listed.get(n, j), n
        assert lr.order_statistic_level(n, j) <= 0.025 < lr.order_statistic_level(n, j + 1)
    assert _j_by_definition(5) is None and _j_by_definition(6) == 1    # 1/32 > 0.025 >= 1/64
    assert lr.order_statistic_level(12, 3) == 79 / 4096                # the SPEC's level, 0.0193


# ------------------------------------------------------------------------------------ v3: the curve rules
def _smooth(values, beta=0.9):
    """An independent bias-corrected moving average (v2 and v3 section 3)."""
    out, avg = [], 0.0
    for k, x in enumerate(values):
        avg = beta * avg + (1 - beta) * x
        out.append(avg / (1 - beta ** (k + 1)))
    return out


def test_the_eval_curve_smooths_the_evaluation_and_diverges_on_each_rule_in_its_order():
    t = lr.EvalCurveTracker()
    for train_loss, eval_loss in ((9.0, 4.0), (8.0, 2.0), (7.0, 6.0)):
        assert not t.add(train_loss, eval_loss, 0)
    assert t.smoothed == pytest.approx([4.0, 0.56 / 0.19, 1.104 / 0.271])      # the curve is E, not L
    t = lr.EvalCurveTracker()                                         # a non-finite training loss, step 0 included
    assert t.add(float("nan"), 1.0, 0) and (t.diverged_at, t.diverged_on) == (0, "non_finite_train")
    t = lr.EvalCurveTracker()
    assert t.add(1.0, float("inf"), 0) and (t.diverged_at, t.diverged_on) == (0, "non_finite") and t.smoothed == [None]
    t = lr.EvalCurveTracker()                                         # a masked evaluation: from step 1 on only
    assert not t.add(1.0, 1.0, 2) and t.add(1.0, 1.0, 1) and (t.diverged_at, t.diverged_on) == (1, "masked")
    t = lr.EvalCurveTracker()
    t.add(1.0, 1.0, 0)
    assert t.add(float("nan"), float("nan"), 3) and t.diverged_on == "non_finite_train"   # training loss first
    t = lr.EvalCurveTracker()
    t.add(1.0, 1.0, 0)
    assert t.add(1.0, 1e9, 1) and t.diverged_on == "masked"                              # masked before a rise
    t = lr.EvalCurveTracker()
    assert not any(t.add(5.0, 1.0, 0) for _ in range(20))
    assert t.add(5.0, 40.0, 0) and (t.diverged_at, t.diverged_on) == (20, "rise")       # v2's rise, on E
    assert t.smoothed[20] == pytest.approx((4.9 - 0.9 ** 21) / (1 - 0.9 ** 21))
    with pytest.raises(RuntimeError):
        t.add(1.0, 1.0, 0)


_K21 = lr.lr_schedule(1e-4, 1.0, 5)            # 21 steps, K = 20
_K61 = lr.lr_schedule(1e-6, 1.0, 10)           # 61 steps, K = 60
_NONE = {"lower": None, "lower_k": None, "lower_censored": False, "upper": None, "upper_k": None,
         "upper_censored": False}


def _v3(lrs, evals, *, train=None, masked=None, frozen_moved=False):
    train = [1.0] * len(evals) if train is None else train
    masked = [0] * len(evals) if masked is None else masked
    return lr.analyse_curve_v3(lrs, train, evals, masked, frozen_moved=frozen_moved)


def test_planted_curves_give_each_v3_status_and_its_edges():
    top = 1.0 / 3
    # ok, followed by a divergence: the lower edge at k_min, the upper at the divergence
    s = _v3(_K21, [10.0 - 0.4 * k for k in range(14)] + [1e3])
    assert (s["status"], s["k_min"], s["k_diverge"], s["diverged_on"]) == ("ok", 13, 14, "rise")
    assert s["band"] == {"lower": _K21[13] / 10, "lower_k": 13, "lower_censored": False, "upper": _K21[14] / 3,
                         "upper_k": 14, "upper_censored": False}
    # ok without a divergence: an interior minimum the curve rises from by at least 1% of s_0; upper censored
    evals = [10.0 - 0.3 * k for k in range(11)] + [7.0 + 0.3 * (k - 10) for k in range(11, 21)]
    s, sm = _v3(_K21, evals), _smooth(evals)
    k_min = int(np.argmin(sm))
    assert s["status"] == "ok" and s["k_diverge"] is None and s["k_min"] == k_min < 20
    assert s["descent"] == pytest.approx((sm[0] - sm[k_min]) / sm[0])
    assert s["rebound"] == pytest.approx((max(sm[k_min + 1:]) - sm[k_min]) / sm[0]) and s["rebound"] >= 0.01
    assert s["band"] == {"lower": _K21[k_min] / 10, "lower_k": k_min, "lower_censored": False, "upper": top,
                         "upper_k": None, "upper_censored": True}
    # no_descent: never fell by 1%
    s = _v3(_K21, [5.0] * 21)
    assert s["status"] == "no_descent" and s["band"] == {**_NONE, "upper": top, "upper_censored": True}
    # a curve that meets both no_descent and min_at_end (falls 0.4% to its last step) is no_descent
    s = _v3(_K21, [5.0 - 0.001 * k for k in range(21)])
    assert s["k_min"] == 20 and s["k_diverge"] is None and s["descent"] < 0.01 and s["status"] == "no_descent"
    # no_descent with a divergence keeps its upper edge
    s = _v3(_K21, [5.0] * 10 + [1e3])
    assert s["status"] == "no_descent" and s["band"] == {**_NONE, "upper": _K21[10] / 3, "upper_k": 10}
    # min_at_end: still falling at the top
    s = _v3(_K21, [10.0 - 0.4 * k for k in range(21)])
    assert s["status"] == "min_at_end" and s["k_min"] == 20
    assert s["band"] == {**_NONE, "lower_censored": True, "upper": top, "upper_censored": True}
    # plateau: fell by 50%, then never rose by 1% of s_0 (the curve settles, then creeps up 0.4%)
    evals = [10.0] + [5.0] * 39 + [5.04] * 21
    s, sm = _v3(_K61, evals), _smooth(evals)
    assert s["k_min"] == int(np.argmin(sm)) == 39 < 60 and s["k_diverge"] is None
    assert s["descent"] > 0.4 and 0 < s["rebound"] < 0.01 and s["status"] == "plateau"
    assert s["band"] == {**_NONE, "lower_censored": True, "upper": top, "upper_censored": True}
    # diverged_at_start: a rise at k = 2, or a non-finite training loss at k = 1
    s = _v3(_K21, [5.0, 5.0, 1e6])
    assert (s["status"], s["k_diverge"]) == ("diverged_at_start", 2) and s["band"] == _NONE
    s = _v3(_K21, [5.0, 4.0], train=[1.0, float("inf")])
    assert (s["status"], s["diverged_on"]) == ("diverged_at_start", "non_finite_train") and s["band"] == _NONE
    # masked_at_start: a term masked in E_0, even on a curve that would be ok
    good = [10.0 - 0.4 * k for k in range(14)] + [1e3]
    s = _v3(_K21, good, masked=[1] + [0] * 14)
    assert s["status"] == "masked_at_start" and s["band"] == _NONE and s["masked_eval_first"] == 1
    # a masked evaluation later is a divergence: the minimum before it is interior
    s = _v3(_K21, [10.0 - 0.4 * k for k in range(9)], masked=[0] * 8 + [2])
    assert (s["status"], s["k_min"], s["k_diverge"], s["diverged_on"]) == ("ok", 7, 8, "masked")
    assert s["band"]["lower"] == _K21[7] / 10 and s["band"]["upper"] == _K21[8] / 3
    # frozen_moved: first in the order, whatever the curve
    s = _v3(_K21, good, frozen_moved=True)
    assert s["status"] == "frozen_moved" and s["band"] == _NONE
    s = _v3(_K21, good)
    lr._mark_frozen_moved(s)
    assert s["status"] == "frozen_moved" and s["band"] == _NONE
    with pytest.raises(ValueError):
        lr.analyse_curve_v3(_K21, [1.0], [1.0, 2.0], [0, 0])


def test_the_eval_curve_through_run_sweep_records_both_losses_and_its_own_seconds():
    def step(k, rate):
        return {"loss": 9.0 - k, "eval_loss": 10.0 - 0.4 * k if k < 14 else 1e3, "masked_eval": 0,
                "masked_train": 0, "seconds": 0.25, "eval_seconds": 0.5}

    rows, s = lr.run_sweep(step, _K21, curve="eval")
    assert len(rows) == 15 and s["status"] == "ok" and s["k_diverge"] == 14
    assert [r["smoothed"] for r in rows] == pytest.approx(_smooth([r["eval_loss"] for r in rows]))
    assert {r["seconds"] for r in rows} == {0.25} and rows[3]["loss"] == 6.0       # the step's own seconds win
    with pytest.raises(ValueError):
        lr.run_sweep(step, _K21, curve="other")


# ------------------------------------------------------------------------------------ v3: the band
def _rec(i, *, k_min=None, k_div=None, status="ok", censored=None):
    lrs = lr.lr_schedule()
    band = lr._band_of_v3(status, k_min, None if k_min is None else lrs[k_min], k_div,
                          None if k_div is None else lrs[k_div], lrs[-1])
    return {"run": f"r{i}", "slice": f"2019-{i + 1:02d}-01T00:00:00", "seed": i, "status": status, "k_min": k_min,
            "lower_edge": band["lower"], "k_diverge": k_div, "upper_edge": band["upper"],
            "upper_censored": band["upper_censored"] if censored is None else censored}


def test_the_bounds_are_the_jth_order_statistics_with_their_steps_and_nulls():
    lrs = lr.lr_schedule()
    k_mins = [70, 52, 55, 58, 60, 60, 61, 62, 63, 64, 66, 50]
    k_divs = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
    b = lr.edge_bounds_v3([_rec(i, k_min=k, k_div=d) for i, (k, d) in enumerate(zip(k_mins, k_divs))])
    assert (b["j"], b["level"]) == (3, 79 / 4096)
    assert (b["lower_edge_bound"], b["lower_edge_bound_k"]) == (lrs[55] / 10, 55)       # 50, 52, [55]
    assert (b["upper_edge_bound"], b["upper_edge_bound_k"]) == (lrs[109] / 3, 109)     # 111, 110, [109]
    assert b["status_counts"] == {"frozen_moved": 0, "masked_at_start": 0, "diverged_at_start": 0, "no_descent": 0,
                                  "min_at_end": 0, "plateau": 0, "ok": 12}
    lowers = sorted(lrs[k] / 10 for k in k_mins)
    assert b["lower_median"] == pytest.approx(math.sqrt(lowers[5] * lowers[6]), rel=1e-15)   # v2's, unrounded
    assert "lower" not in b and "upper" not in b
    # tests without a lower edge count as minus infinity: two leave the bound at the smallest given edge, three null it
    two = [_rec(i, k_div=100 + i, status="no_descent") for i in range(2)]
    ten = [_rec(i + 2, k_min=60 + i, k_div=100 + i) for i in range(10)]
    b = lr.edge_bounds_v3(two + ten)
    assert (b["lower_edge_bound"], b["lower_edge_bound_k"]) == (lrs[60] / 10, 60)
    three = [_rec(i, status=s) for i, s in enumerate(("min_at_end", "plateau", "diverged_at_start"))]
    b = lr.edge_bounds_v3(three + [_rec(i + 3, k_min=60 + i, k_div=100 + i) for i in range(9)])
    assert b["lower_edge_bound"] is None and b["lower_edge_bound_k"] is None
    assert b["status_counts"]["min_at_end"] == b["status_counts"]["plateau"] == 1
    # censored or missing upper edges count as plus infinity: two leave the largest given edge, three null it
    cens = [_rec(i, k_min=60 + i) for i in range(2)]                     # ok, no divergence: censored
    b = lr.edge_bounds_v3(cens + [_rec(i + 2, k_min=60 + i, k_div=100 + i) for i in range(10)])
    assert (b["upper_edge_bound"], b["upper_edge_bound_k"]) == (lrs[109] / 3, 109)
    b = lr.edge_bounds_v3([_rec(i, k_min=60 + i) for i in range(2)] + [_rec(2, status="masked_at_start")]
                          + [_rec(i + 3, k_min=60 + i, k_div=100 + i) for i in range(9)])
    assert b["upper_edge_bound"] is None and b["upper_median"] is not None    # 3 of 12 censored or missing
    # fewer than 6 tests: no bound
    b = lr.edge_bounds_v3([_rec(i, k_min=60, k_div=100) for i in range(5)])
    assert b["j"] is None and b["level"] is None and b["lower_edge_bound"] is None and b["upper_edge_bound"] is None


_V3_SWEEP = {"lr_lo": 1e-6, "lr_hi": 1.0, "steps_per_decade": 20, "beta": 0.9, "diverge_rise": 3.0,
             "min_descent": 0.01, "lower_divisor": 10.0, "upper_divisor": 3.0, "other_group": "frozen",
             "curve": "eval", "deterministic_gru": True}


def _summary_v3(i, *, identity="abc", data_end=None, sweep=None, main_k=(95, 107)):
    lrs = lr.lr_schedule()

    def group(k_min, k_div, status):
        return {"status": status, "k_min": k_min, "k_diverge": k_div,
                "band": lr._band_of_v3(status, k_min, None if k_min is None else lrs[k_min], k_div,
                                       None if k_div is None else lrs[k_div], lrs[-1])}
    return {"identity": identity, "run_id": f"run{i:02d}", "seed": i, "calibrated": True,
            "config_label": "configs/default.yaml",
            "layout": {"name": "screen", "DATA_END": data_end or f"2019-{i + 1:02d}-01T00:00:00"},
            "sweep": dict(sweep or _V3_SWEEP),
            "groups": {"main": group(main_k[0] + i, main_k[1] + i, "ok"), "indicator": group(None, None, "no_descent")}}


def test_derive_band_v3_writes_the_section_6_entry_from_twelve_tests():
    lrs = lr.lr_schedule()
    entry = lr.derive_band_v3([_summary_v3(i) for i in reversed(range(12))])
    assert entry["identity"] == "abc" and entry["n_tests"] == 12 and entry["seeds"] == list(range(12))
    assert entry["sweep"] == _V3_SWEEP and len(entry["slices"]) == 12 and entry["label"] == "configs/default.yaml"
    main, ind = entry["main"], entry["indicator"]
    assert [t["slice"] for t in main["tests"]] == sorted(t["slice"] for t in main["tests"])
    assert set(main["tests"][0]) == {"run", "slice", "seed", "status", "k_min", "lower_edge", "k_diverge",
                                     "upper_edge", "upper_censored"}
    assert (main["j"], main["lower_edge_bound"], main["lower_edge_bound_k"]) == (3, lrs[97] / 10, 97)
    assert (main["upper_edge_bound"], main["upper_edge_bound_k"]) == (lrs[116] / 3, 116)
    assert ind["status_counts"]["no_descent"] == 12 and ind["lower_edge_bound"] is None
    assert ind["upper_edge_bound"] is None                             # every indicator sweep is censored
    for block in (main, ind):
        assert "lower" not in block and "upper" not in block


def test_derive_band_v3_refuses_mixed_tests_a_repeated_slice_and_fewer_than_six():
    good = [_summary_v3(i) for i in range(6)]
    assert lr.derive_band_v3(good)["n_tests"] == 6
    with pytest.raises(ValueError, match="different configurations"):
        lr.derive_band_v3(good[:5] + [_summary_v3(5, identity="other")])
    with pytest.raises(ValueError, match="other group configured and frozen"):
        lr.derive_band_v3(good[:5] + [_summary_v3(5, sweep={**_V3_SWEEP, "other_group": "configured"})])
    with pytest.raises(ValueError, match="curves eval and train"):
        lr.derive_band_v3(good[:5] + [_summary_v3(5, sweep={**_V3_SWEEP, "curve": "train"})])
    with pytest.raises(ValueError, match="sweep settings"):
        lr.derive_band_v3(good[:5] + [_summary_v3(5, sweep={**_V3_SWEEP, "deterministic_gru": False})])
    with pytest.raises(ValueError, match="one slice"):
        lr.derive_band_v3(good[:5] + [_summary_v3(5, data_end=good[0]["layout"]["DATA_END"])])
    for spelling in ("2019-01-01 00:00:00", "2019-01-01T00:00:00+00:00", "2019-01-01T03:00:00+03:00"):
        with pytest.raises(ValueError, match="one slice"):        # one instant, spelt another way
            lr.derive_band_v3(good[:5] + [_summary_v3(5, data_end=spelling)])
    assert lr.derive_band_v3(good[:5] + [_summary_v3(5, data_end="2019-01-01T00:01:00")])["n_tests"] == 6
    with pytest.raises(ValueError, match="at least 6"):
        lr.derive_band_v3(good[:5])
    with pytest.raises(ValueError):
        lr.derive_band_v3([])


def test_the_v3_band_file_is_written_once_and_the_check_applies_the_v3_rule_to_it(tmp_path):
    """The package's v3 file through the preflight's check (NT-404 point 3; before it, the check read only v2's
    ``lower`` and ``upper`` keys and found no edge in this file). Main ``L* = lr_97 / 10`` (about 7.1e-3) lies 17 grid
    steps above LR 1e-3: "too low", a warning; the indicator's bounds are null (every sweep ``no_descent``,
    censored): no warning; the main ``U*`` (lr_116 / 3, about 0.21) lies far above."""
    cfg = Config()
    ident = pf.lr_band_identity(cfg)
    entry = lr.derive_band_v3([_summary_v3(i, identity=ident) for i in range(12)])
    out = tmp_path / "lr_bands_v2.yaml"
    out.write_text("version: 2\nstatus: placeholder\nbands: []\n", encoding="utf-8")
    lr.write_band_file_v3([entry], out)
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert (doc["version"], doc["status"], doc["spec"], doc["spec_sha256"]) == (2, "measured", lr.SPEC_V3_PATH,
                                                                                V3_SHA256)
    assert doc["rule"] == {"kind": "order_statistic", "alpha": 0.025, "margin_steps": 1.5, "steps_per_decade": 20}
    assert doc["bands"] == [entry]                                     # full precision through the YAML
    rec, findings = pf.check_lr_band(cfg.to_dict(), path=out)
    assert rec["status"] == "checked" and rec["version"] == 2
    lrs = lr.lr_schedule()
    assert [(c["group"], c["side"], c["bound"], c["fires"]) for c in rec["comparisons"]] == [
        ("main", "lower", lrs[97] / 10, True), ("main", "upper", lrs[116] / 3, False),
        ("indicator", "lower", None, False), ("indicator", "upper", None, False)]
    assert rec["comparisons"][0]["steps"] == pytest.approx(17.0, abs=1e-9)
    assert [(f.field, f.level, f.detail["side"]) for f in findings] == [("LR", "warning", "lower")]
    assert "at least 10 of 12 tests put the edge more than 1.5 grid steps beyond it" in findings[0].message
    with pytest.raises(FileExistsError, match="frozen"):
        lr.write_band_file_v3([entry], out)                            # measured: never overwritten


def test_the_band_command_under_the_v3_rule(tmp_path, capsys):
    dirs = []
    for i in range(7):
        d = tmp_path / "runs" / f"t{i}"
        d.mkdir(parents=True)
        (d / lr.SUMMARY_FILE).write_text(json.dumps(_summary_v3(i)), encoding="utf-8")
        dirs.append(str(d))
    out = tmp_path / "lr_bands_v2.yaml"
    assert lr._main(["band", *dirs, "--rule", "v3", "--out", str(out)]) == 0
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert doc["version"] == 2 and doc["bands"][0]["n_tests"] == 7 and doc["bands"][0]["main"]["j"] == 1
    assert lr._main(["band", *dirs, "--rule", "v3", "--out", str(out)]) == 2         # over a measured file
    assert lr._main(["band", *dirs[:5], "--rule", "v3"]) == 2                        # fewer than 6
    assert "refused" in capsys.readouterr().err


def test_derive_band_refuses_a_mix_of_the_other_group_configured_and_frozen_or_of_the_two_curves():
    frozen = _summary(run="r1")
    frozen["sweep"] = {**frozen["sweep"], "other_group": "frozen", "curve": "train", "deterministic_gru": False}
    with pytest.raises(ValueError, match="other group configured and frozen"):
        lr.derive_band([_summary(), frozen])
    evaluated = _summary(run="r2")
    evaluated["sweep"] = {**evaluated["sweep"], "other_group": "configured", "curve": "eval",
                          "deterministic_gru": False}
    with pytest.raises(ValueError, match="curves eval and train"):
        lr.derive_band([_summary(), evaluated])
    both = [frozen, {**frozen, "run_id": "r3"}]
    assert lr.derive_band(both)["n_tests"] == 2                       # one mode is fine


def test_pair_seeds_runs_the_ith_slice_with_the_ith_seed(monkeypatch):
    calls = []
    monkeypatch.setattr(lr, "check_data_end", lambda cfg: None)
    monkeypatch.setattr(lr, "range_test", lambda cfg, **kw: calls.append((kw["data_end"], kw["seed"])) or kw)
    cfg = Config()
    lr.run_range_tests(cfg, data_ends=["a", "b", "c"], seeds=[1, 2, 3], pair_seeds=True)
    assert calls == [("a", 1), ("b", 2), ("c", 3)]
    calls.clear()
    lr.run_range_tests(cfg, data_ends=["a", "b"], seeds=[1, 2])
    assert calls == [("a", 1), ("a", 2), ("b", 1), ("b", 2)]
    with pytest.raises(ValueError, match="pair-seeds"):
        lr.run_range_tests(cfg, data_ends=["a", "b"], seeds=[1], pair_seeds=True)


def test_the_command_passes_the_v3_options_through(tmp_path, monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(lr, "run_range_tests", lambda cfg, **kw: seen.update(kw) or [])
    path = tmp_path / "c.yaml"
    path.write_text("BATCH_SIZE: 32\n", encoding="utf-8")
    assert _cli([path, "--data-end", "a", "b", "--seeds", "1", "2", "--pair-seeds", "--other-group", "frozen",
                 "--curve", "eval"]) == 0
    assert (seen["pair_seeds"], seen["other_group"], seen["curve"], seen["seeds"]) == (True, "frozen", "eval", [1, 2])
    assert _cli([path]) == 0
    assert (seen["pair_seeds"], seen["other_group"], seen["curve"]) == (False, "configured", "train")
    with pytest.raises(SystemExit):
        _cli([path, "--curve", "batch"])
    capsys.readouterr()


# ------------------------------------------------------------------------------------ v3: the model
_OPTIMIZERS = ["adam", "adamw", "sgd_momentum", "nadam", "rmsprop"]
#: NT-414: the finite-gradient guard's counter, labelled by its owner: the variable ``total`` of the ``Sum`` metric
#: ``nonfinite_grad_steps`` (training/custom_model.py)
_GUARD_COUNTER = "nonfinite_grad_steps/total:0"


def _tiny_sweep(tiny_yaml, *, seed=3, other_group="frozen", curve="train", sets=None, lrs=None, calibrate=False):
    """A range test's model and sweep on the tiny config, built as ``range_test`` builds them (no run directory, no
    preflight)."""
    from neural_trade.cli import _load_config
    from neural_trade.registries import load_all

    cfg = lr.screen_layout_config(_load_config(str(tiny_yaml), {}), sets or {})
    cfg = cfg.copy(DATA_END=_SLICE, SEEDED_STOCHASTIC_LAYERS=True)
    load_all(cfg, plugins_dir=getattr(cfg, "PLUGINS_DIR", None), strict=False)
    built = lr._build_model(cfg, seed, calibrate=calibrate, cache={})
    arrays = lr._training_arrays(built.prepared.train_ds)
    lrs = lr.lr_schedule(1e-3, 1.0, 2) if lrs is None else lrs
    sweep = lr._ModelSweep(cfg, built.model, built.pair, arrays, seed, len(lrs), other_group=other_group, curve=curve)
    return sweep, lrs, arrays


def _bits(arrays):
    return [np.asarray(a).tobytes() for a in arrays]


@pytest.mark.parametrize("name", _OPTIMIZERS)
def test_the_frozen_group_stays_bit_identical_and_the_swept_group_moves_under_every_optimizer(name, tiny_yaml):
    """v3 SPEC section 2: the frozen optimizer's LR variable is exactly +0.0 before every step of the same step
    function; after each sweep the frozen group and every non-trainable weight equal their start bit for bit, while
    the swept group moved. Both Keras optimizer APIs (OptimizerV2; the experimental one behind adamw)."""
    import tensorflow as tf

    sweep, lrs, _ = _tiny_sweep(tiny_yaml, sets={"OPTIMIZER_NAME": name, "INDICATOR_OPTIMIZER_NAME": name},
                                lrs=lr.lr_schedule(1e-3, 1.0, 1))      # 4 steps, to an LR of 1
    assert sweep.ind_vars and sweep.main_vars and sweep.model.non_trainable_weights
    seen, real = [], sweep._fn

    def spy(*args):
        seen.append((float(tf.keras.backend.get_value(sweep.pair.main.learning_rate)),
                     float(tf.keras.backend.get_value(sweep.pair.indicator.learning_rate))))
        return real(*args)

    sweep._fn = spy
    for group in lr.GROUPS:
        frozen = "indicator" if group == "main" else "main"
        sweep.reset()
        seen.clear()
        start = sweep.snapshot()
        step = sweep.step_fn(group)
        rows = [step(k, float(rate)) for k, rate in enumerate(lrs)]
        end = sweep.snapshot()
        frozen_lrs = [lr_m if frozen == "main" else lr_i for lr_m, lr_i in seen]
        swept_lrs = [lr_i if frozen == "main" else lr_m for lr_m, lr_i in seen]
        assert frozen_lrs == [0.0] * len(lrs) and all(math.copysign(1.0, x) == 1.0 for x in frozen_lrs), group
        assert swept_lrs == pytest.approx(list(lrs), rel=1e-6), group
        assert _bits(start[frozen]) == _bits(end[frozen]), (name, group)
        assert _bits(start["non_trainable"]) == _bits(end["non_trainable"]), (name, group)
        assert _bits(start[group]) != _bits(end[group]), (name, group)
        check = sweep.frozen_check(group, start)
        assert check["unchanged"] and check["group"] == frozen and check["n_changed"] == 0, check
        assert check["max_abs_change"] == 0.0 and check["swept_max_abs_change"] > 0.0, check
        # NT-414: the guard's counter is the model's one metric variable; it is listed apart, and it did not move
        assert (check["metric_variables"], check["metric_variables_changed"]) == ([_GUARD_COUNTER], []), check
        assert check["n_metric_variables"] == 1 and check["n_non_trainable"] == len(sweep.model.non_trainable_weights)
        assert [r["lr_main" if frozen == "main" else "lr_indicator"] for r in rows] == [0.0] * len(lrs)
        assert all(math.isfinite(r["loss"]) for r in rows)


def _generators(model):
    """The seeded random generators of the model's stochastic layers (``training.reset.reset_stateful_rngs``'s)."""
    out = []
    for layer in model.submodules:
        for g in (getattr(getattr(layer, "_random_generator", None), "_generator", None),
                  getattr(layer, "_generator", None)):
            if callable(getattr(g, "reset_from_seed", None)):
                out.append(g)
    return out


def _training_state(sweep):
    """Every state a training step reads, as bytes: the weights (trainable and not), both optimizers' slots and step
    counters, the clip-norm variable, the loss weights, the target scaling, the step means, the gradient health, the
    per-term mask counters and the noise generators."""
    m = sweep.model
    state = {"weights": _bits(w.numpy() for w in m.weights)}
    for key, opt in (("main", sweep.pair.main), ("indicator", sweep.pair.indicator)):
        state[f"optimizer_{key}"] = _bits([v.numpy() for v in opt.variables()] + [opt.iterations.numpy()])
    state["clip_norm"] = _bits([m._grad_clip_norm_var.numpy()])
    state["lambdas"] = {k: v.numpy().tobytes() for k, v in m._lambda_vars.items()}
    state["target_scale"] = _bits([m.pred_scale.numpy(), m.pred_mean.numpy()])
    state["step_means"] = {k: _bits(v.numpy() for v in mean.variables) for k, mean in m._step_means.items()}
    state["grad_health"] = _bits([m._grad_norm_max._state.numpy(), m._grad_clip_steps._state.numpy()])
    state["mask_counters"] = _bits([m._mask_counters._state.numpy()])
    state["generators"] = _bits(g.state.numpy() for g in _generators(m))
    # the epoch bookkeeping a step updates (read by no update, held equal all the same)
    state["bookkeeping"] = _bits([m._contrib_means._state.numpy()]
                                 + [v.numpy() for acc in (m.nonfinite_grad_steps, m._dir_head_acc, m._dir_gauss_acc,
                                                          m._pit_acc) for v in acc.variables]
                                 + [acc._value.numpy() for acc in m._var_floor_counters.values()])
    return state


def _zero_bookkeeping(sweep):
    """Zero the epoch accumulators a step adds to (``_ModelSweep.reset`` leaves them: they never reach an update, and
    they add up across sweeps), so that two runs start from the same state, bookkeeping included."""
    m = sweep.model
    m._reset_light_accumulators()
    for acc in (*m._step_means.values(), m.nonfinite_grad_steps, m._dir_head_acc, m._dir_gauss_acc, m._pit_acc):
        acc.reset_state()


def _independent_eval_loss(model, arrays):
    """The objective's total on all the windows from ``model(x, training=False)``, called as ``test_step`` calls it."""
    import tensorflow as tf

    x, y, lc, ext = (tf.constant(a) for a in arrays)
    y_pred = model(x, training=False)
    return float(model.custom_loss(x, y, y_pred[:3 * model.n_horizons], lc, ext, vacuum_overflow=None).total)


@pytest.mark.parametrize("graph", [False, pytest.param(True, marks=pytest.mark.slow)], ids=["eager", "graph"])
def test_the_evaluation_changes_no_training_state_and_equals_an_independent_forward_pass(graph, tiny_yaml_file,
                                                                                          run_eagerly):
    """v3 SPEC section 2 (NT-407 criterion 2): from the same state, the sweep with the evaluation after each step and
    the sweep without it give bit-identical training losses, gradient norms and final state (CPU); one evaluation
    leaves every training state as it was; ``eval_loss`` at steps 0, 1 and the last equals an independent forward pass
    in inference mode. ``graph``: the step and the evaluation traced as in a real run (each traced once)."""
    import tensorflow as tf

    tf.config.run_functions_eagerly(not graph)
    sweep, lrs, arrays = _tiny_sweep(tiny_yaml_file, curve="eval", calibrate=True)
    assert _generators(sweep.model)                                    # the noise layer's seeded generator at least
    last = len(lrs) - 1
    for group in lr.GROUPS:
        sweep.curve = "train"                                          # A: the steps alone
        sweep.reset()
        _zero_bookkeeping(sweep)
        step = sweep.step_fn(group)
        rows_a = [step(k, float(rate)) for k, rate in enumerate(lrs)]
        state_a = _training_state(sweep)
        sweep.curve = "eval"                                           # B: each step followed by the evaluation
        sweep.reset()
        _zero_bookkeeping(sweep)
        step = sweep.step_fn(group)
        rows_b, kept = [], {}
        for k, rate in enumerate(lrs):
            rows_b.append(step(k, float(rate)))
            if k in (0, 1, last):
                kept[k] = sweep.model.get_weights()
        state_b = _training_state(sweep)
        for col in ("loss", "grad_norm_main", "grad_norm_indicator"):
            assert _bits(r[col] for r in rows_a) == _bits(r[col] for r in rows_b), (group, col)
        assert state_a == state_b, group
        assert all(set(r) >= {"eval_loss", "masked_train", "masked_eval", "ind_logit_move", "eval_seconds"}
                   for r in rows_b)
        # one evaluation, on its own, leaves every training state as it was
        before = _training_state(sweep)
        sweep._eval_fn(*sweep._block)
        assert _training_state(sweep) == before, group
        # eval_loss at steps 0, 1 and the last: the objective after that step's update, from an independent pass
        for k, weights in kept.items():
            sweep.model.set_weights(weights)
            independent = _independent_eval_loss(sweep.model, arrays)
            if graph:      # the traced evaluation may round its sums differently (Grappler's arithmetic rewrite)
                assert rows_b[k]["eval_loss"] == pytest.approx(independent, rel=1e-6, abs=0.0), (group, k)
            else:
                assert rows_b[k]["eval_loss"] == independent, (group, k)
        frozen_rows = [r["ind_logit_move"] for r in rows_b]
        assert (frozen_rows == [0.0] * len(rows_b)) == (group == "main")     # the indicator group frozen in main
    if graph:
        assert sweep._fn.experimental_get_tracing_count() == 1             # one traced step, the LR a variable
        assert sweep._eval_fn.experimental_get_tracing_count() == 1


def test_a_masked_term_is_counted_in_the_step_and_in_the_evaluation_and_the_evaluation_counts_nothing(tiny_yaml):
    """A loss weight planted as NaN makes its term non-finite: the objective's guard replaces it with 0 and counts it.
    The step counts it (``masked_train``), the evaluation reports it (``masked_eval``) and puts the counters back, and
    a sweep whose first evaluation is masked is ``masked_at_start`` (it diverges at step 1, ``masked``)."""
    sweep, lrs, _ = _tiny_sweep(tiny_yaml, curve="eval")
    m = sweep.model
    sweep.reset()
    row = sweep.step_fn("main")(0, 1e-3)
    assert (row["masked_train"], row["masked_eval"]) == (0, 0)
    m.lambda_hd = float("nan")
    sweep.reset()
    row = sweep.step_fn("main")(0, 1e-3)
    assert row["masked_train"] >= 1 and row["masked_eval"] >= 1 and math.isfinite(row["eval_loss"])
    before = m._mask_counters._state.numpy().copy()
    sweep._eval_fn(*sweep._block)
    assert np.array_equal(m._mask_counters._state.numpy(), before)
    sweep.reset()
    rows, s = lr.run_sweep(sweep.step_fn("main"), lrs, curve="eval")
    assert (s["status"], s["k_diverge"], s["diverged_on"], len(rows)) == ("masked_at_start", 1, "masked", 2)
    assert s["band"] == _NONE


def test_a_moving_frozen_group_gives_frozen_moved_and_no_edge(tiny_yaml, tmp_path, monkeypatch):
    """NT-407 criterion 1: a planted "frozen" group that trains (its LR 1e-2, not 0.0) is caught by the bit-for-bit
    check after the sweep: status ``frozen_moved``, ``frozen_group_unchanged: false``, no edge. Criterion 4: the
    summary names the v3 SPEC under --other-group alone."""
    monkeypatch.setattr(lr._ModelSweep, "frozen_lr", 1e-2)
    runs = tmp_path / "runs"
    assert _cli([tiny_yaml, "--data-end", _SLICE, "--seeds", "3", "--lr-min", "1e-3", "--lr-max", "1.0",
                 "--steps-per-decade", "2", "--groups", "main", "--other-group", "frozen", "--runs-dir", runs]) == 0
    (run_dir,) = list(runs.iterdir())
    summary = json.loads((run_dir / lr.SUMMARY_FILE).read_text(encoding="utf-8"))
    g = summary["groups"]["main"]
    assert g["status"] == "frozen_moved" and g["frozen_group_unchanged"] is False and g["band"] == _NONE
    assert g["frozen_check"]["group"] == "indicator" and g["frozen_check"]["n_changed"] > 0
    assert g["frozen_check"]["max_abs_change"] > 0 and g["frozen_check"]["non_trainable_unchanged"] is True
    assert (summary["spec"], summary["spec_sha256"]) == (lr.SPEC_V3_PATH, V3_SHA256)
    assert (summary["sweep"]["other_group"], summary["sweep"]["curve"]) == ("frozen", "train")
    with open(run_dir / lr.CURVE_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == lr.CURVE_COLUMNS and {float(r["lr_indicator"]) for r in rows} == {0.01}
    assert json.loads((run_dir / "status.json").read_text(encoding="utf-8"))["main_status"] == "frozen_moved"
    assert lr.derive_band([summary])["main"]["lower"] is None        # no edge reaches a band


# ------------------------------------------------------------------------------------ NT-414: the frozen check
def _plant(monkeypatch, *, guard_steps=(("main", 1), ("main", 2)), write=None):
    """Planted events in a range test's sweeps, run eagerly (``tiny_yaml``: every step runs its Python).

    - At each ``(group, k)`` of ``guard_steps`` the first dense gradient becomes NaN while the loss stays finite, so
      the model's finite-gradient guard zeroes the step's whole update and counts the step in its
      ``nonfinite_grad_steps`` metric: the event of lr_range_v3 test 9 (4 such steps at a main LR of 0.50-1.0).
    - ``write = (group, k, fn)``: ``fn(model)`` runs right after that step (a planted write to a variable).

    Returns the ``(group, k, loss)`` of every step whose gradient was planted."""
    import tensorflow as tf

    from neural_trade.training.custom_model import CustomTrainModel

    at, fired = {}, []
    real_step_fn, real_guard = lr._ModelSweep.step_fn, CustomTrainModel._guard_and_clip

    def step_fn(self, group):
        step = real_step_fn(self, group)

        def planted(k, rate):
            at.update(group=group, k=k)
            try:
                row = step(k, rate)
            finally:
                at.clear()
            if write is not None and (group, k) == tuple(write[:2]):
                write[2](self.model)
            return row
        return planted

    def guard(self, grads, total_loss_val):
        if (at.get("group"), at.get("k")) in guard_steps:
            grads = list(grads)
            i = next(i for i, g in enumerate(grads) if isinstance(g, tf.Tensor))
            grads[i] = grads[i] * float("nan")
            fired.append((at["group"], at["k"], float(total_loss_val)))
        return real_guard(self, grads, total_loss_val)

    monkeypatch.setattr(lr._ModelSweep, "step_fn", step_fn)
    monkeypatch.setattr(CustomTrainModel, "_guard_and_clip", guard)
    return fired


def _frozen_v3_cli(tiny_yaml, runs, *extra):
    return _cli([tiny_yaml, "--data-end", _SLICE, "--seeds", "3", "--lr-min", "1e-3", "--lr-max", "1.0",
                 "--steps-per-decade", "2", "--other-group", "frozen", "--curve", "eval", "--runs-dir", runs, *extra])


def test_a_guard_zeroed_step_moves_only_the_guard_counter_and_the_frozen_sweep_keeps_its_curve_s_status(
        tiny_yaml, tmp_path, monkeypatch):
    """NT-414 criterion 2, the defect (lr_range_v3 F1): in a frozen sweep, the steps the finite-gradient guard zeroes
    (a non-finite gradient, a finite loss) move the guard's counter, the variable of the ``nonfinite_grad_steps``
    metric, and no weight. The frozen check leaves the metric's variable out and lists it apart, so the sweep keeps
    the status and the band its curve gives. The base compared every non-trainable weight and read ``frozen_moved``,
    as test 9 did."""
    fired = _plant(monkeypatch)
    runs = tmp_path / "runs"
    assert _frozen_v3_cli(tiny_yaml, runs) == 0
    assert [(g, k) for g, k, _ in fired] == [("main", 1), ("main", 2)]
    assert all(math.isfinite(loss) for *_, loss in fired)             # the loss was finite: only the gradient was not
    (run_dir,) = list(runs.iterdir())
    summary = json.loads((run_dir / lr.SUMMARY_FILE).read_text(encoding="utf-8"))
    g = summary["groups"]["main"]
    fc = g["frozen_check"]
    assert g["status"] != "frozen_moved" and g["frozen_group_unchanged"] is True and fc["unchanged"] is True, fc
    assert fc["non_trainable_changed"] == [] and fc["non_trainable_unchanged"] is True
    assert (fc["metric_variables"], fc["metric_variables_changed"]) == ([_GUARD_COUNTER], [_GUARD_COUNTER])
    assert (fc["n_changed"], fc["max_abs_change"], fc["n_non_trainable"], fc["n_metric_variables"]) == (0, 0.0, 1, 1)
    # the status and the band are the curve's own (v3 SPEC section 3)
    with open(run_dir / lr.CURVE_FILE, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["group"] == "main"]
    assert len(rows) >= 3 and all(math.isfinite(float(r["loss"])) for r in rows[1:3])
    curve = lr.analyse_curve_v3(lr.lr_schedule(1e-3, 1.0, 2), [float(r["loss"]) for r in rows],
                                [float(r["eval_loss"]) for r in rows], [int(r["masked_eval"]) for r in rows])
    assert (g["status"], g["band"]) == (curve["status"], curve["band"])
    # the indicator sweep had no zeroed step: the counter restarts with the weights at every sweep's start
    fi = summary["groups"]["indicator"]["frozen_check"]
    assert fi["unchanged"] is True and fi["metric_variables_changed"] == []
    assert json.loads((run_dir / "status.json").read_text(encoding="utf-8"))["main_status"] == g["status"]


@pytest.mark.parametrize("moved", ["frozen_variable", "fitted_statistic"])
def test_a_real_move_beside_a_guard_zeroed_step_is_frozen_moved_and_the_record_names_it(moved, tiny_yaml, tmp_path,
                                                                                      monkeypatch):
    """NT-414 criterion 2: beside guard-zeroed steps that move the counter, the check still catches what it is for.
    ``frozen_variable``: the planted "frozen" group trains (its LR 1e-2, not 0.0). ``fitted_statistic``: a
    non-trainable weight that is not a metric's, the trunk normaliser's mean (``TRUNK_INPUT_NORM: standardize``), is
    written once during the sweep. Each gives ``frozen_moved`` and no edge, and the record names what moved, with the
    counter listed apart; the base named the counter as a moved non-trainable weight beside it."""
    sets, write = [], None
    if moved == "frozen_variable":
        monkeypatch.setattr(lr._ModelSweep, "frozen_lr", 1e-2)
    else:
        sets = ["--set", "TRUNK_INPUT_NORM=standardize"]

        def bump(model):
            (mean,) = [w for w in model.non_trainable_weights if w.name == "trunk_input_norm/mean:0"]
            mean.assign_add(np.full(mean.shape, 1e-3, dtype="float32"))
        write = ("main", 1, bump)
    fired = _plant(monkeypatch, write=write)
    runs = tmp_path / "runs"
    assert _frozen_v3_cli(tiny_yaml, runs, "--groups", "main", *sets) == 0
    assert [(g, k) for g, k, _ in fired] == [("main", 1), ("main", 2)]
    (run_dir,) = list(runs.iterdir())
    summary = json.loads((run_dir / lr.SUMMARY_FILE).read_text(encoding="utf-8"))
    g = summary["groups"]["main"]
    fc = g["frozen_check"]
    assert g["status"] == "frozen_moved" and g["frozen_group_unchanged"] is False and g["band"] == _NONE
    if moved == "frozen_variable":
        assert fc["non_trainable_changed"] == [] and fc["non_trainable_unchanged"] is True, fc
        assert fc["n_changed"] > 0 and fc["max_abs_change"] > 0.0
    else:
        assert fc["non_trainable_changed"] == ["trunk_input_norm/mean:0"] and fc["non_trainable_unchanged"] is False, fc
        assert (fc["n_changed"], fc["max_abs_change"], fc["n_non_trainable"]) == (0, 0.0, 3)
    assert fc["unchanged"] is False and fc["metric_variables_changed"] == [_GUARD_COUNTER]


def test_the_frozen_check_finds_metric_variables_by_ownership_not_by_name(tiny_yaml):
    """NT-414 criterion 1: a variable is left out because a ``tf.keras.metrics.Metric`` the model tracks owns it,
    whatever its name. A planted non-trainable weight named like the guard's counter (``total``) that no metric owns is
    compared, and its move is a breach; a planted metric whose variable is named like a fitted statistic (``mean``)
    is left out and listed, and its move is only read."""
    import tensorflow as tf

    class Planted(tf.keras.metrics.Metric):
        def __init__(self):
            super().__init__(name="planted_metric")
            self.stat = self.add_weight(name="mean", initializer="zeros")

        def update_state(self, x):
            self.stat.assign_add(x)

        def result(self):
            return self.stat

    sweep, _, _ = _tiny_sweep(tiny_yaml)
    m = sweep.model
    m.planted_total = tf.Variable(0.0, trainable=False, name="total")       # tracked: a non-trainable weight
    m.planted_metric = Planted()                                            # tracked: a metric of the model
    names = [w.name for w in m.non_trainable_weights]
    assert names.count("total:0") == 2 and "mean:0" in names and len(names) == 3
    start = sweep.snapshot()
    m.planted_metric.update_state(1.0)
    m.nonfinite_grad_steps.update_state(1.0)
    check = sweep.frozen_check("main", start)
    assert check["unchanged"] is True and check["non_trainable_changed"] == [], check
    assert sorted(check["metric_variables_changed"]) == [_GUARD_COUNTER, "planted_metric/mean:0"]
    assert sorted(check["metric_variables"]) == [_GUARD_COUNTER, "planted_metric/mean:0"]
    assert (check["n_non_trainable"], check["n_metric_variables"]) == (3, 2)
    m.planted_total.assign(1.0)
    check = sweep.frozen_check("main", start)
    assert check["unchanged"] is False and check["non_trainable_changed"] == ["total:0"], check
    owned = lr.metric_variables(m)
    assert sorted(owned[id(w)] for w in m.non_trainable_weights if id(w) in owned) == sorted(
        [_GUARD_COUNTER, "planted_metric/mean:0"])
    assert id(m.planted_total) not in owned


@pytest.mark.parametrize("other_group", ["frozen", "configured"])
def test_the_command_under_the_eval_curve(other_group, tiny_yaml, tmp_path, capsys):
    """The v3 options end to end: the run directory, the v3 SPEC and its sha256 in the summary (criterion 4), the
    sweep block, the curve's columns and the v3 statuses; under ``frozen`` the frozen LR column is 0.0, the frozen
    check passes and the indicator logits never move in the main sweep."""
    runs = tmp_path / "runs"
    assert _cli([tiny_yaml, "--data-end", _SLICE, "--seeds", "3", "--lr-min", "1e-3", "--lr-max", "1.0",
                 "--steps-per-decade", "2", "--other-group", other_group, "--curve", "eval", "--runs-dir", runs]) == 0
    printed = json.loads(capsys.readouterr().out)
    run_dir = Path(printed[0]["run_dir"])
    summary = json.loads((run_dir / lr.SUMMARY_FILE).read_text(encoding="utf-8"))
    assert (summary["spec"], summary["spec_sha256"]) == (lr.SPEC_V3_PATH, V3_SHA256)
    assert summary["sweep"] == {"lr_lo": 1e-3, "lr_hi": 1.0, "steps_per_decade": 2, "beta": 0.9, "diverge_rise": 3.0,
                                "min_descent": 0.01, "lower_divisor": 10.0, "upper_divisor": 3.0,
                                "other_group": other_group, "curve": "eval", "deterministic_gru": False}
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["lr_range"]["spec"] == lr.SPEC_V3_PATH and meta["lr_range"]["curve"] == "eval"
    for key in ("first_eval_s", "sec_per_eval", "eval_trace_s", "gpu_part_s"):
        assert summary["timing"][key] is not None, key
    with open(run_dir / lr.CURVE_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == lr.CURVE_COLUMNS_EVAL
    by = {g: [r for r in rows if r["group"] == g] for g in lr.GROUPS}
    for group, g in summary["groups"].items():
        assert g["status"] in lr.STATUSES_V3 and set(g["band"]) == set(_NONE), (group, g)
        assert len(by[group]) == g["steps"] and g["descent"] is not None and g["rebound"] is not None
        assert [float(r["smoothed"]) for r in by[group]] == pytest.approx(_smooth([float(r["eval_loss"])
                                                                                    for r in by[group]]))
        assert g["eval_loss_first"] == float(by[group][0]["eval_loss"]) and g["masked_eval_first"] == 0
        assert g["k_configured_indicator"] == 1                       # 5e-3 is nearest to 10^(-2.5) on this grid
        assert ("frozen_check" in g) == (other_group == "frozen")
    main_moves = [float(r["ind_logit_move"]) for r in by["main"]]
    if other_group == "frozen":
        assert {float(r["lr_indicator"]) for r in by["main"]} == {0.0}
        assert {float(r["lr_main"]) for r in by["indicator"]} == {0.0}
        assert main_moves == [0.0] * len(main_moves)
        assert all(g["frozen_group_unchanged"] is True for g in summary["groups"].values())
        assert summary["groups"]["main"]["fixed_lr_indicator"] == 0.0
        assert summary["groups"]["indicator"]["fixed_lr_main"] == 0.0
    else:
        assert all(float(r["lr_indicator"]) == pytest.approx(5e-3) for r in by["main"])
        assert max(main_moves) > 0.0                                   # the indicator group trains at its own LR
    assert max(float(r["ind_logit_move"]) for r in by["indicator"]) > 0.0
    assert printed[0]["groups"]["main"]["rebound"] == summary["groups"]["main"]["rebound"]
