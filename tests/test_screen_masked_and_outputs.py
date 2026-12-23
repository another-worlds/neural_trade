"""The screen's masked-step rule (NT-390) and its end-of-trial output checks (NT-358).

NT-390: the screen decides masked loss terms from the guard sites' own counters (``masked_<site>``,
``val_masked_<site>``), which run on every step, so a planted masked CRPS step fails the trial at
``TRAIN_METRICS_EVERY`` 1 and 10 alike (before, only the NaN step mean at a logged step caught it).

NT-358: at each trial's end the monitor's own output probe measures the spread of P(up), sigma against
the target's spread and the Bi-GRU saturation on the trial's validation windows, and the monitor's own
detectors judge them at the thresholds of the run's ``MONITOR_THRESHOLDS`` file. A collapsed head fails
the trial.
"""
from __future__ import annotations

import numpy as np
import pytest

from neural_trade.core.config import Config  # import neural_trade before tensorflow (CUDA DLLs on PATH)
import tensorflow as tf
from neural_trade.experiments import screen as sc
from neural_trade.experiments.screen import (DEFAULT_MAX_MASKED_STEPS, OUTPUT_DETECTORS, ScreenError, ScreenSpec,
                                             _GradNormSampler, _health_from_history, _output_checks, apply_rules,
                                             build_trials, run_trial)
from neural_trade.training.monitor import EPOCH_DETECTORS, load_thresholds
from tests.test_screen import SAFE_DATA_END, _stub_trainer, spec_dict


@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("screen_masked_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


class _History:
    def __init__(self, history):
        self.history = history


def _health(history):
    return _health_from_history(_History(history), _GradNormSampler(20.0), Config())


def _base_history(**extra):
    h = {"loss": [1.0, 0.8], "val_loss": [1.1, 0.9], "crps_loss": [0.5, 0.4]}
    h.update(extra)
    return h


# ------------------------------------------------------------------ NT-390: masked steps
def test_masked_steps_are_read_per_guard_site_from_the_counters_train_and_val_apart():
    h = _health(_base_history(masked_crps_loss=[2.0, 1.0], masked_soft_ece_loss=[0.0, 0.0],
                              masked_total_loss=[0.0, 3.0], val_masked_crps_loss=[0.0, 1.0]))
    assert h["masked_steps"] == {"crps_loss": 3, "total_loss": 3}
    assert h["val_masked_steps"] == {"crps_loss": 1}
    ok, reasons = apply_rules(h, {"finite": True})
    assert not ok
    assert any("masked training steps per guard site > 0: crps_loss 3, total_loss 3" in r for r in reasons)
    assert any("masked validation batches per guard site > 0: crps_loss 1" in r for r in reasons)


def test_a_clean_history_has_no_masked_steps_and_passes():
    h = _health(_base_history(masked_crps_loss=[0.0, 0.0], val_masked_crps_loss=[0.0, 0.0]))
    assert h["masked_steps"] == {} and h["val_masked_steps"] == {}
    assert apply_rules(h, {"finite": True}) == (True, [])


def test_the_masked_rule_applies_by_default_and_a_spec_can_raise_or_switch_it_off():
    assert DEFAULT_MAX_MASKED_STEPS == 0
    h = {"finite": True, "masked_steps": {"soft_ece_loss": 2}, "val_masked_steps": {}}
    assert apply_rules(h, {})[0] is False
    assert apply_rules(h, {"max_masked_steps": 1})[0] is False
    assert apply_rules(h, {"max_masked_steps": 2}) == (True, [])
    assert apply_rules(h, {"max_masked_steps": None}) == (True, [])


def test_the_masked_verdict_is_the_same_whatever_the_logging_cadence():
    """The same trajectory logged at TRAIN_METRICS_EVERY 1 (the masked step's NaN reaches the step mean, as in a run
    logged before NT-387 or in strict mode) and 10 (it does not): the counters are identical, so the verdict is too."""
    every_1 = _base_history(crps_loss=[float("nan"), 0.4], masked_crps_loss=[1.0, 0.0])
    every_10 = _base_history(crps_loss=[0.5, 0.4], masked_crps_loss=[1.0, 0.0])
    v1 = apply_rules(_health(every_1), {"finite": True})
    v10 = apply_rules(_health(every_10), {"finite": True})
    assert v1[0] is False and v10[0] is False
    masked = "masked training steps per guard site > 0: crps_loss 1"
    assert masked in v1[1] and masked in v10[1]


@pytest.mark.parametrize("value", [-1, 1.5, True, "0"])
def test_spec_refuses_a_bad_max_masked_steps(bars_csv, value):
    with pytest.raises(ScreenError, match="max_masked_steps"):
        ScreenSpec.from_dict(spec_dict(bars_csv, rules={"max_masked_steps": value}))


def test_spec_refuses_a_non_bool_output_checks(bars_csv):
    with pytest.raises(ScreenError, match="output_checks"):
        ScreenSpec.from_dict(spec_dict(bars_csv, rules={"output_checks": 1}))


def test_spec_accepts_the_new_rules(bars_csv):
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, rules={"max_masked_steps": None, "output_checks": False}))
    assert spec.rules == {"max_masked_steps": None, "output_checks": False}


# ------------------------------------------------------------------ NT-358: output checks
N_H, WINDOW = 3, 12


def _toy_model(*, p_up="input", sigma="input"):
    """A model with the base network's output layout (price, P(up), variance per horizon, then the vacuum head) and a
    Bi-GRU. ``p_up='constant'`` makes P(up) ignore the input; ``sigma='collapsed'`` / ``'exploded'`` pins the
    variance at 1e-14 / 1e6 (sigma 1e-7 / 1e3 against a target spread of about 1)."""
    tf.random.set_seed(0)
    x = tf.keras.Input((WINDOW, 1))
    h = tf.keras.layers.Bidirectional(tf.keras.layers.GRU(4))(x)
    outs = []
    for i in range(N_H):
        outs.append(tf.keras.layers.Dense(1, name=f"price_{i}")(h))
        if p_up == "constant":
            outs.append(tf.keras.layers.Dense(1, activation="sigmoid", kernel_initializer="zeros", name=f"dir_{i}")(h))
        else:
            outs.append(tf.keras.layers.Dense(1, activation="sigmoid", kernel_initializer=tf.keras.initializers.
                                              RandomNormal(stddev=3.0, seed=i), name=f"dir_{i}")(h))
        var = tf.keras.layers.Dense(1, activation="softplus", name=f"var_{i}")(h)
        if sigma == "collapsed":
            var = tf.keras.layers.Lambda(lambda v: v * 0.0 + 1e-14, name=f"varc_{i}")(var)
        elif sigma == "exploded":
            var = tf.keras.layers.Lambda(lambda v: v * 0.0 + 1e6, name=f"vare_{i}")(var)
        outs.append(var)
    outs.append(tf.keras.layers.Dense(1, name="vacuum")(h))
    return tf.keras.Model(x, outs)


def _val_block(n=300):
    rng = np.random.default_rng(0)
    return {"X": rng.normal(size=(n, WINDOW, 1)).astype("float32"),
            "y_scaled": rng.normal(size=(n, N_H)).astype("float32")}


def test_a_healthy_head_passes_the_output_checks_and_records_every_statistic():
    checks = _output_checks(_toy_model(), _val_block(), Config())
    assert checks.get("error") is None, checks
    assert checks["fired"] == [], checks["detectors"]
    assert checks["thresholds"] == "v2" and checks["thresholds_file"] == "configs/monitor_thresholds_v2.yaml"
    assert checks["n_windows"] == load_thresholds("v2").probe_samples == 256
    assert set(checks["stats"]) == ({f"probe/{k}_h{i}" for i in range(N_H) for k in ("p_up_std", "sigma_ratio")}
                                    | {"probe/gru_saturation"})
    assert set(checks["detectors"]) == set(OUTPUT_DETECTORS)
    th = load_thresholds("v2")
    for name, d in checks["detectors"].items():   # the monitor's own thresholds and operators
        assert d["threshold"] == th.spec(name)["threshold"] and d["op"] == th.spec(name).get("op", EPOCH_DETECTORS[name].op)
        assert d["value"] is not None
    assert checks["seconds"] > 0
    assert apply_rules({"finite": True, "output_checks": checks}, {}) == (True, [])


@pytest.mark.parametrize("planted, detector", [({"p_up": "constant"}, "p_up_constant"),
                                               ({"sigma": "collapsed"}, "sigma_collapse"),
                                               ({"sigma": "exploded"}, "sigma_explode")])
def test_a_planted_collapsed_head_fails_the_trial(planted, detector):
    checks = _output_checks(_toy_model(**planted), _val_block(), Config())
    assert checks.get("error") is None, checks
    assert detector in checks["fired"], checks["detectors"]
    ok, reasons = apply_rules({"finite": True, "output_checks": checks}, {"finite": True})
    assert not ok and any(r.startswith(f"output check {detector}:") for r in reasons), reasons
    assert apply_rules({"finite": True, "output_checks": checks}, {"output_checks": False}) == (True, [])


def test_the_thresholds_follow_the_runs_monitor_thresholds_file():
    """v1's p_up_constant threshold differs from v2's: the check reads the file the run's Config names."""
    v1, v2 = load_thresholds("v1"), load_thresholds("v2")
    checks = _output_checks(_toy_model(), _val_block(), Config(MONITOR_THRESHOLDS="v1"))
    assert checks["thresholds"] == "v1"
    for name in OUTPUT_DETECTORS:
        assert checks["detectors"][name]["threshold"] == v1.spec(name).get("threshold")
    assert any(v1.spec(n).get("threshold") != v2.spec(n).get("threshold") for n in OUTPUT_DETECTORS)


def test_a_check_that_cannot_run_fails_the_trial_with_its_error():
    checks = _output_checks(_toy_model(), {"X": np.zeros((0, WINDOW, 1), "float32"), "y_scaled": None}, Config())
    assert "no validation windows" in checks["error"]
    ok, reasons = apply_rules({"finite": True, "output_checks": checks}, {})
    assert not ok and reasons[0].startswith("output checks could not run")


def test_run_trial_fails_a_row_whose_output_check_fired(bars_csv):
    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0]))
    trial = build_trials(spec)[0]
    fired = {"thresholds": "v2", "thresholds_file": "configs/monitor_thresholds_v2.yaml", "fired": ["p_up_constant"],
             "detectors": {"p_up_constant": {"value": 0.0, "threshold": 0.0008957, "op": "lt", "detail": "std"}},
             "stats": {}, "seconds": 0.1}

    def trainer(cfg, cache, *, calibrate):
        health, auc, timings = _stub_trainer(cfg, cache, calibrate=calibrate)
        health["output_checks"] = fired
        return health, auc, timings

    row = run_trial(trial, spec, {}, trainer=trainer)
    assert row["passed"] is False
    assert row["reasons"] == ["output check p_up_constant: 0.0 < 0.0008957 (std; thresholds "
                              "configs/monitor_thresholds_v2.yaml)"]
    assert row["health"]["output_checks"]["fired"] == ["p_up_constant"]


# ------------------------------------------------------------------ real CPU training
def _masked_spec(bars_csv, every):
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0])
    s["overrides"].update(BATCH_SIZE=32, TRAIN_METRICS_EVERY=every)
    s["grid"] = {"axes": {}}
    s["run"] = {"calibrate": False, "epochs": 1}
    s["rules"] = {"finite": True, "max_nonfinite_grad_steps": 0, "max_clipped_share": 1.0,
                  "min_train_loss_drop": -10.0, "max_term_share": 1.0, "clip_skip_epochs": 0}
    return ScreenSpec.from_dict(s)


@pytest.mark.slow
def test_planted_masked_crps_steps_give_the_same_verdict_at_train_metrics_every_1_and_10(bars_csv, monkeypatch):
    """qa-deep's reproduction on NT-385 (D:/Разобрать/nt/nt_qa/nt385/c3_screen.py), on the synthetic bars: the CRPS
    term is NaN on training steps 3 and 5 (optimizer.iterations 2 and 4, read before the update; validation runs at a
    later iteration). At TRAIN_METRICS_EVERY 1 both are logged steps, at 10 neither is. The guard's counter counts both
    at either cadence, and the trial fails at both on the same reason. The history is finite at both: since NT-387 the
    CRPS step means count a masked step's term as 0, as it entered the total, so the counters alone decide (before,
    the NaN step mean at TRAIN_METRICS_EVERY 1 also failed ``finite``)."""
    import neural_trade.losses.functions as lf

    real = lf.crps_gaussian_loss
    mask_at = tf.constant([2, 4], tf.int64)

    def planted(model, *a, **k):
        v = real(model, *a, **k)
        opt = getattr(model, "optimizer", None)
        if opt is None:
            return v
        hit = tf.reduce_any(tf.equal(mask_at, tf.cast(opt.iterations, tf.int64)))
        return tf.where(hit, tf.fill(tf.shape(v), float("nan")), v)

    monkeypatch.setattr(lf, "crps_gaussian_loss", planted)
    rows = {}
    for every in (1, 10):
        spec = _masked_spec(bars_csv, every)
        rows[every] = run_trial(build_trials(spec)[0], spec, {})
    for every, row in rows.items():
        assert row["passed"] is False, (every, row["reasons"])
        assert row["health"]["masked_steps"].get("crps_loss") == 2, (every, row["health"]["masked_steps"])
        assert "masked training steps per guard site > 0: crps_loss 2" in row["reasons"], (every, row["reasons"])
        assert row["health"]["finite"] is True, (every, row["reasons"])     # NT-387: no NaN step mean, at 1 either
        assert "non-finite value in the training history" not in row["reasons"], (every, row["reasons"])


@pytest.mark.slow
def test_a_real_trial_records_its_output_checks_and_masked_counters(bars_csv):
    spec = _masked_spec(bars_csv, 1)
    row = run_trial(build_trials(spec)[0], spec, {})
    h = row["health"]
    assert h["masked_steps"] == {} and h["val_masked_steps"] == {}
    oc = h["output_checks"]
    assert oc.get("error") is None, oc
    assert oc["thresholds"] == "v2" and set(oc["detectors"]) == set(OUTPUT_DETECTORS)
    assert all(d["value"] is not None for d in oc["detectors"].values()), oc["detectors"]
    assert sc.OUTPUT_DETECTORS == ("p_up_constant", "sigma_collapse", "sigma_explode", "gru_saturation")
