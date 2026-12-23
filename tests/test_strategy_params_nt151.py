"""NT-151 and NT-079: strategy parameters are refused loudly, naming the key.

* a threshold a strategy sets from the calibration block itself is refused as a parameter (it was dropped
  without a word);
* a params file's ``params`` belong to its own strategy (``--strategy liberal --params enhanced_default.yaml``
  applied enhanced's knobs to liberal);
* a params file's ``backtest.random_seeds`` reaches the backtest when ``--random-seeds`` is absent;
* the enhanced strategy's tier cut-offs and offsets are fields with the values the code had;
* the values of a strategy fitted on the calibration block are checked without one (NT-079).

Also NT-057 (3): ``neural-trade backtest`` prints the matched null's size, band and gross percentile. The
command's bundle is replaced by a stand-in, so no TensorFlow is loaded.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.evaluation.frame import HORIZONS, PredictionFrame
from neural_trade.strategy import BacktestConfig, Bars, SignalFrame, Strategies, build_strategy, run_backtest
from neural_trade.strategy.params import (backtest_params, build_backtest_config, check_strategy_params, load_params,
                                          resolve_strategy)
from neural_trade.strategy.strategies import EnhancedMultiHorizonStrategy, fitted_params

REPO = Path(__file__).resolve().parent.parent
ENHANCED_YAML = REPO / "configs" / "strategies" / "enhanced_default.yaml"


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    close = 100_000 + np.cumsum(rng.normal(0, 40, n + 20))
    lc = close[:n]
    y = np.stack([close[h:n + h] - lc for h in (10, 15, 20)], 1)
    delta = y * 0.6 + rng.normal(0, 60, (n, 3))
    prob = 1 / (1 + np.exp(-delta / 40))
    var = rng.uniform(0.2, 1.5, (n, 3))
    f = PredictionFrame(y, lc, {h: delta[:, i] for i, h in enumerate(HORIZONS)},
                        {h: prob[:, i] for i, h in enumerate(HORIZONS)},
                        {h: var[:, i] for i, h in enumerate(HORIZONS)}, 250.0)
    return f, Bars.from_close(lc)


@pytest.fixture(scope="module")
def cal():
    f, _ = _frame(600, seed=3)
    return SignalFrame.build(f, 1.0)


# ------------------------------------------------------------------ (1) derived thresholds
@pytest.mark.parametrize("key", ["long_above", "short_below", "median"])
def test_a_derived_line_of_calibrated_quantile_is_refused_naming_it(cal, key):
    with pytest.raises(InvalidConfigurationError, match=key):
        build_strategy("calibrated_quantile", {key: 0.7}, calibration=cal)
    table = {0.9: 0.6, 0.1: 0.4, 0.5: 0.5}                 # a stored quantile table, as a bundle carries
    with pytest.raises(InvalidConfigurationError, match=key):
        build_strategy("calibrated_quantile", {key: 0.7}, calibration=table)
    with pytest.raises(InvalidConfigurationError, match=key):   # the class's own path refuses it too
        Strategies.get("calibrated_quantile").from_calibration(cal, **{key: 0.7})


def test_every_fitted_field_is_refused_naming_it(cal):
    fitted = {n: fitted_params(Strategies.get(n)) for n in Strategies.list_names()}
    assert fitted["calibrated_quantile"] == ("long_above", "short_below", "median")
    assert fitted["vol_target"] == ("sigma_star",) and fitted["gated_ta"] == ("gate",)
    assert fitted["vol_regime_long"] == ("in_below", "out_above") and fitted["enhanced_multi_horizon"] == ()
    for name, keys in fitted.items():
        for key in keys:
            with pytest.raises(InvalidConfigurationError, match=key):
                build_strategy(name, {key: 0.001}, calibration=cal)
            with pytest.raises(InvalidConfigurationError, match=key):
                check_strategy_params(name, {key: 0.001})
            with pytest.raises(InvalidConfigurationError, match=key):     # the class's own path
                Strategies.get(name).from_calibration(cal, **{key: 0.001})


def test_the_fitted_lines_are_still_set_from_the_calibration_block(cal):
    s = build_strategy("calibrated_quantile", {"entry_quantile": 0.8}, calibration=cal)
    assert s.long_above == pytest.approx(np.quantile(cal.weighted_direction, 0.8))
    assert s.short_below == pytest.approx(np.quantile(cal.weighted_direction, 0.2))


# ------------------------------------------------------------------ (2) a params file for another strategy
def test_a_params_file_for_another_strategy_is_refused_naming_both():
    data = load_params(ENHANCED_YAML)
    with pytest.raises(InvalidConfigurationError, match="'enhanced_multi_horizon'.*'liberal'"):
        resolve_strategy(data, "liberal")
    # its own strategy, named or not, takes its params
    assert resolve_strategy(data, None) == ("enhanced_multi_horizon", data["params"])
    assert resolve_strategy(data, "enhanced_multi_horizon")[0] == "enhanced_multi_horizon"
    # a file without params (costs only) goes with any strategy; one without a strategy key is the default's
    assert resolve_strategy({"backtest": {"fee_bps": 1.0}}, "liberal") == ("liberal", {})
    with pytest.raises(InvalidConfigurationError, match=Strategies.default):
        resolve_strategy({"params": {"size": 0.5}}, "liberal")
    assert resolve_strategy({}, None) == (Strategies.default, {})


def test_the_backtest_command_refuses_another_strategys_params_before_loading_anything(tmp_path, capsys):
    from neural_trade.cli import main

    rc = main(["backtest", "--artifacts", str(tmp_path / "no_bundle"), "--csv", str(tmp_path / "no.csv"),
               "--strategy", "liberal", "--params", str(ENHANCED_YAML), "--out", str(tmp_path / "out")])
    assert rc == 2 and not (tmp_path / "out").exists()
    err = capsys.readouterr().err            # the CLI logs to stderr
    assert "backtest refused" in err and "'enhanced_multi_horizon'" in err and "'liberal'" in err


# ------------------------------------------------------------------ (3) random_seeds from the file
def test_backtest_random_seeds_from_the_file_unless_the_flag_is_given():
    data = {"backtest": {"random_seeds": 7, "fee_bps": 1.0}}
    assert build_backtest_config(backtest_params(data)).random_seeds == 7
    assert build_backtest_config(backtest_params(data, random_seeds=3)).random_seeds == 3
    assert build_backtest_config(backtest_params({})).random_seeds == BacktestConfig().random_seeds == 100
    from neural_trade.cli import build_parser

    args = build_parser().parse_args(["backtest", "--artifacts", "a", "--csv", "b"])
    assert args.random_seeds is None          # absent: the file's value holds


# ------------------------------------------------------------------ the enhanced strategy's tiers
def test_the_enhanced_tiers_are_fields_with_the_old_values():
    s = EnhancedMultiHorizonStrategy()
    assert (s.high_tier_confidence, s.high_tier_strength, s.standard_tier_confidence, s.standard_tier_strength,
            s.high_tier_threshold_reduction, s.low_tier_threshold_increase) == (0.7, 0.5, 0.5, 0.35, 0.05, 0.07)


def _tier_frame(conf, strength):
    return types.SimpleNamespace(avg_confidence=np.array([conf]), strength=np.array([strength]))


@pytest.mark.parametrize("conf, strength, tier", [(0.71, 0.51, "high"), (0.7, 0.51, "standard"),
                                                  (0.71, 0.5, "standard"), (0.51, 0.36, "standard"),
                                                  (0.5, 0.36, "low"), (0.51, 0.35, "low")])
def test_the_tier_cut_offs_are_strict_and_read_from_the_fields(conf, strength, tier):
    s = EnhancedMultiHorizonStrategy()
    got, thr = s._tier(_tier_frame(conf, strength), 0)
    assert got == tier
    assert thr == {"high": 0.45 - 0.05, "standard": 0.45, "low": 0.45 + 0.07}[tier]   # bit for bit
    moved = EnhancedMultiHorizonStrategy(high_tier_confidence=0.2, high_tier_strength=0.1,
                                         high_tier_threshold_reduction=0.1)
    assert moved._tier(_tier_frame(0.51, 0.36), 0) == ("high", 0.45 - 0.1)
    assert EnhancedMultiHorizonStrategy(standard_tier_confidence=0.9)._tier(_tier_frame(0.8, 0.4), 0)[0] == "low"
    assert EnhancedMultiHorizonStrategy(low_tier_threshold_increase=0.2)._tier(_tier_frame(0.1, 0.1), 0)[1] == 0.45 + 0.2


def test_a_params_file_can_set_the_tiers(tmp_path):
    from neural_trade.strategy import from_file

    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump({"strategy": "enhanced_multi_horizon",
                                    "params": {"standard_tier_strength": 0.3, "low_tier_threshold_increase": 0.1}}),
                    encoding="utf-8")
    strat, _ = from_file(path)
    assert (strat.standard_tier_strength, strat.low_tier_threshold_increase) == (0.3, 0.1)


# ------------------------------------------------------------------ NT-079: values checked without a cal block
@pytest.mark.parametrize("params, key", [({"entry_quantile": 1.5}, "entry_quantile"),
                                         ({"entry_quantile": 0.5}, "entry_quantile"),
                                         ({"entry_quantile": "0.9"}, "entry_quantile"),
                                         ({"entry_quantile": True}, "entry_quantile"),
                                         ({"require_delta_agreement": "yes"}, "require_delta_agreement"),
                                         ({"max_hold": "15"}, "max_hold")])
def test_calibrated_quantile_values_are_refused_without_a_calibration_block(cal, params, key):
    with pytest.raises(InvalidConfigurationError, match=key):
        check_strategy_params("calibrated_quantile", params)
    with pytest.raises(InvalidConfigurationError, match=key):
        build_strategy("calibrated_quantile", params, calibration=cal)


@pytest.mark.parametrize("name, params, key", [("vol_regime_long", {"q_out": 1.2}, "q_out"),
                                               ("gated_ta", {"q": 0.0}, "q"),
                                               ("gated_ta", {"primary": 3}, "primary"),
                                               ("vol_target", {"band": "wide"}, "band")])
def test_variance_strategy_values_are_refused_without_a_calibration_block(name, params, key):
    with pytest.raises(InvalidConfigurationError, match=key):
        check_strategy_params(name, params)


def test_good_values_pass_the_check_without_a_calibration_block():
    check_strategy_params("calibrated_quantile", {"entry_quantile": 0.95, "require_delta_agreement": True})
    check_strategy_params("vol_regime_long", {"q_out": 0.9, "q_in": 0.8})
    check_strategy_params("enhanced_multi_horizon", {"min_agreement": 0.3, "max_hold": 20})
    check_strategy_params("calibrated_quantile", {"entry_quantile": np.float64(0.9), "max_hold": np.int64(10)})


# ------------------------------------------------------------------ the command, end to end (no TensorFlow)
class _Batch:
    def __init__(self, frame):
        self.frame = frame

    def to_prediction_frame(self, scale, mean):
        return self.frame


@pytest.fixture
def fake_bundle(monkeypatch):
    """``Predictor.from_artifacts`` replaced by a stand-in serving a fixed frame on fixed bars, so the command's
    own code runs to the end without a trained bundle."""
    import pandas as pd

    from neural_trade.core.config import Config

    f, bars = _frame(500, seed=5)
    df = pd.DataFrame({"Open": bars.open, "High": bars.high, "Low": bars.low, "Close": bars.close})
    seen = {}

    class FakePredictor:
        config = Config()
        bundle = types.SimpleNamespace(pred_scale=1.0, pred_mean=0.0, meta={"var_scale": 1.0})

        @classmethod
        def from_artifacts(cls, path):
            return cls()

        def predict_windows_frame(self, frame, batch_size=None):
            return _Batch(f), df, np.arange(len(df))

    module = types.ModuleType("neural_trade.serving.predictor")
    module.Predictor = FakePredictor
    monkeypatch.setitem(sys.modules, "neural_trade.serving.predictor", module)
    import neural_trade.strategy as strategy_pkg

    real = strategy_pkg.backtest

    def spy(signals, bars_, strategy, cfg, **kw):
        seen["config"], seen["strategy"] = cfg, strategy
        return real(signals, bars_, strategy, cfg, **kw)

    monkeypatch.setattr(strategy_pkg, "backtest", spy)
    return seen


def _run(tmp_path, *extra, params=None):
    from neural_trade.cli import main

    csv = tmp_path / "bars.csv"
    csv.write_text("Close\n1\n", encoding="utf-8")
    argv = ["backtest", "--artifacts", str(tmp_path), "--csv", str(csv), *extra]
    if params is not None:
        path = tmp_path / "params.yaml"
        path.write_text(yaml.safe_dump(params), encoding="utf-8")
        argv += ["--params", str(path)]
    return main(argv)


def test_the_command_takes_random_seeds_from_the_file(tmp_path, fake_bundle, capsys):
    assert _run(tmp_path, params={"strategy": "enhanced_multi_horizon", "params": {"min_agreement": 0.0},
                                  "backtest": {"random_seeds": 7}}) == 0
    out = json.loads(capsys.readouterr().out)
    assert fake_bundle["config"].random_seeds == 7 and out["random_seeds"] == 7
    assert fake_bundle["strategy"].name == "enhanced_multi_horizon" and fake_bundle["strategy"].min_agreement == 0.0
    assert _run(tmp_path, "--random-seeds", "4", "--strategy", "enhanced_multi_horizon",
                params={"backtest": {"random_seeds": 7}}) == 0
    assert fake_bundle["config"].random_seeds == 4 and json.loads(capsys.readouterr().out)["random_seeds"] == 4


def test_the_command_prints_the_matched_null_beside_its_net_percentile(tmp_path, fake_bundle, capsys):
    """NT-057 (3): the matched size, the 5-95% band and the gross percentile next to the net percentile."""
    assert _run(tmp_path, "--strategy", "enhanced_multi_horizon", "--random-seeds", "5",
                params={"backtest": {"fee_bps": 5.0}}) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_trades"] > 0 and out["random_seeds"] == 5
    for key in ("random_percentile_return", "random_percentile_gross_return", "random_size_frac",
                "random_p05_total_return", "random_p95_total_return"):
        assert out[key] is not None and np.isfinite(out[key]), key
    assert 0.1 <= out["random_size_frac"] < 1.0               # enhanced sizes its orders below 1
    assert out["random_p05_total_return"] <= out["random_p95_total_return"]
