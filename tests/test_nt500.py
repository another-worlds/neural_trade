"""NT-500: the QA gaps next to NT-151 / 079 / 057 / 468.

F1 the technical-analysis rules keep their matched random null in the comparison figure (D-014); only
buy-and-hold, always-flat and one random draw drop it. F2 a scenario's strategy.params get every value check of
the study loader when the scenario validates, not at scoring after training. B1 ``neural-trade backtest`` refuses
a bad backtest value, an unknown strategy and a missing params file in one line with exit 2. B2 calibrated_quantile
refuses a NaN / zero / negative size or hold; the enhanced tiers refuse NaN and values outside their meaning. B3
tests for the mutants QA found alive."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.experiments.scenario import Scenario, ScenarioError
from neural_trade.strategy import BacktestConfig, SignalFrame, backtest, build_strategy
from neural_trade.strategy.params import backtest_params, check_strategy_params
from tests.test_backtest_leftovers_nt468 import _frame

REPO = Path(__file__).resolve().parent.parent
SCENARIOS = REPO / "configs" / "scenarios"


# ------------------------------------------------------------------ F1: the TA rules keep their null
@pytest.fixture(scope="module")
def runs():
    f, bars = _frame(600, seed=8, informative=True)
    sig = SignalFrame.build(f, 1.0)
    cfg = BacktestConfig(random_seeds=5)
    out = {name: backtest(sig, bars, build_strategy(name, params), cfg)
           for name, params in (("ta_ma_cross", {"fast": 3, "slow": 10}), ("buy_and_hold", {}),
                                ("always_flat", {}), ("random_signal", {}))}
    assert out["ta_ma_cross"].summary["n_trades"] > 5
    return out, bars


def test_a_ta_rule_keeps_its_null_and_the_three_baselines_do_not(runs):
    from neural_trade.visualization.trade_analytics import _usable_null, strategy_comparison_figure

    out, bars = runs
    for name, res in out.items():
        null = res.baselines["random_same_freq"]
        assert (_usable_null(res, null) is not None) == (name == "ta_ma_cross"), name
    fig = strategy_comparison_figure(out, bars)
    ticks = list(fig.layout.yaxis2.ticktext)
    (rule_tick,) = [t for t in ticks if t.startswith("ta_ma_cross")]
    assert "of random" in rule_tick
    for name in ("buy_and_hold", "always_flat", "random_signal"):
        assert not [t for t in ticks if t.startswith(name) and "of random" in t], name
    diamonds = [t for t in fig.data if getattr(t.marker, "symbol", None) == "diamond-open"]
    assert len(diamonds) == 1 and len(diamonds[0].x) == 1
    assert [t for t in diamonds[0].text if t.startswith("ta_ma_cross")]


# ------------------------------------------------------------------ F2: the scenario's own check
def _scenario(tmp_path, strategy, params):
    csv = tmp_path / "bars.csv"
    csv.write_text("Close\n1\n", encoding="utf-8")
    return {"schema_version": 1, "name": "nt500", "description": "nt500",
            "overrides": {"CSV_PATH": str(csv), "EPOCHS": 1}, "variants": {"default": {}}, "folds": [-1],
            "seeds": [0], "strategy": {"name": strategy, "params": copy.deepcopy(params)},
            "backtest": {"random_seeds": 5}, "run": {"calibrate": False, "save_artifacts": False}}


@pytest.mark.parametrize("strategy, params, key", [
    ("vol_target", {"sigma_star": 0.01}, "sigma_star"),
    ("vol_regime_long", {"in_below": 0.1}, "in_below"),
    ("calibrated_quantile", {"entry_quantile": 1.5}, "entry_quantile"),
    ("calibrated_quantile", {"entry_quantile": "0.9"}, "entry_quantile"),
    ("calibrated_quantile", {"max_hold": 0}, "max_hold"),
    ("calibrated_quantile", {"size": float("nan")}, "size"),
    ("enhanced_multi_horizon", {"require_consensus_side": 1}, "require_consensus_side"),
])
def test_a_scenario_refuses_bad_strategy_params_before_any_cell_trains(tmp_path, strategy, params, key):
    sc = Scenario.from_dict(_scenario(tmp_path, strategy, params))
    with pytest.raises(ScenarioError, match=key):
        sc.validate()


def test_a_scenario_with_good_params_still_validates(tmp_path):
    Scenario.from_dict(_scenario(tmp_path, "calibrated_quantile", {"entry_quantile": 0.8, "max_hold": 20})).validate()


def test_every_committed_scenario_still_validates():
    paths = sorted(SCENARIOS.glob("*.yaml"))
    assert len(paths) >= 51
    for path in paths:
        sc = Scenario.from_yaml(path)
        sc.validate()
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert sc.strategy.params == dict((raw.get("strategy") or {}).get("params") or {}), path.name


# ------------------------------------------------------------------ B1: one line and exit 2
def _cli(tmp_path, *argv):
    from neural_trade.cli import main

    return main(["backtest", "--artifacts", str(tmp_path / "no_bundle"), "--csv", str(tmp_path / "no.csv"),
                 "--out", str(tmp_path / "out"), *argv])


def _params_file(tmp_path, data, name):
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("case, says", [
    ("max_hold", "max_hold"),
    ("unknown_strategy", "no_such_strategy"),
    ("missing_file", "missing.yaml"),
    ("bad_value", "entry_quantile"),
])
def test_the_backtest_command_refuses_in_one_line_before_loading(tmp_path, capsys, case, says):
    argv = {"max_hold": ["--params", _params_file(tmp_path, {"backtest": {"max_hold": 2.5}}, "hold")],
            "unknown_strategy": ["--strategy", "no_such_strategy"],
            "missing_file": ["--params", str(tmp_path / "missing.yaml")],
            "bad_value": ["--params", _params_file(tmp_path, {"strategy": "calibrated_quantile",
                                                              "params": {"entry_quantile": 1.5}}, "value")]}[case]
    assert _cli(tmp_path, *argv) == 2 and not (tmp_path / "out").exists()
    err = capsys.readouterr().err
    assert "backtest refused, nothing was run" in err and says in err and "Traceback" not in err


# ------------------------------------------------------------------ B2: ranges the classes state
@pytest.mark.parametrize("params, key", [
    ({"max_hold": float("nan")}, "max_hold"), ({"max_hold": 0}, "max_hold"), ({"max_hold": -3}, "max_hold"),
    ({"max_hold": 2.5}, "max_hold"), ({"size": float("nan")}, "size"), ({"size": 0.0}, "size"),
    ({"size": -1.0}, "size"), ({"size": float("inf")}, "size"),
])
def test_calibrated_quantile_refuses_a_hold_or_size_that_is_not_finite_and_positive(params, key):
    with pytest.raises(InvalidConfigurationError, match=key):
        check_strategy_params("calibrated_quantile", params)


def test_calibrated_quantile_keeps_good_values():
    check_strategy_params("calibrated_quantile", {"max_hold": 1, "size": 0.5})
    check_strategy_params("calibrated_quantile", {"max_hold": 15, "size": 1.0})


@pytest.mark.parametrize("key, value", [
    ("high_tier_confidence", float("nan")), ("high_tier_strength", 1.5), ("standard_tier_confidence", -0.1),
    ("standard_tier_strength", float("nan")), ("high_tier_threshold_reduction", float("nan")),
    ("low_tier_threshold_increase", -0.01),
])
def test_the_enhanced_tiers_refuse_nan_and_values_outside_their_meaning(key, value):
    with pytest.raises(InvalidConfigurationError, match=key):
        check_strategy_params("enhanced_multi_horizon", {key: value})


def test_the_enhanced_tiers_take_their_bounds():
    check_strategy_params("enhanced_multi_horizon", {"high_tier_confidence": 1.0, "standard_tier_strength": 0.0,
                                                     "high_tier_threshold_reduction": 0.0})


# ------------------------------------------------------------------ B3: the surviving mutants
def test_a_switch_refuses_the_integer_one():
    with pytest.raises(InvalidConfigurationError, match="require_delta_agreement"):
        check_strategy_params("calibrated_quantile", {"require_delta_agreement": 1})
    check_strategy_params("calibrated_quantile", {"require_delta_agreement": np.bool_(True)})


def test_random_seeds_zero_from_the_flag_is_not_the_file():
    """``--random-seeds 0`` is a value (no null), not an absent flag that falls back to the file."""
    assert backtest_params({"backtest": {"random_seeds": 7}}, random_seeds=0)["random_seeds"] == 0


def test_the_explorers_hold_cap_passes_a_negative_value_on_to_be_refused():
    from neural_trade.notebook.backtest_ui import hold_cap

    assert hold_cap(-5) == -5
    with pytest.raises(ValueError, match="max_hold"):
        BacktestConfig(max_hold=hold_cap(-5))
