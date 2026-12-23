"""The stability harness on a dataset spec (NT-209, D-026: every new setup must pass the harness).

Fast tests plan and run the harness through the engine with a fake trainer (tests/test_stability_harness.py's
``HarnessFake``); one test (``slow``, ``stability``) trains the tiny profile for real on CPU on 5-minute bars with a
12-bar window."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.experiments import stability as st
from neural_trade.experiments.scenario import ScenarioError

from .test_stability_harness import HARNESS_BARS, HarnessFake

DATA = Path(__file__).resolve().parent / "data"
BASELINE = DATA / "stability_no_spec_baseline.json"
# the reference setup's lengths on 5-minute bars: a 60-minute window is 12 bars, horizons 10/15/20 minutes 2/3/4 bars
FIVE_MIN = {"BAR_MINUTES": 5, "WINDOW_MINUTES": 60, "HORIZON_MINUTES": [10, 15, 20]}


def _baseline_module():
    spec = importlib.util.spec_from_file_location("make_stability_no_spec_baseline",
                                                  DATA / "make_stability_no_spec_baseline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def one_minute_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("spec_data") / "bars_1min.csv"
    _baseline_module().synthetic_bars("1min").to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def five_minute_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("spec_data") / "bars_5min.csv"
    _baseline_module().synthetic_bars("5min", HARNESS_BARS).to_csv(path, index=False)
    return path


class SpecFake(HarnessFake):
    """HarnessFake that also records the setup every cell trained on (the probe re-runs and retries included)."""

    def __init__(self, behaviour=None):
        super().__init__(behaviour)
        self.setups = []

    def __call__(self, ctx, *, calibrate, save_artifacts):
        c = ctx.config
        self.setups.append((json.loads((ctx.run_dir / "meta.json").read_text(encoding="utf-8"))["engine"]["configuration"],
                            int(c.RESAMPLE_MINUTES), int(c.LOOKBACK), list(c.HORIZON_STEPS),
                            list(c.EXTENDED_TREND_PERIODS), str(c.SYMBOL)))
        return super().__call__(ctx, calibrate=calibrate, save_artifacts=save_artifacts)


# ------------------------------------------------------------------ no spec: nothing changes
def test_without_a_spec_the_planned_cells_scenario_and_dry_run_equal_the_record_made_before_nt209(one_minute_csv):
    """tests/data/stability_no_spec_baseline.json was written by the code of 6c23f425 (without NT-209) on the same
    synthetic bars; the harness without a spec, with an empty spec and with a spec equal to the defaults gives it."""
    mod = _baseline_module()
    recorded = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert json.loads(json.dumps(mod.snapshot(one_minute_csv), sort_keys=True)) == recorded
    for profile in ("tiny", "reference"):
        plain = st.dry_run(profile=profile, csv=one_minute_csv)
        assert json.loads(json.dumps(plain, default=str)) == recorded[profile]["dry_run"]
        for same in ({}, {"BAR_MINUTES": 1, "WINDOW_MINUTES": 60, "HORIZON_STEPS": [10, 15, 20], "SYMBOL": "BTC/USDT"}):
            assert st.resolve_dataset_spec(same) == {}
            assert st.dry_run(profile=profile, csv=one_minute_csv, dataset=same) == plain
            assert st.build_scenario(st.default_cases(), name="x", profile=profile, seeds=[0], case_csv={},
                                     dataset=st.resolve_dataset_spec(same)) == \
                st.build_scenario(st.default_cases(), name="x", profile=profile, seeds=[0], case_csv={})


def test_a_launch_without_a_spec_writes_no_spec_into_its_report_or_verdicts(tmp_path, one_minute_csv):
    res = st.run_harness(profile="tiny", csv=one_minute_csv, store=tmp_path / "runs", case_ids=["control"], seeds=[0],
                         trainer=HarnessFake())
    doc = json.loads((res.out_dir / "verdicts.json").read_text(encoding="utf-8"))
    assert "dataset_spec" not in doc and res.dataset_spec == {}
    assert "dataset spec" not in res.report.read_text(encoding="utf-8")


# ------------------------------------------------------------------ reading and resolving a spec
def test_set_and_config_yaml_give_the_spec_and_anything_but_a_dataset_field_is_refused(tmp_path):
    assert st.load_dataset_spec(None, {"BAR_MINUTES": 5, "SYMBOL": "ETH/USDT"}) == {"RESAMPLE_MINUTES": 5,
                                                                                     "SYMBOL": "ETH/USDT"}
    with pytest.raises(ValueError, match="dataset spec only"):
        st.load_dataset_spec(None, {"LR": 0.1})
    cfg = tmp_path / "setup.yaml"
    cfg.write_text(yaml.safe_dump({"RESAMPLE_MINUTES": 5, "WINDOW_MINUTES": 60, "LR": 0.001, "CSV_PATH": "x.csv"}),
                   encoding="utf-8")
    # LR at its default is fine (a full config file); --set wins over the file
    assert st.load_dataset_spec(cfg, {"WINDOW_MINUTES": 120}) == {"RESAMPLE_MINUTES": 5, "WINDOW_MINUTES": 120,
                                                                 "CSV_PATH": "x.csv"}
    cfg.write_text(yaml.safe_dump({"RESAMPLE_MINUTES": 5, "LR": 0.01}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"differ from the Config defaults: \['LR'\]"):
        st.load_dataset_spec(cfg)
    scen = tmp_path / "scenario.yaml"
    scen.write_text(yaml.safe_dump({"name": "s", "overrides": {"BAR_MINUTES": 5, "HORIZON_MINUTES": [10, 20]},
                                    "variants": {"a": {}}}), encoding="utf-8")
    assert st.load_dataset_spec(scen) == {"RESAMPLE_MINUTES": 5, "HORIZON_MINUTES": [10, 20]}


def test_minutes_become_bars_by_the_bar_size_bars_stay_bars_and_a_fractional_length_is_refused():
    r = st.resolve_dataset_spec(FIVE_MIN)
    assert r["overrides"] == {"RESAMPLE_MINUTES": 5, "LOOKBACK": 12, "HORIZON_STEPS": [2, 3, 4],
                              "EXTENDED_TREND_PERIODS": [2, 3, 4]}
    assert r["setup"]["window_minutes"] == 60 and r["setup"]["horizon_minutes"] == [10, 15, 20]
    assert r["setup"]["window_bars"] == 12 and r["setup"]["bar_minutes"] == 5.0
    assert "5-minute bars, window 60 min (12 bars), horizons 10, 15, 20 min (2, 3, 4 bars)" in \
        st.describe_dataset_spec(r)
    # bars given stay bars; two horizons get two lags (N horizons, D-022)
    r = st.resolve_dataset_spec({"BAR_MINUTES": 5, "LOOKBACK": 12, "HORIZON_STEPS": [2, 4]})
    assert r["overrides"] == {"RESAMPLE_MINUTES": 5, "LOOKBACK": 12, "HORIZON_STEPS": [2, 4],
                              "EXTENDED_TREND_PERIODS": [2, 4]}
    with pytest.raises(InvalidConfigurationError, match="not a whole number of 5-minute bars"):
        st.resolve_dataset_spec({"BAR_MINUTES": 5, "WINDOW_MINUTES": 62})


# ------------------------------------------------------------------ the spec reaches every place
def test_the_spec_reaches_every_planned_cell_the_case_data_and_the_dry_run(tmp_path, five_minute_csv):
    # without the spec a 5-minute file is refused (the item's QA finding of NT-044)
    with pytest.raises(ScenarioError, match="declared bar size is 1 minutes"):
        st.plan_cases(profile="tiny", csv=five_minute_csv, case_ids=["control"])
    planned = st.plan_cases(profile="tiny", csv=five_minute_csv, seeds=[0], dataset=FIVE_MIN, work_dir=tmp_path / "w")
    assert {pc.cell.configuration.name for pc in planned} == {c.id for c in st.default_cases() if c.runnable}
    for pc in planned:
        c = pc.config
        assert (c.RESAMPLE_MINUTES, c.LOOKBACK) == (5, 12)
        # a configuration case's own horizons (bars) still win over the spec's
        want = [5, 60, 240] if pc.cell.configuration.name == "horizons_5_60_240" else [2, 3, 4]
        assert list(c.HORIZON_STEPS) == want and list(c.EXTENDED_TREND_PERIODS) == want
        assert pc.setup["bar_minutes"] == 5.0
    # the case data are placed by the spec's window and horizons: the first used bar moves with them
    n = len(pd.read_csv(five_minute_csv))
    resolved = st.resolve_dataset_spec(FIVE_MIN)
    jumps = st.case_by_id(st.default_cases())["fuzz_jumps"]
    assert st.used_bar_start(n, "tiny", jumps, dataset=resolved) == n - 12 - 4 + 1 - 700
    assert st.used_bar_start(n, "tiny", jumps) == n - 60 - 20 + 1 - 700
    transformed = pd.read_csv(tmp_path / "w" / "data" / "fuzz_jumps.csv")
    base = pd.read_csv(five_minute_csv)
    start = st.used_bar_start(n, "tiny", jumps, dataset=resolved)
    assert transformed["close"].iloc[start + 15] == pytest.approx(4.0 * base["close"].iloc[start + 15])
    out = st.dry_run(profile="tiny", csv=five_minute_csv, seeds=[0], thresholds_path="v2", dataset=FIVE_MIN)
    assert out["dataset_spec"]["overrides"]["LOOKBACK"] == 12 and "12 bars" in out["dataset_spec"]["text"]
    by_case = {c["case"]: c for c in out["cells"]}
    ctl = by_case["control"]
    assert ctl["horizon_bars"] == [2, 3, 4] and ctl["lookback_bars"] == 12
    assert ctl["expected_n_eff"] is None and ctl["n_eff_matches_expected"] is None   # the table is the reference's
    plan_ctl = next(pc for pc in planned if pc.cell.configuration.name == "control")
    n_test = int(plan_ctl.fold["blocks"]["test"]["n"])
    assert ctl["n_eff"] == {"h0": n_test // 2, "h1": n_test // 3, "h2": n_test // 4}   # n_eff on the spec's horizons
    T = st.load_thresholds("v2")
    for gate, g in ctl["n_eff_gates"].items():                  # each gate judged on the spec's n_eff
        assert g["min"] == float(T.checks[gate])
        assert g["judged_on"] == [h for h, v in ctl["n_eff"].items() if v >= g["min"]]


def test_the_spec_reaches_the_cells_probe_reruns_and_a_retry_and_is_recorded(tmp_path, five_minute_csv):
    fake = SpecFake({"control": "bigloss", "vol_x10": "oom"})
    res = st.run_harness(profile="tiny", csv=five_minute_csv, store=tmp_path / "runs", seeds=[0],
                         case_ids=["control", "vol_x10", "horizons_5_60_240"], trainer=fake, probe="failed",
                         dataset={**FIVE_MIN, "SYMBOL": "ETH/USDT"})
    assert len(res.reruns) == 1                                       # control's probe re-run
    assert sorted(s[0] for s in fake.setups) == ["control", "control", "horizons_5_60_240", "vol_x10"]
    for case, bar, lookback, hs, lags, symbol in fake.setups:
        assert (bar, lookback, symbol) == (5, 12, "ETH/USDT")
        assert hs == lags == ([5, 60, 240] if case == "horizons_5_60_240" else [2, 3, 4])
    doc = json.loads((res.out_dir / "verdicts.json").read_text(encoding="utf-8"))
    assert doc["dataset_spec"]["overrides"]["LOOKBACK"] == 12 and doc["dataset_spec"]["given"]["SYMBOL"] == "ETH/USDT"
    text = res.report.read_text(encoding="utf-8")
    assert "dataset spec (NT-209): ETH/USDT 5-minute bars, window 60 min (12 bars)" in text
    assert json.loads((res.out_dir / "scenario.json").read_text(encoding="utf-8"))["overrides"]["LOOKBACK"] == 12
    # the retry takes the spec from the stored launch; a retry given another spec is refused
    with pytest.raises(ValueError, match="a retry keeps the dataset spec"):
        st.run_harness(store=tmp_path / "runs", retry_non_verdict_of=res.harness_id, trainer=SpecFake(),
                       dataset={"BAR_MINUTES": 1})
    again = SpecFake()
    retry = st.run_harness(store=tmp_path / "runs", retry_non_verdict_of=res.harness_id, trainer=again)
    assert again.setups == [("vol_x10", 5, 12, [2, 3, 4], [2, 3, 4], "ETH/USDT")]
    assert retry.dataset_spec == res.dataset_spec
    assert "12 bars" in retry.report.read_text(encoding="utf-8")


def test_the_cli_takes_set_and_config_shows_the_spec_in_the_dry_run_and_refuses_other_fields(tmp_path, five_minute_csv,
                                                                                              capsys):
    from neural_trade.cli import main

    capsys.readouterr()
    assert main(["stability", "--csv", str(five_minute_csv), "--cases", "control", "--seeds", "0", "--dry-run",
                 "--set", "BAR_MINUTES=5", "--set", "WINDOW_MINUTES=60", "--set", "HORIZON_MINUTES=[10,15,20]"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dataset_spec"]["setup"]["window_bars"] == 12 and out["cells"][0]["horizon_bars"] == [2, 3, 4]
    cfg = tmp_path / "five.yaml"
    cfg.write_text(yaml.safe_dump({"RESAMPLE_MINUTES": 5, "LOOKBACK": 12, "HORIZON_STEPS": [2, 3, 4],
                                   "CSV_PATH": str(five_minute_csv)}), encoding="utf-8")
    assert main(["stability", "--config", str(cfg), "--cases", "control", "--seeds", "0", "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dataset_spec"]["csv"] == str(five_minute_csv) and out["cells"][0]["lookback_bars"] == 12
    assert main(["stability", "--csv", str(five_minute_csv), "--set", "LR=0.1", "--dry-run"]) == 64
    help_text = ""
    with pytest.raises(SystemExit):
        main(["stability", "--help"])
    help_text = capsys.readouterr().out
    assert "--set" in help_text and "--config" in help_text and "--report-only" in help_text


# ------------------------------------------------------------------ a real run (NT-209 (3))
@pytest.mark.stability
@pytest.mark.slow
def test_a_real_tiny_cpu_run_on_five_minute_bars_with_a_twelve_bar_window(tmp_path, five_minute_csv):
    res = st.run_harness(profile="tiny", csv=five_minute_csv, store=tmp_path / "runs", case_ids=["control"],
                         seeds=[0], dataset=FIVE_MIN)
    (v,) = res.verdicts
    assert not v.non_verdict and v.status == "done", v.error
    run_dir = next((tmp_path / "runs").rglob(st.VERDICT_FILE)).parent
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert (cfg["RESAMPLE_MINUTES"], cfg["LOOKBACK"], cfg["HORIZON_STEPS"]) == (5, 12, [2, 3, 4])
    scores = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))["scores"]
    assert {"h0/n_eff", "h1/n_eff", "h2/n_eff"} <= set(scores)
    text = res.report.read_text(encoding="utf-8")
    assert "5-minute bars, window 60 min (12 bars)" in text
