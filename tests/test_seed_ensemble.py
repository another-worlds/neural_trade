"""Seed ensembles (NT-315): the maths (serving.ensemble), the scenario option, the engine's scoring from stored
predictions (experiments.ensemble), the store and its readers kept apart from single-seed cells, the refusals, the
CLI, and serving an ensemble bundle with the engine's numbers.

The fast tests use fake trainers on the fold's real blocks (as tests/test_experiment_engine.py does): predictions are
the targets seen through seeded noise, optionally with a real CalibrationPipeline fitted as the trainer fits one. The
slow test trains two members for real on the CPU and serves their ensemble.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from neural_trade.experiments.ensemble import (EnsembleError, Member, ScoringSettings, ensemble_id, prepare,
                                               score_ensembles, score_members)
from neural_trade.experiments.runner import Runner, cell_run_name
from neural_trade.experiments.scenario import Scenario, ScenarioError, config_hash
from neural_trade.experiments.store import RunStore
from neural_trade.serving.ensemble import (PROB_CLIP, EnsembleBundle, EnsemblePredictor, combine_heads,
                                           mean_logit_prob, member_mean, member_spread)

HORIZONS = ("h0", "h1", "h2")
REPO = Path(__file__).resolve().parent.parent
RUN_ID_STAMP = re.compile(r"^\d{8}T\d{6}Z")


# ------------------------------------------------------------------ helpers
def fake_result(cfg, *, seed=None, calibrated=True):
    """A TrainResult stand-in on ``cfg``'s fold: predictions = targets + noise seeded by (seed, fold); with
    ``calibrated`` a real CalibrationPipeline fitted on the cal block as training.trainer fits one."""
    from sklearn.preprocessing import StandardScaler

    from neural_trade.calibration import CalibrationPipeline
    from neural_trade.data.processor import split_arrays

    arrays = split_arrays(cfg)
    rng = np.random.default_rng([int(cfg.SEED if seed is None else seed), int(cfg.FOLD_INDEX) % 97])
    scaler = StandardScaler().fit(arrays["train"]["y"].reshape(-1, 1))
    scale = float(scaler.scale_[0])

    def heads(block):
        y = np.asarray(block["y"], float)
        signal = y / scale + rng.normal(0.0, 3.0, y.shape)
        return {"delta": {h: 0.1 * scale * signal[:, i] for i, h in enumerate(HORIZONS)},
                "direction_prob": {h: 1.0 / (1.0 + np.exp(-0.5 * signal[:, i])) for i, h in enumerate(HORIZONS)},
                "variance": {h: (1.0 + 0.1 * i) * (1.0 + 0.2 * rng.random(len(y))) for i, h in enumerate(HORIZONS)}}

    test, cal = heads(arrays["test"]), heads(arrays["cal"])
    pipe, served = None, None
    if calibrated:
        pipe = CalibrationPipeline(conformal_scale=cfg.CONFORMAL_SCALE, shrink_delta=bool(cfg.DELTA_SHRINKAGE))
        pipe.fit_from_arrays(predictions_dict=cal, y_true_delta_raw=np.asarray(arrays["cal"]["y"], float),
                             last_close=np.asarray(arrays["cal"]["last_close"], float),
                             deadband_bps=float(cfg.DIR_DEADBAND_BPS), windows=arrays["cal"]["X"], pred_scale=scale,
                             horizon_steps=tuple(cfg.HORIZON_STEPS))
        served = pipe.apply(test, alpha=0.1, windows=arrays["test"]["X"])
    return SimpleNamespace(
        config=cfg, target_scaler=scaler, predictions=test, y_test=arrays["test"]["y"],
        last_close_test=arrays["test"]["last_close"], predictions_calibrated=served, windows_test=arrays["test"]["X"],
        predictions_cal=cal, y_cal=arrays["cal"]["y"], last_close_cal=arrays["cal"]["last_close"],
        windows_cal=arrays["cal"]["X"], calibration_pipeline=pipe, history=None, weights_epoch=1,
        weights_val_loss=0.5)


class Trainer:
    """A fake trainer: ``same_seed`` gives every seed the same predictions (identical members)."""

    def __init__(self, *, calibrated=True, same_seed=False):
        self.calibrated, self.same_seed = calibrated, same_seed

    def __call__(self, ctx, *, calibrate, save_artifacts):
        return fake_result(ctx.config, seed=0 if self.same_seed else None, calibrated=self.calibrated)


def spec(csv, **changes):
    s = {"schema_version": 1, "name": "ens_tiny", "description": "seed ensemble test",
         "overrides": {"CSV_PATH": str(csv), "MAX_SEQUENCE_COUNT": 1500, "EPOCHS": 1, "BATCH_SIZE": 32},
         "variants": {"default": {}}, "folds": [-2, -1], "seeds": [0, 1, 2],
         "strategy": {"name": "calibrated_quantile", "params": {}}, "backtest": {"random_seeds": 5},
         "run": {"calibrate": False, "save_artifacts": False}, "ensemble": True}
    s.update(copy.deepcopy(changes))
    return s


def run_scenario(root: Path, csv, trainer, **changes):
    sc = Scenario.from_dict(spec(csv, **changes))
    store = RunStore(root)
    report = Runner(sc, store, trainer=trainer).run()
    return sc, store, report


def cell_dir(store: RunStore, scenario: str, key: str) -> Path:
    found = [d for d in store.run_dirs(scenario)
             if json.loads((d / "meta.json").read_text(encoding="utf-8"))["engine"]["cell_key"] == key]
    assert len(found) == 1, (key, found)
    return found[0]


def npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def snapshot(root: Path):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and not p.name.startswith("index.sqlite")}


def no_train(scores):
    return {k: v for k, v in scores.items() if not k.startswith("train/")}


@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("ensemble_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def seeds(tmp_path_factory, bars_csv):
    """Three calibrated seeds on two folds, the ensemble option on: the runner scores the cells, then 2 ensembles."""
    return run_scenario(tmp_path_factory.mktemp("ens_seeds") / "runs", bars_csv, Trainer())


@pytest.fixture(scope="module")
def other(tmp_path_factory, bars_csv):
    """Fold -1, seed 0 of the same configuration (``same``) and of another one (``deadband``), in another scenario."""
    return run_scenario(tmp_path_factory.mktemp("ens_other") / "runs", bars_csv, Trainer(), name="ens_other",
                        variants={"same": {}, "deadband": {"DIR_DEADBAND_BPS": 3.0}}, folds=[-1], seeds=[0],
                        ensemble=False)


# ------------------------------------------------------------------ the maths
def _members(rng, k=3, n=50):
    out = []
    for _ in range(k):
        raw = {h: rng.normal(0, 20, n) for h in HORIZONS}
        out.append({"delta_raw": raw, "delta": {h: 0.3 * raw[h] for h in HORIZONS},
                    "direction_prob": {h: rng.random(n) for h in HORIZONS},
                    "variance": {h: 0.5 + rng.random(n) for h in HORIZONS}})
    return out


def test_k_identical_members_give_the_member_bit_for_bit():
    rng = np.random.default_rng(3)
    m = _members(rng, k=1)[0]
    m["direction_prob"]["h1"][:4] = [0.0, 1.0, 1e-12, 1.0 - 1e-12]       # exact 0 and 1, and beyond the clip
    for k in (2, 3, 5):
        out = combine_heads([m] * k, pred_scale=7.0)
        for h in HORIZONS:
            assert np.array_equal(out["delta"][h], m["delta_raw"][h])
            assert np.array_equal(out["direction_prob"][h], m["direction_prob"][h])
            assert np.array_equal(out["variance"][h], m["variance"][h])


def test_the_members_order_does_not_change_a_bit():
    rng = np.random.default_rng(4)
    ms = _members(rng, k=4)
    ref = combine_heads(ms, pred_scale=11.0)
    for perm in itertools.permutations(ms):
        out = combine_heads(list(perm), pred_scale=11.0)
        for key in ref:
            for h in HORIZONS:
                assert np.array_equal(out[key][h], ref[key][h]), (key, h)


def test_direction_is_the_logit_mean_with_the_temperature_fits_clip():
    from scipy.special import expit, logit

    from neural_trade.calibration.temperature_scaling import _logit

    assert _logit.__defaults__[0] == PROB_CLIP              # the clip of the temperature fit itself
    p = mean_logit_prob([np.array([0.0, 0.0, 0.2, 1e-12, 0.9]), np.array([1.0, 0.0, 0.6, 0.3, 0.9])])
    assert p[1] == 0.0 and p[4] == 0.9                      # equal members keep their value, 0 included
    # 0 and 1 meet at 0.5 within 1e-10: 1 - PROB_CLIP is not exact in float64, so logit(clip(1)) is 5.3e-10 above
    # -logit(clip(0)), exactly as in the temperature fit's own clip
    assert p[0] == pytest.approx(expit((logit(PROB_CLIP) + logit(1.0 - PROB_CLIP)) / 2), rel=1e-15)
    assert abs(p[0] - 0.5) < 1e-10
    want = expit((logit(0.2) + logit(0.6)) / 2)
    assert p[2] == pytest.approx(want, rel=1e-15)
    assert p[3] == pytest.approx(expit((logit(PROB_CLIP) + logit(0.3)) / 2), rel=1e-15)


def test_the_variance_is_the_mixture_of_the_served_forecasts():
    scale = 4.0
    a = {"delta_raw": {"h0": np.array([10.0, -3.0])}, "delta": {"h0": np.array([2.0, -1.0])},
         "direction_prob": {"h0": np.array([0.5, 0.5])}, "variance": {"h0": np.array([1.0, 2.0])}}
    b = {"delta_raw": {"h0": np.array([-50.0, 7.0])}, "delta": {"h0": np.array([6.0, 1.0])},
         "direction_prob": {"h0": np.array([0.5, 0.5])}, "variance": {"h0": np.array([3.0, 2.0])}}
    out = combine_heads([a, b], pred_scale=scale)
    want = (np.array([1.0, 2.0]) + np.array([3.0, 2.0])) / 2 + ((np.array([2.0, -1.0]) - np.array([6.0, 1.0])) / 2) ** 2 / scale ** 2
    np.testing.assert_allclose(out["variance"]["h0"], want, rtol=1e-15)
    np.testing.assert_allclose(out["delta"]["h0"], [-20.0, 2.0], rtol=1e-15)   # the raw heads' mean
    b2 = copy.deepcopy(b)
    b2["delta_raw"]["h0"] = np.array([500.0, -700.0])                         # raw heads: not in the variance
    assert np.array_equal(combine_heads([a, b2], pred_scale=scale)["variance"]["h0"], out["variance"]["h0"])
    np.testing.assert_allclose(member_spread([[1.0], [3.0]]), [1.0])
    np.testing.assert_allclose(member_mean([[1.0], [3.0]]), [2.0])


@pytest.mark.parametrize("change, match", [
    (lambda ms: ms[:1], "at least 2 members"),
    (lambda ms: [ms[0], {**ms[1], "direction_prob": {**ms[1]["direction_prob"], "h1": np.r_[np.nan, ms[1]["direction_prob"]["h1"][1:]]}}],
     r"non-finite value \(member position 1, anchor 0\)"),
    (lambda ms: [ms[0], {**ms[1], "direction_prob": {**ms[1]["direction_prob"], "h0": ms[1]["direction_prob"]["h0"] + 2}}],
     "outside"),
    (lambda ms: [ms[0], {**ms[1], "variance": {h: v[:-1] for h, v in ms[1]["variance"].items()}}], "different lengths"),
    (lambda ms: [ms[0], {k: v for k, v in ms[1].items() if k != "delta_raw"}], r"member position 1: no \['delta_raw'\]"),
])
def test_the_maths_refuses_a_bad_member(change, match):
    from neural_trade.serving.ensemble import EnsembleError as ServingEnsembleError

    ms = _members(np.random.default_rng(5), k=2)
    with pytest.raises(ServingEnsembleError, match=match):
        combine_heads(change(ms), pred_scale=1.0)
    with pytest.raises(ServingEnsembleError, match="pred_scale"):
        combine_heads(ms, pred_scale=float("nan"))


# ------------------------------------------------------------------ the scenario option
def test_the_option_changes_no_hash_cell_or_run_id(bars_csv):
    plain = Scenario.from_dict(spec(bars_csv, ensemble=None) | {"ensemble": None})
    for opt in (True, {"seeds": [0, 2]}, {"configurations": ["default"]}):
        sc = Scenario.from_dict(spec(bars_csv, ensemble=opt))
        assert sc.ensemble and sc.to_dict() == plain.to_dict() and sc.spec_hash == plain.spec_hash
        assert sc.settings_hash == plain.settings_hash
        cells = [(c.key, config_hash(cfg), cell_run_name(sc.name, c.key)) for c, cfg in sc.validate()]
        assert cells == [(c.key, config_hash(cfg), cell_run_name(plain.name, c.key)) for c, cfg in plain.validate()]
    assert Scenario.from_dict(spec(bars_csv, ensemble=True)).ensemble == {"seeds": [0, 1, 2], "configurations": None}


def test_every_shipped_scenario_keeps_its_hashes_with_the_option():
    """The proof of the identity rule on configs/scenarios/: adding ``ensemble: true`` to a spec (that trains, with
    at least two seeds) changes neither its spec hash, nor its settings hash, nor any cell key, config hash or run
    name."""
    checked = 0
    for path in sorted((REPO / "configs" / "scenarios").glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        try:
            plain = Scenario.from_dict(data, source=path, base_dir=path.parent)
        except (ScenarioError, ValueError):
            continue
        if len(plain.seeds) < 2 or not plain.run.train:
            continue
        with_opt = Scenario.from_dict({**data, "ensemble": True}, source=path, base_dir=path.parent)
        assert with_opt.spec_hash == plain.spec_hash and with_opt.settings_hash == plain.settings_hash, path.name
        assert [c.key for c in with_opt.cells()] == [c.key for c in plain.cells()], path.name
        checked += 1
    assert checked >= 3


@pytest.mark.parametrize("value, match", [
    ({"seeds": [0, 7]}, r"ensemble.seeds \[7\] are not in seeds"),
    ({"seeds": [0]}, "at least two seeds"),
    ({"seeds": [1, 1]}, r"ensemble.seeds repeats a value"),
    ({"seeds": [0, True]}, "integers only"),
    ({"seed": [0, 1]}, "unknown"),
    ({"configurations": ["nope"]}, r"ensemble.configurations \['nope'\] are not configurations"),
    ({"configurations": []}, "non-empty list"),
    ("yes", "must be true, false or a mapping"),
])
def test_a_bad_option_is_refused_before_anything_runs(bars_csv, value, match):
    with pytest.raises(ScenarioError, match=match):
        Scenario.from_dict(spec(bars_csv, ensemble=value)).validate()


def test_the_option_needs_trained_cells_and_two_seeds(bars_csv):
    with pytest.raises(ScenarioError, match="run.train is false"):
        Scenario.from_dict(spec(bars_csv, run={"train": False}, strategy={"name": "ta_ma_cross", "params": {}}))
    with pytest.raises(ScenarioError, match="at least two seeds"):
        Scenario.from_dict(spec(bars_csv, seeds=[0]))


def test_a_sweep_never_scores_ensembles(tmp_path, bars_csv):
    from neural_trade.experiments.sweep import Sweep, SweepOptions

    sw = Sweep(Scenario.from_dict(spec(bars_csv)), RunStore(tmp_path / "runs"), SweepOptions(mode="optuna"))
    sw._extra_overrides = {}
    assert sw._trial_scenario(0, {}, folds=[-1], seeds=[0, 1]).ensemble == {}


# ------------------------------------------------------------------ the engine: criterion 1
def test_the_runner_scores_each_fold_as_an_ensemble_of_its_seeds(seeds):
    sc, store, report = seeds
    ens = report.to_dict()["ensembles"]
    assert ens["n_ensembles"] == 2 and not ens["failed"] and not ens["pending"]
    assert [s["status"] for s in ens["scored"]] == ["done", "done"]
    assert report.failed == [] and len(report.ran) == 6
    for s in ens["scored"]:
        d = Path(s["dir"])
        rec = json.loads((d / "ensemble.json").read_text(encoding="utf-8"))
        assert rec["k"] == 3 and rec["seeds"] == [0, 1, 2] and rec["kind"] == "seed_ensemble"
        assert [m["run_id"] for m in rec["members"]] == s["members"]
        assert rec["spec_hash"] == sc.spec_hash and rec["settings_hash"] == sc.settings_hash
        for f in ("eval_report_dev.json", "eval_report_dev.md", "predictions_oos.npz", "predictions_cal.npz",
                  "calibration/pipeline_meta.json", "result.json") if rec["role"] == "dev" else ():
            assert (d / f).is_file(), f
        result = json.loads((d / "result.json").read_text(encoding="utf-8"))
        assert result["status"] == "done" and np.isfinite(result["scores"]["h1/direction/auc"])
        assert not any(k.startswith("train/") for k in result["scores"])


def test_the_stored_ensemble_is_the_logit_mean_the_raw_mean_and_the_mixture(seeds):
    """Criterion 1 from the files alone: the ensemble's stored heads against its members' stored heads, and its own
    pipeline refitted independently on the members' calibration blocks."""
    from scipy.special import expit, logit

    from neural_trade.calibration import CalibrationPipeline
    from neural_trade.data.processor import split_arrays

    sc, store, report = seeds
    for s in report.ensembles["scored"]:
        d = Path(s["dir"])
        rec = json.loads((d / "ensemble.json").read_text(encoding="utf-8"))
        mdirs = [store.root / m["run_dir"] for m in rec["members"]]
        e = npz(d / "predictions_oos.npz")
        for block in ("oos", "cal"):
            e = npz(d / f"predictions_{block}.npz")
            ms = [npz(m / f"predictions_{block}.npz") for m in mdirs]
            scale = float(e["pred_scale"])
            for h in HORIZONS:
                np.testing.assert_allclose(e[f"delta_raw__{h}"], np.mean([m[f"delta_raw__{h}"] for m in ms], 0), rtol=1e-12)
                p = np.stack([m[f"direction_prob__{h}"] for m in ms])
                np.testing.assert_allclose(e[f"direction_prob__{h}"],
                                           expit(np.mean(logit(np.clip(p, 1e-7, 1 - 1e-7)), 0)), rtol=1e-12)
                served = np.stack([m[f"delta__{h}"] for m in ms])
                mix = np.mean([m[f"variance_scaled__{h}"] for m in ms], 0) + served.var(axis=0) / scale ** 2
                np.testing.assert_allclose(e[f"variance_scaled__{h}"], mix, rtol=1e-12)
                # the ensemble's own shrinkage: served = beta_ens * its raw mean, beta_ens not a member's
                beta = float(e[f"delta_scale__{h}"])
                np.testing.assert_allclose(e[f"delta__{h}"], beta * e[f"delta_raw__{h}"], rtol=1e-12)
        # its own pipeline, refitted here from the members' calibration blocks
        cfg = Member.from_run_dir(mdirs[0]).config
        arrays = split_arrays(cfg)
        cal = [npz(m / "predictions_cal.npz") for m in mdirs]
        heads = combine_heads([{"delta_raw": {h: c[f"delta_raw__{h}"] for h in HORIZONS},
                                "delta": {h: c[f"delta__{h}"] for h in HORIZONS},
                                "direction_prob": {h: c[f"direction_prob__{h}"] for h in HORIZONS},
                                "variance": {h: c[f"variance_scaled__{h}"] for h in HORIZONS}} for c in cal],
                              pred_scale=float(cal[0]["pred_scale"]))
        pipe = CalibrationPipeline(conformal_scale=cfg.CONFORMAL_SCALE, shrink_delta=bool(cfg.DELTA_SHRINKAGE))
        pipe.fit_from_arrays(predictions_dict=heads, y_true_delta_raw=cal[0]["y"], last_close=cal[0]["last_close"],
                             deadband_bps=float(cfg.DIR_DEADBAND_BPS), windows=arrays["cal"]["X"],
                             pred_scale=float(cal[0]["pred_scale"]), horizon_steps=tuple(cfg.HORIZON_STEPS))
        saved = CalibrationPipeline.load(str(d / "calibration"))
        assert saved.temperature_scaler.temperatures == pipe.temperature_scaler.temperatures
        assert saved.delta_scale == pipe.delta_scale
        member_betas = [{h: float(npz(m / "predictions_oos.npz")[f"delta_scale__{h}"]) for h in HORIZONS} for m in mdirs]
        assert all(b != pipe.delta_scale for b in member_betas)
        e = npz(d / "predictions_oos.npz")
        for h in HORIZONS:
            np.testing.assert_allclose(e[f"direction_prob_calibrated__{h}"],
                                       pipe.temperature_scaler.calibrate(e[f"direction_prob__{h}"], horizon=h), rtol=1e-12)


@pytest.mark.parametrize("calibrated", [True, False])
def test_an_ensemble_of_identical_members_scores_exactly_as_the_member(tmp_path, bars_csv, calibrated):
    sc, store, report = run_scenario(tmp_path / "runs", bars_csv, Trainer(calibrated=calibrated, same_seed=True),
                                     folds=[-1], seeds=[0, 1])
    (s,) = report.ensembles["scored"]
    assert s["status"] == "done"
    d = Path(s["dir"])
    member = cell_dir(store, sc.name, "default__f-1__s0")
    mres = json.loads((member / "result.json").read_text(encoding="utf-8"))["scores"]
    eres = json.loads((d / "result.json").read_text(encoding="utf-8"))["scores"]
    assert eres == no_train(mres)
    for block in ("oos", "cal"):
        a, b = npz(member / f"predictions_{block}.npz"), npz(d / f"predictions_{block}.npz")
        assert sorted(a) == sorted(b)
        for k in a:
            assert np.array_equal(a[k], b[k]), (block, k)
    assert (d / "calibration").is_dir() == calibrated


# ------------------------------------------------------------------ criterion 3: the store and its readers
def test_ensembles_never_enter_the_cells_index_leaderboard_comparator_or_rescore(seeds, tmp_path):
    from neural_trade.experiments.comparator import _load_scenario_rows
    from neural_trade.experiments.leaderboard import build_leaderboard
    from neural_trade.experiments.rescore import select_cells

    sc, store, report = seeds
    ids = {s["ensemble_id"] for s in report.ensembles["scored"]}
    cells = store.run_dirs(sc.name)
    assert len(cells) == 6 and not any("ensembles" in d.parts for d in cells)
    for rows in (store.index.rows(), store.rebuild_index(tmp_path / "fresh.sqlite").rows(),
                 _load_scenario_rows(sc.name, store.root)):
        assert len(rows) == 6 and {r["configuration"] for r in rows} == {"default"}
        assert not ids & {r["run_id"] for r in rows} and all(r["seed"] is not None for r in rows)
    board = build_leaderboard(store.index.rows())
    assert [r.configuration for r in board] == ["default"]
    used, skipped, missing = select_cells(sc, store)
    assert len(used) == 6 and not skipped and not missing
    # a reader that asks for ensembles by name gets them apart: their own configuration label, seed None, k, members
    erows = store.ensemble_rows(sc.name)
    assert {r["run_id"] for r in erows} == ids and {r["configuration"] for r in erows} == {"default@ens3"}
    assert all(r["seed"] is None and r["k"] == 3 and len(r["members"]) == 3 and r["kind"] == "ensemble" for r in erows)
    assert [r.configuration for r in build_leaderboard(erows)] == ["default@ens3"]
    mixed = build_leaderboard(store.index.rows() + erows)
    assert sorted(r.configuration for r in mixed) == ["default", "default@ens3"]


def test_an_ensemble_id_names_k_and_never_collides_with_a_run_id(seeds):
    sc, store, report = seeds
    run_ids = {r["run_id"] for r in store.index.rows()}
    for s in report.ensembles["scored"]:
        eid = s["ensemble_id"]
        assert eid.startswith("ens-default__f") and "__k3-" in eid and not RUN_ID_STAMP.match(eid)
        assert eid not in run_ids
        assert ensemble_id(sc.name, "default", int(eid.split("__f")[1].split("__")[0]), s["members"][::-1]) == eid
    assert ensemble_id("a", "c", -1, ["x", "y"]) != ensemble_id("b", "c", -1, ["x", "y"])
    assert ensemble_id("a", "c", -1, ["x", "y"]) != ensemble_id("a", "c", -1, ["x", "z"])
    assert all(RUN_ID_STAMP.match(r) for r in run_ids)


def test_a_second_run_skips_the_recorded_ensembles_and_writes_nothing(seeds):
    sc, store, report = seeds
    before = snapshot(store.root)
    again = Runner(sc, store, trainer=Trainer()).run()
    assert sorted(again.ensembles["skipped"]) == sorted(s["ensemble_id"] for s in report.ensembles["scored"])
    assert again.ensembles["scored"] == [] and again.ran == []
    assert snapshot(store.root) == before


def test_a_finished_scenario_is_scored_on_the_cpu_from_another_store(seeds, tmp_path):
    """No training: a scenario whose cells are done is scored into another store, the member store unchanged."""
    sc, store, report = seeds
    before = snapshot(store.root)
    rep = score_ensembles(sc, store, out_store=tmp_path / "out", option={"seeds": [0, 2]})
    assert [s["status"] for s in rep.scored] == ["done", "done"] and snapshot(store.root) == before
    rec = json.loads((Path(rep.scored[0]["dir"]) / "ensemble.json").read_text(encoding="utf-8"))
    assert rec["seeds"] == [0, 2] and rec["member_store"] == str(store.root.resolve())


# ------------------------------------------------------------------ refusals by name (criterion 3)
def _copy(src: Path, dst_root: Path) -> Path:
    dst = dst_root / src.name
    shutil.copytree(src, dst)
    return dst


def _rewrite_npz(path: Path, change):
    arrays = npz(path)
    change(arrays)
    path.unlink()
    with open(path, "xb") as fh:
        np.savez_compressed(fh, **arrays)


def test_explicit_members_score_as_the_scenario_does(seeds, tmp_path):
    sc, store, report = seeds
    s = next(s for s in report.ensembles["scored"] if "__f-1__" in s["ensemble_id"])
    dirs = [cell_dir(store, sc.name, f"default__f-1__s{k}") for k in (2, 0, 1)]
    res = score_members(dirs, out_store=tmp_path / "out", scenario=sc.name,
                        settings=ScoringSettings.of_scenario(sc))
    assert res.ensemble_id == s["ensemble_id"] and res.status == "done"
    assert res.scores == json.loads((Path(s["dir"]) / "result.json").read_text(encoding="utf-8"))["scores"]


@pytest.mark.parametrize("defect, match", [
    ("missing_dir", "no such run directory"),
    ("no_result", "incomplete"),
    ("failed", "status 'failed', not done"),
    ("no_predictions", r"no stored predictions \(predictions_oos.npz missing"),
    ("twice", "is named twice"),
])
def test_a_member_that_cannot_join_is_refused_by_name(seeds, tmp_path, defect, match):
    sc, store, _ = seeds
    good = cell_dir(store, sc.name, "default__f-1__s0")
    bad = _copy(cell_dir(store, sc.name, "default__f-1__s1"), tmp_path)
    name = bad.name
    if defect == "missing_dir":
        shutil.rmtree(bad)
        name = bad.name
    elif defect == "no_result":
        (bad / "result.json").unlink()
    elif defect == "failed":
        doc = json.loads((bad / "result.json").read_text(encoding="utf-8"))
        (bad / "result.json").write_text(json.dumps({**doc, "status": "failed"}), encoding="utf-8")
    elif defect == "no_predictions":
        (bad / "predictions_oos.npz").unlink()
    elif defect == "twice":
        bad, name = good, good.name
    with pytest.raises(EnsembleError, match=match) as err:
        score_members([good, bad], out_store=tmp_path / "out")
    assert name in str(err.value) or json.loads((good / "meta.json").read_text(encoding="utf-8"))["run_id"] in str(err.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("key, head", [("direction_prob__h1", "P(up)"), ("delta_raw__h0", "raw delta"),
                                       ("delta__h2", "served delta"), ("variance_scaled__h1", "variance")])
@pytest.mark.parametrize("block", ["oos", "cal"])
def test_a_non_finite_member_is_refused_by_name(seeds, tmp_path, key, head, block):
    sc, store, _ = seeds
    good = cell_dir(store, sc.name, "default__f-1__s0")
    bad = _copy(cell_dir(store, sc.name, "default__f-1__s2"), tmp_path)

    def poison(a):
        v = a[key].astype(float).copy()
        v[7] = np.inf if key.startswith("variance") else np.nan
        a[key] = v

    _rewrite_npz(bad / f"predictions_{block}.npz", poison)
    run_id = json.loads((bad / "meta.json").read_text(encoding="utf-8"))["run_id"]
    with pytest.raises(EnsembleError, match=re.escape(f"member {run_id}: a non-finite {head} in its stored {block} block")):
        score_members([good, bad], out_store=tmp_path / "out")


def test_members_of_another_fold_configuration_seed_or_dataset_are_refused_by_name(seeds, other, tmp_path):
    sc, store, _ = seeds
    _, ostore, _ = other
    s0, s1 = (cell_dir(store, sc.name, f"default__f-1__s{k}") for k in (0, 1))
    s1_id = json.loads((s1 / "meta.json").read_text(encoding="utf-8"))["run_id"]
    # the members are checked in seed order, so the fold -2 cell (seed 0) is the reference and seed 1 is refused
    with pytest.raises(EnsembleError, match=rf"member {re.escape(s1_id)}: fold -1 \(fold id .*\), but member .* is "
                                            r"fold -2 \(fold id"):
        score_members([s1, cell_dir(store, sc.name, "default__f-2__s0")], out_store=tmp_path / "out")
    with pytest.raises(EnsembleError, match=r"configuration differs .* in \['DIR_DEADBAND_BPS'\]"):
        score_members([s1, cell_dir(ostore, "ens_other", "deadband__f-1__s0")], out_store=tmp_path / "out")
    with pytest.raises(EnsembleError, match="have the same seed 0"):
        score_members([s0, cell_dir(ostore, "ens_other", "same__f-1__s0")], out_store=tmp_path / "out")
    fake = _copy(s1, tmp_path)
    meta = json.loads((fake / "meta.json").read_text(encoding="utf-8"))
    meta["dataset"]["sha256"] = "0" * 64
    (fake / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(EnsembleError, match=f"member {re.escape(meta['run_id'])}: another dataset .*sha256"):
        score_members([s0, fake], out_store=tmp_path / "out")
    # both members claim the same dataset, which is not the file their config reads: refused by its fingerprint
    both = [_copy(d, tmp_path / "both") for d in (s0, s1)]
    for d in both:
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        m["dataset"]["sha256"] = "1" * 64
        (d / "meta.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(EnsembleError, match="is not the dataset run"):
        score_members(both, out_store=tmp_path / "out")
    # a member whose stored block is not the rebuilt one (a shifted target) is refused by the alignment check
    shifted = _copy(s1, tmp_path / "shifted")
    _rewrite_npz(shifted / "predictions_oos.npz", lambda a: a.update(y=np.roll(a["y"], 1, axis=0)))
    with pytest.raises(EnsembleError, match=r"its stored oos block \(predictions_oos.npz\) is refused"):
        score_members([s0, shifted], out_store=tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("defect, what", [
    ("pred_scale", r"its target pred_scale \(.*\): not trained on the same training block"),
    ("calibration", "calibration: one was scored with a fitted calibration pipeline, the other without"),
])
@pytest.mark.parametrize("block", ["oos", "cal"])
def test_a_member_whose_stored_block_is_not_the_references_is_refused_by_name(seeds, tmp_path, defect, what, block):
    """NT-478 (6), QA's mutant ``reference_block_not_compared``: a member that passes every check of its own (its
    identity and dataset, its block tied to the one rebuilt from the data, finite heads) must still hold the
    reference's block. A target scale off by one part in a million, or a block scored without the calibration
    pipeline the reference had, is refused naming both members, before anything is written."""
    sc, store, _ = seeds
    ref = cell_dir(store, sc.name, "default__f-1__s0")
    bad = _copy(cell_dir(store, sc.name, "default__f-1__s2"), tmp_path)

    def tamper(a):
        if defect == "pred_scale":
            a["pred_scale"] = np.asarray(float(a["pred_scale"]) * (1.0 + 1e-6))
        else:
            for k in [k for k in a if k.startswith("direction_prob_calibrated__")]:
                del a[k]

    _rewrite_npz(bad / f"predictions_{block}.npz", tamper)
    ref_id, bad_id = (json.loads((d / "meta.json").read_text(encoding="utf-8"))["run_id"] for d in (ref, bad))
    with pytest.raises(EnsembleError, match=rf"^member {re.escape(bad_id)}: its stored {block} block differs from "
                                            rf"member {re.escape(ref_id)}'s in {what}"):
        score_members([bad, ref], out_store=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_scenario_path_records_a_refused_ensemble_and_lists_a_missing_member(seeds, tmp_path):
    sc, store, report = seeds
    copy_root = tmp_path / "runs"
    shutil.copytree(store.root, copy_root, ignore=shutil.ignore_patterns("index.sqlite*", "ensembles"))
    cstore = RunStore(copy_root)
    victim = cell_dir(cstore, sc.name, "default__f-2__s1")
    run_id = json.loads((victim / "meta.json").read_text(encoding="utf-8"))["run_id"]
    _rewrite_npz(victim / "predictions_cal.npz", lambda a: a.update(direction_prob__h0=np.full_like(a["direction_prob__h0"], np.nan)))
    shutil.rmtree(cell_dir(cstore, sc.name, "default__f-1__s2"))
    rep = score_ensembles(sc, cstore)
    assert len(rep.failed) == 1 and "__f-2__" in rep.failed[0]
    assert rep.pending == [{"cell_key": "default__f-1__ens3", "missing": ["default__f-1__s2"],
                            "reasons": {"default__f-1__s2": ["no run of this cell"]}}]
    failed = cstore.ensemble_rows(sc.name, status="failed")
    assert len(failed) == 1 and run_id in failed[0]["error"] and "non-finite P(up)" in failed[0]["error"]
    # without --retry-failed the failure stays recorded; with it, a new attempt goes into a new directory
    assert score_ensembles(sc, cstore).skipped == rep.failed
    again = score_ensembles(sc, cstore, retry_failed=True)
    assert again.failed == rep.failed and again.scored[0]["dir"].endswith("-r2")


# ------------------------------------------------------------------ the CLI
def test_the_cli_scores_a_finished_scenario_and_resumes(seeds, tmp_path, capsys):
    from neural_trade.cli import main

    sc, store, report = seeds
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump({**spec("x", **{"ensemble": None}), "overrides": sc.overrides}), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["scenario", "ensemble", str(path), "--store", str(store.root), "--out-store", str(out)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert [s["status"] for s in first["scored"]] == ["done", "done"]
    assert main(["scenario", "ensemble", str(path), "--store", str(store.root), "--out-store", str(out)]) == 0
    assert len(json.loads(capsys.readouterr().out)["skipped"]) == 2
    one = tmp_path / "one.yaml"
    one.write_text(yaml.safe_dump({**spec("x", seeds=[0], ensemble=None), "overrides": sc.overrides}), encoding="utf-8")
    assert main(["scenario", "ensemble", str(one), "--store", str(store.root), "--out-store", str(out)]) == 2


# ------------------------------------------------------------------ serving (criterion 4)
class _FakeMember:
    """A Predictor stand-in that serves a stored cell's out-of-sample heads (the member's own pipeline applied)."""

    def __init__(self, run_dir: Path, config):
        z = npz(run_dir / "predictions_oos.npz")
        self.z, self.config = z, config
        self.bundle = SimpleNamespace(pred_scale=float(z["pred_scale"]), pred_mean=float(z["pred_mean"]))

    def predict(self, windows, last_close=None, alpha=0.1, batch_size=None, calibrated=True):
        z = self.z         # as Predictor.predict: calibrated=False serves the raw delta, without the member's shrinkage
        return SimpleNamespace(delta={h: z[f"delta__{h}" if calibrated else f"delta_raw__{h}"] for h in HORIZONS},
                               delta_raw={h: z[f"delta_raw__{h}"] for h in HORIZONS},
                               direction_prob={h: z[f"direction_prob__{h}"] for h in HORIZONS},
                               variance_scaled={h: z[f"variance_scaled__{h}"] for h in HORIZONS},
                               last_close=np.asarray(last_close, dtype="float32"))


def test_the_serving_ensemble_combines_as_the_engine(seeds, tmp_path):
    """EnsemblePredictor.predict on k members' heads (stand-ins) with the record's pipeline gives the engine's
    stored ensemble numbers; the windows' close channel feeds the conformal scale as the engine's raw windows do."""
    from neural_trade.calibration import CalibrationPipeline
    from neural_trade.data.processor import split_arrays

    sc, store, report = seeds
    s = next(s for s in report.ensembles["scored"] if "__f-1__" in s["ensemble_id"])
    d = Path(s["dir"])
    with pytest.raises(EnsembleError, match="no artifact bundle"):      # these cells kept no artifacts
        EnsembleBundle.from_record(d)
    members = [Member.from_run_dir(store.root / m["run_dir"])
               for m in json.loads((d / "ensemble.json").read_text(encoding="utf-8"))["members"]]
    bundle = EnsembleBundle([m.run_dir / "artifacts" for m in members], CalibrationPipeline.load(str(d / "calibration")),
                            {"k": 3})
    cfg = members[0].config
    arrays = split_arrays(cfg)
    pred = EnsemblePredictor(bundle, predictors=[_FakeMember(m.run_dir, m.config) for m in members])
    batch = pred.predict(arrays["test"]["X_model"], arrays["test"]["last_close"])
    e = npz(d / "predictions_oos.npz")
    for h in HORIZONS:
        np.testing.assert_allclose(batch.delta[h], e[f"delta__{h}"], rtol=1e-12)
        np.testing.assert_allclose(batch.delta_raw[h], e[f"delta_raw__{h}"], rtol=1e-12)
        np.testing.assert_allclose(batch.direction_prob[h], e[f"direction_prob__{h}"], rtol=1e-12)
        np.testing.assert_allclose(batch.direction_prob_calibrated[h], e[f"direction_prob_calibrated__{h}"], rtol=1e-12)
        np.testing.assert_allclose(batch.variance_scaled[h], e[f"variance_scaled__{h}"], rtol=1e-12)
        np.testing.assert_allclose(batch.interval[h][0], e[f"interval_lo__{h}"], rtol=1e-6)
        np.testing.assert_allclose(batch.interval[h][1], e[f"interval_hi__{h}"], rtol=1e-6)
    saved = bundle.save(tmp_path / "bundle_copy")
    again = EnsembleBundle.load(saved)
    assert [m.resolve() for m in again.members] == [m.resolve() for m in bundle.members]
    assert again.calibration_pipeline is not None and again.meta == {"k": 3}
    other = _FakeMember(members[1].run_dir, members[1].config)
    other.bundle.pred_scale *= 1.5
    with pytest.raises(EnsembleError, match="target scale and mean"):
        EnsemblePredictor(bundle, predictors=[_FakeMember(members[0].run_dir, members[0].config), other])
    shifted = _FakeMember(members[1].run_dir, members[1].config.copy(DIR_DEADBAND_BPS=9.0))
    with pytest.raises(EnsembleError, match=r"configuration differs from the first member's in \['DIR_DEADBAND_BPS'\]"):
        EnsemblePredictor(bundle, predictors=[_FakeMember(members[0].run_dir, members[0].config), shifted])


# ------------------------------------------------------------------ only a done record is served (no TensorFlow)
def _records(store: Path, *, calibrated: bool = False, commits=(None, None)):
    """Two ensemble records of two members with artifact bundles, written by the engine's own writers without
    scoring anything: one refused before scoring (``_write_refused``), one failed while scoring (``write_ensemble`` on
    members whose role no scoring knows). ``calibrated``: the member bundles hold a calibration pipeline (their
    meta.json ``has_calibration`` and a ``calibration/``), as every engine cell's does. ``commits``: the commits the
    two member cells record. Returns (refused dir, failed dir, member run ids, artifact dirs)."""
    from neural_trade.core.config import Config
    from neural_trade.experiments.ensemble import _write_refused, write_ensemble

    cells, members = [], []
    for seed in (0, 1):
        run_id = f"20261223T000000Z-abc1234-0000000{seed}-default__f-1__s{seed}-123456"
        run_dir = store / "scenarios" / "x" / run_id
        (run_dir / "artifacts").mkdir(parents=True)
        (run_dir / "artifacts" / "meta.json").write_text(json.dumps({"has_calibration": True} if calibrated else {}),
                                                         encoding="utf-8")
        if calibrated:
            (run_dir / "artifacts" / "calibration").mkdir()
        cells.append(SimpleNamespace(run_id=run_id, run_dir=run_dir, seed=seed, cell_key=f"default__f-1__s{seed}",
                                     role="dev"))
        members.append(Member(run_dir, run_id, {"engine": {"seed": seed, "fold": -1, "role": "lockbox",
                                                           "configuration": "default", "commit": commits[seed]}},
                              {"status": "done"}, Config()))
    settings = ScoringSettings("calibrated_quantile", calibrate=False)
    refused = _write_refused(out_root=store, scenario="x", configuration="default", fold=-1, cells=cells,
                             settings=settings, spec_hash=None, member_store=store,
                             error=EnsembleError(f"member {cells[1].run_id}: status 'failed', not done"))
    failed = write_ensemble(SimpleNamespace(members=members, reference=members[0], config=Config()), out_root=store,
                            scenario="y", settings=settings, member_store=store)
    assert (refused.status, failed.status) == ("failed", "failed")
    return refused.directory, failed.directory, [c.run_id for c in cells], [c.run_dir / "artifacts" for c in cells]


def _state(d: Path, state: str) -> None:
    """Put the failed record ``d`` into ``state`` by its files, as an interruption or a hand would leave it."""
    result = d / "result.json"
    if state in ("interrupted", "no result.json"):
        result.unlink()
        if state == "interrupted":      # stopped between its calibration/ and result.json, which comes last
            (d / "calibration").mkdir()
            for name in ("eval_report_dev.json", "predictions_oos.npz"):
                (d / name).write_text("{}", encoding="utf-8")
    elif state == "unreadable":
        result.write_text('{"status": "do', encoding="utf-8")
    elif state == "running":
        result.write_text(json.dumps({"status": "running"}), encoding="utf-8")
    elif state == "done":
        result.write_text(json.dumps({"status": "done", "scores": {}}), encoding="utf-8")


@pytest.mark.parametrize("state, match", [
    ("refused", r"refused: its members were refused before scoring \(EnsembleError: member {s1}: status 'failed', "
                r"not done\)"),
    ("failed", r"failed while scoring \(EnsembleError: the members' role 'lockbox' is not one of"),
    ("interrupted", r"interrupted: it holds \['calibration', 'eval_report_dev\.json', 'predictions_oos\.npz'\] but no "
                    r"result\.json, which the engine writes last"),
    ("no result.json", r"no result\.json: never scored"),
    ("unreadable", r"its result\.json does not read \(JSONDecodeError"),
    ("running", r"status 'running', not done"),
])
def test_only_a_done_record_is_served_and_the_refusal_names_the_record_and_its_state(tmp_path, state, match):
    refused, failed, run_ids, _art = _records(tmp_path / "runs")
    d = refused if state == "refused" else failed
    _state(d, state)
    pattern = (rf"^ensemble record {re.escape(str(d))}: " + match.format(s1=re.escape(run_ids[1]))
               + r"(.*); only a done ensemble is served$")
    with pytest.raises(EnsembleError, match=pattern):
        EnsembleBundle.from_record(d)


def test_a_done_record_of_uncalibrated_members_loads_without_calibration(tmp_path):
    """Members without a calibration pipeline (their bundles say so): the engine fitted none for the ensemble, the
    record rightly has no calibration/, and serves the members' combination as scored."""
    _refused, d, run_ids, art = _records(tmp_path / "runs")
    _state(d, "done")
    assert not (d / "calibration").exists()
    assert not any(json.loads((a / "meta.json").read_text(encoding="utf-8")).get("has_calibration") for a in art)
    b = EnsembleBundle.from_record(d)
    assert b.calibration_pipeline is None and [m.resolve() for m in b.members] == [a.resolve() for a in art]
    assert b.meta["member_run_ids"] == run_ids and b.meta["k"] == 2
    with pytest.raises(EnsembleError, match="a saved ensemble bundle, not an engine record: load it with "
                                            "EnsembleBundle.load"):
        EnsembleBundle.from_record(b.save(tmp_path / "saved"))


def _fitted_pipeline(n: int = 300):
    """A small CalibrationPipeline fitted on synthetic heads (temperature and conformal; no TensorFlow)."""
    from neural_trade.calibration import CalibrationPipeline

    rng = np.random.default_rng(3)
    y = rng.normal(0.0, 10.0, (n, len(HORIZONS)))
    heads = {"delta": {h: 0.3 * y[:, i] + rng.normal(0.0, 5.0, n) for i, h in enumerate(HORIZONS)},
             "direction_prob": {h: 1.0 / (1.0 + np.exp(-0.1 * y[:, i])) for i, h in enumerate(HORIZONS)},
             "variance": {h: np.ones(n) for h in HORIZONS}}
    return CalibrationPipeline().fit_from_arrays(heads, y, np.full(n, 100.0))


def test_a_record_of_calibrated_members_without_its_calibration_is_refused_by_name(tmp_path):
    """NT-478 (2): the members' bundles hold their pipelines, so the engine fitted the ensemble's; with the record's
    calibration/ gone, from_record names the record instead of serving without it. With it, the record loads."""
    _refused, d, run_ids, art = _records(tmp_path / "runs", calibrated=True)
    _state(d, "done")
    pattern = (rf"^ensemble record {re.escape(str(d))}: its members \[{re.escape(repr(run_ids[0]))}, "
               rf"{re.escape(repr(run_ids[1]))}\] serve through their own calibration pipelines, .* but the record's "
               r"calibration/ is gone: it would serve without the ensemble's temperature, delta shrinkage and "
               r"conformal intervals")
    with pytest.raises(EnsembleError, match=pattern):
        EnsembleBundle.from_record(d)
    _fitted_pipeline().save(str(d / "calibration"))
    b = EnsembleBundle.from_record(d)
    assert b.calibration_pipeline is not None and tuple(b.calibration_pipeline.horizons) == HORIZONS
    assert b.meta["member_run_ids"] == run_ids


def test_a_calibrated_member_without_its_own_calibration_is_refused_by_name(tmp_path):
    """A member bundle that says it has a pipeline but lost its calibration/ would serve its raw delta as the served
    one (ArtifactBundle.load drops a missing pipeline): refused by from_record and by EnsemblePredictor, by name."""
    from neural_trade.serving.ensemble import member_calibrated

    _refused, d, run_ids, art = _records(tmp_path / "runs", calibrated=True)
    _state(d, "done")
    _fitted_pipeline().save(str(d / "calibration"))
    shutil.rmtree(art[1] / "calibration")
    msg = (rf"member {re.escape(run_ids[1])}: its bundle {re.escape(str(art[1]))} says it has a calibration pipeline, "
           r"but its calibration/ is gone: it would serve its raw delta as the served one")
    with pytest.raises(EnsembleError, match=msg):
        EnsembleBundle.from_record(d)
    assert member_calibrated(art[0], run_ids[0]) is True
    saved = EnsembleBundle(list(art), None, {}).save(tmp_path / "saved")
    with pytest.raises(EnsembleError, match=r"member bundle .*: its bundle .* says it has a calibration pipeline"):
        EnsemblePredictor.from_artifacts(saved)       # refused before any member network is loaded
    (art[0] / "meta.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(EnsembleError, match=rf"member {re.escape(run_ids[0])}: its bundle's meta.json does not read"):
        member_calibrated(art[0], run_ids[0])


def test_the_newest_attempt_of_an_ensemble_is_ordered_by_its_number(tmp_path):
    """Retries within one second: ``<id>-r10`` is newer than ``<id>-r9``; a later second still comes first."""
    eid = "ens-default__f-1__k2-0123abcd-456789"
    base = tmp_path / "scenarios" / "x" / "ensembles"
    for attempt in range(1, 11):
        d = base / (eid if attempt == 1 else f"{eid}-r{attempt}")
        d.mkdir(parents=True)
        (d / "ensemble.json").write_text(json.dumps({"ensemble_id": eid, "scenario": "x", "configuration": "default",
                                                     "k": 2, "created_utc": "20261223T060000Z"}), encoding="utf-8")
        (d / "result.json").write_text(json.dumps({"status": "done" if attempt == 10 else "failed"}), encoding="utf-8")
    (row,) = RunStore(tmp_path).ensemble_rows("x")
    assert row["run_dir"].endswith(f"/{eid}-r10") and row["status"] == "done"
    rec = base / f"{eid}-r3" / "ensemble.json"
    rec.write_text(rec.read_text(encoding="utf-8").replace("060000Z", "060001Z"), encoding="utf-8")
    (row,) = RunStore(tmp_path).ensemble_rows("x")
    assert row["run_dir"].endswith(f"/{eid}-r3") and row["status"] == "failed"


@pytest.mark.parametrize("commits, mixed", [
    (("abc1234", "def5678"), True),
    (("abc1234", "abc1234-dirty"), True),       # a dirty tree's changes are unknown
    (("abc1234", "abc12345"), False),           # one commit, printed at two lengths
    (("abc1234", "abc1234"), False),
    ((None, "abc1234"), False),                 # a member that records no commit is not counted
])
def test_a_record_of_members_from_different_commits_says_so_in_its_row_and_the_log(tmp_path, capsys, commits, mixed):
    """NT-478 (4): the members' commits are recorded per member; mixed ones are named in the row and in one warning
    when the ensemble is scored (no TensorFlow)."""
    from neural_trade.experiments.store import distinct_commits

    capsys.readouterr()
    _records(tmp_path / "runs", commits=commits)
    cap = capsys.readouterr()
    warned = [ln for ln in (cap.out + cap.err).splitlines() if "its members come from" in ln]
    (row,) = RunStore(tmp_path / "runs").ensemble_rows("y")
    assert row["member_commits"] == list(commits) and row["mixed_commits"] is mixed
    if mixed:
        assert len(warned) == 1 and all(c in warned[0] for c in commits) and "2 commits" in warned[0], warned
    else:
        assert warned == []
    (refused,) = RunStore(tmp_path / "runs").ensemble_rows("x")      # refused before any member was read
    assert refused["member_commits"] == [None, None] and refused["mixed_commits"] is False
    assert distinct_commits(["abc1234", "abc12345", "ABC", None, "", "def5678-dirty"]) == [
        "ABC", "abc12345", "def5678-dirty"]


def test_an_out_store_that_cannot_be_written_gives_one_line_and_its_report(seeds, tmp_path, capsys):
    """NT-478 (5): an out-store under a regular file cannot be created (no permission is changed): one error line,
    the report with the error and the ensembles left, exit code 1, no traceback, and nothing written anywhere."""
    from neural_trade.cli import main

    sc, store, _ = seeds
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump({**spec("x", **{"ensemble": None}), "overrides": sc.overrides}), encoding="utf-8")
    blocker = tmp_path / "a_file"
    blocker.write_text("not a directory", encoding="utf-8")
    before = snapshot(store.root)
    capsys.readouterr()
    out_store = blocker / "store"
    assert main(["scenario", "ensemble", str(path), "--store", str(store.root), "--out-store", str(out_store)]) == 1
    cap = capsys.readouterr()
    rep = json.loads(cap.out)
    assert rep["scored"] == [] and sorted(rep["unscored"]) == ["default__f-1__ens3", "default__f-2__ens3"]
    assert rep["error"].startswith(f"the ensemble records cannot be written under {out_store}: ")
    assert len([ln for ln in cap.err.splitlines() if "cannot be written" in ln]) == 1
    assert "Traceback" not in cap.err + cap.out
    assert snapshot(store.root) == before and blocker.read_text(encoding="utf-8") == "not a directory"


def test_scenario_run_prints_its_report_when_its_ensembles_cannot_be_written(tmp_path, bars_csv, capsys, monkeypatch):
    """NT-478 (5): the cells train and are recorded; the ensembles' directory cannot be made (a regular file holds its
    name), so the command logs one line, still prints the run's report with the error, and exits 1."""
    import neural_trade.experiments.runner as runner_module
    from neural_trade.cli import main

    monkeypatch.setattr(runner_module, "train_cell", Trainer())
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(spec(bars_csv, name="ens_blocked", folds=[-1], seeds=[0, 1])), encoding="utf-8")
    root = tmp_path / "runs"
    blocker = root / "scenarios" / "ens_blocked" / "ensembles"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("not a directory", encoding="utf-8")
    capsys.readouterr()
    assert main(["scenario", "run", str(path), "--store", str(root)]) == 1
    cap = capsys.readouterr()
    rep = json.loads(cap.out)
    assert [r["status"] for r in rep["ran"]] == ["done", "done"] and rep["failed"] == []
    assert rep["ensembles"]["scored"] == [] and rep["ensembles"]["unscored"] == ["default__f-1__ens2"]
    assert "cannot be written under" in rep["ensembles"]["error"]
    assert len([ln for ln in cap.err.splitlines() if "cannot be written" in ln]) == 1
    assert "Traceback" not in cap.err + cap.out
    assert len(RunStore(root).run_dirs("ens_blocked")) == 2 and blocker.is_file()


@pytest.mark.slow
@pytest.mark.parametrize("calibrate", [False, True])
def test_a_served_ensemble_bundle_predicts_the_engines_numbers(tmp_path, bars_csv, calibrate):
    """Criterion 4 end to end: two members trained for real (CPU) with their bundles, the engine's ensemble, then
    EnsemblePredictor on the members' bundles and the record's pipeline, on the test block's raw windows.

    ``run.calibrate`` is the pre-training loss-weight calibration (experiments.scenario.RunOptions); every engine cell
    fits its post-hoc CalibrationPipeline (runner.train_cell: ``fit_calibration=True``). So both cases serve each
    member's served delta through the member's own pipeline, then the ensemble's temperature, delta shrinkage and
    conformal intervals, and compare them with the engine's stored numbers on the same bars (NT-478 (1))."""
    import logging

    from neural_trade.data.processor import split_arrays

    overrides = {"CSV_PATH": str(bars_csv), "MAX_SEQUENCE_COUNT": 1200, "EPOCHS": 1, "BATCH_SIZE": 16, "PATIENCE": 1,
                 "EARLY": 1, "VARIANCE_CONTEXT": False}
    sc = Scenario.from_dict(spec(bars_csv, name="ens_real", folds=[-1], seeds=[0, 1], overrides=overrides,
                                 run={"calibrate": calibrate, "save_artifacts": True}))
    store = RunStore(tmp_path / "runs")
    report = Runner(sc, store).run()
    assert [r["status"] for r in report.ran] == ["done", "done"]
    (s,) = report.ensembles["scored"]
    assert s["status"] == "done", s
    d = Path(s["dir"])
    assert json.loads((d / "ensemble.json").read_text(encoding="utf-8"))["calibrate"] is calibrate
    pred = EnsemblePredictor(EnsembleBundle.from_record(d))
    assert pred.k == 2 and pred.bundle.meta["k"] == 2 and pred.bundle.meta["member_run_ids"] == s["members"]
    # the calibrated path: the record's own pipeline, and each member's, whatever run.calibrate was
    assert (d / "calibration").is_dir() and pred.bundle.calibration_pipeline is not None
    assert all(m.bundle.calibration_pipeline is not None for m in pred.members)
    cfg = Member.from_run_dir(store.root / json.loads((d / "ensemble.json").read_text(encoding="utf-8"))["members"][0]["run_dir"]).config
    test = split_arrays(cfg)["test"]
    batch = pred.predict(test["X_model"], test["last_close"])
    e = npz(d / "predictions_oos.npz")
    served = {"p_raw": (batch.direction_prob, "direction_prob"),
              "p_cal": (batch.direction_prob_calibrated, "direction_prob_calibrated"),
              "delta_raw": (batch.delta_raw, "delta_raw"), "delta": (batch.delta, "delta"),
              "var": (batch.variance_scaled, "variance_scaled"),
              "lo": ({h: batch.interval[h][0] for h in HORIZONS}, "interval_lo"),
              "hi": ({h: batch.interval[h][1] for h in HORIZONS}, "interval_hi")}
    worst = {f"{h}/{name}": float(np.max(np.abs(np.asarray(got[h], float) - e[f"{key}__{h}"])
                                         / np.maximum(np.abs(e[f"{key}__{h}"]), 1e-12)))
             for name, (got, key) in served.items() for h in HORIZONS}
    logging.getLogger(__name__).info("calibrate=%s: served against stored, max relative differences %s", calibrate,
                                     json.dumps(worst))
    for h in HORIZONS:
        np.testing.assert_allclose(batch.direction_prob[h], e[f"direction_prob__{h}"], rtol=1e-12, err_msg=h)
        np.testing.assert_allclose(batch.direction_prob_calibrated[h], e[f"direction_prob_calibrated__{h}"],
                                   rtol=1e-12, err_msg=h)
        np.testing.assert_allclose(batch.delta_raw[h], e[f"delta_raw__{h}"], rtol=1e-12, err_msg=h)
        np.testing.assert_allclose(batch.delta[h], e[f"delta__{h}"], rtol=1e-12, err_msg=h)
        np.testing.assert_allclose(batch.variance_scaled[h], e[f"variance_scaled__{h}"], rtol=1e-12, err_msg=h)
        np.testing.assert_allclose(batch.interval[h][0], e[f"interval_lo__{h}"], rtol=1e-5, err_msg=h)
        np.testing.assert_allclose(batch.interval[h][1], e[f"interval_hi__{h}"], rtol=1e-5, err_msg=h)
    # the bundle saved apart from the store serves the same numbers
    alone = EnsemblePredictor.from_artifacts(EnsembleBundle.from_record(d).save(tmp_path / "bundle"))
    again = alone.predict(test["X_model"], test["last_close"])
    for h in HORIZONS:
        assert np.array_equal(again.delta[h], batch.delta[h]) and np.array_equal(again.variance_scaled[h],
                                                                                  batch.variance_scaled[h])
    # prepare() needs no network: the same members' stored predictions give the same ensemble
    members = [Member.from_run_dir(store.root / m["run_dir"])
               for m in json.loads((d / "ensemble.json").read_text(encoding="utf-8"))["members"]]
    p = prepare(members)
    for h in HORIZONS:
        np.testing.assert_array_equal(p.frame.delta[h], e[f"delta__{h}"])
