# ruff: noqa: F811 - the bars_csv fixture is imported from tests/test_experiment_engine.py
"""Engine options for pre-registered studies (NT-063), interleaved arms (NT-324) and the seeds by fold (NT-437 (3)).

The fast tests use the engine test's fake trainer (tests/test_experiment_engine.py: real fold blocks, predictions =
targets + seeded noise), so the runner, the store and the scorer run their real code without TensorFlow training.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from neural_trade.experiments.runner import Runner, run_order
from neural_trade.experiments.scenario import Scenario, config_hash
from neural_trade.experiments.speed import paired_speed, speed_markdown
from neural_trade.experiments.store import RunStore
from tests.test_experiment_engine import FakeTrainer, bars_csv, json_out, spec  # noqa: F401 - bars_csv: a fixture


def _engine(run_dir) -> dict:
    return json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))["engine"]


# ------------------------------------------------------------------ NT-324: the run order
AB_ORDER = ["a__f-2__s0", "b__f-2__s0", "b__f-2__s1", "a__f-2__s1",
            "a__f-1__s0", "b__f-1__s0", "b__f-1__s1", "a__f-1__s1"]


def test_cells_train_fold_major_with_the_arms_in_abba_order_nt324(tmp_path, bars_csv):
    """Acceptance 1: fold by fold, seed by seed, and the arms of one (fold, seed) in spec order, then reversed on the
    next (fold, seed): A B | B A | A B | B A."""
    sc = Scenario.from_dict(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}}))
    trainer = FakeTrainer()
    report = Runner(sc, RunStore(tmp_path / "runs"), trainer=trainer).run()
    assert trainer.calls == AB_ORDER
    assert [r["cell"] for r in report.ran] == AB_ORDER


def test_run_order_reverses_every_block_with_three_arms_and_keeps_every_cell_once_nt324(bars_csv):
    sc = Scenario.from_dict(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}, "c": {"LR": 0.002}},
                                 folds=[-2, -1], seeds=[0]))
    planned = Runner(sc, "unused", check_components=False).plan()
    order = [pc.key for pc in run_order(planned)]
    assert order == ["a__f-2__s0", "b__f-2__s0", "c__f-2__s0", "c__f-1__s0", "b__f-1__s0", "a__f-1__s0"]
    assert sorted(order) == sorted(pc.key for pc in planned)


def test_the_order_changes_no_cell_hash_or_run_id_nt324(tmp_path, bars_csv):
    """The spec's cells, their config hashes, the settings and spec hashes and the run names come from the spec
    alone: the order only decides when each cell trains."""
    sc = Scenario.from_dict(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}}))
    store = RunStore(tmp_path / "runs")
    Runner(sc, store, trainer=FakeTrainer()).run()
    expected = {cell.key: config_hash(cfg) for cell, cfg in sc.validate()}
    rows = store.index.rows(sc.name)
    assert {r["cell_key"]: r["config_hash"] for r in rows} == expected
    assert {r["spec_hash"] for r in rows} == {sc.spec_hash} and {r["settings_hash"] for r in rows} == {sc.settings_hash}
    from neural_trade.experiments.runner import cell_run_name

    assert all(r["run_id"].endswith(cell_run_name(sc.name, r["cell_key"])) for r in rows)


def test_a_resume_keeps_the_done_cells_and_trains_the_rest_in_the_same_order_nt324(tmp_path, bars_csv):
    """Acceptance 2: a stopped scenario resumes without retraining its done cells, and the pending ones keep the
    interleaved order."""
    sc = Scenario.from_dict(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}}))
    store = RunStore(tmp_path / "runs")
    first = FakeTrainer()
    r1 = Runner(sc, store, trainer=first).run(max_cells=3)
    assert first.calls == AB_ORDER[:3] and r1.pending == AB_ORDER[3:]
    done_before = {r["cell_key"]: r["run_id"] for r in store.index.rows(sc.name, status="done")}
    second = FakeTrainer()
    r2 = Runner(sc, store, trainer=second).run()
    assert second.calls == AB_ORDER[3:]
    assert sorted(r2.skipped) == sorted(AB_ORDER[:3])
    after = {r["cell_key"]: r["run_id"] for r in store.index.rows(sc.name, status="done")}
    assert len(after) == 8 and all(after[k] == v for k, v in done_before.items())


class TimedTrainer(FakeTrainer):
    """The fake trainer, writing a status.json with a sec_per_step: ``factor[configuration]`` times a base that
    changes with the fold (the machine's load, the same for both arms of a fold)."""

    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def __call__(self, ctx, *, calibrate, save_artifacts):
        out = super().__call__(ctx, calibrate=calibrate, save_artifacts=save_artifacts)
        eng = _engine(ctx.run_dir)
        sps = (0.40 + 0.05 * abs(int(eng["fold"]))) * self.factor[eng["configuration"]]
        (ctx.run_dir / "status.json").write_text(json.dumps({"sec_per_step": sps}), encoding="utf-8")
        return out


def test_paired_speed_gives_the_per_fold_ratio_from_adjacent_cells_nt324(tmp_path, bars_csv, monkeypatch, capsys):
    """Acceptance 3: the helper pairs each fold's two arms, which the ABBA order put next to each other, and the
    ratio removes the fold's own load (here 0.45 and 0.50 s/step): exactly 1.1 on both folds."""
    sc = Scenario.from_dict(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}}))
    store = RunStore(tmp_path / "runs")
    Runner(sc, store, trainer=TimedTrainer({"a": 1.0, "b": 1.1})).run()
    out = paired_speed(store, sc, "a", "b")
    assert len(out["pairs"]) == 4 and not out["excluded"]
    assert [f["fold"] for f in out["folds"]] == [-2, -1]
    assert all(math.isclose(f["ratio"], 1.1, rel_tol=1e-12) and f["n_pairs"] == 2 for f in out["folds"])
    assert math.isclose(out["summary"]["ratio"], 1.1, rel_tol=1e-12) and out["summary"]["n_folds"] == 2
    assert "1.1000" in speed_markdown(out)
    # the CLI prints the same numbers
    path = tmp_path / "tiny.yaml"
    path.write_text(json.dumps(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}})), encoding="utf-8")
    from neural_trade.cli import main

    assert main(["scenario", "speed", str(path), "--store", str(store.root), "--arms", "a", "b"]) == 0
    printed = json_out(capsys)
    assert math.isclose(printed["summary"]["ratio"], 1.1, rel_tol=1e-12)


def test_paired_speed_leaves_out_arms_that_did_not_train_next_to_each_other_nt324(tmp_path, bars_csv):
    """Two arms run as two separate scenarios' worth of cells (all of a, then all of b) are not adjacent except at
    the seam: those pairs are listed with the reason, never averaged."""
    store = RunStore(tmp_path / "runs")
    only_a = Scenario.from_dict(spec(bars_csv, variants={"a": {}}))
    Runner(only_a, store, trainer=TimedTrainer({"a": 1.0})).run()
    both = Scenario.from_dict(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}}))
    Runner(both, store, trainer=TimedTrainer({"a": 1.0, "b": 1.1})).run()
    out = paired_speed(store, both, "a", "b")
    assert len(out["pairs"]) + len(out["excluded"]) == 4
    assert len(out["excluded"]) >= 3
    assert all("not adjacent" in e["reason"] for e in out["excluded"])


# ------------------------------------------------------------------ NT-437 (3): each fold its own seeds
def test_seeds_by_fold_gives_each_fold_its_own_seeds_the_same_for_every_arm_nt437(tmp_path, bars_csv):
    """D-090 (3): one seed per fold, its own, the same in both arms; ``seeds`` becomes their union."""
    sc = Scenario.from_dict(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}}, seeds=None,
                                 seeds_by_fold={-2: [0], -1: [1]}))
    assert sc.seeds == [0, 1] and sc.seeds_of(-2) == [0] and sc.seeds_of(-1) == [1]
    assert [c.key for c in sc.cells()] == ["a__f-2__s0", "a__f-1__s1", "b__f-2__s0", "b__f-1__s1"]
    assert all(cfg.SEED == cell.seed and cfg.FOLD_INDEX == cell.fold for cell, cfg in sc.validate())
    assert sc.to_dict()["seeds_by_fold"] == {"-2": [0], "-1": [1]}
    trainer = FakeTrainer()
    Runner(sc, RunStore(tmp_path / "runs"), trainer=trainer).run()
    assert trainer.calls == ["a__f-2__s0", "b__f-2__s0", "b__f-1__s1", "a__f-1__s1"]     # ABBA over the blocks
    # quoted fold keys read as integers; the same cells and hash
    quoted = Scenario.from_dict(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}}, seeds=None,
                                     seeds_by_fold={"-2": [0], "-1": [1]}))
    assert quoted.spec_hash == sc.spec_hash


def test_a_spec_without_seeds_by_fold_keeps_its_cells_hashes_and_run_ids_nt437(bars_csv):
    """The option is in to_dict() only when set: a spec without it normalises exactly as before (no new key), and a
    spec whose seeds_by_fold names every seed on every fold has exactly the cells, config hashes, settings hash and
    run names of the plain spec (only the spec hash, a record of what was written, differs)."""
    from neural_trade.experiments.runner import cell_run_name

    plain = Scenario.from_dict(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}}))
    assert "seeds_by_fold" not in plain.to_dict() and plain.seeds_by_fold == {}
    full = Scenario.from_dict(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}}, seeds=None,
                                   seeds_by_fold={-2: [0, 1], -1: [0, 1]}))

    def ident(s):
        return [(c.key, config_hash(cfg), cell_run_name(s.name, c.key)) for c, cfg in s.validate()]

    assert ident(full) == ident(plain) and full.settings_hash == plain.settings_hash
    assert full.spec_hash != plain.spec_hash


def test_every_shipped_scenario_keeps_its_hashes_and_cells_nt063():
    """configs/scenarios/: none uses the new options, so none gains a key in its normalised spec or its settings."""
    import yaml

    from tests.test_experiment_engine import REPO

    checked = 0
    for path in sorted((REPO / "configs" / "scenarios").glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        sc = Scenario.from_dict(data, source=path, base_dir=path.parent)
        d, s = sc.to_dict(), sc.settings()
        assert "seeds_by_fold" not in d and "lambda_calibration" not in d and "cap_extension" not in d["run"], path
        assert "lambda_calibration" not in s and "cap_extension" not in s, path
        checked += 1
    assert checked >= 40


@pytest.mark.parametrize("change, match", [
    ({"seeds_by_fold": {-2: [0]}}, "must name exactly the folds"),
    ({"seeds_by_fold": {-2: [0], -1: [1], -3: [2]}}, "must name exactly the folds"),
    ({"seeds_by_fold": {-2: [0], -1: []}}, "non-empty list"),
    ({"seeds_by_fold": {-2: [0, 0], -1: [1]}}, "repeats a value"),
    ({"seeds_by_fold": {-2: [-1], -1: [1]}}, ">= 0"),
    ({"seeds_by_fold": {"x": [0], -1: [1]}}, "not a fold"),
    ({"seeds_by_fold": [0, 1]}, "must be a mapping"),
])
def test_a_bad_seeds_by_fold_is_refused_before_anything_runs_nt437(bars_csv, change, match):
    from neural_trade.experiments.scenario import ScenarioError

    with pytest.raises(ScenarioError, match=match):
        Scenario.from_dict(spec(bars_csv, seeds=None, **change))


def test_seeds_by_fold_refuses_seeds_a_sweep_and_an_ensemble_it_cannot_honour_nt437(bars_csv):
    from neural_trade.experiments.scenario import ScenarioError

    with pytest.raises(ScenarioError, match="leave seeds: out"):
        Scenario.from_dict(spec(bars_csv, seeds_by_fold={-2: [0], -1: [1]}))
    with pytest.raises(ScenarioError, match="sweep"):
        Scenario.from_dict(spec(bars_csv, seeds=None, seeds_by_fold={-2: [0], -1: [1]},
                                search={"LR": {"low": 1e-4, "high": 1e-2, "log": True}}))
    with pytest.raises(ScenarioError, match="does not train them on every fold"):
        Scenario.from_dict(spec(bars_csv, seeds=None, seeds_by_fold={-2: [0, 1], -1: [2]}, ensemble=True))
    ok = Scenario.from_dict(spec(bars_csv, seeds=None, seeds_by_fold={-2: [0, 1], -1: [0, 1, 2]},
                                 ensemble={"seeds": [0, 1]}))
    assert ok.ensemble["seeds"] == [0, 1]


# ------------------------------------------------------------------ NT-063 (2): EPOCHS and early stopping per arm
class ConfigTrainer(FakeTrainer):
    """Records each cell's EPOCHS, EARLY and CALLBACKS as its trainer received them."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.seen = {}

    def __call__(self, ctx, *, calibrate, save_artifacts):
        out = super().__call__(ctx, calibrate=calibrate, save_artifacts=save_artifacts)
        self.seen[self.calls[-1]] = (int(ctx.config.EPOCHS), int(ctx.config.EARLY), list(ctx.config.CALLBACKS))
        return out


def test_epochs_and_early_stopping_are_set_per_arm_by_the_variant_nt063(tmp_path, bars_csv):
    """Acceptance (2): EPOCHS and EARLY are Config fields, so a variant sets them per arm as it is; each arm's cells
    train with its own values, belong to its own config identity, and record how their training ends and which
    epoch they serve (meta.json engine.early_stopping)."""
    from neural_trade.core.config import Config

    without = [c for c in Config().CALLBACKS if c != "early_stopping"]
    sc = Scenario.from_dict(spec(bars_csv, folds=[-1], seeds=[0], variants={
        "short": {"EPOCHS": 3, "EARLY": 1}, "full": {"EPOCHS": 4, "EARLY": 4}, "last": {"EPOCHS": 4,
                                                                                       "CALLBACKS": without}}))
    trainer = ConfigTrainer()
    store = RunStore(tmp_path / "runs")
    Runner(sc, store, trainer=trainer).run()
    assert trainer.seen["short__f-1__s0"][:2] == (3, 1) and trainer.seen["full__f-1__s0"][:2] == (4, 4)
    assert "early_stopping" not in trainer.seen["last__f-1__s0"][2]
    assert len({config_hash(cfg) for _, cfg in sc.validate()}) == 3
    states = {r["cell_key"]: _engine(store.root / r["run_dir"])["early_stopping"] for r in store.index.rows(sc.name)}
    assert states["short__f-1__s0"] == {"state": "on", "epochs": 3, "patience": 1, "stoppers": ["early_stopping"],
                                        "served": "best validation epoch (D-011)"}
    assert states["full__f-1__s0"]["state"] == "off" and states["full__f-1__s0"]["served"].startswith("best")
    assert states["last__f-1__s0"] == {"state": "none", "epochs": 4, "patience": 6, "stoppers": [],
                                       "served": "last epoch"}


@pytest.mark.parametrize("early, stopper, state, epochs_run, served, source", [
    (6, True, "off", 6, 2, "EarlyStopping did not stop the run: 6 epochs ran"),   # EARLY >= EPOCHS: early stopping off
    (2, True, "on", 4, 2, "restored by EarlyStopping (stopped at epoch 4)"),
    (6, False, "none", 6, 6, "last epoch"),                                       # no early_stopping in CALLBACKS
])
def test_which_epoch_is_served_with_early_stopping_on_off_and_absent_nt063(early, stopper, state, epochs_run,
                                                                           served, source):
    """D-011 with the trainer's own stopper (callbacks.build_early_stopping) and its own restore
    (trainer._serve_best_weights), on a scripted val_loss whose best epoch is 2 of 6. With early stopping off
    (EARLY >= EPOCHS) every epoch trains and the best-validation epoch is served, restored after training; with it on
    the stopper ends the run after EARLY epochs without improvement and serves the same epoch; without the stopper
    the last epoch is served."""
    from types import SimpleNamespace

    import numpy as np

    import neural_trade  # noqa: F401 - before TensorFlow (CUDA DLLs)
    import tensorflow as tf

    from neural_trade.core.config import Config
    from neural_trade.experiments.scenario import early_stopping_of
    from neural_trade.training.callbacks import build_early_stopping
    from neural_trade.training.trainer import _serve_best_weights

    val_losses = [1.0, 0.5, 0.7, 0.8, 0.9, 1.0]
    callbacks_ = list(Config().CALLBACKS) if stopper else [c for c in Config().CALLBACKS if c != "early_stopping"]
    cfg = Config().copy(EPOCHS=6, EARLY=early, CALLBACKS=callbacks_)
    assert early_stopping_of(cfg)["state"] == state

    class Scripted(tf.keras.callbacks.Callback):
        """Sets each epoch's val_loss before the stopper reads it, and keeps each epoch's weights."""

        def __init__(self):
            super().__init__()
            self.weights = []

        def on_epoch_end(self, epoch, logs=None):
            logs["val_loss"] = val_losses[epoch]
            self.weights.append([w.copy() for w in self.model.get_weights()])

    tf.keras.utils.set_random_seed(0)
    model = tf.keras.Sequential([tf.keras.layers.Dense(1, input_shape=(3,))])
    model.compile(optimizer=tf.keras.optimizers.SGD(0.05), loss="mse")
    x = np.random.default_rng(0).normal(size=(64, 3)).astype("float32")
    y = x.sum(axis=1, keepdims=True)
    scripted = Scripted()
    cbs = [scripted] + ([build_early_stopping(cfg, SimpleNamespace(run_dir=None))] if stopper else [])
    history = model.fit(x, y, validation_data=(x, y), epochs=cfg.EPOCHS, batch_size=16, verbose=0, callbacks=cbs)
    epoch, val_loss, src = _serve_best_weights(model, cbs, history)
    assert len(history.history["val_loss"]) == epochs_run
    assert epoch == served and source in src and val_loss == pytest.approx(val_losses[served - 1])
    for got, want in zip(model.get_weights(), scripted.weights[served - 1]):
        np.testing.assert_array_equal(got, want)
    assert not np.array_equal(scripted.weights[1][0], scripted.weights[-1][0])   # the epochs did change the weights


# ------------------------------------------------------------------ NT-063 (1): lambda_calibration: once
MEASURED = {"lambda_short": 1.5, "lambda_point": 2.25, "lambda_long": 0.75, "lambda_extended_trend": 0.0,
            "lambda_dir": 3.5, "lambda_var": 0.4, "lambda_vol": 0.1, "lambda_crps": 1.25, "lambda_soft_ece": 0.0,
            "lambda_t_perp": 0.1, "lambda_casimir": 0.1, "lambda_hd": 0.1, "lambda_ife": 0.1, "ref_loss": 0.5}
FROZEN = {"LAMBDA_SHORT": 1.5, "LAMBDA_POINT": 2.25, "LAMBDA_LONG": 0.75, "LAMBDA_EXTENDED_TREND": 0.0,
          "LAMBDA_DIR": 3.5, "LAMBDA_VAR": 0.4, "LAMBDA_VOL": 0.1, "LAMBDA_CRPS": 1.25, "LAMBDA_SOFT_ECE": 0.0,
          "LAMBDA_T_PERP": 0.1, "LAMBDA_CASIMIR": 0.1, "LAMBDA_HD": 0.1, "LAMBDA_IFE": 0.1}


class Measure:
    """A stand-in for the trainer's calibration pass: counts calls and keeps the Config it measured."""

    def __init__(self, result=None):
        self.configs = []
        self.result = dict(MEASURED) if result is None else result

    def __call__(self, config):
        self.configs.append(config)
        return self.result


class LambdaTrainer(FakeTrainer):
    """Records each cell's loss-weight fields and whether it was asked for its own calibration pass."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.seen = {}

    def __call__(self, ctx, *, calibrate, save_artifacts):
        out = super().__call__(ctx, calibrate=calibrate, save_artifacts=save_artifacts)
        self.seen[self.calls[-1]] = ({f: float(getattr(ctx.config, f)) for f in FROZEN}, calibrate)
        return out


def _lc_spec(csv, **changes):
    s = spec(csv, variants={"a": {}, "b": {"LR": 0.0005}, "ece": {"LAMBDA_SOFT_ECE": 0.5}},
             lambda_calibration={"mode": "once", "fold": -2, "seed": 0}, run={"calibrate": True})
    s.update(changes)
    return s


def test_lambda_calibration_once_measures_once_and_freezes_the_same_weights_in_every_arm_nt063(tmp_path, bars_csv):
    """Acceptance (1): one measurement on the shared configuration at the named dev fold and seed; every cell trains
    with exactly those weights and no pass of its own (identical in both arms); a LAMBDA_* the variant sets stays
    the variant's; the file says what was measured; a resume reads it and measures nothing."""
    from neural_trade.experiments.runner import LOSS_WEIGHTS_FILE
    from neural_trade.experiments.scenario import config_hash_of_dir
    from neural_trade.utils.env import git_sha

    sc = Scenario.from_dict(_lc_spec(bars_csv, seeds=[0]))           # 3 arms x folds -2 (dev) and -1 (test)
    store, measure, trainer = RunStore(tmp_path / "runs"), Measure(), LambdaTrainer()
    Runner(sc, store, trainer=trainer, measure=measure).run()
    assert len(measure.configs) == 1
    m = measure.configs[0]
    assert (m.FOLD_INDEX, m.SEED, m.LR) == (-2, 0, sc.base().LR)        # the shared configuration, no variant
    assert len(trainer.seen) == 6 and all(cal is False for _, cal in trainer.seen.values())
    for key, (weights, _) in trainer.seen.items():
        want = dict(FROZEN, LAMBDA_SOFT_ECE=0.5) if key.startswith("ece") else FROZEN
        assert weights == want, key
    assert trainer.seen["a__f-1__s0"][0] == trainer.seen["b__f-1__s0"][0]
    doc = json.loads((store.scenario_dir("tiny") / LOSS_WEIGHTS_FILE).read_text(encoding="utf-8"))
    assert doc["weights"] == FROZEN and doc["measured"] == MEASURED
    assert (doc["fold"], doc["seed"], doc["commit"]) == (-2, 0, git_sha())
    assert doc["config_hash"] == config_hash(sc.base().copy(FOLD_INDEX=-2, SEED=0))
    expected = {c.key: config_hash(cfg) for c, cfg in sc.validate()}
    for r in store.index.rows("tiny"):
        d = store.root / r["run_dir"]
        eng = _engine(d)
        assert config_hash_of_dir(d) == expected[r["cell_key"]] == r["config_hash"]
        lc = eng["lambda_calibration"]
        assert lc["weights_hash"] == doc["weights_hash"] and lc["file"].endswith(LOSS_WEIGHTS_FILE)
        if r["cell_key"].startswith("ece"):
            assert lc["variant"] == {"LAMBDA_SOFT_ECE": 0.5} and "LAMBDA_SOFT_ECE" not in lc["frozen"]
        else:
            assert lc["variant"] == {} and lc["frozen"] == FROZEN
    again = Runner(sc, store, trainer=trainer, measure=measure).run()
    assert len(measure.configs) == 1 and again.ran == [] and len(again.skipped) == 6


def test_frozen_weights_are_another_result_than_each_cell_calibrating_itself_nt063(tmp_path, bars_csv):
    """The option is in the cells' settings: a frozen-weights cell never counts as a self-calibrated cell's result,
    and a spec without it keeps its cells, hashes and run ids."""
    from neural_trade.experiments.runner import cell_run_name

    plain = Scenario.from_dict(spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}}, run={"calibrate": True},
                                    folds=[-2], seeds=[0]))
    frozen = Scenario.from_dict(_lc_spec(bars_csv, variants={"a": {}, "b": {"LR": 0.0005}}, folds=[-2], seeds=[0]))
    assert frozen.settings_hash != plain.settings_hash and frozen.spec_hash != plain.spec_hash
    assert "lambda_calibration" not in plain.to_dict() and "lambda_calibration" not in plain.settings()
    store = RunStore(tmp_path / "runs")
    Runner(plain, store, trainer=FakeTrainer()).run()
    trainer = LambdaTrainer()
    report = Runner(frozen, store, trainer=trainer, measure=Measure()).run()
    assert len(report.ran) == 2 and report.skipped == []           # neither self-calibrated cell counts

    def ident(s):
        return [(c.key, config_hash(cfg), cell_run_name(s.name, c.key)) for c, cfg in s.validate()]

    assert ident(frozen) == ident(plain)       # the spec's cells are the same; the settings tell them apart


def test_lambda_calibration_refuses_the_test_fold_and_what_it_cannot_honour_before_training_nt063(tmp_path, bars_csv):
    from neural_trade.experiments.scenario import ScenarioError

    measure, trainer = Measure(), LambdaTrainer()
    sc = Scenario.from_dict(_lc_spec(bars_csv, lambda_calibration={"fold": -1, "seed": 0}))
    with pytest.raises(ScenarioError, match="is the test fold"):
        Runner(sc, RunStore(tmp_path / "runs"), trainer=trainer, measure=measure).run()
    assert measure.configs == [] and trainer.calls == []
    with pytest.raises(ScenarioError, match="needs run.train and run.calibrate"):
        Scenario.from_dict(_lc_spec(bars_csv, run={"calibrate": False}))
    for bad, match in [({"fold": -2}, "seed must be an integer"), ({"fold": "x", "seed": 0}, "fold must be"),
                       ({"fold": -2, "seed": 0, "mode": "each"}, "mode must be"),
                       ({"fold": -2, "seed": 0, "folds": [1]}, "unknown key")]:
        with pytest.raises(ScenarioError, match=match):
            Scenario.from_dict(_lc_spec(bars_csv, lambda_calibration=bad))
    failing = Measure(result=None)
    failing.result = None
    sc = Scenario.from_dict(_lc_spec(bars_csv))
    with pytest.raises(ScenarioError, match="measurement failed"):
        Runner(sc, RunStore(tmp_path / "runs2"), trainer=trainer, measure=failing).run()
    with pytest.raises(ScenarioError, match="measurement failed"):
        Runner(sc, RunStore(tmp_path / "runs3"), trainer=trainer,
               measure=Measure(result={"calib_failed": True, "calib_error": {"type": "X"}})).run()
    assert trainer.calls == []


def test_a_frozen_file_of_another_configuration_or_commit_is_refused_nt063(tmp_path, bars_csv, monkeypatch):
    from neural_trade.experiments.scenario import ScenarioError

    store, trainer = RunStore(tmp_path / "runs"), LambdaTrainer()
    sc = Scenario.from_dict(_lc_spec(bars_csv, folds=[-2], seeds=[0]))
    Runner(sc, store, trainer=trainer, measure=Measure()).run()
    other = Scenario.from_dict(_lc_spec(bars_csv, folds=[-2], seeds=[0, 1], overrides={
        **spec(bars_csv)["overrides"], "BATCH_SIZE": 64}))
    with pytest.raises(ScenarioError, match="another configuration"):
        Runner(other, store, trainer=trainer, measure=Measure()).plan()
    monkeypatch.setattr("neural_trade.utils.env.git_sha", lambda: "0000000-other")
    more = Scenario.from_dict(_lc_spec(bars_csv, folds=[-2], seeds=[0, 1]))
    with pytest.raises(ScenarioError, match="another commit's weights"):
        Runner(more, store, trainer=trainer, measure=Measure()).run()
    assert len(trainer.calls) == 3


def test_a_cell_that_finds_no_frozen_file_stops_and_done_cells_without_their_file_refuse_the_plan_nt063(
        tmp_path, bars_csv):
    from neural_trade.experiments.runner import LOSS_WEIGHTS_FILE
    from neural_trade.experiments.scenario import ScenarioError

    store, trainer = RunStore(tmp_path / "runs"), LambdaTrainer()
    sc = Scenario.from_dict(_lc_spec(bars_csv, folds=[-2], seeds=[0]))
    runner = Runner(sc, store, trainer=trainer, measure=Measure())
    runner.run(max_cells=1)
    path = store.scenario_dir("tiny") / LOSS_WEIGHTS_FILE
    planned = runner.plan()
    moved = path.with_name("moved.json")
    path.rename(moved)                                      # the file disappears after the plan
    pending = [pc for pc in planned if pc.state == "pending"]
    with pytest.raises(ScenarioError, match="disappeared"):
        runner.run_cell(pending[0])
    with pytest.raises(ScenarioError, match="does not exist; put it back"):
        Runner(sc, store, trainer=trainer, measure=Measure()).run()     # a done cell trained with the moved file
    assert len(trainer.calls) == 1


def test_two_runners_measure_once_the_second_waits_for_the_first_ones_file_nt063(tmp_path, bars_csv):
    """The measurement runs under a claim: a runner that finds the claim held measures nothing; it uses the file
    the holder writes, or refuses when none comes in time."""
    import os
    import shutil
    import threading

    from neural_trade.experiments.claims import CLAIMS_DIR, CellClaims
    from neural_trade.experiments.runner import LOSS_WEIGHTS_CLAIM, LOSS_WEIGHTS_FILE
    from neural_trade.experiments.scenario import ScenarioError

    sc = Scenario.from_dict(_lc_spec(bars_csv, folds=[-2], seeds=[0]))
    first = RunStore(tmp_path / "first")
    Runner(sc, first, trainer=LambdaTrainer(), measure=Measure()).run()
    second = RunStore(tmp_path / "second")
    claims = CellClaims(second.scenario_dir("tiny") / CLAIMS_DIR)
    assert claims.claim(LOSS_WEIGHTS_CLAIM)                 # "another runner" holds the measurement
    measure = Measure()
    with pytest.raises(ScenarioError, match="holds the claim"):
        Runner(sc, second, trainer=LambdaTrainer(), measure=measure, loss_weights_wait_s=0.3).run()
    src, dst = first.scenario_dir("tiny") / LOSS_WEIGHTS_FILE, second.scenario_dir("tiny") / LOSS_WEIGHTS_FILE

    def holder_writes():                                    # as the runner writes it: whole, never half
        shutil.copyfile(src, dst.with_suffix(".tmp"))
        os.replace(dst.with_suffix(".tmp"), dst)

    timer = threading.Timer(0.5, holder_writes)
    timer.start()
    trainer = LambdaTrainer()
    report = Runner(sc, second, trainer=trainer, measure=measure, loss_weights_wait_s=30).run()
    timer.join()
    claims.release(LOSS_WEIGHTS_CLAIM)
    assert measure.configs == [] and len(report.ran) == 3
    for key, (weights, calibrate) in trainer.seen.items():
        assert calibrate is False and weights == (dict(FROZEN, LAMBDA_SOFT_ECE=0.5) if key.startswith("ece")
                                                  else FROZEN), key


# ------------------------------------------------------------------ NT-063 (3): cap extension
class CapTrainer(FakeTrainer):
    """Reports a training history of ``epochs_run(cell, EPOCHS)`` epochs; ``stops`` names the cells whose early
    stopping ends the run (the served epoch's source says so, as trainer._serve_best_weights writes it)."""

    def __init__(self, stops=(), **kw):
        super().__init__(**kw)
        self.stops = set(stops)
        self.epochs = []

    def __call__(self, ctx, *, calibrate, save_artifacts):
        from types import SimpleNamespace

        out = super().__call__(ctx, calibrate=calibrate, save_artifacts=save_artifacts)
        key, n = self.calls[-1], int(ctx.config.EPOCHS)
        self.epochs.append((key, n))
        if key in self.stops:
            out.history = SimpleNamespace(history={"val_loss": [1.0] * (n - 1)})
            out.weights_source = f"best validation epoch, restored by EarlyStopping (stopped at epoch {n - 1})"
        else:
            out.history = SimpleNamespace(history={"val_loss": [1.0] * n})
            out.weights_source = f"best validation epoch, restored after training (EarlyStopping did not stop the " \
                                 f"run: {n} epochs ran)"
        return out


def _cap_spec(csv, **changes):
    s = spec(csv, folds=[-2], seeds=[0], variants={"a": {"EPOCHS": 3, "EARLY": 1}, "b": {"EPOCHS": 3, "EARLY": 1,
                                                                                         "LR": 0.0005}},
             run={"calibrate": False, "cap_extension": True})
    s.update(changes)
    return s


def test_a_cell_at_its_cap_trains_once_more_at_twice_the_epochs_and_both_runs_stay_nt063(tmp_path, bars_csv):
    """Acceptance (3): a at its cap is extended once (same configuration, fold, seed, 2 x EPOCHS), b stopped early
    and is not; both runs of a stay, the extension says which run it extends, supersede.json says it replaces it,
    and it is the cell's result for the identity and a resume."""
    from neural_trade.experiments.runner import CAP_EXTENSION_DECISION, SUPERSEDE_FILE, plan_table
    from neural_trade.experiments.scenario import config_hash_of_dir

    sc = Scenario.from_dict(_cap_spec(bars_csv))
    store, trainer = RunStore(tmp_path / "runs"), CapTrainer(stops={"b__f-2__s0"})
    report = Runner(sc, store, trainer=trainer).run()
    assert trainer.epochs == [("a__f-2__s0", 3), ("a__f-2__s0", 6), ("b__f-2__s0", 3)]
    assert [r["cell"] for r in report.ran] == ["a__f-2__s0", "b__f-2__s0"]
    rows = {r["run_id"]: r for r in store.index.rows("tiny")}
    a_runs = sorted((r for r in rows.values() if r["cell_key"] == "a__f-2__s0"), key=lambda r: r["run_id"])
    assert len(a_runs) == 2 and all(r["status"] == "done" for r in a_runs)
    short, ext = (store.root / r["run_dir"] for r in a_runs)
    if "cap_extension" in _engine(short):
        short, ext = ext, short
    res_short = json.loads((short / "result.json").read_text(encoding="utf-8"))
    res_ext = json.loads((ext / "result.json").read_text(encoding="utf-8"))
    assert res_short["cap"] == {"epochs": 3, "epochs_run": 3, "stopped_early": False, "hit": True}
    assert res_ext["cap"]["hit"] is False and res_ext["extends"] == res_short["run_id"]
    eng = _engine(ext)
    assert eng["cap_extension"] == {"extends": res_short["run_id"], "cell_epochs": 3, "epochs": 6}
    assert eng["spec_values"] == {"EPOCHS": 3} and eng["config_hash"] == _engine(short)["config_hash"]
    expected = {c.key: config_hash(cfg) for c, cfg in sc.validate()}
    assert config_hash_of_dir(ext) == config_hash_of_dir(short) == expected["a__f-2__s0"]
    sup = json.loads((store.scenario_dir("tiny") / SUPERSEDE_FILE).read_text(encoding="utf-8"))
    assert sup["schema_version"] == 1 and len(sup["supersedes"]) == 1
    entry = sup["supersedes"][0]
    assert set(entry) == {"old_run_id", "new_run_dir", "reason", "decision"}
    assert entry["old_run_id"] == res_short["run_id"] and entry["decision"] == CAP_EXTENSION_DECISION
    assert (store.root.resolve().parent / entry["new_run_dir"]).resolve() == ext.resolve()
    b_short = json.loads((store.root / next(r["run_dir"] for r in rows.values() if r["cell_key"] == "b__f-2__s0")
                          / "result.json").read_text(encoding="utf-8"))
    assert b_short["cap"]["hit"] is False and b_short["cap"]["stopped_early"] is True
    again = Runner(sc, store, trainer=trainer).run()
    assert again.ran == [] and sorted(again.skipped) == ["a__f-2__s0", "b__f-2__s0"] and len(trainer.epochs) == 3
    table = {row["cell"]: row for row in plan_table(Runner(sc, store).plan())}
    assert table["a__f-2__s0"]["state"] == "done" and table["a__f-2__s0"]["replaced"] == {res_short["run_id"]: ext.name}
    assert "replaced" not in table["b__f-2__s0"] and "extends" not in table["b__f-2__s0"]
    (store.scenario_dir("tiny") / SUPERSEDE_FILE).unlink()     # stopped between the extension and its record
    Runner(sc, store, trainer=trainer).run()
    assert json.loads((store.scenario_dir("tiny") / SUPERSEDE_FILE).read_text(encoding="utf-8")) == sup
    assert len(trainer.epochs) == 3


def test_a_capped_cell_whose_extension_failed_is_failed_and_a_retry_extends_it_again_nt063(tmp_path, bars_csv):
    class FailExtension(CapTrainer):
        def __call__(self, ctx, *, calibrate, save_artifacts):
            if int(ctx.config.EPOCHS) == 6:
                self.calls.append("ext")
                raise ValueError("injected failure of the extension")
            return super().__call__(ctx, calibrate=calibrate, save_artifacts=save_artifacts)

    sc = Scenario.from_dict(_cap_spec(bars_csv, variants={"a": {"EPOCHS": 3, "EARLY": 1}}))
    store = RunStore(tmp_path / "runs")
    report = Runner(sc, store, trainer=FailExtension()).run()
    assert report.failed == ["a__f-2__s0"]
    planned = Runner(sc, store).plan()
    assert planned[0].state == "failed" and planned[0].extends is not None
    trainer = CapTrainer()
    assert Runner(sc, store, trainer=trainer).run().ran == []                  # a plain resume keeps the failure
    Runner(sc, store, trainer=trainer).run(retry_failed=True)
    assert trainer.epochs == [("a__f-2__s0", 6)]                               # the extension only, not the short run
    assert Runner(sc, store).plan()[0].state == "done"


def test_cap_extension_refuses_arms_without_early_stopping_and_is_off_by_default_nt063(tmp_path, bars_csv):
    from neural_trade.experiments.scenario import ScenarioError

    sc = Scenario.from_dict(_cap_spec(bars_csv, variants={"a": {"EPOCHS": 3, "EARLY": 3}}))
    with pytest.raises(ScenarioError, match="train every epoch by design"):
        Runner(sc, RunStore(tmp_path / "runs"), trainer=CapTrainer()).run()
    plain = Scenario.from_dict(_cap_spec(bars_csv, run={"calibrate": False}))
    assert "cap_extension" not in plain.to_dict()["run"] and "cap_extension" not in plain.settings()
    store, trainer = RunStore(tmp_path / "plain"), CapTrainer()
    Runner(plain, store, trainer=trainer).run()
    assert trainer.epochs == [("a__f-2__s0", 3), ("b__f-2__s0", 3)]            # no extension without the option
    for r in store.index.rows("tiny"):
        assert "cap" not in json.loads((store.root / r["run_dir"] / "result.json").read_text(encoding="utf-8"))
    with pytest.raises(ScenarioError, match="run.train is false"):
        Scenario.from_dict(_cap_spec(bars_csv, run={"train": False, "cap_extension": True}))


# ------------------------------------------------------------------ NT-063 (4): the records
def test_each_cell_records_its_gpu_free_reading_at_the_start_nt063(tmp_path, bars_csv):
    from neural_trade.experiments.sweep import GpuStatus

    readings = []

    def gpu_check():
        readings.append(1)
        return GpuStatus(True, {"sm_max": 0.0, "fb_mib": 512.0})

    sc = Scenario.from_dict(spec(bars_csv, folds=[-1], seeds=[0]))
    store = RunStore(tmp_path / "runs")
    Runner(sc, store, trainer=FakeTrainer(), gpu_check=gpu_check).run()
    (row,) = store.index.rows("tiny")
    assert _engine(store.root / row["run_dir"])["gpu_at_start"] == {"free": True,
                                                                   "detail": {"sm_max": 0.0, "fb_mib": 512.0}}
    assert readings == [1]

    def broken():
        raise OSError("no nvidia-smi")

    store2 = RunStore(tmp_path / "runs2")
    Runner(sc, store2, trainer=FakeTrainer(), gpu_check=broken).run()
    (row,) = store2.index.rows("tiny")
    assert _engine(store2.root / row["run_dir"])["gpu_at_start"]["free"] is None and row["status"] == "done"

    def never():
        raise AssertionError("a cell that trains no network read the GPU")

    rules = Scenario.from_dict(spec(bars_csv, folds=[-1], seeds=[0], run={"train": False},
                                    strategy={"name": "ta_ma_cross", "params": {"fast": 3, "slow": 10}}))
    store3 = RunStore(tmp_path / "runs3")
    Runner(rules, store3, trainer=FakeTrainer(), gpu_check=never).run()
    (row,) = store3.index.rows("tiny")
    assert row["status"] == "done"
    assert _engine(store3.root / row["run_dir"])["gpu_at_start"] == {
        "free": None, "detail": {"note": "run.train is false: no network, no GPU reading"}}


def test_the_runners_gpu_reading_is_not_the_sweeps_launch_check_nt063(tmp_path, bars_csv, monkeypatch):
    """The reading recorded in meta.json is the runner's own call: a sweep's launch checks
    (sweep.nvidia_smi_gpu_check, which tests replace to count them) never see it."""
    from neural_trade.experiments import sweep as sweep_mod

    def launch_check(*a, **k):
        raise AssertionError("the runner's reading went through the sweep's launch check")

    monkeypatch.setattr(sweep_mod, "nvidia_smi_gpu_check", launch_check)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    store = RunStore(tmp_path / "runs")
    Runner(Scenario.from_dict(spec(bars_csv, folds=[-1], seeds=[0])), store, trainer=FakeTrainer()).run()
    (row,) = store.index.rows("tiny")
    assert _engine(store.root / row["run_dir"])["gpu_at_start"] == {
        "free": True, "detail": {"note": "CUDA_VISIBLE_DEVICES=-1: a CPU run, no GPU check"}}


@pytest.mark.slow
def test_the_measurement_is_the_trainers_own_calibration_pass_and_a_cell_trains_with_it_nt063(tmp_path, bars_csv):
    """One real tiny CPU training (NT-063 (1)): measure_loss_weights returns exactly what train_and_evaluate's own
    calibration pass gives a run of the same Config (calibration_lambdas), and a scenario cell trained by the real
    trainer gets those weights in its Config and no pass of its own."""
    import tensorflow as tf

    from neural_trade.experiments.runner import measure_loss_weights, train_cell
    from neural_trade.training.trainer import train_and_evaluate

    sc = Scenario.from_dict(_lc_spec(bars_csv, variants={"a": {}}, folds=[-2], seeds=[0]))
    cfg = sc.measurement_config()
    measured = measure_loss_weights(cfg)
    tf.keras.backend.clear_session()
    full = train_and_evaluate(config=cfg.copy(), force=True, calibrate=True, save_artifacts=False)
    assert isinstance(measured, dict) and not measured.get("calib_failed")
    assert set(measured) == set(full.calibration_lambdas)
    # the same pass on the same Config, seed and data; rel 1e-4 leaves room for float32 rounding only (CPU forward
    # passes can depend on the thread scheduling, NT-435): a pass on another Config or other data is far off
    for key, value in full.calibration_lambdas.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            assert measured[key] == pytest.approx(value, rel=1e-4, abs=1e-9), key
        else:
            assert measured[key] == value, key
    seen = []

    def trainer(ctx, *, calibrate, save_artifacts):
        seen.append(calibrate)
        return train_cell(ctx, calibrate=calibrate, save_artifacts=save_artifacts)

    store = RunStore(tmp_path / "runs")
    report = Runner(sc, store, trainer=trainer).run()
    assert [r["status"] for r in report.ran] == ["done"] and seen == [False]
    (row,) = store.index.rows("tiny")
    from neural_trade.core.config import Config
    from neural_trade.experiments.scenario import LOSS_WEIGHT_FIELDS

    from neural_trade.experiments.runner import LOSS_WEIGHTS_FILE

    stored = Config.from_stored_yaml(store.root / row["run_dir"] / "config.yaml")
    doc = json.loads((store.scenario_dir("tiny") / LOSS_WEIGHTS_FILE).read_text(encoding="utf-8"))
    assert set(doc["weights"]) == {f for k, f in LOSS_WEIGHT_FIELDS.items() if k in measured}
    for field_, value in doc["weights"].items():
        assert float(getattr(stored, field_)) == value, field_          # the cell trained with exactly the file's
    for key, field_ in LOSS_WEIGHT_FIELDS.items():                     # the runner's measurement is the same pass
        if key in measured:
            assert doc["weights"][field_] == pytest.approx(float(measured[key]), rel=1e-4), field_
    assert _engine(store.root / row["run_dir"])["lambda_calibration"]["weights_hash"] == doc["weights_hash"]


def test_the_plan_names_the_measurement_and_the_possible_extensions_before_anything_trains_nt063(
        tmp_path, bars_csv, capsys):
    """The planned cost shown before the start: `scenario plan` says that the loss weights will be measured once
    and how many cells may train once more at 2 x EPOCHS; it writes nothing."""
    from neural_trade.cli import main

    s = _cap_spec(bars_csv, lambda_calibration={"fold": -2, "seed": 0},
                  run={"calibrate": True, "cap_extension": True})
    path = tmp_path / "tiny.yaml"
    path.write_text(json.dumps(s), encoding="utf-8")
    store = tmp_path / "runs"
    assert main(["scenario", "plan", str(path), "--store", str(store)]) == 0
    out = json_out(capsys)
    assert out["counts"] == {"done": 0, "failed": 0, "pending": 2}
    assert out["lambda_calibration"]["measured"] is False and out["lambda_calibration"]["fold"] == -2
    assert out["cap_extension"]["cells_that_may_extend"] == 2 and out["cap_extension"]["extensions_due"] == 0
    assert "2 x EPOCHS" in out["cap_extension"]["cost"]
    assert not (store / "scenarios" / "tiny").exists()


def test_the_runbook_example_spec_parses_and_validates_nt063():
    """docs/RUNBOOK.md "Options for pre-registered studies": its example spec is a valid spec (no data needed)."""
    import re

    import yaml

    from tests.test_experiment_engine import REPO

    text = (REPO / "docs" / "RUNBOOK.md").read_text(encoding="utf-8")
    section = text.split("### Options for pre-registered studies", 1)[1]
    block = re.search(r"```yaml\n(.*?)```", section, re.S).group(1)
    sc = Scenario.from_dict(yaml.safe_load(block), source=REPO / "configs" / "scenarios" / "example.yaml",
                            base_dir=REPO / "configs" / "scenarios")
    cells = sc.validate()
    assert len(cells) == 10 and sc.seeds_of(-4) == [2] and sc.lambda_calibration["fold"] == -7
    assert sc.base().N_FOLDS == 8                                         # -7 and -6 are folds of the layout
    assert sc.run.cap_extension and sc.measurement_config().FOLD_INDEX == -7
    assert sc.measurement_config().LAMBDA_HD == sc.base().LAMBDA_HD          # the shared configuration, no variant
