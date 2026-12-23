"""NT-444: the screen's clip rule judges each clip group's clipped share, from the model's own counters.

``CustomTrainModel`` clips the network weights ("main") and the indicator logits ("indicator") separately, each by its
own global norm against ``GRAD_CLIP_NORM``, and counts per group the updates whose pre-clip norm was above the clip
(``grad_clip_steps_main`` / ``grad_clip_steps_indicator``). Before NT-444 the rule judged the joint norm of both groups
at or above the clip, which nothing clips. These tests pin, without training (a fake training loop that plays Keras and
``_EpochTrainLogs`` for the sampler), the rule, its denominator (the finite judged updates: the lead's ruling of
2026-12-23), the skip in updates, the "not judged" rows, the names of the joint-norm telemetry and the reading of every
committed screen row; one eager test runs the model's own ``_guard_and_clip`` on chosen gradients, and one slow test
trains a reused-graph group.
"""
from __future__ import annotations

import json
import math
import types
from pathlib import Path

import pytest

from neural_trade.core.config import Config  # import neural_trade before tensorflow (CUDA DLLs on PATH)
import tensorflow as tf
from neural_trade.experiments import screen as sc
from neural_trade.experiments.screen import (CLIP_GROUPS, DEFAULT_CLIP_SKIP_UPDATES, JOINT_NORM_RENAMES, ScreenError,
                                             ScreenReport, ScreenSpec, _clip_health, _GradNormSampler,
                                             _health_from_history, apply_rules, build_trials, clip_fields,
                                             merge_results, run_screen, run_trial)
from tests.test_screen import SAFE_DATA_END, _stub_trainer, spec_dict

ROOT = Path(__file__).resolve().parents[1]
CLIP = 20.0


@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("screen_nt444_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


# ------------------------------------------------------------------ a fake training loop
class _Num:
    def __init__(self, v=0.0):
        self.v = float(v)

    def numpy(self):
        return self.v


class _Counter:
    def __init__(self):
        self.v = 0.0

    def result(self):
        return self.v


class _FakeModel:
    """What the sampler reads of a ``CustomTrainModel``: the joint norm's epoch Mean, the two clip counters and the
    non-finite counter (a Keras ``Sum``, zeroed by Keras at each epoch's begin)."""

    def __init__(self, groups=CLIP_GROUPS):
        self._step_means = {"grad_global_norm": types.SimpleNamespace(total=_Num(), count=_Num())}
        self._grad_health = {f"grad_clip_steps_{g}": _Counter() for g in groups}
        self.nonfinite_grad_steps = _Counter()


class _History:
    def __init__(self, history):
        self.history = history


def drive(epochs, *, clip=CLIP, steps_known=True, groups=CLIP_GROUPS, model=None, **skip):
    """Play a training loop for a sampler: ``epochs`` is a list of epochs, each a list of updates
    ``(joint_norm, main_above, indicator_above)``; a joint norm of ``nan`` is a non-finite update, which the model's
    guard zeroes, so no group counts it and ``nonfinite_grad_steps`` does. As Keras and ``_EpochTrainLogs`` do: the
    counters and the joint Mean are zeroed at each epoch's begin, the counters count every update, the history gets
    each epoch's totals.
    The skip is the trials' default (:data:`DEFAULT_CLIP_SKIP_UPDATES` updates) unless one is given. Returns
    ``(sampler, history)``."""
    model = model if model is not None else _FakeModel(groups)
    s = _GradNormSampler(clip, **(skip or {"clip_skip_updates": DEFAULT_CLIP_SKIP_UPDATES}))
    s.model = model
    s.set_params({"epochs": len(epochs), "steps": max((len(e) for e in epochs), default=0) if steps_known else None})
    hist = {"loss": [], "nonfinite_grad_steps": []}
    hist.update({f"grad_clip_steps_{g}": [] for g in groups})
    nonfinite = getattr(model, "nonfinite_grad_steps", None) or _Counter()
    for e, updates in enumerate(epochs):
        for c in [*getattr(model, "_grad_health", {}).values(), nonfinite]:
            c.v = 0.0
        mean = model._step_means["grad_global_norm"]
        mean.total.v, mean.count.v = 0.0, 0.0
        s.on_epoch_begin(e)
        for k, (norm, main, ind) in enumerate(updates):
            s.on_train_batch_begin(k)
            assert math.isfinite(norm) or not (main or ind), "the model never counts a non-finite update clipped"
            nonfinite.v += float(not math.isfinite(norm))
            flags = {"main": main, "indicator": ind}
            for g in groups:
                counter = getattr(model, "_grad_health", {}).get(f"grad_clip_steps_{g}")
                if counter is not None:
                    counter.v += float(bool(flags[g]))
            mean.total.v += norm
            mean.count.v += 1.0
            s.on_train_batch_end(k)
        hist["loss"].append(1.0 / (e + 1))
        hist["nonfinite_grad_steps"].append(nonfinite.v)
        for g in groups:
            hist[f"grad_clip_steps_{g}"].append(model._grad_health[f"grad_clip_steps_{g}"].v
                                                if hasattr(model, "_grad_health") else 0.0)
    return s, hist


def health_of(epochs, **kw):
    s, hist = drive(epochs, **kw)
    return _health_from_history(_History(hist), s, Config())


RULES = {"finite": True, "max_clipped_share": 0.5, "output_checks": False}


# ------------------------------------------------------------------ (1) the groups, not the joint norm
def test_a_joint_norm_above_the_clip_with_both_groups_below_is_not_clipped_and_one_group_above_is():
    """Criterion 1: the rule reads the groups' counters. Every update's joint norm is 25 (above 20): with both
    groups at or below the clip nothing is clipped and the trial passes; with one group above on every judged update
    it fails, whatever the joint norm."""
    neither = health_of([[(25.0, False, False)] * 10])
    assert neither["clipped_share_larger_group"] == 0.0
    assert neither["joint_grad_norm_above_clip_share"] == 1.0   # the old rule's value would have failed it
    assert apply_rules(neither, RULES) == (True, [])
    one = health_of([[(25.0, False, True)] * 10])
    assert one["clipped_share_indicator"] == 1.0 and one["clipped_share_main"] == 0.0
    assert one["clipped_share_larger_group"] == 1.0
    ok, reasons = apply_rules(one, RULES)
    assert not ok and len(reasons) == 1 and reasons[0].startswith("clipped_share_larger_group 1.0000 > 0.5")
    # one group above the clip while the joint norm is below it cannot happen (a group's norm is at most the joint
    # one); the counters still decide: a group counted above with a joint norm of 5 fails
    low_joint = health_of([[(5.0, True, False)] * 10])
    assert low_joint["joint_grad_norm_above_clip_share"] == 0.0 and low_joint["clipped_share_larger_group"] == 1.0


def test_the_model_counts_a_group_above_the_clip_and_never_the_joint_norm():
    """Criterion 1, on the model's own code: ``CustomTrainModel._guard_and_clip`` with chosen gradients. Two groups of
    norm 15 make a joint norm of 21.2 (above 20): neither group is counted. A main group of norm 25 is counted. A group
    of norm exactly 20 is not ("above", as ``tf.clip_by_global_norm``, which leaves it unchanged). A non-finite step
    is counted in neither group (its guarded gradients are zero)."""
    from neural_trade.training.custom_model import CustomTrainModel, _AccumGroup

    main_a, main_b, ind = tf.Variable([0.0, 0.0]), tf.Variable([0.0, 0.0]), tf.Variable([0.0])
    fake = types.SimpleNamespace(
        trainable_variables=[main_a, main_b, ind], _indicator_var_ids={id(ind)}, grad_clip_norm=CLIP,
        nonfinite_grad_steps=tf.keras.metrics.Sum(), _grad_norm_max=_AccumGroup(CLIP_GROUPS, "max"),
        _grad_clip_steps=_AccumGroup(CLIP_GROUPS, "sum"))

    def step(ga, gb, gi, loss=1.0):
        grads = [tf.constant(ga, tf.float32), tf.constant(gb, tf.float32), tf.constant(gi, tf.float32)]
        nn_gvs, ind_gvs, joint = CustomTrainModel._guard_and_clip(fake, grads, tf.constant(loss, tf.float32))
        counts = {g: float(fake._grad_clip_steps[g].result()) for g in CLIP_GROUPS}
        return counts, float(joint), nn_gvs, ind_gvs

    counts, joint, _, _ = step([9.0, 0.0], [0.0, 12.0], [15.0])          # main 15, indicator 15
    assert joint == pytest.approx(math.sqrt(450.0)) and joint > CLIP
    assert counts == {"main": 0.0, "indicator": 0.0}
    counts, _, nn_gvs, _ = step([15.0, 0.0], [0.0, 20.0], [1.0])          # main 25
    assert counts == {"main": 1.0, "indicator": 0.0}
    assert float(tf.linalg.global_norm([g for g, _ in nn_gvs])) == pytest.approx(CLIP)   # and it was clipped
    counts, _, nn_gvs, _ = step([12.0, 0.0], [0.0, 16.0], [1.0])          # main exactly 20
    assert counts == {"main": 1.0, "indicator": 0.0}
    assert [g.numpy().tolist() for g, _ in nn_gvs] == [[12.0, 0.0], [0.0, 16.0]]   # left unchanged
    counts, _, _, _ = step([math.nan, 50.0], [0.0, 50.0], [50.0])         # non-finite: zeroed, never counted
    assert counts == {"main": 1.0, "indicator": 0.0}
    assert float(fake.nonfinite_grad_steps.result()) == 1.0


def test_the_larger_share_is_judged_as_a_lower_bound_of_either_group_being_scaled_down():
    """The amendment to criterion 1: per-epoch counters cannot give the union. Main is above on 2 and the indicator on
    3 of the 6 judged updates, never together: the union is 5 of 6, the rule judges 3 of 6 and the row says it is a
    lower bound. A share exactly at the limit passes (the rule fails a share ABOVE it)."""
    upd = [(10.0, False, False)] * 6 + [(10.0, True, False)] * 2 + [(10.0, False, True)] * 3 + [(10.0, False, False)]
    h = health_of([upd])
    assert h["clip_judged_updates"] == 6
    assert h["clipped_share_main"] == pytest.approx(2 / 6) and h["clipped_share_indicator"] == pytest.approx(3 / 6)
    assert h["clipped_share_larger_group"] == pytest.approx(0.5)
    assert "lower bound" in h["clip_rule"]["statement"] and h["clip_rule"]["judges"] == "clipped_share_larger_group"
    assert h["clip_rule"]["compare"] == "pre-clip group norm > GRAD_CLIP_NORM"
    assert apply_rules(h, RULES) == (True, [])
    assert apply_rules(h, dict(RULES, max_clipped_share=0.49))[0] is False


def test_only_the_groups_the_history_has_are_judged():
    """A model with one group: the larger share is that group's; the other is not recorded."""
    h = health_of([[(30.0, True, False)] * 4 + [(30.0, False, False)] * 8], groups=("main",))
    assert h["clipped_share_indicator"] is None
    assert h["clipped_share_main"] == 0.0 and h["clipped_share_larger_group"] == 0.0


# ------------------------------------------------------------------ the denominator
def test_a_non_finite_update_leaves_the_rules_denominator_and_the_joint_norms():
    """The lead's ruling of 2026-12-23: the denominator is the finite judged updates. A non-finite update has no norm
    to compare with the clip (the model never counts it clipped): it leaves the rule's denominator, as it leaves the
    joint-norm telemetry's. The row keeps the judged updates and how many of them were non-finite."""
    upd = [(10.0, False, False)] * 6 + [(30.0, True, False)] * 3 + [(math.nan, False, False)]
    h = health_of([upd])
    assert (h["clip_judged_updates"], h["clip_judged_nonfinite_updates"]) == (4, 1)
    assert h["clipped_share_main"] == 1.0 and h["clipped_share_larger_group"] == 1.0
    assert h["joint_grad_norm_steps"] == 3 and h["joint_grad_norm_above_clip_share"] == 1.0
    assert "finite judged updates" in h["clip_rule"]["statement"]
    assert h["clip_rule"]["denominator"].startswith("the finite judged updates")


def test_a_trial_clipped_on_every_finite_update_has_share_one_whatever_its_non_finite_updates():
    """The case behind the ruling (``LR`` x100 on example_6h's trial 8): 36 updates in 6 epochs of 6, the first epoch
    skipped; of the 30 judged updates 19 are non-finite and main is above the clip on the other 11. The share is
    11 of 11, not 11 of 30, and the trial fails on the clip rule itself, beside the non-finite rule."""
    epochs = [[(25.0, True, False)] * 4 + [(math.nan, False, False)] * 2]   # skipped: the first 6 updates
    for n_nonfinite in (4, 4, 4, 4, 3):
        epochs.append([(math.nan, False, False)] * n_nonfinite + [(25.0, True, False)] * (6 - n_nonfinite))
    h = health_of(epochs)
    assert (h["clip_judged_updates"], h["clip_judged_nonfinite_updates"]) == (30, 19)
    assert h["clipped_share_main"] == 1.0 and h["clipped_share_indicator"] == 0.0
    assert h["clipped_share_larger_group"] == 1.0 and h["nonfinite_grad_steps"] == 21
    ok, reasons = apply_rules(h, dict(RULES, max_nonfinite_grad_steps=0))
    assert not ok and reasons == [
        "nonfinite_grad_steps 21 > 0",
        "clipped_share_larger_group 1.0000 > 0.5 (main 1.0000, indicator 0.0000 of 11 finite judged updates (30 judged, "
        "19 non-finite); a lower bound of the share on which either group was scaled down)"]


def test_a_trial_whose_judged_updates_are_all_non_finite_is_not_judged_on_this_rule_and_still_fails():
    """No finite judged update: no share (``null``), the row says why, and the non-finite rule fails the trial, so the
    report counts it failed, not "not judged"."""
    h = health_of([[(10.0, False, False)] * 6, [(math.nan, False, False)] * 6])
    assert h["clipped_share_larger_group"] is None and h["clipped_share_main"] is None
    assert (h["clip_judged_updates"], h["clip_judged_nonfinite_updates"]) == (6, 6)
    why = "none of the 6 judged updates was finite (max_nonfinite_grad_steps judges them)"
    assert h["clip_rule"]["not_judged"] == why
    notes, unjudged = [], []
    ok, reasons = apply_rules(h, dict(RULES, max_nonfinite_grad_steps=0), notes=notes, unjudged=unjudged)
    assert not ok and reasons == ["nonfinite_grad_steps 6 > 0"]
    assert notes == [f"clipped share not judged: {why}"] and unjudged == ["max_clipped_share"]
    report = ScreenReport("x", "", 1)
    report.count({"passed": ok, "reasons": reasons, "unjudged_rules": unjudged})
    assert (report.passed, report.failed, report.not_judged) == (0, 1, 0)


def test_the_non_finite_counter_read_at_the_first_judged_update_is_subtracted():
    """Three epochs of 4 updates and a skip of 6: the first judged update is epoch 1's third. Epoch 1 has one
    non-finite update before it (skipped) and one after it (judged): the sampler reads the model's non-finite counter
    there with the clip counters, so 1 of the 6 judged updates is non-finite, and main's 2 clipped updates are 2 of 5
    (2 of 4 without the subtraction)."""
    e0 = [(30.0, True, False)] * 4
    e1 = [(math.nan, False, False), (30.0, True, False), (30.0, True, False), (math.nan, False, False)]
    e2 = [(30.0, True, False)] + [(5.0, False, False)] * 3
    s, hist = drive([e0, e1, e2], clip_skip_updates=6)
    assert s.counters_at_first_judged == {"epoch": 1, "batch": 2, "update": 6, "main": 1.0, "indicator": 0.0,
                                          "nonfinite": 1.0}
    assert hist["nonfinite_grad_steps"] == [0.0, 2.0, 0.0]
    h = _clip_health(hist, s)
    assert (h["clip_judged_updates"], h["clip_judged_nonfinite_updates"]) == (6, 1)
    assert h["clipped_share_main"] == pytest.approx(2 / 5)


def test_the_joint_telemetry_counts_above_the_clip_not_at_it():
    """"Above", as the counters: a joint norm of exactly 20 is not above 20."""
    h = health_of([[(CLIP, False, False)] * 2 + [(CLIP + 1e-3, False, False)] * 2], clip_skip_updates=0)
    assert h["joint_grad_norm_above_clip_share"] == pytest.approx(0.5)
    assert h["joint_grad_norm_max"] == pytest.approx(CLIP + 1e-3) and h["n_logged_steps"] == 4


# ------------------------------------------------------------------ (4) the skip, in updates
def test_the_skip_is_counted_in_updates_and_splits_an_epoch_at_the_first_judged_update():
    """Three epochs of 4 updates and a skip of 6: the first judged update is epoch 1's third (batch 2). The sampler
    reads the counters there, so epoch 1's two skipped clipped updates are not counted: 2 of the 6 judged."""
    e0 = [(30.0, True, False)] * 4
    e1 = [(30.0, True, False)] * 2 + [(30.0, True, False)] * 2
    e2 = [(5.0, False, False)] * 4
    s, hist = drive([e0, e1, e2], clip_skip_updates=6)
    assert s.counters_at_first_judged == {"epoch": 1, "batch": 2, "update": 6, "main": 2.0, "indicator": 0.0,
                                          "nonfinite": 0.0}
    assert s.first_judged_update == 6
    h = _clip_health(hist, s)
    assert h["clip_judged_updates"] == 6
    assert h["clipped_share_main"] == pytest.approx(2 / 6)
    assert h["clip_rule"]["skip"] == {"unit": "updates", "n": 6} and h["clip_rule"]["updates"] == 12


def test_an_explicit_skip_in_epochs_judges_whole_epochs():
    """``rules.clip_skip_epochs`` keeps its meaning (the campaign_l1 specs set it): whole epochs, no snapshot."""
    e0 = [(30.0, True, True)] * 3
    e1 = [(30.0, False, True)] + [(5.0, False, False)] * 3
    s, hist = drive([e0, e1], clip_skip_epochs=1)
    assert s.counters_at_first_judged is None and s.first_judged_update == 3
    h = _clip_health(hist, s)
    assert h["clip_judged_updates"] == 4 and h["clipped_share_indicator"] == pytest.approx(0.25)
    assert h["clip_rule"]["skip"] == {"unit": "epochs", "n": 1}


def test_a_trial_with_no_update_after_the_skip_is_not_judged_noted_and_counted_apart(tmp_path, bars_csv):
    """Criterion 4: a trial of 4 updates, clipped on every one, under the default skip of 6 updates: its share is not
    judged (``null``), the row says why in ``notes`` and ``unjudged_rules``, it fails no rule, and the report counts
    it apart from the passed trials."""
    h = health_of([[(40.0, True, True)] * 4])
    assert h["clipped_share_larger_group"] is None and h["clip_judged_updates"] == 0
    why = f"no update after the first {DEFAULT_CLIP_SKIP_UPDATES} updates (the trial ran 4)"
    assert h["clip_rule"]["not_judged"] == why
    notes, unjudged = [], []
    assert apply_rules(h, RULES, notes=notes, unjudged=unjudged) == (True, [])
    assert notes == [f"clipped share not judged: {why}"] and unjudged == ["max_clipped_share"]

    def trainer(cfg, cache, *, calibrate):
        n = 4 if int(cfg.BATCH_SIZE) == 64 else 10      # the BATCH_SIZE 32 trials judge 4 of 10 updates
        health = health_of([[(40.0, False, False)] * n])
        return health, {}, {"epoch_s": [0.0]}

    spec = ScreenSpec.from_dict(spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0], rules=RULES))
    row = run_trial(build_trials(spec)[1], spec, {}, trainer=trainer)    # BATCH_SIZE 64
    assert row["passed"] is True and row["unjudged_rules"] == ["max_clipped_share"]
    assert row["notes"] == [f"clipped share not judged: {why}"]
    report = run_screen(spec, store=tmp_path / "runs", trainer=trainer)
    assert (report.passed, report.failed, report.not_judged, report.ran) == (1, 0, 1, 2)
    assert report.unjudged_rules == {"max_clipped_share": 1} and report.to_dict()["not_judged"] == 1
    assert "1 passed, 0 failed, 1 not judged (they failed no rule, but max_clipped_share could not judge 1)" \
        in report.summary_line()


def test_a_one_epoch_screen_does_not_pass_a_network_clipped_at_every_update(bars_csv):
    """The amendment to criterion 4: the old default skip (1 epoch, clamped to EPOCHS - 1) made a one-epoch screen
    judge its opening updates, and an explicit 0 judged a network clipped at every update on them alone. Now a
    one-epoch screen judges the updates after the first 6: clipped at every update, it fails; with no update after
    them it is not judged, never passed."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0], rules=RULES)
    spec = ScreenSpec.from_dict(s)
    assert spec.clip_skip() == ("updates", DEFAULT_CLIP_SKIP_UPDATES) and spec.effective_clip_skip_epochs(1) == 0
    clipped = health_of([[(40.0, True, False)] * 10])
    assert apply_rules(clipped, spec.rules)[0] is False
    short = health_of([[(40.0, True, False)] * 6])
    report = ScreenReport("x", "", 1)
    unjudged = []
    passed, reasons = apply_rules(short, spec.rules, unjudged=unjudged)
    report.count({"passed": passed, "reasons": reasons, "unjudged_rules": unjudged})
    assert (report.passed, report.not_judged) == (0, 1)


def test_counters_that_cannot_be_read_leave_the_rule_unjudged():
    """No counters in the history, an epoch length Keras did not know (``_EpochTrainLogs`` then keeps only each
    epoch's last update), a snapshot that was not read, a counter that is not finite, or one above the epoch's judged
    updates (a clip counter: above its finite judged updates); the same for ``nonfinite_grad_steps``, which gives the
    denominator, missing, not finite, negative or above the judged updates: never a share."""
    upd = [[(30.0, True, True)] * 10]
    s, hist = drive(upd)
    for g in CLIP_GROUPS:
        del hist[f"grad_clip_steps_{g}"]
    assert "no grad_clip_steps_main" in _clip_health(hist, s)["clip_rule"]["not_judged"]
    s, hist = drive(upd, steps_known=False)
    assert "epoch length was unknown" in _clip_health(hist, s)["clip_rule"]["not_judged"]
    model = _FakeModel()
    del model._grad_health          # the counters are not on the model: the snapshot reads nothing
    s, hist = drive([[(30.0, True, True)] * 4, [(30.0, True, True)] * 4], model=model)
    hist.update({f"grad_clip_steps_{g}": [4.0, 4.0] for g in CLIP_GROUPS})
    assert "were not read" in _clip_health(hist, s)["clip_rule"]["not_judged"]
    s, hist = drive(upd)
    hist["grad_clip_steps_main"] = [math.nan]
    assert "not finite" in _clip_health(hist, s)["clip_rule"]["not_judged"]
    hist["grad_clip_steps_main"] = [11.0]     # 11 - the 6 read at the first judged update > its 4 judged updates
    h = _clip_health(hist, s)
    assert "inconsistent" in h["clip_rule"]["not_judged"] and h["clipped_share_larger_group"] is None
    # the non-finite counter, which gives the denominator
    s, hist = drive(upd)
    del hist["nonfinite_grad_steps"]
    assert _clip_health(hist, s)["clip_rule"]["not_judged"] == (
        "the training history has no nonfinite_grad_steps, so the finite judged updates (the denominator) are not "
        "known")
    for series, why in (([], "the training history has no nonfinite_grad_steps for epoch 0"),
                        ([math.nan], "nonfinite_grad_steps of epoch 0 is not finite"),
                        ([-1.0], "nonfinite_grad_steps counts -1 non-finite updates of the 4 judged in epoch 0: "
                                 "inconsistent"),
                        ([5.0], "nonfinite_grad_steps counts 5 non-finite updates of the 4 judged in epoch 0: "
                                "inconsistent")):
        hist["nonfinite_grad_steps"] = series
        h = _clip_health(hist, s)
        assert h["clip_rule"]["not_judged"] == why and h["clipped_share_larger_group"] is None
    hist["nonfinite_grad_steps"] = [2.0]      # 2 of the 4 judged non-finite; main's 10 - the 6 read = 4 > 2 finite
    h = _clip_health(hist, s)
    assert h["clip_rule"]["not_judged"] == ("grad_clip_steps_main counts 4 clipped updates of the 2 finite judged in "
                                            "epoch 0: inconsistent")
    model = _FakeModel()
    del model.nonfinite_grad_steps    # not on the model: the snapshot cannot read it
    s, hist = drive(upd, model=model)
    assert _clip_health(hist, s)["clip_rule"]["not_judged"] == (
        "the counters at the first judged update (epoch 0, batch 6) were not read (nonfinite_grad_steps)")


def test_the_spec_takes_one_unit_of_skip(bars_csv):
    def spec(**rules):
        return ScreenSpec.from_dict(spec_dict(bars_csv, rules=dict({"finite": True}, **rules)))

    assert spec().clip_skip() == ("updates", 6)
    assert spec(clip_skip_updates=0).clip_skip() == ("updates", 0)
    assert spec(clip_skip_epochs=1).clip_skip() == ("epochs", 1)
    with pytest.raises(ScreenError, match="set one of them"):
        spec(clip_skip_epochs=1, clip_skip_updates=6)
    for bad in (-1, True, 1.5, "6"):
        with pytest.raises(ScreenError, match="clip_skip_updates must be a non-negative integer"):
            spec(clip_skip_updates=bad)
    with pytest.raises(ValueError, match="give one of them"):
        _GradNormSampler(CLIP, clip_skip_epochs=1, clip_skip_updates=1)


def test_example_6h_trains_calibrated_and_judges_more_updates():
    """Criterion 3's spec: calibrated, the default skip of 6 updates, and 6 epochs: of 360 training windows, 30
    judged updates at batch 64 (6 per epoch) and 6 at batch 256 (2 per epoch); 2 epochs judged 6 and none."""
    spec = ScreenSpec.from_yaml(ROOT / "configs" / "screens" / "example_6h.yaml")
    assert spec.run.calibrate is True and spec.run.epochs == 6
    assert spec.clip_skip() == ("updates", DEFAULT_CLIP_SKIP_UPDATES)
    per_epoch = {64: math.ceil(360 / 64), 256: math.ceil(360 / 256)}
    assert {b: n * spec.run.epochs - DEFAULT_CLIP_SKIP_UPDATES for b, n in per_epoch.items()} == {64: 30, 256: 6}
    assert sorted({int(t.config.BATCH_SIZE) for t in build_trials(spec)}) == [64, 256]


# ------------------------------------------------------------------ (2) the names, and stored rows read as before
def test_the_joint_norm_keeps_its_place_in_the_row_under_names_that_say_what_it_is():
    h = health_of([[(25.0, False, False)] * 4 + [(15.0, False, False)] * 4], clip_skip_updates=2)
    for old in JOINT_NORM_RENAMES:
        assert old not in h
    assert h["joint_grad_norm_max"] == 25.0 and h["joint_grad_norm_mean"] == pytest.approx((2 * 25 + 4 * 15) / 6)
    assert h["joint_grad_norm_above_clip_share"] == pytest.approx(2 / 6) and h["joint_grad_norm_steps"] == 6
    view = clip_fields(h)
    assert view["basis"] == "groups" and view["judged_share"] == 0.0
    assert view["joint_grad_norm_max"] == 25.0


def test_a_stored_row_before_nt444_is_read_and_judged_as_it_was():
    old = {"finite": True, "clipped_share": 0.9, "grad_global_norm_max": 41.0, "grad_global_norm_mean": 22.0,
           "n_logged_steps": 12}
    view = clip_fields(old)
    assert view["basis"] == "joint" and view["judged_share"] == 0.9
    assert (view["joint_grad_norm_above_clip_share"], view["joint_grad_norm_max"], view["joint_grad_norm_mean"]) \
        == (0.9, 41.0, 22.0)
    assert view["clipped_share_main"] is None and view["clipped_share_larger_group"] is None
    notes, unjudged = [], []
    assert apply_rules(old, RULES, notes=notes, unjudged=unjudged) == (False, ["clipped_share 0.9000 > 0.5"])
    assert notes == [] and unjudged == []
    # a stub trainer's health (the old names, no clip_rule) is judged as before too
    assert apply_rules(_stub_trainer(Config(), {}, calibrate=False)[0], RULES) == (True, [])


def _committed_screens():
    out = []
    for spec_file in sorted((ROOT / "runs" / "screens").glob("*/spec-*.json")):
        rules = json.loads(spec_file.read_text(encoding="utf-8"))["rules"]
        out.append((spec_file.parent.name, rules, merge_results(ROOT / "runs", spec_file.parent.name)))
    return out


@pytest.mark.data
def test_every_committed_screen_row_is_judged_as_it_was_and_reads_under_the_new_names():
    """Criteria 2 and 5: the 976 committed rows (example_6h and the five campaign_l1 screens) carry the joint norm
    under the old names and no group counter; read through ``clip_fields`` they keep their values, and the clip rule
    gives each the clip reason it was written with. None of them can be judged again by the groups."""
    screens = _committed_screens()
    assert sum(len(rows) for _, _, rows in screens) == 976
    for name, rules, rows in screens:
        for row in rows:
            h = row["health"]
            view = clip_fields(h)
            assert view["basis"] == "joint" and "grad_clip_steps_main" not in json.dumps(row), name
            for old, new in JOINT_NORM_RENAMES.items():
                assert view[new] == h.get(old)
            _, reasons = apply_rules(h, {"max_clipped_share": rules["max_clipped_share"], "finite": False,
                                         "output_checks": False, "max_masked_steps": None})
            assert reasons == [r for r in row["reasons"] if r.startswith("clipped_share")], (name, row["trial_index"])


# ------------------------------------------------------------------ the reused-graph path
@pytest.mark.slow
def test_reused_graph_trials_start_their_clip_counters_from_zero(bars_csv):
    """The amendment: on the reused-graph path (one model and graph for a structural group) every trial's counters
    start from 0. Three trials of one group: GRAD_CLIP_NORM 1e-6 clips every update of both groups, 1e6 none, then
    1e-6 again. A count carried over from the trial before would move the shares off 1, 0 and 1. The skip of 3 updates
    makes the first judged update fall inside the first epoch, so the counters read there are checked too."""
    s = spec_dict(bars_csv, slices=[SAFE_DATA_END], seeds=[0], rules={"finite": True, "max_clipped_share": 0.5,
                                                                      "clip_skip_updates": 3, "output_checks": False})
    s["grid"] = {"axes": {"BATCH_SIZE": [32]}}
    s["run"] = {"calibrate": False, "epochs": 2}
    spec = ScreenSpec.from_dict(s)
    trial = build_trials(spec)[0]
    group = sc._TrialGroup(trial.config)
    shares, judged = [], []
    try:
        for clip in (1e-6, 1e6, 1e-6):
            cfg = trial.config.copy(GRAD_CLIP_NORM=clip)
            health, _, _ = group.run_one(cfg, {}, calibrate=False, clip_skip_updates=3)
            rule = health["clip_rule"]
            assert rule["not_judged"] is None and rule["first_judged_update"] == 3
            assert health["clip_judged_updates"] == rule["updates"] - 3
            shares.append((health["clipped_share_main"], health["clipped_share_indicator"]))
            judged.append(health["clip_judged_updates"])
    finally:
        tf.keras.backend.clear_session()
    assert shares == [(1.0, 1.0), (0.0, 0.0), (1.0, 1.0)], (shares, judged)
    assert len(set(judged)) == 1 and judged[0] > 3
