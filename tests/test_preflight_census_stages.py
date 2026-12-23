"""NT-380 and NT-386: the knob census's gradient-clip stage, and the further moves of a weight too small to show.

* NT-380: GRAD_CLIP_NORM is a knob, observed at a stage of its own (``gradient_clip``): the base gradients, scaled to a
  global norm above the clip, through the variant's ``CustomTrainModel._guard_and_clip``, the code ``train_step`` runs
  between the gradients and the optimizers (never a copy of its formula). A clip that the training step stops applying
  fails the census as ``no_effect``. A knob of the reference config that shows only at the gradient stage is observed
  there, so that stage's coverage does not rest on the block B corner of ``test_preflight.py`` alone.
* NT-386: a loss weight small beside the others (1e-6 on the reference config) may move no observable above the
  census's relative tolerance at x1.5 (which move first shows depends on the build); before it is called ``no_effect``
  it is moved further (``preflight.ESCALATION_FACTORS`` times that move), then once to the field's class default (1.0
  when that is 0), so a weight of any size a config takes (5e-324 is 0 in float32) is observed. A value that turns
  non-finite differs. A knob observed only at a further move gets a note (``below_resolution``, level ``note``: it
  does not block). The tolerance is unchanged, so a knob the code does not read still fails at every move.

The tiny tests run on ``tiny_close_only_config`` (seconds per census); the reference-config tests build the reference
network (about half a minute each on this machine).
"""
from __future__ import annotations

import dataclasses
import math

import pytest

from neural_trade.core.config import Config
from neural_trade.training import preflight as pf


@pytest.fixture
def census_cfg(tiny_close_only_config):
    return tiny_close_only_config


def _row(res, name):
    return res["fields"][name]


def _violations(res):
    return [f for f in res["findings"] if f.get("level", "violation") != "note"]


def _notes(res):
    return [f for f in res["findings"] if f.get("level") == "note"]


def _assert_noted_if_escalated(res, name):
    """NT-386 repair: a knob observed only at a further move carries one non-blocking note, any other none."""
    row, notes = _row(res, name), [f for f in _notes(res) if f["field"] == name]
    if "escalated_to" in row:
        assert [(f["kind"], f["level"]) for f in notes] == [("below_resolution", "note")], res["findings"]
        assert notes[0]["detail"]["escalated_to"] == row["escalated_to"], notes
        assert notes[0]["detail"]["stage"] == row["stage"], notes
    else:
        assert notes == [], res["findings"]


def _with_spec(monkeypatch, name, **changes):
    """Replace one Config field's cached FieldSpec (what a field declaration would say)."""
    specs = Config.field_specs()
    monkeypatch.setitem(__import__("neural_trade.core.config", fromlist=["_SPECS"])._SPECS, Config,
                        {**specs, name: dataclasses.replace(specs[name], **changes)})


# ------------------------------------------------------------------------------------------------ NT-380 criterion 1
def test_the_clip_is_a_knob_observed_at_its_own_stage(census_cfg):
    """GRAD_CLIP_NORM (20 on the tiny config) moved to 30 changes the clipped gradient norms: an effect at the
    gradient-clip stage, at the ordinary move (no further move needed), and no finding."""
    spec = Config.field_specs()["GRAD_CLIP_NORM"]
    assert spec.is_knob and not spec.census_exempt and not spec.inactive_when
    assert census_cfg.GRAD_CLIP_NORM > 0
    res = pf.census(census_cfg, fields=["GRAD_CLIP_NORM"])
    row = _row(res, "GRAD_CLIP_NORM")
    assert res["findings"] == [], res["findings"]
    assert row["status"] == "effect" and row["stage"] == "gradient_clip", row
    assert "escalated_to" not in row and "escalated" not in row
    assert row["moved_to"] == pytest.approx(1.5 * census_cfg.GRAD_CLIP_NORM)
    assert row["effect"]["observable"] in ("clip.norm_main", "clip.norm_indicator")
    assert row["effect"]["base"] == pytest.approx(census_cfg.GRAD_CLIP_NORM, rel=1e-5)
    assert row["effect"]["variant"] == pytest.approx(1.5 * census_cfg.GRAD_CLIP_NORM, rel=1e-5)


def test_the_clip_stage_runs_the_training_models_clip_on_gradients_above_it(census_cfg, monkeypatch):
    """The stage calls ``CustomTrainModel._guard_and_clip`` (a spy on it sees every call) with each optimizer group's
    gradients at the global norm ``CLIP_AMPLITUDE x max(1, GRAD_CLIP_NORM)``, above the clip and its moved value, so
    the clip acts on both groups: their clipped norms are the clip, 20 in the base and 30 in the variant. With the clip
    off (0) the norms pass unclipped."""
    import tensorflow as tf
    from neural_trade.training.custom_model import CustomTrainModel

    seen = []
    real = CustomTrainModel._guard_and_clip

    def spy(self, grads, total):
        groups = {"main": [], "indicator": []}
        for g, v in zip(grads, self.trainable_variables):
            if g is not None:
                groups["indicator" if id(v) in self._indicator_var_ids else "main"].append(g)
        seen.append({k: float(tf.linalg.global_norm(gs)) for k, gs in groups.items() if gs})
        return real(self, grads, total)

    monkeypatch.setattr(CustomTrainModel, "_guard_and_clip", spy)
    c = pf._Census(census_cfg, step=False)
    clip = float(census_cfg.GRAD_CLIP_NORM)
    target = pf.CLIP_AMPLITUDE * max(1.0, clip)
    assert target > 1.5 * clip
    base = c._clip_obs(c.cfg, c.base)
    moved = c._clip_obs(c.cfg.copy(GRAD_CLIP_NORM=1.5 * clip), c.base)
    off = c._clip_obs(c.cfg.copy(GRAD_CLIP_NORM=0.0), c.base)
    assert len(seen) == 3, "one call of the training model's clip per observation"
    for norms in seen:
        assert set(norms) == {"main", "indicator"}       # the tiny config learns its indicator periods
        assert norms == pytest.approx({"main": target, "indicator": target}, rel=1e-5)
    assert base == pytest.approx({"clip.norm_main": clip, "clip.norm_indicator": clip}, rel=1e-5)
    assert moved == pytest.approx({"clip.norm_main": 1.5 * clip, "clip.norm_indicator": 1.5 * clip}, rel=1e-5)
    assert off == pytest.approx({"clip.norm_main": target, "clip.norm_indicator": target}, rel=1e-5)


def test_a_clip_switched_off_shows_its_effect_too(census_cfg):
    """GRAD_CLIP_NORM 0 (no clip) moved to 1 turns the clip on: an effect at the gradient-clip stage."""
    res = pf.census(census_cfg.copy(GRAD_CLIP_NORM=0.0), fields=["GRAD_CLIP_NORM"])
    row = _row(res, "GRAD_CLIP_NORM")
    assert res["findings"] == [] and row["status"] == "effect" and row["stage"] == "gradient_clip", row
    assert row["moved_to"] == 1.0 and "escalated_to" not in row


def test_the_training_step_hands_the_optimizers_what_the_clip_returns(census_cfg, monkeypatch):
    """The census's clip stage is the training step's: ``train_step`` passes ``_guard_and_clip``'s two lists of
    (gradient, variable) pairs to the main and the indicator optimizer as they are, the same objects."""
    from neural_trade.training.custom_model import CustomTrainModel

    c = pf._Census(census_cfg, step=False)
    model, _pair = c._custom(c.cfg, c.base["model"])
    returned, applied = [], []
    real = CustomTrainModel._guard_and_clip

    def spy(self, grads, total):
        out = real(self, grads, total)
        returned.append(out)
        return out

    monkeypatch.setattr(CustomTrainModel, "_guard_and_clip", spy)
    for cls in {type(model.optimizer), type(model.indicator_optimizer)}:
        def apply(self, grads_and_vars, *args, _real=cls.apply_gradients, **kwargs):
            pairs = list(grads_and_vars)
            applied.append(pairs)
            return _real(self, pairs, *args, **kwargs)

        monkeypatch.setattr(cls, "apply_gradients", apply)
    d = c.base["data"]
    model.train_step((d["x"], d["y"], d["last_close"], d["ext"]))
    assert len(returned) == 1 and len(applied) == 2
    nn_gvs, ind_gvs, _norm = returned[0]
    assert nn_gvs and ind_gvs
    for got, want in zip(applied, (nn_gvs, ind_gvs)):
        assert len(got) == len(want)
        assert all(g is wg and v is wv for (g, v), (wg, wv) in zip(got, want))


# ------------------------------------------------------------------------------------------------ NT-380 criterion 2
class _TfWithoutTheClip:
    """``custom_model``'s ``tf`` with ``clip_by_global_norm`` returning the gradients unchanged: the clip killed where
    the training step applies it (everything else is the real TensorFlow)."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    @staticmethod
    def clip_by_global_norm(t_list, clip_norm, use_norm=None, name=None):
        return list(t_list), use_norm


def _clip_op_dead(monkeypatch):
    import neural_trade.training.custom_model as cm
    monkeypatch.setattr(cm, "tf", _TfWithoutTheClip(cm.tf))


def _clip_value_fixed(monkeypatch):
    from neural_trade.training.custom_model import CustomTrainModel
    real_init = CustomTrainModel.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        self._grad_clip_norm_var.assign(5.0)    # the configured value never reaches the clip

    monkeypatch.setattr(CustomTrainModel, "__init__", init)


def _clip_never_on(monkeypatch):
    from neural_trade.training.custom_model import CustomTrainModel
    monkeypatch.setattr(CustomTrainModel, "grad_clip_norm", property(lambda self: 0.0))


@pytest.mark.parametrize("mutate", [_clip_op_dead, _clip_value_fixed, _clip_never_on],
                         ids=["the clip op does nothing", "a fixed clip value", "the clip never on"])
def test_a_clip_the_training_step_stops_applying_fails_the_census(census_cfg, monkeypatch, mutate):
    """Three ways the training step's clip goes dead, each in ``custom_model.py``: the clip itself returns the
    gradients unchanged, the constructor's value is overwritten by a constant, the clip is never switched on. Each is a
    ``no_effect`` finding for GRAD_CLIP_NORM after every further move (the unmutated code: no finding, above)."""
    mutate(monkeypatch)
    res = pf.census(census_cfg, fields=["GRAD_CLIP_NORM"])
    row = _row(res, "GRAD_CLIP_NORM")
    assert row["status"] == "no_effect", row
    assert [(f["kind"], f["field"]) for f in res["findings"]] == [("no_effect", "GRAD_CLIP_NORM")]
    further = pf._escalated_moves(Config.field_specs()["GRAD_CLIP_NORM"], census_cfg, row["moved_to"])
    assert further and row["escalated"] == further and "escalation_error" not in row
    assert "no clipped gradient norm" in res["findings"][0]["message"]
    assert res["findings"][0]["detail"]["escalated"] == further


# ------------------------------------------------------------------------------------------------ NT-380 criterion 4
@pytest.mark.tf     # NT-131: the census builds the reference network, a run-time import the marker rule cannot see
def test_a_reference_scale_weight_that_shows_only_in_the_gradients_is_observed_there():
    """The gradient stage's second test on the reference network (re-QA of NT-338: its mutations MB and MD of that stage
    were caught only by the block B corner test in ``test_preflight.py``). The reference config with the direction
    weight LAMBDA_DIR at 1e-3, every other weight at its default. Moving LAMBDA_DIR (a constructor argument of the
    training model) or its outer multiplier LAMBDA_DIR_OUTER (which the training model reads from its config) by x1.5
    takes the direction loss's weight, their product, from 1e-3 to 1.5e-3. That moves the total by 1.0e-4 of it, a
    tenth of the loss stage's tolerance, and the gradient norm of the variable it moves most by about a third, as at
    every weight from 1 to 1e-6 (0.331 to 0.335, ``runs/impl_logs/nt-380/explore_reference.log``): the direction loss is
    almost all of that variable's gradient, so the effect there is about 300 times the tolerance, far beyond what
    rounding on another build could move. Each must be an effect at the gradient stage, at its ordinary move. A gradient
    stage that lost the variant's constructor weights (MB) or computed the base's (MD) would show neither there; the
    further moves (NT-386) would then find them at the loss stage, which this test refuses.

    Not the CRPS weight at 1e-4, which this test first held: it showed only in the gradients on this machine and on the
    first CI run, and only at a further move on the second (run 51222299652). On this machine the variable it moves most
    takes almost nothing from the other terms (CRPS at 1e-6 still shows there,
    ``runs/impl_logs/nt-338/tiny_weights.log``), on that run it took more, so whether x1.5 shows there depends on the
    build or the run."""
    cfg = Config().copy(LAMBDA_DIR=1e-3)
    res = pf.census(cfg, fields=["LAMBDA_DIR", "LAMBDA_DIR_OUTER"])
    assert res["findings"] == [], res["findings"]
    for name in ("LAMBDA_DIR", "LAMBDA_DIR_OUTER"):
        row = _row(res, name)
        assert row["status"] == "effect" and row["stage"] == "gradient", row
        assert row["moved_to"] == pytest.approx(1.5 * getattr(cfg, name)) and "escalated_to" not in row, row
        assert row["effect"]["observable"].startswith("grad.var"), row
        base, variant = row["effect"]["base"], row["effect"]["variant"]
        assert abs(variant - base) > 0.1 * max(abs(base), abs(variant)), row     # far from the tolerance (1e-3)


# ------------------------------------------------------------------------------------------------ NT-386
def test_the_further_moves_are_larger_magnitudes_of_a_continuous_knob_the_config_accepts():
    specs, cfg = Config.field_specs(), Config()
    assert pf._escalated_moves(specs["LAMBDA_VAR"], cfg, 1.5e-6) == pytest.approx([1.5e-3, 1.5, 1.5e3])
    assert pf._escalated_moves(specs["GRAD_CLIP_NORM"], cfg, 30.0) == pytest.approx([3e4, 3e7, 3e10])
    assert pf._escalated_moves(specs["LAMBDA_VAR"], cfg, 0.0) == []           # nothing to scale
    assert pf._escalated_moves(specs["T_PERP_DIM"], cfg, 24) == []           # an integer knob: its move is its own
    assert pf._escalated_moves(specs["OPTIMIZER_NAME"], cfg, "adamw") == []  # a choice
    assert specs["RHO_MAX"].maximum == 1.0
    assert pf._escalated_moves(specs["RHO_MAX"], cfg, 0.6) == []             # the upper bound ends the list
    # then one absolute move, to the class default (LAMBDA_VAR's 1.0), or 1.0 for a default of 0 (LAMBDA_SOFT_ECE)
    assert specs["LAMBDA_VAR"].default == 1.0 and specs["LAMBDA_SOFT_ECE"].default == 0.0
    tiny = cfg.copy(LAMBDA_VAR=1e-20, LAMBDA_SOFT_ECE=1e-20)
    assert pf._escalated_moves(specs["LAMBDA_VAR"], tiny, 1.5e-20) == pytest.approx([1.5e-17, 1.5e-14, 1.5e-11, 1.0],
                                                                                   rel=1e-12, abs=0)
    assert pf._escalated_moves(specs["LAMBDA_SOFT_ECE"], tiny, 1.5e-20)[-1] == 1.0
    assert pf._escalated_moves(specs["LAMBDA_VAR"], tiny, 0.0) == [1.0]     # nothing to scale, still the absolute one
    sub = cfg.copy(LAMBDA_VAR=5e-324)                                         # the smallest float64 Config accepts
    moved = pf._move(specs["LAMBDA_VAR"], sub)
    assert 0 < moved < 1e-320 and pf._escalated_moves(specs["LAMBDA_VAR"], sub, moved)[-1] == 1.0
    # left out when it is the configured value (above: every knob at its default) or the ordinary move
    assert pf._escalated_moves(specs["LAMBDA_VAR"], cfg.copy(LAMBDA_VAR=0.5), 1.0) == pytest.approx([1e3, 1e6, 1e9])


def _is_one_of(value, values):
    return any(value == pytest.approx(v) for v in values)


@pytest.mark.tf     # NT-131: the census builds the reference network, a run-time import the marker rule cannot see
@pytest.mark.parametrize("name", ["LAMBDA_VAR", "LAMBDA_NLL_OUTER"])
def test_a_weight_at_1e_6_shows_its_effect(name):
    """NT-386's case: on the reference config LAMBDA_VAR or LAMBDA_NLL_OUTER alone at 1e-6, a false ``no_effect`` before
    NT-386 (``runs/impl_logs/nt-338/tiny_weights.log``). The census observes both weights and has no finding. The two
    weigh one term, the variance NLL (its inner and its outer weight), so the other one, at its default of 1, moves
    that term as little.

    Which move first shows depends on the build. On this machine (Windows) neither moves an observable above the
    tolerance at x1.5, the total by 4.4e-7 of it (``runs/impl_logs/nt-380/explore_reference.log``), and each shows at
    its first further move. On the Linux CI build (run 51217256274) an observable already showed at the ordinary move.
    So a further move is asserted only where the ordinary move showed nothing; the next two tests pin the further
    moves on every build."""
    cfg = Config().copy(**{name: 1e-6})
    res = pf.census(cfg, fields=["LAMBDA_VAR", "LAMBDA_NLL_OUTER"])
    assert _violations(res) == [], res["findings"]
    specs = Config.field_specs()
    for knob in ("LAMBDA_VAR", "LAMBDA_NLL_OUTER"):
        row = _row(res, knob)
        assert row["status"] == "effect" and row["moved_to"] == pytest.approx(1.5 * getattr(cfg, knob)), row
        assert "escalated" not in row, row
        if "escalated_to" in row:
            assert _is_one_of(row["escalated_to"], pf._escalated_moves(specs[knob], cfg, row["moved_to"])), row
        _assert_noted_if_escalated(res, knob)


@pytest.mark.tf     # NT-131: the census builds the reference network, a run-time import the marker rule cannot see
def test_a_weight_too_small_to_move_any_counted_number_is_found_by_a_further_move():
    """LAMBDA_VAR at 1e-12 on the reference config: its ordinary move (to 1.5e-12) changes the variance NLL's part of
    the float32 total (about 6.5, one rounding step 4.8e-7) and of every gradient by about 1e-12 or less, below both
    the census's relative tolerance and its absolute floor (``preflight.ABS_TOL``, 1e-9), on any build. So the census
    must move it further (NT-386) and finds it at one of the further moves (at the last, 1.5e-3, on this machine);
    without them it is a false ``no_effect``."""
    cfg = Config().copy(LAMBDA_VAR=1e-12)
    res = pf.census(cfg, fields=["LAMBDA_VAR"])
    assert _violations(res) == [], res["findings"]
    row = _row(res, "LAMBDA_VAR")
    further = pf._escalated_moves(Config.field_specs()["LAMBDA_VAR"], cfg, row["moved_to"])
    assert row["status"] == "effect" and row["moved_to"] == pytest.approx(1.5e-12), row
    assert further == pytest.approx([1.5e-9, 1.5e-6, 1.5e-3, 1.0])
    assert "escalated_to" in row and _is_one_of(row["escalated_to"], further), row
    _assert_noted_if_escalated(res, "LAMBDA_VAR")


def test_the_further_moves_are_tried_in_order_until_one_shows(census_cfg, monkeypatch):
    """The escalation apart from any network's numbers: a knob whose ordinary move and first further move show
    nothing, and whose second further move shows, is tried at exactly those values in that order, then no more, and
    is recorded at the second (``escalated_to``) with that move's effect and stage."""
    tried = []

    def stages(self, spec, var_cfg, built):
        tried.append(getattr(var_cfg, spec.name))
        if len(tried) < 3:
            return None, None
        return {"observable": "loss.total", "base": 1.0, "variant": 2.0}, "loss"

    monkeypatch.setattr(pf._Census, "_stages", stages)
    res = pf.census(census_cfg, fields=["LAMBDA_VAR"])
    row = _row(res, "LAMBDA_VAR")
    further = pf._escalated_moves(Config.field_specs()["LAMBDA_VAR"], census_cfg, row["moved_to"])
    assert len(further) == 3, further
    assert tried == pytest.approx([row["moved_to"], further[0], further[1]])
    assert row["status"] == "effect" and row["stage"] == "loss" and row["effect"]["observable"] == "loss.total", row
    assert row["escalated_to"] == pytest.approx(further[1]) and "escalated" not in row and _violations(res) == []
    _assert_noted_if_escalated(res, "LAMBDA_VAR")


@pytest.mark.parametrize("name", ["TANH_SCALE", "WEIGHT_DECAY"])
def test_a_knob_the_code_does_not_read_still_fails_after_every_further_move(census_cfg, monkeypatch, name):
    """The further moves add no false effect: TANH_SCALE (a field nothing reads) made a knob, and WEIGHT_DECAY under
    adam without its declaration, are ``no_effect`` at the ordinary move and at every further one."""
    _with_spec(monkeypatch, name, **({"knob": True} if name == "TANH_SCALE" else {"inactive_when": ()}))
    res = pf.census(census_cfg, fields=[name])
    row = _row(res, name)
    assert row["status"] == "no_effect", row
    further = pf._escalated_moves(Config.field_specs()[name], census_cfg, row["moved_to"])
    assert further and row["escalated"] == further and "escalated_to" not in row
    assert [(f["kind"], f["field"]) for f in res["findings"]] == [("no_effect", name)]


def test_a_knob_declared_to_do_nothing_is_not_moved_further(census_cfg, monkeypatch):
    """A strict ``inactive_when`` declaration (WEIGHT_DECAY under adam) is checked at its ordinary move only: the
    further moves are for a knob about to be reported as ``no_effect``, and a declared knob is not one."""
    moves = []
    real = pf._Census._stages

    def stages(self, spec, var_cfg, built):
        moves.append(getattr(var_cfg, spec.name))
        return real(self, spec, var_cfg, built)

    monkeypatch.setattr(pf._Census, "_stages", stages)
    res = pf.census(census_cfg, fields=["WEIGHT_DECAY"])
    row = _row(res, "WEIGHT_DECAY")
    assert row["status"] == "declared_inactive" and res["findings"] == [], row
    assert moves == [row["moved_to"]] and "escalated" not in row and "escalated_to" not in row


# ------------------------------------------------------------------------------------- NT-386 repair round 1 (qa-deep)
@pytest.mark.parametrize("weight", [1e-15, 1e-20, 5e-324])
def test_a_weight_of_any_size_a_config_takes_is_observed_and_noted(census_cfg, weight):
    """qa-deep of NT-386: LAMBDA_VAR below about 6e-16 moved no observable even at 1e9 times its move, a false
    ``no_effect`` at a weight Config accepts. After the relative moves the census moves it once to its class default
    (1.0), where its term shows. 5e-324 is 0 in float32, so every relative move is 0 there too and only that absolute
    move can show it. Observed only at a further move, it carries a note that does not block."""
    cfg = census_cfg.copy(LAMBDA_VAR=weight)
    res = pf.census(cfg, fields=["LAMBDA_VAR"])
    row = _row(res, "LAMBDA_VAR")
    further = pf._escalated_moves(Config.field_specs()["LAMBDA_VAR"], cfg, row["moved_to"])
    assert len(further) == 4 and further[-1] == 1.0, further
    assert row["status"] == "effect" and _violations(res) == [], (row, res["findings"])
    if weight == 5e-324:
        assert row["escalated_to"] == 1.0, row
    if "escalated_to" in row:
        assert _is_one_of(row["escalated_to"], further), row
    _assert_noted_if_escalated(res, "LAMBDA_VAR")


@pytest.mark.parametrize("weight", [1e-15, 1e-20, 5e-324])
def test_a_knob_nothing_reads_fails_at_those_sizes_after_every_move(census_cfg, monkeypatch, weight):
    """The absolute move adds no false effect: TANH_SCALE (a field nothing reads) made a knob, at the same values, is
    ``no_effect`` at the ordinary move, at every relative move and at its class default (1.0), with no note. The
    finding says what was measured, not that the code never reads it (a weight float32 holds as 0 is read)."""
    _with_spec(monkeypatch, "TANH_SCALE", knob=True)
    cfg = census_cfg.copy(TANH_SCALE=weight)
    res = pf.census(cfg, fields=["TANH_SCALE"])
    row = _row(res, "TANH_SCALE")
    further = pf._escalated_moves(Config.field_specs()["TANH_SCALE"], cfg, row["moved_to"])
    assert row["status"] == "no_effect" and row["escalated"] == further and further[-1] == 1.0, row
    assert [(f["kind"], f["field"], f["level"]) for f in res["findings"]] == [("no_effect", "TANH_SCALE",
                                                                              "violation")]
    message = res["findings"][0]["message"]
    assert "Nothing the census measures depends on it at these values" in message and "never reads" not in message
    assert "or further, to " + ", ".join(f"{v:g}" for v in further) + " changed no" in message, message


def test_a_value_that_turns_non_finite_differs_and_two_equal_non_finite_values_do_not():
    """qa-deep of NT-386: ``_differs(1, inf)`` and ``_differs(1, nan)`` were False, so a move that only made a value
    non-finite ended as ``no_effect``. A finite value that turns non-finite (or back) is a change: the knob is read.
    Two NaN, or two equal infinities, are not."""
    inf, nan = math.inf, math.nan
    for a, b in ((1.0, inf), (1.0, nan), (nan, 1.0), (-inf, 1.0), (inf, -inf), (nan, inf), (0.0, -inf)):
        assert pf._differs(a, b) and pf._differs(b, a), (a, b)
    for a, b in ((inf, inf), (-inf, -inf), (nan, nan), (1.0, 1.0 + 1e-6)):
        assert not pf._differs(a, b), (a, b)
    # the change to a non-finite value is the largest, even beside a finite change of 200%
    assert pf._first_difference({"a": 1.0, "b": 2.0}, {"a": 3.0, "b": inf}) == {"observable": "b", "base": 2.0,
                                                                               "variant": inf}
    diff = pf._first_difference({"a": 1.0, "b": 2.0}, {"a": 1.0, "b": nan})
    assert diff["observable"] == "b" and math.isnan(diff["variant"])
    assert pf._first_difference({"a": nan, "b": inf}, {"a": nan, "b": inf}) is None


@pytest.mark.parametrize("bad", [math.inf, math.nan], ids=["inf", "nan"])
def test_a_further_move_that_only_makes_a_value_non_finite_is_an_effect(census_cfg, monkeypatch, bad):
    """A knob whose ordinary move changes nothing and whose first further move makes an observable non-finite is
    observed there (the stages compare with the census's own ``_first_difference``), with a note; before the repair it
    ended as a false ``no_effect``."""

    def stages(self, spec, var_cfg, built):
        value = getattr(var_cfg, spec.name)
        effect = pf._first_difference({"loss.total": 2.0}, {"loss.total": 2.0 if value < 1e3 else bad})
        return (effect, "loss") if effect is not None else (None, None)

    monkeypatch.setattr(pf._Census, "_stages", stages)
    res = pf.census(census_cfg, fields=["LAMBDA_VAR"])
    row = _row(res, "LAMBDA_VAR")
    further = pf._escalated_moves(Config.field_specs()["LAMBDA_VAR"], census_cfg, row["moved_to"])
    assert row["moved_to"] < 1e3 <= further[0], (row, further)
    assert row["status"] == "effect" and row["escalated_to"] == further[0], row
    assert row["effect"]["observable"] == "loss.total" and not math.isfinite(row["effect"]["variant"]), row
    assert _violations(res) == [], res["findings"]
    _assert_noted_if_escalated(res, "LAMBDA_VAR")
