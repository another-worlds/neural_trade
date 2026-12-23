"""pytest plugin (NT-380, NT-386, NT-363, NT-402, NT-440): apply one mutation of the code under test, chosen by the
environment variable NT380_MUT, before the tests run. Run by ``mutations.py``; ``pytest -p nt380_mut`` with this folder
on PYTHONPATH.

A source mutation replaces one exact text in one function or method (it must occur exactly once in its source) and
re-defines that function in its module, so the tests see the mutant through the module's own names. A callable
mutation changes module state or wraps a method (MA to MD are re-QA of NT-338's mutations of the gradient stage,
``D:/Разобрать/nt/nt_qa/nt338r/mutplug/nt338r_mut.py``).
"""
import importlib
import inspect
import os
import textwrap

PF = "neural_trade.training.preflight"
W = ("LAMBDA_POINT", "LAMBDA_LOCAL_TREND", "LAMBDA_GLOBAL_TREND", "LAMBDA_EXTENDED_TREND", "LAMBDA_DIR")

#: name -> (module, qualified name, old text, new text)
SOURCE = {
    # NT-380: the census's clip stage
    "C1_clip_stage_ignored": (PF, "_Census._stages", 'return effect, "gradient_clip"', "pass"),
    "C2_clip_stage_copies_the_formula": (
        PF, "_Census._clip_obs", "nn_gvs, ind_gvs, _norm = model._guard_and_clip(scaled, self._base_total)",
        "clip = float(cfg.GRAD_CLIP_NORM)\n"
        "groups = [[i for i, v in enumerate(mine) if scaled[i] is not None and (id(v) in ind_ids) == flag]"
        " for flag in (False, True)]\n"
        "nn_gvs, ind_gvs = [list(zip(tf.clip_by_global_norm([scaled[i] for i in idx], clip)[0] if clip > 0 else"
        " [scaled[i] for i in idx], [mine[i] for i in idx])) if idx else [] for idx in groups]"),
    "C3_clip_stage_below_the_clip": (PF, "_Census._clip_obs", "scaled[i] = scaled[i] * (target / norm)", "pass"),
    # NT-386: the further moves
    "E1_no_further_moves": (PF, "_escalated_moves", "for factor in ESCALATION_FACTORS:", "for factor in ():"),
    "E2_declared_knobs_moved_further": (PF, "_Census.knob", "if effect is None and not (inactive and strict):",
                                        "if effect is None:"),
    "E3_further_moves_past_the_first_that_shows": (PF, "_Census.knob", 'row["escalated_to"] = value',
                                                   'row["escalated_to"] = value\ncontinue'),
    # NT-402: the subprocess edges
    "U1_child_output_in_the_code_page": (PF, "_run_jobs", 'text=True, encoding="utf-8", errors="replace"',
                                         "text=True"),
    "D1_a_timeout_per_job": (PF, "_run_jobs", "proc.communicate(timeout=max(deadline - time.monotonic(), 1.0))",
                             "proc.communicate(timeout=float(timeout))"),
    "L1_a_waiter_without_a_limit": (PF, "_CensusLock.__enter__", "if waited_s > self.max_wait:", "if False:"),
    # NT-440: the side-by-side plan
    "S1_memory_not_read": (PF, "side_by_side_plan", "free = None if asked else _free_commit_gb()", "free = None"),
    "S2_maths_not_counted": (PF, "side_by_side_plan", "maths_gb = [float(MATHS_COMMIT_GB[p]) for p in maths_parts]",
                             "maths_gb = [0.0 for p in maths_parts]"),
    "S3_no_reserve": (PF, "side_by_side_plan", "budget = free - reserve", "budget = free"),
    "S4_waves_not_run": (PF, "_run_planned", "if waves is None:", "if True:"),
    "S5_retry_not_planned": (
        PF, "_run_census",
        'again_waves, side["retry"] = _retry_waves([s for j, s in zip(jobs, sizes) if j in again], asked)',
        "again_waves = None"),
    "S6_a_job_too_large_dropped": (
        PF, "_waves", "for i in sorted(range(len(sizes)), key=lambda j: (-float(sizes[j]), j)):",
        "for i in [j for j in sorted(range(len(sizes)), key=lambda j: (-float(sizes[j]), j))"
        " if float(sizes[j]) <= float(budget)]:"),
    "S7_no_record": (PF, "_run_census", "if side is not None:    # NT-440", "if False:    # NT-440"),
    # NT-440 criterion 2: the shards
    "R1_no_shard_runs_the_step": (PF, "census", "step=shard is None or int(shard[0]) == 0)", "step=shard is None)"),
    "R2_a_knob_lost_between_shards": (PF, "shard_knobs", "parts[target].append(moved)", "pass"),
}


def _monitor_fields_keyed():
    importlib.import_module(PF)._NO_KEY.difference_update({"MONITOR_MODE", "MONITOR_THRESHOLDS"})


def _build(census, cfg, base, model_cfg, vals):         # as NT-338 re-QA's plugin builds the training model
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.training.optim import build_optimizers
    pair = build_optimizers(cfg)
    model = CustomTrainModel(base_model=base, pred_scale=census.pred_scale, pred_mean=census.pred_mean,
                             lambda_point=vals["LAMBDA_POINT"], lambda_local_trend=vals["LAMBDA_LOCAL_TREND"],
                             lambda_global_trend=vals["LAMBDA_GLOBAL_TREND"],
                             lambda_extended_trend=vals["LAMBDA_EXTENDED_TREND"], lambda_dir=vals["LAMBDA_DIR"],
                             config=model_cfg, indicator_optimizer=pair.indicator, inputs=base.inputs,
                             outputs=base.outputs)
    model.compile(optimizer=pair.main)
    return model, pair


def _constructor_weights_never_applied():                # NT-338 re-QA's MA
    pf = importlib.import_module(PF)

    def _custom(self, cfg, base, *, record=False, reads=None):
        if record:
            from neural_trade.training.optim import build_optimizers
            build_optimizers(pf._recording(cfg, self.opt_reads))
        model_cfg = (pf._recording(cfg, self.loss_reads) if record else
                     pf._recording(cfg, reads) if reads is not None else cfg)
        for n in W:
            getattr(model_cfg, n)                         # the read is recorded ...
        return _build(self, cfg, base, model_cfg, {n: getattr(self.cfg, n) for n in W})   # ... the value never applied
    pf._Census._custom = _custom


def _constructor_weights_read_unrecorded():               # NT-338 re-QA's MC (the bug its repair round 1 fixed)
    pf = importlib.import_module(PF)

    def _custom(self, cfg, base, *, record=False, reads=None):
        from neural_trade.training.optim import build_optimizers
        build_optimizers(pf._recording(cfg, self.opt_reads) if record else cfg)
        model_cfg = (pf._recording(cfg, self.loss_reads) if record else
                     pf._recording(cfg, reads) if reads is not None else cfg)
        return _build(self, cfg, base, model_cfg, {n: getattr(cfg, n) for n in W})     # the plain Config: unrecorded
    pf._Census._custom = _custom


def _gradient_stage_without_the_variants_weights():     # NT-338 re-QA's MB
    census = importlib.import_module(PF)._Census
    real = census._grad_obs

    def _grad_obs(self, cfg, built, *, keep=False):
        return real(self, cfg.copy(**{n: getattr(self.cfg, n) for n in W}), built, keep=keep)
    census._grad_obs = _grad_obs


def _gradient_stage_of_the_base():                        # NT-338 re-QA's MD
    census = importlib.import_module(PF)._Census
    real = census._grad_obs

    def _grad_obs(self, cfg, built, *, keep=False):
        return real(self, self.cfg, built, keep=keep)
    census._grad_obs = _grad_obs


CALLABLE = {
    "K1_monitor_fields_keyed": _monitor_fields_keyed,     # NT-363
    "MA_constructor_weights_never_applied": _constructor_weights_never_applied,
    "MB_gradient_stage_without_the_variants_weights": _gradient_stage_without_the_variants_weights,
    "MC_constructor_weights_read_unrecorded": _constructor_weights_read_unrecorded,
    "MD_gradient_stage_of_the_base": _gradient_stage_of_the_base,
}


def _apply_source(name):
    module_name, qualname, old, new = SOURCE[name]
    module = importlib.import_module(module_name)
    *path, attr = qualname.split(".")
    owner = module
    for part in path:
        owner = getattr(owner, part)
    src = textwrap.dedent(inspect.getsource(getattr(owner, attr)))
    if src.count(old) != 1:
        raise RuntimeError(f"mutation {name}: the text occurs {src.count(old)} times in {qualname}")
    at = src.index(old)
    indent = src[src.rfind("\n", 0, at) + 1:at]
    src = src.replace(old, new.replace("\n", "\n" + indent))
    namespace = {}
    exec(compile(src, f"<mutant {name} of {qualname}>", "exec"), module.__dict__, namespace)
    setattr(owner, attr, namespace[attr])


def pytest_configure(config):
    name = os.environ.get("NT380_MUT", "")
    if not name or name == "none":
        return
    import neural_trade  # noqa: F401  (the CUDA DLLs on PATH before TensorFlow)
    if name in SOURCE:
        _apply_source(name)
    else:
        CALLABLE[name]()
    print(f"\n[nt380_mut] mutation {name} applied", flush=True)
