"""NT-444: the clip rule before the change (b25c1e40) and after it, on the same scripted training loops.

The new tests (``tests/test_screen_clip_nt444.py``) cannot run against the code before the change: they import names
the change adds, so on b25c1e40 the module fails at collection (``mutations.txt``, M0). This script shows the
behaviour instead. It loads b25c1e40's ``screen.py`` from git under its own module name (every other module is the
worktree's, which the change did not touch) and drives the old and the new ``_GradNormSampler`` through one scripted
loop per scenario, as Keras and ``_EpochTrainLogs`` would (the same fake loop as the tests): each update has a joint
gradient norm and, per group, whether its pre-clip norm was above ``GRAD_CLIP_NORM`` (the model's counters). Each
health goes through its own module's ``_health_from_history`` and ``apply_rules`` with ``max_clipped_share: 0.5``.
The old skip is the old default (1 epoch, clamped to ``EPOCHS - 1``); the new one is ``DEFAULT_CLIP_SKIP_UPDATES``.

Usage (worktree root): PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 \
    $PY runs/impl_logs/nt-444/old_rule_scenarios.py      Output: old_rule_scenarios.txt beside this file.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import types
from pathlib import Path

from neural_trade.core.config import Config  # import neural_trade before tensorflow (CUDA DLLs on PATH)
from neural_trade.experiments import screen as new

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "b25c1e40"
SCRATCH = Path("D:/Разобрать/nt/nt_scratch_1223/nt444")
CLIP = 20.0
RULES = {"finite": True, "max_clipped_share": 0.5, "output_checks": False}


def load_before():
    src = subprocess.run(["git", "show", f"{BASE}:src/neural_trade/experiments/screen.py"], cwd=ROOT,
                         capture_output=True, check=True).stdout
    SCRATCH.mkdir(parents=True, exist_ok=True)
    path = SCRATCH / "screen_before_nt444.py"
    path.write_bytes(src)
    spec = importlib.util.spec_from_file_location("screen_before_nt444", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["screen_before_nt444"] = module
    spec.loader.exec_module(module)
    return module


class _Num:
    def __init__(self):
        self.v = 0.0

    def numpy(self):
        return self.v


class _Counter:
    def __init__(self):
        self.v = 0.0

    def result(self):
        return self.v


class _History:
    def __init__(self, history):
        self.history = history


def drive(sampler, epochs):
    """``epochs``: a list of epochs, each a list of updates ``(joint_norm, main_above, indicator_above)``; a joint
    norm of ``nan`` is a non-finite update (the model's guard zeroes its gradients: no group is counted)."""
    model = types.SimpleNamespace(
        _step_means={"grad_global_norm": types.SimpleNamespace(total=_Num(), count=_Num())},
        _grad_health={f"grad_clip_steps_{g}": _Counter() for g in ("main", "indicator")},
        nonfinite_grad_steps=_Counter())   # the model's Keras Sum, zeroed by Keras at each epoch's begin
    sampler.model = model
    sampler.set_params({"epochs": len(epochs), "steps": max(len(e) for e in epochs)})
    hist = {"loss": [], "grad_clip_steps_main": [], "grad_clip_steps_indicator": [], "nonfinite_grad_steps": []}
    for e, updates in enumerate(epochs):
        for c in [*model._grad_health.values(), model.nonfinite_grad_steps]:
            c.v = 0.0
        mean = model._step_means["grad_global_norm"]
        mean.total.v = mean.count.v = 0.0
        nonfinite = 0
        sampler.on_epoch_begin(e)
        for k, (norm, main, ind) in enumerate(updates):
            sampler.on_train_batch_begin(k)
            finite = norm == norm
            nonfinite += int(not finite)
            model.nonfinite_grad_steps.v += float(not finite)
            model._grad_health["grad_clip_steps_main"].v += float(bool(main) and finite)
            model._grad_health["grad_clip_steps_indicator"].v += float(bool(ind) and finite)
            mean.total.v += norm
            mean.count.v += 1.0
            sampler.on_train_batch_end(k)
        hist["loss"].append(1.0 / (e + 1))
        hist["nonfinite_grad_steps"].append(float(nonfinite))
        for g in ("main", "indicator"):
            hist[f"grad_clip_steps_{g}"].append(model._grad_health[f"grad_clip_steps_{g}"].v)
    return _History(hist)


def verdict_old(old, epochs):
    skip = max(0, min(old.DEFAULT_CLIP_SKIP_EPOCHS, len(epochs) - 1))   # the old unset default, clamped
    sampler = old._GradNormSampler(CLIP, clip_skip_epochs=skip)
    health = old._health_from_history(drive(sampler, epochs), sampler, Config())
    ok, reasons = old.apply_rules(health, RULES)
    share = health.get("clipped_share")
    return (f"{'pass' if ok else 'FAIL'}; clipped_share {share if share is None else round(share, 4)} "
            f"(joint norm >= 20 over {sampler.n_valid_steps} logged steps, skip {skip} epoch(s))"
            + (f"; {reasons[0]}" if reasons else ""))


def verdict_new(epochs):
    sampler = new._clip_sampler(Config(), None, None)
    health = new._health_from_history(drive(sampler, epochs), sampler, Config())
    notes, unjudged = [], []
    ok, reasons = new.apply_rules(health, RULES, notes=notes, unjudged=unjudged)
    word = "NOT JUDGED" if ok and unjudged else ("pass" if ok else "FAIL")
    larger = health.get("clipped_share_larger_group")
    return (f"{word}; larger group {larger if larger is None else round(larger, 4)} (main "
            f"{health.get('clipped_share_main')}, indicator {health.get('clipped_share_indicator')}, "
            f"{health.get('clip_judged_updates')} judged updates of which {health.get('clip_judged_nonfinite_updates')} "
            f"non-finite, skip {new.DEFAULT_CLIP_SKIP_UPDATES} updates)"
            + (f"; {reasons[0]}" if reasons else "") + (f"; {notes[0]}" if notes else ""))


NAN = float("nan")
SCENARIOS = [
    ("joint norm 25 on every update, neither group above the clip (two groups of about 17.7); 2 epochs x 10",
     [[(25.0, False, False)] * 10] * 2),
    ("joint norm exactly 20 on every update, no group above; 2 epochs x 10",
     [[(20.0, False, False)] * 10] * 2),
    ("the main group above the clip on every update (joint 25); 2 epochs x 10",
     [[(25.0, True, False)] * 10] * 2),
    ("one epoch of 10 updates: the indicator group above on updates 0-5 only (the opening transient)",
     [[(25.0, False, True)] * 6 + [(5.0, False, False)] * 4]),
    ("2 epochs x 10, the main group above on every finite update; the first update of epoch 1 is non-finite (its "
     "joint norm poisons the epoch's Mean, so every later logged joint norm of the epoch reads non-finite)",
     [[(25.0, True, False)] * 10, [(NAN, False, False)] + [(25.0, True, False)] * 9]),
    ("one epoch of 30 updates (batch 64), the main group above on every update",
     [[(25.0, True, False)] * 30]),
    ("one epoch of 4 updates (batch 256), the main group above on every update",
     [[(25.0, True, False)] * 4]),
]


def main() -> None:
    old = load_before()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    lines = [f"NT-444: the clip rule before ({BASE}) and after (the worktree at {head[:8]}), max_clipped_share 0.5, "
             f"GRAD_CLIP_NORM {CLIP:g}", ""]
    for i, (what, epochs) in enumerate(SCENARIOS, start=1):
        lines += [f"S{i} {what}", f"    before: {verdict_old(old, epochs)}", f"    after:  {verdict_new(epochs)}"]
    text = "\n".join(lines) + "\n"
    (HERE / "old_rule_scenarios.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
