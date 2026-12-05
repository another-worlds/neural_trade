"""NT-385 mutation plugin: ``pytest -p mut385`` with ``NT385_MUT=<name>`` replaces one piece of NT-385's code.

Each mutation must make at least one of the new tests fail (runs/impl_logs/nt-385/mutations.py runs them all).
"""
import os

import numpy as np
import tensorflow as tf


def pytest_configure(config):
    mut = os.environ.get("NT385_MUT", "")
    if not mut:
        return
    from neural_trade.training import custom_model as cm
    C = cm.CustomTrainModel

    def guard_only(self, addends, no_own_guard):
        zeros = tf.zeros_like(addends)
        return tf.where(tf.logical_or(tf.math.is_finite(addends), tf.constant(no_own_guard)), addends, zeros)

    if mut == "raw":                     # the bookkeeping before NT-385: the addends as LossComponents gives them
        C._as_entered_total = lambda self, addends, no_own_guard: addends
    elif mut == "no_total_guard":        # the term guards only: a non-finite reg / inter_reg passes, total's guard not applied
        C._as_entered_total = lambda self, a, g: a if self.strict_loss_masks else guard_only(self, a, g)
    elif mut == "fallback_one":          # a masked term enters as 1 instead of the guard's 0
        def f(self, addends, no_own_guard):
            if self.strict_loss_masks:
                return addends
            ones = tf.ones_like(addends)
            entered = tf.where(tf.logical_or(tf.math.is_finite(addends), tf.constant(no_own_guard)), addends, ones)
            return tf.where(tf.math.is_finite(tf.reduce_sum(entered)), entered, tf.zeros_like(addends))
        C._as_entered_total = f
    elif mut == "masks_in_strict":       # strict mode masked too
        def f(self, addends, no_own_guard):
            zeros = tf.zeros_like(addends)
            entered = tf.where(tf.logical_or(tf.math.is_finite(addends), tf.constant(no_own_guard)), addends, zeros)
            return tf.where(tf.math.is_finite(tf.reduce_sum(entered)), entered, zeros)
        C._as_entered_total = f
    elif mut == "one_ulp":               # a finite addend moved by one float32 ULP
        orig = C._as_entered_total
        C._as_entered_total = lambda self, a, g: orig(self, a, g) * tf.constant(np.float32(1.0) + np.float32(2.0 ** -23))
    elif mut == "no_finite_check":       # a probed step with a non-finite statistic still counts
        def f(self, stats, scale):
            ok = scale > 0.0
            w = tf.cast(ok, tf.float32)
            for key, x in stats.items():
                self._probe_means[key].update_state(tf.where(ok, x, tf.zeros_like(x)), weight=w)
        C._probe_update = f
    elif mut == "no_scale_check":        # a probed step whose shares divide by 0 still counts
        def f(self, stats, scale):
            ok = tf.reduce_all(tf.math.is_finite(tf.stack(list(stats.values()))))
            w = tf.cast(ok, tf.float32)
            for key, x in stats.items():
                self._probe_means[key].update_state(tf.where(ok, x, tf.zeros_like(x)), weight=w)
        C._probe_update = f
    elif mut == "weight_off":            # a counted step's weight one ULP above 1
        def f(self, stats, scale):
            ok = tf.logical_and(tf.reduce_all(tf.math.is_finite(tf.stack(list(stats.values())))), scale > 0.0)
            w = tf.cast(ok, tf.float32) * tf.constant(np.float32(1.0) + np.float32(2.0 ** -23))
            for key, x in stats.items():
                self._probe_means[key].update_state(tf.where(ok, x, tf.zeros_like(x)), weight=w)
        C._probe_update = f
    elif mut == "untouched_targets":     # the probe differentiates the terms as LossComponents gives them
        orig_entered = C._as_entered_total
        orig_probe = C._run_gradient_probe

        def probe(self, *a, **k):
            self._nt385_in_probe = True
            try:
                return orig_probe(self, *a, **k)
            finally:
                self._nt385_in_probe = False

        def f(self, addends, no_own_guard):
            if getattr(self, "_nt385_in_probe", False):
                return addends
            return orig_entered(self, addends, no_own_guard)
        C._run_gradient_probe = probe
        C._as_entered_total = f
    else:
        raise ValueError(f"unknown NT385_MUT {mut!r}")
