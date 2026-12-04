"""The training step's bookkeeping as it was before NT-355 (base 526a4981), for ``tests/test_step_bookkeeping.py``
and ``runs/impl_logs/nt-355/count_ops.py``.

NT-355 (D-018) moved the per-step bookkeeping that NT-037 added to ``CustomTrainModel`` onto vectors:

- ``masks``: the non-finite mask counters are one vector Variable, and ``custom_loss`` adds the guard sites of one
  objective call in one update. The base had one scalar Variable per counter, updated at each guard site.
- ``contrib``: the ``contrib_*`` means are one Variable (the weighted sums and the weights, ``[2, 18]``). The base had
  one scalar mean each, two scalar Variables per mean.
- ``clip``: every global norm of the step comes from one ``L2Loss`` per gradient, the clip reuses the group norms
  (``use_norm``), and the gradient health is two vectors. The base called ``tf.linalg.global_norm`` three times, the
  clip computed each group norm again, and each gradient-health key had its own scalar Variable.

``BaseBookkeepingModel`` is ``CustomTrainModel`` with the base's bookkeeping put back, source by source
(``base_sources``). The code of each source is 526a4981's, copied verbatim apart from names; everything else (the
model, the loss, the step's other work) is the current code, so the two models differ only in the bookkeeping.
"""
from __future__ import annotations

import tensorflow as tf

from neural_trade.losses.functions import mask_term_names
from neural_trade.metrics.tf_direction import CONTRIB_KEYS
from neural_trade.training.custom_model import CustomTrainModel

#: The three sources of per-step bookkeeping NT-355 changed.
SOURCES = ("masks", "contrib", "clip")


class ScalarAccum:
    """526a4981's ``training.custom_model._Accum``: one scalar Variable (two for ``"mean"``) per accumulator."""

    def __init__(self, kind: str = "sum"):
        self.kind = kind
        self._value = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        self._count = tf.Variable(0.0, trainable=False, dtype=tf.float32) if kind == "mean" else None

    def update_state(self, x, weight=None):
        x = tf.cast(x, tf.float32)
        if self.kind == "max":
            self._value.assign(tf.maximum(self._value, x))
        elif self.kind == "mean":
            w = tf.cast(weight, tf.float32) if weight is not None else tf.constant(1.0, tf.float32)
            self._value.assign_add(x * w)
            self._count.assign_add(w)
        else:
            self._value.assign_add(x)

    def result(self):
        if self._count is not None:
            return self._value / tf.maximum(self._count, 1.0)
        return self._value

    def reset_state(self):
        self._value.assign(0.0)
        if self._count is not None:
            self._count.assign(0.0)

    def snapshot(self):
        return tf.identity(self._value), (tf.identity(self._count) if self._count is not None else None)

    def restore(self, snap):
        v, c = snap
        self._value.assign(v)
        if c is not None and self._count is not None:
            self._count.assign(c)


class BaseBookkeepingModel(CustomTrainModel):
    """``CustomTrainModel`` with 526a4981's bookkeeping for the sources in ``base_sources`` (all three by default)."""

    def __init__(self, *args, base_sources=SOURCES, **kwargs):
        super().__init__(*args, **kwargs)
        unknown = set(base_sources) - set(SOURCES)
        if unknown:
            raise ValueError(f"unknown bookkeeping sources {sorted(unknown)}; known: {SOURCES}")
        self._setattr_tracking = False
        self._base_sources = frozenset(base_sources)
        # A dict of scalar accumulators has no ``tally``/``batch``: losses.functions._finite_or_zero then updates the
        # counter at each guard site and custom_loss opens no batch, which is 526a4981's behaviour.
        if "masks" in self._base_sources:
            self._mask_counters = {t: ScalarAccum("sum") for t in mask_term_names(self.n_horizons)}
        if "contrib" in self._base_sources:
            self._contrib_means = {k: ScalarAccum("mean") for k in CONTRIB_KEYS}
        if "clip" in self._base_sources:
            self._grad_health = {
                'grad_norm_max_main': ScalarAccum("max"),
                'grad_norm_max_indicator': ScalarAccum("max"),
                'grad_clip_steps_main': ScalarAccum("sum"),
                'grad_clip_steps_indicator': ScalarAccum("sum"),
            }
        self._setattr_tracking = True

    def _accumulate_contrib(self, c, batch):
        if "contrib" not in self._base_sources:
            return super()._accumulate_contrib(c, batch)
        # 526a4981, _update_epoch_metrics
        for k, v in self._contrib_terms(c).items():
            self._contrib_means[k].update_state(tf.cast(v, tf.float32), weight=batch)

    def _bookkeeping_results(self):
        logs = {}
        # 526a4981, _epoch_results
        if "masks" in self._base_sources:
            logs.update({f'masked_{t}': m.result() for t, m in getattr(self, '_mask_counters', {}).items()})
        else:
            logs.update({f'masked_{t}': v for t, v in self._mask_counters.results().items()})
        if "contrib" in self._base_sources:
            logs.update({k: m.result() for k, m in getattr(self, '_contrib_means', {}).items()})
        else:
            logs.update(self._contrib_means.results())
        return logs

    def _guard_and_clip(self, grads, total_loss_val):
        if "clip" not in self._base_sources:
            return super()._guard_and_clip(grads, total_loss_val)
        # 526a4981, train_step, from the finite-gradient guard to the clip
        _present = [g for g in grads if g is not None]
        grad_global_norm = tf.linalg.global_norm(_present) if _present else tf.constant(0.0, dtype=tf.float32)
        step_finite = tf.math.is_finite(total_loss_val)
        if _present:
            step_finite = tf.logical_and(
                step_finite,
                tf.reduce_all(tf.stack([tf.reduce_all(tf.math.is_finite(g)) for g in _present])),
            )
        self.nonfinite_grad_steps.update_state(tf.cast(tf.logical_not(step_finite), tf.float32))
        grads = [None if g is None else tf.where(step_finite, g, tf.zeros_like(g)) for g in grads]

        nn_gvs, ind_gvs = [], []
        for g, v in zip(grads, self.trainable_variables):
            if g is None:
                continue
            (ind_gvs if id(v) in self._indicator_var_ids else nn_gvs).append((g, v))

        nn_pre_norm = tf.linalg.global_norm([g for g, v in nn_gvs]) if nn_gvs else tf.constant(0.0, dtype=tf.float32)
        ind_pre_norm = (tf.linalg.global_norm([g for g, v in ind_gvs]) if ind_gvs
                        else tf.constant(0.0, dtype=tf.float32))
        clip_norm_now = self.grad_clip_norm
        self._grad_health['grad_norm_max_main'].update_state(nn_pre_norm)
        self._grad_health['grad_norm_max_indicator'].update_state(ind_pre_norm)
        self._grad_health['grad_clip_steps_main'].update_state(
            tf.cast(tf.logical_and(clip_norm_now > 0.0, nn_pre_norm > clip_norm_now), tf.float32))
        self._grad_health['grad_clip_steps_indicator'].update_state(
            tf.cast(tf.logical_and(clip_norm_now > 0.0, ind_pre_norm > clip_norm_now), tf.float32))

        clip_norm = self.grad_clip_norm
        do_clip = clip_norm > 0.0
        if nn_gvs:
            nn_gs = [g for g, v in nn_gvs]
            nn_gs = tf.cond(do_clip, lambda gs=nn_gs: tf.clip_by_global_norm(gs, clip_norm)[0], lambda gs=nn_gs: gs)
            nn_gvs = list(zip(nn_gs, [v for g, v in nn_gvs]))
        if ind_gvs:
            ind_gs = [g for g, v in ind_gvs]
            ind_gs = tf.cond(do_clip, lambda gs=ind_gs: tf.clip_by_global_norm(gs, clip_norm)[0], lambda gs=ind_gs: gs)
            ind_gvs = list(zip(ind_gs, [v for g, v in ind_gvs]))
        return nn_gvs, ind_gvs, grad_global_norm
