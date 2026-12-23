"""CustomTrainModel: two-optimizer training loop over the multi-horizon objective (moved in B10).

* ``train_step``: objective -> gradients -> finite-gradient guard -> split into NN weights and
  indicator logits -> per-group global-norm clip -> two optimizers -> clip learned periods in
  logit space -> epoch-level metric accumulators.
* ``test_step``: the same objective and metrics, no update.
* Loss weights are live tf.Variables behind ``lambda_*`` properties (training.lambdas).
"""
from __future__ import annotations

import contextlib
import logging
import threading

import numpy as np
import tensorflow as tf
from tensorflow.keras import models
# The colocation tf.linalg.global_norm puts on each L2Loss (NT-355: train_step shares those L2Loss ops between norms).
from tensorflow.python.framework import ops as _tf_ops
# The loop tape.jacobian(experimental_use_pfor=False) runs (TF 2.10, D-001): the gradient probe's rows (NT-354).
from tensorflow.python.ops.parallel_for.control_flow_ops import for_loop as _for_loop

import neural_trade.losses.functions as _losses
import neural_trade.utils.math as mh
from neural_trade.core.config import Config
from neural_trade.core.horizons import horizon_keys, n_horizons, predictive_outputs_type, primary_key
from neural_trade.metrics.tf_direction import (CONTRIB_KEYS, DirectionAccumulator, PITAccumulator,
                                               TRAIN_ONLY_MEAN_KEYS, direction_counts,
                                               direction_labels_tf, direction_metrics_from_stats,
                                               direction_stats, step_mean_keys)
from neural_trade.registries.losses import Losses
from neural_trade.registries.metrics import Metrics
from neural_trade.registries.models import Models
from neural_trade.training.lambdas import install_lambda_properties
from neural_trade.training.optim import build_indicator_optimizer
from neural_trade.losses.unsigned import with_unsigned_term
from neural_trade.training.unsigned import batch_labels as _unsigned_labels_of
from neural_trade.training.unsigned import state_of as _unsigned_state_of

logger = logging.getLogger(__name__)

#: Per ``CONTRIB_KEYS`` key: True for an addend that enters ``total`` with no guard of its own (``custom_loss`` adds
#: ``0 * reg_loss`` and ``0.1 * inter_reg`` as they are; every other addend passes ``_finite_or_zero`` first). Read by
#: ``CustomTrainModel._as_entered_total`` (NT-385).
_CONTRIB_NO_OWN_GUARD = tuple(k in ('contrib_reg', 'contrib_inter_reg') for k in CONTRIB_KEYS)
#: The loss terms whose step-mean diagnostics come off ``LossComponents`` from before their term's guard, with the
#: weight that guard applies: ``custom_loss`` guards ``lambda * (the sum over the horizons)`` of each as a whole, not
#: each horizon. Read by ``CustomTrainModel._as_guarded`` (NT-387).
_GUARDED_AS_A_SUM = (('crps', 'lambda_crps'), ('soft_ece', 'lambda_soft_ece'))


def _sum_left(terms):
    """``((t0 + t1) + t2) + ...``: the left-to-right sum of the hand-written three-horizon code.

    The objective's own sum (``losses.functions._sum_in_order``), so under Grappler's arithmetic rewrite the order is
    pinned here too (NT-337) and the logged sums and ``contrib_*`` stay the objective's values bit for bit."""
    return _losses._sum_in_order(list(terms))


def _hsum(components, prefix, keys):
    """``components.<prefix>h0 + ... + components.<prefix>h{N-1}``, summed left to right (NT-042)."""
    return _sum_left([getattr(components, f"{prefix}{h}") for h in keys])


class _Accum:
    """A minimal sum/max/mean accumulator over plain ``tf.Variable`` s (NT-037, D-026).

    Deliberately NOT a ``tf.keras.metrics.Metric`` (a ``Metric`` is a ``tf.Module``): even behind
    ``_setattr_tracking = False`` (which only keeps an attribute out of the checkpoint/weights
    file), a ``Module``-derived object stored on ``CustomTrainModel`` still shows up in
    ``model.submodules`` - a separate, tracking-flag-independent walk. ``training/reset.py``'s
    ``reset_stateful_rngs`` derives each stochastic layer's reset seed from ITS POSITION in
    ``model.submodules`` ("different layers do not share one stream"); adding new submodules
    anywhere in that traversal shifts every later real layer's derived seed, silently changing
    screen mode's (``SEEDED_STOCHASTIC_LAYERS=True``) training numbers even though nothing about
    dropout/noise changed (caught by a QA repro of ``tests/test_screen.py::test_loss_term_shares_
    ...``: identical calibration inputs, different sampled medians once these were ``Metric``s).
    Reset manually by ``CustomTrainModel._reset_light_accumulators`` (see ``_EpochTrainLogs``),
    since these are invisible to Keras's own ``reset_metrics()``.
    """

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
        # The value, never the Variable itself: under run_functions_eagerly the Variable went into the epoch logs as it
        # is, and Keras's CSVLogger (one of the default CALLBACKS) iterates it: "Cannot iterate over a scalar tensor".
        return tf.convert_to_tensor(self._value)

    def reset_state(self):
        self._value.assign(0.0)
        if self._count is not None:
            self._count.assign(0.0)

    def snapshot(self):
        """A graph-safe copy of the current state, for a caller that wants to (maybe) undo an
        update - as ``_run_gradient_probe``'s mask-counter save/restore does (QA repair round 1 fix 5:
        the probe's own ``custom_loss`` call must not double-count a step train_step already
        counted); the mask counters themselves are ``_AccumSlot`` views since NT-355, with the same
        interface."""
        return tf.identity(self._value), (tf.identity(self._count) if self._count is not None else None)

    def restore(self, snap):
        v, c = snap
        self._value.assign(v)
        if c is not None and self._count is not None:
            self._count.assign(c)


class _AccumGroup:
    """A family of ``_Accum`` s of one kind behind one ``tf.Variable``: NT-355.

    NT-037 (D-026) gave each mask counter and each ``contrib_*`` mean its own scalar Variable (two for a mean), updated
    every step, in training and validation. On the GPU each update is its own small kernel, and training is bound by
    kernel launches (D-010). A group keeps the whole family in one Variable, ``[n]`` for ``"sum"`` and ``"max"``,
    ``[2, n]`` for ``"mean"`` (row 0 the weighted sums, row 1 the weights), takes the family's step as one update of it
    (``update_all``; the mask counters through ``batch`` and ``tally``), and reads it back in one read (``results``).

    The arithmetic per key is the scalar ``_Accum``'s: element ``i`` of a vector add, multiply, maximum or division is
    the IEEE operation ``_Accum`` did on key ``i``, so every logged value is the same bit for bit
    (``tests/test_step_bookkeeping.py``).

    It still reads like the dict of ``_Accum`` it replaces: ``group[key]`` is a view on that key's slot
    (``_AccumSlot``: ``update_state``, ``result``, ``reset_state``, ``snapshot``, ``restore``), and ``keys``,
    ``values``, ``items``, ``in`` and ``len`` work. So the readers of the old dicts keep working unchanged:
    ``experiments/lr_range.py``, the tests and the gradient probe's snapshot of the mask counters. Like ``_Accum`` it
    is not a ``tf.Module`` (``_Accum``'s docstring: ``model.submodules`` and the reset seeds).
    """

    def __init__(self, keys, kind: str = "sum"):
        if kind not in ("sum", "max", "mean"):
            raise ValueError(f"_AccumGroup kind must be sum, max or mean, got {kind!r}")
        self.kind = kind
        self._keys = tuple(keys)
        if len(set(self._keys)) != len(self._keys):
            raise ValueError(f"_AccumGroup keys must be unique, got {self._keys}")
        self._index = {k: i for i, k in enumerate(self._keys)}
        n = len(self._keys)
        shape = [2, n] if kind == "mean" else [n]
        self._state = tf.Variable(tf.zeros(shape, dtype=tf.float32), trainable=False, dtype=tf.float32)
        self._views = {k: _AccumSlot(self, i) for i, k in enumerate(self._keys)}
        # The open batch of ``tally`` calls: per thread, so a strategy that traces replicas in threads cannot mix them.
        self._local = threading.local()

    # ---- the dict-of-_Accum view ------------------------------------------------------------------------------
    def __getitem__(self, key):
        return self._views[key]

    def __contains__(self, key):
        return key in self._index

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)

    def keys(self):
        return self._keys

    def values(self):
        return [self._views[k] for k in self._keys]

    def items(self):
        return [(k, self._views[k]) for k in self._keys]

    # ---- whole-family operations ------------------------------------------------------------------------------
    def update_all(self, values, weight=None):
        """``self[key].update_state(values[i], weight)`` for every key ``i``, as one update of the family's Variable.

        ``values`` holds one scalar per key, in key order (a list of scalars or a vector). ``weight`` (``"mean"``
        only) is one scalar for every key, as ``_update_epoch_metrics`` passes the batch size to each
        ``contrib_*`` mean."""
        if not self._keys:
            return
        if isinstance(values, (list, tuple)):
            if len(values) != len(self._keys):
                raise ValueError(f"update_all: {len(values)} values for {len(self._keys)} keys")
            x = tf.stack([tf.cast(v, tf.float32) for v in values])
        else:
            x = tf.cast(values, tf.float32)
        if self.kind == "max":
            self._state.assign(tf.maximum(self._state, x))
        elif self.kind == "mean":
            w = tf.cast(weight, tf.float32) if weight is not None else tf.constant(1.0, tf.float32)
            self._state.assign_add(tf.stack([x * w, tf.fill([len(self._keys)], w)]))
        else:
            self._state.assign_add(x)

    def results(self):
        """``{key: self[key].result()}`` from one read of the family's Variable."""
        if not self._keys:
            return {}
        state = tf.convert_to_tensor(self._state)
        vals = state[0] / tf.maximum(state[1], 1.0) if self.kind == "mean" else state
        return dict(zip(self._keys, tf.unstack(vals)))

    def reset_state(self):
        """Zero every key (``_Accum.reset_state`` for the whole family)."""
        self._state.assign(tf.zeros_like(self._state))

    # ---- deferred counting: the mask counters of one objective call as one update ------------------------------
    @contextlib.contextmanager
    def batch(self):
        """Collect the ``tally`` calls made inside the block and add them as one vector update when it ends.

        ``CustomTrainModel.custom_loss`` wraps the objective in it, so the up to 46 guard sites of one call update
        one Variable once, not one Variable each (NT-355). Nested blocks join the outermost one. A tally made in
        another graph than the block's (inside a ``tf.cond`` branch or a loop body the objective built itself) is
        counted at once in that graph, as before: its tensor cannot leave it."""
        local = self._local
        if getattr(local, "pending", None) is not None:
            yield
            return
        local.pending = []
        local.graph = None if tf.executing_eagerly() else tf.compat.v1.get_default_graph()
        try:
            yield
            pending, local.pending = local.pending, None
            self._flush(pending)
        finally:
            local.pending = None
            local.graph = None

    def tally(self, key, ok):
        """Count one for ``key`` unless the boolean scalar ``ok`` holds: deferred to the open ``batch``, else at once
        (the old per-site update, ``_Accum.update_state(cast(not ok))``)."""
        local = self._local
        pending = getattr(local, "pending", None)
        if pending is not None and self._in_batch_context(local):
            pending.append((key, ok))
        else:
            self._views[key].update_state(tf.cast(tf.logical_not(ok), tf.float32))

    @staticmethod
    def _in_batch_context(local):
        if tf.executing_eagerly():
            return local.graph is None
        return local.graph is not None and tf.compat.v1.get_default_graph() is local.graph

    def _flush(self, pending):
        """Add the collected tallies: one stack of the flags, one ``not``, one cast and one ``assign_add`` for the
        whole family. A key tallied at several sites (``point_huber_raw`` per horizon, for example) gets the sum of
        its flags: whole numbers, so the order of the sum cannot change a bit."""
        if not pending:
            return
        fired = tf.unstack(tf.cast(tf.logical_not(tf.stack([ok for _, ok in pending])), tf.float32))
        per_slot = {}
        for (key, _), f in zip(pending, fired):
            i = self._index[key]
            per_slot[i] = f if i not in per_slot else per_slot[i] + f
        zero = tf.zeros([], dtype=tf.float32)
        self._state.assign_add(tf.stack([per_slot.get(i, zero) for i in range(len(self._keys))]))


class _AccumSlot:
    """One key of an ``_AccumGroup``, with the ``_Accum`` interface (NT-355). Per-key updates read and write that
    slot alone (a strided slice), for the callers that update or reset one key: the per-step path goes through the
    group."""

    def __init__(self, group: _AccumGroup, index: int):
        self._group = group
        self._i = index

    @property
    def kind(self):
        return self._group.kind

    def _value(self):
        """This key's sum or maximum (row 0 of a mean's state), as a slice that can be assigned."""
        g = self._group
        return g._state[0, self._i] if g.kind == "mean" else g._state[self._i]

    def _count(self):
        """This key's sum of weights (``"mean"`` only)."""
        return self._group._state[1, self._i]

    def update_state(self, x, weight=None):
        x = tf.cast(x, tf.float32)
        if self.kind == "max":
            self._value().assign(tf.maximum(self._value(), x))
        elif self.kind == "mean":
            w = tf.cast(weight, tf.float32) if weight is not None else tf.constant(1.0, tf.float32)
            self._value().assign(self._value() + x * w)
            self._count().assign(self._count() + w)
        else:
            self._value().assign(self._value() + x)

    def result(self):
        if self.kind == "mean":
            return self._value() / tf.maximum(self._count(), 1.0)
        return self._value()

    def reset_state(self):
        self._value().assign(0.0)
        if self.kind == "mean":
            self._count().assign(0.0)

    def snapshot(self):
        """A graph-safe copy of this slot (``_Accum.snapshot``)."""
        return tf.identity(self._value()), (tf.identity(self._count()) if self.kind == "mean" else None)

    def restore(self, snap):
        v, c = snap
        self._value().assign(v)
        if c is not None and self.kind == "mean":
            self._count().assign(c)


def _half_squared_norms(tensors):
    """``tf.linalg.global_norm``'s per-tensor terms: ``l2_loss`` of each tensor (an ``IndexedSlices`` by its values),
    colocated with it, as ``clip_ops.global_norm`` builds them. Several norms over subsets of one gradient list then
    share one ``L2Loss`` per gradient (NT-355)."""
    out = []
    for t in tensors:
        v = tf.convert_to_tensor(t.values if isinstance(t, tf.IndexedSlices) else t)
        with _tf_ops.colocate_with(v):
            out.append(tf.nn.l2_loss(v))
    return out


def _global_norm_of(half_squares):
    """``tf.linalg.global_norm`` from its precomputed per-tensor terms: the same reduction (a sum over their stack,
    times 2, square root), so the same bits as calling it on the tensors."""
    half_squared_norm = tf.reduce_sum(tf.stack(half_squares))
    return tf.sqrt(half_squared_norm * tf.constant(2.0, dtype=half_squared_norm.dtype))


class _EpochTrainLogs(tf.keras.callbacks.Callback):
    """Adds the full training-set metrics to the epoch logs, computed ONCE per epoch.

    ``train_step`` returns only the running loss: recomputing ~150 epoch aggregates (direction
    statistics per horizon, PIT, the running means) after every batch cost ~45 ms of a ~180 ms
    step. The aggregates are read right after the last training batch - before Keras's validation
    pass resets the accumulators - and merged into the epoch logs ahead of every other callback
    (CustomTrainModel.fit puts this callback first), so loggers and stoppers see the same keys.

    Also resets the model's ``_Accum``-based health/probe counters (NT-037): once at epoch begin
    (mirrors Keras's own ``reset_metrics()`` at the start of an epoch) and again right after the
    train-epoch aggregates are stashed, just before Keras's validation pass starts (mirrors
    Keras's ``reset_metrics()`` at the start of ``evaluate()``) - these plain-Variable counters are
    invisible to that mechanism, so they need the same two reset points by hand.
    """

    def __init__(self, model):
        super().__init__()
        self._model_ref = model
        self._stash = None
        self._supports_tf_logs = True  # never forces a per-batch numpy conversion

    def on_epoch_begin(self, epoch, logs=None):
        self._stash = None
        self._model_ref._reset_light_accumulators()

    def on_train_batch_end(self, batch, logs=None):
        steps = (self.params or {}).get("steps")
        if steps is None or batch + 1 >= steps:  # the last batch (every batch if the length is unknown)
            self._stash = self._model_ref.train_epoch_logs()
            self._model_ref._reset_light_accumulators()

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None and self._stash:
            for k, v in self._stash.items():
                if k not in ("loss",):
                    logs[k] = v


class CustomTrainModel(models.Model):
    def __init__(self, base_model, pred_scale, pred_mean,
                 lambda_point=1.0, lambda_local_trend=1.0, lambda_global_trend=0.2,
                 lambda_extended_trend=0.16, lambda_dir=1.0, config=None,
                 objective=None, indicator_optimizer=None, **kwargs):
        super().__init__(**kwargs)
        config = config or Config()
        self.base_model = base_model
        self.epsilon = 1e-8
        # Per-term loss weights live in non-trainable tf.Variables behind properties (see
        # _make_lambda_property after this class). Reads in losses.py (`model.lambda_x`) and
        # writes in the calibration pass (`model.lambda_x = v`) are unchanged, but a write is
        # now an in-place .assign() that takes effect on the next step without retracing.
        # Created with attribute tracking off so Keras does not add them to the weights file.
        self._setattr_tracking = False
        self._lambda_vars = {}
        self._setattr_tracking = True

        # pred_scale/pred_mean as live tf.Variables (NT-092), not a cast constant: screen phase 2
        # reuses one persistent model across trials that may read a different data slice (DATA_END is
        # not part of the structural key), so the target-scaling constants must be resettable
        # per-trial via .assign() without retracing. `_setattr_tracking = False` keeps them out of
        # Keras's tracked weights (get_weights/set_weights unchanged; the golden run, checkpoints and
        # the serving bundle never see these two extra scalars), matching `_grad_clip_norm_var` above.
        self._setattr_tracking = False
        self.pred_scale = tf.Variable(float(pred_scale), trainable=False, dtype=tf.float32, name='pred_scale')
        self.pred_mean = tf.Variable(float(pred_mean), trainable=False, dtype=tf.float32, name='pred_mean')
        self._setattr_tracking = True

        # Basic numeric guard
        if tf.keras.backend.get_value(self.pred_scale) < 1e-6:
            raise ValueError("pred_scale is too small, which may cause numerical instability.")

        self.lambda_point = float(lambda_point)
        self.lambda_local_trend = float(lambda_local_trend)
        self.lambda_global_trend = float(lambda_global_trend)
        self.lambda_extended_trend = float(lambda_extended_trend)
        self.lambda_dir = float(lambda_dir)  # New
        self.lambda_vol = config.LAMBDA_VOL
        self.lambda_short = config.LAMBDA_SHORT
        self.lambda_long = config.LAMBDA_LONG
        self.lambda_var = config.LAMBDA_VAR
        self.lambda_trend_outer = float(getattr(config, 'LAMBDA_TREND_OUTER', 0.5))
        self.lambda_dir_outer = float(getattr(config, 'LAMBDA_DIR_OUTER', 0.5))
        self.lambda_dir_align_outer = float(getattr(config, 'LAMBDA_DIR_ALIGN_OUTER', 0.0))
        self.lambda_coherence_outer = float(getattr(config, 'LAMBDA_COHERENCE', 1.0))
        self.lambda_nll_outer = float(getattr(config, 'LAMBDA_NLL_OUTER', 1.0))
        self.lambda_crps = float(getattr(config, 'LAMBDA_CRPS', 0.0))
        self.lambda_soft_ece = float(getattr(config, 'LAMBDA_SOFT_ECE', 0.0))
        # === T_⊥ / QBOX lambdas (default 0.0 → backward compatible; enable explicitly) ===
        self.lambda_t_perp       = float(getattr(config, 'LAMBDA_T_PERP',       0.0))
        self.lambda_casimir      = float(getattr(config, 'LAMBDA_CASIMIR',      0.0))
        self.lambda_hd           = float(getattr(config, 'LAMBDA_HD',           0.0))
        self.lambda_ife          = float(getattr(config, 'LAMBDA_IFE',          0.0))
        self.lambda_vac_overflow = float(getattr(config, 'LAMBDA_VAC_OVERFLOW', 0.0))
        self.lambda_pnl = float(getattr(config, 'LAMBDA_PNL', 0.0))
        self.config = config or Config()
        # GRAD_CLIP_NORM as a live tf.Variable (NT-092): train_step used to read
        # `getattr(self.config, 'GRAD_CLIP_NORM', 0.0)`, a plain Python float baked into the traced
        # graph as a constant, so changing it meant rebuilding and retracing the model. Screen phase
        # 2 reuses one traced graph across trials that only differ in continuous values; the clip
        # norm's *magnitude* is now read from this Variable at run time (`self.grad_clip_norm`), and
        # whether clipping runs at all (norm > 0) is a graph-safe `tf.cond` on that Variable's value,
        # not a Python `if`, so 0 <-> nonzero no longer needs its own structural group either.
        self._setattr_tracking = False
        self._grad_clip_norm_var = tf.Variable(float(getattr(config, 'GRAD_CLIP_NORM', 0.0) or 0.0),
                                               trainable=False, dtype=tf.float32, name='grad_clip_norm')
        self._setattr_tracking = True
        # NOTE: Config.STRICT_LOSS_MASKS is NOT a live tf.Variable like grad_clip_norm above.
        # losses.functions._finite_or_zero reads it as a plain Python bool off self.config (a
        # trace-time branch): QA repair round 1 found that wrapping every one of that module's ~46
        # guard sites in a tf.cond - even on a constant-False predicate - measurably changed a real
        # training run's trajectory once merged with NT-047's larger default model (see
        # _finite_or_zero's docstring). Toggling it after this model is already traced needs a
        # fresh model, same as any other purely-structural Config switch.

        # Dedicated optimizer for indicator logit vars (LR = main LR * INDICATOR_LR_MULT).
        # Adam normalizes gradient magnitudes, so scaling grads is insufficient — a higher LR
        # is the only way to give indicator params a genuinely larger step size.
        # Built through the Optimizers registry (Config.INDICATOR_OPTIMIZER_NAME) unless the caller
        # passes one (Trainer builds both optimizers together: training.optim.build_optimizers).
        self.indicator_optimizer = indicator_optimizer or build_indicator_optimizer(self.config)
        # The training objective, resolved ONCE from the Losses registry (Config.LOSS_NAME).
        self._setattr_tracking = False
        self.objective = objective or Losses.get_objective(getattr(self.config, 'LOSS_NAME', None))
        self._setattr_tracking = True

        # Single source-of-truth for Huber delta (in *scaled* units)
        self.huber_delta = float(self.config.HUBER_DELTA)

        # Numerical epsilon used in denominators
        self.eps = tf.constant(1e-8, dtype=tf.float32)
        # Counts training steps whose update was zeroed by the finite-gradient guard (reset each epoch by Keras).
        self.nonfinite_grad_steps = tf.keras.metrics.Sum(name='nonfinite_grad_steps')
        # The horizon count and keys (NT-042, D-022): N = len(Config.HORIZON_STEPS), h0 .. h{N-1}.
        # At the reference N = 3 every per-horizon structure below is exactly the three-horizon one.
        self.n_horizons = n_horizons(self.config)
        self.horizon_keys = horizon_keys(self.n_horizons)
        # Epoch accumulators behind every logged step metric (see neural_trade.metrics.tf_direction.step_mean_keys).
        # Created with attribute tracking off; the `metrics` property below hands them to
        # Keras so they are reset at every epoch and before every evaluation.
        self._setattr_tracking = False
        # NT-320 (Config.UNSIGNED_TARGETS): the unsigned head's state (training/unsigned.py), None without the head.
        # With it the loss gains a term (losses/unsigned.py) and the logs its means (unsigned_loss, unsigned_h*), its
        # mask counters (masked_unsigned_*), its contrib_unsigned and its probe term; without it nothing below changes.
        self._unsigned = _unsigned_state_of(self)
        if self._unsigned is not None:
            self.lambda_unsigned = float(getattr(self.config, 'LAMBDA_UNSIGNED', 1.0))
        self._step_means = {k: tf.keras.metrics.Mean(name=k) for k in step_mean_keys(self.n_horizons)}
        if self._unsigned is not None:
            self._step_means.update({k: tf.keras.metrics.Mean(name=k) for k in self._unsigned.log_keys})
        # Step metrics resolved ONCE from the Metrics registry (TF tier), never inside tf.function.
        self._step_metric_fns = Metrics.tf_functions(getattr(self.config, 'STEP_METRICS', None))
        self._dir_head_acc = DirectionAccumulator(name='dir_head_accumulator', n_horizons=self.n_horizons)
        self._dir_gauss_acc = DirectionAccumulator(name='dir_gauss_accumulator', n_horizons=self.n_horizons)
        self._pit_acc = PITAccumulator(var_floor=float(getattr(self.config, 'VAR_FLOOR', 1e-4)),
                                        var_cap=float(getattr(self.config, 'VAR_CAP', 1e3)),
                                        name='pit_accumulator', n_horizons=self.n_horizons)
        # Per-term non-finite mask counters (D-026, NT-036): one counter per name in
        # losses.functions.mask_term_names(N), counted by _finite_or_zero every time that term's mask
        # actually fires. Logged as masked_<term> / val_masked_<term> (see _epoch_results). One vector
        # Variable for all of them (NT-355, _AccumGroup): custom_loss collects the guard sites of one
        # objective call and adds them in one update. Not tf.keras.metrics.Sum: see _Accum's docstring
        # (model.submodules / seed drift).
        self._mask_counters = _AccumGroup(_losses.mask_term_names(self.n_horizons)
                                          + (self._unsigned.mask_names if self._unsigned is not None else ()), "sum")
        # Per-group gradient health (NT-037, D-026): train only (test_step never computes
        # gradients). grad_norm_max_* is the epoch maximum of the PRE-CLIP global norm of that
        # group; grad_clip_steps_* counts steps whose pre-clip norm exceeded GRAD_CLIP_NORM. Two
        # vectors over the two groups (NT-355), updated once per step; _grad_health keeps the
        # per-key view its readers use (train_epoch_logs, experiments/lr_range.py, the tests).
        self._grad_norm_max = _AccumGroup(('main', 'indicator'), "max")
        self._grad_clip_steps = _AccumGroup(('main', 'indicator'), "sum")
        self._grad_health = {
            'grad_norm_max_main': self._grad_norm_max['main'],
            'grad_norm_max_indicator': self._grad_norm_max['indicator'],
            'grad_clip_steps_main': self._grad_clip_steps['main'],
            'grad_clip_steps_indicator': self._grad_clip_steps['indicator'],
        }
        # Dead-zone counters (D-026, NT-037 acceptance 2): how many variance outputs this epoch sat
        # exactly at VAR_FLOOR, per horizon (a running sum, so `.result()` is the raw epoch total,
        # not an average).
        self._var_floor_counters = {f'var_at_floor_{h}': _Accum("sum") for h in self.horizon_keys}
        # Per-term contributions to `total` (NT-037, D-026/D-045, QA repair round 1 fix 3+4): a
        # mean per neural_trade.metrics.tf_direction.CONTRIB_KEYS, updated every single step (train
        # AND val, never gated by TRAIN_METRICS_EVERY) so their sum matches loss/val_loss over
        # exactly the same steps, within float precision. One Variable for all of them (NT-355,
        # _AccumGroup: [2, 18], the weighted sums and the weights), updated once per step. Not a
        # tf.keras.metrics.Mean (would shift model.submodules - see _Accum's docstring).
        # NT-320: with the unsigned head its weighted term is one more addend of total, contrib_unsigned (last).
        self._contrib_keys = CONTRIB_KEYS + (('contrib_unsigned',) if self._unsigned is not None else ())
        self._contrib_no_own_guard = _CONTRIB_NO_OWN_GUARD + ((False,) if self._unsigned is not None else ())
        self._contrib_means = _AccumGroup(self._contrib_keys, "mean")
        # Per-loss-term gradient probe (NT-037 acceptance 6; its CPU cost is measured in NT-340, about 1.7-2x a
        # probe-off run of the tiny cell, not D-026's unmeasured "about 10%"): off unless
        # Config.PROBE_GRADIENTS is set, in which case an extra persistent-tape backward pass every
        # PROBE_EVERY steps measures, per term and per variable GROUP (QA repair round 1 fix 5):
        # 'trunk' (shared body: everything but the per-horizon output heads and the indicator
        # logits), 'head' (the price/direction/variance Dense layers - price_h*/direction_h*/
        # variance_h* by name), and 'indicator' (the learned-indicator logit variables). Each
        # group gets: per term, its share of that group's gradient norm and its cosine with the
        # group's total gradient; and, once per group, the mean and the worst (most negative)
        # pairwise cosine between any two terms' gradients (the "conflict"). The value share
        # (a property of the loss, not of a variable group) is reported once, ungrouped.
        self._probe_terms = ('point', 'trend', 'dir', 'dir_align', 'nll', 'crps', 'soft_ece', 'vol',
                             'inter_reg', 't_perp', 'casimir', 'hd', 'ife', 'vac_overflow', 'vac',
                             'pnl', 'coherence') + (('unsigned',) if self._unsigned is not None else ())  # NT-320
        self._probe_groups = ('trunk', 'head', 'indicator')
        self._probe_means = {}
        for t in self._probe_terms:
            self._probe_means[f'probe_value_share_{t}'] = _Accum("mean")
            for g in self._probe_groups:
                self._probe_means[f'probe_grad_share_{t}_{g}'] = _Accum("mean")
                self._probe_means[f'probe_cos_{t}_{g}'] = _Accum("mean")
        for g in self._probe_groups:
            self._probe_means[f'probe_conflict_mean_{g}'] = _Accum("mean")
            self._probe_means[f'probe_conflict_min_{g}'] = _Accum("mean")
        self._setattr_tracking = True

        # Robust (non-string) collection of indicator vars for gradient routing
        # (to indicator_optimizer) and post-step period clipping.
        # Falls back gracefully if the layer is not present (e.g. during some tests).
        self._indicator_var_ids = set()
        self._indicator_layer = None
        try:
            if base_model is not None:
                for layer in base_model.layers:
                    if getattr(layer, 'name', '').startswith('learnable_indicators'):
                        ind_vars = getattr(layer, 'get_indicator_trainable_variables', lambda: [])()
                        self._indicator_var_ids = {id(v) for v in ind_vars}
                        self._indicator_layer = layer
                        break
        except Exception:
            # Without the indicator variables the second optimizer silently gets nothing.
            logger.exception("could not locate the learnable-indicator layer's variables")

        # NOTE: We no longer use tf.keras.losses.Huber in the primary point supervision path;
        # point loss delegates to the registered "point_huber" which implements log(cosh).
        # A separate piecewise Huber lives in CustomTrainModel.huber (unused for the main loss).
        # Config.USE_HUBER is legacy and not consulted by the active custom_loss.
    @property
    def grad_clip_norm(self):
        return self._grad_clip_norm_var

    @grad_clip_norm.setter
    def grad_clip_norm(self, value):
        self._grad_clip_norm_var.assign(float(value))

    @property
    def strict_loss_masks(self):
        """Plain bool (Config.STRICT_LOSS_MASKS): True turns off the per-loss-term non-finite
        masks (D-026, NT-036). NOT a live tf.Variable - see losses.functions._finite_or_zero's
        docstring for why: setting this on an already-traced model needs a fresh model to take
        effect, same as any other structural Config switch."""
        return bool(getattr(self.config, 'STRICT_LOSS_MASKS', False))

    @strict_loss_masks.setter
    def strict_loss_masks(self, value):
        self.config.STRICT_LOSS_MASKS = bool(value)

    def _logit_from_alpha(self, alpha): return mh.logit_from_alpha(alpha, self.epsilon)
    def _alpha_from_logit(self, logit): return mh.alpha_from_logit(logit)
    def _logit_from_period(self, period): return mh.logit_from_period(period, self.epsilon)
    def _period_from_logit(self, logit): return mh.period_from_logit(logit, self.epsilon)
    # -------------------------
    # Unified element-wise Huber
    # -------------------------
    def huber(self, x, delta=None):
        """Element-wise Huber (returns same-shape tensor). Works on scaled differences."""
        if delta is None:
            delta = tf.cast(self.huber_delta, tf.float32)
        else:
            delta = tf.cast(delta, tf.float32)

        x = tf.cast(x, tf.float32)
        abs_x = tf.abs(x)
        quadratic = 0.5 * tf.square(x)
        linear = delta * (abs_x - 0.5 * delta)
        return tf.where(abs_x <= delta, quadratic, linear)

    @property
    def metrics(self):
        """Metrics Keras resets at each epoch / evaluation: the built-in ones plus the epoch
        accumulators behind the step logs."""
        base = list(super().metrics)
        extra = list(getattr(self, '_step_means', {}).values())
        extra += [m for m in (getattr(self, '_dir_head_acc', None), getattr(self, '_dir_gauss_acc', None),
                              getattr(self, '_pit_acc', None)) if m is not None]
        # NOTE: the NT-037/D-026 health/probe counters (_mask_counters, _grad_health, _contrib_means,
        # _var_floor_counters, _probe_means) are deliberately NOT listed here: they are plain
        # _Accum objects or _AccumGroup vectors (NT-355), not tf.keras.metrics.Metric (see _Accum's
        # docstring), so Keras's own reset_metrics() would not know what to do with them anyway.
        # _EpochTrainLogs resets them by hand instead (on_epoch_begin and right after the train-epoch stash).
        seen = {id(m) for m in base}
        return base + [m for m in extra if id(m) not in seen]

    def _reset_light_accumulators(self):
        """Zero every NT-037/D-026 ``_Accum`` counter (mask/grad-health/var-floor/probe).

        Called by ``_EpochTrainLogs`` at epoch begin and again right after the train-epoch
        aggregates are stashed (mirrors the two points Keras's own ``reset_metrics()`` fires at:
        the start of an epoch, and the start of ``evaluate()``'s validation pass) - see
        ``_Accum``'s docstring for why these are not plain ``tf.keras.metrics.Metric`` instances
        that Keras could reset on its own. An ``_AccumGroup`` is reset as a whole (NT-355); a dict
        (``_grad_health``: views on the two gradient-health groups) key by key.
        """
        for d in (self._mask_counters, self._grad_health, self._var_floor_counters, self._probe_means,
                  self._contrib_means):
            if isinstance(d, _AccumGroup):
                d.reset_state()
            else:
                for acc in d.values():
                    acc.reset_state()

    def _epoch_logs(self, loss_components, y_true, y_pred_9, last_close, head_prefix, gauss_prefix, training,
                    grad_global_norm=None):
        """Update the epoch accumulators with this batch and return their running aggregates."""
        self._update_epoch_metrics(loss_components, y_true, y_pred_9, last_close, training, grad_global_norm)
        return self._epoch_results(head_prefix, gauss_prefix, training)

    def _direction_inputs(self, y_true, y_pred_9, last_close):
        """Labels, masks, head P(up) and Gaussian-readout P(up) per horizon, for the direction metrics.
        One labelling rule for every path (neural_trade.metrics.tf_direction)."""
        y_true = tf.cast(y_true, tf.float32)
        y_true_raw = y_true * self.pred_scale + self.pred_mean
        lc = tf.squeeze(last_close, axis=1)
        deadband_bps = tf.cast(getattr(self.config, 'DIR_DEADBAND_BPS', 0.0), tf.float32)
        deadband = deadband_bps / tf.constant(10000.0, dtype=tf.float32)
        n = len(y_pred_9) // 3
        labels = direction_labels_tf(y_true_raw, lc, deadband_bps, self.eps, n_horizons=n)
        masks, trues = tuple(labels[:n]), tuple(labels[n:])
        var_floor = tf.cast(getattr(self.config, 'VAR_FLOOR', 1e-4), tf.float32)
        var_cap = tf.cast(getattr(self.config, 'VAR_CAP', 1e3), tf.float32)
        heads, gauss = [], []
        for price, direction, var in (y_pred_9[3 * i:3 * i + 3] for i in range(n)):
            heads.append(tf.squeeze(direction, axis=1))
            # P(up | the move left the deadband): matches the masked labels.
            gauss.append(_losses.gaussian_up_prob_given_move(
                tf.squeeze(price, axis=1), tf.clip_by_value(tf.squeeze(var, axis=1), var_floor, var_cap), lc,
                deadband, self.pred_mean, self.pred_scale, self.eps))
        return y_true, trues, tuple(heads), tuple(gauss), masks

    def train_epoch_logs(self):
        """The training-set epoch aggregates as floats (called once per epoch by _EpochTrainLogs)."""
        if getattr(self, "_train_results_fn", None) is None:
            def _all():
                logs = dict(self._epoch_results("train_", "train_gauss_", True),
                           nonfinite_grad_steps=self.nonfinite_grad_steps.result())
                # Per-group gradient health (NT-037, D-026): train only.
                logs.update({k: m.result() for k, m in self._grad_health.items()})
                # Probe keys only exist when the flag is on (acceptance 6): with it off, no
                # probe_* key is written, not even a stale/never-updated 0.
                if bool(getattr(self.config, 'PROBE_GRADIENTS', False)) and self._probe_means:
                    logs.update({k: m.result() for k, m in self._probe_means.items()})
                return logs
            self._train_results_fn = tf.function(_all)
        return {k: float(v) for k, v in self._train_results_fn().items()}

    def fit(self, *args, callbacks=None, **kwargs):
        cbs = list(callbacks or [])
        if not any(isinstance(c, _EpochTrainLogs) for c in cbs):
            cbs.insert(0, _EpochTrainLogs(self))
        return super().fit(*args, callbacks=cbs, **kwargs)

    def _contrib_terms(self, c):
        """Every addend of the `total = (...)` formula in losses/functions.py, named contrib_*
        (NT-037, D-026/D-045), as it entered `total` (NT-385, ``_as_entered_total``): a term the
        objective's guard replaced on this step is its fallback 0 here, not its non-finite value.
        Reconstructed from the (mostly un-weighted) LossComponents fields and the live
        model.lambda_* weights; their sum equals `c.total` exactly (to float precision), by
        construction - see tests/test_custom_loss.py. Per-horizon sums run over the N horizons of
        ``c`` (NT-042)."""
        return dict(zip(self._contrib_keys, tf.unstack(self._contrib_vector(c))))

    def _contrib_vector(self, c):
        """``_contrib_terms`` as one vector in ``CONTRIB_KEYS`` order (and ``contrib_unsigned`` last with the unsigned
        head, NT-320): the form the per-step update takes (NT-385)."""
        addends = self._contrib_addends(c)
        return self._as_entered_total(tf.stack([tf.cast(addends[k], tf.float32) for k in self._contrib_keys]),
                                      self._contrib_no_own_guard)

    def _as_entered_total(self, addends, no_own_guard):
        """One step's addends of ``total`` (a vector), as they entered it (NT-385).

        The addends come off ``LossComponents``. Most fields there hold the values the objective summed, already
        guarded. Two terms do not: ``crps_h*`` and ``soft_ece_h*`` are the per-horizon values from before their term's
        guard (``custom_loss`` guards the weighted sum), and ``reg_loss`` and ``inter_reg`` have no guard of their own
        (``no_own_guard``: one bool per addend). Read as they are, one masked step made that epoch's ``contrib_*`` and
        ``probe_*`` means NaN (the ``crps_*`` and ``soft_ece_*`` step means get the same rule from ``_as_guarded``,
        NT-387). This applies the guards as ``custom_loss`` applied them:

        - a non-finite addend that has a guard of its own entered ``total`` as the guard's fallback, 0;
        - when the sum is still non-finite (a non-finite ``reg_loss`` or ``inter_reg``, or an overflow), ``total``'s own
          guard replaced the whole sum by 0, so every addend entered as 0.

        So on every step the returned addends sum to ``c.total``, as on a step without a mask, and over an epoch the
        ``contrib_*`` means sum to ``loss``. That is exact except at float32's overflow edge: the sum here runs in another
        order than ``custom_loss``'s, and a per-horizon point value that overflows after its weight is masked per
        horizon in ``LossComponents`` but as the whole term in ``total``. One more case is not modelled: under the
        ``pnl_utility`` objective, a masked ``custom_loss`` total leaves the P&L term alone in ``total``, while this
        zeroes it too (it takes a non-finite regulariser, so non-finite weights). On a step without a masked term this
        is the identity, bit for bit.

        Strict mode (``Config.STRICT_LOSS_MASKS``) masks nothing: the addends entered ``total`` as they are, a
        non-finite one included, so they are returned unchanged (the step's ``loss`` is non-finite too)."""
        if self.strict_loss_masks:
            return addends
        zeros = tf.zeros_like(addends)
        entered = tf.where(tf.logical_or(tf.math.is_finite(addends), tf.constant(no_own_guard)), addends, zeros)
        return tf.where(tf.math.is_finite(tf.reduce_sum(entered)), entered, zeros)

    def _as_guarded(self, scalars):
        """One step's ``crps_*`` and ``soft_ece_*`` step-mean values as the objective used them (NT-387).

        ``custom_loss`` guards each of these two terms as a whole: it tests ``lambda * (the sum over the horizons)``,
        and where that is not finite the term enters ``total`` as 0 and ``masked_crps_loss`` (``masked_soft_ece_loss``)
        counts the step. ``LossComponents`` carries the per-horizon values from before that guard, so read as they
        are, one masked step made the epoch's ``<term>_loss`` and ``<term>_h*`` means NaN. This applies the guard's own
        test to the same value (the same weight times the same left-to-right sum: ``_hsum`` is the objective's sum).
        Where the guard fired, ``<term>_loss`` and every ``<term>_h*`` are 0, the term as it entered ``total``;
        elsewhere they pass bit for bit, in the same key order (``scalars`` maps each key to a scalar).

        It is NT-385's rule for ``contrib_*`` (``_as_entered_total``) applied to these means, so ``lambda *
        <term>_loss`` stays ``contrib_<term>`` over the same steps. A mean is therefore not the mean over the unmasked
        steps: a term masked on every logged step but one shows at a fraction of its size, never at full size, and the
        counter ``masked_<term>`` reports each masked step, whatever ``TRAIN_METRICS_EVERY`` is.

        ``point_h*``, ``dir_loss_h*`` and ``nll_h*`` need nothing: the objective guards them per horizon before
        ``LossComponents``. A step where only ``total``'s own guard fired (a non-finite regulariser) leaves the terms'
        values as they are, as it leaves those. Strict mode (``Config.STRICT_LOSS_MASKS``) masks nothing, so
        ``scalars`` is returned unchanged and a non-finite value reaches the means, as it reaches ``loss``."""
        if self.strict_loss_masks:
            return scalars
        out = dict(scalars)
        zero = tf.constant(0.0, dtype=tf.float32)
        for name, weight in _GUARDED_AS_A_SUM:
            used = tf.math.is_finite(getattr(self, weight) * scalars[f'{name}_loss'])
            for key in [f'{name}_loss'] + [f'{name}_{h}' for h in self.horizon_keys]:
                out[key] = tf.where(used, scalars[key], zero)
        return out

    def _contrib_addends(self, c):
        """The ``contrib_*`` addends as ``LossComponents`` gives them, before ``_as_entered_total``."""
        hk = self.horizon_keys
        contrib_point = _hsum(c, 'point_', hk)
        addends = {
            'contrib_point': contrib_point,
            'contrib_trend': self.lambda_trend_outer * _hsum(c, 'extended_', hk),
            'contrib_dir': self.lambda_dir_outer * self.lambda_dir * _hsum(c, 'dir_', hk),
            'contrib_dir_align': self.lambda_dir_align_outer * c.dir_align_val,
            'contrib_reg': tf.constant(0.0, dtype=tf.float32) * c.reg_loss,
            'contrib_inter_reg': 0.1 * c.inter_reg,
            'contrib_vol': 0.1 * c.vol_loss,
            'contrib_coherence': self.lambda_coherence_outer * c.coherence_penalty_val,
            'contrib_nll': self.lambda_nll_outer * self.lambda_var * _hsum(c, 'nll_', hk),
            'contrib_crps': self.lambda_crps * _hsum(c, 'crps_', hk),
            'contrib_soft_ece': self.lambda_soft_ece * _hsum(c, 'soft_ece_', hk),
            'contrib_t_perp': c.t_perp_total,
            'contrib_casimir': c.casimir_val,
            'contrib_vac': c.vac_val,
            'contrib_hd': c.hd_val,
            'contrib_ife': c.ife_val,
            'contrib_vac_overflow': c.vac_overflow_val,
            'contrib_pnl': c.pnl_val,
        }
        if self._unsigned is not None:   # NT-320: the weighted term, guarded, as it entered total
            addends['contrib_unsigned'] = c.unsigned_val
        return addends

    def _update_epoch_metrics(self, loss_components, y_true, y_pred_9, last_close, training, grad_global_norm=None):
        """Accumulate this batch. The loss and the contrib_* decomposition are always exact
        (every step, train and val); the other diagnostics are updated every
        Config.TRAIN_METRICS_EVERY steps (and on the first step of every epoch)."""
        c = loss_components
        batch = tf.cast(tf.shape(y_true)[0], tf.float32)
        self._step_means['loss'].update_state(tf.cast(c.total, tf.float32), sample_weight=batch)
        self._accumulate_contrib(c, batch)
        every = int(getattr(self.config, 'TRAIN_METRICS_EVERY', 1) or 1) if training else 1
        if every <= 1:
            self._update_diagnostics(c, batch, y_true, y_pred_9, last_close, training, grad_global_norm)
            return
        probe = self._step_means[f'point_{primary_key(self.horizon_keys)}']  # point_h1 at N = 3
        with tf.device("/CPU:0"):  # int64 FloorMod's GPU kernel is JIT-compiled by TF's kernel generator (needs ptxas)
            due = tf.logical_or(tf.equal(tf.math.floormod(self.optimizer.iterations - 1, every), 0),
                                tf.equal(probe.count, 0.0))  # first step after a reset always counts

        def _update():
            self._update_diagnostics(c, batch, y_true, y_pred_9, last_close, training, grad_global_norm)
            return tf.constant(True)

        tf.cond(due, _update, lambda: tf.constant(False))

    def _accumulate_contrib(self, c, batch):
        """Add this step's ``contrib_*`` terms to their means, weighted by the batch size: one vector update for the
        18 keys (NT-355), the arithmetic of 18 ``_Accum('mean').update_state`` calls. The terms are the addends as
        they entered ``total`` (NT-385), so a masked step adds 0 for the masked term and the epoch's means stay finite
        and sum to ``loss``."""
        self._contrib_means.update_all(self._contrib_vector(c), weight=batch)

    def _update_diagnostics(self, c, batch, y_true, y_pred_9, last_close, training, grad_global_norm=None):
        """Add one step to the step-mean diagnostics and to the direction, PIT and dead-zone accumulators: every
        validation step, and every ``Config.TRAIN_METRICS_EVERY`` training steps (``_update_epoch_metrics``).

        A loss term's step mean is the batch-weighted mean, over the steps it is logged on, of the term's value as the
        objective used it, after the term's own non-finite guard (NT-387). ``point_h*``, ``dir_loss_h*`` and ``nll_h*``
        come guarded per horizon in ``LossComponents``. ``crps_*`` and ``soft_ece_*``, whose guard covers the weighted
        sum over the horizons, are 0 on a step where it fired (``_as_guarded``). So a masked step leaves these means
        finite, and its counter ``masked_<term>`` reports it."""
        y_true, true_dirs, head_probs, gauss_probs, masks = self._direction_inputs(y_true, y_pred_9, last_close)
        hk = self.horizon_keys
        # Same keys and the same arithmetic as the hand-written three-horizon dict (NT-042): the
        # sums are left-to-right over h0 .. h{N-1}, and the insertion order of the dict (which
        # sets the update order of the step means below) is the reference one at N = 3.
        scalars = {'loss': c.total, 'point_loss': _hsum(c, 'point_', hk)}
        scalars.update({f'point_{h}': getattr(c, f'point_{h}') for h in hk})
        scalars.update({f'trend_{h}': getattr(c, f'local_{h}') + getattr(c, f'global_{h}') + getattr(c, f'extended_{h}')
                        for h in hk})
        for h in hk:
            scalars.update({f'local_{h}': getattr(c, f'local_{h}'), f'global_{h}': getattr(c, f'global_{h}'),
                            f'extended_{h}': getattr(c, f'extended_{h}')})
        scalars['dir_loss'] = _hsum(c, 'dir_', hk)
        scalars.update({f'dir_loss_{h}': getattr(c, f'dir_{h}') for h in hk})
        for name in ('nll', 'crps', 'soft_ece'):
            scalars[f'{name}_loss'] = _hsum(c, f'{name}_', hk)
            scalars.update({f'{name}_{h}': getattr(c, f'{name}_{h}') for h in hk})
        scalars = self._as_guarded(scalars)  # NT-387: crps_* and soft_ece_* after their term's guard, as nll_* is
        scalars.update({
            'reg_loss': c.reg_loss, 'inter_reg': c.inter_reg, 'vol_loss': c.vol_loss,
            't_perp_loss': c.t_perp_total, 'casimir_loss': c.casimir_val, 'vac_loss': c.vac_val,
            'hd_loss': c.hd_val, 'ife_loss': c.ife_val, 'vac_overflow_loss': c.vac_overflow_val,
            'pnl_val': c.pnl_val,
        })
        if self._unsigned is not None:   # NT-320: the head's per-horizon BCEs (unweighted, guarded) and their sum
            u_h = [getattr(c, f'unsigned_{h}') for h in hk]
            scalars['unsigned_loss'] = _sum_left(u_h)
            scalars.update({f'unsigned_{h}': u for h, u in zip(hk, u_h)})
        scalars['trend_loss'] = _sum_left([scalars[f'trend_{h}'] for h in hk])
        if training and grad_global_norm is not None:
            scalars['grad_global_norm'] = grad_global_norm
        # contrib_* (NT-037, D-026/D-045) is accumulated unconditionally in _update_epoch_metrics
        # (every step, not gated by TRAIN_METRICS_EVERY) via self._contrib_means - see
        # _contrib_terms. Not computed here: this method only runs on "due" steps.

        # Dead-zone counters (D-026, NT-037 acceptance 2): variance outputs sitting exactly at
        # VAR_FLOOR, per horizon, mirroring the `tf.maximum(var, var_floor)` floor custom_loss
        # applies internally (var_h*_c is not itself exposed on LossComponents).
        var_floor = tf.cast(getattr(self.config, 'VAR_FLOOR', 1e-4), tf.float32)
        tol = var_floor * 1e-6 + 1e-12
        for i, var_head in enumerate(y_pred_9[2::3]):
            v = tf.maximum(tf.where(tf.math.is_finite(var_head), var_head, tf.ones_like(var_head)), var_floor)
            at_floor = tf.reduce_sum(tf.cast(tf.abs(v - var_floor) <= tol, tf.float32))
            self._var_floor_counters[f'var_at_floor_h{i}'].update_state(at_floor)

        scalars.pop('loss')  # updated every step by _update_epoch_metrics
        for k, v in scalars.items():
            self._step_means[k].update_state(tf.cast(v, tf.float32), sample_weight=batch)
        self._dir_head_acc.update_state(true_dirs, head_probs, masks)
        self._dir_gauss_acc.update_state(true_dirs, gauss_probs, masks)
        n = len(y_pred_9) // 3
        self._pit_acc.update_state([y_true[:, i] for i in range(n)], list(y_pred_9[0::3]), list(y_pred_9[2::3]))

    def _epoch_results(self, head_prefix, gauss_prefix, training):
        """The running aggregates of every epoch accumulator, as a logs dict."""
        logs = {k: m.result() for k, m in self._step_means.items()
                if training or k not in TRAIN_ONLY_MEAN_KEYS}
        logs.update(self._pit_acc.logs())
        logs.update(self._dir_head_acc.logs(head_prefix, self._step_metric_fns))
        logs.update(self._dir_gauss_acc.logs(gauss_prefix, self._step_metric_fns))
        # Dead-zone counters (D-026, NT-037 acceptance 2): dir_n_h{0,1,2} is DirectionStats.mask_sum
        # per horizon (the deadband-surviving sample count Keras logs as val_dir_n_h* during
        # evaluation, via its own automatic "val_" prefix - see test_step's comment on prefixing).
        for i, h in enumerate(self.horizon_keys):
            logs[f'dir_n_{h}'] = self._dir_head_acc.counts[i][6]
        logs.update({k: m.result() for k, m in getattr(self, '_var_floor_counters', {}).items()})
        logs.update(self._bookkeeping_results())
        return logs

    def _bookkeeping_results(self):
        """The per-term non-finite mask counters (D-026, NT-036: ``masked_<term>``, Keras adds ``val_`` in evaluation)
        and the ``contrib_*`` means (NT-037, D-026/D-045: updated every step in ``_update_epoch_metrics``), each
        family from one read of its vector (NT-355)."""
        logs = {f'masked_{t}': v for t, v in self._mask_counters.results().items()}
        logs.update(self._contrib_means.results())
        return logs


    # Small utility: reduce-mean with safe casting
    def _reduce_mean(self, x):
        return tf.reduce_mean(tf.cast(x, tf.float32))

    @staticmethod
    def _normal_cdf(z):
        """Standard Normal CDF using erf; z can be any float tensor."""
        z = tf.cast(z, tf.float32)
        return 0.5 * (1.0 + tf.math.erf(z / tf.constant(np.sqrt(2.0), dtype=tf.float32)))

    # -------------------------
    # Utility / transforms (moved outside class to avoid tracing issues)
    # -------------------------
    def _pit_ks(self, y, mu, var):
        """Kolmogorov-Smirnov distance between the PIT values Phi((y - mu) / sigma) and U[0, 1].

        Computed in-graph. The previous implementation called .numpy() on symbolic tensors
        inside the traced train step, was swallowed by a bare except, and logged NaN in
        every epoch; test_step did not compute it at all.
        """
        y = tf.cast(tf.reshape(y, [-1]), tf.float32)
        mu = tf.cast(tf.reshape(mu, [-1]), tf.float32)
        var = tf.cast(tf.reshape(var, [-1]), tf.float32)
        var = tf.clip_by_value(var, float(getattr(self.config, 'VAR_FLOOR', 1e-4)),
                               float(getattr(self.config, 'VAR_CAP', 1e3)))
        u = tf.sort(self._normal_cdf((y - mu) / (tf.sqrt(var) + self.eps)))
        n = tf.cast(tf.shape(u)[0], tf.float32)
        i = tf.range(1.0, n + 1.0, dtype=tf.float32)
        d_plus = tf.reduce_max(i / n - u)
        d_minus = tf.reduce_max(u - (i - 1.0) / n)
        return tf.maximum(d_plus, d_minus)

    @staticmethod
    def _to_scaled_static(raw, pred_mean, pred_scale, eps=1e-8):
        """Convert raw prices to scaled units (same domain as dataset scaling)."""
        raw = tf.cast(raw, tf.float32)
        return (raw - pred_mean) / (pred_scale + eps)

    def _to_scaled(self, raw):
        """Instance helper that uses the stored scaling parameters."""
        return self._to_scaled_static(raw, self.pred_mean, self.pred_scale, self.eps)

    def call(self, inputs, training=None):
        return self.base_model(inputs, training=training)

    # -------------------------
    # Focal Loss for imbalanced binary classification
    # -------------------------
    def focal_loss(self, true_labels, logits, alpha=None, gamma=None, reduce=True):
        """Delegate to centralized implementation in `losses.py`."""
        return _losses.focal_loss(self, true_labels, logits, alpha=alpha, gamma=gamma, reduce=reduce)

    # -------------------------
    # Dice Loss for F1-like optimization (differentiable)
    # -------------------------
    def dice_loss(self, true_labels, logits, smooth=1.0, reduce=True):
        """Delegate to centralized implementation in `losses.py`."""
        return _losses.dice_loss(self, true_labels, logits, smooth=smooth, reduce=reduce)

    # -------------------------
    # Combined Focal + Dice Loss for balanced optimization
    # -------------------------
    def combined_direction_loss(self, true_labels, logits, alpha=None, gamma=None,
                                 focal_weight=0.5, dice_weight=0.5, reduce=True):
        """Delegate to centralized implementation in `losses.py`."""
        return _losses.combined_direction_loss(self, true_labels, logits, alpha=alpha, gamma=gamma,
                                               focal_weight=focal_weight, dice_weight=dice_weight, reduce=reduce)

    # -------------------------
    # Dynamic Alpha Computation for Class Balancing
    # -------------------------
    def compute_dynamic_alpha(self, true_labels, min_alpha=0.3, max_alpha=0.7):
        """
        Compute dynamic focal alpha based on actual class distribution in batch.

        Alpha weights the DOWN class (label=0), so:
        - If batch has more UP (label=1), alpha should be higher (weight DOWN more)
        - If batch has more DOWN (label=0), alpha should be lower (weight UP more)

        Args:
            true_labels: Binary labels [B]
            min_alpha: Minimum alpha (clips to prevent instability)
            max_alpha: Maximum alpha (clips to prevent instability)

        Returns:
            Dynamic alpha value clipped to [min_alpha, max_alpha]
        """
        true_labels = tf.cast(true_labels, tf.float32)

        # Compute proportion of UP class (label=1)
        up_ratio = tf.reduce_mean(true_labels)

        # Alpha = up_ratio means: weight DOWN inversely to its frequency
        # If up_ratio=0.6 (60% UP), alpha=0.6 → DOWN gets 0.6 weight, UP gets 0.4
        # This balances the classes
        alpha = up_ratio

        # Clip for stability
        alpha = tf.clip_by_value(alpha, min_alpha, max_alpha)

        return alpha

    # -------------------------
    # Point loss (log-cosh)
    # -------------------------
    def point_huber(self, y_true_scaled, y_pred_scaled, last_close_scaled=None, delta=None):
        """Delegate to centralized implementation in `losses.py`."""
        return _losses.point_huber(self, y_true_scaled, y_pred_scaled, last_close_scaled=last_close_scaled, delta=delta)


    # -------------------------
    # Local trend loss
    # -------------------------
    def local_trend_loss(self, x_window, y_true_raw, y_pred_raw, last_close_raw):
        """Delegate to centralized implementation in `losses.py`."""
        return _losses.local_trend_loss(self, x_window, y_true_raw, y_pred_raw, last_close_raw)


    # -------------------------
    # Extended & global trends
    # -------------------------
    def extended_trend_loss(self, x_window, y_true_raw, y_pred_raw, extended_trends, last_close_raw):
        """Delegate to centralized implementation in `losses.py`."""
        return _losses.extended_trend_loss(self, x_window, y_true_raw, y_pred_raw, extended_trends, last_close_raw)

    # -------------------------
    # Combined custom loss (NEW: Per-horizon outputs with focal loss)
    # -------------------------
    def custom_loss(self, x_window, y_true, y_pred, last_close, extended_trends,
                    vacuum_overflow=None, unsigned=None):
        """The configured training objective (Losses registry, objective tier).

        With a multi-series input (Config.INPUT_SERIES, NT-047) the objective and every
        loss term keep their close-window contract: the close channel is extracted here,
        once, for every caller (train_step, test_step, the calibration pass).

        The non-finite guards the objective passes through (losses.functions._finite_or_zero) are
        counted into ``_mask_counters`` as one update at the end of the call, not one update per
        guard site (NT-355, ``_AccumGroup.batch``); the counts are the same.

        ``unsigned`` (NT-320, the unsigned head only): ``(labels, logits)``, the head's labels and logits split off
        the model's outputs by ``training.unsigned.UnsignedState.split``; the objective's components then gain the
        head's term (``losses.unsigned.with_unsigned_term``). None (the default, and always without the head): the
        objective alone."""
        series = list(getattr(self.config, "INPUT_SERIES", None) or ["close"])
        if len(series) > 1 and x_window.shape.rank == 3:
            x_window = x_window[:, :, series.index("close")]
        counters = getattr(self, "_mask_counters", None)
        with counters.batch() if isinstance(counters, _AccumGroup) else contextlib.nullcontext():
            components = self.objective(self, x_window, y_true, y_pred, last_close, extended_trends,
                                        vacuum_overflow=vacuum_overflow)
            if unsigned is not None:
                # NT-320: the unsigned head's term, added after the objective as pnl_utility adds its own
                # (losses/unsigned.py); its guards count in the same update
                components = with_unsigned_term(self, components, *unsigned)
            return components

    def train_step(self, data):
        x_window, y_true, last_close, extended_trends = data[:4]
        unsigned_labels = _unsigned_labels_of(data)   # NT-320: the batch's fifth element, None without the head
        with tf.GradientTape() as tape:
            y_pred_list = self(x_window, training=True)
            unsigned = None
            if self._unsigned is not None:   # NT-320: the head's logits leave the list by name, with their labels
                y_pred_list, unsigned = self._unsigned.split(y_pred_list, unsigned_labels)
            # Named view for the 3N + 1 outputs (robust to future aux heads / reordering).
            heads = predictive_outputs_type(self.n_horizons)(*y_pred_list)
            # The 3N heads custom_loss reads + the vacuum separately.
            y_pred_9 = y_pred_list[:3 * self.n_horizons]
            vac_overflow_pred = heads.vacuum_overflow
            loss_components = self.custom_loss(x_window, y_true, y_pred_9, last_close,
                                               extended_trends,
                                               vacuum_overflow=vac_overflow_pred, unsigned=unsigned)

        # loss_components is the N-horizon LossComponents NamedTuple (core.horizons).
        total_loss_val = loss_components.total

        grads = tape.gradient(total_loss_val, self.trainable_variables)
        nn_gvs, ind_gvs, grad_global_norm = self._guard_and_clip(grads, total_loss_val)

        # Apply gradients with separate optimizers
        self.optimizer.apply_gradients(nn_gvs)
        # NT-033: a frozen-period twin has no trainable indicator variable; apply_gradients([]) raises
        if ind_gvs:
            self.indicator_optimizer.apply_gradients(ind_gvs)

        # Clip learned indicator periods by delegating to the layer that owns them.
        # This encapsulates the period <-> logit conversion and removes duplicated
        # name-based string checks that used to live in train_step.
        min_p = self.config.MOMENTUM_CLIP_MIN
        max_p = self.config.momentum_clip_max
        if self._indicator_layer is not None:
            self._indicator_layer.clip_learned_periods(min_p, max_p)
        # Fallback for any legacy 'momentum_raw' style vars that might still be
        # attached directly to the base model (rare).
        for var in self.base_model.trainable_variables:
            if 'momentum_raw' in getattr(var, 'name', '').lower():
                p = tf.nn.softplus(var) + 1.0
                clipped = tf.clip_by_value(p, min_p, max_p)
                raw = tf.math.asinh((clipped - 1.0) / 2.0)
                var.assign(raw)

        # Metric inputs (direction labels, Gaussian readout) are computed INSIDE the update, so on
        # the steps where the training diagnostics are skipped they cost nothing.
        self._update_epoch_metrics(loss_components, y_true, y_pred_9, last_close,
                                   training=True, grad_global_norm=grad_global_norm)

        # Per-loss-term gradient probe (NT-037 acceptance 6; cost: see _run_gradient_probe): a Python-level
        # branch, so with PROBE_GRADIENTS off (the default) none of this is even traced into the
        # graph - zero cost, and no probe_* key is ever written. When on, the cadence (every
        # PROBE_EVERY steps) IS a runtime tf.cond, so it can change without retracing.
        if bool(getattr(self.config, 'PROBE_GRADIENTS', False)):
            probe_every = max(1, int(getattr(self.config, 'PROBE_EVERY', 50)))
            # The cadence's int64 FloorMod and Equal run on the CPU, like the TRAIN_METRICS_EVERY cadence in
            # _update_epoch_metrics: on this machine's GPU an int64 FloorMod fails with "JIT compilation failed"
            # (NT-354, NT-333's pilot). The pin covers the predicate only; the tf.cond and the probe stay where they were.
            with tf.device("/CPU:0"):
                do_probe = tf.equal(tf.math.floormod(self.optimizer.iterations, probe_every), 0)

            def _run_probe():
                self._run_gradient_probe(x_window, y_true, last_close, extended_trends,
                                         unsigned_labels=unsigned_labels)
                return tf.constant(0.0)

            tf.cond(do_probe, _run_probe, lambda: tf.constant(0.0))

        # Lean per-step logs: the full training aggregates are added once per epoch by
        # _EpochTrainLogs (see CustomTrainModel.fit), not recomputed after every batch.
        return {"loss": self._step_means['loss'].result(),
                "nonfinite_grad_steps": self.nonfinite_grad_steps.result()}

    def _guard_and_clip(self, grads, total_loss_val):
        """train_step's update path between the gradients and the optimizers: the finite-gradient guard, the split
        into the two optimizer groups, the per-group gradient health and the per-group clip.

        Returns ``(nn_gvs, ind_gvs, grad_global_norm)``: the clipped (gradient, variable) pairs of the main and the
        indicator optimizer, and the global norm of the raw gradients (the ``grad_global_norm`` diagnostic).

        NT-355 (D-018): every global norm of the step comes from ONE ``L2Loss`` per gradient. The base computed
        ``tf.linalg.global_norm`` three times over the same gradients (all of them, then each group, NT-037), and the
        clip computed each group's norm a fourth time. The sums, the order of their terms and the ops are
        ``global_norm``'s (``_half_squared_norms``, ``_global_norm_of``), so every norm has the same bits.
        """
        # ---- Finite-gradient guard --------------------------------------------
        # One non-finite gradient anywhere used to poison EVERY weight in a single
        # step: tf.clip_by_global_norm computed a NaN global norm and rescaled every
        # gradient in the group by it. Zero the whole update instead, and count it.
        _present = [g for g in grads if g is not None]
        half_sq = _half_squared_norms(_present)  # NT-355: shared by the three norms below
        grad_global_norm = _global_norm_of(half_sq) if _present else tf.constant(0.0, dtype=tf.float32)
        step_finite = tf.math.is_finite(total_loss_val)
        if _present:
            step_finite = tf.logical_and(
                step_finite,
                tf.reduce_all(tf.stack([tf.reduce_all(tf.math.is_finite(g)) for g in _present])),
            )
        self.nonfinite_grad_steps.update_state(tf.cast(tf.logical_not(step_finite), tf.float32))
        # tf.where, not `g * mask`: NaN * 0 is still NaN.
        guarded = [None if g is None else tf.where(step_finite, g, tf.zeros_like(g)) for g in grads]

        # Split gradients into NN weights vs. indicator logit vars using id() set
        # (populated in __init__ from the layer's get_indicator_trainable_variables).
        # This replaces fragile substring matching on variable names. Each gradient keeps
        # its half squared norm for its group's norm.
        nn_gvs, ind_gvs, nn_hsq, ind_hsq = [], [], [], []
        present_index = 0
        for raw, g, v in zip(grads, guarded, self.trainable_variables):
            if g is None:
                continue
            hsq = half_sq[present_index]
            present_index += 1
            if isinstance(raw, tf.IndexedSlices):
                # global_norm read the raw gradient's values; the group norm reads the dense guarded tensor.
                with _tf_ops.colocate_with(g):
                    hsq = tf.nn.l2_loss(g)
            if id(v) in self._indicator_var_ids:
                ind_gvs.append((g, v))
                ind_hsq.append(hsq)
            else:
                nn_gvs.append((g, v))
                nn_hsq.append(hsq)

        # Per-group gradient health (NT-037, D-026): the PRE-CLIP global norm of each optimizer
        # group, and whether that norm exceeded GRAD_CLIP_NORM (the clip below is about to fire).
        # The norm is that of the GUARDED gradients. On a finite step they are the raw gradients
        # bit for bit, so the raw gradients' half squares give the same bits; on a non-finite step
        # every guarded gradient is zero and so is the norm, which the tf.where gives (NT-355).
        zero = tf.constant(0.0, dtype=tf.float32)
        nn_pre_norm = (tf.where(step_finite, _global_norm_of(nn_hsq), zero) if nn_gvs
                       else tf.constant(0.0, dtype=tf.float32))
        ind_pre_norm = (tf.where(step_finite, _global_norm_of(ind_hsq), zero) if ind_gvs
                        else tf.constant(0.0, dtype=tf.float32))
        # `clip_norm` is read once from the live Variable (NT-092); whether clipping runs is a
        # tf.cond on its runtime value rather than a Python `if` on a baked-in float, so this whole
        # branch structure is the same graph regardless of GRAD_CLIP_NORM's value (including 0).
        clip_norm = tf.convert_to_tensor(self.grad_clip_norm)
        do_clip = clip_norm > 0.0
        pre_norms = tf.stack([nn_pre_norm, ind_pre_norm])  # in _grad_norm_max's key order: main, indicator
        self._grad_norm_max.update_all(pre_norms)
        self._grad_clip_steps.update_all(tf.cast(tf.logical_and(do_clip, pre_norms > clip_norm), tf.float32))

        # Clip NN grads by global norm only (indicator grads are small scalars; Adam handles scale)
        # Also clip indicator grads for stability (high INDICATOR_LR_MULT + STE can produce large updates
        # on the scalar logit vars, leading to extreme alphas/periods and NaN cascade in features/preds).
        # The clip takes the group's pre-clip norm (use_norm) instead of computing it again (NT-355).
        if nn_gvs:
            nn_gs = [g for g, v in nn_gvs]
            nn_gs = tf.cond(do_clip,
                            lambda gs=nn_gs, n=nn_pre_norm: tf.clip_by_global_norm(gs, clip_norm, use_norm=n)[0],
                            lambda gs=nn_gs: gs)
            nn_gvs = list(zip(nn_gs, [v for g, v in nn_gvs]))
        if ind_gvs:
            ind_gs = [g for g, v in ind_gvs]
            ind_gs = tf.cond(do_clip,
                             lambda gs=ind_gs, n=ind_pre_norm: tf.clip_by_global_norm(gs, clip_norm, use_norm=n)[0],
                             lambda gs=ind_gs: gs)
            ind_gvs = list(zip(ind_gs, [v for g, v in ind_gvs]))
        return nn_gvs, ind_gvs, grad_global_norm

    #: Substrings of a trainable variable's name that mark it as one of the per-horizon OUTPUT
    #: heads (price/direction/variance Dense layers, models/gru_attention.py's _direction_head
    #: included), as opposed to the shared trunk (indicators, GRU/attention body). Used only to
    #: split the gradient probe's variable groups honestly (QA repair round 1 fix 5); not used
    #: anywhere else (the optimizer split is main vs indicator, unaffected).
    _PROBE_HEAD_NAME_MARKERS = ('price_h', 'direction_h', 'variance_h', 'unsigned_h')   # unsigned_h*: NT-320's head

    def _probe_groups_of(self):
        """{'trunk', 'head', 'indicator'} -> that group's trainable variables, this instance."""
        trunk, head, indicator = [], [], []
        for v in self.trainable_variables:
            if id(v) in self._indicator_var_ids:
                indicator.append(v)
            elif any(s in v.name for s in self._PROBE_HEAD_NAME_MARKERS):
                head.append(v)
            else:
                trunk.append(v)
        return {'trunk': trunk, 'head': head, 'indicator': indicator}

    def _probe_term_values(self, c):
        """The weighted loss terms the gradient probe splits the objective into, from the LossComponents ``c``.
        One definition for the probe and for the training preflight's gradient census (NT-326)."""
        hk = self.horizon_keys
        terms = {
            'point': _hsum(c, 'point_', hk),
            'trend': self.lambda_trend_outer * _hsum(c, 'extended_', hk),
            'dir': self.lambda_dir_outer * self.lambda_dir * _hsum(c, 'dir_', hk),
            'dir_align': self.lambda_dir_align_outer * c.dir_align_val,
            'nll': self.lambda_nll_outer * self.lambda_var * _hsum(c, 'nll_', hk),
            'crps': self.lambda_crps * _hsum(c, 'crps_', hk),
            'soft_ece': self.lambda_soft_ece * _hsum(c, 'soft_ece_', hk),
            'vol': 0.1 * c.vol_loss,
            'inter_reg': 0.1 * c.inter_reg,
            't_perp': c.t_perp_total,
            'casimir': c.casimir_val,
            'hd': c.hd_val,
            'ife': c.ife_val,
            'vac_overflow': c.vac_overflow_val,
            'vac': c.vac_val,
            'pnl': c.pnl_val,
            'coherence': self.lambda_coherence_outer * c.coherence_penalty_val,
        }
        if self._unsigned is not None:   # NT-320: the head's weighted term (guarded), the last probe term
            terms['unsigned'] = c.unsigned_val
        return terms

    def _probe_update(self, stats, scale):
        """Add one probed step's statistics of one family (the value shares, or one variable group's gradient
        statistics) to their ``probe_*`` means, or skip the step for that family (NT-385).

        A step counts when every statistic is finite and ``scale`` (the sum the shares divide by: the terms' absolute
        values, or the group's term gradient norms) is above 0. Otherwise the step has no shares to average: a
        non-finite gradient (the training step's finite-gradient guard zeroed that update), or a total the guard
        replaced by 0. Averaged in, it made the epoch's means NaN, or its shares no longer sum to 1. So each ``probe_*``
        key is the mean over the probed steps that counted for its family, and an epoch where none did logs 0, as an
        epoch the probe did not sample. On a step that counts the update is the plain one, bit for bit (weight 1)."""
        ok = tf.logical_and(tf.reduce_all(tf.math.is_finite(tf.stack(list(stats.values())))), scale > 0.0)
        weight = tf.cast(ok, tf.float32)
        for key, x in stats.items():
            self._probe_means[key].update_state(tf.where(ok, x, tf.zeros_like(x)), weight=weight)

    def _run_gradient_probe(self, x_window, y_true, last_close, extended_trends, unsigned_labels=None):
        """One backward pass per loss term (and one for the total), split by variable group
        afterwards (D-026, NT-037; QA repair round 1 fix 5; NT-340). With the unsigned head (NT-320)
        ``unsigned_labels`` are the batch's labels and ``unsigned`` is one more term.

        Recomputes the forward pass and the objective once per row of the Jacobian, inside the row loop
        (NT-354 repair round 1: the comment in the body says why; the training step's own tape is not
        persistent, to keep the normal per-step cost at zero when the probe is off) and measures,
        per term and per group ('trunk', 'head', 'indicator' - see ``_probe_groups_of``): its
        share of that group's gradient norm (``norm_i / sum_j norm_j``, so the shares sum to 1 by
        construction) and its cosine with the group's total gradient; once per group, the mean and
        the worst (most negative) pairwise cosine between any two terms' gradients (a "conflict"
        summary, not the full pairwise matrix - logged as two scalars per group). The (ungrouped)
        value share is a property of the loss, not of a variable group. Mirrors
        ``docs/research/2026-09-30-math-report/scripts/probe.py``'s term decomposition.

        Cost (NT-340, measured on the CPU, ``runs/impl_logs/nt-340/``): the stock tiny stability cell
        (gru_attention, 3 horizons, GRU unrolled) ran 142 s and 2.8 GB with the probe on against 85 s
        and 1.4 GB off. The first probe step adds graph building (epoch 1: 116 s against 65 s);
        a later probe step costs about 1.4 s there. Not the "about 10%" of D-026; the cost is
        paid once per probed step (every PROBE_EVERY steps), and a graph build on the first. Since NT-354's
        repair round 1 each row also runs a forward pass, so a probed step costs more; unprobed steps do not
        change. The CPU measurement, against the single-forward Jacobian: runs/impl_logs/nt-354/round1/cost.txt.

        It writes no state that training reads:
        - it forwards with ``training=False`` (no dropout / stochastic-layer draw), so probing
          never perturbs the legacy stateful-RNG stream the rest of training depends on;
        - it snapshots ``self._mask_counters`` before the row loop and restores them after it, so its
          ``custom_loss`` calls (one per row) do not count again a step ``train_step``'s own call
          already counted. Apart from them it writes only the ``probe_*`` means.

        Whether a probe-on run trains the probe-off weights (NT-373; evidence: ``runs/impl_logs/nt-373/``):
        - **Bit for bit** in graph mode on the CPU when Grappler's arithmetic rewrite is off. That is the trainer's
          setting for a multi-series input (``utils.seeding.set_arithmetic_rewrite``), the default network's included.
          The default network was checked over 5 steps with the probe firing every step, every 2 steps or never. A
          small gru_attention trained through ``fit`` at PROBE_EVERY 1 and 2 is pinned by
          ``tests/test_probe_neutral_nt373.py``.
        - **Not reproducibly** with the rewrite on: a close-only input, or TensorFlow's default. The probe's second
          forward pass in the step's function changes how the rewrite rounds the training step's own sums. It does so
          from the first step, and whether or not the probe fires. Two probe-off builds of the default network under
          the rewrite already differ by about 1 ULP; on a close-only input QA of NT-373 found them bit-identical, while
          the probe's presence alone moved the trajectory from step 2. The attention key biases, whose gradient is zero
          in exact arithmetic, turn either difference into Adam steps of about the learning rate. So a probe-on run
          there is its own trajectory: a systematic shift, not only rebuild noise.
        - **Not shown** on the GPU. Without DETERMINISTIC_GRU the cuDNN GRU differs from run to run anyway.
        """
        groups = self._probe_groups_of()
        all_vars = list(self.trainable_variables)
        group_ids = {g: {id(v) for v in vs} for g, vs in groups.items()}
        names = list(self._probe_terms)      # the order of _probe_term_values
        n_t = 1 + len(names)                 # the total first

        # NT-340: ONE Jacobian of the stacked terms (the total first) over ALL trainable variables, by a while loop
        # over the rows, split by group afterwards. It was one tape.gradient per term per group (up to 3 x 18 backward
        # graphs), and a first version with 18 separate passes still exhausted the memory with the GRU unrolled
        # (DETERMINISTIC_GRU): the loop builds the backward graph once.
        # NT-354 repair round 1: each row now runs its own forward pass and one vector-Jacobian product (the gradient of
        # the stacked targets against the row's unit vector) on its own tape, inside the loop. tape.jacobian took one
        # forward pass outside the loop and picked row i with a gather, which broke both ways on this machine's GPU:
        # - the gather's gradient becomes dense through UnsortedSegmentSum, which has no deterministic GPU kernel in
        #   TF 2.10: under TF_DETERMINISTIC_OPS=1 the first probed step raised (runs/experiments/nt354_gpu/REPORT.md);
        # - the loop captured the forward pass's Keras GRU intermediates, and Grappler's implementation selector swaps
        #   that GRU call for cuDNN on the GPU, whose outputs differ: "function_optimizer failed ... while/enter ...
        #   incompatible with expected variant". With the forward pass in the loop body, the GRU call and its gradient
        #   sit in one function, as in train_step itself. The cost is one forward pass per row.
        # NT-354 repair round 2: one row at a time (parallel_iterations=1), so the loop holds one row's forward and
        # backward pass, about what a training step holds. for_loop's default lets tf.while_loop run up to 10 rows
        # at once, and the first probed GPU step at batch 1024 ran out of memory in the loop
        # (runs/experiments/nt354_gpu_r1/REPORT.md).
        mask_snapshot = {k: acc.snapshot() for k, acc in self._mask_counters.items()}
        # NT-385: the terms are differentiated as they entered the total (_as_entered_total), so a term the guard
        # replaced on this step is 0 with no gradient, and the terms' gradients still sum to the total's. The total
        # comes guarded from custom_loss; inter_reg, like reg, has no guard of its own.
        target_no_own_guard = (False,) + tuple(k == 'inter_reg' for k in names)

        def _row(i):
            with tf.GradientTape() as tape:
                y_pred_list = self(x_window, training=False)
                unsigned = None
                if self._unsigned is not None:   # NT-320
                    y_pred_list, unsigned = self._unsigned.split(y_pred_list, unsigned_labels)
                heads = predictive_outputs_type(self.n_horizons)(*y_pred_list)
                y_pred_9 = y_pred_list[:3 * self.n_horizons]
                c = self.custom_loss(x_window, y_true, y_pred_9, last_close, extended_trends,
                                     vacuum_overflow=heads.vacuum_overflow, unsigned=unsigned)
                terms = self._probe_term_values(c)
                targets = self._as_entered_total(
                    tf.stack([tf.cast(c.total, tf.float32)] + [tf.cast(terms[k], tf.float32) for k in names]),
                    target_no_own_guard)
            grads = tape.gradient(targets, all_vars, output_gradients=tf.one_hot(i, n_t, dtype=tf.float32),
                                  unconnected_gradients=tf.UnconnectedGradients.ZERO)
            return list(grads) + [targets]

        rows_out = _for_loop(_row, [tf.float32] * (len(all_vars) + 1), n_t, parallel_iterations=1)
        for k, acc in self._mask_counters.items():
            acc.restore(mask_snapshot[k])

        values = rows_out[-1][0]             # row 0's targets; every row's forward pass computes the same values
        abs_values = {name: tf.abs(values[1 + k]) for k, name in enumerate(names)}
        abs_sum = tf.add_n(list(abs_values.values()))
        value_sum = abs_sum + self.eps
        self._probe_update({f'probe_value_share_{name}': abs_values[name] / value_sum for name in names}, abs_sum)

        parts = [tf.reshape(j, [n_t, -1]) for j in rows_out[:-1]]
        flat_by_group = {g: {} for g in groups}
        for gname in groups:
            sel = [p_ for p_, v in zip(parts, all_vars) if id(v) in group_ids[gname]]
            if sel:
                rows = tf.concat(sel, axis=1)
                for i, name in enumerate(['__total__'] + names):
                    flat_by_group[gname][name] = rows[i]

        for gname, vs in groups.items():
            if not vs:
                continue
            flats = flat_by_group[gname]
            total_flat = flats.pop('__total__')
            total_norm = tf.norm(total_flat)
            norms = {name: tf.norm(flats[name]) for name in names}
            norm_raw_sum = tf.add_n(list(norms.values()))
            norm_sum = norm_raw_sum + self.eps
            stats = {}
            for name in names:
                cos = tf.reduce_sum(flats[name] * total_flat) / (norms[name] * total_norm + self.eps)
                stats[f'probe_cos_{name}_{gname}'] = cos
                stats[f'probe_grad_share_{name}_{gname}'] = norms[name] / norm_sum
            pair_cos = []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = flats[names[i]], flats[names[j]]
                    na, nb = norms[names[i]], norms[names[j]]
                    pair_cos.append(tf.reduce_sum(a * b) / (na * nb + self.eps))
            if pair_cos:
                stacked = tf.stack(pair_cos)
                stats[f'probe_conflict_mean_{gname}'] = tf.reduce_mean(stacked)
                stats[f'probe_conflict_min_{gname}'] = tf.reduce_min(stacked)
            self._probe_update(stats, norm_raw_sum)

    def _compute_direction_metrics(self, *arrays, prefix="", **mask_kw):
        """Direction metrics (acc, sensitivity, specificity, balanced acc, F1, MCC, Brier,
        positive-class ECE, predicted/true up rates, mean prob) over the given arrays, per horizon.

        ``arrays`` are the N true-direction arrays, then the N P(up) arrays, then optionally the N
        masks (``true_h0, ..., true_h{N-1}, p_h0, ..., [mask_h0, ...]``; N = 3 is the old
        nine-argument call). Masks may also come as ``mask_h0=...`` keywords. Same formulas as the
        epoch accumulators (tf_direction.direction_metrics_from_stats); this form evaluates one
        set of arrays in full.
        """
        n = self.n_horizons
        if len(arrays) not in (2 * n, 3 * n):
            raise TypeError(f"_compute_direction_metrics: expected {2 * n} or {3 * n} arrays for {n} horizons, "
                            f"got {len(arrays)}")
        trues, preds = arrays[:n], arrays[n:2 * n]
        masks = list(arrays[2 * n:3 * n]) or [mask_kw.get(f"mask_{h}") for h in self.horizon_keys]
        metrics = {}
        for h_name, true_dir, dir_pred, mask in zip(self.horizon_keys, trues, preds, masks):
            m = tf.ones_like(tf.cast(true_dir, tf.float32)) if mask is None else mask
            stats = direction_stats(*direction_counts(true_dir, dir_pred, m))
            metrics.update(direction_metrics_from_stats(stats, prefix, h_name,
                                                        getattr(self, '_step_metric_fns', None)))
        return metrics

    def test_step(self, data):
        x_window, y_true, last_close, extended_trends = data[:4]
        y_pred_list = self(x_window, training=False)
        unsigned = None
        if self._unsigned is not None:   # NT-320: the head's logits leave the list by name, with their labels
            y_pred_list, unsigned = self._unsigned.split(y_pred_list, _unsigned_labels_of(data))
        y_pred_9 = y_pred_list[:3 * self.n_horizons]
        # vac_overflow stays out of val_loss (vacuum_overflow=None). At the default VAC_OVERFLOW_FORM the overflow head
        # is 0 at eval (tanh^2 < E_max), so the term would only add a constant lambda; under signal_energy (NT-126) the
        # head is live at eval, and the term still stays out.
        loss_components = self.custom_loss(x_window, y_true, y_pred_9, last_close,
                                           extended_trends,
                                           vacuum_overflow=None,
                                           unsigned=unsigned)

        # IMPORTANT: do NOT prefix with "val_" here. Keras automatically prefixes
        # validation metrics with "val_"; adding it ourselves creates "val_val_*" keys.
        return self._epoch_logs(loss_components, y_true, y_pred_9, last_close,
                                head_prefix="", gauss_prefix="gauss_", training=False)


    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            'pred_scale': float(self.pred_scale.numpy()) if isinstance(self.pred_scale, tf.Tensor) else float(self.pred_scale),
            'pred_mean': float(self.pred_mean.numpy()) if isinstance(self.pred_mean, tf.Tensor) else float(self.pred_mean),
            'lambda_point': float(self.lambda_point),
            'lambda_local_trend': float(self.lambda_local_trend),
            'lambda_global_trend': float(self.lambda_global_trend),
            'lambda_extended_trend': float(self.lambda_extended_trend),
            'lambda_dir': float(self.lambda_dir)
        })
        return cfg

    @classmethod
    def from_config(cls, config, custom_objects=None):
        config_instance = Config()
        base_model = Models.build(config_instance.MODEL_NAME, config_instance)
        pred_scale = config.pop('pred_scale', 1.0)
        pred_mean = config.pop('pred_mean', 0.0)
        lambda_point = config.pop('lambda_point', 1.0)
        lambda_local_trend = config.pop('lambda_local_trend', 1.0)
        lambda_global_trend = config.pop('lambda_global_trend', 0.2)
        lambda_extended_trend = config.pop('lambda_extended_trend', 0.16)
        lambda_dir = config.pop('lambda_dir', 1.0)
        instance = cls(base_model=base_model,
                       pred_scale=pred_scale,
                       pred_mean=pred_mean,
                       lambda_point=lambda_point,
                       lambda_local_trend=lambda_local_trend,
                       lambda_global_trend=lambda_global_trend,
                       lambda_extended_trend=lambda_extended_trend,
                       lambda_dir=lambda_dir,
                       config=config_instance,
                       **config)
        return instance


install_lambda_properties(CustomTrainModel)
