"""NT-373 bisection: replacements for CustomTrainModel._run_gradient_probe, each doing part of the probe.

Every variant feeds what it computed into one probe mean, so Grappler cannot prune it as dead code.
"""
import tensorflow as tf
from tensorflow.python.ops.parallel_for.control_flow_ops import for_loop as _for_loop

from neural_trade.core.horizons import predictive_outputs_type


def _sink(self, x):
    self._probe_means['probe_value_share_point'].update_state(tf.cast(x, tf.float32))


def noop(self, x_window, y_true, last_close, extended_trends):
    """The branch runs, does nothing but one probe-mean update of a constant."""
    _sink(self, tf.constant(1.0))


def fwd(self, x_window, y_true, last_close, extended_trends):
    """One forward pass (training=False), no loss, no gradient."""
    y = self(x_window, training=False)
    _sink(self, tf.reduce_sum(y[0]))


def fwd_loss(self, x_window, y_true, last_close, extended_trends):
    """One forward pass and the objective (mask counters saved and restored as the probe does)."""
    snap = {k: acc.snapshot() for k, acc in self._mask_counters.items()}
    y_pred_list = self(x_window, training=False)
    heads = predictive_outputs_type(self.n_horizons)(*y_pred_list)
    c = self.custom_loss(x_window, y_true, y_pred_list[:3 * self.n_horizons], last_close, extended_trends,
                         vacuum_overflow=heads.vacuum_overflow)
    for k, acc in self._mask_counters.items():
        acc.restore(snap[k])
    _sink(self, c.total)


def fwd_loss_grad(self, x_window, y_true, last_close, extended_trends):
    """One forward pass, the objective and the gradient of the total over every trainable variable (no loop)."""
    snap = {k: acc.snapshot() for k, acc in self._mask_counters.items()}
    all_vars = list(self.trainable_variables)
    with tf.GradientTape() as tape:
        y_pred_list = self(x_window, training=False)
        heads = predictive_outputs_type(self.n_horizons)(*y_pred_list)
        c = self.custom_loss(x_window, y_true, y_pred_list[:3 * self.n_horizons], last_close, extended_trends,
                             vacuum_overflow=heads.vacuum_overflow)
    grads = tape.gradient(c.total, all_vars, unconnected_gradients=tf.UnconnectedGradients.ZERO)
    for k, acc in self._mask_counters.items():
        acc.restore(snap[k])
    _sink(self, tf.add_n([tf.reduce_sum(g) for g in grads]))


def loop_fwd(self, x_window, y_true, last_close, extended_trends):
    """The row loop (n_t rows, parallel_iterations 1) with a forward pass per row, nothing else."""
    n_t = 1 + len(self._probe_terms)

    def _row(i):
        y = self(x_window, training=False)
        return [tf.reduce_sum(y[0])]

    out = _for_loop(_row, [tf.float32], n_t, parallel_iterations=1)
    _sink(self, tf.reduce_sum(out[0]))


def loop_grad_total(self, x_window, y_true, last_close, extended_trends):
    """The row loop with the forward pass, the objective and the gradient of the TOTAL only (no stacked targets)."""
    snap = {k: acc.snapshot() for k, acc in self._mask_counters.items()}
    all_vars = list(self.trainable_variables)
    n_t = 1 + len(self._probe_terms)

    def _row(i):
        with tf.GradientTape() as tape:
            y_pred_list = self(x_window, training=False)
            heads = predictive_outputs_type(self.n_horizons)(*y_pred_list)
            c = self.custom_loss(x_window, y_true, y_pred_list[:3 * self.n_horizons], last_close, extended_trends,
                                 vacuum_overflow=heads.vacuum_overflow)
        grads = tape.gradient(c.total, all_vars, unconnected_gradients=tf.UnconnectedGradients.ZERO)
        return [tf.add_n([tf.reduce_sum(g) for g in grads])]

    out = _for_loop(_row, [tf.float32], n_t, parallel_iterations=1)
    for k, acc in self._mask_counters.items():
        acc.restore(snap[k])
    _sink(self, tf.reduce_sum(out[0]))


# ---- train_step variants: the probe packaged differently (a verbatim copy of CustomTrainModel.train_step at c4808b5a
# with only the probe's tf.cond changed) ------------------------------------------------------------------------------
from tensorflow.python.eager import function as _function_lib  # noqa: E402
from tensorflow.python.ops import control_flow_util_v2 as _cf_util  # noqa: E402


def _make_train_step(mode):
    def train_step(self, data):
        x_window, y_true, last_close, extended_trends = data
        with tf.GradientTape() as tape:
            y_pred_list = self(x_window, training=True)
            heads = predictive_outputs_type(self.n_horizons)(*y_pred_list)
            y_pred_9 = y_pred_list[:3 * self.n_horizons]
            vac_overflow_pred = heads.vacuum_overflow
            loss_components = self.custom_loss(x_window, y_true, y_pred_9, last_close,
                                               extended_trends,
                                               vacuum_overflow=vac_overflow_pred)
        total_loss_val = loss_components.total
        grads = tape.gradient(total_loss_val, self.trainable_variables)
        nn_gvs, ind_gvs, grad_global_norm = self._guard_and_clip(grads, total_loss_val)
        self.optimizer.apply_gradients(nn_gvs)
        if ind_gvs:
            self.indicator_optimizer.apply_gradients(ind_gvs)
        min_p = self.config.MOMENTUM_CLIP_MIN
        max_p = self.config.momentum_clip_max
        if self._indicator_layer is not None:
            self._indicator_layer.clip_learned_periods(min_p, max_p)
        for var in self.base_model.trainable_variables:
            if 'momentum_raw' in getattr(var, 'name', '').lower():
                p = tf.nn.softplus(var) + 1.0
                clipped = tf.clip_by_value(p, min_p, max_p)
                raw = tf.math.asinh((clipped - 1.0) / 2.0)
                var.assign(raw)
        self._update_epoch_metrics(loss_components, y_true, y_pred_9, last_close,
                                   training=True, grad_global_norm=grad_global_norm)
        if bool(getattr(self.config, 'PROBE_GRADIENTS', False)):
            probe_every = max(1, int(getattr(self.config, 'PROBE_EVERY', 50)))
            with tf.device("/CPU:0"):
                do_probe = tf.equal(tf.math.floormod(self.optimizer.iterations, probe_every), 0)

            if mode == "noinline":
                body = _function_lib.defun_with_attributes(
                    lambda xw, yt, lc, ext: (self._run_gradient_probe(xw, yt, lc, ext), tf.constant(0.0))[1],
                    attributes={"_noinline": True}, autograph=False)
            else:
                body = None

            def _run_probe():
                if body is not None:
                    return body(x_window, y_true, last_close, extended_trends)
                self._run_gradient_probe(x_window, y_true, last_close, extended_trends)
                return tf.constant(0.0)

            out = tf.cond(do_probe, _run_probe, lambda: tf.constant(0.0))
            if mode == "nolower":
                if_op = out.op.inputs[0].op if out.op.type == "Identity" else out.op
                assert if_op.type in ("If", "StatelessIf"), if_op.type
                _cf_util.maybe_set_lowering_attr(if_op, lower_using_switch_merge=False)
        return {"loss": self._step_means['loss'].result(),
                "nonfinite_grad_steps": self.nonfinite_grad_steps.result()}
    return train_step


TRAIN_STEPS = {"copy": _make_train_step("copy"), "nolower": _make_train_step("nolower"),
               "noinline": _make_train_step("noinline")}


def _layers_of(self, cls_name):
    return [lay for lay in self.base_model.layers if type(lay).__name__ == cls_name]


def gru_only(self, x_window, y_true, last_close, extended_trends):
    """Only the Bidirectional GRU layer(s), called again on zeros of their input shape (training=False)."""
    outs = []
    for lay in _layers_of(self, "Bidirectional"):
        shape = [tf.shape(x_window)[0]] + list(lay.input_shape[1:])
        outs.append(tf.reduce_sum(lay(tf.zeros(shape, tf.float32), training=False)))
    _sink(self, tf.add_n(outs))


def mha_only(self, x_window, y_true, last_close, extended_trends):
    """Only the MultiHeadAttention layers, each called again on zeros of its query shape (training=False)."""
    outs = []
    for lay in _layers_of(self, "MultiHeadAttention"):
        q_shape = lay._query_shape if hasattr(lay, "_query_shape") else None
        shape = [tf.shape(x_window)[0]] + list(q_shape[1:])
        z = tf.zeros(shape, tf.float32)
        outs.append(tf.reduce_sum(lay(z, z, training=False)))
    _sink(self, tf.add_n(outs))
