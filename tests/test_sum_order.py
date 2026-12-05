"""NT-337: the objective's sums keep their left-to-right order under Grappler's arithmetic rewrite.

The mechanism (``runs/impl_logs/nt-337/``): the rewrite (on for a close-only input, ``utils.seeding.set_arithmetic_rewrite``)
turns a chain of adds into one AddN, and TensorFlow's CPU AddN reuses the buffer of the first input that no other op
still reads and moves that input to the front. When the other readers of the first two terms have not run yet it sums
``(t2 + t1) + t0`` instead of ``(t0 + t1) + t2``. The executor's thread scheduling decides that, so ``val_loss`` of the
harness tiny cell took one of two float32 values from evaluation to evaluation. ``losses.functions._sum_in_order``
pins the order while the rewrite is on.

These tests force the scheduling with a control dependency instead of waiting for it: the late readers of ``t0`` and
``t1`` run after the sum, so the AddN cannot reuse their buffers. With values 1, 1e8 and -1e8 the two orders give 0 and
1 (float32 spacing at 1e8 is 8), so the order is read off the result.
"""
from __future__ import annotations

import contextlib

import numpy as np
import pytest

import neural_trade  # noqa: F401  (CUDA DLL path, TF_DETERMINISTIC_OPS)

tf = pytest.importorskip("tensorflow")

from neural_trade.losses.functions import _pinned_sum, _sum_in_order  # noqa: E402
from neural_trade.utils.seeding import arithmetic_rewrite_active, set_arithmetic_rewrite  # noqa: E402


@contextlib.contextmanager
def _rewrite(on: bool):
    """Grappler's arithmetic rewrite on or off for graphs optimized inside the block; the previous setting after."""
    before = tf.config.optimizer.get_experimental_options().get("arithmetic_optimization", True)
    tf.config.optimizer.set_experimental_options({"arithmetic_optimization": on})
    try:
        yield
    finally:
        tf.config.optimizer.set_experimental_options({"arithmetic_optimization": before})


def _sum_with_late_readers(summer):
    """``summer([t0, t1, t2])`` of t = (1, 1e8, -1e8) built from Variables (so nothing folds), where t0 and t1 are read
    again only after the sum has run (a control dependency on an op downstream of the sum, so the adds themselves
    carry no control edge and the rewrite may merge them). Returns the sum."""
    v = tf.Variable([1.0, 1e8, -1e8], dtype=tf.float32)
    s = tf.Variable(1.0, dtype=tf.float32)

    @tf.function
    def f():
        t0, t1, t2 = v[0] * s, v[1] * s, v[2] * s
        total = summer([t0, t1, t2])
        after = total * s                              # downstream of the sum
        with tf.control_dependencies([after]):
            late = t0 * 2.0 + t1 * 2.0                 # the late readers of t0 and t1
        return total, late

    return float(f()[0].numpy())


def _chain(terms):
    acc = terms[0]
    for t in terms[1:]:
        acc = acc + t
    return acc


def test_the_rewrite_reorders_a_plain_chain_when_its_first_terms_are_still_read():
    """The hazard itself, so this file notices if TensorFlow ever stops having it: under the rewrite the chain
    ``(t0 + t1) + t2`` becomes an AddN that sums ``(t2 + t1) + t0`` when t0 and t1 are still read elsewhere; with the
    rewrite off the chain keeps its order."""
    with _rewrite(True):
        assert _sum_with_late_readers(_chain) == 1.0       # (t2 + t1) + t0: reordered
    with _rewrite(False):
        assert _sum_with_late_readers(_chain) == 0.0       # (t0 + t1) + t2: as written


@pytest.mark.parametrize("on", [True, False])
def test_sum_in_order_keeps_the_written_order_with_the_rewrite_on_and_off(on):
    with _rewrite(on):
        assert _sum_with_late_readers(_sum_in_order) == 0.0


def test_sum_in_order_builds_the_plain_chain_when_the_rewrite_is_off_and_no_addn_when_it_is_on():
    """With the rewrite off (the default multi-series network) the traced graph is the chain of AddV2 it always was,
    so the default network's graph and numbers do not change. With it on the sum is a cumulative sum (Pack, Cumsum,
    a slice): ops the rewrite does not turn into an AddN."""
    spec = [tf.TensorSpec([], tf.float32)] * 3

    def ops(on):
        with _rewrite(on):
            fn = tf.function(lambda a, b, c: _sum_in_order([a, b, c]))
            return [op.type for op in fn.get_concrete_function(*spec).graph.get_operations()
                    if op.type not in ("Placeholder", "Identity", "NoOp", "Const")]

    assert ops(False) == ["AddV2", "AddV2"]
    on_ops = ops(True)
    assert "Cumsum" in on_ops and "AddV2" not in on_ops and "AddN" not in on_ops


def _pinned_sum_and_gradients(vs):
    """A tf.function: the pinned sum of ``vs`` and the gradient of 3 * sum(it) with respect to each of them."""
    @tf.function
    def f():
        with tf.GradientTape() as tape:
            out = _pinned_sum([v * 1.0 for v in vs])
            obj = tf.reduce_sum(out * 3.0)
        return out, tape.gradient(obj, vs)

    return f


@pytest.mark.parametrize("shape", [(), (7, 1), (3, 2)])
def test_the_pinned_sum_is_the_chain_bit_for_bit_with_the_same_gradients(shape):
    """Values over 13 orders of magnitude, 2 to 17 terms: the pinned sum equals the eager left-to-right chain bit
    for bit, and every term's gradient is the incoming gradient, as through the chain."""
    rng = np.random.default_rng(337)
    for n in (2, 3, 5, 17):
        vals = [(rng.normal(size=shape) * 10.0 ** rng.integers(-6, 7)).astype(np.float32) for _ in range(n)]
        want = vals[0]
        for x in vals[1:]:
            want = (want + x).astype(np.float32)
        with _rewrite(True):
            out, grads = _pinned_sum_and_gradients([tf.Variable(x) for x in vals])()
        np.testing.assert_array_equal(np.asarray(out), np.asarray(want))
        for g in grads:
            np.testing.assert_array_equal(np.asarray(g), np.full(shape, 3.0, np.float32))


def test_the_pinned_sum_adds_terms_of_different_shapes_as_a_chain():
    """A sum that broadcasts cannot be stacked: it stays a chain (no term of this module broadcasts today)."""
    a, b = tf.constant([[1.0], [2.0]]), tf.constant(0.5)
    np.testing.assert_array_equal(_pinned_sum([a, b]).numpy(), np.array([[1.5], [2.5]], np.float32))
    assert float(_pinned_sum([tf.constant(4.0)]).numpy()) == 4.0


def test_arithmetic_rewrite_active_follows_the_option_the_trainer_sets():
    from types import SimpleNamespace

    from neural_trade.core.config import Config

    with _rewrite(True):
        assert arithmetic_rewrite_active() is True
        assert set_arithmetic_rewrite(Config()) is False and arithmetic_rewrite_active() is False  # OHLCV default
        close_only = SimpleNamespace(INPUT_SERIES=["close"])        # set_arithmetic_rewrite reads only INPUT_SERIES
        assert set_arithmetic_rewrite(close_only) is True and arithmetic_rewrite_active() is True
        tf.config.optimizer.set_experimental_options({"disable_meta_optimizer": True})
        try:
            assert arithmetic_rewrite_active() is False
        finally:
            tf.config.optimizer.set_experimental_options({"disable_meta_optimizer": False})
