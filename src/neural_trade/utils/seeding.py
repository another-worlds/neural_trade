"""Reproducibility: one call seeds every random source a training run touches.

``seed_everything(seed)`` seeds Python's ``random``, NumPy's global generator and TensorFlow
(``tf.keras.utils.set_random_seed``: graph-level seed for initialisers, dropout and noise).
The training dataset's shuffle takes ``Config.SEED`` explicitly (data.datasets).

``TF_DETERMINISTIC_OPS`` is set by ``import neural_trade`` (before TensorFlow loads).
``PYTHONHASHSEED`` only takes effect at interpreter start, so scripts that need it re-exec
themselves (``ensure_hash_seed``). ``deterministic=True`` additionally enables
``tf.config.experimental.enable_op_determinism`` - only for the experiment runner, never in a
notebook mid-session (ops without a deterministic GPU kernel then raise).
"""
from __future__ import annotations

import os
import random
import sys

import numpy as np


def set_arithmetic_rewrite(config) -> bool:
    """Set Grappler's arithmetic rewrite EXPLICITLY for ``config``'s model (NT-047); returns it.

    The rewrite makes float32 sums depend on thread scheduling (NT-337). Its AddOpsRewrite stage turns a chain of adds
    whose partial sums have one reader each, ``((a + b) + c) + ...``, into one AddN. TensorFlow's CPU AddN kernel
    reuses the buffer of the first input that no other op still reads and moves that input to the front, so when the
    other readers of ``a`` and ``b`` have not run yet it computes ``(c + b) + a``. Which readers have run is up to the
    executor's threads, so the same graph on the same data gives sums 1 ULP apart from call to call, more often under
    load (``runs/impl_logs/nt-337/``). Training amplifies that to about 1e-5 relative metric noise between same-seed
    runs, so the rewrite is OFF for multi-series (OHLCV) configs.

    Close-only configs run with it ON, TensorFlow's default, so every pre-NT-047 number keeps its bits.
    ``losses.functions._sum_in_order`` pins the order of the objective's sums whenever the rewrite is on
    (:func:`arithmetic_rewrite_active`), so ``loss`` and ``val_loss`` take one value there too. The rewrite's sums in
    the direction metrics are not pinned, so a close-only run's logged direction metrics can still differ by an ULP.
    The gradient tape aggregates a tensor's gradients with AddN, with the rewrite off too. None of those could reorder
    in the graphs NT-337 scanned: the default network, and the tiny cell's training step after the fix.

    The option is process-wide and applies to graphs optimized afterwards. So every training run
    (trainer.train_and_evaluate) and every served prediction (Predictor.predict) sets it for its own config:
    - nothing is left over from an earlier run in the same process (tests/test_reproducibility.py);
    - a bundle is served with the rewrite it was trained and evaluated with."""
    import tensorflow as tf

    on = len(getattr(config, "INPUT_SERIES", None) or ["close"]) <= 1
    tf.config.optimizer.set_experimental_options({"arithmetic_optimization": on})
    return on


def arithmetic_rewrite_active() -> bool:
    """Whether Grappler's arithmetic rewrite applies to graphs optimized from now on (NT-337).

    True unless it was switched off by :func:`set_arithmetic_rewrite` (or another
    ``tf.config.optimizer.set_experimental_options`` call), or the whole meta optimizer is disabled. When nothing has
    set the option, it is TensorFlow's default: on. Read at trace time by ``losses.functions._sum_in_order``."""
    import tensorflow as tf

    opts = tf.config.optimizer.get_experimental_options()
    if opts.get("disable_meta_optimizer", False):
        return False
    return bool(opts.get("arithmetic_optimization", True))


def seed_everything(seed: int, *, deterministic: bool = False) -> int:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    try:
        import tensorflow as tf
    except ImportError:  # pragma: no cover - numpy-only use
        return seed
    tf.keras.utils.set_random_seed(seed)
    if deterministic:
        tf.config.experimental.enable_op_determinism()
    return seed


def ensure_hash_seed(value: str = "0") -> None:
    """Re-exec the current script with PYTHONHASHSEED set, if it is not already."""
    if os.environ.get("PYTHONHASHSEED") == value:
        return
    os.environ["PYTHONHASHSEED"] = value
    os.execv(sys.executable, [sys.executable] + sys.argv)
