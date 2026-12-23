"""A pytest plugin that puts every test into TensorFlow's seed state of a fresh process (NT-376).

``import neural_trade`` sets ``TF_DETERMINISTIC_OPS=1``, under which a TensorFlow random op with no seed raises
"Random ops require a seed to be set when determinism is enabled". A test that runs such an op before seeding passes in
a suite only when an earlier test on its worker has set a seed, and fails when it runs first (alone, or first on a
worker after the shards or xdist reorder the tests).

Loaded with ``-p tests.tools.seed_reset``, this plugin clears the global seed before every test's fixtures are set up:
TensorFlow's eager and graph seeds (``tf.random.set_seed(None)``) and the generator Keras keeps for
``tf.keras.utils.set_random_seed``. Each test then sees the seed state it would see first in a fresh process, so one
run of the suite lists every test with the defect. A seed set at a module's import is not restored, so a test that
relies on one is a false positive: check a listed test alone in a fresh process.

Run pytest as ``python -m pytest``: ``-p`` imports the plugin before pytest's ini ``pythonpath`` applies, and only
``python -m`` puts the repository root on ``sys.path`` by then.

The plugin never imports TensorFlow itself: it acts only once a test or fixture has imported it.

    python -m pytest tests -p tests.tools.seed_reset -m "not slow" -n 8
"""
from __future__ import annotations

import sys

import pytest


def reset_tf_seed_state() -> bool:
    """Clear TensorFlow's and Keras's global seeds; False when TensorFlow is not imported yet (nothing to clear)."""
    tf = sys.modules.get("tensorflow")
    if tf is None:
        return False
    tf.random.set_seed(None)
    backend = sys.modules.get("keras.backend")
    generator_holder = getattr(backend, "_SEED_GENERATOR", None) if backend is not None else None
    if generator_holder is not None and hasattr(generator_holder, "generator"):
        del generator_holder.generator
    return True


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_setup(item):
    reset_tf_seed_state()
    yield
