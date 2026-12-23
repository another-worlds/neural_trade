"""Append-only, never-raising per-epoch telemetry (plan section C3).

One JSON object per epoch in ``metrics.jsonl``: the Keras epoch logs (epoch aggregates, see
CustomTrainModel), the current learning rates, every loss weight and every learned indicator
period, plus wall-clock timing. ``status.json`` is rewritten each epoch with progress,
seconds per step and the number of telemetry errors. ``period_init.json`` holds the learned
periods when training began (the baseline the indicator figure measures change from).

Telemetry must never stop training: every write is wrapped, failures are counted and logged.
The old ParamsLogger rewrote a growing CSV every epoch (O(n^2)) and a CSV held open in Excel
raised PermissionError mid-training.

This module imports no TensorFlow (NT-131): readers of a run (``read_metrics``: the scorer, the figures, the notebooks)
import it without TensorFlow. The Keras callback itself lives in ``telemetry/epoch_callback.py``, which subclasses
``tf.keras.callbacks.Callback``; ``JsonlEpochLogger`` stays importable from here (resolved on first access).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# re-exported: the callback and the indicator figures share these with this module (tests/test_viz_indicators.py)
from neural_trade.core.indicator_periods import PERIOD_INIT_FILE, configured_periods  # noqa: F401


def _plain(v: Any):
    """JSON-safe scalar: numpy/tensor -> float; NaN/inf -> None."""
    try:
        if hasattr(v, "numpy"):
            v = v.numpy()
        if isinstance(v, (np.generic,)):
            v = v.item()
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, (int, float, str, bool)) or v is None:
            return v
        return float(v)
    except Exception:
        return None


def read_metrics(path) -> list:
    """Load a metrics.jsonl into a list of dicts (skips malformed lines)."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out



# The callback, from its TensorFlow module on first access, so the old import path keeps working (PEP 562; NT-131).
_LAZY = {"JsonlEpochLogger": "neural_trade.telemetry.epoch_callback"}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
