"""Evaluation protocol: prediction frames, reports with baselines, walk-forward."""
from neural_trade.evaluation.baselines import BaselineSet  # noqa: F401
from neural_trade.evaluation.frame import PredictionFrame  # noqa: F401
from neural_trade.evaluation.permutation_importance import (  # noqa: F401
    GroupImportance,
    grouped_importance,
    importance_from_model,
    indicator_channel_groups,
)
from neural_trade.evaluation.report import EvalReport, evaluate  # noqa: F401

# NT-131: applied_periods imports TensorFlow at module level; it loads on first use of one of its names, so importing
# the scoring path (reports, frames, backtests) needs no TensorFlow. `from neural_trade.evaluation import
# applied_period_stats` works as before (PEP 562).
_LAZY = {"applied_period_samples": "neural_trade.evaluation.applied_periods",
         "applied_period_stats": "neural_trade.evaluation.applied_periods",
         "write_applied_period_report": "neural_trade.evaluation.applied_periods"}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
