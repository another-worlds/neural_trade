"""The six defaults that D-073 / NT-323 changed, at their pre-D-073 values.

A test whose subject is the old network (or a code path the hygiene bundle does not support, for example a
close-only window or a capacity model) sets these explicitly: ``Config(**PRE_D073)`` or ``cfg.override(**PRE_D073)``.
"""
PRE_D073 = {"DIRECTION_SKIP_INIT": "glorot", "DIRECTION_SKIP_STANDARDIZE": False,
            "DIRECTION_DEEP_ZERO_INIT": False, "VARIANCE_CONTEXT": False,
            "TRUNK_INPUT_NORM": "none", "LAMBDA_EXTENDED_TREND": 0.1}


def old_config(**overrides):
    """``Config`` with the pre-D-073 values for the six changed defaults; ``overrides`` win over them."""
    from neural_trade.core.config import Config

    return Config(**{**PRE_D073, **overrides})
