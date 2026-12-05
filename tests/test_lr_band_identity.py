"""NT-407 criterion 5: the LR-band identity survives a new Config field that changes nothing.

``training.preflight.lr_band_identity`` hashes every Config field except the ``paths`` group and
``LR_BAND_EXCLUDED`` (lr_range_v2 SPEC section 5), so a field added later changed every identity even at a default
that keeps today's network: NT-369's ``INDICATOR_RATIO_FLOOR`` moved today's default off v2's identity
``0c2119911b2b35b9``, and every measured band would go silent at the next new field. ``LR_BAND_OLD_VALUES`` (beside
``LR_BAND_EXCLUDED``) leaves a field out of the hash while it holds its old-behaviour value; at any other value the
field is in the hash. No TensorFlow here.
"""
from __future__ import annotations

from typing import Dict

import pytest

from neural_trade.core.config import STORED_CONFIG_FILL, Config, FieldSpec
from neural_trade.training import preflight as pf

#: The Config fields at NT-407 (2026-12-05). A field added afterwards must be classified for the identity by the test
#: below: out of it (``LR_BAND_EXCLUDED``: it does not change the optimisation problem at the first step), out of it
#: at its old-behaviour value (``LR_BAND_OLD_VALUES``: its default keeps the network a band was measured on), or in it
#: on purpose (``HASHED_ON_PURPOSE``, with the reason: it changes every identity, so every band goes silent).
FIELDS_AT_NT407 = frozenset({
    "ABLATE_LAMBDAS", "ADAM_BETA1", "ADAM_BETA2", "ADAM_EPSILON", "ADAPTIVE_INDICATORS", "ARTIFACTS_DIR",
    "ATTENTION_MODE", "BATCH_SIZE", "BB_PERIODS", "CALIB_DAMPING", "CALIB_DAMPING_CRPS", "CALIB_DAMPING_DIR",
    "CALIB_DAMPING_ECE", "CALIB_DAMPING_PHYSICS", "CALIB_DAMPING_POINT", "CALIB_DAMPING_TREND",
    "CALIB_DAMPING_VAR", "CALIB_DAMPING_VOL", "CALIB_FAIL_LOUD", "CALIB_LAMBDA_MAX", "CALIB_LAMBDA_MIN",
    "CALIB_MODE", "CALIB_OUTER", "CALIB_SAMPLE_FRACTION", "CALIB_VOL_ZERO_TO_FLOOR", "CALIB_WARMUP_FRACTION",
    "CALLBACKS", "CAL_FRACTION", "CAL_MINUTES", "COHERENCE_MAGNITUDE_ONLY", "CONFORMAL_SCALE", "CSV_PATH",
    "DAMPING", "DATA_END", "DATA_END_PROTECTED_DAYS", "DATA_LOADER", "DELTA_MAPE_MIN_ABS", "DELTA_SHRINKAGE",
    "DETERMINISTIC_GRU", "DIRECTION_DEEP_ZERO_INIT", "DIRECTION_LOSS", "DIRECTION_SKIP", "DIRECTION_SKIP_INIT",
    "DIRECTION_SKIP_L2", "DIRECTION_SKIP_STANDARDIZE", "DIR_DEADBAND_BPS", "EARLY", "EPOCHS", "EWMA_IMPL",
    "EXTENDED_TREND_MINUTES", "EXTENDED_TREND_PERIODS", "FEE_BPS", "FOCAL_ALPHA", "FOCAL_GAMMA", "FOLD_INDEX",
    "FOLD_LAYOUT", "FOLD_SPACING_DAYS", "FOLD_STARTS", "FREEZE_INDICATOR_PERIODS", "GAP_POLICY", "GRAD_CLIP_NORM",
    "HALF_SPREAD_BPS", "HEAD_POOL", "HORIZON_MINUTES", "HORIZON_STEPS", "HUBER_DELTA", "INDICATOR_BOUND_APPLIED",
    "INDICATOR_FAMILIES", "INDICATOR_GRAD_MULT", "INDICATOR_L2", "INDICATOR_LR_MULT", "INDICATOR_OPTIMIZER_NAME",
    "INDICATOR_RATIO_FLOOR", "INPUT_SERIES", "LAMBDA_CASIMIR", "LAMBDA_COHERENCE", "LAMBDA_CRPS", "LAMBDA_DIR",
    "LAMBDA_DIR_ALIGN", "LAMBDA_DIR_ALIGN_OUTER", "LAMBDA_DIR_OUTER", "LAMBDA_EXTENDED_TREND",
    "LAMBDA_GLOBAL_TREND", "LAMBDA_HD", "LAMBDA_IFE", "LAMBDA_INTER", "LAMBDA_LOCAL_TREND", "LAMBDA_LONG",
    "LAMBDA_NLL_OUTER", "LAMBDA_PNL", "LAMBDA_POINT", "LAMBDA_QUANTILE", "LAMBDA_SHORT", "LAMBDA_SOFT_ECE",
    "LAMBDA_TREND_OUTER", "LAMBDA_T_PERP", "LAMBDA_VAC", "LAMBDA_VAC_OVERFLOW", "LAMBDA_VAR", "LAMBDA_VOL",
    "LAYERS", "LOOKBACK", "LOSS_NAME", "LOSS_SAFE_STD", "LOSS_WEIGHT_SCHEDULE", "LR",
    "LR_SCHEDULE_BOTH_OPTIMIZERS", "MACD_PARAM", "MACD_SETTINGS", "MAX_SEQUENCE_COUNT", "MA_SPANS",
    "META_ADJUST_BIAS", "METRICS", "MODEL_NAME", "MODEL_PATH", "MOMENTUM_CLIP_MAX", "MOMENTUM_CLIP_MIN",
    "MONITOR_MODE", "MONITOR_THRESHOLDS", "NLL_KIND", "NLL_STUDENT_DOF", "N_FOLDS", "OPTIMIZER_NAME", "PATIENCE",
    "PLUGINS_DIR", "PNL_COST_BPS", "PNL_GAMMA", "PNL_SIGMA_SOURCE", "PREFLIGHT", "PREPROCESSORS", "PROBE_EVERY",
    "PROBE_GRADIENTS", "QUOTE_CURRENCY", "REG_MOMENTUM_L2", "RESAMPLE_MINUTES", "RHO_MAX", "RSI_PERIODS",
    "SCALER_PATH", "SEED", "SEEDED_STOCHASTIC_LAYERS", "SGD_MOMENTUM", "SGD_NESTEROV", "SHUFFLE_BUFFER",
    "SIGMOID_SCALE", "SLIPPAGE_BPS", "STEP_METRICS", "STRICT_LOSS_MASKS", "SYMBOL", "TANH_SCALE", "TEST_MINUTES",
    "TRAIN_METRICS_EVERY", "TRAIN_MINUTES", "TRUNK_INPUT_NORM", "T_PERP_DIM", "USE_HUBER", "VACUUM_E_MAX",
    "VAL_FRACTION", "VAL_MINUTES", "VARIANCE_CONTEXT", "VAR_CAP", "VAR_FLOOR", "VISUALIZATION", "WEIGHT_DECAY",
    "WINDOW_MINUTES", "WINDOW_NORMALIZER", "WINDOW_SIGMA_FLOOR", "WINDOW_STEP",
})
#: Fields added after NT-407 that are meant to change every identity (field: the reason). Empty so far.
HASHED_ON_PURPOSE: Dict[str, str] = {}


def test_the_ratio_floor_and_the_window_normalizer_are_out_of_the_hash_at_their_old_values():
    cfg = Config()
    ident = pf.lr_band_identity(cfg)
    values = cfg.to_dict()
    assert pf.LR_BAND_OLD_VALUES["INDICATOR_RATIO_FLOOR"] == 0.0
    assert pf.LR_BAND_OLD_VALUES["WINDOW_NORMALIZER"] == "window_relative"
    for name in ("INDICATOR_RATIO_FLOOR", "WINDOW_NORMALIZER"):
        assert values[name] == pf.LR_BAND_OLD_VALUES[name]               # today's defaults are the old values
        without = {k: v for k, v in values.items() if k != name}
        assert pf.lr_band_identity(without) == ident, name              # absent, or at its old value: one identity
    assert pf.lr_band_identity({**values, "INDICATOR_RATIO_FLOOR": 0}) == ident     # 0 and 0.0 are one value
    others = {pf.lr_band_identity(cfg.copy(**change)) for change in
              ({"INDICATOR_RATIO_FLOOR": 1e-4}, {"INDICATOR_RATIO_FLOOR": 1e-3}, {"WINDOW_NORMALIZER": "window_sigma"},
               {"WINDOW_NORMALIZER": "per_lag_standard"})}
    assert ident not in others and len(others) == 4                    # at another value each is its own identity


def _planted(monkeypatch, name: str, default):
    """``Config.field_specs`` with one more field, as if a later item had added it."""
    real = dict(Config.field_specs())
    spec = FieldSpec(name=name, group="architecture", doc="a switch whose default is today's network",
                     unit="scaled", type=type(default).__name__, default=default)
    monkeypatch.setattr(Config, "field_specs", classmethod(lambda cls: {**real, name: spec}))


def test_a_field_added_later_at_its_old_value_keeps_the_identity_and_changes_it_at_another(monkeypatch):
    base = Config().to_dict()
    before = pf.lr_band_identity(base)                                 # before the field existed
    _planted(monkeypatch, "PLANTED_SWITCH", 0.0)
    # without a row in the table, the new field changes the identity even at the value that changes nothing (the
    # identity of v2 and of NT-329's band before this item)
    assert pf.lr_band_identity({**base, "PLANTED_SWITCH": 0.0}) != before
    monkeypatch.setitem(pf.LR_BAND_OLD_VALUES, "PLANTED_SWITCH", 0.0)
    assert pf.lr_band_identity({**base, "PLANTED_SWITCH": 0.0}) == before
    assert pf.lr_band_identity({**base, "PLANTED_SWITCH": 0}) == before
    changed = {pf.lr_band_identity({**base, "PLANTED_SWITCH": v}) for v in (0.5, 1e-9, -0.5)}
    assert before not in changed and len(changed) == 3
    assert pf.lr_band_identity({**base, "PLANTED_SWITCH": False}) != before    # a bool never equals a number


def test_a_string_valued_field_is_compared_by_equality(monkeypatch):
    base = Config().to_dict()
    before = pf.lr_band_identity(base)
    _planted(monkeypatch, "PLANTED_MODE", "off")
    monkeypatch.setitem(pf.LR_BAND_OLD_VALUES, "PLANTED_MODE", "off")
    assert pf.lr_band_identity({**base, "PLANTED_MODE": "off"}) == before
    assert pf.lr_band_identity({**base, "PLANTED_MODE": "on"}) != before
    assert pf.lr_band_identity({**base, "PLANTED_MODE": "Off"}) != before


def test_every_config_field_added_after_nt407_is_classified_for_the_band_identity():
    specs = Config.field_specs()
    new = sorted(set(specs) - FIELDS_AT_NT407)
    unclassified = [k for k in new if specs[k].group != "paths" and k not in pf.LR_BAND_EXCLUDED
                    and k not in pf.LR_BAND_OLD_VALUES and k not in HASHED_ON_PURPOSE]
    assert not unclassified, (
        f"Config field(s) {unclassified} were added after NT-407 and are in the LR-band identity, so they change the "
        f"identity of every configuration and every measured band goes silent (training/preflight.py "
        f"lr_band_identity). Classify each: add it to LR_BAND_OLD_VALUES with the default at which it keeps today's "
        f"network; or to LR_BAND_EXCLUDED if it does not change the optimisation problem at the first step; or to "
        f"HASHED_ON_PURPOSE in this file, with the reason, if every band should go silent.")
    removed = sorted(FIELDS_AT_NT407 - set(specs))
    assert not removed, (
        f"Config field(s) {removed} were removed: a field the identity hashed changes every identity when it goes, so "
        f"the measured bands go silent. Re-measure them (NT-404), then take the field(s) out of FIELDS_AT_NT407.")


def test_the_old_values_agree_with_the_stored_config_fill_and_today_s_defaults():
    """A value in the table is the field's old behaviour. While the default never changed it is the default; once it
    changes, the old value is the field's row in STORED_CONFIG_FILL (the definition of done), and the table keeps it."""
    specs = Config.field_specs()
    for name, old in pf.LR_BAND_OLD_VALUES.items():
        assert name in specs and specs[name].group != "paths" and name not in pf.LR_BAND_EXCLUDED, name
        expected = STORED_CONFIG_FILL.get(name, specs[name].default)
        assert pf._at_old_value(name, expected), (name, old, expected)


@pytest.mark.parametrize("value,old,expected", [
    (0, 0.0, True), (0.0, 0.0, True), (-0.0, 0.0, True), (1e-12, 0.0, False), (False, 0.0, False), (True, 1.0, False),
    (True, True, True), (0, False, False), ("window_relative", "window_relative", True), ("x", "y", False),
    (None, 0.0, False),
])
def test_the_old_value_comparison(monkeypatch, value, old, expected):
    monkeypatch.setitem(pf.LR_BAND_OLD_VALUES, "PLANTED", old)
    assert pf._at_old_value("PLANTED", value) is expected
    assert pf._at_old_value("NOT_IN_THE_TABLE", value) is False
