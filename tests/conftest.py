"""Shared pytest configuration and fixtures.

A bare ``pytest`` from the repository root works because ``pyproject.toml`` sets
``pythonpath = ["src", "."]``; no test module should touch ``sys.path``.

Markers (declared in pyproject.toml):
  tf        auto-applied to every test that reaches tensorflow (NT-131: tests/tf_free.py has the rule and the check
            that fails when the rule misses a test)
  slow      trains a model / takes more than ~30 s
  gpu       needs a GPU; never selected in CI
  data      needs the bundled binance_btcusdt_1min_ccxt.csv (skipped if absent)
  notebook  needs ipywidgets / IPython
"""
from __future__ import annotations

import functools
import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests import tf_free as _tf_free
from tests.pre_d073 import PRE_D073

# NT-131: NT_BLOCK_TF=1 makes TensorFlow look uninstalled in this process (the TF-free health tier, locally).
if _tf_free.block_requested():
    _tf_free.block_tensorflow()

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_CSV = REPO_ROOT / "binance_btcusdt_1min_ccxt.csv"

# Environment that must be in place before TensorFlow is imported anywhere.
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# NT-325: the training preflight's knob census runs in CPU subprocesses (about 25 s cold); the suite skips it (the
# preflight still runs its effective-configuration check in every training test, and records "skipped").
# tests/test_preflight*.py switch it back on for themselves.
os.environ.setdefault("NT_PREFLIGHT_CENSUS", "skip")
# NT-329, NT-404: the preflight's LR-band check reads a fixed placeholder band file in the suite, so no test changes
# when a measured band file ships (configs/lr_bands_v2.yaml since NT-404); tests/test_preflight_lr_band.py reads the
# shipped files directly.
os.environ.setdefault("NT_LR_BANDS", str(Path(__file__).resolve().parent / "fixtures" / "lr_bands_placeholder.yaml"))
if os.environ.get("NEURAL_TRADE_FORCE_CPU") == "1":  # set by CI; opt-in locally
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

_TF_IMPORT_RE = re.compile(r"^\s*(?:import tensorflow\b|from tensorflow\b)", re.MULTILINE)
_TF_AVAILABLE = importlib.util.find_spec("tensorflow") is not None

# D-067: the desk's NiceGUI tests use its `user` fixture; the plugin exists only where the desk extra is installed.
if importlib.util.find_spec("nicegui"):
    pytest_plugins = ["nicegui.testing.user_plugin"]


def _machine_gate():
    """scripts/machine_gate.py (stdlib only), loaded by path once."""
    import importlib.util as _ilu
    import sys as _sys

    mod = _sys.modules.get("machine_gate")
    if mod is None:
        path = REPO_ROOT / "scripts" / "machine_gate.py"
        if not path.is_file():
            return None
        spec = _ilu.spec_from_file_location("machine_gate", path)
        mod = _ilu.module_from_spec(spec)
        _sys.modules["machine_gate"] = mod
        spec.loader.exec_module(mod)
    return mod


def pytest_configure(config):
    """NT-169 (D-048): a full suite on this machine (no test file, node or sub-folder argument, no -k) takes the suite
    lock and waits for it, printing who holds it, then for the machine gate. A targeted run, an xdist worker, CI and
    Linux skip it, and only Windows (or ``NT_SUITE_LOCK=force``) loads the gate at all. ``NT_SUITE_LOCK=off`` turns it
    off, ``lock`` keeps the lock without the machine gate (scripts/machine_gate.py, RUNBOOK "Tests")."""
    if hasattr(config, "workerinput"):
        return
    want = os.environ.get("NT_SUITE_LOCK", "").lower()
    if os.name != "nt" and not want.startswith("force"):
        return
    gate = _machine_gate()
    if gate is None:
        sys.stderr.write("suite lock: scripts/machine_gate.py is missing in this checkout; no suite lock taken\n")
        return
    config._nt_suite_lock = gate.pytest_suite_lock(config)


def pytest_unconfigure(config):
    lock = getattr(config, "_nt_suite_lock", None)
    if lock is not None:
        lock.release()
        config._nt_suite_lock = None


@functools.lru_cache(maxsize=None)
def _module_imports_tensorflow(path: str) -> bool:
    try:
        return bool(_TF_IMPORT_RE.search(Path(path).read_text(encoding="utf-8", errors="ignore")))
    except OSError:
        return False


def pytest_ignore_collect(collection_path, config):
    """Without TensorFlow installed, skip collecting modules that import it.

    This is what lets ``pytest -m "not tf"`` run cleanly on a machine without TF
    instead of failing at collection.
    """
    if _TF_AVAILABLE:
        return None
    p = Path(str(collection_path))
    if p.suffix == ".py" and _tf_free.module_file_needs_tf(str(p)):
        return True
    return None


def pytest_collection_modifyitems(config, items):
    """Auto-mark ``tf`` tests and skip ``data`` tests when the CSV is missing."""
    for item in items:
        if "tf" not in item.keywords and _tf_free.item_needs_tf(item):
            item.add_marker(pytest.mark.tf)
        if "data" in item.keywords and not BUNDLED_CSV.exists():
            item.add_marker(pytest.mark.skip(reason=f"{BUNDLED_CSV.name} is not present"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """NT-131: where TensorFlow is absent (or blocked), a failure because a test reached it names the cause."""
    outcome = yield
    report = outcome.get_result()
    if report.failed and not _TF_AVAILABLE and call.excinfo is not None and _tf_free.is_blocked_error(call.excinfo.value):
        report.sections.append(("NT-131 tf marker", _tf_free.BLOCKED_HINT))


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def tf():
    """Import TensorFlow lazily; tests that need it skip cleanly when it is absent."""
    return pytest.importorskip("tensorflow")


@pytest.fixture
def make_loss_model(tf):
    """Factory for a ``CustomTrainModel`` that can evaluate the loss functions.

    In production ``CustomTrainModel`` is always built as a *functional* Keras model
    (``inputs=base.inputs, outputs=base.outputs``). The first time that happens Keras
    permanently rewrites the class's bases to include ``Functional``
    (``keras.engine.functional.inject_functional_model_class``), after which the bare
    ``CustomTrainModel(base_model=None, ...)`` form raises

        TypeError: Functional.__init__() missing 2 required positional arguments

    That makes any test using the bare form pass alone and fail inside a suite that
    trains anything first - a pure test-ordering artefact. Building the tiny functional
    graph below keeps these tests order-independent and matches production construction.
    The graph is never called; the loss tests pass the nine heads in explicitly.
    """
    from neural_trade.core.config import Config
    from neural_trade.training.custom_model import CustomTrainModel

    def _factory(pred_scale=261.0, pred_mean=3.2, *, config=None, lookback=60, **kwargs):
        inp = tf.keras.Input(shape=(lookback,), name="close_window")
        outs = [tf.keras.layers.Dense(1, name=f"head_{i}")(inp) for i in range(10)]
        base = tf.keras.Model(inp, outs, name="tiny_base")
        return CustomTrainModel(
            base_model=base, pred_scale=pred_scale, pred_mean=pred_mean,
            config=config if config is not None else Config(),
            inputs=base.inputs, outputs=base.outputs, **kwargs,
        )

    return _factory


@pytest.fixture(scope="session")
def realistic_scales() -> dict:
    """The scale regime the production data actually has.

    ``pred_scale``/``pred_mean`` are the std/mean of the raw training deltas
    (model.py: pred_scale = np.std(y_train)); ``last_close`` is a 2025 BTC price.
    ``tests/test_losses.py`` uses pred_scale=1, last_close=1 — the one parameterisation
    under which the trend-loss saturation bug is invisible.
    """
    return {"pred_scale": 261.0, "pred_mean": 3.2, "last_close": 110_000.0}


@pytest.fixture(scope="session")
def synthetic_close() -> np.ndarray:
    """A seeded geometric random walk: 3,000 one-minute closes around 110,000 with ~8 bps minute vol."""
    rng = np.random.default_rng(0)
    log_returns = rng.normal(0.0, 8e-4, size=3_000)
    return (110_000.0 * np.exp(np.cumsum(log_returns))).astype(np.float32)


@pytest.fixture(scope="session")
def synthetic_bars(synthetic_close: np.ndarray) -> pd.DataFrame:
    """OHLCV bars derived from ``synthetic_close`` in the bundled CSV's column layout."""
    rng = np.random.default_rng(1)
    close = synthetic_close.astype(np.float64)
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 15.0, size=close.shape[0]))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.gamma(shape=2.0, scale=20.0, size=close.shape[0])
    timestamps = pd.date_range("2025-10-11 02:30:00", periods=close.shape[0], freq="1min", tz="UTC")
    return pd.DataFrame(
        {"datetime": timestamps, "open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


@pytest.fixture(scope="session")
def real_slice() -> pd.DataFrame:
    """First 5,000 rows of the bundled Binance CSV (mark the consuming test ``data``)."""
    if not BUNDLED_CSV.exists():
        pytest.skip(f"{BUNDLED_CSV.name} is not present")
    return pd.read_csv(BUNDLED_CSV, nrows=5_000)


@pytest.fixture
def tiny_config(tf):
    """A ``Config`` sized for smoke tests. Requires TensorFlow (the smoke tests build models)."""
    from neural_trade.core.config import Config

    cfg = Config()
    cfg.EPOCHS = 1
    cfg.BATCH_SIZE = 16
    cfg.MAX_SEQUENCE_COUNT = 600
    cfg.PATIENCE = 1
    cfg.EARLY = 1
    cfg.validate()
    return cfg


@pytest.fixture
def tiny_close_only_config(tiny_config):
    """``tiny_config``, further shrunk to one close-only instance per indicator family (NT-109): the
    default OHLCV/14-family catalogue (D-047) costs real wall time a test pays for nothing unless its
    assertions are actually about family count or channel wiring (``INPUT_SERIES``). Keeps
    ``tiny_config``'s ``MAX_SEQUENCE_COUNT`` (600): the purged split (gap 80, N_FOLDS 5) needs that
    much to leave a non-empty train block, independent of family count. Every registry still gets
    queried (Indicators included: ``INDICATOR_FAMILIES = {}`` still runs the four close-only families -
    ma / macd / rsi / bb - one instance each, not zero)."""
    cfg = tiny_config
    cfg.INPUT_SERIES = ["close"]
    # NT-323 (D-073): the close-only, small-family net is the pre-D-073 network (the variance context needs a
    # multi-series input); a test whose subject is one of the six hygiene defaults sets it explicitly
    for key, value in PRE_D073.items():
        setattr(cfg, key, value)
    cfg.INDICATOR_FAMILIES = {}
    cfg.MA_SPANS = [5]
    cfg.MACD_SETTINGS = [{"fast": 12, "slow": 26, "signal": 9}]
    cfg.RSI_PERIODS = [14]
    cfg.BB_PERIODS = [20]
    cfg.validate()
    return cfg


@pytest.fixture
def run_eagerly(tf):
    """Force every ``tf.function`` (``Model.fit``'s compiled ``train_step``/``test_step`` included) to
    execute eagerly for one test (NT-109). Profiling a real training smoke test showed the cost this
    item is about is almost entirely the ONE-OFF graph trace of the backward pass (physics loss terms
    and gradient routing; the forward pass alone traces in well under a second) - about 10-20s on this
    machine, independent of the indicator family count or ``INPUT_SERIES`` width, so shrinking those
    alone (:func:`tiny_close_only_config`) cannot get a real training test under 10s. Eager execution
    skips that trace and runs each op directly: slower per step, negligible for the few steps/epochs a
    smoke test needs. Numerically identical to the compiled path (same ops; ``TF_DETERMINISTIC_OPS``
    still applies in eager mode). Restores whatever the setting was before, so it never leaks into
    another test."""
    import tensorflow as tf

    previous = tf.config.functions_run_eagerly()
    tf.config.run_functions_eagerly(True)
    yield
    tf.config.run_functions_eagerly(previous)

# ---------------------------------------------------------------------------- dashboards (no TensorFlow)
VIZ_HORIZONS = ("h0", "h1", "h2")


@pytest.fixture(scope="session")
def viz_frame():
    from neural_trade.evaluation.frame import PredictionFrame

    rng = np.random.default_rng(0)
    n = 3000
    sigma = rng.uniform(60, 240, (n, 3))
    signal = rng.normal(0, 1, (n, 3))
    y = 0.2 * signal * sigma + rng.normal(0, 1, (n, 3)) * sigma       # a weak, real edge
    p = 1 / (1 + np.exp(-0.4 * signal))
    pred_scale = 100.0
    lo_hi = {h: (0.3 * signal[:, i] * sigma[:, i] - 1.645 * sigma[:, i],
                 0.3 * signal[:, i] * sigma[:, i] + 1.645 * sigma[:, i]) for i, h in enumerate(VIZ_HORIZONS)}
    return PredictionFrame(
        y=y, last_close=np.full(n, 100_000.0),
        delta={h: 0.3 * signal[:, i] * sigma[:, i] for i, h in enumerate(VIZ_HORIZONS)},
        direction_prob={h: p[:, i] for i, h in enumerate(VIZ_HORIZONS)},
        variance_scaled={h: (sigma[:, i] / pred_scale) ** 2 for i, h in enumerate(VIZ_HORIZONS)},
        pred_scale=pred_scale, direction_prob_calibrated={h: 0.5 + 0.8 * (p[:, i] - 0.5) for i, h in enumerate(VIZ_HORIZONS)},
        intervals=lo_hi)


@pytest.fixture(scope="session")
def viz_config():
    from neural_trade.core.config import Config

    return Config(EPOCHS=6, EARLY=3)


@pytest.fixture(scope="session")
def viz_history():
    """A factory: viz_history(n=6, full=True) -> epoch rows with the keys the trainer logs."""
    return _viz_history


def _viz_history(n=6, *, full=True):
    rng = np.random.default_rng(1)
    rows = []
    for e in range(n):
        r = {"epoch": e, "loss": 7 - 0.2 * e, "val_loss": 6 - 0.1 * e + 0.05 * rng.normal(), "seconds": 20.0}
        if full:
            for pre in ("", "val_"):
                for k in ("point_loss", "trend_loss", "dir_loss", "nll_loss", "crps_loss", "soft_ece_loss",
                          "t_perp_loss", "casimir_loss", "hd_loss"):
                    r[pre + k] = float(rng.uniform(0.01, 1))
            for h in VIZ_HORIZONS:
                for pre in ("train_", "val_"):
                    for k in ("dir_mcc", "gauss_dir_mcc", "dir_bal_acc", "dir_ece"):
                        r[f"{pre}{k}_{h}"] = float(rng.uniform(0, 0.6))
                r[f"val_pred_up_rate_{h}"], r[f"val_true_up_rate_{h}"] = 0.48, 0.5
                r[f"val_pit_ks_{h}"], r[f"pit_ks_{h}"] = 0.1, 0.05
            r.update(lr=1e-3 if e < 4 else 5e-4, lr_indicator=5e-3, grad_global_norm=8.0, nonfinite_grad_steps=0.0)
        rows.append(r)
    return rows


@pytest.fixture(scope="session")
def viz_backtest(viz_frame):
    from neural_trade.strategy import Bars, SignalFrame, backtest, build_backtest_config, build_strategy

    rng = np.random.default_rng(2)
    close = 100_000 * np.exp(np.cumsum(rng.normal(0, 8e-4, len(viz_frame))))
    bars = Bars.from_close(close)
    import copy
    fr = copy.deepcopy(viz_frame)
    fr.last_close = close
    sig = SignalFrame.build(fr, 1.0)
    strat = build_strategy("calibrated_quantile", None, calibration=sig)
    # BacktestConfig's own default cost is 0 (D-044); this fixture keeps the pre-D-044 13 bps
    # profile explicitly so the many visualization tests built on it (cost drag panels, drawdown
    # ranges, break-even lines) keep pinning their existing behaviour.
    res = backtest(sig, bars, strat, build_backtest_config(
        {"random_seeds": 0, "fee_bps": 10.0, "half_spread_bps": 1.0, "slippage_bps": 2.0}))
    assert res.summary["n_trades"] > 5
    return res, bars, sig, strat
