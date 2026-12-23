"""NT-128: the scoring golden tier (``scripts/golden_run.py --tier scoring``) - no training, no TensorFlow.

The record ``tests/fixtures/golden_scoring.npz`` pins the scoring path's numbers on the bundled file: the calibration
pipeline's temperatures, betas and conformal quantiles, the served frame, ``EvalReport.flat()`` and every registered
strategy's trades, net Sharpe, drawdown, return and random-null percentiles. Re-record it (one command, seconds) after
a change that moves scoring numbers on purpose:

    python scripts/golden_run.py record tests/fixtures/golden_scoring.npz --tier scoring

The verify runs in a subprocess where TensorFlow cannot be imported (``None`` in ``sys.modules``), so a module on the
scoring path that starts importing it fails here. The mutation tests (slow) copy ``src/`` to a temporary tree, change
one line, and check that verify exits 1 and names the moved keys.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "golden_run.py"
RECORD = REPO / "tests" / "fixtures" / "golden_scoring.npz"
CSV = REPO / "binance_btcusdt_1min_ccxt.csv"

pytestmark = pytest.mark.data

# Runs golden_run.py with every TensorFlow module made unimportable (the way "not installed" looks to Python).
_RUNNER = ("import runpy, sys\n"
           "for n in ('tensorflow', 'keras', 'tensorboard'):\n"
           "    sys.modules[n] = None\n"
           "sys.argv = [sys.argv[1]] + sys.argv[2:]\n"
           "runpy.run_path(sys.argv[0], run_name='__main__')\n")


def _verify(src: Path, repo: Path):
    env = dict(os.environ, PYTHONPATH=str(src), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, "-c", _RUNNER, str(SCRIPT), "verify", str(RECORD), "--repo", str(repo)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)
    lines = proc.stdout.strip().splitlines()
    verdict = json.loads(lines[-1]) if lines and lines[-1].startswith("{") else None
    return proc, verdict


def test_the_record_is_small_and_names_its_tier():
    assert RECORD.stat().st_size < 1_000_000
    with np.load(RECORD) as z:
        assert str(z["_tier"]) == "scoring"
        keys = set(z.files)
    for h in ("h0", "h1", "h2"):
        assert {f"temperature/{h}", f"delta_scale/{h}", f"conformal_q90/{h}"} <= keys
    assert "strategy/calibrated_quantile/n_trades" in keys and "strategy/calibrated_quantile/trades" in keys
    assert "strategy/calibrated_quantile/null_percentile_sharpe_net" in keys
    assert any(k.startswith("report/h1/variance/") for k in keys)


def test_the_scoring_path_reproduces_its_record_without_tensorflow():
    proc, verdict = _verify(REPO / "src", REPO)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    assert verdict == {"golden_equal": True, "n_fail": 0, "n_missing": 0}
    assert "tier scoring" in proc.stdout


# one line each: (file under src/neural_trade, old text, new text, a key prefix that must fail)
MUTANTS = {
    "sharpe_x1.001": ("strategy/performance.py", '"sharpe_net": sharpe(bar_returns_net, periods_per_year),',
                      '"sharpe_net": 1.001 * sharpe(bar_returns_net, periods_per_year),', "strategy/"),
    "delta_scale_x1.01": ("calibration/pipeline.py",
                          "self.delta_scale[h] = float(np.clip(np.dot(y[:, i], d) / dd, 0.0, 1.0)) if dd > 0 else 0.0",
                          "self.delta_scale[h] = 1.01 * float(np.clip(np.dot(y[:, i], d) / dd, 0.0, 1.0)) if dd > 0 "
                          "else 0.0", "delta_scale/"),
    "exit_fill_one_bar_late": ("strategy/backtest.py", "close_position(t, o, pending_exit)",
                               "close_position(t, bars.open[min(t + 1, n - 1)], pending_exit)", "strategy/"),
    "conformal_rank_minus_one": ("calibration/conformal.py", "idx = min(idx, N) - 1  # clamp",
                                 "idx = min(idx, N) - 2  # clamp", "calibrated/interval_"),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_verify_fails_on_a_mutant(name, tmp_path):
    rel, old, new, prefix = MUTANTS[name]
    src = tmp_path / "src"
    shutil.copytree(REPO / "src", src, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    path = src / "neural_trade" / rel
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"the mutant's anchor text is not unique in {rel}"
    path.write_text(text.replace(old, new), encoding="utf-8")
    shutil.copy(CSV, tmp_path / CSV.name)
    proc, verdict = _verify(src, tmp_path)
    assert proc.returncode == 1, proc.stdout[-4000:] + proc.stderr[-4000:]
    assert verdict is not None and verdict["golden_equal"] is False and verdict["n_fail"] > 0
    failed = [ln.split()[1] for ln in proc.stdout.splitlines() if ln.strip().startswith("FAIL ")]
    assert any(k.startswith(prefix) for k in failed), failed
