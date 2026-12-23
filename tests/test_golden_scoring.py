"""NT-128: the scoring golden tier (``scripts/golden_run.py --tier scoring``) - no training, no TensorFlow.

The record ``tests/fixtures/golden_scoring.npz`` pins the scoring path's numbers on the bundled file: the calibration
pipeline's temperatures, betas and conformal quantiles, the served frame, ``EvalReport.flat()`` and every registered
strategy's trades, net Sharpe, drawdown, return and random-null percentiles. Re-record it (one command, seconds) after
a change that moves scoring numbers on purpose:

    python scripts/golden_run.py record tests/fixtures/golden_scoring.npz --tier scoring

The verify runs in a subprocess where TensorFlow cannot be imported (``None`` in ``sys.modules``), so a module on the
scoring path that starts importing it fails here. The mutation tests (slow) copy ``src/`` to a temporary tree, change
one line, and check that verify exits 1 and names the moved keys.

NT-470 added, under new key prefixes beside the NT-128 keys: ``book0/`` and ``book10/`` (every strategy's whole summary,
whole random null and every fill, the exposure strategies' included, at cost 0 and at 10 bps per side with slippage),
``tie/`` (stops and targets reached in one bar, under both tie rules), ``scored/`` (``score_result`` itself) and
``edge/`` (NaN predictions, beta 0, the temperature at its bounds, two horizons). The verify here is ``--strict``: a key
the code produces that the record lacks fails. **When a change adds a key** (a report field, a strategy): check that
every old key is still equal (the same verify without ``--strict``), then re-record and commit the file.
"""
from __future__ import annotations

import importlib.util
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
    proc = subprocess.run([sys.executable, "-c", _RUNNER, str(SCRIPT), "verify", str(RECORD), "--repo", str(repo),
                           "--strict"],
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
    assert verdict == {"golden_equal": True, "n_fail": 0, "n_missing": 0, "n_extra": 0}
    assert "tier scoring" in proc.stdout


def _golden_module():
    """scripts/golden_run.py as a module (it sets a few environment variables on import: put them back)."""
    saved = dict(os.environ)
    try:
        spec = importlib.util.spec_from_file_location("golden_run_nt470", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return mod


@pytest.fixture(scope="module")
def record():
    g = _golden_module()
    with np.load(RECORD) as z:
        raw = {k: z[k] for k in z.files}
    return g, raw, g.unpack(raw)


def test_the_nt128_keys_are_stored_as_they_were(record):
    _, raw, _ = record
    old = [k for k in raw if k.split("/")[0] in ("calibrated", "conformal_q90", "delta_scale", "report", "signals",
                                                  "strategy", "temperature")]
    assert len(old) >= 382 and not any("#" in k for k in old)


def test_the_record_holds_a_second_book_with_costs_and_every_fill(record):
    """NT-470 (2): every strategy at 10 bps per side with slippage, and the exposure strategies' fills."""
    g, _, rec = record
    names = sorted({k.split("/")[1] for k in rec if k.startswith("strategy/")})
    assert len(names) >= 15
    for name in names:
        for book in ("book0", "book10"):
            assert f"{book}/{name}/summary/sharpe_net" in rec and f"{book}/{name}/null/n_seeds" in rec, (book, name)
    assert sum(g.BOOK10_COSTS.values()) == 10.0 and all(v > 0 for v in g.BOOK10_COSTS.values())
    assert rec["book0/calibrated_quantile/summary/fees_paid"][0] == 0.0
    assert rec["book10/calibrated_quantile/summary/fees_paid"][0] > 0.0
    for name in ("net_edge_kelly", "vol_target"):           # the exposure strategies: no trades, every fill
        for book in ("book0", "book10"):
            fills = rec[f"{book}/{name}/fills"]
            assert fills.ndim == 2 and fills.shape[0] > 0 and fills.shape[1] == 8
    assert rec["book10/calibrated_quantile/trades"].shape[1] == 11


def test_the_record_holds_same_bar_ties(record):
    _, _, rec = record
    assert rec["tie/sl_first/n_both"][0] > 0 and rec["tie/tp_first/n_both"][0] > 0
    assert not np.array_equal(rec["tie/sl_first/exit_reasons"], rec["tie/tp_first/exit_reasons"])


def test_the_record_holds_the_edge_states(record):
    """NT-470 (3): what the code does today on NaN heads, beta 0, a temperature at its bounds and two horizons."""
    g, _, rec = record
    assert str(rec["edge/nan/report_error"]).startswith("ValueError: Input contains NaN")
    assert "edge/nan/strategy/calibrated_quantile/n_trades" in rec
    assert all(rec[f"edge/beta0/delta_scale/{h}"][0] == 0.0 for h in ("h0", "h1", "h2"))
    assert rec["edge/beta0/report/h1/delta/mean_pred"][0] == 0.0
    assert rec["edge/tbound/temperature/h0"][0] == pytest.approx(1e-2)
    assert rec["edge/tbound/temperature/h1"][0] == pytest.approx(1e3)
    assert {str(rec[f"edge/tbound/direction_signal/{h}"]) for h in ("h0", "h1", "h2")} == {"none"}
    assert rec["edge/tbound/strategy/calibrated_quantile/n_trades"][0] == 0.0
    assert list(rec["edge/h2/horizon_steps"]) == [10.0, 20.0]
    assert "edge/h2/report/h1/direction/auc" in rec and not any(k.startswith("edge/h2/report/h2/") for k in rec)


def test_the_record_holds_score_result_itself(record):
    _, _, rec = record
    scored = [k for k in rec if k.startswith("scored/")]
    assert len(scored) > 100 and "scored/error" not in rec
    assert "scored/backtest/random_same_freq/percentile_sharpe_net" in rec


def test_strict_verify_fails_on_a_new_key_and_text_compares_exactly():
    """NT-470 (5): a key that the run makes and the record lacks fails a strict verify; the text keys compare
    exactly; pack and unpack are inverse."""
    g = _golden_module()
    ref = {"a/x": np.asarray([1.0]), "edge/c/state": np.asarray("ok")}
    out = dict(ref, **{"a/y": np.asarray([2.0])})
    assert g.compare(ref, out, atol=1e-6, rtol=1e-5)[0]["golden_equal"] is True
    verdict, lines = g.compare(ref, out, atol=1e-6, rtol=1e-5, strict=True)
    assert verdict == {"golden_equal": False, "n_fail": 0, "n_missing": 0, "n_extra": 1} and "'a/y'" in lines[0]
    verdict, _ = g.compare(ref, dict(ref, **{"edge/c/state": np.asarray("none")}), atol=1e-6, rtol=1e-5, strict=True)
    assert verdict["n_fail"] == 1
    assert g.compare(ref, dict(ref, **{"edge/c/state": np.asarray([0.0])}), atol=1e-6, rtol=1e-5)[0]["n_fail"] == 1
    big = {"book10/s/summary/a": np.asarray([1.5]), "book10/s/summary/b": np.asarray([np.nan]),
           "book10/s/trades": np.zeros((2, 11)), "report/h0/x": np.asarray([3.0]), "edge/c/state": np.asarray("ok")}
    packed = g.pack(big)
    assert "book10/s/summary/#packed" in packed and "report/h0/x" in packed and "book10/s/trades" in packed
    back = g.unpack(packed)
    assert sorted(back) == sorted(big)
    assert g.compare(big, back, atol=0.0, rtol=0.0, strict=True)[0]["golden_equal"] is True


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
    # NT-470: the four faults that passed the NT-128 record (QA of NT-128, B2, B5, B6, N4)
    "tiebreak_flipped": ("strategy/backtest.py", 'cfg.same_bar_tiebreak == "tp_first", cfg.mark_to_market_at_end',
                         'cfg.same_bar_tiebreak != "tp_first", cfg.mark_to_market_at_end', "tie/"),
    "fee_x2": ("strategy/backtest.py", "entry_fee = fee * notional", "entry_fee = 2 * fee * notional", "book10/"),
    "slippage_sign_flipped": ("strategy/backtest.py", "exit_fill = mid * (1 - pos.sign * slip)",
                              "exit_fill = mid * (1 + pos.sign * slip)", "book10/"),
    "null_size_fixed_at_1": ("strategy/backtest.py", "    size = _mean_fill_size(result)\n", "    size = 1.0\n",
                             "book10/"),
    # NT-470: faults in the new cases
    "half_spread_dropped": ("strategy/backtest.py", "return (self.half_spread_bps + self.slippage_bps) / 1e4",
                            "return self.slippage_bps / 1e4", "book10/"),
    "exposure_fill_price_sign": ("strategy/backtest.py", '"fill": float(mid * (1 + np.sign(dq) * slip))',
                                 '"fill": float(mid * (1 - np.sign(dq) * slip))', "book10/vol_target/fills"),
    "temperature_bound_missed": ("calibration/temperature_scaling.py", "if lt <= lo + _BOUND_TOL:", "if lt < lo:",
                                 "edge/tbound/"),
    "beta_not_clipped_at_0": ("calibration/pipeline.py",
                              "self.delta_scale[h] = float(np.clip(np.dot(y[:, i], d) / dd, 0.0, 1.0)) if dd > 0 else 0.0",
                              "self.delta_scale[h] = float(np.clip(np.dot(y[:, i], d) / dd, -1.0, 1.0)) if dd > 0 else 0.0",
                              "edge/beta0/"),
    "primary_horizon_of_two": ("core/horizons.py", "return n // 2", "return (n - 1) // 2", "edge/h2/"),
    "from_result_serves_raw_delta": ("evaluation/frame.py", 'delta = cal.get("delta") or preds["delta"]',
                                     'delta = preds["delta"]', "scored/"),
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
