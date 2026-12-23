"""NT-129 / NT-170 mutant run: each mutant is applied to a scratch copy of src/ and tests/ and the numpy-only
tests named for it are run; a mutant is killed when those tests fail.

Usage: python mutants.py <worktree> <scratch dir> [name ...]
NT129_STUB_PATH, when set, is put first on the tests' PYTHONPATH (a tensorflow stand-in, so that these numpy-only
tests run without loading TensorFlow while the machine's memory gate is closed).
Writes <scratch dir>/results.txt (one line per mutant) and prints the table.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PERF = "src/neural_trade/strategy/performance.py"
ENGINE = "src/neural_trade/strategy/backtest.py"
REPORT = "src/neural_trade/evaluation/report.py"
STRAT = "src/neural_trade/strategy/strategies.py"

T_PERF = ["tests/test_performance.py", "tests/test_trade_info.py"]
# the one engine-file test that needs a real TensorFlow (it runs the gate script on a stored run) is left out
T_ENGINE = ["tests/test_backtest.py", "tests/test_backtest_rules.py",
            "--deselect", "tests/test_backtest.py::test_backtest_gate_sets_bar_minutes_from_the_run_overrides"]
T_REPORT = ["tests/test_eval_metrics.py", "-k", "nll or variance_block or crps"]
T_LIB = ["tests/test_trade_info.py"]

# (name, file, old, new, occurrence (0-based), tests)
MUTANTS = [
    # performance.py
    ("P01 sharpe ddof 1", PERF, "sd = r.std()", "sd = r.std(ddof=1)", 0, T_PERF),
    ("P02 sharpe NaN when flat", PERF, "math.sqrt(periods_per_year)) if sd > 0 else 0.0",
     "math.sqrt(periods_per_year)) if sd > 0 else float('nan')", 0, T_PERF),
    ("P03 sharpe annualised by ppy, not sqrt", PERF, "r.mean() / sd * math.sqrt(periods_per_year)",
     "r.mean() / sd * periods_per_year", 0, T_PERF),
    ("P04 sortino downside over the losing bars only", PERF, "np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))",
     "np.sqrt(np.mean(r[r < 0] ** 2))", 0, T_PERF),
    ("P05 sortino not annualised", PERF, "r.mean() / downside * math.sqrt(periods_per_year)",
     "r.mean() / downside", 0, T_PERF),
    ("P06 drawdown over the trough", PERF, "(peak - e) / peak", "(peak - e) / e", 0, T_PERF),
    ("P07 drawdown from the first value", PERF, "peak = np.maximum.accumulate(e)", "peak = np.full_like(e, e[0])",
     0, T_PERF),
    ("P08 profit factor NaN without losses", PERF, 'return float("inf") if gains > 0 else float("nan")',
     'return float("nan")', 0, T_PERF),
    ("P09 profit factor zero trade counted as loss", PERF, "-p[p < 0].sum()", "-p[p <= 0].sum()", 0, T_PERF),
    ("P10 avg_loss excludes the zero trade", PERF, "net[net <= 0].mean()) if (net <= 0).any()",
     "net[net < 0].mean()) if (net < 0).any()", 0, T_PERF),
    ("P11 hit rate counts the zero trade", PERF, "np.mean([p > 0 for p in net])", "np.mean([p >= 0 for p in net])",
     0, T_PERF),
    ("P12 turnover one side", PERF, "sum(2 * t.notional for t in trades)", "sum(t.notional for t in trades)", 0,
     T_PERF),
    ("P13 avg hold off by one", PERF, "np.mean([t.bars_held for t in trades])",
     "np.mean([t.bars_held + 1 for t in trades])", 0, T_PERF),
    ("P14 traded notional ignores the side", PERF, "total += 2.0 * t.notional + sign * t.gross_pnl",
     "total += 2.0 * t.notional + t.gross_pnl", 0, T_PERF),
    # backtest.py: fills, the short side, the null
    ("E01 short stop read on the low", ENGINE, "sl_hit = pos.sl is not None and h >= pos.sl",
     "sl_hit = pos.sl is not None and lo >= pos.sl", 0, T_ENGINE),
    ("E02 short target read on the high", ENGINE, "tp_hit = pos.tp is not None and lo <= pos.tp",
     "tp_hit = pos.tp is not None and h <= pos.tp", 0, T_ENGINE),
    ("E03 short stop exit at the open", ENGINE, "min(pos.sl, o) if up else max(pos.sl, o)",
     "min(pos.sl, o) if up else o", 0, T_ENGINE),
    ("E04 short stop exit at max(sl, o) -> sl (equivalent after NT-150?)", ENGINE,
     "min(pos.sl, o) if up else max(pos.sl, o)", "min(pos.sl, o) if up else pos.sl", 0, T_ENGINE),
    ("E05 short gap at the stop strict", ENGINE, "(o <= pos.sl if up else o >= pos.sl)",
     "(o <= pos.sl if up else o > pos.sl)", 0, T_ENGINE),
    ("E06 short gap through the target strict", ENGINE, "(o >= pos.tp if up else o <= pos.tp)",
     "(o >= pos.tp if up else o < pos.tp)", 0, T_ENGINE),
    ("E07 exit fill spread sign", ENGINE, "exit_fill = mid * (1 - pos.sign * slip)",
     "exit_fill = mid * (1 + pos.sign * slip)", 0, T_ENGINE),
    ("E08 entry fill spread sign", ENGINE, "o * (1 + sign * slip)", "o * (1 - sign * slip)", 0, T_ENGINE),
    ("E09 offset levels subtracted", ENGINE, "return float(base + value) if is_offset",
     "return float(base - value) if is_offset", 0, T_ENGINE),
    ("E10 tiebreak inverted", ENGINE, "tp_hit = tp_first\n", "tp_hit = not tp_first\n", 0, T_ENGINE),
    ("E11 gross P&L ignores the side", ENGINE, "gross = pos.sign * pos.qty * (mid - pos.entry_mid)",
     "gross = pos.qty * (mid - pos.entry_mid)", 0, T_ENGINE),
    ("E12 exit costs on the entry mid", ENGINE, "exit_costs = pos.qty * mid * slip + exit_fee",
     "exit_costs = pos.qty * pos.entry_mid * slip + exit_fee", 0, T_ENGINE),
    ("E13 null percentile direction (total return)", ENGINE, 'np.mean(rets < result.summary["total_return"])',
     'np.mean(rets > result.summary["total_return"])', 1, T_ENGINE),
    ("E14 null percentile direction (Sharpe)", ENGINE, 'np.mean(sharpes < result.summary["sharpe_net"])',
     'np.mean(sharpes > result.summary["sharpe_net"])', 1, T_ENGINE),
    ("E15 null percentile counts ties", ENGINE, "np.mean(grosses < gross)", "np.mean(grosses <= gross)", 1, T_ENGINE),
    # report.py: the variance block
    ("R01 nll log of sigma, not sigma^2", REPORT, "0.5 * np.log(2 * math.pi * s ** 2)",
     "0.5 * np.log(2 * math.pi * s)", 0, T_REPORT),
    ("R02 nll without the 1/2 of the square", REPORT, "(y - mu) ** 2 / (2 * s ** 2)", "(y - mu) ** 2 / (s ** 2)", 0,
     T_REPORT),
    ("R03 nll sigma floor 1e-6", REPORT, "s = np.maximum(sigma, 1e-12)", "s = np.maximum(sigma, 1e-6)", 1, T_REPORT),
    ("R04 coverage lower edge strict", REPORT, "(y >= lo) & (y <= hi)", "(y > lo) & (y <= hi)", 0, T_REPORT),
    ("R05 coverage upper edge strict", REPORT, "(y >= lo) & (y <= hi)", "(y >= lo) & (y < hi)", 0, T_REPORT),
    ("R06 width the median", REPORT, "np.mean(hi - lo)", "np.median(hi - lo)", 0, T_REPORT),
    ("R07 sigma dispersion ddof 1", REPORT, "np.std(s) / np.mean(s)", "np.std(s, ddof=1) / np.mean(s)", 0, T_REPORT),
    ("R08 sigma dispersion of the variance", REPORT, "np.std(s) / np.mean(s)", "np.std(s ** 2) / np.mean(s ** 2)", 0,
     T_REPORT),
    # strategies.py: liberal's minimum gates
    ("L01 liberal strength gate <=", STRAT, "if strength < self.min_signal_strength or conf < self.min_confidence",
     "if strength <= self.min_signal_strength or conf < self.min_confidence", 0, T_LIB),
    ("L02 liberal minimum gates removed", STRAT,
     "if strength < self.min_signal_strength or conf < self.min_confidence or agree < self.min_agreement:",
     "if False:", 0, T_LIB),
    ("L03 liberal agreement gate removed", STRAT, "conf < self.min_confidence or agree < self.min_agreement:",
     "conf < self.min_confidence:", 0, T_LIB),
    ("L04 liberal confidence gate on strength's line", STRAT, "or conf < self.min_confidence or agree",
     "or conf < self.min_signal_strength - 0.05 or agree", 0, T_LIB),
    # backtest.py: the look-ahead guard (NT-170)
    ("G01 probes as before NT-170 (order bars only among the spread picks)", ENGINE,
     [("return sorted({t for t in orders if t < n - 1} | set(picks) | set(grid))", "return sorted(set(picks) | set(grid))"),
      ("| {int(d[\"bar\"]) for d in base.targets}) - orders)", "| {int(d[\"bar\"]) for d in base.targets}) | orders)")],
     None, 0, ["tests/test_backtest.py", "-k", "lookahead or probes or peek or nan"]),
    ("G02 trace compared with ==", ENGINE, "if not _same(_upto(base._trace, t), _upto(other._trace, t)):",
     "if _upto(base._trace, t) != _upto(other._trace, t):", 0,
     ["tests/test_backtest.py", "-k", "lookahead or probes or peek or nan"]),
    ("G03 info left out of the trace", ENGINE, '"max_hold": o_.max_hold, "info": dict(o_.info)}',
     '"max_hold": o_.max_hold}', 0, ["tests/test_backtest.py", "-k", "lookahead or probes or peek or nan or info"]),
]


def _apply(text: str, old: str, new: str, occ: int) -> str:
    idx = -1
    for _ in range(occ + 1):
        idx = text.find(old, idx + 1)
        if idx < 0:
            raise ValueError(f"occurrence {occ} of {old!r} not found")
    return text[:idx] + new + text[idx + len(old):]


def main() -> int:
    wt, scratch = Path(sys.argv[1]), Path(sys.argv[2])
    only = set(sys.argv[3:])
    copy = scratch / "copy"
    if copy.exists():
        shutil.rmtree(copy)
    for d in ("src", "tests", "configs"):
        shutil.copytree(wt / d, copy / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(wt / "pyproject.toml", copy / "pyproject.toml")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8", "NT_PREFLIGHT_WORKERS": "1",
           "PYTHONPATH": os.pathsep.join([*filter(None, [os.environ.get("NT129_STUB_PATH")]), str(copy / "src")]),
           "PYTHONDONTWRITEBYTECODE": "1"}
    lines = []
    guard = ["tests/test_backtest.py", "-k", "lookahead or probes or peek or nan or info"]
    todo = [(f"B{i} baseline", None, None, None, 0, t)
            for i, t in enumerate((T_PERF, T_ENGINE, T_REPORT, T_LIB, guard), 1)] + MUTANTS
    for name, path, old, new, occ, tests in todo:
        baseline = path is None
        if only and name.split()[0] not in only and not baseline:
            continue
        original = None
        if path is not None:
            target = copy / path
            original = target.read_text(encoding="utf-8")
            text = original
            for o_, n_ in (old if isinstance(old, list) else [(old, new)]):
                text = _apply(text, o_, n_, occ)
            target.write_text(text, encoding="utf-8", newline="\n")
        t0 = time.time()
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "not slow",
                               *tests], cwd=copy, env=env, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        dt = time.time() - t0
        if original is not None:
            target.write_text(original, encoding="utf-8", newline="\n")
        tail = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1:] or ["(no output)"]
        failed = [ln.split(" - ")[0] for ln in proc.stdout.splitlines() if ln.startswith("FAILED")]
        if baseline:
            verdict = "PASS" if proc.returncode == 0 else "BASELINE FAILS"
        else:
            verdict = "killed" if proc.returncode == 1 else ("SURVIVED" if proc.returncode == 0 else f"rc={proc.returncode}")
        line = f"{name:<70} {verdict:<9} {dt:5.1f}s  {tail[0]}  {failed[0] if failed else ''}"
        print(line, flush=True)
        lines.append(line)
    (scratch / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
