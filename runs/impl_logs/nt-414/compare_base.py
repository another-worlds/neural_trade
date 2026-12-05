"""NT-414 criterion 3: a tiny range test's curve and summary, base against branch, in graph mode (CPU).

    python runs/impl_logs/nt-414/compare_base.py OUT_DIR BASE_SRC BRANCH_SRC [--repeats 2]

Writes the synthetic bars and the tiny close-only config of tests/test_lr_range.py (``_TINY`` on the conftest's
``synthetic_bars``) to OUT_DIR, then runs ``neural-trade lr-range`` in a fresh process per (side, mode, repeat), with
``PYTHONPATH`` set to that side's ``src``, tf.functions traced as in a real run (no eager mode), the knob census
skipped (``NT_PREFLIGHT_CENSUS=skip``: a subprocess that never touches the training process). Modes:

- ``v3``: ``--other-group frozen --curve eval`` (the lr_range_v3 measurement's options; the frozen record exists);
- ``v2``: the defaults (no frozen record).

Then it compares every branch run with every base run (and the runs of one side with each other):

- ``lr_range.json`` after masking ``run_id`` (it holds the code sha), ``timing``, each group's ``seconds``,
  ``sec_per_step`` and ``sec_per_eval``, and removing the frozen record's new keys (``n_metric_variables``,
  ``metric_variables``, ``metric_variables_changed``), re-serialised as the package writes it (``json.dumps(indent=2)``):
  the strings must be equal;
- ``lr_range_curve.csv`` with the wall-time columns ``seconds`` and ``eval_seconds`` blanked: the text must be equal.
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

TINY = {"INPUT_SERIES": ["close"], "DIRECTION_SKIP_INIT": "glorot", "DIRECTION_SKIP_STANDARDIZE": False,
        "DIRECTION_DEEP_ZERO_INIT": False, "VARIANCE_CONTEXT": False, "TRUNK_INPUT_NORM": "none",
        "LAMBDA_EXTENDED_TREND": 0.1, "INDICATOR_FAMILIES": {}, "MA_SPANS": [5],
        "MACD_SETTINGS": [{"fast": 12, "slow": 26, "signal": 9}], "RSI_PERIODS": [14], "BB_PERIODS": [20],
        "BATCH_SIZE": 32, "DATA_END_PROTECTED_DAYS": 0.2}
SLICE = "2025-10-12T22:00:00"
MODES = {"v3": ["--other-group", "frozen", "--curve", "eval"], "v2": []}
NEW_FROZEN_KEYS = ("n_metric_variables", "metric_variables", "metric_variables_changed")


def bars() -> pd.DataFrame:
    """tests/conftest.py ``synthetic_close`` and ``synthetic_bars``, verbatim."""
    rng = np.random.default_rng(0)
    close = (110_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=3_000)))).astype(np.float32).astype(np.float64)
    rng = np.random.default_rng(1)
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 15.0, size=close.shape[0]))
    return pd.DataFrame({"datetime": pd.date_range("2025-10-11 02:30:00", periods=close.shape[0], freq="1min", tz="UTC"),
                         "open": open_, "high": np.maximum(open_, close) + spread,
                         "low": np.minimum(open_, close) - spread, "close": close,
                         "volume": rng.gamma(shape=2.0, scale=20.0, size=close.shape[0])})


def run(side: str, src: str, mode: str, repeat: int, out: Path, cfg: Path) -> Path:
    runs = out / "runs" / f"{side}_{mode}_{repeat}"
    runs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": src, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8",
           "NT_PREFLIGHT_CENSUS": "skip"}
    env.pop("NT_LR_BANDS", None)
    cmd = [sys.executable, "-m", "neural_trade.cli", "--log-level", "WARNING", "lr-range", str(cfg),
           "--data-end", SLICE, "--seeds", "3", "--lr-min", "1e-4", "--lr-max", "1.0", "--steps-per-decade", "4",
           "--runs-dir", str(runs), *MODES[mode]]
    proc = subprocess.run(cmd, cwd=str(out), env=env, capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    (runs / "console.txt").write_text(proc.stdout + "\n---- stderr ----\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise SystemExit(f"{side} {mode} #{repeat}: exit {proc.returncode}; see {runs / 'console.txt'}")
    (run_dir,) = [d for d in runs.iterdir() if d.is_dir()]
    return run_dir


def masked_summary(run_dir: Path) -> str:
    doc = json.loads((run_dir / "lr_range.json").read_text(encoding="utf-8"))
    doc["run_id"] = "<masked>"
    doc["timing"] = "<masked>"
    for g in doc["groups"].values():
        for key in ("seconds", "sec_per_step", "sec_per_eval"):
            if key in g:
                g[key] = "<masked>"
        for key in NEW_FROZEN_KEYS:
            (g.get("frozen_check") or {}).pop(key, None)
    return json.dumps(doc, indent=2, allow_nan=False)


def masked_curve(run_dir: Path) -> str:
    with open(run_dir / "lr_range_curve.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: ("<masked>" if k in ("seconds", "eval_seconds") else v) for k, v in r.items()})
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("base_src")
    ap.add_argument("branch_src")
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bars().to_csv(out / "bars.csv", index=False)
    cfg = out / "tiny.yaml"
    cfg.write_text(yaml.safe_dump({**TINY, "CSV_PATH": str(out / "bars.csv")}), encoding="utf-8")
    sides = {"base": args.base_src, "branch": args.branch_src}
    print(f"sides: {sides}", flush=True)
    failures = 0
    for mode in MODES:
        dirs = {side: [] for side in sides}
        for repeat in range(args.repeats):
            for side, src in sides.items():       # interleaved: base, branch, base, branch
                d = run(side, src, mode, repeat, out, cfg)
                dirs[side].append(d)
                print(f"[{mode}] {side} #{repeat}: {d}", flush=True)
        text = {side: [(masked_summary(d), masked_curve(d)) for d in ds] for side, ds in dirs.items()}
        for side in sides:
            for (i, a), (j, b) in itertools.combinations(enumerate(text[side]), 2):
                print(f"[{mode}] {side} #{i} vs {side} #{j}: summary {'equal' if a[0] == b[0] else 'DIFFERS'}, "
                      f"curve {'equal' if a[1] == b[1] else 'DIFFERS'}", flush=True)
        for (i, a), (j, b) in itertools.product(enumerate(text["base"]), enumerate(text["branch"])):
            same = a[0] == b[0] and a[1] == b[1]
            failures += not same
            print(f"[{mode}] base #{i} vs branch #{j}: summary {'equal' if a[0] == b[0] else 'DIFFERS'}, curve "
                  f"{'equal' if a[1] == b[1] else 'DIFFERS'}", flush=True)
        branch = json.loads((dirs["branch"][0] / "lr_range.json").read_text(encoding="utf-8"))
        for group, g in branch["groups"].items():
            fc = g.get("frozen_check")
            print(f"[{mode}] branch {group}: status {g['status']}, steps {g['steps']}"
                  + (f", frozen_check new keys {{{', '.join(f'{k}: {fc.get(k)!r}' for k in NEW_FROZEN_KEYS)}}}"
                     if fc else ", no frozen record"), flush=True)
        rows = masked_curve(dirs["branch"][0]).count("\n") - 1
        print(f"[{mode}] curve rows {rows}", flush=True)
    print(f"base vs branch pairs that differ: {failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
