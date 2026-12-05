"""NT-407 criterion 1: the defaults are unchanged. Runs the tiny lr-range command of tests/test_lr_range.py (the
synthetic bars of tests/conftest.py, the _TINY config, slice 2025-10-12T22:00:00, seed 3, 1e-4 to 1.0 at 2 steps per
decade) in a given checkout, and compares two runs' curve and summary byte for byte, timing aside.

    python defaults_compare.py make-data <dir>
    PYTHONPATH=<checkout>/src python defaults_compare.py run <dir> <runs_dir> [--eager]
    python defaults_compare.py compare <run_dir_a> <run_dir_b>

The summary is compared after replacing, in both, the values of ``timing`` and of each group's ``seconds`` and
``sec_per_step`` (wall time), ``run_id`` (a UTC stamp, the git sha and a config hash) and ``identity`` (criterion 5
changes the band identity by design); the curve after blanking its ``seconds`` column. Everything else must be equal
byte for byte.
"""
import csv
import io
import json
import os
import sys
from pathlib import Path

TINY = {"INPUT_SERIES": ["close"], "DIRECTION_SKIP_INIT": "glorot", "DIRECTION_SKIP_STANDARDIZE": False,
        "DIRECTION_DEEP_ZERO_INIT": False, "VARIANCE_CONTEXT": False, "TRUNK_INPUT_NORM": "none",
        "LAMBDA_EXTENDED_TREND": 0.1, "INDICATOR_FAMILIES": {}, "MA_SPANS": [5],
        "MACD_SETTINGS": [{"fast": 12, "slow": 26, "signal": 9}], "RSI_PERIODS": [14], "BB_PERIODS": [20],
        "BATCH_SIZE": 32, "DATA_END_PROTECTED_DAYS": 0.2}
SLICE = "2025-10-12T22:00:00"
MASKED_KEYS = ("timing", "run_id", "identity")


def make_data(d: Path) -> None:
    import numpy as np
    import pandas as pd
    import yaml

    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)                                   # tests/conftest.py synthetic_close
    close = (110_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=3_000)))).astype(np.float32).astype(np.float64)
    rng = np.random.default_rng(1)                                   # tests/conftest.py synthetic_bars
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 15.0, size=close.shape[0]))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.gamma(shape=2.0, scale=20.0, size=close.shape[0])
    ts = pd.date_range("2025-10-11 02:30:00", periods=close.shape[0], freq="1min", tz="UTC")
    pd.DataFrame({"datetime": ts, "open": open_, "high": high, "low": low, "close": close, "volume": volume}
                 ).to_csv(d / "bars.csv", index=False)
    (d / "tiny.yaml").write_text(yaml.safe_dump({**TINY, "CSV_PATH": str(d / "bars.csv")}), encoding="utf-8")


def run(d: Path, runs: Path, eager: bool) -> None:
    os.environ.setdefault("NT_PREFLIGHT_CENSUS", "skip")             # as the suite (tests/conftest.py)
    import neural_trade  # noqa: F401
    import tensorflow as tf
    from neural_trade.cli import main

    if eager:
        tf.config.run_functions_eagerly(True)                        # as the run_eagerly fixture
    os.chdir(d)
    rc = main(["--log-level", "WARNING", "lr-range", str(d / "tiny.yaml"), "--data-end", SLICE, "--seeds", "3",
               "--lr-min", "1e-4", "--lr-max", "1.0", "--steps-per-decade", "2", "--runs-dir", str(runs)])
    sys.stdout.write(f"exit {rc}; neural_trade from {Path(neural_trade.__file__).resolve().parent}\n")


#: each group summary's own wall-time keys (timing as well)
MASKED_GROUP_KEYS = ("seconds", "sec_per_step", "sec_per_eval")


def _summary_bytes(run_dir: Path) -> tuple:
    doc = json.loads((run_dir / "lr_range.json").read_text(encoding="utf-8"))
    masked = {k: doc.get(k) for k in MASKED_KEYS}
    for k in MASKED_KEYS:
        doc[k] = "<masked>"
    for g in (doc.get("groups") or {}).values():
        for k in MASKED_GROUP_KEYS:
            if k in g:
                g[k] = "<masked>"
    return json.dumps(doc, indent=2, allow_nan=False).encode(), masked


def _curve_bytes(run_dir: Path) -> bytes:
    rows = list(csv.reader(io.StringIO((run_dir / "lr_range_curve.csv").read_text(encoding="utf-8"))))
    i = rows[0].index("seconds")
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    for r in rows:
        w.writerow([c if j != i or r is rows[0] else "<masked>" for j, c in enumerate(r)])
    return out.getvalue().encode()


def compare(a: Path, b: Path) -> int:
    sa, ma = _summary_bytes(a)
    sb, mb = _summary_bytes(b)
    ca, cb = _curve_bytes(a), _curve_bytes(b)
    raw_a = (a / "lr_range_curve.csv").read_bytes()
    print(f"A: {a.name}\nB: {b.name}")
    print(f"curve rows (with header): {len(ca.splitlines())} / {len(cb.splitlines())}; raw curve bytes {len(raw_a)}")
    print(f"curve, seconds column masked: {'IDENTICAL' if ca == cb else 'DIFFERENT'}")
    print(f"summary, {', '.join(MASKED_KEYS)} masked: {'IDENTICAL' if sa == sb else 'DIFFERENT'} "
          f"({len(sa)} / {len(sb)} bytes)")
    print(f"identity: A {ma['identity']}  B {mb['identity']}  ({'equal' if ma['identity'] == mb['identity'] else 'differ'})")
    if sa != sb:
        import difflib
        sys.stdout.writelines(difflib.unified_diff(sa.decode().splitlines(True), sb.decode().splitlines(True), "A", "B"))
    if ca != cb:
        import difflib
        sys.stdout.writelines(difflib.unified_diff(ca.decode().splitlines(True), cb.decode().splitlines(True), "A", "B"))
    return 0 if (sa == sb and ca == cb) else 1


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "make-data":
        make_data(Path(sys.argv[2]))
    elif cmd == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), "--eager" in sys.argv[4:])
    elif cmd == "compare":
        raise SystemExit(compare(Path(sys.argv[2]), Path(sys.argv[3])))
