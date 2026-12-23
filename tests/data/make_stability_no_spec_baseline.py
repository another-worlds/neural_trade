"""Write ``tests/data/stability_no_spec_baseline.json``: the stability harness's planned cells, scenario and dry run
with NO dataset spec, on 15,000 synthetic one-minute bars (NT-209). Recorded on the code without NT-209: first at
d4eb3748, then at 6c23f425, because NT-193 moved the blocks of ``horizons_5_60_240`` (its purge gap now covers the
480-minute lag) and nothing else. ``tests/test_stability_dataset_spec.py`` checks that the harness without a spec still
gives exactly this. Re-record only for a change that is meant to move the harness's no-spec plan.

    PYTHONPATH=src CUDA_VISIBLE_DEVICES=-1 python tests/data/make_stability_no_spec_baseline.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "stability_no_spec_baseline.json"


N_BARS = 15_000      # the reference profile's wide-horizon case needs more than the conftest's 3,000 bars


def synthetic_bars(freq: str = "1min", n: int = N_BARS):
    """The conftest ``synthetic_bars`` recipe (seeded random walk around 110,000) for ``n`` bars spaced ``freq``."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    close = (110_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=n)))).astype(np.float32).astype(np.float64)
    rng = np.random.default_rng(1)
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 15.0, size=close.shape[0]))
    high, low = np.maximum(open_, close) + spread, np.minimum(open_, close) - spread
    volume = rng.gamma(shape=2.0, scale=20.0, size=close.shape[0])
    ts = pd.date_range("2025-10-11 02:30:00", periods=close.shape[0], freq=freq, tz="UTC")
    return pd.DataFrame({"datetime": ts, "open": open_, "high": high, "low": low, "close": close, "volume": volume})


def config_sha256(cfg: dict) -> str:
    """sha256 of what a cell's Config sets away from the defaults (CSV_PATH taken out), as sorted JSON, without a
    750 kB fixture. A field that Config gains later sits at its default in every cell and does not move the record."""
    import hashlib

    from neural_trade.core.config import Config

    default, plain = (json.loads(json.dumps(c, default=str)) for c in (Config().to_dict(), cfg))
    changed = {k: v for k, v in plain.items() if k not in default or default[k] != v}
    return hashlib.sha256(json.dumps(changed, sort_keys=True).encode()).hexdigest()


def snapshot(csv) -> dict:
    """Everything the no-spec plan decides, with the paths of the temporary files taken out."""
    from neural_trade.experiments import stability as st

    out = {}
    for profile in ("tiny", "reference"):
        planned = st.plan_cases(profile=profile, csv=csv, seeds=[0, 1, 2])
        cells = []
        for pc in planned:
            cfg = pc.config.to_dict()
            cfg.pop("CSV_PATH")
            cells.append({"key": pc.key, "fold": pc.fold["blocks"], "config_sha256": config_sha256(cfg)})
        with tempfile.TemporaryDirectory() as tmp:
            spec = st.build_scenario(st.default_cases(), name="stab-x", profile=profile, seeds=[0, 1, 2],
                                     case_csv={c.id: "CSV" for c in st.default_cases()})
            used = {c.id: st.used_bar_start(3000, profile, c) for c in st.default_cases()}
            del tmp
        out[profile] = {"cells": cells, "scenario": spec, "used_bar_start": used,
                        "dry_run": json.loads(json.dumps(st.dry_run(profile=profile, csv=csv), default=str)),
                        "dry_run_v2": json.loads(json.dumps(st.dry_run(profile=profile, csv=csv, thresholds_path="v2"),
                                                            default=str))}
    return json.loads(json.dumps(out, default=str))


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "bars.csv"
        synthetic_bars().to_csv(csv, index=False)
        doc = snapshot(csv)
    OUT.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    sys.stdout.write(f"wrote {OUT}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
