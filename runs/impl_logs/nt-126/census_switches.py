"""NT-126 / NT-135: the preflight's knob census on the knobs of the two loss terms, with both switches off (today)
and on (VAC_OVERFLOW_FORM signal_energy, HD_LOCAL_VOL step_std), on the tiny close-only configuration.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-126/census_switches.py

Each knob of the vacuum path and the HD term is moved, as the training preflight moves it, and must change something
(an initial loss term, a hinge's activated term, a gradient norm or an optimizer update): no ``no_effect`` row, no
finding. The census's ``used_fields`` must hold the two switches, so preflight.json's effective_config rows cover
them (tests/test_preflight_run.py). Writes census_switches.txt beside this file.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import neural_trade  # noqa: E402,F401  (before tensorflow: the CUDA DLLs)

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.training import preflight as pf  # noqa: E402
from tests.pre_d073 import PRE_D073  # noqa: E402

OUT = Path(__file__).resolve().parent
SWITCHES = {"VAC_OVERFLOW_FORM": "signal_energy", "HD_LOCAL_VOL": "step_std"}


def tiny(**overrides) -> Config:
    return Config(**PRE_D073, INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, MA_SPANS=[5],
                  MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}], RSI_PERIODS=[14], BB_PERIODS=[20],
                  **overrides)


def main() -> None:
    specs = Config.field_specs()
    knobs = sorted(n for n, s in specs.items() if s.is_knob
                   and any(k in n for k in ("VAC", "E_MAX", "HD", "T_PERP")))
    lines = [f"NT-126 / NT-135: knob census (training/preflight.census, in process) on {knobs}", ""]
    for label, overrides in (("switches off (defaults)", {}), (f"switches on {SWITCHES}", SWITCHES)):
        t0 = time.perf_counter()
        out = pf.census(tiny(**overrides), fields=knobs)
        lines.append(f"== {label}: {time.perf_counter() - t0:.0f} s, {len(out['findings'])} findings")
        for name in knobs:
            row = out["fields"][name]
            effect = row.get("effect") or {}
            lines.append(f"   {name:22s} status {row['status']:18s} moved {row.get('value')!r} -> "
                         f"{row.get('moved_to')!r}; stage {row.get('stage')!r}, first difference: "
                         f"{effect.get('observable')!r}")
        used = set(out["used_fields"])
        lines.append("   used_fields holds " + ", ".join(f"{k}: {k in used}" for k in SWITCHES))
        for f in out["findings"]:
            lines.append(f"   finding {f}")
        lines.append("")
    text = "\n".join(lines)
    (OUT / "census_switches.txt").write_bytes((text + "\n").encode("utf-8"))   # LF, as committed
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
