"""NT-367: notebook 09's default run (candidate C1) passes the checked reader, and what it costs.

    PYTHONPATH=<nt-367 src> python nb09_default_run.py      (from the main checkout)
"""
from __future__ import annotations

import time
from pathlib import Path

import neural_trade  # noqa: F401  (CUDA DLLs, before tensorflow)

RUN = Path("runs/scenarios/long_360d_stab/20260930T094257Z-dce15ed-e3669618-default__f-2__s0")


def main() -> None:
    from neural_trade.notebook import run_report

    t = time.perf_counter()
    frame, bars, extra = run_report.load_checked_block(RUN, "oos")
    t1 = time.perf_counter() - t
    t = time.perf_counter()
    cal, _, _ = run_report.load_checked_block(RUN, "cal")
    t2 = time.perf_counter() - t
    print(f"{RUN.name}: oos {len(frame)} rows checked in {t1:.1f} s (rebuild included); "  # noqa: T201
          f"cal {len(cal)} rows in {t2:.1f} s (cached rebuild); stamps stored: {'anchor_timestamp' in extra}")


if __name__ == "__main__":
    main()
