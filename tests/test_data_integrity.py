"""NT-131: the bundled data file is pinned byte for byte.

``binance_btcusdt_1min_ccxt.csv`` feeds the tests, CI, the notebooks' smoke runs and both golden records
(``scripts/golden_run.py``, training and scoring tiers). A changed file would move every one of those numbers at once;
this test names the cause instead. ``.gitattributes`` keeps ``*.csv`` out of line-ending conversion (``-text``), so the
checkout on Windows and on CI's Linux has the same bytes.

To replace the file on purpose: update the pins below in the same commit, and re-record the golden records.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

CSV = Path(__file__).resolve().parent.parent / "binance_btcusdt_1min_ccxt.csv"
SHA256 = "a57ee1e43981934097527c8c92d72a0ea0525a6272696023ee5048d2dc80dc92"
N_BYTES = 3_205_632
HEADER = "datetime,open,high,low,close,volume"
N_ROWS = 43_500                     # bars, without the header
FIRST, LAST = "2025-10-11 02:30:00+00:00", "2025-11-10 07:29:00+00:00"

CRLF = b"\r\n"
CRLF_HINT = ("; it has CRLF line endings: check out .gitattributes before the CSV, which keeps *.csv out of line-ending "
             "conversion")

pytestmark = pytest.mark.data


def test_the_bundled_csv_has_the_pinned_bytes():
    data = CSV.read_bytes()
    assert len(data) == N_BYTES, f"{CSV.name}: {len(data)} bytes, pinned {N_BYTES}{CRLF_HINT if CRLF in data else ''}"
    assert hashlib.sha256(data).hexdigest() == SHA256, f"{CSV.name} changed (sha256)"


def test_the_bundled_csv_layout():
    lines = CSV.read_text(encoding="utf-8").splitlines()
    assert lines[0] == HEADER
    assert len(lines) - 1 == N_ROWS
    assert lines[1].startswith(FIRST) and lines[-1].startswith(LAST)
    assert b"\r" not in CSV.read_bytes()[:4096], CRLF_HINT[2:]      # LF only: no conversion happened on checkout
