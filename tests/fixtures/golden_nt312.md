# golden_nt312

`golden_nt312.npz`: `scripts/golden_run.py record <out> --setup wide` on CPU (466 arrays plus the `_setup` tag
`wide`), made on the base commit 7599c7c0 (`remediation/plan`; `src/` unchanged by NT-312) with the shipped
defaults: OHLCV input with all 14 indicator families at their default instances (D-047) and the hygiene bundle
(D-073). It is the record a refactor verifies against (RUNBOOK "Refactor guard"):

    $PY scripts/golden_run.py verify tests/fixtures/golden_nt312.npz      # reads the setup from the record

## The wide setup (NT-312 point 4)

The tiny setup of the older records (`golden_nt117` / `nt124` / `nt323`) trains on the 'tscv' layout capped at
3,000 sequences. The wide setup trains on the walk-forward 'timed' layout of the micro and Binance studies, so the
timed fold placement, the purge gaps and the span windowing are on the recorded path:

- the bundled 30-day file `binance_btcusdt_1min_ccxt.csv`;
- `FOLD_LAYOUT: timed`, `N_FOLDS: 3`, `FOLD_SPACING_DAYS: 7`, `FOLD_INDEX: -2` (a fold that is not the newest);
- blocks of 2,160 / 360 / 360 / 360 minutes (train / val / cal / test), the 80-bar purge gap between them;
- `BATCH_SIZE: 64`, 2 epochs, the lambda calibration pass and the calibration pipeline, as in the tiny setup.

Besides the tiny setup's arrays (history, predictions, calibrated lambdas, learned periods, temperatures, calibrated
P(up), coverage) a record now stores the fold's blocks (`split/train|val|cal|test` = first index, last index, length
within the windowed span; `split/gap`). Here: train [0, 2159, 2160], val [2239, 2598, 360], cal [2678, 3037, 360],
test [3117, 3476, 360], gap 80.

## Evidence (logs in `runs/impl_logs/nt-312/`)

- Time on the CPU: 286 s and 200 s for the two records (machine loaded by other sessions; about 110-130 s of each is
  the first epoch's graph tracing). The tiny setup took 257 s the same night.
- Deterministic: the two records, made in two processes, are bit-identical (466 of 466 arrays, compared byte for
  byte).
- The unplanted code verifies equal: 466 of 466 arrays, max|diff| 0 (168 s).
- Drift fails it (`runs/impl_logs/nt-312/golden_plants.log`; each plant is one edit in a copy of `src/`, run with
  `--repo`):

  | plant | edit | wide setup | tiny setup (golden_nt323) |
  |---|---|---|---|
  | purge gap off by one | `data/plan.py`: `gap_bars = LOOKBACK + max(H) + 1` | FAIL, 302 arrays (split/val, cal, test move) | **equal**, 461 of 461 (the 'tscv' path never reads it) |
  | an indicator default nudged | `core/config.py`: `"atr": [7, 14, 29]` (was 28) | FAIL, 261 arrays | not run |
  | one float32 ULP | `indicators/families_ohlcv.py` Williams %R: `100.00001 *` (was `100.0 *`; 1 ULP at 100) | FAIL, 237 arrays | not run |
