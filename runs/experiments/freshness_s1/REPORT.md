# freshness_s1: REPORT (stage 1, CPU, 2026-12-23)

**Answer.** Yes, an old training block costs direction skill, and a refit on everything up to the block wins it back: AUC **+0.0055 [+0.0042, +0.0070]**
over 261 blocks from 2018-03 to 2025-07, in 77% of the blocks and in each of the eight years. **F1 passes.** For the size of the move the refit
helps in every year too, but by too little: CRPSS +0.0020 [+0.0012, +0.0029] against the required +0.003. **F2 fails.**

This is a lead, not a result for the project's network: the models here are a logistic and a linear regression. On the Binance year the gain
is not visible: +0.0020 [-0.0034, +0.0074] on the 14 seen blocks, 5 of them up, and +0.0009 [-0.0066, +0.0085] on the 9 of `unseen_days_s2`, 4 up. Both
intervals contain +0.0055. The gain is not the jump of the last price to the next trade either: counted from one minute later it is +0.0054 [+0.0042, +0.0068]
([bounce_audit_s1](../bounce_audit_s1/REPORT.md)). Four sentences were corrected after an independent check (07:30), which reproduced every number.

| test | difference | result | blocks up | years up | passes |
|---|---|---|---|---|---|
| F1 | `refit` - `layout`, AUC, 19 indicators, at least +0.003 | **+0.0055 [+0.0042, +0.0070]** | 77% of 261 | 8 of 8 | **yes** |
| F2 | `refit` - `layout`, CRPSS at 15 minutes, at least +0.003 | +0.0020 [+0.0012, +0.0029] | 76% of 261 | 8 of 8 | **no** |

SPEC, code and report script: commit 2f505091, 04:50, before any score. Runs: the Binance blocks until 05:13, the 261 long-history blocks until 05:47
(`out/run.log`); between the two launches `run.py` got one line that skips a finished part. Table: `out/report.txt`; every block: `out/blocks.json`.

## The price of age

Thirty training days that end g days before the scored block (`layout`: 41.8 days):

| the training days end | 80 minutes | 10 days | 21 days | 41.8 days | 90 days | 180 days | 365 days before |
|---|---|---|---|---|---|---|---|
| AUC, 19 indicators | 0.5614 | 0.5601 | 0.5592 | 0.5578 | 0.5553 | 0.5526 | 0.5525 |
| AUC, 8 trailing returns | 0.5576 | 0.5563 | 0.5555 | 0.5548 | 0.5529 | 0.5507 | 0.5498 |
| CRPSS at 15 minutes | 0.0468 | 0.0464 | 0.0461 | 0.0459 | 0.0464 | 0.0460 | 0.0463 |

- **Direction ages.** It loses about 0.001 in ten days and 0.009 in half a year, then nothing more. Both input sets show the same curve.
- **Size barely ages:** `fresh` - `layout` is +0.0009 [+0.0002, +0.0019]. What sets the scale of the moves today is in the inputs, and the way they map to the
  next minutes is stable for a year.

## Age and length

| window | AUC, 19 indicators | against `layout` | CRPSS |
|---|---|---|---|
| `layout`: 30 days, 41.8 days old | 0.5578 | | 0.0459 |
| `fresh`: 30 days, no age | 0.5614 | +0.0037 [+0.0017, +0.0058] | 0.0468 |
| `refit`: 71.8 days, no age | **0.5632** | +0.0055 [+0.0042, +0.0070] | 0.0478 |
| last 90 days | 0.5628 | +0.0051 [+0.0037, +0.0066] | 0.0479 |
| last 365 days | 0.5615 | +0.0038 [+0.0019, +0.0058] | **0.0485** |

On the long history about two thirds of the mean gain comes from freshness (by year, from none in 2023 to all of it in 2021) and one third from the extra
days (`refit` - `fresh` +0.0018 [+0.0009, +0.0027]). On the Binance year age shows no cost: `fresh` - `layout` is -0.0041 [-0.0127, +0.0045], 4 of 14
blocks up. For direction 70 to 90 days are
enough and a year is slightly worse (-0.0017 [-0.0029, -0.0006]); in 2024 and 2025 alone the year was better. For size longer is better: a
year adds +0.0007 [+0.0003, +0.0011] over `refit`.

The 8 trailing returns, today's direction skip, gain +0.0039 [+0.0029, +0.0050] from the refit.

## By year, `refit` - `layout`

| | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|
| AUC | +0.0079 | +0.0051 | +0.0030 | +0.0069 | +0.0061 | +0.0037 | +0.0060 | +0.0052 |
| CRPSS | +0.0024 | +0.0019 | +0.0042 | +0.0006 | +0.0032 | +0.0012 | +0.0010 | +0.0005 |

## Limits

- **The intervals** resample runs of 6 neighbouring blocks, because neighbours share two thirds of their training minutes. The break-even correlation of
  a common term over all blocks (D-090) is 0.06 against zero and 0.01 against the effect of +0.003. The eight years, which share almost no training days,
  are the stronger evidence.
- **A refit has no validation block.** A network would need its number of steps fixed in advance (from the first training), and could overfit
  the extra days. Only a GPU study can tell.
- **+0.0055 of AUC pays for nothing by itself.** The most confident calls earn 0.4 to 1.6 bps a trade before costs (`unseen_days_s2`).

## What follows for the project

- **What is shown:** on Bitstamp 2018 to 2025 a refitted logistic gains +0.0055 of AUC. On the project's Binance blocks the gain is not visible. Whether the
  project's numbers understate what its models would do in use is **not shown**.
- **A hypothesis, untested:** shorter validation and calibration blocks lower the age from 42 days. Their cost is not measured: a noisier choice of the epoch,
  the temperature and the intervals. They change defaults, so they need their own paired test (D-025). NT-430 is about the same blocks.
- **A second hypothesis:** train, choose the epoch and calibrate as today, then train once more on all three blocks for the chosen number of steps. A stage 2 on
  the GPU would test it on the seen blocks first. The G blocks are no longer unseen (`unseen_days_s2`), so a confirmation needs fresh ones (question B).

**A note on the days.** The last 20 minutes of the blocks A-5 to A-2 have labels that reach up to 20 minutes into never-scored blocks, because the two grids
tile without a gap. The project's own cells on set A (`funnel_night_v1`) do the same.
