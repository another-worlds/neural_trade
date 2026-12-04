# monitor_oos_v1: REPORT (NT-370, against SPEC.md of e493d6db)

_Written by the lead from the text `experimenter-maths` returned; the harness refused the subagent's write of this file._

Setup: the default network (D-073 bundle), code `src/` of 3980a2f4 (the run ids carry b8da0d32, ff914f88, 717fb7bb or
4803be15, the branch heads at launch; none changes `src/`). Binance timed layout (BTCUSDT 1-minute bars
2025-10-01..2026-10-12, train 30 days, batch 1024) and the reference layout (the bundled 30-day file, TimeSeriesSplit,
batch 256); 60-bar window, horizons 10/15/20.

## Outcome

- **Criterion 1 (the rule for k at small n): rule R_W**, in the SPEC committed alone first (e493d6db). Thresholds are
  rank statistics over fold WINDOWS, not runs: k = floor(0.05 (W + 1)) - 1, expected false-alarm rate at most
  (k + 1)/(W + 1) on a new run on a new window, whatever the correlation within a window. Below W = 19 no rank threshold
  reaches 5%; the budget is then restated as 1/(W + 1).
- **Criterion 3: v4 is frozen alone** (f5d8053f; sha256 `e142fbc174dc68b8ec9fda1518f447372ed556905c5b6f616e4240a06dbb181d`;
  also in `thresholds_v4.sha256`). v4 = v3 with the binance_timed `gap_growth` 1.868 -> 2.331 and
  `val_far_below_baseline` 0.5401 -> 0.6737, set by R_W on 42 cells / 23 windows. v1-v3 are unchanged.
- **Criterion 2 (out of sample, cells no calibration used):**
  - **Binance timed layout, 15 cells on 15 new windows:** every evaluated detector fires on 0 of 15 under v2, v3 and v4.
    Within budget; 0/15 has a 95% upper bound of 21.8%.
  - **Reference layout, 6 cells on dev folds -2..-4:** every detector is within budget under v2 (`gap_growth` 1 of 6).
    **Under v3 and v4, `gap_growth` fires on 4 of 6 and `val_far_below_baseline` on 2 of 6: over budget** (one-sided
    binomial p = 0.00009 and 0.033 against 5%). Their rates there are restated as 4/6 (95% 22-96%) and 2/6 (4-78%).
  - `p_up_collapsed`: 0 of 15 and 0 of 6 under every file; held-out minima 0.071 and 0.084 against the bound 0.02.
- **Recommendation by the SPEC's rule: keep v2 as the trainer's default.** v2 is the only file with no over-budget
  (detector, layout) pair. v3 should not become the default, and neither should v4, which carries v3's reference values.
  The decision is the lead's.
- **GPU: 10,133 s = 2.81 h of the 3.0 h cap**; the budget rule (2.85 h) stopped the driver before slot 22. 1,438 s of it
  went to three cells that trained to the end and then failed in scoring at the machine's memory commit limit; each was
  re-run once and is reported.

## What was known, and the rule (criterion 1)

- qa-deep counted 2 fires in 24 held-out funnel cells under v2 against a "limit" of floor(0.05 x 24) = 1. That limit is
  v1's in-sample rule, not a test. If those runs were exchangeable with v2's 18, the fires would follow
  BetaBin(24, 1, 18), with P(2 or more) = 0.32; at a true 5%, P(2 or more of 24) = 0.34. So 2/24 showed neither an
  excess nor compliance.
- v1's rule (at most floor(0.05 n) calibration runs beyond the threshold) has an expected out-of-sample rate of
  (floor(0.05 n) + 1)/(n + 1). That is 5% only at n = 19, 39, 59, and above it elsewhere: 9.5% at n = 20, 7.3% at 40,
  7.0% at 42.
- Runs are clustered by fold window: seeds on one window share its data, and the stored grids overlap.
- **R_W** (SPEC "The rule for k at small n") uses the window as the unit. Each window's statistic is the most extreme of
  its runs, which makes the bound hold whatever the within-window correlation. Windows of one year still overlap, so
  window exchangeability is an assumption, and the held-out cells test it.

| windows W | k | expected rate at most | Beta(k+1, W-k) 5%-95% |
|---|---|---|---|
| 9 (v2's and v3's binance cells) | none | 10.0% (1/10) | 0.6%-28.3% |
| 19 | 0 | 5.0% | 0.3%-14.6% |
| 23 (v4's binance cells) | 0 | 4.2% (1/24) | 0.2%-12.2% |
| 39 | 1 | 5.0% | 0.9%-11.6% |

## Populations, and `p_up_collapsed` (the SPEC's decision)

- A file's population is the healthy runs of the default network on the file's layout, trained to their protocol's end.
  Runs of another network or cut short by a harness are outside it, whatever their code.
- The six v2 `p_up_collapsed` fires on stored reference runs are all pre-D-073 networks at commits before NT-323. In
  them, at h2 in epoch 2 or 3:
  - the validation mean P(up) was 0.33-0.35, against a validation base rate of 0.463;
  - the training mean P(up) sat at its base rate (0.49-0.54);
  - the validation direction loss was 0.737-0.750 nats, above ln 2.

  These are true detections of the named phenomenon, not false alarms (`pup_population.json`, in sample).
- The 11 stored reference runs of the default network have statistics 0.061-0.299 (in sample). The held-out cells have
  0.071-0.345 (Binance) and 0.084-0.258 (reference). `p_up_collapsed` keeps 0.02 in v4.

## v4: calibration (in sample; `calibration/`)

42 healthy default-network cells on 23 windows: NT-333's 18 (grid B) and the funnel's 24 hygiene cells (grids A and B').

| detector | W, k | most extreme window (cell) | v4 | v3 | calibration runs beyond v3 | expected rate at most | leave one window out | leave one period out | variance share between windows |
|---|---|---|---|---|---|---|---|---|---|
| `gap_growth` | 23, 0 | 2.330 (funnel screen f-8 s0, window A:-8) | 2.331 | 1.868 | 2/42 | 1/24 = 4.2% | 1/42 | 1/42 | 0.35 (log scale 0.11) |
| `val_far_below_baseline` | 23, 0 | 0.6737 (same cell) | 0.6737 | 0.5401 | 2/42 | 1/24 = 4.2% | 1/42 | 1/42 | 0.16 (log scale 0) |

- The next most extreme windows are A:-4 (2.057 and 0.599), then B:-8 (1.868 and 0.540). All three cells are seed 0.
- The variance share between the 9 periods is at most 0.03.
- R_W leaves every other epoch detector at v3's value: the structural bounds bind.
- v4 replayed on the 42 cells fires no detector (`replay_in_sample_v4.json`). The probe and step detectors are checked
  on the 18 cells that have those files.
- Information: the log-normal 95% prediction bound over runs is 1.834 and 0.709.

## The held-out cells

- **24 launches; 21 healthy cells, 3 excluded.**
- **Binance timed, 15 cells:**
  - grid H1, seed 11: folds -10, -6, -2, -8, -4, -9, -5 and -3;
  - grid H2, seed 12: folds -10, -6, -2, -8, -4, -9 and -5.
- **Reference, 6 cells:** folds -2, -4 and -3, seeds 11 and 12.
- **Excluded (`result.json` failed).** Three runs that trained to the end and then failed in scoring with a MemoryError
  at the machine's 80 GB commit limit while other agents' suites ran: H1 f-2 s11, H2 f-9 s12, H1 f-3 s11. Each was
  re-run once (done), and the re-runs are among the 21. As information, the three failed runs would have fired nothing
  under any file. Their `gap_growth` was 0.925, 1.054 and 0.889, within 0.03 of their re-runs.
- **Not run (budget rule):** H1 f-7, H2 f-3, H2 f-7, and reference seeds 13 and 14 (6 cells).
- Run ids: `oos/held_out_cells.json`. Walls and CPU load: `cells_wall.tsv`.

## Results (criterion 2): every detector, in sample and out of sample

**In sample:**
- v4 on its 42 calibration cells: 0 fires for every detector (the probe and step detectors on 18). The 95% upper bound
  is 8.4% at 0/42 and 18.5% at 0/18.
- v2 on its 18 cells: 0/18 (monitor_v2 REPORT).
- v3's reference values on its stored reference runs: 0/40 and 0/44 (NT-357).

**Out of sample:** each cell is y/m under v2 / v3 / v4.

| detector | sev | budget | binance_timed (m = 15) | reference (m = 6) | verdict |
|---|---|---|---|---|---|
| `loss_spike` | soft | 5% | 0 / 0 / 0 | 0 / 0 / 0 | within |
| `divergence` | hard | 1% | 0 / 0 / 0 | 0 / 0 / 0 | within |
| `loss_flat` | soft | 5% | 0 / 0 / 0 | 0 / 0 / 0 | within |
| `loss_growth` | hard | 1% | 0 / 0 / 0 | 0 / 0 / 0 | within |
| `oscillation_clipped` | soft | 5% | 0 / 0 / 0 | 0 / 0 / 0 | within |
| `grad_share_low`, `grad_share_high` | soft | 5% | not evaluated (probe off) | not evaluated | NT-356 |
| `value_share_low`, `value_share_high` | soft | 5% | 0 / 0 / 0 | 0 / 0 / 0 | within |
| `p_up_collapsed` | soft | 5% | 0 / 0 / 0 | 0 / 0 / 0 | within |
| `p_up_constant`, `sigma_collapse`, `sigma_explode`, `gru_saturation` | soft | 5% | 0 / 0 / 0 | 0 / 0 / 0 | within |
| `periods_at_bounds`, `lambda_at_clamp` | soft | 5% | 0 / 0 / 0 | 0 / 0 / 0 | within |
| `gap_growth` | soft | 5% | 0 / 0 / 0 | **1 / 4 / 4** | v2 within; **v3, v4 over** |
| `val_far_below_baseline` | soft | 5% | 0 / 0 / 0 | **0 / 2 / 2** | v2 within; **v3, v4 over** |

- The 95% upper bounds at 0 fires are 21.8% (m = 15) and 45.9% (m = 6).
- Reference intervals:
  - `gap_growth` 4/6 under v3 and v4 (22.3-95.7%; fires on all three folds) and 1/6 under v2 (0.4-64.1%; fold -4);
  - `val_far_below_baseline` 2/6 (4.3-77.7%; folds -2 and -4).
- Cells with any alarm: Binance 0/15 under every file; reference 1/6 (v2) and 4/6 (v3, v4).
- Held-out worst values, min-median-max:
  - Binance timed: `gap_growth` 0.61-0.97-1.47 and `val_far_below_baseline` 0.12-0.23-0.46, under v2's 1.868 and 0.5401;
  - reference: 0.33-0.51-1.92 and 0.13-0.20-0.49.
- **Within budget means "not shown to exceed".** Every interval above says how high the rate could be.

## The reference layout's overfitting detectors

| cell (fold, seed) | training windows | epochs (best) | `gap_growth` max (first epoch above 0.5) | `val_far` max (first above 0.25) |
|---|---|---|---|---|
| f-2 s11 | 22,977 | 7 (1) | 0.506 (7) | 0.255 (7) |
| f-2 s12 | 22,977 | 8 (2) | 0.334 (-) | 0.162 (-) |
| f-3 s11 | 15,741 | 8 (2) | 0.401 (-) | 0.133 (-) |
| f-3 s12 | 15,741 | 8 (2) | 0.505 (8) | 0.222 (-) |
| f-4 s11 | 8,505 | 8 (2) | 1.007 (6) | 0.187 (-) |
| f-4 s12 | 8,505 | 9 (3) | 1.915 (6) | 0.491 (8) |

- Every alarm falls in the early-stopping patience epochs, after the best epoch. The served weights are the best
  epoch's (D-011).
- v3's reference values (0.5 and 0.25) were fixed on stored reference runs whose full-length default-network members are
  all fold -1, seed 42. Those reach at most 0.18 and 0.10.
- The dev folds train on 28-76% of fold -1's windows and overfit further within the same patience. This is an
  observation on 6 cells, not a tested effect.
- NT-357's evidence that v3 can fire on the reference layout came from a 40-epoch run with early stopping off, firing
  at epochs 11-12. With the default early stopping, neither v2 nor v3 fired on that run. Here v3 fires at epochs 6-8 of
  healthy dev-fold runs.
- So on the reference layout v3's overfitting detectors do not separate that overfit from the normal patience-epoch
  overfitting of the dev folds.
- v2 fired once on the reference layout: f-4 s12, `gap_growth` 1.915 > 1.868.

## Live check and information

- v2's soft replay reproduces every cell's live `alarms.jsonl` (21 of 21; `oos/live_vs_replay_v2.json`), including the
  one live `gap_growth` alarm.
- The rank detectors' predictive tails at y = 0 are 1.0 for every file (`oos/results.json`). Expected fires among 15:
  0.79 (v2 and v3 over runs) and 0.35 (v4 over runs).

## GPU time and the machine

| part | launches | GPU s |
|---|---|---|
| healthy cells | 21 | 8,695 |
| runs that failed in scoring (MemoryError), each re-run | 3 | 1,438 |
| **total** | 24 | **10,133 (2.81 h of 3.0 h)** |

- Every launch passed the GPU check: 24 checks, median sm at most 7%, fb at most 688 MB.
- One GPU job ran at a time. The owner's other project was not touched.
- CPU load before launches: 1-87%, from other agents' suites. No timing claim is made.
- The driver waited 18 times for memory (`driver_log.txt`).

## Deviations from the SPEC

1. Three runs failed in scoring after training finished: a MemoryError at the commit limit, which RUNBOOK calls
   infrastructure. The driver stopped each time, as the SPEC says. Then:
   - it was changed to count done cells only, to re-run a failed cell once (`--retry-failed`), and to wait for memory
     before each launch (60 GB, then 50 GB; ff914f88, 717fb7bb);
   - no cell, order, rule or budget changed;
   - the failed runs are kept, reported, excluded by the SPEC's health rule, and their 1,438 s count against the budget.
2. The budget therefore stopped the driver before the core finished: 15 of the planned 18 Binance cells and 6 of the
   planned 12 reference cells. The analysis uses the cells that ran, with m stated, as the SPEC says.
3. No threshold, health rule or test changed after any held-out value was read. v4 was frozen before the first GPU cell.

## What this cannot show

- Rates below about 22% (Binance) and 46% (reference) at 95% confidence.
- The overfitting detectors' sensitivity on the Binance timed layout.
- `grad_share_*`.
- The reference layout's fold -1 (D-020).
- Data outside 2025-10..2026-10.
- The held-out Binance windows share about 25 of 30 training days with their calibration neighbours.

## Recommendation and follow-ups

- **Default:** keep v2 (the SPEC's rule; the lead decides).
  - v2 has no over-budget pair. Its overfitting thresholds sit near the healthy patience-epoch extremes of both layouts:
    1 alarm on 21 held-out cells, none on the Binance timed layout.
  - v4 has the better-founded Binance budget (at most 1/24 against v2's 1/10 over windows), but it inherits v3's
    reference values, which are over budget.
- **Follow-ups (for the lead to file):**
  1. P2, implementer-maths: the overfitting detectors read the worst epoch of a run, so they score the early-stopping
     patience epochs, whose weights are never served (D-011). Judge the gap at or up to the best epoch, or give the
     detector another statistic. Then recalibrate in a new file by R_W. Without that, no per-layout value can be both
     quiet on the reference dev folds and able to fire on NT-357's overfit.
  2. P3, implementer: add R_W to `scripts/calibrate_monitor.py` beside `derive`, with a test. v1's rule overstates its
     own rate out of sample (above).
  3. P3, implementer: register `v4` by name (`MONITOR_THRESHOLDS_FILES`, `FROZEN_SHA256`, the levels by layout), only if
     the lead wants it selectable. Until then it loads by path. NT-356's planned "v4" becomes v5.
  4. Information for NT-356 and later GPU studies: three of 24 launches today failed in scoring at the commit limit
     while suites ran. The 50 GB guard reduced but did not prevent it.

## Files

- `SPEC.md` (e493d6db, alone).
- `census.py` and `census.json`, `pup_population.py` and `pup_population.json`, `oos_lib.py`, `calibrate_v4.py`,
  `oos_eval.py`, `run_cells.sh`, and the six `configs/scenarios/monitor_oos_v1_*.yaml` (32276ea1; the driver changed in
  ff914f88 and 717fb7bb).
- `configs/monitor_thresholds_v4.yaml` (f5d8053f, alone). `thresholds_v4.sha256`, `calibration/` and
  `calibration_stdout.txt` (b8da0d32).
- `cells_wall.tsv`, `driver_log.txt`, `oos/` and `oos_stdout.txt`, and the held-out cells' light files under
  `runs/scenarios/monitor_oos_v1_*` (ab589a03). Their heavy files stay in this worktree's `runs/`.

## Erratum (lead, 2026-12-04, from qa-deep's PASS of NT-370; no number or decision changes)

- "Populations": the in-sample default-network reference population for `p_up_collapsed` is given as 11 runs
  (0.061-0.299). Six of those are 4-epoch `nt323_speed` arms, which the SPEC's own rule excludes as cut short. By that
  rule the population is 5 full-length runs, 0.061-0.212. No decision depends on it.
- The SPEC (R_W, point 4) says the frozen threshold's rate "has the distribution Beta(k+1, W-k)". For R_W that is an
  upper bound, because each window's maximum makes the threshold larger, and it holds only if windows are independent,
  not merely exchangeable.
