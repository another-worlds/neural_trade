# monitor_v7: the overfitting detectors judge the epochs a run can serve (NT-382)

_Pre-registration, committed alone before the thresholds file and before any held-out cell (D-064). Written by the
implementer-maths of the NT-382 batch on branch `nt-382` (base 68bfe934), 2026-12-23. Every number below comes from a
script in this folder and its committed output; no overfitting statistic of any cell was computed to write it._

_Amendment 1 (2026-12-23, before any calibration replay, any thresholds file and any held-out cell; the first version
is 436bb250): v7's base is v6, not v4. v6 is the newest file, and it holds NT-356's and NT-421's `grad_share_*`
calibration and the LR clock. A v4-based v7 would split the files into two lines: one with the overfitting values,
one with the gradient shares. Nothing else changed._

_Amendment 2 (the lead, 2026-12-23, after `qa-deep` and before any GPU cell, any thresholds file and any replay): **the
GPU round below does not run as designed.** Eight of its 13 Binance windows touch the five Binance blocks that nobody has
scored and that are kept for one stage-3 confirmation (question B; D-089 point 4; RUNBOOK "The Binance blocks kept for
one stage 3"):_
- _B':-5, -4 and -3 score exactly on three of those blocks;_
- _H2:-3 and H3:-5, -4 and -3 score half of their own block on them;_
- _H3:-10 has its validation and calibration blocks on a fourth._

_A monitor cell chooses nothing on its scores, but the engine scores and stores them all the same, so the blocks would no
longer be unseen. They stay closed. Five Binance windows are left (H1:-7 and H3:-9 to -6), under this SPEC's own minimum
of six per layout, so criterion 2 cannot be judged. The held-out cells need new windows: question B's data, or a run
option that never scores the out-of-sample block. Two numbers to correct when the round is redesigned: 59 cells is the
one-sided count (72 for the two-sided interval), and the budget at the longest stored wall of 621 s is 3.26 GPU-hours._

## Where this SPEC stops tonight

The lead's order for NT-382: the statistic in code, then this SPEC alone, then the thresholds file alone (v7, opt-in by
path), then the held-out evaluation, **if enough stored cells exist that no calibration and no design choice has used;
if not, stop after the SPEC and name the GPU cells**.

**No stored cell qualifies on either layout** (section "Held-out cells"). So this round stops here:
- no `configs/monitor_thresholds_v7.yaml`;
- no calibration run;
- no held-out evaluation.

The next round does those steps, in that order, under this SPEC unchanged. It needs about 3 GPU-hours (section "Cost"),
when the GPU is ours.

## The question (NT-382)

`gap_growth` and `val_far_below_baseline` fire in the early-stopping patience epochs, whose weights are never served
(D-011). NT-370 showed it on the reference layout (`runs/experiments/monitor_oos_v1/REPORT.md`; D-083):
- v3's values fired on 4 of 6 held-out cells (`gap_growth`) and on 2 of 6 (`val_far_below_baseline`);
- every one of those alarms fell in the patience epochs.

Criteria (BACKLOG NT-382):
1. The two detectors judge the gap at the best epoch, or up to it, or by another statistic that the SPEC of a new
   calibration states before any run.
2. A new frozen file calibrated by R_W. On held-out cells that no calibration used, both detectors are within budget on
   both layouts, and NT-357's full-block overfit still fires.

The lead's amendment fixes the order (this SPEC, then the file, then the held-out evaluation). The statistic is a
parameter that a thresholds file turns on, so v1 to v6 keep today's behaviour exactly.

## The statistic (criterion 1; in code on `nt-382`)

A detector's `params` may carry `grace_epochs: G`, a whole number of epochs, 0 or more. Without it, or with `null`, the
detector is today's function (v1 to v6 have no such key).

**The run serves its best epoch B** by the served-epoch rule, read in one place: `served_epoch_rule()` in
`src/neural_trade/training/monitor.py`.
- Today this is `val_loss`, minimum, when the run's `CALLBACKS` holds `early_stopping` (D-011: the trainer restores the
  best-validation weights). The best is the first strict minimum among finite values.
- Without a restoring stopper, the run serves its last epoch, and every epoch is judged.
- After NT-103 merges, the last line of `served_epoch_rule` (`return DEFAULT_SERVED`) returns the run's
  `EPOCH_SELECT_METRIC` rule instead. That is the only line to change.

**The judged epochs.** Over a whole run they are every epoch j <= B (up to the served epoch) and every epoch
j > B + G. The G epochs after B are not judged: early stopping with patience G stops there and serves B. A run with a
longer patience, or without early stopping's stop, is judged again from epoch B + G + 1 on.

**Live, epoch by epoch.** At epoch e, let b(e) be the best epoch so far. Epoch j is judged once j <= b(e) for some
e >= j, or once j - b(j) > G. That set only grows. Each epoch's value is the detector's value on the history up to that
epoch: `fn(h[:j])`, exactly today's value for that epoch.
- At epoch e the detector reports the worst value among the epochs newly judged at e.
- A new best epoch can judge the earlier grace epochs at once. The alarm then names them in its detail
  (`[judged: epoch j comes before epoch B, the best val_loss epoch so far]`).
- At the run's end the judged set equals the retrospective set above. So a run's worst judged value is the same live
  and in a replay.
- A run whose rows lack the served metric is skipped with a reason (a `skipped` record), never judged on a guess.

**Evidence that v1 to v6 are unchanged:**
- `tests/fixtures/nt382_replay_before.json.gz` holds every epoch-detector value and every alarm of 102 development cells
  replayed under v1 to v6 by the BASE code (68bfe934): 612 replays, 58,696 values, 1,822 alarm records.
- `tests/test_monitor_grace_nt382.py` replays them with the new code and requires every value and every alarm to be
  identical: 3 cells in the fast suite, all 102 in the slow one.
- The record is `runs/impl_logs/nt-382/replay_before.txt`.

## What v7 is

v7 is v6 (`configs/monitor_thresholds_v6.yaml`, sha256 7d35a768...) with these changes only:
- `version: 7`, and a header that names this SPEC and its calibration output;
- v4's `reference` layout entry, added to v6's `layouts` block before its `binance_timed` entry, as in v4. v6's
  `binance_timed` entry is v4's, byte for byte. A run on the reference layout then matches `reference`; the
  `grad_share_*` have no `reference` value, so they keep their top-level values there, as under v6;
- `gap_growth` params `{"epochs": 3, "grace_epochs": 6}`, and `val_far_below_baseline` params
  `{"min_epoch": 2, "grace_epochs": 6}`;
- the two detectors' `layout_thresholds` for `binance_timed` and `reference`, set by R_W (below) on the run statistic
  under that grace.

Every other line is v6's, byte for byte. That includes the two detectors' top-level values for a run on no listed
layout (1.868 and 0.5401, v2's): they are not recalibrated, and with grace they judge fewer epochs than v6's do.

**Why G = 6:**
- 6 is the default `EARLY` (patience) on both layouts.
- On a run that early stopping ends, the 6 epochs after B are exactly the patience epochs, whose weights are never
  served.
- G is fixed in the frozen file, not read from the run. A run with a longer patience (NT-357's full-block overfit has
  `EARLY` 40) is judged again from B + 7 on, as the lead's proposal asks.

v7 loads by path only. It is not registered by name and is not the default: the default is a later decision (D-083).

## Calibration cells (development data)

The rule, applied by `calibration_cells.py` to `census.json` (output `calibration_cells.json`, printed in
`calibration_cells_stdout.txt`). A cell calibrates v7 on its layout when all of these hold:
- an earlier monitor study used it: v4's calibration, NT-370's held-out cells, NT-356's cells, NT-421's cells, or
  NT-357's reference calibration;
- it is healthy and not injected;
- it is not a positive control (NT-421's `dir_x0001` cell);
- its `result.json` is done when it has one (NT-370's health rule);
- it is the D-073 default network;
- it runs the layout's schedule: `EARLY` 6 with `EPOCHS` 14 (Binance timed) or 20 (reference).

| layout | cells | windows | from | R_W: k = floor(0.05 (W + 1)) - 1 |
|---|---|---|---|---|
| binance_timed | 83 | 39 | v4's 42, NT-370's 15, NT-356's 15, NT-421's 11 | 1: the 2nd most extreme window; rate at most 2/40 |
| reference | 17 | 4 (tscv folds -1 to -4) | NT-357's 11 (fold -1, seed 42), NT-370's 6 | -1: no rank reaches 5% |

Left out: 7 injected or positive-control cells, 2 three-epoch pilots of NT-356, NT-370's 3 runs that failed in scoring,
and 43 older-network reference runs of v3's calibration.

**The rule R_W** (NT-370; `rw_rule` in `scripts/calibrate_monitor.py`, NT-383):
- A run's statistic is its worst judged epoch under `grace_epochs: 6`, with the detectors' other params (v4's and
  v6's: `epochs` 3, `min_epoch` 2). The replay reads the
  stored rows with the run's own layout and served-epoch rule: `per_window_worst(..., params=...)` and `run_context`.
- A window's statistic is the most extreme over its runs.
- With W windows, the threshold is the (k + 1)-th most extreme window statistic. Then the structural bound applies
  (`LAYOUT_STRUCTURAL`: `gap_growth` 0.5, `val_far_below_baseline` 0.25 nats): the threshold is the larger of the two.
  It is rounded outward to 4 significant digits (`round_outward`).
- On the reference layout W = 4, so no rank reaches 5%. The rule then takes the most extreme window, or the structural
  bound if that is larger, and records `reaches_alpha: false`. Only the held-out cells measure that layout's rate.

The calibration is a CPU replay of stored rows. The next round commits its driver (`calibrate_v7.py`) and output
(`calibration/calibration_v7.json`), then writes v7 from v6's text with exactly the changes above. It commits the file
alone and records its sha256 in `thresholds_v7.sha256`. Nothing about the held-out cells is known when it does.

## Held-out cells (criterion 2)

### No stored cell qualifies

`census.py` lists every stored run with a monitor record: 367 runs in 33 stores (`census_stdout.txt`). It reads configs
and file lists only. `candidates.py` groups the unused healthy cells, and `windows.py` shows which used set holds each
of their windows (`windows_stdout.txt`):
- **Binance timed, default network:**
  - NT-107's control arm (7) and NT-417's control arm (2) sit on the 9 windows of grid A, with seed 0.
  - Those are the windows and the seed of v4's 9 grid-A calibration cells (`funnel_night_v1_screen`), the same
    network, and those cells' window statistics are published in `monitor_oos_v1/calibration/calibration_v4.json`.
    So their outcome is partly known before any evaluation. Not held out.
  - NT-312's 6 and NT-354's 5 cells are on grid B's fold -10, a calibration window. Several are 4-epoch or failed runs.
  - NT-415's 6 cells have `EPOCHS` 6, and 4 of them have no monitor files.
- **Binance timed, other networks or LRs:**
  - NT-107's `window_sigma` and `ratio_floor` arms, NT-408's four LR arms and NT-417's `compact` arm.
  - All are on grid A's windows, with seed 0, and are not the default network at the default LR.
- **Reference:**
  - 3 NT-424 timing cells: fold -1, 4 of 20 epochs logged, no `result.json`, a calibration window.
  - 2 NT-357 injected overfits.
  - No healthy default-network cell on this layout is unused.
- **Other layouts:**
  - NT-417's `train90` arm has `TRAIN_MINUTES` 129,600, so it is on no listed layout.
  - One tiny CPU run.

The reference layout has 5 windows in all, the tscv folds of the bundled 30-day file:
- fold -1 is its test fold (D-020);
- fold -5's training block (1,269 windows) is an overfit by construction (NT-370's SPEC).

So its held-out cells can only be new seeds on folds -2 to -4. That is also the population every future reference run
belongs to.

### The GPU cells this SPEC needs

**Binance timed: 13 cells, one per fresh window, each with its own seed** (D-090 point 3).
- The six grids sit 7,425 or 7,426 minutes apart (B, H1, A, H2, B', and H3 = B + 37,128 minutes). `design.py` lists
  every window of grids B to H3, folds -10 to -2.
- A window is fresh when no used set holds it and its OOS block ends at least 80 bars (D-034) before the test fold's
  OOS block. 13 are fresh:
  - H1:-7 and H2:-3, which NT-370 planned but did not run;
  - B':-5, -4 and -3;
  - H3:-10 to -3.
- B':-2 and H3:-2 reach the test fold's OOS block and are not usable.
- Settings: NT-370's held-out Binance overrides (`configs/scenarios/monitor_oos_v1_bt_h1.yaml`), with the grid's
  `FOLD_STARTS` (H3: B's starts plus 37,128 minutes, then the test fold's 2026-07-22T20:12). The cell's fold, and seed
  100 + its position among the Binance cells below (101 to 113).

**Reference: 9 cells.** Dev folds -2, -3 and -4, each with three seeds never used on this layout. The stored reference
seeds are 11, 12, 42 and 777. The seeds are 201 to 209, one per cell. Settings: NT-370's reference overrides
(`configs/scenarios/monitor_oos_v1_ref_s13.yaml`: the shipped defaults with `MONITOR_MODE: soft`).

**Both layouts:**
- the default network on the fast cuDNN path (no `DETERMINISTIC_GRU`: a false-alarm count is not a paired verdict,
  D-082);
- `PROBE_GRADIENTS` off;
- `MONITOR_MODE: soft` with the default thresholds (v2), so no alarm stops a cell;
- v7 is replayed afterwards on the stored rows;
- one cell per process, on the merged head that holds v7.

The next round generates one scenario file per cell from the tables below and commits them before the first launch, as
NT-421's `make_cell_specs.py` did.

**The order.** Interleaved, so that a budget stop still leaves cells on both layouts:

| # | cell | # | cell | # | cell | # | cell |
|---|---|---|---|---|---|---|---|
| 1 | B H3:-10 s101 | 7 | B H1:-7 s104 | 13 | B H3:-4 s107 | 19 | B B':-3 s110 |
| 2 | R -2 s201 | 8 | R -2 s204 | 14 | R -2 s207 | 20 | B H3:-7 s111 |
| 3 | B B':-5 s102 | 9 | B H3:-6 s105 | 15 | B H2:-3 s108 | 21 | B H3:-5 s112 |
| 4 | R -4 s202 | 10 | R -4 s205 | 16 | R -4 s208 | 22 | B H3:-3 s113 |
| 5 | B H3:-8 s103 | 11 | B B':-4 s106 | 17 | B H3:-9 s109 | | |
| 6 | R -3 s203 | 12 | R -3 s206 | 18 | R -3 s209 | | |

(B: Binance timed, grid:fold; R: reference, fold; s: seed.)

**The budget rule:**
- A cell launches only if the GPU time used so far, plus the longest stored wall of its layout, stays within 10,800 s
  (the 3-hour cap). The longest stored walls are Binance 621 s and reference 407 s, or a longer wall seen in this
  study.
- A cell that fails in scoring (MemoryError) is re-run once, as NT-370 did. Its time counts.
- The held-out set is the healthy cells that ran.
- A layout with fewer than 6 healthy held-out cells gets no verdict, and criterion 2 is then not met.

### Cost

From `design_stdout.txt`. The stored walls are all in the machine's slow regime (NT-415, question N):
- Binance: NT-421's held-out walls (median 570 s, longest 600 s);
- reference: NT-370's walls (median 361 s, longest 407 s).

| design | at the median walls | at the longest walls |
|---|---|---|
| 13 Binance + 9 reference (this SPEC) | 2.96 GPU-h | 3.18 GPU-h |
| 13 Binance + 6 reference | 2.66 GPU-h | 2.85 GPU-h |

- In the slow regime the budget rule may stop before the last Binance cells (positions 19 to 22).
- After question N's reboot the cells should be shorter; no fast-regime wall of these layouts is quoted here.
- The calibration and the evaluation are CPU replays of stored rows.

## The evaluation (fixed now)

1. **Health.** NT-370's rule: `result.json` done, finite rows. An unhealthy cell is reported with its reason and leaves
   the denominators.
2. **Replay.** Each held-out cell goes through `MonitorCore` in soft mode under v7: its stored rows, its own layout and
   served-epoch rule. A cell counts as an alarm for a detector when that detector fires at least once. v4 is replayed
   the same way, for information: how many alarms the grace and the new values remove.
3. **The budget test** (D-083's), per layout and detector, with m healthy cells and y alarms:
   - over budget when P(Bin(m, 0.05) >= y) < 0.05;
   - within budget otherwise.
   - The REPORT gives y/m, that P, and the two-sided 95% Clopper-Pearson interval (NT-421's convention).
4. **The positive control.** NT-357's full-block overfit, `runs/experiments/nt357_full_overfit/runs/
   20261203T232547Z-62c32ca7-c309b1e6-full40r`, is replayed under v7. It passes when `gap_growth` and
   `val_far_below_baseline` each fire at least once.
   - Its best epoch is 3. Under v3 both fired from epochs 11 and 12, with peaks 1.595 and 2.596 (NT-357's REPORT).
   - It is development data, a regression check rather than a held-out test.
5. **Criterion 2 is met** when both detectors are within budget on both layouts and the positive control passes.
   Otherwise it is not met, and the REPORT says which part failed.
6. **No tuning after the held-out numbers.** v7 is frozen before the first held-out cell launches. A failing result is
   reported as it is; a new file would be v8, with a new SPEC and new held-out cells.

## What a count can show (D-070; NT-421's REPORT)

From `design_stdout.txt`:

| m | over budget from y | power at a true rate of 10% / 20% / 30% / 50% | 95% CP upper end of 0/m |
|---|---|---|---|
| 6 | 2 | 0.114 / 0.345 / 0.580 / 0.891 | 0.459 |
| 9 | 3 | 0.053 / 0.262 / 0.537 / 0.910 | 0.336 |
| 13 | 3 | 0.134 / 0.498 / 0.798 / 0.989 | 0.247 |

- **What it shows.** With 13 Binance cells and 0 alarms, the false-alarm rate is below 24.7% at 95%. With 9 reference
  cells, it is below 33.6%. So the test catches gross misses, such as v3's 4 of 6 on the reference layout.
- **What it does not show:**
  - It does not show that the rate is at most 5%. With 0 alarms that needs m >= 59 cells on new windows, and the stored
    year has 13 fresh windows left (question B's data would supply more).
  - The test treats cells as independent. Neighbouring Binance windows, 5.2 days apart, share about 25 of their 30
    training days with each other and with calibration windows. The reference cells are new seeds on the calibration windows themselves.
    So the nominal level is approximate (D-090's point about shared data, stated, not corrected).
- **What R_W's bound means.** It is the expected rate for a new run on a new window, assuming windows are exchangeable;
  on Binance that is at most 2/40. On the reference layout there is no such bound (W = 4).

## Not claimed

- The default stays v2 (D-083). v7 is opt-in by path.
- The top-level values for a run on no listed layout are not recalibrated.
- `grad_share_*`, the step detectors and the hard alarms are v6's; the held-out cells test only the two overfitting
  detectors.
- No speed claim: the statistic adds a few microseconds of Python per epoch and no per-step work.

## Files

- This SPEC.
- `census.py`, `census.json`, `census_stdout.txt`: every stored run's metadata and who used it.
- `candidates.py`: the unused candidates, by layout, network and store.
- `windows.py`, `windows_stdout.txt`: the windows of each used set and of each candidate.
- `design.py`, `design_stdout.txt`: the window lattice, the fresh windows, the budget test's power and the cost.
- `calibration_cells.py`, `calibration_cells.json`, `calibration_cells_stdout.txt`: the calibration cells.
