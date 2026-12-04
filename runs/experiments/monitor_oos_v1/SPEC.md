# monitor_oos_v1: SPEC (NT-370; fixed 2026-12-04 before any GPU time and before any new out-of-sample rate)

NT-370's three criteria: (1) the rule for k at small n; (2) each detector's out-of-sample rate on cells no calibration
used, within its stated budget or the budget restated with its interval; (3) any new file frozen alone, v1-v3 kept.
Decisions: D-064 (frozen files), D-074 reading 3, D-081 (v2 is the default), D-082 (no DETERMINISTIC_GRU outside verdict
studies), D-020 (no test fold for any choice), D-024 (3 GPU-hours per item). Role: `experimenter-maths` (D-077).

- **Code.** Worktree `D:/Разобрать/nt/nt_exp_370`, branch `nt-370-exp` from `remediation/plan` 3980a2f4. The branch
  changes nothing under `src/` or `tests/`.
- **Order.** This SPEC is committed alone. Then the scripts, the census and the scenario files. Then v4 (CPU only),
  committed alone. Only then the held-out cells train, and only then are their values read.

## What is known, and what it means

1. **The k = 0 rule on the Binance timed layout.** v2 sets `gap_growth` and `val_far_below_baseline` at the worst of 18
   cells (k = 0). qa-deep counted 2 fires on 24 held-out funnel cells against a "limit" of floor(0.05 x 24) = 1. That
   limit is the in-sample rule, not a test of an out-of-sample count.
   - If the 24 runs were exchangeable with the 18, the number of fires would follow a beta-binomial BetaBin(24, 1, 18).
     It has mean 1.26, and P(2 or more fires) = 0.32.
   - If the threshold's true rate were exactly 5%, P(2 or more of 24) = 0.34.
   - So 2 of 24 does not show that the rate exceeds 5%. It does not show the rate is below 5% either: the Clopper-Pearson
     95% interval of 2/24 is 1.0-27%.
2. **v1's rule is anti-conservative out of sample.** v1's rule (`calibrate_monitor.derive`) leaves at most k = floor(0.05
   n) calibration runs beyond the threshold. On a new run exchangeable with the n calibration runs, the expected
   false-alarm rate is (k + 1)/(n + 1).
   - That rate is 5% only when 0.05 (n + 1) is a whole number (n = 19, 39, 59).
   - Elsewhere it is above 5%: 9.5% at n = 20, 7.3% at n = 40, 7.0% at n = 42.
3. **Runs are not exchangeable.**
   - Runs on one fold window share its data. On fold -8, v2's two seeds gave `gap_growth` 1.868 and 0.774 (monitor_v2
     REPORT). Fires cluster by window.
   - Windows overlap. The three stored grids of fold starts are offset from one another by one OOS block (14,851
     minutes, 10.3 days): B (monitor_v2 and acc_recheck_binance), A (the funnel's screen) and B' (the funnel's
     confirmation). A training block of one grid therefore shares about 20 or 9 of its 30 days with a block of
     another grid. Within one grid the 30-day training blocks are 30.9 days apart and do not overlap, but a window's
     validation block lies inside the next window's training block.
4. **`p_up_collapsed` on the reference layout** fires under v2 on 6 of the 44 healthy stored reference runs that
   evaluate it (qa-deep). All six are NT-336 bisection runs at commits before NT-323. In-sample detail
   (`pup_population.py`, run on v3's 54 calibration runs before this SPEC, committed right after it):
   - All six run the pre-D-073 network: the glorot direction skip, unstandardised, no trunk input norm.
   - Each fires at horizon h2, at epoch 2 or 3. The minority call is 1.44-1.90% of the validation windows.
   - At that epoch:
     - the validation mean P(up) at h2 is 0.33-0.35, while the validation base rate is 0.463;
     - the training mean P(up) is 0.49-0.54, at its own base rate of 0.49-0.51;
     - the validation direction loss at h2 is 0.737-0.750 nats, above ln 2 = 0.693.
     So the head's output on validation moved to one side while its training output did not. That is the phenomenon the
     detector names ("P(up) collapsed to one side").
   - The 11 healthy stored reference runs of the default network (the D-073 bundle; the same fold -1 and seed 42) have
     statistics 0.061-0.299 (median 0.19). None comes near 0.02. Their validation mean P(up) at h2 stays within
     0.44-0.59.
   - Among the 33 evaluated runs of other networks, 6 fire (by commit: feab7d87 3 of 4, abe61fee, b5127e35 and ea9fd5ee
     1 of 3 each, and none at the other five commits).

## The rule for k at small n (criterion 1)

**Rule R_W: rank thresholds over fold windows.** It applies to every soft detector whose threshold comes from healthy runs
by an order statistic (today `gap_growth` and `val_far_below_baseline`; the others keep their structural bounds and
margins).

1. **The unit is the fold window.** A window is one training block of the layout, named by the first bar of its training
   block.
   - Each run's statistic is v1's: its worst epoch (the largest for a gt detector, the smallest for lt).
   - Each window's statistic is the most extreme of its runs' statistics: the maximum for gt, the minimum for lt.
2. **k.** With W windows and the budget alpha = 0.05, k = floor(alpha (W + 1)) - 1.
3. **The threshold** is the (k + 1)-th most extreme window statistic. Then, as v1: the stricter of it and the detector's
   structural bound (the larger for gt, the smaller for lt; `calibrate_monitor.LAYOUT_STRUCTURAL` for these two: 0.5 and
   0.25 nats), rounded outward to 4 significant digits.
4. **Its guarantee.** Suppose windows are exchangeable and the new run is one seed on a new window. Then the expected
   false-alarm rate is at most (k + 1)/(W + 1) <= alpha, whatever the correlation of runs within a window.
   - Why: each window's statistic is at least as extreme as any one of its runs. So the threshold is at least the
     (k + 1)-th most extreme value of a sample with one run per window, and that sample is exchangeable with the new
     run.
   - The rate of the frozen threshold itself varies with the calibration draw. Its bound has the distribution
     Beta(k + 1, W - k), and its 5%-95% range is reported.
5. **Below W = 19 no rank threshold reaches 5%** (k < 0). Then:
   - a detector with a structural bound keeps it;
   - otherwise its threshold is the most extreme window, and its budget is restated as 1/(W + 1), with the 5%-95% range
     of Beta(1, W);
   - "more cells" means more WINDOWS, not more seeds.
6. **Considered and not chosen:**
   - Rank rule over runs (k = floor(alpha (n + 1)) - 1). It is exact only for exchangeable runs, which point 3 above
     rules out.
   - A smoothed order statistic (Harrell-Davis) or a parametric tail (a log-normal prediction bound). Neither has a
     finite-sample guarantee, and with these n the tail model cannot be checked. Not used for any threshold; the REPORT
     may show the log-normal bound as information.

| windows W | k | expected rate at most | Beta(k+1, W-k) 5%-95% |
|---|---|---|---|
| 9 (v2's cells) | none: 1/(W+1) | 10.0% | 0.6%-28.3% |
| 18 | none: 1/(W+1) | 5.3% | 0.3%-15.3% |
| 19 | 0 | 5.0% | 0.3%-14.6% |
| 23 (v4's cells, below) | 0 | 4.2% | 0.2%-12.2% |
| 39 | 1 | 5.0% | 0.9%-11.6% |

For comparison, v2's 18 cells under exchangeable RUNS (k = 0 of n = 18): 5.3%, 0.3%-15.3%. Under windows (W = 9): 10%.

**Not guaranteed by R_W:** windows of one year of data overlap (point 3 above), so they are not independent draws.
- If windows less than a month apart behaved as one, the effective count would be the 9 non-overlapping periods
  (positions p = fold + 10 of the 30.9-day grid), and the bound 1/10.
- The held-out cells (below) measure the rate on new windows of this year. Each of them shares about 25 of its 30
  training days with each of its two neighbouring calibration windows, so their rate may sit closer to the in-sample
  rate than a new year's would. No other data exist for this layout.

## Populations (fixed now)

**The population of a thresholds file** is what its stated rates refer to, and what a threshold may be calibrated on:
healthy runs of the default network on the file's layout.

- **The default network:** the D-073 bundle (`DIRECTION_SKIP_INIT: logistic`, `DIRECTION_SKIP_STANDARDIZE: true`,
  `DIRECTION_DEEP_ZERO_INIT: true`, `VARIANCE_CONTEXT: true`, `TRUNK_INPUT_NORM: standardize`,
  `LAMBDA_EXTENDED_TREND: 0`), with every other network key at its default.
- **Code:** commits from 006d0d20 (funnel_night_v1, the first runs of the bundle as confirmed) to 3980a2f4. An
  assumption, not tested here: these commits train the bundle the same way. 006d0d20 predates NT-323 but set the six
  values explicitly, and the training items merged since record their golden checks in BACKLOG.
- **Healthy:**
  - `result.json` says done;
  - `metrics.jsonl` passes `calibrate_monitor.is_healthy`;
  - the run trained to its protocol's end (early stopping or `EPOCHS`), not cut short by a harness;
  - for a held-out cell, also: `monitor.json` (v2, mode soft), `steps.jsonl` and `probe.jsonl`, with no non-finite
    record.

  An alarm never makes a run unhealthy: health is defined without the detectors being measured.

**Old-code runs do not belong to the population (the decision NT-370 asks for).** Every run of another network is
outside it, whatever its code: the six firing bisection runs, the rest of the bisection, `nt074_gpu_check`,
`nt114_gpu_check`, and the OLD, noVC and noTIN arms of `nt323_speed`. Truncated runs are outside too: the 4-epoch
`nt323_speed` NEW arms. Why:

1. **The stated rate is a promise about the runs the trainer makes by default.** v2 is the trainer's default (D-081).
   The current trainer runs the pre-D-073 network only when an experiment asks for that arm.
2. **The six alarms are true.** In those runs the validation P(up) moved to one side at h2 while the training P(up) sat
   at its base rate, and the validation direction loss rose above ln 2 (point 4 above). The detector reports what it is
   for.
   - Calibrating on these runs would lower the threshold to the old network's level, which blunts the detector exactly
     where it was right.
   - A likely mechanism is the old network's input scale shift between training and validation (acc_recheck C1;
     NT-107). That is a reading, not tested here.
3. **A run's statistic is its worst epoch, so a truncated run has had fewer chances to fire.** Including it would bias
   the rate downward.

**Consequences:**
- `p_up_collapsed` keeps its structural bound, 0.02, in v4.
- On the stored reference runs of its population (11 bundle runs, in sample) it fires on none.
- The held-out cells below measure it out of sample.
- Its rate on other networks, 6 of 33 stored reference runs, is reported as information about those arms, not against
  the budget.

## The budget per detector (fixed now)

| detectors | severity | budget alpha | threshold kind (v4) |
|---|---|---|---|
| `loss_spike`; `p_up_constant`, `sigma_collapse`, `sigma_explode`, `gru_saturation` | soft | 5% per run | margin rules on v2's cells (tiny_rule) |
| `loss_flat`, `oscillation_clipped`, `value_share_low`, `value_share_high`, `p_up_collapsed`, `periods_at_bounds`, `lambda_at_clamp` | soft | 5% per run | structural bounds |
| `gap_growth`, `val_far_below_baseline` | soft | 5% per run | reference: structural (v3); binance_timed: R_W (v4) |
| `grad_share_low`, `grad_share_high` | soft | 5% per run | structural; **not evaluated here** (probe off; NT-356) |
| `loss_growth`, `divergence` | hard | 1% per run | structural bound; margin with floor |

- The budget holds on each layout the file covers, for runs of its population.
- A hard alarm stops a run, so its budget is a fifth of a soft one.
- **v2 and v3 under R_W** (their binance_timed overfitting thresholds are the worst of 18 runs on W = 9 windows, and no
  structural bound binds): R_W cannot give them 5%. Their budget there is restated now as at most 1/10 on a new window
  (Beta(1, 9): 0.6%-28.3%), or at most 1/19 = 5.3% if runs were exchangeable. The held-out test below still judges them
  against 5%.

## v4 (the only new file; CPU, before any GPU time)

**v4 = v3 with one change:** the binance_timed `layout_thresholds` of `gap_growth` and `val_far_below_baseline` are set
by R_W.

**The calibration set: 42 healthy cells of the default network on the Binance timed layout, on 23 windows** (run ids in
the appendix):
- NT-333's 18 cells (grid B: 9 windows x seeds 0 and 1). v2 and v3 were calibrated on these.
- The funnel's 24 hygiene cells (grid A: 9 windows x seed 0; grid B': 5 windows x seeds 0-2). v1's calibration included
  them, and v2 held them out.

Their stored configs differ from the NT-333 cells only in `FOLD_STARTS`, the paths and NT-325's `PREFLIGHT` key
(checked 2026-12-04). R_W gives W = 23, so k = 0: the threshold is the most extreme of the 42 runs, then the structural
bound, then rounded outward. The expected rate on a new window is at most 1/24 = 4.2%.

**What stays the same:**
- Every other line of v3: the layouts, every other detector, the reference values 0.5 and 0.25.
- The top-level thresholds 1.868 and 0.5401, used for a run on no listed layout. v4 changes nothing outside the Binance
  timed layout.
- The header gets the version, the rule and the calibration set, and `version: 4`.

**Mechanics** (`calibrate_v4.py`):
1. Write v4 from v3's text. Each substitution is checked, and nothing else in the `detectors:` block may change.
2. Freeze the file alone, before any held-out cell is read. Its sha256 (LF bytes, as `load_thresholds` hashes) goes into
   the commit message, `thresholds_v4.sha256` and the REPORT.
3. v1, v2 and v3 stay as they are.
4. Registering `v4` by name in `core/config.py` and `training/monitor.py` (with its sha256 pin) is an implementer's item.
   Until then a run selects it by path: `MONITOR_THRESHOLDS: configs/monitor_thresholds_v4.yaml`.

**Checks on the calibration set (in sample):**
- v4 replayed on the 42 cells fires no detector on any cell. The probe and step detectors are checked on the 18 cells
  that have those files. A failure means the derivation is wrong: no file is written.
- Information, reported:
  - leave one window out, with R_W on the other 22 windows: the fires on the left-out window's runs, summed over the 23
    windows;
  - leave one period out, over the 9 non-overlapping periods;
  - the share of variance between windows and between periods (one-way ANOVA estimators) of the two statistics;
  - whether R_W on the 42 cells would change any other epoch detector (expected: no, since the structural bounds bind).

## The held-out cells (criterion 2)

**New cells; none existed before this SPEC:**
- They are new fold windows, or new seeds on new folds.
- Every cell is the default network, code 3980a2f4, on the fast cuDNN path (no `DETERMINISTIC_GRU`, D-082).
- `PROBE_GRADIENTS` is off (the default).
- `MONITOR_MODE: soft`, so every alarm is recorded and none stops a run. The hard detectors are counted too, and the
  monitor changes no trained number.
- `MONITOR_THRESHOLDS` is the default (v2); v2, v3 and v4 are replayed afterwards.
- One cell per process: `scenario run <spec> --store D:/Разобрать/nt/nt_exp_370/runs --max-cells 1`.

**Binance timed layout, 18 cells, 18 new windows (one seed each):**
- **Grid H1** (`configs/scenarios/monitor_oos_v1_bt_h1.yaml`): starts 7,426 minutes after grid B's, between grids B and
  A. Folds -10 to -2, seed 11.
- **Grid H2** (`..._bt_h2.yaml`): starts 22,277 minutes after grid B's, between grids A and B'. Folds -10 to -2, seed 12.
- Every block fits the data with no dropped window (`data_layout`, checked 2026-12-04).
- The last OOS block ends by 2026-09-27, before the test fold's OOS block (2026-10-02 to 10-12). Fold -1 is not run.

**Reference layout, 12 cells.** The shipped defaults: the bundled 30-day file, TimeSeriesSplit, batch 256, at most 20
epochs with early stopping 6. Dev folds -2, -3 and -4 (training blocks of 22,977, 15,741 and 8,505 windows), seeds 11 to
14, one scenario per seed (`..._ref_s11.yaml` to `..._ref_s14.yaml`). Not run:
- fold -1, the reference setup's test fold (D-020);
- fold -5: its training block is 1,269 windows, smaller than the 2,048-window block with which NT-357 INJECTED an
  overfit, so it is an overfit by construction, not a healthy run.

No stored run is on these folds with these seeds: the stored default-network reference runs are fold -1, seed 42.

**Stored runs not used as held out** (information only):
- the 6 NT-312 runs and 5 NT-354 runs of the default network on the Binance timed layout. Each is fold -10, seed 0 of
  grid B, which is a calibration cell's window and seed. Four are set to 4 epochs, three carry the gradient probe
  (NT-373; two of them logged one epoch), and three run `DETERMINISTIC_GRU`;
- NT-357's three reference runs, which are injected overfits.

## Analysis (fixed now)

1. **The held-out healthy list** follows the rule above. An unhealthy cell is reported with its reason and leaves the
   denominators.
2. **Replay.** Each held-out cell goes through `MonitorCore` in soft mode, for v2, v3 and v4, in the layout its stored
   config is on (`calibrate_monitor.run_context(..., thresholds=...)`). The order is as the live callback fed it: each
   epoch's `steps.jsonl` windows, then the epoch row, which is `metrics.jsonl` merged with that epoch's `probe.jsonl`
   statistics.
   - A detector **fires** on a cell if it raised any alarm.
   - It is **evaluated** on a cell if it produced a value.
3. **Live check.** v2's replay must reproduce each cell's live `alarms.jsonl` (detector, severity, epoch, step and
   value). If it does not, that detector's numbers are reported as unverified.
4. **The test (criterion 2), per (file, layout, detector).** m healthy cells evaluate the detector; y of them fire.
   - p = P(Binomial(m, alpha) >= y), with alpha from the budget table.
   - **Within budget** if p >= 0.05.
   - **Over budget** if p < 0.05. The file's rate for that detector and layout is then restated as y/m with its
     Clopper-Pearson 95% interval.
   - Every result carries y/m and that interval.
   - No correction for the number of detectors: a correction would make "over budget" harder to reach, and that is the
     wrong direction for a false-alarm budget.
   - On the reference layout, fires on one fold may cluster, which makes the binomial test reject more easily (the
     conservative direction for a budget). The number of folds with a fire is reported beside it.
5. **Power, at 5% one-sided.**

   | layout | m | over budget from | power at a true 20% | at 25% | at 30% | upper 95% bound at 0 fires |
   |---|---|---|---|---|---|---|
   | binance_timed | 18 | 4 fires | 0.50 | 0.69 | 0.84 | 18.5% |
   | reference | 12 | 3 fires | 0.44 | 0.61 | 0.75 | 26.5% |

   - A hard detector (1%) is over budget from 2 fires on either layout.
   - These sets catch gross misses only. "Within budget" means "not shown to exceed", and its interval says how far
     the rate could be.
6. **Information (no decision):**
   - for `gap_growth` and `val_far_below_baseline` on binance_timed, the tail probability of y under each rule's
     predictive distribution:
     - v2 and v3: BetaBin(m, 1, 18) over runs and BetaBin(m, 1, 9) over windows;
     - v4: BetaBin(m, 1, 42) and BetaBin(m, 1, 23);
   - every detector's worst value per held-out cell against each file's threshold (the margins);
   - the share of cells with any soft alarm;
   - `p_up_collapsed`'s held-out minima on both layouts;
   - the log-normal prediction bound of the two rank statistics.

## Recommendation for the trainer's default (the rule fixed now; the decision is the lead's)

- The REPORT recommends the newest of v2, v3 and v4 whose every evaluated detector is within budget on both layouts'
  held-out cells.
- If none is, it recommends the one with the fewest over-budget (detector, layout) pairs, with ties going to the newer.
- Beside it, the REPORT states what the choice costs in sensitivity:
  - v2's overfitting thresholds cannot fire on the reference layout (NT-357);
  - on the Binance timed layout, v4's are at least v2's.

## GPU budget (D-024: 3 GPU-hours for the whole item; none used before this SPEC)

- **Estimate, from stored walls.**
  - A Binance timed cell: 228-354 s, mean 276 s (NT-333's 18 cells); 405-435 s with the CPU loaded (NT-312).
  - A reference cell: about 300-400 s for fold -1 (NT-336's CLI runs trained 10 epochs in 307 s, plus start-up and
    scoring); folds -2 to -4 train on 28-76% of fold -1's windows. An estimate: 250-350 s.
- **The order.** Rounds of (H1, H2, reference) six times, then (H1, H2) three times. The reference slots are seed 11's
  three folds, then seed 12's. These are the 24 core cells, 1.8-2.7 GPU-hours.
- **Then** seed 13's and seed 14's reference cells (6), only while the budget rule allows.
- **The budget rule.** GPU time is each cell process's wall, launch to exit (`cells_wall.tsv`).
  - A cell is launched only if the time used so far plus the longest cell so far is at most 2.85 h (10,260 s).
  - A stop by this rule is recorded with the cells it left out. The analysis uses the cells that ran, with m stated.
- **The machine.**
  - One GPU job at a time.
  - Before each cell, `nvidia-smi dmon -s um -c 10` must show a median sm of at most 30% and fb of at most 2,000 MB. The
    driver waits while that fails, and stops after 2 hours of waiting.
  - D: must keep 2 GB free.
  - The owner's other project is never touched.
  - The driver stops at a cell that does not end `done`.
- **No timing claims:** other agents run CPU suites today. The CPU load before each cell is recorded.

## What this study cannot show

- The overfitting detectors' sensitivity on the Binance timed layout (NT-357 measured it on the reference layout only).
  A higher v4 threshold there trades sensitivity for the stated rate.
- `grad_share_*` (NT-356).
- Data outside 2025-10..2026-10 for the Binance timed layout, and the reference layout's fold -1.
- A rate below about 18% (Binance) or 26% (reference) with 95% confidence: see the power table.

## Deliverables

- This SPEC, alone.
- `census.py` and `census.json`: the stored runs' metadata only; no detector value.
- `pup_population.py` and `pup_population.json` (in sample, above).
- The six scenario files `configs/scenarios/monitor_oos_v1_*.yaml` (two Binance grids, four reference seeds).
- `run_cells.sh` and `cells_wall.tsv`.
- `calibrate_v4.py` and its `calibration/` outputs.
- `configs/monitor_thresholds_v4.yaml`, committed alone, with `thresholds_v4.sha256`.
- `oos_eval.py` and its `oos/` outputs.
- The held-out cells' light files (NT-010).
- `REPORT.md` against this SPEC.

Nothing here changes after the first GPU cell. A deviation goes into the REPORT with its reason.

## Appendix A: v4's calibration cells (Binance timed layout, default network, 42 runs on 23 windows)

`runs/scenarios/monitor_v2_noprobe/` (NT-333, code 31e4106a; grid B; the light files are in the main checkout):

- `20261203T153645Z-31e4106a-f4bc6c8b-noprobe__f-10__s0-97af37`
- `20261203T154130Z-31e4106a-bfba2ee2-noprobe__f-10__s1-97af37`
- `20261203T154649Z-31e4106a-8484763a-noprobe__f-6__s0-97af37`
- `20261203T155105Z-31e4106a-dd291e17-noprobe__f-6__s1-97af37`
- `20261203T155530Z-31e4106a-0a39d67e-noprobe__f-2__s0-97af37`
- `20261203T155948Z-31e4106a-f2645811-noprobe__f-2__s1-97af37`
- `20261203T160407Z-31e4106a-5250c572-noprobe__f-8__s0-97af37`
- `20261203T160824Z-31e4106a-400017b4-noprobe__f-8__s1-97af37`
- `20261203T161318Z-31e4106a-7a34af50-noprobe__f-4__s0-97af37`
- `20261203T161726Z-31e4106a-ae7dfa82-noprobe__f-4__s1-97af37`
- `20261203T162216Z-31e4106a-558990a2-noprobe__f-9__s0-97af37`
- `20261203T162707Z-31e4106a-c061878f-noprobe__f-9__s1-97af37`
- `20261203T163218Z-31e4106a-840c6dc1-noprobe__f-5__s0-97af37`
- `20261203T163618Z-31e4106a-9ba20c65-noprobe__f-5__s1-97af37`
- `20261203T164148Z-31e4106a-4bcf8a8a-noprobe__f-3__s0-97af37`
- `20261203T164749Z-31e4106a-35208446-noprobe__f-3__s1-97af37`
- `20261203T165245Z-31e4106a-44385b2a-noprobe__f-7__s0-97af37`
- `20261203T165754Z-31e4106a-13c074ce-noprobe__f-7__s1-97af37`

`runs/scenarios/funnel_night_v1_screen/` (code 006d0d20; grid A, seed 0):

- `20261201T175919Z-006d0d20-6c1f435d-hygiene__f-10__s0-7613b1`
- `20261201T180348Z-006d0d20-243bd07e-hygiene__f-9__s0-7613b1`
- `20261201T180816Z-006d0d20-414b0390-hygiene__f-8__s0-7613b1`
- `20261201T181243Z-006d0d20-5baaf598-hygiene__f-7__s0-7613b1`
- `20261201T181729Z-006d0d20-fd0a0406-hygiene__f-6__s0-7613b1`
- `20261201T182155Z-006d0d20-b19716fd-hygiene__f-5__s0-7613b1`
- `20261201T182622Z-006d0d20-d99ca4ae-hygiene__f-4__s0-7613b1`
- `20261201T183050Z-006d0d20-d7b8fbeb-hygiene__f-3__s0-7613b1`
- `20261201T183518Z-006d0d20-5c44e35f-hygiene__f-2__s0-7613b1`

`runs/scenarios/funnel_night_v1_confirm/` (code 006d0d20; grid B', seeds 0-2):

- `20261201T200823Z-006d0d20-3884bc80-hygiene__f-10__s0-ea9dd3`
- `20261201T201516Z-006d0d20-7ea10afb-hygiene__f-10__s1-ea9dd3`
- `20261201T202318Z-006d0d20-6d01c55e-hygiene__f-10__s2-ea9dd3`
- `20261201T203028Z-006d0d20-92b3b2fd-hygiene__f-9__s0-ea9dd3`
- `20261201T203647Z-006d0d20-9d5c4c5a-hygiene__f-9__s1-ea9dd3`
- `20261201T204206Z-006d0d20-97ddf2e5-hygiene__f-9__s2-ea9dd3`
- `20261201T204941Z-006d0d20-7fe61ec0-hygiene__f-8__s0-ea9dd3`
- `20261201T205726Z-006d0d20-854bd776-hygiene__f-8__s1-ea9dd3`
- `20261201T210234Z-006d0d20-1e78a0fd-hygiene__f-8__s2-ea9dd3`
- `20261201T210853Z-006d0d20-879413db-hygiene__f-7__s0-ea9dd3`
- `20261201T211356Z-006d0d20-f4449142-hygiene__f-7__s1-ea9dd3`
- `20261201T212031Z-006d0d20-15cf82d8-hygiene__f-7__s2-ea9dd3`
- `20261201T212736Z-006d0d20-1ec626e3-hygiene__f-6__s0-ea9dd3`
- `20261201T213237Z-006d0d20-9c3fbf4e-hygiene__f-6__s1-ea9dd3`
- `20261201T213909Z-006d0d20-28d400d3-hygiene__f-6__s2-ea9dd3`

A window is (grid, fold): grid B = `FOLD_STARTS` from 2025-10-17T09:15, grid A from 2025-10-27T16:46, grid B' from
2025-11-07T00:17; all at 44,553-minute spacing. The periods (diagnostic) are the 9 positions p = fold + 10, each holding
at most one window of each grid.

## Appendix B: the held-out cells (named by scenario and cell key; the REPORT lists their run ids)

- `monitor_oos_v1_bt_h1`: `default__f{-10,-6,-2,-8,-4,-9,-5,-3,-7}__s11`. Starts 2025-10-22T13:01 + p x 44,553 min.
- `monitor_oos_v1_bt_h2`: `default__f{-10,-6,-2,-8,-4,-9,-5,-3,-7}__s12`. Starts 2025-11-01T20:32 + p x 44,553 min.
- `monitor_oos_v1_ref_s11` to `_s14`: `default__f{-2,-4,-3}__s{11..14}`.
