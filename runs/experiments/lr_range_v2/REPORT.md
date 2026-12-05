# lr_range_v2 REPORT: today's defaults against their LR bands (NT-329 criteria 1 and 3)

> Written by the lead on 2026-12-05 from the text the `experimenter-maths` agent returned. The harness refuses a
> subagent's write of a report file. The content is the experimenter's, unchanged, except this note and the lead's
> decision at the end. **The lead's decision (D-086):** the measured band file (6eb550a8) is withheld. The commit
> 3adb3bc3 restores the placeholder, because the two warnings it would add to every default run are within the edge's
> noise (F1) and a sweep confound (F2). The next band comes from a lr_range_v3 SPEC (NT-404).

- **SPEC:** `runs/experiments/lr_range_v2/SPEC.md` (5f6de772, sha256 09d597005d36287cc906a96afc7e53236a6072cf1266049d955f355a750a621e). It was not edited.
- **Pinned code:** worktree `D:/Разобрать/nt/nt_exp_329`, branch `nt-329-exp`, head 0288ad6c. That is 91332b07 plus the driver; src, tests, configs and scripts are equal to 64c3fb63.
- **Run on:** 2026-12-05, 02:35-02:59 UTC, on the fast default path (`DETERMINISTIC_GRU: false`, SPEC section 6: "Not a verdict").

**Setup**
- Data: the local long file `Bitcoin_BTCUSDT.csv` (sha256 67966a49...; not Binance, NT-308).
- BTC/USDT 1-minute bars (`RESAMPLE_MINUTES 1`), `LOOKBACK 60`, horizons [10, 15, 20].
- Screen layout: `N_FOLDS 2`, fractions 0.1, `MAX_SEQUENCE_COUNT 4500`, `FOLD_INDEX -2`, tscv.
- Training block: n_train 360 windows, batch 256.
- Config: `configs/default.yaml` with `--set CSV_PATH=Bitcoin_BTCUSDT.csv` (gru_attention, adam/adam, `GRAD_CLIP_NORM 20`, calibration on).
- Every test ran the preflight and passed it with 0 warnings.
- Identity 0c2119911b2b35b9: shared by all 9 tests and both re-runs.
- Sweep (SPEC section 2): 1e-6 to 1.0, 20 steps per decade (121 steps), beta 0.9, divergence at s > m + 3|m|.
- The configured LRs, read at run time from each test's `lr_range.json` `configured` block and from `configs/default.yaml` through the CLI loader: `LR` 0.001, `INDICATOR_LR_MULT` 5.0, so the indicator LR is 0.005.

**The 9 tests** (slice, seed). `k` is the step index; per-test band = [lr_at_min/10 if interior, lr_diverge/3; censored at 1/3].

Main sweep:

| # | run id | slice | seed | status | lr_at_min (k) | lr_diverge (k) | band |
|---|---|---|---|---|---|---|---|
| 1 | 20261205T023556Z-0288ad6c-1430ac0d-lr-range-20210519T2300-s0 | 2021-05-19 | 0 | ok | 0.0100 (80) | 0.178 (105) | [0.00100, 0.0593] |
| 2 | 20261205T024254Z-0288ad6c-653f2333-lr-range-20210519T2300-s1 | 2021-05-19 | 1 | ok | 0.00447 (73) | censored | [0.000447, 0.333 c] |
| 3 | 20261205T024435Z-0288ad6c-83f7d3f4-lr-range-20210519T2300-s2 | 2021-05-19 | 2 | ok | 0.00224 (67) | censored | [0.000224, 0.333 c] |
| 4 | 20261205T024638Z-0288ad6c-054f1ee0-lr-range-20230715T0000-s0 | 2023-07-15 | 0 | ok | 0.0141 (83) | censored | [0.00141, 0.333 c] |
| 5 | 20261205T024823Z-0288ad6c-d640834d-lr-range-20230715T0000-s1 | 2023-07-15 | 1 | ok | 0.0141 (83) | 0.562 (115) | [0.00141, 0.187] |
| 6 | 20261205T024947Z-0288ad6c-ef5fd9c5-lr-range-20230715T0000-s2 | 2023-07-15 | 2 | ok | 0.0112 (81) | censored | [0.00112, 0.333 c] |
| 7 | 20261205T025117Z-0288ad6c-822f6c24-lr-range-20241205T0000-s0 | 2024-12-05 | 0 | ok | 0.00891 (79) | censored | [0.000891, 0.333 c] |
| 8 | 20261205T025253Z-0288ad6c-9e4da8d5-lr-range-20241205T0000-s1 | 2024-12-05 | 1 | ok | 0.0141 (83) | 0.112 (101) | [0.00141, 0.0374] |
| 9 | 20261205T025413Z-0288ad6c-b4a62e10-lr-range-20241205T0000-s2 | 2024-12-05 | 2 | ok | 0.0141 (83) | 0.708 (117) | [0.00141, 0.236] |

Indicator sweep (the main LR fixed at 0.001; no test diverged):

| # | status | lr_at_min (k) | band |
|---|---|---|---|
| 1 | ok | 0.794 (118) | [0.0794, 0.333 c] |
| 2 | min_at_end | 1.0 (120) | [none, lower_censored; 0.333 c] |
| 3 | ok | 0.891 (119) | [0.0891, 0.333 c] |
| 4 | ok | 0.562 (115) | [0.0562, 0.333 c] |
| 5 | ok | 0.891 (119) | [0.0891, 0.333 c] |
| 6 | ok | 0.501 (114) | [0.0501, 0.333 c] |
| 7 | ok | 0.794 (118) | [0.0794, 0.333 c] |
| 8 | min_at_end | 1.0 (120) | [none, lower_censored; 0.333 c] |
| 9 | ok | 0.631 (116) | [0.0631, 0.333 c] |

**The aggregated band** (SPEC section 4; `configs/lr_bands_v1.yaml`, commit 6eb550a8, sha256 32a61e92e591415db181c4dc318d1bd5a93323ef65012528360adb8b8667fd2d; withheld by D-086):

| group | lower edge | edges given | upper edge |
|---|---|---|---|
| main | 0.00112 | 9 of 9 tests (median 0.0011220, rounded down) | null, upper_censored: 5 of 9 tests did not diverge |
| indicator | 0.0794 | 7 of 9 tests (2 min_at_end) | null, upper_censored: 9 of 9 |

**Today's defaults against it**

| LR | value | position | factor |
|---|---|---|---|
| main `LR` | 0.001 | below | 1.12 |
| indicator `LR x INDICATOR_LR_MULT` | 0.005 | below | 15.9 |

Both upper edges are censored, so no "too high" check is possible with this file.

**Timings (criterion 1).** `gpu_part_s` = build + calibration/compile + both sweeps; the first sweep's first step carries the trace. The census is CPU time, reported apart. "CPU" is system CPU: before the launch / mean during the sweeps (our own process included).

| run | census | wall (s) | gpu_part_s | build / calib / trace | sweeps main / indicator (s) | sec_per_step | preflight (s) | CPU |
|---|---|---|---|---|---|---|---|---|
| test 1, fresh process | cold | 155.4 | 96.2 | 5.1 / 4.4 / 14.1 | 47.7 / 39.0 | 0.3087 | 31.7 | 4.5% / 10.0% |
| test 1 re-run A2 (timing only) | warm | 123.4 | 96.1 | 4.4 / 2.8 / 13.8 | 48.3 / 40.6 | 0.3215 | 0.03 | 6.1% / 29.9% (max 53.6) |
| test 1 re-run A3 (timing only) | warm | 117.1 | 91.2 | 4.4 / 2.8 / 13.6 | 46.7 / 37.4 | 0.2881 | 0.04 | 4.6% / 9.0% |

- A2 was not quiet: another process ran alongside it (about 30% CPU, and commit up to 57.7 GB against about 38 GB for a warm test). A3 repeats it on a quiet machine.
- The 9 band tests:
  - `gpu_part_s`: 96.2, 93.8, 84.0, 97.5, 83.4, 83.3, 88.2, 79.9, 81.3 s (median 84.0, max 97.5).
  - `sec_per_step`: 0.281-0.326 s (median 0.295).
  - The first test of each process took 88-98 s; later tests in the same process 80-84 s.
- The three commands' wall times: 155.4 s (1 test), 204.1 s (2 tests), 561.9 s (6 tests). Mean CPU during sweeps: 10.0%, 8.4%, 8.4%.
- GPU memory peaked at 4.1 GB. GPU utilisation averaged 18-27%: the step is launch-bound.
- Machine before each launch: GPU fb 576-804 MB, median sm 0-2%; commit 25.6-26.4 GB; C: 14.0-14.6 GB free; CPU 3.7-6.1%. The driver waited once, for CPU at 46%.
- The cold census raised the commit charge from 25.6 to 50.6 GB (5 CPU subprocesses).
- The range test's `sec_per_step` is its own step: one traced train_step, a host copy and a sync per step. It is not the trainer's `sec_per_step` and is not a D-018 measurement.

**The preflight's `lr_band` findings on a default run with the measured file** (before D-086 withheld it).
- `check_lr_band` on `configs/default.yaml` (reference layout) finds identity 0c2119911b2b35b9: the band applies, status "checked".
- It gives two warnings, never blocking:
  - "the main LR (LR) = 0.001 lies below its band [0.00112, open], by a factor of 1.12";
  - "the indicator LR (LR x INDICATOR_LR_MULT) = 0.005 lies below its band [0.0794, open], by a factor of 15.9".
- Every default run, on any layout, would record both in `preflight.json` and count them in `status.json` `preflight_warnings`.

**Independent re-derivation.** `check_band.py` implements SPEC sections 2-4 from the SPEC's text, not from the package code. Over the 9 tests' raw curves it checks the schedule, the fixed LR, s_k, the divergence, k_min, the status and each sweep's band, then the aggregate against the band file: 0 mismatches. It writes `check_band.json`.

**Post-hoc diagnostics** (`diagnostics.py`, `diagnostics.json`; descriptive only, not SPEC rules, nothing here changes the band)
- **Noise of the main lower edge.**
  - The per-test edges, sorted: 0.000224, 0.000447, 0.000891, 0.00100, 0.00112, 0.00141 (x4). 4 of 9 are at or below 1e-3.
  - The order-statistic interval of the median, [x(2), x(8)] = [0.000447, 0.00141], has 96.1% coverage for independent tests and contains 1e-3. The 9 tests share 3 slices, so the real uncertainty is wider.
  - By slice, lr_at_min was 0.0022-0.0100 on the volatile May-2021 slice (all its edges at or below 1e-3) and 0.0089-0.0141 on the 2023 and 2024 slices.
- **Run to run** (slice 2021-05-19, seed 0, same code and config, 3 runs):
  - main lr_at_min 0.0100, 0.00398, 0.00794 (k 80, 72, 78: a 2.5x spread);
  - main lr_diverge 0.178, 0.141, 0.282;
  - indicator lr_at_min 0.794, 0.891, 0.251.
- **Main sweeps.** In each band test the smoothed loss was 25% above its minimum by LR 0.025-0.040, and it rose 51%-245% above the minimum before the end. The 4x rule fired in only 4 of 9, hence the censored upper edge.
- **Indicator sweeps.**
  - The 7 interior minima lie 1-6 steps (0.05-0.3 decades) below the top of the sweep.
  - From the minimum to the last step the smoothed loss rose by only 0.2%-22%; in 4 of 7 by at most 2.2%.
  - 87%-91% of each indicator sweep's descent had happened by the configured indicator LR (step 74, 5.0e-3), while the main group trained at 1e-3.

**GPU time.** 16.2 GPU-minutes of `gpu_part_s` over 11 runs; 19.4 minutes of command wall time with the GPU held. The estimate before the first launch was 20-25 minutes; the item's cap is 3 GPU-hours.

**Deviations**
1. **Two timing-only re-runs of test 1 with the census warm** (A2, A3), in `runs/experiments/lr_range_v2/timing_runs/`, outside the band's glob `runs/*`.
   - SPEC section 6 asks for the warm wall time, which the RUNBOOK's three-step recipe does not give. A2 was loaded, so A3 repeated it quietly.
   - Neither enters the band. They cost about 3.6 GPU-minutes.
2. **The long file came in through an NTFS hard link** (`D:/Разобрать/nt/nt_exp_329/Bitcoin_BTCUSDT.csv`, git-ignored), so the SPEC's `CSV_PATH=Bitcoin_BTCUSDT.csv` was used verbatim. No data changed.
3. **The run directories live in the pinned worktree,** at the SPEC's relative path. Every file in them is light and tracked on the branch, so nothing exists only on this machine.
4. **A driver** (`driver.py`, committed at 0288ad6c before any launch) wrapped the RUNBOOK's three commands, which ran verbatim, with the machine checks and the timing record (`driver_timing.jsonl`).

## Findings for the lead (the experimenter's)

- **F1: main LR 1e-3, "below" by 1.12.** This is inside the edge's measured noise:
  - 4 of 9 per-test edges are at or below 1e-3, and the median's 96% interval [0.000447, 0.00141] contains it;
  - one test's edge moves 2.5x across identical runs;
  - the edges split by regime (the 2021 slice all at or below 1e-3);
  - SPEC section 7 does not claim that the lowest-loss edge of a 360-window block carries over to the reference layout.

  So the measurement does not show that 1e-3 is too low.
- **F2: indicator LR 5e-3, "below" by 15.9.** This is v2's own confound in a milder form:
  - the minima sit 1-6 steps below the top of the sweep, and the rises after them are shallow;
  - about 90% of the descent is done by 5e-3 because the main group keeps training;
  - v2 excludes only a minimum exactly at the end, which happened in 2 of 9 tests.

  By SPEC section 4 such an edge is "below the onset of harm, not a speed optimum", weaker evidence than the main edge. It does not show that the periods barely move at 5e-3. The indicator multiplier (x5, D-074) is neither supported nor refuted: the loss barely responds to the indicator LR from 1e-6 to about 0.25 while the main group trains.
- **F3: both upper edges are censored.** No "too high" warning is possible with this file.
- **F4: the consequence of merging 6eb550a8.** Every default run carries the two warnings above, which the measurement does not support. They never block, and the comparator does not refuse such runs. Options:
  - (a) Merge as is and document the two warnings as known and weak.
  - (b) Merge the runs and records, but keep the placeholder on `remediation/plan`, with a revert commit of 6eb550a8 so the measured file stays in history. Then write `lr_range_v3`, committed alone:
    - an indicator sweep with the main LR frozen (qa-deep's reproduction found interior minima that way), or a minimum interior margin of about 10 steps;
    - a noise rule for warnings, for example warn only when the order-statistic interval excludes the configured LR, or when the factor exceeds the measured run-to-run spread.

    Its measurement (about 20 GPU-minutes) writes `lr_bands_v2.yaml`, and the preflight must then be pointed at it.
  - (c) Hold the merge until (b) is decided.

  The experimenter recommends (b): it keeps D-064's freeze and avoids permanent warnings that no evidence supports.
- **F5 (P3, `training/preflight.py`).** The indicator warning says "the run may barely move these weights", like the main one. SPEC section 4 words it as "the periods may barely move" and calls it weaker evidence; the message says neither.
- **F6 (implementer).** Pin the active band file's sha256 in a test.
- **F7 (for a v3).** On the fast path each test's edges carry run-to-run noise. `DETERMINISTIC_GRU` would remove that part (about +34% per step, D-082); the seeds still differ.

## Files and commits (branch `nt-329-exp`, merged as c149bd94)

- 0288ad6c: the driver. c5271ada: the 11 runs' light files (77 files), `driver_timing.jsonl`, `check_band.py`, `diagnostics.py` and `diagnostics.json`. 6eb550a8: `configs/lr_bands_v1.yaml`, alone (withheld by 3adb3bc3, D-086). 62dc4c22: `check_band.json`. 334a81ad: a lint fix to `check_band.py`; its output is unchanged.
- Timing re-run ids: 20261205T023953Z-0288ad6c-1430ac0d-lr-range-20210519T2300-s0 (A2) and 20261205T025750Z-0288ad6c-1430ac0d-lr-range-20210519T2300-s0 (A3).
- Agent: experimenter-maths (Opus 5.5 max), about 38 minutes, 332k tokens (harness count).

## The lead's decision (D-086)

Option (b). The measured file stays in history (6eb550a8) as this study's record and is never edited; 3adb3bc3 restores the
placeholder with a note, so no default run carries the two unsupported warnings. NT-404 writes lr_range_v3 (committed
alone): an indicator sweep with the main group frozen, a noise rule for the warnings, F5's wording and F6's pin; its
measurement writes `configs/lr_bands_v2.yaml`, and the preflight is pointed at it after QA.

## Errata (2026-12-05, the lead, from qa-deep's PASS on this measurement, `D:/Разобрать/nt/nt_qa/nt329m/`)

1. "Timings": "the first test of each process took 88-98 s; later tests in the same process 80-84 s" mislabels test 7
   (88.2 s), which is the first test of a new slice inside process C, not the first of its process. Later tests in the
   same process took 79.9-88.2 s. No criterion changes.
2. "Main sweeps": "it rose 51%-245% above the minimum before the end" is the largest rise before the divergence step.
   The rise from the minimum to the last step before the divergence is 38-245%.
3. qa-deep's addition: the main factor 1.12 is exactly one step of the sweep's grid (10^(1/20) = 1.122), so that
   warning sits at the schedule's resolution (NT-404 criterion 5).
4. (2026-12-05, from NT-404's SPEC, checked by the lead.) F4 (b) says qa-deep's frozen-main reproduction "found
   interior minima". That curve (`D:/Разобрать/nt/nt_qa/nt329/runs_indonly/`, 61 steps of the indicator sweep with
   the main LR at 1e-10) is within its batch noise: the detrended sd over the first 30 steps is 4.0% of the loss,
   against a 3.1% descent of the smoothed curve to its minimum. D-086's other reasons stand. lr_range_v3's SPEC
   answers it with an inference-mode curve on the whole training block (NT-404).
