# lr_range_v3 REPORT: today's defaults against the v3 LR band (NT-404 point 2)

> Written by the lead from the text the `experimenter-maths` agent returned (the harness refuses a subagent's write of a report file).

> **Read first (the lead, 2026-12-05, after qa-deep PASS on 0ee8ad42).** The sections up to "The deviation" describe
> the state before NT-414's fix, while the band file was held: their main `L*` of 5.01e-4 and "6.0 grid steps" come from
> the package's candidate. The final state is in the last two sections, "The deviation, resolved" and "The lead's
> review". `configs/lr_bands_v2.yaml` (a0967b09) has main `L*` 6.31e-4, today's main LR 1e-3 is 4.0 grid steps above it,
> and no warning fires on today's defaults.

- **SPEC:** `runs/experiments/lr_range_v3/SPEC.md` (bd9fd577, sha256 `b02a71580140d5a4efca7a2c9f7ee55fd9fce7e2436f635b9568bf64053046da` of its LF bytes). It was not edited.
- **Pinned code:** d2122560 (NT-407's v3 options, merged as 94c3c368, with NT-337 and NT-399/400/401). The runs' head is 05c64ec4: d2122560 plus the driver; `src`, `configs`, `scripts` and `tests` differ from d2122560 by 0 lines. The worktree is `D:/Разобрать/nt/nt_exp_404`, branch `nt-404`.
- **Run on** 2026-12-05, 13:13:57-14:10:02 UTC. All runs used `--other-group frozen --curve eval`. Every band test ran with `DETERMINISTIC_GRU: true`.

## In brief

- **No warning on today's defaults.**
  - Main `LR` 1e-3 sits 6.0 grid steps above the main `L*` (5.01e-4). The main `U*` is null: 7 of 12 tests never diverged or gave no upper edge.
  - The indicator LR 5e-3 has no bound. The frozen-main indicator curve kept falling up to LR 1.0 in 11 of 12 tests (`min_at_end`), and the 12th is a `plateau`. So `L*` and `U*` are both null.
- **The indicator's "no warning" comes from censoring.** It is not evidence that 5e-3 is adequate.
- **Stop rules.**
  - S1: test 1's `gpu_part_s` was 211.4 s, under 300.
  - S2: the deterministic mode cost +47.5% per train step, under +50%.
  - S3: 45.7 GPU-minutes in total, under 75.
- **Re-run.** Test 1's deterministic re-run is bit-identical: 242 rows, 13 curve columns, every group summary.
- **One deviation, held for the lead: `configs/lr_bands_v2.yaml` is not written.**
  - The package's band command marks test 9's main sweep `frozen_moved`. No weight of the frozen group moved: the guard's `nonfinite_grad_steps` counter, a non-trainable metric variable, did.
  - Under the SPEC's own definition (section 2: "every variable of the frozen group") that sweep is `ok`. Main `L*` is then 6.31e-4 (k 76) instead of 5.01e-4 (k 74).
  - Today's LRs give no warning either way. Because the file is frozen once committed (D-064), the package's output is committed as `band_candidate_package.yaml` until the lead chooses (section "The deviation"; the lead's decision is at the end).

## Setup

- **Data:** the local long file `Bitcoin_BTCUSDT.csv`, sha256 `67966a49634fa0a591f6fa188ec330797297d9b399b68c96b36bef06f1f50008` (v2's file; not Binance, NT-308), linked into the worktree by an NTFS hard link.
- **Bars and horizons:** BTC/USDT 1-minute bars, `LOOKBACK 60`, horizons [10, 15, 20].
- **Layout:** the screen layout (`N_FOLDS 2`, fractions 0.1, `MAX_SEQUENCE_COUNT 4500`, `FOLD_INDEX -2`, tscv). `n_train` was 360 in every test, at batch 256.
- **Config:** `configs/default.yaml` with `--set CSV_PATH=Bitcoin_BTCUSDT.csv --set DETERMINISTIC_GRU=true`.
  - `LR` 0.001 and `INDICATOR_LR_MULT` 5.0, read at run time, so the indicator LR is 0.005.
  - `GRAD_CLIP_NORM` 20, adam and adam, the calibration pass on.
- **Identity:** `7dce833ad9a3a9b5` in all 14 runs, the value qa-deep recomputed for today's default.
- **Sweep:** 1e-6 to 1.0, 20 steps per decade (121 steps), beta 0.9.
- **The curve and the frozen group:** the curve is the whole block's inference-mode objective after each step, and the other group sits at LR 0.0.
- **Preflight:** every test passed with 0 warnings. The `lr_band` record says `no_band_measured`: the preflight still reads v1's placeholder.
- **The 12 slices and seeds** follow SPEC section 7: the first day of every fourth month, 2018-05-01 to 2022-01-01, seed i on slice i. No spare slice was needed.

## The 12 band tests

`k` is the step index. Edges: lower `lr_at_min / 10` (status `ok` only), upper `lr_diverge / 3` (`c`: censored at 1/3). `move` is `ind_logit_move` in logit units: at the indicator sweep's `k_min`, and at k = 74 (5.01e-3, the step of the configured indicator LR).

| # | slice | seed | main status | main k_min | lower edge | k_div | upper edge | descent | rebound |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2018-05-01 | 0 | ok | 81 | 1.122e-3 | - | 0.333 c | 0.480 | 0.333 |
| 2 | 2018-09-01 | 1 | ok | 82 | 1.259e-3 | 119 | 0.297 | 0.507 | 1.060 |
| 3 | 2019-01-01 | 2 | ok | 80 | 1.000e-3 | 102 | 0.0420 | 0.417 | 1.518 |
| 4 | 2019-05-01 | 3 | ok | 70 | 3.162e-4 | - | 0.333 c | 0.437 | 1.462 |
| 5 | 2019-09-01 | 4 | ok | 78 | 7.943e-4 | 119 | 0.297 | 0.518 | 1.050 |
| 6 | 2020-01-01 | 5 | ok | 83 | 1.413e-3 | 110 | 0.105 | 0.422 | 0.603 |
| 7 | 2020-05-01 | 6 | ok | 82 | 1.259e-3 | - | 0.333 c | 0.516 | 0.250 |
| 8 | 2020-09-01 | 7 | ok | 82 | 1.259e-3 | - | 0.333 c | 0.426 | 0.533 |
| 9 | 2021-01-01 | 8 | **frozen_moved** (package); `ok` by the SPEC's definition | 76 | none (SPEC: 6.310e-4) | - | none (SPEC: 0.333 c) | 0.413 | 0.577 |
| 10 | 2021-05-01 | 9 | ok | 83 | 1.413e-3 | - | 0.333 c | 0.419 | 0.230 |
| 11 | 2021-09-01 | 10 | ok | 80 | 1.000e-3 | 120 | 0.333 (diverged at the last step) | 0.454 | 0.422 |
| 12 | 2022-01-01 | 11 | ok | 74 | 5.012e-4 | - | 0.333 c | 0.539 | 0.526 |

| # | indicator status | k_min | descent | rebound | move at k_min | move at k 74 | flat start, max over k <= 40 of abs(E_k / E_0 - 1) |
|---|---|---|---|---|---|---|---|
| 1 | min_at_end | 120 | 0.117 | 0 | 3.664 | 0.0448 | 1.8e-4 |
| 2 | min_at_end | 120 | 0.119 | 0 | 2.996 | 0.0453 | 2.2e-4 |
| 3 | min_at_end | 120 | 0.049 | 0 | 3.316 | 0.0471 | 8.7e-5 |
| 4 | min_at_end | 120 | 0.133 | 0 | 3.338 | 0.0448 | 2.5e-4 |
| 5 | plateau | 118 | 0.093 | 0.0013 | 2.996 | 0.0461 | 4.8e-4 |
| 6 | min_at_end | 120 | 0.035 | 0 | 3.296 | 0.0429 | 1.1e-4 |
| 7 | min_at_end | 120 | 0.112 | 0 | 3.367 | 0.0464 | 1.3e-4 |
| 8 | min_at_end | 120 | 0.055 | 0 | 2.802 | 0.0450 | 1.1e-4 |
| 9 | min_at_end | 120 | 0.086 | 0 | 2.912 | 0.0440 | 1.8e-4 |
| 10 | min_at_end | 120 | 0.125 | 0 | 3.178 | 0.0478 | 2.6e-4 |
| 11 | min_at_end | 120 | 0.067 | 0 | 2.815 | 0.0450 | 4.5e-4 |
| 12 | min_at_end | 120 | 0.184 | 0 | 3.384 | 0.0421 | 2.8e-4 |

Run ids (`runs/experiments/lr_range_v3/runs/`):

1. `20261205T131413Z-05c64ec4-7bed336c-lr-range-20180501T0000-s0`
2. `20261205T132437Z-05c64ec4-2b2d0dc4-lr-range-20180901T0000-s1`
3. `20261205T132822Z-05c64ec4-a06043f3-lr-range-20190101T0000-s2`
4. `20261205T133139Z-05c64ec4-56bf1538-lr-range-20190501T0000-s3`
5. `20261205T133513Z-05c64ec4-ec2449ce-lr-range-20190901T0000-s4`
6. `20261205T133845Z-05c64ec4-2e801f93-lr-range-20200101T0000-s5`
7. `20261205T134214Z-05c64ec4-d83ae3ce-lr-range-20200501T0000-s6`
8. `20261205T134550Z-05c64ec4-bd73ef47-lr-range-20200901T0000-s7`
9. `20261205T134925Z-05c64ec4-2a8032ff-lr-range-20210101T0000-s8`
10. `20261205T135302Z-05c64ec4-e6f7069e-lr-range-20210501T0000-s9`
11. `20261205T135638Z-05c64ec4-d1857d5a-lr-range-20210901T0000-s10`
12. `20261205T140010Z-05c64ec4-131e9093-lr-range-20220101T0000-s11`

- No test masked a loss term, in the steps or in the evaluations (`masked_train` and `masked_eval` 0 throughout).
- **Frozen checks.** In every indicator sweep the 108 main variables stayed bit-identical. In every main sweep the 54 indicator logits stayed bit-identical, and `ind_logit_move` was exactly 0 at every step. The one breach is test 9's `total:0` (next section).
- **The indicator curves start flat.** Until LR 1e-4 the evaluation moved by at most 0.05%, as the SPEC's noise-free curve intends.
- **Logit movement at the configured LR.** By k = 74 the logits had moved 0.042-0.048 units. That is the SPEC's estimate of about `9.2 x lr` = 0.046 per logit.

## The deviation: test 9's `frozen_moved` (held for the lead)

**What happened.**
- Test 9's main sweep record has `frozen_group_unchanged: false`, but its `frozen_check` shows otherwise:
  - the frozen group itself is unchanged: 54 indicator logits, `n_changed` 0, `max_abs_change` 0.0;
  - `non_trainable_unchanged` is false, and `non_trainable_changed` is `["total:0"]`.
- The curve shows 4 steps (k 114, 116, 117 and 120; LR 0.50-1.0) with both pre-clip norms exactly 0. There the finite-gradient guard zeroed the whole update, while the training loss stayed finite (7.04-7.65).
- No other sweep of the 14 runs has such a step.

**The cause (inferred from the code; not checked by loading the model).**
- The model has 5 non-trainable weights: the 4 fitted statistics (trunk norm and direction-skip mean and std) and `total:0`.
- `total` is the state variable of `CustomTrainModel.nonfinite_grad_steps`, a `tf.keras.metrics.Sum` that counts the steps the guard zeroed.
- NT-407's check compares every `model.non_trainable_weights` entry, so the counter's move marked the sweep `frozen_moved`.

**By the SPEC's text the status is `ok`.**
- Section 2: "every variable of the frozen group must equal its value at the sweep's start, bit for bit. Otherwise that sweep's status is `frozen_moved`". Section 3: "the frozen group's weights changed". Neither happened.
- A guard-zeroed step with a finite loss is not a divergence under section 3.
- So the curve rules give `ok`: `k_min` 76, `descent` 0.413, `rebound` 0.577, no divergence. The edges are lower 6.310e-4 and upper censored.

**Effect on the band.**

| group | edge | package (test 9 `frozen_moved`) | SPEC definition (test 9 `ok`) |
|---|---|---|---|
| main | `L*` | 5.0119e-4 (k 74) | 6.3096e-4 (k 76) |
| main | `U*` | null | null |
| main | median, for reading | 1.122e-3 | 1.059e-3 |
| indicator | `L*`, `U*` | null, null | null, null |

- Today's main LR 1e-3 is 6.0 steps above `L*` with the package's file, 4.0 with the SPEC's. Neither warns.
- The two files would differ for a main LR between 4.22e-4 and 5.31e-4. Only the SPEC's file warns there, because the warning threshold is `L*` / 10^(1.5/20).

**Options for the lead.**
- (a) **Commit the package's output as `configs/lr_bands_v2.yaml`,** with this deviation recorded. It is the file the SPEC's section 6 command writes. `band_candidate_package.yaml` is that output (`created_utc` 2026-12-05T14:11:23Z); a re-write differs only in `created_utc`.
- (b) **Fix NT-407's check first, then re-run test 9.**
  - The fix: compare the frozen group's variables and the layers' fitted statistics, without metric variables, plus a test with a planted non-finite step. That is an implementer-maths item.
  - Then re-run test 9 alone on the fixed code: about 3.5 GPU-minutes. It is deterministic, so its curve must equal the stored one bit for bit, which also checks the fix.
  - Write the band from 11 stored tests plus the new test 9 directory, giving `L*` 6.31e-4.
- **The experimenter recommends (b).** The frozen record would then agree with the SPEC that defines it. (a) is acceptable if speed matters more, since the two files differ only for main LRs in (4.22e-4, 5.31e-4).

## Today's defaults against the bounds (SPEC section 5, by `check_band.py`)

| LR | value | `L*` | distance to `L*` (steps) | `U*` | outcome |
|---|---|---|---|---|---|
| main `LR` | 1e-3 | 5.012e-4 (package) / 6.310e-4 (SPEC) | -6.0 / -4.0: the LR is above `L*` | null | no warning |
| indicator `LR x INDICATOR_LR_MULT` | 5e-3 | null (0 of 12 `ok`) | - | null | no warning (nothing to compare) |

## Stop rules

| rule | reading | limit | outcome |
|---|---|---|---|
| S1 | test 1's `gpu_part_s` 211.4 s | 300 s | not met |
| S2 | median train-step seconds, test 1 against the fast pilot: 0.48544 / 0.32908 = 1.475 (+47.5%) | +50% | not met, though close |
| S3 | `gpu_part_s` over all 14 runs 2,740.9 s = 45.7 min | 75 min | not met |

- **Beyond S2's definition:** the evaluation cost +75.6% (0.2289 against 0.1303 s), and a whole test's `gpu_part_s` +49.9% (211.4 against 141.0 s).
- **How firm the numbers are:** one interleaved pair on a quiet machine. The CPU was 1.7-2.3% before each run and 6.3-6.4% during the sweeps, our own process included. This is the range test's own step, not D-018 evidence.

## Timings

| run | step | gpu_part_s | build / calib / trace / eval trace (s) | sweep main / indicator (s) | s per step | s per eval | preflight (s) |
|---|---|---|---|---|---|---|---|
| test 1 (det, census cold) | A | 211.4 | 5.4 / 2.9 / 20.0 / 6.5 | 116.1 / 86.9 | 0.4854 | 0.2289 | 42.4 |
| fast pilot (census cold) | B | 141.0 | 4.9 / 2.5 / 15.8 / 4.8 | 77.9 / 55.7 | 0.3291 | 0.1303 | 40.2 |
| tests 2-12 (det, warm) | C | 182.5-211.4 (median 199.7) | 2.6-5.6 / 0.8-2.7 / 14.7-19.3 / 6.2-6.4 | 93.5-115.0 / 85.0-88.3 | 0.4728-0.4887 | 0.2188-0.2305 | 0.0 |
| re-run of test 1 (det, warm) | D | 208.2 | 5.5 / 2.3 / 19.1 / 6.3 | 113.8 / 86.5 | 0.4773 | 0.2327 | 0.0 |

- **Machine before each step:** GPU sm 1-2%, fb 540-587 MB, commit 27.3 GB, C: 13.39 GB free, CPU 1.7-2.3%, no `pytest -n`.
- **During the steps:**
  - GPU utilisation averaged 21-28% (the step is launch-bound), and GPU memory peaked at 5.8 GB (v2: 4.1 GB);
  - the commit peaked at 51.8 and 52.6 GB during the cold censuses of steps A and B, and at 43.2 and 41.6 GB in C and D;
  - C: never fell below 13.38 GB free.
- **Wall time:** the 4 commands took 280.8, 208.1, 2,426.1 and 236.2 s, 52.5 minutes with the GPU held.

## The re-run

`rerun_check.py` compared test 1 (`runs/20261205T131413Z-...`) with its re-run in a fresh process (`timing_runs/20261205T140623Z-05c64ec4-7bed336c-lr-range-20180501T0000-s0`).
- **The curve:** 242 rows by 13 columns, every column except `seconds` and `eval_seconds`, as recorded text.
- **The summaries:** `identity`, `layout`, `configured`, `sweep`, `spec`, `spec_sha256`, `seed`, and every group summary except `seconds`, `sec_per_step` and `sec_per_eval`.
- **Result:** 0 differences. There was no float32 flip.
- **The same cell on the fast path** (the timing pilot) gave main `k_min` 72 against the deterministic path's 81. That is 9 grid steps, 2.8x on the edge, inside v2's run-to-run spread (k 72-80 over three fast runs of one cell). The indicator sweeps of the two paths agreed: `min_at_end`, descent 0.117, move 3.664.

## Against the expected outcome (SPEC section 8)

- **Main "too low": did not fire, as expected.**
  - v3's main edges lie -10 to +3 grid steps from 1e-3 (v2: -13 to +3). The median is 1.06e-3, against v2's 1.12e-3.
  - Only 5 of 12 tests had an edge 2 or more steps above 1e-3; the rule needs 10.
- **Main "too high":** `U*` is null, as expected.
  - 5 tests diverged (at k 102, 110, 119, 119 and 120). The other 7 were censored, or gave no upper edge (test 9).
  - The smallest `lr_diverge` was 0.126 (k 102).
- **Indicator: scenario (b) held.** 11 tests were `min_at_end` and one was a `plateau`, so `L*` is null.
  - The frozen-main indicator curves fell 3.5-18.4%, a real descent on a noise-free curve, and were still falling at LR 1.0.
  - The labelled first-principles estimate, minima near k 100-110 and a warning by 2-6x, was wrong: the minima lie at or beyond the top of the sweep.
  - The scale part of that estimate held: the logit moved about `9.2 x lr` by k 74.
- **The false-warning bound** of SPEC section 5 is unaffected.

## Independent re-derivation

`check_band.py` re-derives everything from the recorded curves and the SPEC's text, not from the package code:
- the schedule;
- the frozen group's LR column (0.0 everywhere);
- the smoothing, the divergence, `k_min`, `descent`, `rebound`, the status and the edges of every sweep;
- `j`, the level, `L*`, `U*` and the medians.

The curve is the recorded `eval_loss`, since graph mode differs from an eager recomputation by up to 2.4e-6 relative (qa-deep on NT-407).
- **With the package's frozen check:** 0 mismatches against all 24 sweep summaries and against `band_candidate_package.yaml`, the rule block included (`check_band_package.json`).
- **With the SPEC's definition:** exactly 5 differences, all in test 9's main sweep: its status, its two edges, the lower edge's step index and the upper edge's censored flag (`check_band_spec.json`).

## GPU time

- **Total:** 2,740.9 s of `gpu_part_s`, 45.7 GPU-minutes, over 14 runs:
  - the 12 band tests, 2,391.7 s;
  - the fast pilot, 141.0 s;
  - the re-run, 208.2 s.
- **Against the estimate:** the SPEC estimated about 40 GPU-minutes (32-54), and the item's cap is 3 GPU-hours.
- The cold censuses (42.4 and 40.2 s) were CPU time, reported apart.

## Deviations from the SPEC's procedure

1. **`configs/lr_bands_v2.yaml` is not written;** see "The deviation". The package's output is committed as `runs/experiments/lr_range_v3/band_candidate_package.yaml`, sha256 `af3aec48435f4c0e585afc4b54192ff68949c328448cbe7f8de20590c00e6940`.
2. **The data file came in through an NTFS hard link,** as in v2, so `CSV_PATH=Bitcoin_BTCUSDT.csv` was used verbatim.
3. **A driver wrapped the SPEC's commands verbatim** (`driver.py`, committed at 05c64ec4 before any launch). It adds the gates of the lead's brief: GPU fb under 2000 MB and sm median at most 30%, commit under 45 GB, C: at least 10 GB, no `pytest -n`, CPU under 15%, and a stop if C: fell below 5 GB (it never did).

## Findings for the lead

- **F1 (P2, NT-407's code).** The frozen check compares every `model.non_trainable_weights` entry, the `nonfinite_grad_steps` metric's `total:0` included. Any sweep in which the guard zeroes a step is therefore marked `frozen_moved`, though no weight moved.
  - Fix: compare the frozen group's variables and the fitted layer statistics, without metric variables, with a test that plants a non-finite step.
  - Until it is fixed, a `frozen_moved` must be read with `frozen_check.n_changed` and `non_trainable_changed`.
- **F2 (v4 idea, not applied).** Test 9's main sweep skipped 4 steps at LR 0.50-1.0 through the guard without a divergence by the SPEC: the training loss stayed finite and the curve kept a minimum at k 76. A later rule could treat a guard-zeroed step as instability (a divergence). It would not change this band: test 9's upper edge was censored, and `U*` is null either way.
- **F3 (for point 3 and the lead's review).** The indicator range test of today's configuration is censored above (`min_at_end`) in 11 of 12 tests, so `lr_bands_v2` can never warn on its indicator LR.
  - With every network weight fixed at initialisation, moving the periods kept lowering the loss up to LR 1.0, where the logits had moved about 3 units, close to their clip range.
  - A lower edge for the indicator LR would need another design, for example a sweep started from a briefly trained network. This is outside v3.
- **F4 (for D-082).** On a quiet machine the deterministic mode cost +47.5% per training step, +75.6% per evaluation and +49.9% per test, from one pair. NT-312 measured +34% on a loaded CPU. D-082's revisit line is +50%.
- **F5.** One cell's main edge differed by 9 grid steps between the fast and the deterministic path. A single test's edge carries several grid steps of run noise, which the order-statistic rule absorbs.

## Files and commits (branch `nt-404`)

| commit | contents |
|---|---|
| bd9fd577 | the SPEC, alone |
| d2122560 | the fast-forward to the pinned code |
| 05c64ec4 | `driver.py`, before any launch |
| 692bcf05 | the 14 runs' light files (98 files) and `driver_timing.jsonl` |
| bab47862 | `check_band.py` with `check_band_package.json` and `check_band_spec.json`; `rerun_check.py` with `rerun_check.json`; `summarize.py` with `summary.json`; `band_candidate_package.yaml` |
| d725fe70 | lint fixes to `rerun_check.py` and `summarize.py`; outputs unchanged |

- **Not committed (git-ignored):** the 4 command logs in `runs/experiments/lr_range_v3/logs/`, and the preflight cache `runs/preflight_cache/`.
- **The timing runs** (`timing_runs/`): the fast pilot is `20261205T131924Z-05c64ec4-95cec247-lr-range-20180501T0000-s0`; the re-run is `20261205T140623Z-05c64ec4-7bed336c-lr-range-20180501T0000-s0`.

## Not verified

- **The deterministic mode's effect** on the edges' distribution (SPEC section 9). Assumed, not tested; one fast and deterministic pair cannot tell.
- **That `total:0` is the `nonfinite_grad_steps` Sum.** Inferred from the code and from the four guard-zeroed steps in exactly that sweep; no TensorFlow ran in this analysis.
- **CI on d2122560:** not waited for, per the brief. (Lead, 2026-12-05: CI is green on d2122560, run 47523345146.)

## The lead's decision on the deviation (2026-12-05, about 19:20)

**Option (b): fix the frozen check, re-run test 9, then write the band.**

- **The code read confirms the cause.** `_ModelSweep.frozen_check` (`src/neural_trade/experiments/lr_range.py`, lines
  1009-1027 at d2122560) folds every `model.non_trainable_weights` entry into `unchanged`. `nonfinite_grad_steps` is a
  `tf.keras.metrics.Sum` on the model (`training/custom_model.py:467`), updated on every step the guard zeroes (`:1101`).
  So the package's `frozen_moved` on test 9 is a defect of the check, not of the sweep: by the SPEC that defines it
  (section 2), the sweep is `ok`.
- **Why not (a).** The band file is frozen once committed (D-064). It should not carry a status that its own SPEC
  contradicts. The cost of (b) is one small code fix and about 3.5 GPU-minutes. The difference also falls where the next
  study may look: a main LR of 5e-4 on today's configuration is 2.0 grid steps below the SPEC's `L*` (6.31e-4), so the
  SPEC's file warns, and 0.02 steps below the package's `L*` (5.01e-4), so the package's file would not.
- **The steps:**
  1. NT-414 (implementer-maths): the frozen check compares the frozen group's variables and the model's non-trainable
     weights other than metric variables; a test plants a guard-zeroed step and a real move.
  2. This experimenter re-runs test 9 alone (slice 2021-01-01, seed 8, deterministic) on that code. Its curve must
     equal the stored test 9's bit for bit; its status must be `ok` with `k_min` 76.
  3. The band is written from the 11 stored tests and the new test 9 directory, and `configs/lr_bands_v2.yaml` is
     committed alone. The stored test 9 directory stays as the record of this deviation.
  4. NT-404 point 3 points the preflight at the file, and a test pins its sha256. The lead reviews the file against today's
     defaults: main 1e-3 is 4.0 steps above `L*`; the indicator has no bound (F3). No warning reaches a default run.
  5. qa-deep verifies NT-414, point 3, this measurement and the band file in one call.

## The deviation, resolved (2026-12-05, the lead's option (b))

> Written by the lead from the text the `experimenter-maths` agent returned.

- **The fix (NT-414).** The frozen check now leaves out the model's metric variables, found by ownership, and lists
  them apart (`n_metric_variables`, `metric_variables`, `metric_variables_changed`). `non_trainable_unchanged` and
  `non_trainable_changed` cover the other non-trainable weights only.
  - Code: `nt-414` ecc3b4c6 (head d4aa6024), merged into `nt-404` as 7f3f4697.
  - The re-run's head is b7df9a49: 7f3f4697 plus the driver's options `--cache`, `--passes` / `--pass-gap` and
    `--cpu-limit`. Its `src`, `configs`, `scripts` and `tests` equal 7f3f4697's.
- **The re-run of test 9.** It ran alone in a fresh process from 15:30:27 to 15:35:33 UTC.
  - Settings: slice 2021-01-01, seed 8, `DETERMINISTIC_GRU: true`, `--other-group frozen --curve eval`, a fresh
    `NT_PREFLIGHT_CACHE` (census cold).
  - Run id: `test9_rerun/20261205T153044Z-b7df9a49-2a8032ff-lr-range-20210101T0000-s8`.
  - It started after two machine checks 60 s apart: GPU 565 MB, commit 27.6 GB, C: 13.44 GB free, no `pytest -n`.
  - The CPU gate was lifted, since this run's timing is not used. Another agent's CPU work loaded the CPU during it
    (mean 17.7%, max 54%).
  - The preflight passed with 0 warnings. Its `lr_band` note read "no band measured", because the v2 file did not
    exist yet.
- **The comparison with the stored test 9** (`test9_check.py`, `test9_check.json`): 0 problems.
  - **The curve** is bit-identical: 242 rows by 13 columns, every column except `seconds` and `eval_seconds`.
  - **The summaries** are equal apart from the wall times and the frozen record. The indicator sweep is equal, its
    status and band included.
  - **The main sweep** reads `ok`: `k_min` 76, lower edge 6.30957e-4 (k 76), upper censored at 1/3.
  - **Its frozen record:** `unchanged` true, the 54 indicator logits unchanged, `non_trainable_changed` empty. Both
    `metric_variables` and `metric_variables_changed` are `["nonfinite_grad_steps/total:0"]`. This confirms by
    ownership the cause inferred under "The deviation".
- **The band, `configs/lr_bands_v2.yaml`,** committed alone in a0967b09 (D-064).
  - sha256 of its LF bytes: `67a2ebc228651ac3a26ac082309f95366588bc81dd060a0c3459a171b802e1bc`; `created_utc`
    2026-12-05T15:36:01Z.
  - Written by the package's `band --rule v3` from the 11 stored band tests (1-8, 10-12) and the new test 9 directory,
    never the old test 9.
  - Identity 7dce833ad9a3a9b5. The rule block: `order_statistic`, alpha 0.025, `margin_steps` 1.5, `steps_per_decade`
    20. n 12, j 3, level 0.0193.
  - **Main:** 12 `ok`. `L*` 6.30957e-4 (k 76), `U*` null (7 tests censored), median for reading 1.0593e-3.
  - **Indicator:** 11 `min_at_end`, 1 `plateau`; `L*` and `U*` null.
  - No group carries a `lower` or `upper` key.
- **Today's defaults against the band: no warning.** The main LR 1e-3 lies 4.0 grid steps above `L*`, and there is no
  `U*`. The indicator LR has no bound, so nothing is compared.
- **Independent check.** `check_band.py` over the same 12 directories, against the file: 0 mismatches under the SPEC's
  definition and 0 under the package's (`check_band_v2file_spec.json`, `check_band_v2file_package.json`).
- **GPU.** The re-run took 233.0 s of `gpu_part_s`, 3.9 GPU-minutes. Its trace (30.6 s) and evaluation trace (9.9 s)
  took longer than test 1's (20.0 s and 6.5 s) under the CPU load.
  - The measurement in all took 2,973.9 s: 49.6 GPU-minutes, or 57.6 minutes with the GPU held.
  - The commit peaked at 57.9 GB during the cold census, and C: never fell below 13.43 GB free.
- **Commits on `nt-404`:**
  - 7f3f4697, the merge;
  - b7df9a49, the driver's options;
  - a0967b09, the band file alone;
  - 4b5728d1, the re-run's light files, `test9_check.py` and its `.json`, the band file's checks and
    `driver_timing.jsonl`.
- **Superseded.** `band_candidate_package.yaml`, `summary.json`, `check_band_package.json` and `check_band_spec.json`
  record the state before the fix and stay as committed.
- **"Not verified", updated.** That `total:0` is the `nonfinite_grad_steps` Sum is now verified, by ownership in the
  frozen record. The deterministic mode's effect on the edges' distribution is still open.

## The lead's review against today's defaults (criterion 4; 2026-12-05)

- **The file applies to one identity:** 7dce833ad9a3a9b5, today's defaults on any layout. The lead checked that both
  `Config()` and `configs/default.yaml` map to it, at 40a2d249's code.
  - The check reads it with status `checked` and no finding.
  - Main: 1e-3 is 4.0 grid steps above `L*`, `U*` null.
  - Indicator: both bounds null.
- **Other configurations do not get this band.** Any other identity, such as NT-408's arms at `BATCH_SIZE` 1024, gets the
  note "no band measured for this configuration".
- **What the band can do.** A warning is possible only for a main LR below `L*` / 10^(1.5/20) = 5.31e-4 on today's
  configuration. It can never warn on the indicator LR (F3).
- **The pin (40a2d249).** `PINNED_SHA256` in `tests/test_preflight_lr_band.py` is the file's sha256. The shipped-file test
  also asserts that today's defaults get no warning from the band, so a later default LR that the band warns on fails
  there, and no warning reaches a default run unreviewed.
