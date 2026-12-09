# nt417_overfit_s2: SPEC (funnel stage 2 for NT-417: more training data or less capacity, against the overfitting from the first steps; fixed before any GPU time)

A 1-seed GPU screen (D-072 stage 2) on the Binance timed layout. It asks whether more training data, or a smaller
network built from knobs that already exist in Config, lifts the h1 variance forecast of today's default network. A pass
is a lead, not a win (D-084 reading 3). The numbers below come from `spec_inputs.py`: stored light files and the forward
data file only, CPU, no TensorFlow. Its outputs (`spec_inputs.txt`, `.json`, sections A-I) are committed right after this
SPEC and before any GPU time.

## Why this screen

1. **At today's LR the default network is served at epoch 2 of 14 on this layout (3 on one fold), and lower LRs only
   move that point later** (C; NT-408, `nt408_arm_lr_s2` REPORT "What the LR does on this layout"). At 5e-4 and 2.5e-4
   it was served at epoch 3-5. The best validation objective got no better, and the mean h1 CRPSS moved by at most
   0.003.
2. **The whole network overfits, not only the direction heads** (D: the 7 stored `control` cells this screen pairs
   with).
   - The validation h1 CRPS (`val_crps_h1`) is lowest at epoch 1 or 2 in all 7 cells, at or before the served epoch
     (epoch 2, or 3 on fold -9).
   - From the served epoch to the stop it rises by 24-35%. Over the same run the training h1 CRPS falls to 0.52-0.62 of
     its epoch-1 value.
   - The training direction BCE (sum of 3 horizons; chance 2.079) falls from 2.06-2.08 to 0.82-1.23, and the
     validation BCE rises from 2.08-2.09 to 3.0-4.1.
   - The validation h1 CRPS at the served epoch is within -3.3% and +1.8% of epoch 1's.
   - So the network takes what generalises in one or two passes, then memorises the training block.
3. **Few independent targets per weight** (A, E). The network has 316,772 trainable weights. A 30-day block holds 43,200
   overlapping windows, about 2,880 independent h1 targets (windows // 15, D-012): 110 weights per target.
4. **Earlier evidence, all on other networks or other blocks:**
   - The 360-day run (D-040, `runs/scenarios/long_360d/RESULT.md`; the long file, the network of 2026-09-29) did not
     overfit within 12 epochs: validation was flat from epoch 4, with no widening gap. It was never compared with a short
     block on the same blocks. Its RESULT names a learning curve on the same dev blocks as the test of whether more data
     helps (3 seeds for a verdict). This screen is the first points of that curve for today's network, at 1x, 2x and 3x
     the data, with one seed.
   - capacity_v1 (NT-104; the long file, before D-073): `gru_small` (77,138 weights) against the default (316,751)
     changed h1 CRPSS by +0.0011 [-0.0088, +0.0111]. The small network trained to the epoch cap. So less capacity moved
     the served epoch, not the variance forecast, there.

So more data and less capacity are the direct tests of the reading "the network overfits from its first steps".

## Arms

Everything that is not listed is nt107_nt395_s2's configuration: `configs/default.yaml` (the D-073 default) and the
overrides of `configs/scenarios/nt107_nt395_s2.yaml`.

| arm | overrides | changes | role |
|---|---|---|---|
| `control` | none | | stored cells (nt107_nt395_s2) on 7 folds; new cells on folds -7 and -3 |
| `train90` | `TRAIN_MINUTES: 129600`; `FOLD_STARTS`: every entry 86,400 minutes earlier | 3x the training data; the same validation, calibration and OOS blocks | core |
| `compact` | `ATTENTION_MODE: none`; `HEAD_POOL: mean` | 255,280 trainable weights, 19.4% fewer | core |
| `train60` | `TRAIN_MINUTES: 86400`; `FOLD_STARTS`: every entry 43,200 minutes earlier | 2x the training data; the same other blocks | tail: runs only if 5 folds of it fit the budget |

- **`train90`, more data at the largest dose the file allows.**
  - The training block grows backwards and ends where control's ends. The validation, calibration and OOS blocks are
    the same anchors (A: block arithmetic checked against 201 stored cells, 0 mismatches).
  - 3x is the largest whole multiple that 5 of the 7 stored control folds can hold: fold -8 holds at most 117.5 days
    (3.9x, E). Fold -8's 90-day block starts on 2025-10-29, 28 days after the file's first bar.
  - It gives 8,640 independent h1 targets per block: 37 weights per target.
- **`compact`, the capacity cut that keeps the D-073 bundle.** Both switches exist since NT-105 (`ATTENTION_MODE`,
  `HEAD_POOL`). No run stored in this repository has used either.
  - `ATTENTION_MODE: none` removes the block that attends across the 128 GRU units with the 60 time positions as
    features: 31,284 weights (513 L + 384, plus its LayerNorm).
  - `HEAD_POOL: mean` replaces the Flatten of [60, 16] into Dense(32) (30,752 weights) by a mean over time into Dense(32)
    (544).
  - These are the weights that act on single time positions. The readout weighs each of its 960 (position, feature)
    inputs separately, and the removed block's projections take the 60 positions as features. Both tie the parameter
    count to the window length (NT-105).
  - The counts are formulas from the code. With NT-105's channel gate (617) they give NT-105's recorded 255,876 for
    `channels`/`mean` exactly (E). Every arm keeps the Bi-GRU (56,832 weights at 82 indicator channels), the 8-head
    attention across the 60 time steps on the GRU's 128 outputs (131,968) and the convolutions (51,248).
  - One arm with both switches is the largest capacity cut that exists in Config and keeps the D-073 bundle. If it
    passes, which switch carries the gain is a follow-up.
- **`train60`, a second dose.** It shows whether a gain grows with the data or whether older data costs more than it
  adds.
  - The older blocks' volatility fits the OOS blocks worse: a constant-variance forecast fitted on the 60-day block
    scores worse on the OOS block than the 30-day one on 6 of its 8 folds, and the 90-day one on 5 of its 7 (I).
  - It runs only after the core, and only if 5 of its folds fit the budget (GPU budget, below).
- **Not chosen:**
  - **`WEIGHT_DECAY`.** It acts only under `OPTIMIZER_NAME: adamw` (`inactive_when` in `core/config.py`). Keras 2.10's
    AdamW subtracts lr x wd x w per step, 4.0e-6 at today's values (F).
    - Over control's 86 steps to its served epoch that shrinks the weights by 3.4e-4, and by 2.4e-3 over 14 epochs:
      nothing measurable.
    - A 10% shrink over the served steps needs wd = 1.23, 306 times the default, a value with no measured basis.
    - `adamw` is also another optimizer class (the experimental optimizer, not the legacy `Adam`), a second
      difference.
  - **`REG_MOMENTUM_L2`.** It reaches only the readout's dense layers (33,104 of 316,772 weights, E), and no value for
    it has a measured basis.
  - **`MODEL_NAME: gru_small`.** It cannot carry `VARIANCE_CONTEXT` (the field's own rule), so it would also remove
    D-073's variance features, which carry about half of D-073's size gain.
  - **Dropout.** No Config field: the rates are fixed at 0.1 in `models/gru_attention.py`. That would be an implementer
    item.
  - **The LR, the batch size and the schedule.** These change how the optimiser travels, not how much the network can
    fit or how much data it sees (NT-408 for the LR; the brief excludes the LR).
  - **The loss weights**, for example the direction term that memorises most (D). That changes the objective, not the
    data or the capacity: a follow-up.
- **Learning rates.** Every arm uses LR 1e-3 and the indicator LR 5e-3 (`INDICATOR_LR_MULT` 5). NT-408 tested
  `control` against 5e-4 and 2.5e-4 on this layout (undecided; 1e-3 kept). For the three new arms the LR is untested,
  and the REPORT says so (OPERATING_MODEL "Each arm's learning rate").
- **The schedule stays as configured:** `EPOCHS` 14, `EARLY` 6, `PATIENCE` 3, batch 1024, `SHUFFLE_BUFFER` 0.
  - An epoch is one pass over the arm's training block: 43 steps for `control` and `compact`, 85 for `train60`, 127 for
    `train90`.
  - The early stopping looks at the validation block once per epoch. For the long arms that look comes after more
    steps, and the secondaries say so.
- **The training-block statistics are part of the data arms.** A longer block changes:
  - the target scale;
  - the trunk standardisation;
  - the direction skip's logistic start;
  - the variance-context standardisation;
  - the loss-weight calibration pass (15% of an epoch).
  All of these are fitted on the training block before the first step.
- **Seed 0, the fast path, in every arm.** `DETERMINISTIC_GRU` is not set (D-082: screens stay fast; this is a screen,
  not a verdict), so the cuDNN run-to-run noise is inside every difference. `train90` and `train60` have control's
  architecture and seed but read other data from the first step. `compact` has other weight shapes and so other initial
  weights. No arm shares control's trajectory, so each difference carries about two cells' seed noise (Noise, below).

## The primary is scored on one yardstick for every arm

The scorer's `h1/variance/crpss` is 1 - CRPS(model) / CRPS(`const_var`), and `const_var` is a Gaussian with the
training block's mean and variance (`evaluation/baselines.py`). A longer training block therefore changes the
denominator, not only the model.

- On the folds where both fit, the yardstick alone moves the same model's h1 CRPSS by +0.0077 to +0.0540 at 60 days
  (mean +0.0239), and by +0.0107 to +0.0887 at 90 days (mean +0.0398) (I).
- That is above the minimum effect (+0.010), so the stored CRPSS of a data arm would pass with no change in the model.

**So every arm is scored against control's 30-day `const_var` of the same fold:**

- crpss_c(arm, f) = 1 - CRPS_h1(arm, f) / CRPS_h1(`const_var` fitted on control's 30-day training block of fold f);
- CRPS_h1(arm, f) is the cell's `eval_report_dev.json` `model.horizons.h1.variance.crps` (dollars);
- the denominator is control's `baselines.const_var.horizons.h1.variance.crps`, from the control cell of that fold.

For `control` and `compact` (both on the 30-day block) crpss_c equals the stored `h1/variance/crpss`. The analysis checks
this to 1e-12. The paired difference is then (CRPS_control - CRPS_arm) / CRPS_const_var, a difference in model CRPS on
the identical OOS block over one fixed scale. `spec_inputs.py` recomputes the stored 30-day `const_var` CRPS from the data
file to a relative 1.9e-15, so the target definition and the blocks are understood.

The same holds for h0 and h2. The references `rv_gauss` and `har` are fitted on the calibration block, which every arm
shares. Their raw CRPS must therefore equal control's on each fold (a check below), and their crpss_c uses the same
yardstick.

## Data, layout, code

- **Data:** Binance BTC/USDT 1-minute, `D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv` (sha256
  b2b28099..., 542,880 bars, 2025-10-01..2026-10-12, no holes); a 60-bar window; horizons 10, 15 and 20 minutes.
- **Layout:** nt107_nt395_s2's timed layout. Validation 30,000, calibration 30,000 and OOS 14,851 minutes, gap 80,
  batch 1024, `EPOCHS` 14. The training block is 43,200 minutes (control, compact), 86,400 (train60) or 129,600
  (train90). Strategy `calibrated_quantile` (D-009); costs 0 (D-044).
- **Code:** the worktree `D:/Разобрать/nt/nt_exp_417`, branch `nt-417` from `origin/remediation/plan` 4f2e646a.
  - `src/` is never edited. Every launch starts from this worktree with `PYTHONPATH` at its `src`.
  - The scenario, the strategy study, the scripts and the CPU checks' outputs are committed after this SPEC and before
    the first GPU launch.
  - If the lead moves `src/` before the first launch, the identity check below runs on the new `src/`, and the REPORT
    names the commit.
- **Scenario:** `configs/scenarios/nt417_overfit_s2.yaml`.
  - The variants are `control` (`{}`), `train60`, `train90` and `compact`, on folds -10 to -2.
  - The data arms' `FOLD_STARTS` are nt107_nt395_s2's 10 entries, each shifted. A shifted entry that the file cannot
    hold is listed but never run (Folds).
  - `make_cell_specs.py` writes one copy per cell to be run (one variant, `folds: [f]`, an absolute `base_config`), so
    a launch runs exactly one cell. Each copy keeps the scenario's name and the variant's overrides, so its cell has the
    scenario's configuration hash.
  - It asserts that every copy's data-arm block starts at or after the file's first decision bar plus one day, with the
    block arithmetic of `spec_inputs.py`.
  - Launches use `scenario run <copy> --store <worktree>/runs --claim-cells`.
- **Store:** `D:/Разобрать/nt/nt_exp_417/runs/scenarios/nt417_overfit_s2/`. The light files are committed; the heavy
  files stay in the worktree (NT-010).

### The stored control cells are reused

The control cells on folds -10, -9, -8, -6, -5, -4 and -2 are nt107_nt395_s2's (C; code 4d604034 in the worktree
`nt_exp_s2`, run ids in its `results.json`). NT-408 reused the same cells under the same gate.

- Since 7e0b4030, whose code NT-408 found equal to 4d604034's bit for bit, `src/` changed only in
  `experiments/lr_range.py` and `training/preflight.py` (NT-404, NT-414: the LR-band check, which only warns).
  `core/config.py` is unchanged since 4d604034.
- **Checked before the first launch, on the CPU, one process at a time** (the memory gate below):
  - `scripts/golden_run.py record --setup wide --repo D:/Разобрать/nt/nt_exp_s2`, then `verify --repo
    D:/Разобрать/nt/nt_exp_417 --atol 0 --rtol 0`, for the default configuration;
  - each process runs with `PYTHONPATH` at its repo's `src`, which the census subprocesses inherit;
  - every array must be equal bit for bit. A failure is run again once (NT-411's rare load flake). A second failure
    voids the reuse: the screen stops before any GPU time, and the lead decides.
- **Checked again by the analysis, before any number:**
  - **Config.** Each new cell's `config.yaml` equals the stored control cell's of its fold in every key except the
    arm's own keys (`TRAIN_MINUTES` and `FOLD_STARTS`; `ATTENTION_MODE` and `HEAD_POOL`), the engine's paths
    (`MODEL_PATH`, `SCALER_PATH`, `ARTIFACTS_DIR`), and `PREFLIGHT` where the exception below applies. The new control
    cells on -7 and -3 differ in the paths only.
  - **Blocks.** Each new cell's `meta.json` `blocks.val`, `blocks.cal` and `blocks.test` equal (start, stop, n, first
    and last timestamp) control's blocks of its fold.
    - The stored cell gives these on the 7 stored folds, and `spec_inputs.py`'s block arithmetic on -7 and -3.
    - `blocks.train.n` is 43,200, 86,400 or 129,600 with no window dropped, and its last timestamp is control's.
  - **References.** The raw h1 CRPS of `rv_gauss` and `har` equals control's on each fold to a relative 1e-9.
  - **Yardstick.** crpss_c equals the stored `h1/variance/crpss` to 1e-12 in every control and compact cell.
  - A failed check stops the analysis, and the experimenter reports it.

### Preflight and monitor

They run as configured: `PREFLIGHT: block`, and `MONITOR_MODE: on` with thresholds v2.

- **Before the first launch,** the preflight's census and maths run on the CPU for `train60`, `train90` and `compact`
  (`preflight_check.py`, as nt107_nt395_s2's; it also warms the cache). A blocking finding drops that arm before any
  GPU time, and the REPORT says so. A warning is recorded.
- **The LR-band check** (NT-404, advisory) is recorded and decides nothing.
- **One exception, fixed here: the one-batch overfit check** (`configs/preflight_thresholds_v4.yaml`: 10 `train_step`s
  on one batch must lower the loss by at least 0.11, half the smallest reduction over the 45 configurations of its
  calibration, all at LR 1e-3; NT-408 SPEC).
  - Its statistic moves with capacity by construction: a smaller network lowers one batch's loss less.
  - If it is `compact`'s only finding, `compact` gets `PREFLIGHT: warn`, and the REPORT says so. Every check still runs
    and is written to `preflight.json`.
  - Such an arm cannot run a stage 3 under `block`, and the comparator refuses a verdict on a `warn` run. The REPORT
    then files the check's capacity dependence for the lead before any stage 3.

## Folds

Set A of funnel_night_v1 (acc_recheck_binance's starts shifted by 14,851 minutes), whose OOS blocks earlier screens
already used, so the blocks that no choice has used stay free (nt107_nt395_s2 REPORT "The folds left for a stage 3").

| fold | OOS anchors (2026) | control | train90 | compact | train60 (tail) |
|---|---|---|---|---|---|
| -10 | 01-07 12:43 .. 01-17 20:13 | stored | never (block would start 2025-08-28) | yes | never (2025-09-27) |
| -9 | 02-07 11:16 .. 02-17 18:46 | stored | never (2025-09-28) | yes | yes |
| -8 | 03-10 09:49 .. 03-20 17:19 | stored | yes | yes | yes |
| -7 | 04-10 08:22 .. 04-20 15:52 | new | yes | yes | yes |
| -6 | 05-11 06:55 .. 05-21 14:25 | stored | yes | yes | yes |
| -5 | 06-11 05:28 .. 06-21 12:58 | stored | yes | yes | yes |
| -4 | 07-12 04:01 .. 07-22 11:31 | stored | yes | yes | yes |
| -3 | 08-12 02:34 .. 08-22 10:04 | new | yes | yes | yes |
| -2 | 09-12 01:07 .. 09-22 08:37 | stored | yes | yes | yes |

- **Never run:**
  - fold -1, the lockbox;
  - any OOS block among the 5 never-scored blocks (B'(-1), B'(5)..B'(8)). No set-A OOS block is one of them;
  - a data arm on a fold where its block would start before the file's first decision bar plus one day.
    `data/splits.py` `make_timed_splits` would silently shorten such a block to the data it finds (81,587 or 126,140
    windows, A), so it is not run, and the blocks check refuses it.
- **Training use of never-scored spans.** The arms' training blocks cover parts of B'(-1), B'(5) and B'(6) (B), as the
  stored control's already do on folds -9 and -2. That is training use, which the fold audit does not count as a use
  for a forecast choice.
- **Number of folds per arm:** set by the budget rule, never by results. An arm is judged on its complete folds (its cell
  and control's both done), at least 5.

## Metrics

Per cell, on its OOS block (the scorer's role `dev`):

- **The primary: `crpss_c`,** h1 CRPSS on control's 30-day `const_var` yardstick (above). It is the metric on which
  NT-107 and NT-408 judged, made comparable across training blocks.
- **Guard-rails:**
  - `dir`, the mean over h0-h2 of the stored direction AUC (5 bps mask);
  - no collapse (the pass rule).
- **Registered secondaries, which never decide:**
  - **The served point:** the served epoch (`status.json` `weights_epoch`); the training steps up to it (served epoch
    x steps per epoch); the epochs run; how many cells serve epoch 1, the early stopping's first look (the optimum may
    then lie inside the first epoch); and served epochs above 8 (censored by `EPOCHS`).
  - **The yardstick:** each data-arm cell's own stored `h1/variance/crpss` and the ratio of its `const_var` CRPS to
    control's (I).
  - crpss_c at h0 and h2.
  - size (the h1 Spearman of the predicted sigma with |y_h1|), `ldisp` and `adisp`, computed as nt107_nt395_s2's
    `analyze.py` computes them.
  - the direction AUC at h0, h1 and h2, and the direction-signal state per horizon (D-066).
  - `coverage90` and `sigma_dispersion` at h1.
  - the references' raw h1 CRPS (a check) and their crpss_c, so the network's gap to `rv_gauss` and HAR is read on one
    yardstick.
  - **The fit curve,** as D: `val_crps_h1` at the served epoch over epoch 1's, and at the stop over the served epoch's;
    the training h1 CRPS at the stop over epoch 1's; and the training and validation direction BCE at epoch 1 and at the
    stop. These are ratios within a cell. Their levels are not compared across the data arms, whose losses are in each
    block's own target scale.
  - the target scale (`pred_scale`) and the calibrated loss weights (`artifacts/meta.json`).
  - **The cost:** the launch wall, the epoch seconds, `sec_per_step`, whether the cell ran alone or beside another, the
    commit charge at its launch, and the machine's peak during it.
  - **The dose** (only if `train60` has at least 5 complete folds): d90 - d60 on their common folds, with its interval.

## The pass rule (per arm, on its complete folds F, |F| >= 5)

For each fold f in F:

- d(f) = crpss_c(arm, f) - crpss_c(control, f);
- g(f) = dir(arm, f) - dir(control, f);
- the mean, the sd, and the 95% two-sided t-interval over F (|F| - 1 degrees of freedom).

The outcome of an arm:

- **pass:** all three hold:
  1. mean d >= +0.010 and its lower bound > 0. This is the funnel's stage-2 rule at NT-107's minimum effect. +0.010 is
     about a fifth of control's h1 CRPSS on these folds (0.0513, C) and half its gap to HAR (0.0199).
  2. **Direction guard:** the upper bound of g is not below -0.005 (nt107_nt395_s2's guard).
  3. **No collapse:** on no fold did a cell of the arm fail for a reason other than the machine (a preflight block, a
     hard monitor alarm, a non-finite loss). No cell of it has an h1 `sigma_dispersion` (the sd over the mean of the
     predicted sigma on the OOS block) below 0.05. The 7 stored control cells read 0.154-0.365 (C).
- **reversed:** the upper bound of d is below 0. The change hurts the variance forecast on this layout.
- **stopped:** anything else, including a failed guard or a collapse. Within it:
  - "not a lever at +0.010" when the upper bound of d is below +0.010;
  - "undecided" otherwise.

An arm with fewer than 5 complete folds has no outcome; its numbers are reported as they are. The analysis runs once,
after the driver's last cell, and reads set A's dev blocks only.

**Card verdict** (D-084, the hub card): the card shows the passing arm with the largest mean d, or `train90` if no arm
passes, and its verdict is that arm's outcome (`lead` for a pass, `reversed`, or `stopped`).

## Noise, and how the rule behaves (H)

| noise input | h1 CRPSS | dir |
|---|---|---|
| within-fold seed sd, today's network (funnel set B, 3 seeds x 5 folds) | 0.0054 | 0.0041 |
| an arm that shares no trajectory with control (other data or other weights): sqrt(2) x the seed sd | 0.0076 | 0.0058 |
| `window_sigma` - `control` (another first layer), sd of 7 fold differences | 0.0082 | 0.0089 |
| NT-408, `control` at 5e-4 and 2.5e-4 minus 1e-3, sd of 5 fold differences | 0.0050, 0.0092 | |
| fast path, 3 runs of one cell at served epoch 2 (nt312_determinism), sd | 0.0008 | |

The planning sds are 0.0076 (the floor), 0.0090 (the measured structural differences) and 0.0115 (nt107_nt395_s2's
largest planning value). P(pass) for one arm, 40,000 simulated draws per cell:

| true gain | sd 0.0076, 5 / 7 / 9 folds | sd 0.0090, 5 / 7 / 9 folds | sd 0.0115, 5 / 7 / 9 folds |
|---|---|---|---|
| 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.01 / 0.01 / 0.00 |
| +0.005 | 0.06 / 0.04 / 0.02 | 0.07 / 0.06 / 0.05 | 0.08 / 0.09 / 0.09 |
| +0.010 | 0.42 / 0.49 / 0.50 | 0.37 / 0.47 / 0.50 | 0.28 / 0.40 / 0.46 |
| +0.015 | 0.86 / 0.96 / 0.98 | 0.76 / 0.91 / 0.95 | 0.58 / 0.78 / 0.88 |
| +0.020 | 0.99 / 1.00 / 1.00 | 0.95 / 1.00 / 1.00 | 0.82 / 0.96 / 0.99 |
| P(reversed) at -0.010 | 0.61 / 0.83 / 0.93 | 0.47 / 0.69 / 0.83 | 0.32 / 0.49 / 0.63 |

- **The false-pass rate:**
  - With no true gain, an arm passes with probability at most 0.01.
  - With all three arms null, at least one passes with probability 0.000-0.006 at the planning sds up to 0.0090, and
    0.014-0.020 at 0.0115. This counts the shared control (two arms' differences on one fold correlate 0.5) and
    `train60` on 5 or 8 folds.
  - With no true gain, an arm reads "reversed" with probability 0.02-0.03.
- **The direction guard** fails falsely (true dir effect 0) with probability at most 0.001. It catches a true dir loss
  of -0.010 with probability 0.16-0.62 and one of -0.015 with 0.48-0.99, depending on the sd and the folds.
- **The core design's folds:** `train90` on 7 folds and `compact` on 9 detect a +0.015 gain with probability 0.78-0.98
  at the planning sds.

## What the screen can claim

- **pass:** a lead that the arm lifts the h1 variance forecast of today's network on this layout: a selection on set A's
  dev blocks with one seed, not a verdict (D-084 reading 3). With the served points it reads:
  - `train90` / `train60`: "the 30-day block limits the forecast", and, if the served point moves later in steps,
    "the overfitting is data-limited";
  - `compact`: "removing the time-tied weights helps".
- **reversed:** a lead the other way: the change costs forecast quality here.
- **stopped, "not a lever at +0.010":** a gain of the minimum effect is excluded at 95% for that arm on this layout.
- **stopped, "undecided":** no claim.

The screen cannot claim:

- a verdict;
- for `compact`, which of its two switches carries an effect;
- for a data arm served at epoch 1 on most folds, that no better point lies inside the first epoch (the early stopping
  looks only once per epoch: after 85 or 127 steps against control's 43). NT-408 found the forecast flat across the
  served points that the LR moved, so this is expected to cost little, but it is not tested.
- anything about other LRs, the deterministic path, the reference layout, the long file, or knobs not in an arm;
- that the arms' shared LR suits them (untested per arm).

## The output (per arm)

- **The outcome:** pass, reversed, or stopped ("not a lever at +0.010" or "undecided").
  - Its evidence: the mean d with its 95% t-interval and the folds with d > 0, and the mean g with its interval.
  - Its complete folds, and any fold lost to the machine or the budget.
- **The served points:** the served epoch and the training steps to it per fold, the epochs run, and the count of
  cells served at epoch 1. Medians against control's.
- **The levels on one yardstick:** crpss_c of the arm, of control and of `rv_gauss` and HAR on the arm's folds. So
  the REPORT says how much of the gap to the references an arm closes.
- **The yardstick shift** of a data arm: its stored CRPSS beside crpss_c.
- **The material line** at 0 and 10 bps per side, against buy-and-hold and the random entry.
- **The secondaries table,** as NT-408's.
- **For an arm that passes:** a 5-fold x 3-seed stage 3's power at its measured mean d and sd, with nt107_nt395_s2's
  `stage3_power.py` model (the within-fold seed sd 0.0054). For a data arm, the REPORT says that a stage 3 needs question
  B's data.
- **The cost:** GPU time against the 180-minute cap, the cell-wall sum, the measured 2-slot gain g, and the commit
  charge of a 90-day cell, for the next SPEC's budget.

## What a pass would mean

- **`train90` or `train60` passes:**
  - **No default changes.** `TRAIN_MINUTES` is a layout field, and the reference setup's 7-day training block is the
    owner's (D-022).
  - **It is evidence for owner question B (c)** (download Binance BTC/USDT 1-minute 2017-08..2025-09). More history
    lifts today's network, and this file cannot give more than 3x on 5 folds.
  - **No stage 3 of a long block can run on this file.** Only 4 of the 5 never-scored blocks can hold a 60- or 90-day
    training block (B): B'(-1)'s 30-day block already starts on 2025-10-07, 6 days after the file's first bar. D-046
    needs 5 judgement folds, so a stage 3 needs question B's data.
  - Later GPU studies on this file may choose the longer block, at about 1.5x (60 days) or 2.1x (90 days) a control
    cell's wall (G, central).
- **`compact` passes:**
  - It is a lead for NT-105 point (3), whose A/B is open (the item is off-plan, D-077; the owner or a re-plan returns
    it).
  - A stage 3 can run on the 5 never-scored blocks: 30-day blocks fit all of them. It would be 3 seeds per fold (D-070),
    deterministic (D-082), and judged by the comparator's rule (D-025). Its power comes from this screen's sd, through
    nt107_nt395_s2's `stage3_power.py`. At that screen's noise, 5 folds x 3 seeds confirm with probability 0.36 at a
    true +0.015 and 0.875 at +0.020.
  - It competes with NT-107's `window_sigma` for those last fresh blocks; the lead decides.
  - The default network changes only through that stage 3 and NT-323's rule (`STORED_CONFIG_FILL`).
- **No arm passes:**
  - The item records that neither 2-3x the data nor the 19% capacity cut lifts h1 CRPSS by +0.010 on this layout.
  - The next candidates are outside these knobs: the objective (the direction term memorises most, D); dropout (no
    Config field); a smaller trunk (`gru_small` lacks `VARIANCE_CONTEXT`).
- **A data arm reads "reversed":** older data costs more than it adds here (see I's volatility mismatch).

## The material line (D-084 reading 2)

- **How it is scored:** from the stored predictions through `neural-trade scenario rescore` (NT-076, with NT-367's
  checks), on the CPU.
  - The study `configs/strategy_studies/nt417_overfit_s2_cost.yaml` has nt107_nt395_s2_cost's two entries:
    `calibrated_quantile` at fee 0 and at 10 bps per side.
  - The stored control folds take their rows from nt107_nt395_s2's rescore `nt107_nt395_s2_cost-20261205T080047Z`,
    which has the same entries; the new cells take them from this study's rescore.
  - The strategy fits its knobs on the calibration block, which every arm shares, so these lines need no yardstick
    change.
- **Per arm, on that arm's complete folds, with control on the same folds:**
  - the default strategy's net Sharpe, P&L per block (total return), trades per block and gross edge per trade (bps),
    at both costs;
  - buy-and-hold on the same blocks;
  - the scorer's random entry at the arm's frequency (100 seeds).
- **Statistic:** the mean over the folds with a 95% t-interval; the arm - control difference in net Sharpe at cost 0,
  paired, descriptive.
- `results.json` carries every row a hub card needs, buy-and-hold included.
- **The figure,** `nt417_overfit_s2.png` (`figure.py`, `visualization/theme.py`):
  - per arm, d with its interval against the +0.010 line;
  - the served point per fold (epochs and steps);
  - the material line at both costs.
- **The card:** `card.json` (`make_card.py`, as nt107_nt395_s2's), by the card rule above.
- The material line never decides.

## GPU budget and stop rule

- **GPU time** is the time during which at least one of this screen's cells runs (the union of the launches' intervals,
  from a launch to its process's exit), failed launches included. Waits while none of its cells runs are not GPU time.
  - **The cap is 180 minutes** (the item's 3 hours; D-087 reading 3: one GPU job at a time, at most 2 cells at once
    inside it).
  - The sum of the cells' walls is recorded beside it.
  - **The lead confirms this reading before the first launch.** If the lead reads the cap as the sum of the cells'
    walls instead, every rule below applies to that sum, and the tail does not run.
- **The cost model** (G; the machine's slow regime, NT-415).
  - The stored cells' epoch: 30.6 s (nt408_arm_lr_s2) and 32.2 s (nt107_nt395_s2).
  - NT-415's split of an epoch: a training step of 0.475-0.578 s, plus 6.9-8.2 s of validation.
  - Planning uses the upper quartile of the 41 stored cells: an epoch of 33.1 s at 43 steps, that is 0.586 s per step
    plus 7.97 s of validation. The overhead is 144 s, plus 0.5 s per extra step for the longer blocks (an estimate).
  - A cell runs min(14, served epoch + 6) epochs.

  | arm | steps per epoch | epoch | cell wall, min: central / high served epoch / 14 epochs |
  |---|---|---|---|
  | control | 43 | 33.1 s | 6.8 / 7.4 / 10.1 |
  | compact | 43 | 33.1 s | 7.4 / 7.9 / 10.1 |
  | train60 | 85 | 57.7 s | 10.5 / 11.4 / 16.2 |
  | train90 | 127 | 82.3 s | 14.1 / 15.5 / 22.3 |

  - The core (train90 on 7 folds, compact on 9, control on 2) is 178.6 cell-minutes at the central served epochs and
    267.7 if every cell ran 14 epochs.
  - The tail adds 83.6 (8 folds) or 52.3 (5 folds).
  - Two cells at once gave 1.33x the steps per second of one in NT-035, on the network of 2026-09-29 at batch 256.
    Today's network was never measured that way.
  - So the core fits the cap at central served epochs with no parallel gain (178.6 minutes) and with a gain of 1.33
    (134.3). The tail runs only with a real gain.
- **The queue,** fixed now. While a slot is free (at most 2 cells at once), the driver takes the next cell of the queue
  that its rules allow:
  1. the core on the stored control folds, interleaved: train90 f-8, compact f-8, compact f-4, train90 f-4, compact f-2,
     train90 f-2, compact f-6, train90 f-6, compact f-5, train90 f-5;
  2. compact f-9, compact f-10;
  3. fold -7: control, train90, compact; then fold -3, the same;
  4. the tail: train60 on -8, -4, -2, -6, -5 and -9, then -7 and -3 when their control cells are done.

  While a long-block cell (train60, train90) runs, a free slot takes the first queued cell of another arm, if one
  remains, so two long-block cells overlap only when no short cell is left (memory, below).
- **The rules,** with "used" the GPU time so far, w an arm's projected wall, and g the measured 2-slot gain:
  - w is the median wall of the arm's done cells. Before its first: control 7.5, compact 8.0, train60 11.5, train90
    15.5 minutes.
  - g is the sum of the done cells' walls over the GPU time so far, at least 1.
  - **Every launch:** only if used + w <= 180 minutes. A cell that fails this is dropped, with the later cells of its
    arm. The driver goes on with the next cell of another arm, so the screen ends when nothing fits.
  - **A fold with a new control cell (-7, -3)** starts only if used + (the sum of w over the fold's cells still allowed
    to run: control, and train90 and compact unless dropped) / g <= 180, and only if at least one arm cell remains. So
    a new control cell never runs without an arm.
  - **The tail** starts only if used + 5 x w_train60 / g <= 180, where w_train60 is the mean of the median walls of the
    done train90 and compact cells (the midpoint in steps). After that, each train60 cell follows the launch rule.
  - Which cells run is decided by time alone, never by a result. No number is read before the driver's last cell.
- **Before every launch:**
  - **GPU free.** When none of this screen's cells runs: `nvidia-smi dmon -s um -c 10`, median sm at most 30% and fb at
    most 2,000 MB. When one runs, per-process memory is not visible (WDDM), so:
    - F1 is the median total fb over the second training minute of the screen's first cell, which runs alone. The
      second slot's first launch waits for it.
    - A second launch then needs the largest fb of 10 samples to be at most F1 plus 1,000 MB. Another project on the GPU
      therefore stops a second launch; the sm reading is not used while our own cell runs.
  - The Windows commit charge is under 55 GB, and C: has at least 10 GB free (D-087).
  - No `pytest` run with `-n` is on the machine (RUNBOOK "Traps on this machine").
  - Otherwise the driver waits 60 s and checks again. A failed check counts as busy.
  - The CPU load, the commit charge, C:'s free space and the GPU's PCIe link (generation and width) are recorded at
    each launch. The commit and C: are also recorded every minute while cells run (`machine_log.tsv`).
  - While the driver runs, it holds the lock file `logs/GPU_JOB.lock` that other agents' quiet-window gates can see.
- **While cells run:**
  - **C: below 5 GB free:** the driver kills its cells, counts their walls as GPU time, and stops (the lead's machine
    rule, RUNBOOK).
  - **A launch older than 45 minutes** (twice train90's 14-epoch wall) is killed and treated as a machine failure.
- **Failures:**
  - **A cell that fails in the machine** (MemoryError, the commit limit, the other infrastructure signatures, the
    45-minute kill) is re-run once, and both launches count. A second machine failure of the same cell loses that fold
    for that arm.
  - **A preflight block or a hard alarm** is a finding. It is reported and not re-run, and the arm cannot pass (the
    collapse rule).
  - **Two unexplained failures in a row** stop the driver for the experimenter.
- **Not GPU time:** the CPU work before the first launch (the identity check: two golden runs of about 2-3 minutes each
  under the memory gate, commit under 45 GB for a single census or golden run; the preflight check: about 35-60 s per
  configuration; `scenario plan`), the rescore and the analysis. Their walls are recorded.
- One GPU job at a time; no test suite from this worktree; the owner's other project is never touched.

## Expected outcome (an estimate, not a rule)

- **Served epochs:** train90 and train60 about 1-2, control 2, compact 2-4 (G's planning values).
- **The memory:** a 90-day cell holds about 1-2 GB more commit than a 30-day cell's about 19 GB, from the larger
  shuffle buffer and windows. This is not measured; `machine_log.tsv` measures it.
- **No expectation for the forecast.** Every outcome is a result. The stored CRPSS of the data arms will read about
  +0.02 to +0.04 above control's from the yardstick alone (I). The REPORT shows it beside crpss_c so that no one reads
  it as a gain.

## Tries

- **This screen:** 3 arms (`train90` and `compact`; `train60` only with at least 5 folds). Each has 1 decided
  hypothesis on 1 primary metric, 1 direction guard and 1 collapse check.
- **Set A's blocks have carried earlier tries:**
  - NT-408's 2 arms x 2 LRs: 4 qualify decisions, 4 direction guards, 4 collapse checks;
  - nt107_nt395_s2's 2 arms: 4 decided hypotheses, 2 guard-rail checks;
  - the funnel's 4 screened hypotheses, 6 attribution tries and 2 NT-311 measures;
  - the D-084 stage-1 trading screens on stored predictions.

## Known before this SPEC was written

- nt107_nt395_s2's 21 cells and REPORT, including every number of the 7 reused control cells and their training curves
  (C, D).
- NT-408's REPORT and its 20 cells (their walls and epochs, G).
- capacity_v1's REPORT, the 360-day run's RESULT, and NT-415's epoch split.
- The forward data file, read for the block arithmetic and the `const_var` yardstick (A, I): training-block target
  statistics and OOS-block targets only, no model.
- No cell of `train60`, `train90` or `compact` exists on this file, and none was run or looked at. No control cell exists
  on folds -7 and -3 for today's network.

## Deliverables

- REPORT.md (or its text, if the harness refuses the write).
- `results.json`, `analyze.py`, `figure.py` with `nt417_overfit_s2.png`, `make_card.py` with `card.json`.
- `configs/scenarios/nt417_overfit_s2.yaml`, `configs/strategy_studies/nt417_overfit_s2_cost.yaml`,
  `make_cell_specs.py`, `cell_specs/`, `driver.py` (with its machine helper), `cells_wall.tsv`, `driver_log.txt`,
  `machine_log.tsv`.
- The CPU checks' scripts and outputs (`identity_check.*`, `preflight_check.*`).
- Every new cell's light files, and the rescore's.

Nothing in this SPEC changes after the first GPU cell. A deviation goes in the REPORT with its reason.
