# lr_range_v2: the learning-rate band of a configuration, by an LR range test (NT-329, D-074)

Pre-registered. This file is committed alone, before any code reads it and before the command's first real run (D-064's
order). It **supersedes `lr_range_v1`** (a36abe1b) before any real run; v1 stays as committed. Every rule below is
fixed here. The code implements these rules, and the measurement follows them. A change after this commit is a new
SPEC, `lr_range_v3`, named by the item that needs it. The numbers of the band come only from the measurement in
section 6. This SPEC contains none.

## 0. What changed from v1, and why

Only the lower-edge rule (sections 3 and 4). Everything else is v1's text, with the measurement's paths renamed to v2.

- **v1:** a sweep whose lowest smoothed loss is at its last step (`min_at_end`) gave the lower edge `lr_hi / 10`.
  Fewer than half of the tests giving a lower edge left the edge null without a flag.
- **v2:** only a sweep whose minimum is interior gives a lower edge. A `min_at_end` sweep gives none, like `no_descent`
  and `diverged_at_start`. With fewer than half of the tests giving one, the lower edge is null and flagged
  `lower_censored: true`, as v1 already flags a censored upper edge. No "too low" warning is then possible.
- **Why: the confound.** During the indicator sweep the main group trains at its configured LR, so the loss keeps
  falling whatever the indicator LR does.
  - The CPU smoke run of the command showed exactly that (`runs/impl_logs/nt-329/smoke_cpu.md`; a tiny close-only
    configuration, a pilot, not the measurement): the indicator sweep ended `min_at_end`, with no divergence up to 1.0.
  - Under v1, such tests would set the indicator band's lower edge at `lr_hi / 10 = 0.1`. Every default run would
    then be warned that its indicator LR (5e-3) is 20 times too low.
  - That would measure the main group still training, not the indicator LR: a false warning on every run.
- No real run has used v1: the smoke run is a pilot on another configuration. The lead decided on v2 (2026-12-04).

## 1. Question

D-074 point 3 asks that the learning rate be chosen by measurement. Today LR 1e-3 is Adam's default. The indicator LR
(`LR x INDICATOR_LR_MULT`, x5) and `GRAD_CLIP_NORM` 20 have no recorded choice. NT-329 asks three things:

- a range test (criterion 1);
- a preflight warning when a configured LR lies outside the band (criterion 2);
- one measurement of today's defaults against their bands (criterion 3).

The Google Deep Learning Tuning Playbook treats the learning rate as a nuisance hyperparameter, tuned for each arm. The
band is the range of starting LRs that train this configuration well under its own optimizer. Outside the band, either
the run is unstable or it barely moves.

## 2. The range test (one test = one configuration, one data slice, one seed)

**Data: the screen layout** (RUNBOOK "Screen mode"; `docs/research/2026-09-29-screen-plan.md`).

- `N_FOLDS 2`, `VAL_FRACTION 0.1`, `CAL_FRACTION 0.1`, `MAX_SEQUENCE_COUNT 4500`, `FOLD_INDEX -2`, `FOLD_LAYOUT tscv`.
- The training block is about 360 windows (6 hours of 1-minute bars), ending at the slice's `DATA_END`.
- `DATA_END` is checked by the screen's guard against the protected span (D-020; `experiments.screen._preflight_data_end`).
- Only the training block is read: no validation, calibration or test window enters the test.
- `SEEDED_STOCHASTIC_LAYERS` is forced on, as screen mode forces it. The dropout and vacuum-noise streams then restart
  from the seed for each sweep.

**The model.** It is built exactly as `train_and_evaluate` builds it:

- the model, then `TRUNK_INPUT_NORM` and the direction skip fitted on the training windows;
- both optimizers from the Optimizers registry;
- the loss-weight calibration pass (unless `--no-calibrate`), then `ABLATE_LAMBDAS`, then `compile`;
- then the training preflight (`training.preflight.gate`, NT-325 and NT-326), with `preflight.json` in the run directory.
  `PREFLIGHT: block` stops the test before its first step on a violation.

**Two sweeps, one per optimizer.** The model has two optimizers on disjoint variables: the main one (every network
weight) and the indicator one (the learnable indicator logits, at `LR x INDICATOR_LR_MULT`).

- The **main sweep** moves the main LR. The indicator LR stays at its configured value.
- The **indicator sweep** moves the indicator LR. The main LR stays at its configured value.
- Both sweeps start from the same state: the same initial weights (after the fits and the calibration pass), freshly
  initialised optimizer state, the same batch sequence and the same noise streams.
- Why two sweeps, and not one sweep with `INDICATOR_LR_MULT` fixed:
  - in one tied sweep, the curve diverges when either group diverges, and nothing says which group did;
  - a tied sweep cannot test the multiplier, which D-074 lists as unexplained;
  - the preflight compares two configured LRs, so each needs its own band.
- The cost is about twice the steps of one sweep (section 5).
- With `FREEZE_INDICATOR_PERIODS` there is no indicator variable, so the indicator sweep is not run.

**The schedule.** The LR is exponential: `lr_k = lr_lo x 10^(k / steps_per_decade)` for `k = 0 .. K`, where
`K = steps_per_decade x log10(lr_hi / lr_lo)`.

- Defaults: `lr_lo = 1e-6`, `lr_hi = 1.0`, `steps_per_decade = 20`, so 121 steps.
- The LR is set before step `k`. Step `k` is one `train_step` (the configured clip, metrics cadence and finite-gradient
  guard included) on one batch.
- The recorded loss `L_k` is that step's training loss, the `total` of `custom_loss`. It is computed before step `k`'s
  update, with the weights after `k` updates.
- The batches: each step takes `BATCH_SIZE` windows. The batch is `min(BATCH_SIZE, n_train)` if the block is smaller.
  The windows are drawn without replacement from a seeded permutation of the training block, and the permutation is
  redrawn when it runs out (no partial batch). The sequence is a function of the seed only.

**Stopping.** A sweep stops at the step where it diverges (section 3), or after step `K`.

## 3. The curve: smoothing, the lowest smoothed loss, divergence

- **Smoothing:** a bias-corrected exponential moving average with `beta = 0.9`. With `A_{-1} = 0`:
  - `A_k = beta A_{k-1} + (1 - beta) L_k`;
  - `s_k = A_k / (1 - beta^(k+1))`, so `s_0 = L_0`.
  - A non-finite `L_k` ends the sweep (below) and does not enter `s`.
- **Divergence:** the sweep diverges at the first step `k >= 1` at which either:
  - `L_k` is not finite; or
  - `s_k > m_{k-1} + 3 |m_{k-1}|`, where `m_{k-1} = min_{j < k} s_j`.
  For a positive best loss this is fastai's rule, `s_k > 4 m_{k-1}`. The project's total loss is positive in practice
  (about 4 to 6 at the default). The `|.|` form keeps the rule defined if the loss goes negative (the Gaussian NLL can).
  - `lr_diverge = lr_k` at that step.
  - With no divergence by step `K`, `lr_diverge` is null and the test is **censored above**.
- **The lowest smoothed loss:** `k_min = argmin s_k` over the steps before the divergence step (all steps if none). The
  first index wins a tie. `lr_at_min = lr_{k_min}`.
- **Descent:** `descent = (s_0 - s_{k_min}) / max(|s_0|, 1e-12)`.
- **Degenerate outcomes**, recorded per sweep as its `status`:
  - `ok`;
  - `no_descent`: `descent < 0.01`. The loss never fell by 1%, so the test gives no lower edge;
  - `diverged_at_start`: divergence at `k <= 2`. `lr_lo` is already unstable, and the test gives no band;
  - `min_at_end`: no divergence, and `k_min = K`. The lowest loss is at the top of the sweep, so `lr_at_min` is
    censored above, and the minimum is not interior. The test gives no lower edge (v2).
- **Diagnostic only, not used for the band:** `lr_steepest`, the LR of the most negative finite difference of `s`
  against `log10 lr`, over `1 <= k <= k_min`.

## 4. The band

**One test, one sweep (main or indicator):**

- `lower = lr_at_min / 10`, **only when the minimum is interior** (status `ok`). This is fastai's suggestion: one
  decade below the lowest smoothed loss. The minimum of a range test sits just before instability, so a constant LR
  there is too aggressive.
- `upper = lr_diverge / 3`. This is Smith's margin below the onset of divergence ("max_lr / 3"). For a censored test,
  `upper = lr_hi / 3`, flagged censored.
- A `no_descent` or `min_at_end` test gives no `lower`, and a `min_at_end` test is flagged `lower_censored` (its
  minimum lies beyond the sweep). A `diverged_at_start` test gives neither edge.
- Since `lr_diverge > lr_at_min`, the band always has `upper > lower` when it has both.

**Aggregated over the tests of one configuration** (all tests must share its identity, below):

- Each edge is the **median** of the tests that give it, over at least half of the tests.
- **The lower edge (v2):** with fewer than half of the tests giving one, it is null and flagged `lower_censored: true`.
  No "too low" warning is then possible.
- With fewer than half of the tests giving an upper edge (`diverged_at_start`), the upper edge is null (not measured).
- The upper median counts a censored test at its censored value `lr_hi / 3`. If the median is a censored value, that
  is, at least half the tests did not diverge, the upper edge is null and flagged `upper_censored: true`. No "too high"
  warning is then possible.
- The lower edge is rounded down to 3 significant digits; the upper edge is rounded up.
- **The indicator band's meaning.** The main group trains at its configured LR during the indicator sweep, so that
  curve's descent comes mostly from the main group.
  - An interior minimum marks where the indicator LR starts to cost more than the main group's progress gains. Its
    `lower` is then an indicator LR below the onset of harm, not a speed optimum. A configured indicator LR below it
    is flagged as "the periods may barely move", which is weaker evidence than the main band's lower edge.
  - A minimum at the end of the sweep says nothing about the indicator LR, so it gives no lower edge (section 0).

## 5. What the preflight compares against, and the cost

**A frozen band file, not a band recomputed per run.** A range test costs one to two GPU-minutes (section 6). Running
one inside every run's preflight would add that to every run and put a GPU job in a CPU check. Reading a file costs
milliseconds.

**The file** `configs/lr_bands_v1.yaml`:

- It holds one entry per measured configuration: its identity, its main and indicator bands, the run ids it was derived
  from, this SPEC's path and sha256, the layout and the sweep settings.
- **Shipped as a placeholder** (`status: placeholder`, no entries). The preflight then records the note "no LR band
  measured yet". No number is invented.
- It is written once, from section 6's runs, by `python -m neural_trade.experiments.lr_range band <run dirs> --out
  configs/lr_bands_v1.yaml`. After that it is frozen; a change is `lr_bands_v2.yaml`.

**The identity of a configuration.** It is a hash over every Config field except the following, which do not change
the optimisation problem at the first step:

- the `paths` group;
- the run control: `SEED`, `EPOCHS`, `EARLY`, `PATIENCE`, `SHUFFLE_BUFFER`, `TRAIN_METRICS_EVERY`, `CALLBACKS`,
  `LR_SCHEDULE_BOTH_OPTIMIZERS`;
- the data layout and source: `CSV_PATH`, `SYMBOL`, `QUOTE_CURRENCY`, `FEE_BPS`, `HALF_SPREAD_BPS`, `SLIPPAGE_BPS`,
  `WINDOW_STEP`, `MAX_SEQUENCE_COUNT`, `VAL_FRACTION`, `CAL_FRACTION`, `N_FOLDS`, `GAP_POLICY`, `FOLD_LAYOUT`,
  `TRAIN_MINUTES`, `VAL_MINUTES`, `CAL_MINUTES`, `TEST_MINUTES`, `FOLD_STARTS`, `FOLD_SPACING_DAYS`, `FOLD_INDEX`,
  `DATA_END`, `DATA_END_PROTECTED_DAYS`;
- the observers and the serving calibration: `PROBE_GRADIENTS`, `PROBE_EVERY`, `PREFLIGHT`, `MONITOR_MODE`,
  `MONITOR_THRESHOLDS`, `SEEDED_STOCHASTIC_LAYERS`, `DETERMINISTIC_GRU`, `METRICS`, `STEP_METRICS`, `VISUALIZATION`,
  `DELTA_SHRINKAGE`, `CONFORMAL_SCALE`;
- the two quantities checked: `LR` and `INDICATOR_LR_MULT`.

So a band measured on the screen layout applies to the same configuration on any layout. Any other difference, such as
an A/B arm that changes scales, the batch size, the loss or the architecture, gives another identity.

**The check** (`training.preflight`, inside `gate`, in the training process; no TensorFlow):

| case | finding |
|---|---|
| the file is a placeholder, or missing | note `lr_band`: "no LR band measured yet" |
| no entry has the run's identity | note `lr_band`: no band measured for this configuration, with its identity |
| the main LR `LR` is below the main band's lower edge (when it has one), or above its upper edge (when it has one) | **warning** `lr_band`, with the value, the band, the factor outside it and the entry |
| the indicator LR `LR x INDICATOR_LR_MULT` is outside the indicator band | **warning** `lr_band`, the same |
| inside the band, or the edge is null (`lower_censored`, `upper_censored`, or not measured) | nothing (the record lists the comparison) |
| `FREEZE_INDICATOR_PERIODS` | the indicator LR is not compared |

- Never a violation: the check never blocks.
- A warning is recorded in `preflight.json` (`findings` and `lr_band`), counted in `status.json` as
  `preflight_warnings`, and logged.
- The paired comparator refuses only `PREFLIGHT: warn` runs and skipped censuses (`comparator.preflight_refusal`), so a
  warning does not remove a run from a verdict. A verdict whose arms sit outside their bands is the lead's rule
  (criterion 4).

## 6. The measurement (criterion 3, the experimenter, after the command is merged)

**Configuration:** today's defaults, `configs/default.yaml`, with `CSV_PATH: Bitcoin_BTCUSDT.csv` (the local long file)
and the screen layout. The defaults include the D-073 hygiene bundle, `BATCH_SIZE 256`, adam and adam, and the
calibration pass on.

**Folds:** 3 dev folds of the screen layout. Each is the `FOLD_INDEX -2` training block of one slice of the long file.
The slices are three of the level-1 campaign's pre-registered slices (`configs/screens/campaign_l1/`), chosen for three
regimes:

- `2021-05-19T23:00:00` (the May 2021 crash, volatile);
- `2023-07-15T00:00:00` (quiet);
- `2024-12-05T00:00:00` (the newest of the four, high price level).

All are years before the protected span and before any study's judgement folds. Only their 6-hour training blocks are
read.

**Seeds:** 0, 1, 2 for each slice, so 9 range tests, each with a main and an indicator sweep. Each sweep uses the
defaults of section 2: 1e-6 to 1.0, 20 steps per decade, beta 0.9.

**Commands** (`$PY` is the `nt` interpreter; the GPU free per RUNBOOK "GPU rules"; no suite running):

```bash
PYTHONPATH=<checkout>/src $PY -m neural_trade.cli lr-range configs/default.yaml --set CSV_PATH=Bitcoin_BTCUSDT.csv \
    --data-end 2021-05-19T23:00:00 2023-07-15T00:00:00 2024-12-05T00:00:00 --seeds 0 1 2 \
    --runs-dir runs/experiments/lr_range_v2/runs --tag lr_range_v2
PYTHONPATH=<checkout>/src $PY -m neural_trade.experiments.lr_range band runs/experiments/lr_range_v2/runs/* \
    --out configs/lr_bands_v1.yaml
```

**Criterion 1's timing** is the first of the 9 tests, run alone first in a fresh process, on a quiet machine:

- the command's wall time, with the census cache warm and with it cold;
- the GPU part, from the first sweep step to the last. Its `lr_range.json` records `timing` per phase and `sec_per_step`
  per sweep.
- The target, fixed here: **at most 120 s of GPU time per test (build, trace and both sweeps)**. The census is CPU time,
  cached after the first run of a configuration, and is reported separately.

**Budget:** 9 tests at about 2 minutes each is about 18 GPU-minutes (an estimate). The item's cap is 3 GPU-hours.

**Recorded in `runs/experiments/lr_range_v2/REPORT.md`:**

- the 9 tests' `lr_at_min`, `lr_diverge`, status and per-test band, for both sweeps;
- the aggregated band and how many tests gave each edge;
- where today's `LR` (1e-3) and indicator LR (5e-3) fall against it, with the factor;
- the timings;
- the preflight's `lr_band` findings on a default run after the file is written.

The run directories' light files are committed (NT-010).

**Not a verdict.** D-082's deterministic mode is for verdict studies; these tests run on the fast default path.

## 7. What the band does not claim

- It is the band of the **starting** LR. A plateau schedule (`reduce_lr_on_plateau`) lowers the main LR later, and the
  check does not look at that.
- It is measured on a 360-window training block, where a batch of 256 is 71% of the block. The divergence edge is a
  property of the optimizer and the loss curvature, and carries over to the reference layout. The lowest-loss edge
  reflects fast fitting of a small block, and the SPEC does not claim it equals the reference layout's.
- `GRAD_CLIP_NORM` is part of the identity and is not swept. The curve records the pre-clip norms of both groups per
  step as a diagnostic.
- A configuration with no entry has no band: the check says so and does not borrow another configuration's band.
- The band ranks nothing and is not an A/B verdict. Criterion 4, the lead's rule, decides how A/B SPECs use it.
