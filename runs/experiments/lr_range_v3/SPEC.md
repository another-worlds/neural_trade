# lr_range_v3: the LR band with the other group frozen, a noise-free curve and an order-statistic warning rule (NT-404, D-086)

Pre-registered. This file is committed alone, before the code it needs exists and before any run (D-064's order). It
replaces `lr_range_v2` (5f6de772) for the next band file, `configs/lr_bands_v2.yaml`. v2 stays as committed: its
measurement is the record behind D-086. Every rule below is fixed here. A change after this commit is a new SPEC. The
band's numbers come only from the measurement in section 7; this SPEC contains none of them.

## 0. What changed from v2, and why

Everything not named here is v2's rule, unchanged: the screen layout, the build path and the preflight gate (v2
section 2), the schedule (1e-6 to 1.0, 20 steps per decade, 121 steps), the bias-corrected moving average (beta 0.9),
divergence at `s_k > m + 3|m|`, `START_STEPS` 2, `MIN_DESCENT` 1%, the per-test band `[lr_at_min / 10, lr_diverge / 3]`
and the configuration's identity (v2 section 5).

1. **The other group is frozen in each sweep.** In v2 the main group trained at its configured LR through the
   indicator sweep, so that curve fell mostly because the main group trained: 87-91% of each indicator sweep's
   descent was done by the configured indicator LR (v2 REPORT F2, D-086).
   - An interior margin (a minimum at least M steps below the top) could only suppress such an edge: v2's 7 interior
     indicator minima sat 1-6 steps below the top. It cannot measure the indicator LR. Freezing the main group removes
     the confound, so the indicator curve answers the question.
   - The same confound exists, milder, in v2's main sweep: the indicator group trained at 5e-3 there. One rule for both
     sweeps: each sweep moves one group's LR with the other group fixed at the shared starting state.
   - "Frozen" is defined in section 2.
2. **The curve is the loss of the whole training block in inference mode after each step,** not the step's own batch
   loss. The reason is batch noise:
   - In v2's 11 main sweeps, steps 0-20 (main LR at most 1e-5), the raw loss has a detrended sd of 1.1-2.2% of its mean
     per step (median 1.8%; from the committed `lr_range_curve.csv` files).
   - qa-deep's frozen-main reproduction on NT-329 (`D:/Разобрать/nt/nt_qa/nt329/runs_indonly/`, a tiny close-only
     configuration at batch 64 on the CPU, main LR 1e-10): over its first 30 steps the raw loss has a detrended sd of
     3.9% of its mean. Its interior minimum (descent 3.1%, `lr_at_min` 0.0501) lies within that noise. It is not
     evidence of an indicator response.
   - Under v2's rules, a curve that is flat apart from 1.8% independent noise per step gives status `ok` with an
     interior minimum in 52% of sweeps; that minimum falls anywhere from step 1 to step 112 (p5 to p95). At 3.9% noise,
     65% of flat curves give `ok`. The simulation is in appendix A.
   - A frozen-main indicator curve may be shallow, and on the batch loss it could not be told from a flat one. On the
     block's inference loss, a fixed set of weights has one value: a flat response stays flat, and the 1% descent test
     sees only the trajectory.
3. **The arms run with `DETERMINISTIC_GRU: true`** (D-082's mode, though this is not a verdict study). On the fast
   path, one cell's main `lr_at_min` moved 2.5x (8 grid steps: k 72, 78, 80) across three identical runs (v2 REPORT).
   - With the mode on, every cell reproduces bit for bit, so QA can check a cell by re-running it and the frozen band
     file is a deterministic function of the code, the data and this SPEC.
   - The mode freezes each cell's run noise; it does not remove it. The spread across tests stays, and the rule of
     section 5 absorbs it, because each test is an independent draw.
4. **12 slices with one seed each** (seed i on slice i), not 3 slices x 3 seeds. The rule's unit must be an
   independent test. v2's 9 tests shared 3 slices, and the slices differed: every edge of the volatile 2021 slice was
   at or below 1e-3, those of the two quiet slices 0.00089-0.00141.
5. **The warning rule** (section 5) is an order-statistic bound with a margin of 1.5 grid steps. It replaces v2's
   median edge as the threshold. Under v2's rule the median of 9 tests landed exactly one grid step above 1e-3, and a
   warning fired at the sweep's resolution (qa-deep on NT-329, NT-404 criterion 5).
6. **The statuses get a stated order** (section 3), with `no_descent` before `min_at_end`; v2's section 3 left it
   open. Two statuses are new: `plateau` (a minimum that the curve never rises from) and `masked_at_start`. One error
   status is new: `frozen_moved`.
7. **A new band file format** (section 6), whose groups carry no `lower` or `upper` key. Today's `check_lr_band`
   therefore finds no edge in it and cannot apply v2's rule to it by mistake.

## 1. Question

As in v2 (D-074 point 3): for each optimizer group, the band of starting LRs that train this configuration well under
its own optimizer, measured from the starting state, with the configured LR (`LR` for the main group,
`LR x INDICATOR_LR_MULT` for the indicator logits) judged against it. The preflight warns only when the measurement
excludes the configured LR from the band by more than the sweep's resolution (section 5).

## 2. The range test

**Data and model:** v2 section 2, unchanged.
- The screen layout's `FOLD_INDEX -2` training block (about 360 windows, 6 hours) of the 4,500 windows that end at the
  slice's `DATA_END`; only that block is read.
- The model is built as `train_and_evaluate` builds it, and goes through the preflight gate. `SEEDED_STOCHASTIC_LAYERS`
  is forced on.

**Two sweeps from one state** (the same weights after the fits and the calibration pass, freshly initialised optimizer
state, the same batch sequence, the same noise streams):
- **main:** the main optimizer's LR follows the schedule; the indicator optimizer's LR is exactly 0.0 at every step.
- **indicator:** the indicator optimizer's LR follows the schedule; the main optimizer's LR is exactly 0.0 at every
  step. "Main" is every trainable variable outside the indicator logits, the `meta_adjust` network of
  `ADAPTIVE_INDICATORS` included. So this sweep moves only the global period logits.

**"Frozen" means LR exactly 0.0, and nothing else changes.**
- The step is the configured `train_step`, traced once: both groups' gradients, the finite-gradient guard, the
  per-group clip, and both `apply_gradients` calls. The frozen group's optimizer slots and step counter advance; its
  weights do not.
- **Why the weights stay bit-identical.** For every optimizer the registry builds (adam, adamw, sgd_momentum,
  rmsprop, nadam), a variable's update is the LR times a finite quantity:
  - momentum accumulators start at 0 from the sweep's reset, and stay 0 while every increment is `0 x g`;
  - AdamW's decoupled decay is `w x wd x lr`.
  At LR 0 every update is +0 or -0, and `w - (+-0) = w` exactly in IEEE 754 for finite `w`. The guard zeroes any
  non-finite gradient, and the per-group clip bounds the gradient norm by `GRAD_CLIP_NORM`, so the slots stay finite.
- **What a step writes besides the updates.**
  - The non-trainable fitted statistics (`TRUNK_INPUT_NORM`, the direction-skip standardisation) are not written by a
    step.
  - `clip_learned_periods` re-assigns `clip(logit, lo, hi)`, which equals the logit when the logit is inside its
    bounds. Every default starting period lies strictly inside `[MOMENTUM_CLIP_MIN, LOOKBACK]` = [2, 60]
    (3 to 55).
- **Why LR 0, and not a skipped update or non-trainable variables.**
  - The traced graph stays the one training uses: Keras keeps the LR as a variable, so changing it does not retrace.
  - The guard still sees both groups' gradients, as in training.
  - No training code changes.
- **Checked in every test.** After each sweep, every variable of the frozen group must equal its value at the sweep's
  start, bit for bit. Otherwise that sweep's status is `frozen_moved` (an error that gives no edge, section 3).

**One step k:**
1. Set the swept group's LR to `lr_k` and the frozen group's LR to 0.0.
2. Run one `train_step` on the step's batch, drawn as in v2: `BATCH_SIZE` windows without replacement from a seeded
   permutation, redrawn when it runs out.
3. Then the **evaluation**: the objective's `total` on the whole training block in inference mode (`training=False`:
   no dropout, no noise layer draws), with the weights after step k's update. It is one forward pass of all `n_train`
   windows and changes no state the training reads: no weight, optimizer slot, step counter or random stream.

**What each row of the curve records:**
- the step's own training loss `L_k` (v2's column `loss`);
- the evaluation `E_k` (`eval_loss`) and its smoothed value (`smoothed`, now of `E`);
- both LRs (the frozen one 0.0) and the pre-clip norms of both gradient groups;
- the number of loss terms whose non-finite mask fired in the step (`masked_train`) and in the evaluation
  (`masked_eval`);
- the largest absolute change of any indicator logit since the sweep's start (`ind_logit_move`, logit units; a
  diagnostic, exactly 0 in a main sweep);
- the seconds of the train step (`seconds`) and of the evaluation (`eval_seconds`).

**Stopping:** at the divergence step (section 3), or after step K = 120.

## 3. The curve rules

- **The curve is `E`.**
  - `A_{-1} = 0`, `A_k = 0.9 A_{k-1} + 0.1 E_k`, and `s_k = A_k / (1 - 0.9^(k+1))`, as in v2.
  - `E_k` belongs to `lr_k`, the LR of the update that produced its weights. v2's `L_k` was computed before step k's
    update, so v2's curve lagged one step behind its LR. This one does not.
- **Divergence** at the first step at which any of these holds:
  - `L_k` or `E_k` is not finite (`diverged_on`: `non_finite_train` or `non_finite`); step 0 included, as in v2's
    code;
  - for `k >= 1`, `masked_eval_k > 0` (`masked`). A loss with a term replaced by 0 is not on the same curve, and a term
    that blows up as the LR grows is the divergence;
  - for `k >= 1`, `s_k > m_{k-1} + 3 |m_{k-1}|`, with `m_{k-1} = min_{j<k} s_j` (`rise`).
  - `lr_diverge = lr_k` at that step. With no divergence by step K, `lr_diverge` is null (censored above).
- **The minimum:** `k_min = argmin s_k` over the steps before the divergence step (all steps if none); the first index
  wins a tie. `lr_at_min = lr_{k_min}`.
- **Descent:** `descent = (s_0 - s_{k_min}) / max(|s_0|, 1e-12)`.
- **Rebound after the minimum:** `rebound = (max_{k_min < k < end} s_k - s_{k_min}) / max(|s_0|, 1e-12)`, with
  `end` the divergence step (exclusive) or K + 1. It is 0 when no step follows `k_min`. (The name avoids v2's
  `diverged_on: rise`, which keeps its meaning.)
- **The status, the first that applies:**

| order | status | when | why it comes here |
|---|---|---|---|
| 1 | `frozen_moved` | the frozen group's weights changed (section 2) | an error: the sweep is not the one specified |
| 2 | `masked_at_start` | `masked_eval_0 > 0` | the curve has a term replaced by 0 from its start: no curve to read |
| 3 | `diverged_at_start` | divergence at `k <= 2` | `lr_lo` is already unstable; a descent cannot be judged on 3 steps |
| 4 | `no_descent` | `descent < 0.01` | on a curve that never fell by 1%, the minimum's location means nothing, so this comes before 5 and 6 |
| 5 | `min_at_end` | no divergence and `k_min = K` | the loss was still falling at the top: the minimum lies beyond the sweep |
| 6 | `plateau` | no divergence, `k_min < K` and `rebound < 0.01` | the curve fell, then never rose by 1% of `s_0`: the minimum is not resolved (a flat stretch, or a float tie on a curve converging to a constant, for example logits held at their clip bounds) |
| 7 | `ok` | otherwise | an interior minimum the curve rises from, or one followed by a divergence |

- `plateau` would have removed most of v2's shallow confounded minima as well. In 5 of v2's 7 interior indicator
  minima the smoothed loss rose 0.03-0.97% of `s_0` afterwards, so they would be `plateau`; the other two rose 2.5% and
  3.4%. With v2's 2 `min_at_end` tests, 7 of 9 tests would then give no indicator lower edge.
- **Diagnostic only, never used for the band:** `lr_steepest` (as v2), `descent`, `rebound`, and `ind_logit_move` at
  `k_min` and at the step of the configured indicator LR. On this grid 5e-3 lies at k = 73.98; the nearest step is
  k = 74, 5.01e-3.

## 4. The edges of one test

Per sweep (main or indicator), from its status:

| status | lower edge | upper edge |
|---|---|---|
| `ok` | `lr_at_min / 10` | `lr_diverge / 3`, or censored at `lr_hi / 3` without a divergence |
| `no_descent` | none | `lr_diverge / 3` if it diverged, else censored |
| `min_at_end`, `plateau` | none (the minimum is not shown to be interior) | censored (no divergence, by definition) |
| `diverged_at_start`, `masked_at_start`, `frozen_moved` | none | none |

Edges are kept at full float precision, together with the step index k they come from. They are never rounded.

## 5. The band and the warning rule

**The units.** The n tests of one configuration, each on its own slice with its own seed (section 7). They are
independent draws of the edge over the slices, the seeds and the run noise. The rule needs at least 6 tests; with fewer
there is no bound and no warning.

**The order statistic.** With `alpha = 0.025` (one-sided, per edge), let `j = max { j >= 1 : P(Bin(n, 1/2) <= j - 1)
<= alpha }`, so n = 12 gives j = 3 (level 79/4096 = 0.0193). Per group:
- **`lower_edge_bound`** `L*` = the j-th smallest of the n lower edges, a test without one counting as minus infinity.
  It is null when at least j tests give no lower edge. Every non-`ok` test therefore counts against a "too low"
  warning: a test that measured no interior minimum is no evidence of one.
- **`upper_edge_bound`** `U*` = the j-th largest of the n upper edges, a censored test or one without an upper edge
  counting as plus infinity. It is null when at least j tests are censored or give none.
- `L*` is a one-sided lower confidence bound for the median lower edge over the population of tests, and `U*` an
  upper one for the median upper edge, each at level `1 - P(Bin(n, 1/2) <= j - 1)`.

**The rule** (the preflight, NT-404 point 3). Let `steps(a, b) = 20 x log10(a / b)` be the distance in grid steps.
- **Too low:** warn when `L*` is not null and `steps(L*, configured LR) > 1.5`.
- **Too high:** warn when `U*` is not null and `steps(configured LR, U*) > 1.5`.
- **Why 1.5 steps** (criterion 5: never fire at or below one step, 10^(1/20) = 1.122x).
  - An edge is a grid point, known to about half a step either way. 1.5 steps is therefore the smallest measured
    distance at which the true edge is still more than one step away.
  - For an LR on the grid, such as 1e-3 (k = 60), the rule fires only at 2 steps or more, the same as "more than one
    step". For an LR off the grid it removes a warning at 1.02 steps: 5e-3 is 0.02 steps below a grid point, so an
    edge one grid point above it is 1.02 steps away.
  - For today's LRs the distances are whole numbers (1e-3) or whole numbers minus 0.02 (5e-3), never near 1.5. So
    v2's float trap cannot recur for them: there, 0.0011220/0.001 against 10^(1/20) differed only in the last bits.
- **The guarantee.** Suppose the configured LR is not more than 1.5 steps below the population median lower edge `m`,
  that is `m <= 10^(1.5/20) x LR`. Then each test supports a warning (`edge > 10^(1.5/20) x LR`) with probability at
  most `P(edge > m) <= 1/2`. So P(false "too low") <= P(Bin(12, 1/2) >= 10) = 0.0193, and likewise for "too high".
  Over the four edges (two groups, two sides) the bound is at most 0.077 (Bonferroni).
- **Power, n = 12.** A warning needs at least 10 of the 12 tests to put the edge more than 1.5 steps beyond the LR.
  If each test does so with probability p, P(warn) is 0.083 at p = 0.6, 0.56 at p = 0.8, 0.89 at p = 0.9 and 0.98 at
  p = 0.95.
- **The medians** of v2's rule (the median of the edges given, over at least half of the tests, censoring as in v2)
  are written beside the bounds for reading only. They decide nothing.

**The check** (NT-404 point 3 implements it; it never blocks, as in v2):

| case | finding |
|---|---|
| the file is a placeholder, or missing | note `lr_band`: "no LR band measured yet" |
| no entry has the run's identity | note `lr_band`: no band for this configuration, with its identity |
| main `LR` against the main bounds by the rule above | **warning** `lr_band`, with the value, the bound, the median, the factor, n, j, and "at least n - j + 1 of n tests put the edge more than 1.5 grid steps beyond it" |
| indicator `LR x INDICATOR_LR_MULT` against the indicator bounds | **warning**, the same. "Too low" says the periods may barely move at this LR, and that this evidence is weaker: it is measured at initialisation with every network weight fixed, and it does not see the direction loss (section 9; v2 REPORT F5) |
| inside, within 1.5 steps, or the bound is null | nothing; the record lists each comparison with its distance in steps |
| `FREEZE_INDICATOR_PERIODS` | the indicator LR is not compared |

The rule's numbers (`alpha`, the margin of 1.5 steps, 20 steps per decade) are written in the file's `rule` block
(section 6), and the check applies them as written there.

## 6. The band file `configs/lr_bands_v2.yaml`

**Written once**, from section 7's band tests only, by the package's band command under the v3 rule (`band ... --rule
v3 --out configs/lr_bands_v2.yaml`, the code of section 11). The command refuses:
- tests of different identities or different sweep settings (as v2);
- two tests on one slice, and fewer than 6 tests (no bound);
- writing over a measured file.

**Contents:**

```yaml
version: 2
status: measured
spec: runs/experiments/lr_range_v3/SPEC.md
spec_sha256: <sha256 of this SPEC, LF bytes>
created_utc: <stamp>
rule: {kind: order_statistic, alpha: 0.025, margin_steps: 1.5, steps_per_decade: 20}
bands:
  - identity: <16 hex>
    label: configs/default.yaml
    layout: screen
    sweep: {lr_lo, lr_hi, steps_per_decade, beta, diverge_rise, min_descent, lower_divisor, upper_divisor,
            other_group: frozen, curve: eval, deterministic_gru: true}
    n_tests: 12
    slices: [...]
    seeds: [...]
    runs: [...]
    main:        # and the same block for indicator
      status_counts: {ok: , no_descent: , min_at_end: , plateau: , diverged_at_start: , masked_at_start: , frozen_moved: }
      tests: [{run, slice, seed, status, k_min, lower_edge, k_diverge, upper_edge, upper_censored}, ...]
      j: 3
      level: 0.0193
      lower_edge_bound: <float or null>
      lower_edge_bound_k: <int or null>
      upper_edge_bound: <float or null>
      upper_edge_bound_k: <int or null>
      lower_median: <float or null>   # for reading only
      upper_median: <float or null>   # for reading only
```

**Frozen (D-064).**
1. The experimenter commits the file alone, in one commit with nothing else, and the REPORT gives its sha256 (LF
   bytes).
2. NT-404 point 3 points the preflight at it and adds a test that pins that sha256.
3. The lead reviews the file against today's defaults before point 3 merges (criterion 4), so no warning reaches a
   default run unreviewed.
4. The file is never edited; a change is `lr_bands_v3.yaml`.

`configs/lr_bands_v1.yaml` (the placeholder, 3adb3bc3) stays as it is.

## 7. The measurement

**Configuration.** `configs/default.yaml` with `--set CSV_PATH=Bitcoin_BTCUSDT.csv --set DETERMINISTIC_GRU=true`, the
screen layout, `--other-group frozen --curve eval`, and the default sweep (1e-6 to 1.0, 20 steps per decade). The
identity excludes `DETERMINISTIC_GRU`, so the band applies to the default fast path. The code is the merged head of
section 11's item. The experimenter pins it in a worktree and records its sha in the REPORT.

**Slices: 12, by a fixed rule.** The first day of every fourth month at 00:00 (file clock), from 2018-05-01 to
2022-01-01:

| slice | 2018-05-01 | 2018-09-01 | 2019-01-01 | 2019-05-01 | 2019-09-01 | 2020-01-01 | 2020-05-01 | 2020-09-01 | 2021-01-01 | 2021-05-01 | 2021-09-01 | 2022-01-01 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |

- **Data check (done before this commit, data only, no run).** In the 4,700 bars before each `DATA_END` there is no
  gap. The share of flat bars (high = low) is 0.0-27% (2019-01-01 the highest), and 1-minute realised volatility is
  5.7-14.0 bps. For comparison, v2's 2023-07-15 slice, whose tests ran cleanly, had 15.7% flat bars.
- **Why these slices.**
  - Every slice is years before the protected last 64 days (D-020).
  - Every slice is outside every span earlier studies used on the long file: the judgement folds of capacity_v1 and
    acc_recheck_v1 (2022-11-22 to 2023-03-15) and of loss_prune_v1 (2023-11-04 to 2024-03-19), and the choice spans
    of `long_360d_stab` and the micro loop (2024-05 onward).
  - The newer data stays free for later judgement folds. The tactical session's lockbox (12 months of 2019-2024) was
    looked at on 2026-10-13 and is spent.
- **Spares, in order:** 2022-05-01 (seed 12), then 2022-09-01 (seed 13). A slice is replaced only when the data path
  refuses it before anything is built, or its training block has fewer than 300 windows. Any other failure is re-run
  once; a second failure is reported, and n falls.

**Order of runs.** All runs use the same `NT_PREFLIGHT_CACHE`. Before each timed run the machine is quiet (system CPU
below about 15%; RUNBOOK "GPU rules"), and the GPU is free.
1. **Test 1, the pilot:** slice 2018-05-01, seed 0, deterministic, in a fresh process with the census cold. It is part
   of the band.
2. **The fast-path pilot,** for timing only: the same slice and seed with `DETERMINISTIC_GRU: false`, in
   `runs/experiments/lr_range_v3/timing_runs/`, outside the band's glob. Its census is cold too: the census key holds
   the field.
3. **Tests 2-12** in one process, with the census warm.
4. **The deterministic re-run of test 1** in a fresh process, in `timing_runs/`. Every curve column except `seconds`
   and `eval_seconds`, and every group summary except `timing`, must equal test 1's bit for bit. If they do not, the
   REPORT says so and drops the reproducibility claim; the band is still written, since the rule does not need
   determinism.
5. **The band:** the command of section 6 over `runs/experiments/lr_range_v3/runs/*`. Then the file is committed alone.

**Commands** (`$PY` is the `nt` interpreter, the code pinned in `<wt>`):

```bash
COMMON="configs/default.yaml --set CSV_PATH=Bitcoin_BTCUSDT.csv --other-group frozen --curve eval"
PYTHONPATH=<wt>/src $PY -m neural_trade.cli lr-range $COMMON --set DETERMINISTIC_GRU=true \
    --data-end 2018-05-01T00:00:00 --seeds 0 --runs-dir runs/experiments/lr_range_v3/runs --tag lr_range_v3
PYTHONPATH=<wt>/src $PY -m neural_trade.cli lr-range $COMMON --set DETERMINISTIC_GRU=false \
    --data-end 2018-05-01T00:00:00 --seeds 0 --runs-dir runs/experiments/lr_range_v3/timing_runs --tag lr_range_v3_fast
PYTHONPATH=<wt>/src $PY -m neural_trade.cli lr-range $COMMON --set DETERMINISTIC_GRU=true --pair-seeds \
    --data-end 2018-09-01T00:00:00 2019-01-01T00:00:00 2019-05-01T00:00:00 2019-09-01T00:00:00 \
               2020-01-01T00:00:00 2020-05-01T00:00:00 2020-09-01T00:00:00 2021-01-01T00:00:00 \
               2021-05-01T00:00:00 2021-09-01T00:00:00 2022-01-01T00:00:00 \
    --seeds 1 2 3 4 5 6 7 8 9 10 11 --runs-dir runs/experiments/lr_range_v3/runs --tag lr_range_v3
PYTHONPATH=<wt>/src $PY -m neural_trade.cli lr-range $COMMON --set DETERMINISTIC_GRU=true \
    --data-end 2018-05-01T00:00:00 --seeds 0 --runs-dir runs/experiments/lr_range_v3/timing_runs --tag lr_range_v3_rerun
PYTHONPATH=<wt>/src $PY -m neural_trade.experiments.lr_range band runs/experiments/lr_range_v3/runs/* \
    --rule v3 --out configs/lr_bands_v2.yaml
```

Without `--pair-seeds` (optional in section 11), step 3 runs one command per slice with its seed.

**Stop rules (fixed now).**
- **S1.** If test 1's `gpu_part_s` exceeds 300 s, stop and report before step 3: the 12 tests would exceed 60 GPU-minutes,
  1.6 times the estimate.
- **S2.** If the deterministic mode costs more than +50% per train step, stop and report before step 3. The cost is the
  ratio of the median `seconds` over both sweeps, test 1 against the fast-path pilot. This is D-082 point 3's revisit
  line, and the lead decides:
  - (a) pay it;
  - (b) run every band test on the fast path, test 1 included (the deterministic test 1 then moves to `timing_runs/`),
    and drop the reproducibility claim.
- **S3.** If the measurement's `gpu_part_s` reaches 75 GPU-minutes in total, stop and report.

**Recorded in `runs/experiments/lr_range_v3/REPORT.md`:**
- every test's two sweeps: status, `k_min`, `lr_at_min`, `k_diverge`, `lr_diverge`, `descent`, `rebound`, the edges;
- the frozen-group check of every sweep;
- the masked counts;
- `ind_logit_move` at `k_min` and at k = 74;
- the indicator curve's flat start: `max_{k <= 40} |E_k / E_0 - 1|`. By then a logit has moved about
  `9.2 x lr_40` = 9.2e-4, since Adam moves a weight by about the LR per step;
- per group: n, the status counts, j, the level, `L*`, `U*`, the medians, and the file's sha256;
- today's defaults (`LR` 1e-3, indicator LR 5e-3) against the bounds: each distance in steps and the rule's outcome,
  computed by a script from section 5's text;
- timings: per test `gpu_part_s`, the trace, the median `seconds` and `eval_seconds`, the deterministic mode's cost
  from the pilot pair, and the machine's load;
- the re-run's equality;
- an independent re-derivation (as v2's `check_band.py`) of every status, edge and bound from the raw curves and this
  SPEC's text, with 0 mismatches expected;
- the run directories' light files, committed (NT-010).

**Not a verdict.** The band ranks nothing; criterion 4 and the per-arm LR rule (OPERATING_MODEL) decide how studies
use it.

## 8. The expected outcome (stated before any run)

**Main group** (estimates from v2's 9 edges; v3's curve, frozen indicator group and slices differ, so these are
estimates). v2's main edges lay at -13, -7, -1, 0, +1, +3, +3, +3, +3 grid steps from 1e-3: median one step above.
- **"Too low"** needs at least 10 of 12 tests at +2 steps or more (`k_min >= 82`). Estimated P(warn):
  - about 0.7% if v3's slices behave like v2's mix;
  - about 18% if they behave like v2's two quiet slices (v3's slices have 5.7-14 bps volatility, against 5.7-6.4 for
    v2's quiet slices and 32 for its volatile one);
  - up to 68% if, in addition, v3's curve puts every minimum one step later.
  - The step-ahead timing of section 3 should, if anything, move minima one step earlier: an estimate.
- **"Too high":** in v2, 5 of 9 tests did not diverge. At that rate, fewer than 3 of 12 are censored with probability
  0.7%, so `U*` is expected null. A warning would also need `U*` below 8.4e-4 (`lr_diverge` below 2.5e-3), against
  v2's smallest `lr_diverge` of 0.112. Not expected.

**Indicator group** (frozen main). No measurement applies: v2's curves were confounded, and qa-deep's frozen curve was
noise on another configuration. The SPEC states the scenarios and does not predict which holds.
- **(a) The curves fall by less than 1%:** `no_descent` in most tests, so `L*` is null and there is no warning.
  Reading: at initialisation, with every network weight fixed, the periods move the loss by less than 1% at any
  indicator LR up to 1.0.
- **(b) At least 3 tests are `min_at_end` or `plateau`:** `L*` is null and there is no warning. Reading: the minimum
  is not resolved below the top of the sweep, for example logits held at their clip bounds.
- **(c) Resolved interior minima in at least 10 tests:** a warning iff `L* >= 6.31e-3`, 2.02 steps above 5e-3. That
  takes an interior minimum at k >= 96 (`lr_at_min >= 0.0631`) in at least 10 tests; k = 95 (an edge of 5.62e-3) is
  1.02 steps away and does not count.
  - A first-principles estimate, labelled as such: under Adam's normalised steps a logit moves about `9.2 x lr_k` by
    step k, so moving a period's logit by about one unit takes `lr` near 0.1 (k near 100).
  - If the best periods for the fixed initial network lie about one logit unit from the textbook starts, the minima
    fall near k 100-110 after the smoothing lag. The warning would then fire, with a factor of about 2-6.
- **"Too high"** for the indicator group: v2's indicator sweeps never diverged (9 of 9), and logits held inside their
  clip bounds can hardly quadruple the loss. `U*` is expected null.

**Overall.**
- With no warning, the configured LRs stand unflagged.
- A warning means at least 10 of 12 independent tests put the edge more than 1.5 grid steps beyond the configured LR.
  The lead reviews it before any LR changes (criterion 4).
- The false-warning bound of section 5 holds whatever the scenario.

## 9. What the band does not claim

- **The starting LR, measured at initialisation.** v2 section 7 holds: the plateau schedule lowers the main LR later,
  and a batch of 256 is 71% of the 360-window block, so the lowest-loss edge reflects fast fitting of a small block.
- **Each band is a partial response,** the other group fixed at its starting state. In training both groups move
  together.
- **The indicator band is measured with every network weight at its initial value.** That includes `meta_adjust` and
  the trunk's input standardisation, fitted at the starting periods.
  - With `DIRECTION_DEEP_ZERO_INIT` (default since D-073), the deep direction logit's kernel is 0 at initialisation and
    stays 0 while frozen, and the skip reads trailing returns. So the direction loss does not depend on the periods
    anywhere in the indicator sweep. The indicator band sees only the other loss terms.
  - The band does not claim the indicator LR that is best later in training.
- **The lower edge is fastai's heuristic** (one decade below the lowest smoothed loss of a 121-step sweep). It speaks
  to progress within about a hundred steps. A training run takes hundreds to thousands of steps, over which a lower LR
  may still move the weights, the periods included. That is why "too low" is a warning for the lead, and the
  indicator's "too low" is labelled weaker evidence.
- **The smoothing lag.** The moving average (beta 0.9) puts the smoothed minimum about 6 steps (0.3 decades) after
  the curve's own minimum in appendix A's dip case. This is part of the definition, as in v2.
- **The slices.** The 12 are a systematic sample of 2018-2022 on the long file, which is not Binance (NT-308). The
  guarantee treats them as exchangeable draws from that period.
- **The identity's lifetime.** The band applies only to the identity measured. The identity hashes every Config
  field, so a field added later changes it, even at a default that keeps today's behaviour: v2's identity
  0c2119911b2b35b9 no longer matches today's default since NT-369 added `INDICATOR_RATIO_FLOOR`. After any identity
  change the check notes "no band for this configuration" until a re-measurement.
- **The deterministic mode's effect.** The mode computes the same GRU with another kernel. That it leaves the edges'
  distribution unchanged is assumed, not tested.
- **Not an A/B verdict, and nothing is ranked.**

## 10. GPU estimate and cap

- **Measured (v2, fast path, quiet machine):**
  - per test, build 4.4-5.1 s, calibration 2.8-4.4 s, trace 13.6-14.1 s, train step median 0.295 s (0.281-0.326);
  - `gpu_part_s` 79.9-97.5 s (median 84.0).
- **Assumed (estimates):**
  - the deterministic mode costs +34% per step (+20% to +48%; NT-312, measured on a loaded CPU);
  - the evaluation pass costs +35% per step (+25% to +60%): one forward pass is about a third of a training step's
    ops;
  - the trace takes 30-60 s (the unrolled GRU, plus the evaluation function's own trace).
- **Per test:** 242 steps x 0.295 x 1.34 x 1.35 = 129 s of sweeps, plus about 45 s of build, calibration and traces,
  about 175 s in all. Range 140-235 s.

| part | runs | estimate (GPU-min) |
|---|---|---|
| band tests | 12 | 35 (28-47) |
| fast-path pilot | 1 | 2 |
| deterministic re-run | 1 | 3 |
| **total** | 14 | **about 40 (32-54)** |

- This is twice the backlog's "about 20 GPU-minutes", for three reasons: the evaluation pass, the deterministic mode
  and 12 tests instead of 9.
- The cap is the item's 3 GPU-hours (OPERATING_MODEL). Stop rules S1-S3 (section 7) stop the measurement well before
  it.
- The census is CPU time, cold once per `DETERMINISTIC_GRU` value: about 30 s, and in v2 a commit-charge rise of about
  25 GB. It is reported apart.

## 11. The code this SPEC needs (an implementer-maths item before the measurement)

In `experiments/lr_range.py` and the `lr-range` command. The default options keep today's behaviour bit for bit.
1. **`--other-group {configured,frozen}`** (default `configured`): section 2's freeze, the per-sweep frozen-group check
   (`frozen_moved`), and `other_group` in the summary's `sweep` block.
2. **`--curve {train,eval}`** (default `train`): section 2's evaluation, the new curve columns, and section 3's rules
   on `E` (divergence on `L` or `E`, `masked`, `masked_at_start`, `plateau`, `rebound`). Under `train`, v2's rules
   are unchanged.
3. **`band --rule v3`:** section 5's bounds and section 6's file, which has no `lower` or `upper` key in a group.
4. **Optional: `--pair-seeds`,** the i-th slice with the i-th seed only.
5. **When an option of 1-3 is on,** the summaries and the band file name this SPEC and its sha256. The summary's
   `sweep` block also records `deterministic_gru`, so the band command refuses to mix the two modes.

## Appendix A. The flat-curve simulation (section 0, item 2)

numpy, `default_rng(1)`, 20,000 draws per case. `L_k = mu_k (1 + sigma e_k)`, `e_k` independent standard normal,
k = 0..120, through v2's rules (the moving average, divergence, `k_min`, descent, and the statuses in the code's order).
The cases and the share of each status:

| case | `ok` | `no_descent` | `min_at_end` | `k_min` of the `ok` sweeps (p5 / p25 / p50 / p75 / p95) |
|---|---|---|---|---|
| flat (`mu_k = 1`), sigma 0.018 | 0.520 | 0.474 | 0.006 | 1 / 6 / 36 / 79 / 112 |
| a real dip, sigma 0.018 | 0.792 | 0.208 | 0.000 | 101 / 104 / 106 / 108 / 111 |
| flat, sigma 0.039 | 0.648 | 0.344 | 0.008 | 1 / 4 / 31 / 76 / 111 |
| a real dip, sigma 0.039 | 0.715 | 0.279 | 0.006 | 1 / 94 / 104 / 108 / 115 |

The dip is `mu_k = 1 - 0.03 exp(-(k - 100)^2 / 128)`: a 3% fall centred at k = 100 (LR 0.1), 8 steps wide.
- sigma 0.018 is v2's median batch noise at batch 256, and 0.039 that of qa-deep's frozen curve at batch 64.
- Batches are independent draws (the permutation is redrawn for every batch of 256 out of 360 windows), so the noise
  is close to independent from step to step.
