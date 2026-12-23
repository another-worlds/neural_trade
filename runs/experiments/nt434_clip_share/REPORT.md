# NT-434 (exploratory): why `example_6h`'s rule `max_clipped_share: 0.5` rejects today's default network

**Exploratory.** This diagnoses one screen rule. It has no SPEC and gives no verdict.

- **Who and where:** experimenter-maths, 2026-12-23, branch `nt-434`. The worktree is based on 88bf4ddc; `screen.py`
  and `custom_model.py` are as of c0e7c262.
- **Where the numbers come from.** Every number below comes from a file in this folder, or from a committed file it
  names:
  - the per-step records `data/*.jsonl`, written by `measure_grad_norms.py`;
  - the stored runs' counters `data/stored_clip_stats.json`, from `stored_clip_stats.py`;
  - NT-423's CPU smoke rows and specs, copied to `data/nt423_smoke/` from its scratch store;
  - the summary `summary.json`, from `analyse.py`;
  - the tables T0-T5 in `tables.md`, which `report_tables.py` writes from those files. They are copied at the end;
  - the run logs in `console/`.
- **No number comes from the test block.** The data loader builds it, as in every run, but training reads the train
  block, the screen's AUC the validation block, and calibration samples training batches.
- **Steps and epochs.** "Step" means one optimizer update. Epochs are numbered from 1 here: the rule skips epoch 1
  and judges epoch 2. In the code and the JSON files they are 0 and 1.

- **Corrected after QA (2026-12-23, the lead).** `qa-deep` reproduced every number (its report:
  `D:/Разобрать/nt/nt_scratch_1223/qa434/`) and passed the conclusion. It found five sentences stronger than the
  evidence; they are corrected in place and marked "(QA)". The numbers are unchanged.

## The answer

**The rule is wrong; the clip is not shown to be wrong.** Uncalibrated, on the CPU, `example_6h` fails 7 of its 8
LR 1e-4 trials and none of its 8 LR 1e-3 trials (T0). It fails them for two reasons. Both lie in the screen (its rule
and its spec), not in training:

1. **The rule counts a norm that nothing clips.**
   - **The rule.** `clipped_share` is the share of judged steps on which the norm of all gradients together is at
     or above `GRAD_CLIP_NORM`, which is 20.
   - **The clip.** Training clips two groups separately, each against 20: the network weights ("main") and the
     indicator logits ("indicator").
   - **The gap.** The main group's norm sits just under 20 on many judged steps (batch 64: medians of about 18 to 21)
     and the indicator group adds to it (medians of 3.7 to 10.6) (QA). So their joint norm, √(main² + indicator²),
     reaches 20 on steps where neither group is clipped.
   - **Measured.** Over the 8 uncalibrated LR 1e-4 trials, the joint norm was at or above 20 on 24 of 32 judged
     steps; a group was clipped on 17 (T0). Judged by each group's own clipped share, 4 of the 8 fail instead of 7.
   - **What exists.** The exact per-group counts exist since NT-037 (`grad_clip_steps_main` and
     `grad_clip_steps_indicator`). The screen does not read them, and its sampler's docstring calls its share an
     approximation.
2. **The spec judges an objective that no real training uses, inside its initial transient.**
   - **No calibration.** `example_6h` sets `run.calibrate: false`, although the screen's default is true and every
     stored real training calibrated (T5). Without calibration the NLL term keeps weight 1.0. Calibration sets it to
     0.302-0.366 (T4).
   - **The NLL term dominates.** At initialisation, on a fixed batch, the NLL term's gradient alone has 84-94% of the
     norm of the main group's whole gradient (T3).
   - **Few steps before judging.** The rule skips only epoch 1. With 360 training windows that is 6 steps at
     batch 64 and 2 at batch 256. A one-epoch screen skips nothing, because the unset skip is then clamped to 0 (T1c).
   - **The learning rate.** LR 1e-4 is 6.31 times below the lower edge of the measured LR band. The preflight warns
     that "the run may barely move these weights at this LR" (`console/gpu_console.log`).
   - **So the judged steps sit in the transient.** At LR 1e-4 and batch 64 the main group's median norm is 42.8 at
     the first step and 16.9-21.4 at the judged steps; at LR 1e-3 it is 9.3-14.2 (T1b).
   - **Calibrated, the trials pass.**
     - All 8 LR 1e-4 trials pass, by the joint rule and per group, and so do trials 8 and 12 at LR 1e-3 (T0).
     - Over the 8 LR 1e-4 trials the joint norm was at or above 20 on 4 of 32 judged steps, and a group was clipped
       on 3. Uncalibrated it was 24 and 17 (T0).
     - **The NLL weight alone does the same on the two trials that tested it** (one slice, one seed, one run each; QA).
       With only the NLL weight set to the calibrated value and no calibration,
       trials 0 and 4 pass too. Their row shares are 0.17 and 0.00, against 0.83 and 1.00 uncalibrated, and no group
       is clipped on a judged step (T0, T1).

**The clip itself.** In calibrated real trainings of today's network, and of study arms built on it, the clip acts on
few steps (T5). QA: 99 of the 138 Binance timed cells have exactly today's model defaults and give 2.2% and 3.4%; the
largest share of any cell over its epochs from 2 on is 9.6%.

- Binance timed layout, batch 1024, LR 1e-3, 138 cells: the main group on 2.1% of steps, the indicator group on 3.4%;
- reference layout, batch 256, 7 cells: 1.3% and 2.2%.

It trims spikes there; it is not the operating regime. Whether 20 is the right value is NT-102's question, and nothing
here judges it.

**Where the backlog's 1.0 came from.** NT-434 says the rule fails every default trial with share 1.0.

- **The source.** That came from NT-423's CPU smoke: 8 rows, all of trials 0 and 1 (LR 1e-4, batch 64, slice
  2025-10-20, seeds 0 and 1), all with share 1.0 (T1c; the rows and specs are copied to `data/nt423_smoke/`).
- **It ran one epoch.** The smoke passed `--epochs 1`, so its specs set `run: {calibrate: false, epochs: 1}`. With
  `rules.clip_skip_epochs` unset, the screen then clamps the skip to 0 (`ScreenSpec.effective_clip_skip_epochs`,
  NT-092), and the rule judges epoch 1: the first 6 updates of training.
- **Reproduced.** Over those steps, every uncalibrated LR 1e-4 trial would record 1.0 here, and a group is clipped on
  every one of the 32 steps (T1c). So in that smoke the clip really did act on every judged step.
- **With two epochs, as `example_6h` sets,** the rule fails 7 of 16 trials uncalibrated on the CPU, all of them at
  LR 1e-4, and 3 of the 16 rows record 1.0 (T1).

## Recommendation: an item for the lead to file

**"The screen's clip rule judges the clip that runs."**

- **Class:** P2, bug, `implementer-maths` (a gradient statistic, D-077); QA by `qa-deep`.
- **Files:** `src/neural_trade/experiments/screen.py` (`_GradNormSampler`, `_health_from_history`, the row's health
  fields), `configs/screens/example_6h.yaml`, RUNBOOK "Screen mode", `tests/`.

Acceptance:

1. **The share comes from the model's own counters.** The row gets `clipped_share_main` and
   `clipped_share_indicator` from `grad_clip_steps_*` in the epoch logs. Those counters count every step, whatever
   `TRAIN_METRICS_EVERY` is. Each share covers the epochs the rule judges, divided by those epochs' steps, and
   `max_clipped_share` judges the larger of the two.
2. **No silent redefinition.** The joint norm stays in the row as telemetry, under a name that says what it is (for
   example `combined_norm_over_clip_share`). Rows written before the change keep their meaning.
3. **Tests.**
   - A step whose joint norm is at or above the clip, while neither group's norm is above it, counts as not clipped.
   - A step on which one group is above the clip counts as clipped.
4. **`example_6h` trains calibrated.** It sets `run.calibrate: true`, or its spec states why not. Its 16 trials are
   re-run on the CPU under the new rule. Calibrated, none of the 10 trials run here fails either rule (T0), so the
   re-run is expected to pass at both learning rates. One calibrated row sits at the limit: trial 6 records 0.50,
   which passes because the rule fails only above 0.5 (T1).
   - The cost: with calibration on, `build_s` rose by 2.6-10.4 s on the four trials whose two runs went side by side
     (0, 4, 8 and 12), and by 23.9-63.1 s on six whose runs went more than an hour apart (the line under T4, from the
     rows' `timings`). That is an indication, not a timing: the CPU was shared.
5. **The rule does not judge the transient alone.**
   - **Today.** A one-epoch screen judges its first epoch, because the unset skip is clamped to 0 (NT-092). At LR 1e-4
     a group is clipped on 32 of 32 of those steps uncalibrated and on 24 of 32 calibrated, so judged per group a
     one-epoch screen would fail 8 of 8 and 6 of 8 of these trials (T1c).
   - **The item picks one fix:**
     - a skip counted in updates (for example the first 10), so the batch size does not change what is judged;
     - or a row whose judged steps all lie in epoch 1 keeps its share but is marked as judged in the transient, and
       does not fail on this rule alone.
   - **`example_6h` judges more steps,** for example over 3 epochs. At batch 256 a share over 2 steps can only be 0,
     0.5 or 1.

The item changes no default and no `Config` key, so `STORED_CONFIG_FILL` is not involved.

## What NT-102 gets from this

NT-102 is to re-choose `GRAD_CLIP_NORM` and the `max_clipped_share` rule.

- **Its premise is stale.**
  - **The premise:** "the mean gradient norm (about 20) sat at the clip". Two measurements on the network of
    2026-09-30 support it (`docs/research/2026-09-30-math-report/A_losses.md`):
    - the level-1 screen's joint norm on uncalibrated trials: the median of the trials' mean norm is 17.9-21.1 in the
      blocks that keep the default loss weights, and 22.0 over all 960 trials ("The 960-trial level-1 screen");
    - a probe with the calibrated weights, where soft ECE carried a norm of 10.15-17.35 out of a total of 10.19-20.87
      (section 7).
  - **Since then:** soft ECE is off (D-057), and the network changed (D-047, D-073). This study shows what the joint
    norm and the uncalibrated weights add (Evidence 1 and 2).
  - **Today, calibrated, real training:** the joint norm's epoch mean over logged steps has a median of 7.3 on the
    Binance timed layout and 4.3 on the reference layout. The p90s are 16.9 and 15.2 (T5).
- **The clip fires rarely, mostly on spikes.**
  - It acts on 2.1% of steps in the main group and 3.4% in the indicator group.
  - 42% and 55% of cell-epochs have at least one clipped step.
  - The epoch maxima have medians of 16.6 and 23.9 and p90s of 49.4 and 150.2 (T5, Binance timed, today's network).
- **The earlier pass rates do not judge the clip.** NT-102 cites "44% of screen trials failed only the clipped-share
  rule". That is the level-1 screen: 423 of 960 trials, judged by the joint norm, uncalibrated (A_losses.md, "The
  960-trial level-1 screen"). Here both of those choices add failures (Evidence 1 and 2). NT-102's screen should
  judge per group and train calibrated, or its pass rates will measure the same thing again.
- **It needs per-step norms on a real layout.**
  - What stored runs keep, per epoch: each group's maximum and its count of steps over 20, plus the joint norm's
    mean over the logged steps. That gives the shares above, but not a distribution.
  - What would give one: `measure_grad_norms.py` records each group's norm per step, on the screen. A real layout
    needs the same record.
- **Not measured:** any effect of the clip value on quality.

## Evidence

### 1. The joint norm against each group's own norm (T0, T1)

- **The code.**
  - The sampler counts `value >= self.clip_norm` on the joint pre-clip norm (`screen.py:717`).
  - The model computes that norm once over all gradients (`custom_model.py:1094`).
  - The model clips each group with its own norm (`custom_model.py:1153` and `:1159`), and counts `pre_norm > clip`
    per group (`:1144`).
  - The row fails when the share is above 0.5 (`screen.py:1457`).
- **Uncalibrated, LR 1e-4 (8 CPU trials, 32 judged steps).** The joint norm was at or above 20 on 24 steps and a group
  was clipped on 17. Seven rows fail today's rule; four would fail on the per-group shares.
  - Three of the failing rows, all at batch 64, fail only because of the joint norm. Trial 0 had the joint norm over
    20 on 5 of 6 steps but clipped a group on 1 of 6; trials 1 and 2 clipped 3 of 6 and 2 of 6.
  - The other four fail on the per-group shares as well (trials 3, 4, 5 and 7).
- **Uncalibrated, LR 1e-3 (8 CPU trials).** No row fails either way. The joint norm was at or above 20 on 2 of
  32 judged steps.
- **On the GPU** (trials 0, 4 and 8): the same pattern. Trial 0's joint norm was over 20 on 6 of 6 judged steps,
  while each group was clipped on 1 of 6.

### 2. Calibration, and which term carries the norm (T1, T3, T4)

- **The weights.** Eight calibrations ran, one per trial 0-7; trials 8 and 12 got the same weights as 0 and 4 (same
  slice and seed).
  - From T4: the NLL weight 0.302-0.366, CRPS 0.863-0.899, the h1 point weight 1.116-1.435 and the direction weight
    1.023-1.492.
  - From the logs (`console/cpu_console_cal_true.log` and `console/cpu_console_calrest_*.log`, `λ_short` and
    `λ_long`): the h0 and h2 point weights 1.24-1.64 and 0.79-1.33.
  - `lambda_vol` is lifted to its 0.1 floor.
  - So "calibrated" changes several weights at once; the NLL-only run isolates one of them.
- **The decomposition** (fixed batch, `training=False`; see Method).
  - **At initialisation, uncalibrated:** the main group's norm is 102.6-114.6, and the NLL term's gradient alone is
    84-94% of it.
  - **Calibrated:** 39.4-50.7, with NLL at 60-71%.
  - **At the end of training:** NLL's share falls to 45-75% uncalibrated and 17-35% calibrated (T3).
- **The training steps** (T1, the 8 LR 1e-4 trials).
  - **The first step's** main-group norm is 18.1-30.1 calibrated, against 29.6-59.5 uncalibrated.
  - **At the judged steps** the trials' median main-group norm is 13.0-16.9 calibrated, against 18.3-33.5
    uncalibrated.
- **The rule.** Calibrated, no LR 1e-4 row fails (T0).
  - The row shares are 0.17, 0.17, 0.17 and 0.00 at batch 64, and 0.00, 0.00, 0.50 and 0.00 at batch 256 (T1).
  - Trial 6 sits at the limit: the joint norm reached 20 on 1 of its 2 judged steps, and the indicator group was
    clipped on that step.
- **The NLL weight alone.** Trials 0 and 4 ran with `LAMBDA_VAR: 0.31` and no calibration, so every other weight
  stays at its uncalibrated value (T4).
  - **At initialisation** the main group's norm on the fixed batch is 49.4 and 39.9, with NLL at 60% and 71%.
    Calibrated, it is 50.7 and 39.4, with NLL at 60% and 71% (T3).
  - **The first training step's** main-group norm is 22.4 and 23.8, below the calibrated 28.7 and 28.8 (T1).
    What makes the calibrated step larger is not shown (QA): calibration raises the point and direction weights (T4),
    but it also draws two or three batches from the shuffled training set first, so a calibrated trial trains on
    another batch order and another dropout stream than its uncalibrated twin.
  - **At the judged steps** the median main-group norm is 11.8 and 14.3, against 13.1 and 14.6 calibrated and 18.4
    and 33.5 uncalibrated (T1).
  - **So,** on trials 0 and 4, setting only the NLL weight to its calibrated value brings the judged steps' norms to
    the calibrated level. This is the clean comparison: the two arms differ in that weight alone. The comparisons with
    calibrated trials also carry the batch-order difference above.
  - **At the real first step** (QA, from the two arms' norms, whose only difference is the NLL weight): NLL's gradient
    is at least 76% (trial 0) and 87% (trial 4) of the main group's norm. The 84-94% above is on a fixed batch with
    `training=False`.

### 3. The transient (T1b)

Medians over the 4 uncalibrated CPU trials of each cell (2 slices x 2 seeds), main group:

- **LR 1e-4, batch 64:** 42.8 at the first step, 26.1-42.9 over epoch 1, and 16.9-21.4 over the judged epoch 2.
- **LR 1e-3, batch 64:** 42.8, then 10.9-19.8, then 9.3-14.2.
- **LR 1e-4, batch 256:** 36.4 and 33.3, then 25.8 and 25.3 on the two judged steps.

At LR 1e-4 the norm sits near the clip when it is judged, at either batch size. At LR 1e-3 it has fallen to about half
the clip. Calibrated, at LR 1e-4 and batch 64 (4 trials), the median is 26.5 at the first step and 12.9-15.4 at the
judged steps.

**In epoch 1 the clip does act** (T1c, which counts what a one-epoch screen would judge):

- at LR 1e-4 a group is clipped on 32 of 32 steps uncalibrated, and on 24 of 32 calibrated;
- at LR 1e-3, on 14 of 32 uncalibrated, and on 2 of 8 calibrated (trials 8 and 12).

So at LR 1e-4 most of the first updates are clipped, calibrated or not. A rule that judges them measures the
transient, not stability (Recommendation 5).

### 4. Slices and seeds (T1)

- **LR 1e-4, uncalibrated.** Every slice and seed fails the joint rule, except trial 6 (batch 256, slice 2025-10-28,
  seed 0). Trial 6 sits at exactly 0.50, and the rule fails only above 0.5.
- **Variation across slices and seeds.**
  - Judged per group, 1 of the 4 batch-64 trials fails (trial 3: main clipped on 4 of 6 steps), and 3 of the 4
    batch-256 trials.
  - The rows of the four batch-64 trials read 0.83, 0.67, 0.67 and 0.67 here (CPU). NT-423's GPU rows for the same
    four trials read 1.0, 0.67, 0.67 and 0.67 (`runs/impl_logs/nt-423/measure_gpu.json`, cac42543).
- **LR 1e-3, uncalibrated.** All 8 pass. The highest row share is 0.50, on trial 12, where the indicator group was
  clipped on 1 of 2 steps.
- **LR 1e-4, calibrated.** All 8 pass, on both slices and both seeds. The highest row share is again trial 6's 0.50.
- **The indicator group's spikes.** The indicator group sometimes spikes on single steps:
  - in training: 387.5 on a step of calibrated trial 0, 276.6 of calibrated trial 2 and 200.7 of uncalibrated
    trial 2 (`data/*.jsonl`; `step_norms` in `summary.json`);
  - in real runs: epoch maxima up to 1,890 on today's network and 11,952 on the earlier one (T5).

### 5. Stored real trainings (T5)

- **What was read.** 368 run directories: notebook 01's newest run and every scenario cell, read-only. 290 have the
  per-group counters. Three cells inject a defect on purpose (NT-356's and NT-421's positive controls) and are left
  out; one of them alone had an epoch maximum of 11,309.
- **Today's network, the Binance timed layout** (batch 1024, LR 1e-3, 138 cells, 1,126 cell-epochs):
  - the main group is clipped on 2.1% of steps and the indicator group on 3.4%;
  - the p90 of the per-epoch share is 4.7% and 9.3%;
  - epoch 1's share is 1.8%, against 2.2% later.
- **Without the full hygiene bundle** (the earlier default and partial-bundle arms; Binance timed, 89 cells): 6.2%
  and 8.4%.
- **Notebook 01's newest run:**
  - the main group was clipped on [0, 1, 0, 0, 0, 0, 0, 1, 2] of its 119 steps per epoch, and the indicator group
    on [1, 0, 0, 0, 0, 0, 1, 2, 4];
  - its last epoch's maxima were 688.0 and 1,222.5.

## Method

- **The trials.** `measure_grad_norms.py` runs `example_6h`'s trials on the screen's own fresh light path:
  `screen.run_trial` with `run.reuse_graph: false`, `NT_PREFLIGHT_CENSUS=skip`. It uses the same data, model,
  preflight, calibration switch and `fit` as `neural-trade screen`. It adds three things at run time, in the script
  only (no `src` change):
  1. a subclass of the screen's sampler records each step's joint norm (the value `clipped_share` reads), its loss and
     both learning rates;
  2. a wrapper around `_guard_and_clip` records each group's raw pre-clip norm: the norm the clip compares with 20;
  3. at the start and the end of training, the loss is split into the gradient probe's terms on one fixed batch, and
     each term's gradient norm per group is taken.
- **The checks.**
  - On every step, the joint norm equals √(main² + indicator²) within 1.0e-6 relative (T0, last column).
  - Twenty trials record the model's own per-epoch counters. In each of them the counts over 20 equal the per-step
    records in every epoch, for both groups (T1, the line under it).
- **The decomposition's limits.**
  - **The batch.** It uses the first `BATCH_SIZE` training windows in time order, with `training=False`.
  - **Absolute values.** Its main-group norm at the start is 1.37-2.42 times the first training step's, at the same
    initial weights (T3, last column). Contiguous, overlapping windows and no dropout are the likely reasons; this was
    not tested.
  - **Devices.** Its per-term norms also differ between the GPU and the CPU (NLL at initialisation 107.9 against
    96.4), while the totals agree (114.5 against 114.6).
  - **So** it is read only for which term carries the norm. The NLL-only run tests that reading on the real
    training steps.
- **What ran, where and when.**
  - **GPU**, in the slow regime (the PCIe link read gen 1 x8 under load, NT-415): trials 0, 4 and 8, uncalibrated,
    01:43:47-01:51:37 (7.8 minutes). Trial 12 started and was stopped at 01:51:37, to keep within the 25-minute
    budget. It wrote no row.
  - **CPU:**
    - trials 0, 4, 8 and 12, calibrated and uncalibrated, two processes, 01:51:48-02:15:39;
    - the other 12 trials, uncalibrated, two processes, 02:19:35-02:40:51;
    - the NLL-only trials 0 and 4, one process, 02:59:38-03:23:25;
    - the six other LR 1e-4 trials, calibrated, two processes, 03:52:41-04:31:05.
  - Every CPU start waited for the machine gate's GO. The logs are in `console/`.
- **The devices compared.**
  - CPU and GPU agree on the main group's norm at the first step to within 0.2%: 47.42 against 47.45, and 59.51
    against 59.57 (`first_step` in `summary.json`; T1 rounds them).
  - They differ on the indicator group from the first step (26.5 against 37.2 at batch 256) and drift apart over
    later steps. So every comparison here is within one device.

## Deviations from the brief

- **The device.** The per-step measurement was meant for the GPU. It covers 3 of 16 trials there. The rest ran on the
  CPU after the card went to the other session at 01:57.
- **Two CPU runs beyond the first calibrated pair** (trials 0, 4, 8 and 12):
  - the NLL weight alone, on trials 0 and 4;
  - calibration on the six other LR 1e-4 trials (1, 2, 3, 5, 6 and 7), so that the calibrated side covers every trial
    that fails uncalibrated.
- **Not re-run calibrated:** the six other LR 1e-3 trials (9, 10, 11, 13, 14 and 15). They pass uncalibrated already,
  and the machine was loaded: the gate held the NLL-only run back for 541 s and then 273 s
  (`console/cpu_console_nll.log`).

## Not checked

- **The fast GPU regime.** Every GPU number is from the slow regime, but no conclusion rests on a timing.
- **The reused-graph path** (`run.reuse_graph: true`): every trial here ran fresh.
- **Per-step norms on the real layouts.** Only the epoch counters and maxima are stored.
- **Quality.** Whether clipping at 20, or not clipping, changes quality is NT-102's question.
- **The indicator group's spikes.** Why its norm spikes on single steps was not examined.
- **The decomposition's batch effect.** Contiguous against shuffled windows, and `training=False` against `True`.
- **Calibration on six LR 1e-3 trials** (9, 10, 11, 13, 14 and 15); see "Deviations".
- **A repeat of any trial.** Each trial ran once per device and setting, so its run-to-run spread is not measured.
  QA repeated one failing trial (1) on the CPU: bit-identical. NT-423's four GPU arms give the same row shares, with
  joint means up to 3% apart.

## Tables (copied from `tables.md`, which `report_tables.py` writes)

### T0. The rule as the screen applies it against the clip that training applies (judged steps = epoch 2)

A row fails when its share is above 0.5. "Combined" is the screen's rule (the norm of both groups at or above 20); "per group" judges each group's own share of steps above 20 (the steps `tf.clip_by_global_norm` rescales); "either group" the share of steps on which at least one group was rescaled.

| device | calibrate | overrides | trials | LR values | batch values | rows that failed the clip rule | would fail: combined / per group / either group | judged steps | combined >= 20 | a group > 20 | max relative gap, combined vs sqrt(main^2 + indicator^2) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPU | False | {'LAMBDA_VAR': 0.31} | 2 | 0.0001 | 64, 256 | 0 | 0 / 0 / 0 | 8 | 1 | 0 | 1.8e-07 |
| CPU | False | - | 8 | 0.0001 | 64, 256 | 7 | 7 / 4 / 4 | 32 | 24 | 17 | 5.5e-07 |
| CPU | False | - | 8 | 0.001 | 64, 256 | 0 | 0 / 0 / 0 | 32 | 2 | 2 | 5.5e-07 |
| CPU | True | - | 8 | 0.0001 | 64, 256 | 0 | 0 / 0 / 0 | 32 | 4 | 3 | 1.0e-06 |
| CPU | True | - | 2 | 0.001 | 64, 256 | 0 | 0 / 0 / 0 | 8 | 0 | 0 | 5.2e-07 |
| GPU | False | - | 2 | 0.0001 | 64, 256 | 2 | 2 / 1 / 1 | 8 | 8 | 4 | 3.9e-07 |
| GPU | False | - | 1 | 0.001 | 64 | 0 | 0 / 0 / 0 | 6 | 1 | 0 | 4.9e-07 |

### T1. Per trial: the screen's share against the per-group shares (judged steps = epoch 2)

| source | trial | LR | batch | slice | seed | calibrate | row `clipped_share` | combined >= 20 | main > 20 | indicator > 20 | median norm combined / main / indicator | first step combined / main / indicator | row passed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpu_cal_false | 0 | 0.0001 | 64 | 2025-10-20 | 0 | False | 1.00 | 6/6 | 1/6 | 1/6 | 23.4 / 18.7 / 12.7 | 48.3 / 47.5 / 8.9 | False |
| gpu_cal_false | 4 | 0.0001 | 256 | 2025-10-20 | 0 | False | 1.00 | 2/2 | 2/2 | 0/2 | 32.1 / 29.9 / 11.7 | 70.3 / 59.6 / 37.2 | False |
| gpu_cal_false | 8 | 0.001 | 64 | 2025-10-20 | 0 | False | 0.17 | 1/6 | 0/6 | 0/6 | 10.1 / 9.3 / 2.6 | 48.3 / 47.5 / 8.9 | True |
| cpu_cal_false | 0 | 0.0001 | 64 | 2025-10-20 | 0 | False | 0.83 | 5/6 | 1/6 | 0/6 | 21.6 / 18.4 / 10.6 | 48.2 / 47.4 / 8.7 | False |
| cpu_cal_false_rest_a | 1 | 0.0001 | 64 | 2025-10-20 | 1 | False | 0.67 | 4/6 | 3/6 | 0/6 | 22.5 / 20.6 / 6.5 | 58.5 / 49.2 / 31.6 | False |
| cpu_cal_false_rest_a | 2 | 0.0001 | 64 | 2025-10-28 | 0 | False | 0.67 | 4/6 | 2/6 | 0/6 | 21.1 / 18.3 / 5.3 | 36.1 / 35.4 / 7.1 | False |
| cpu_cal_false_rest_a | 3 | 0.0001 | 64 | 2025-10-28 | 1 | False | 0.67 | 4/6 | 4/6 | 0/6 | 22.1 / 21.1 / 3.7 | 39.1 / 38.2 / 8.6 | False |
| cpu_cal_false | 4 | 0.0001 | 256 | 2025-10-20 | 0 | False | 1.00 | 2/2 | 2/2 | 1/2 | 45.6 / 33.5 / 29.0 | 65.1 / 59.5 / 26.5 | False |
| cpu_cal_false_rest_a | 5 | 0.0001 | 256 | 2025-10-20 | 1 | False | 1.00 | 2/2 | 2/2 | 0/2 | 26.1 / 25.8 / 3.7 | 40.2 / 37.3 / 14.9 | False |
| cpu_cal_false_rest_a | 6 | 0.0001 | 256 | 2025-10-28 | 0 | False | 0.50 | 1/2 | 1/2 | 1/2 | 64.0 / 19.9 / 55.3 | 30.0 / 29.6 / 4.7 | True |
| cpu_cal_false_rest_a | 7 | 0.0001 | 256 | 2025-10-28 | 1 | False | 1.00 | 2/2 | 2/2 | 1/2 | 45.7 / 26.7 / 31.8 | 36.1 / 35.6 / 6.4 | False |
| cpu_cal_false | 8 | 0.001 | 64 | 2025-10-20 | 0 | False | 0.00 | 0/6 | 0/6 | 0/6 | 10.2 / 9.3 / 2.7 | 48.2 / 47.4 / 8.7 | True |
| cpu_cal_false_rest_b | 9 | 0.001 | 64 | 2025-10-20 | 1 | False | 0.17 | 1/6 | 0/6 | 1/6 | 12.2 / 12.0 / 1.2 | 58.5 / 49.2 / 31.6 | True |
| cpu_cal_false_rest_b | 10 | 0.001 | 64 | 2025-10-28 | 0 | False | 0.00 | 0/6 | 0/6 | 0/6 | 8.9 / 8.5 / 2.5 | 36.1 / 35.4 / 7.1 | True |
| cpu_cal_false_rest_b | 11 | 0.001 | 64 | 2025-10-28 | 1 | False | 0.00 | 0/6 | 0/6 | 0/6 | 12.2 / 12.1 / 1.4 | 39.1 / 38.2 / 8.6 | True |
| cpu_cal_false | 12 | 0.001 | 256 | 2025-10-20 | 0 | False | 0.50 | 1/2 | 0/2 | 1/2 | 26.3 / 12.0 / 22.9 | 65.1 / 59.5 / 26.5 | True |
| cpu_cal_false_rest_b | 13 | 0.001 | 256 | 2025-10-20 | 1 | False | 0.00 | 0/2 | 0/2 | 0/2 | 12.3 / 10.7 / 5.4 | 40.2 / 37.3 / 14.9 | True |
| cpu_cal_false_rest_b | 14 | 0.001 | 256 | 2025-10-28 | 0 | False | 0.00 | 0/2 | 0/2 | 0/2 | 7.7 / 7.3 / 2.2 | 30.0 / 29.6 / 4.7 | True |
| cpu_cal_false_rest_b | 15 | 0.001 | 256 | 2025-10-28 | 1 | False | 0.00 | 0/2 | 0/2 | 0/2 | 12.0 / 11.1 / 4.4 | 36.1 / 35.6 / 6.4 | True |
| cpu_cal_false_lambda_var031 | 0 | 0.0001 | 64 | 2025-10-20 | 0 | False | 0.17 | 1/6 | 0/6 | 0/6 | 13.7 / 11.8 / 6.4 | 23.0 / 22.4 / 5.0 | True |
| cpu_cal_false_lambda_var031 | 4 | 0.0001 | 256 | 2025-10-20 | 0 | False | 0.00 | 0/2 | 0/2 | 0/2 | 16.3 / 14.3 / 7.6 | 25.9 / 23.8 / 10.3 | True |
| cpu_cal_true | 0 | 0.0001 | 64 | 2025-10-20 | 0 | True | 0.17 | 1/6 | 0/6 | 1/6 | 15.3 / 13.1 / 7.1 | 30.1 / 28.7 / 9.2 | True |
| cpu_cal_true_rest_a | 1 | 0.0001 | 64 | 2025-10-20 | 1 | True | 0.17 | 1/6 | 0/6 | 0/6 | 15.2 / 14.6 / 4.7 | 30.3 / 30.1 / 3.8 | True |
| cpu_cal_true_rest_a | 2 | 0.0001 | 64 | 2025-10-28 | 0 | True | 0.17 | 1/6 | 1/6 | 1/6 | 13.8 / 13.0 / 4.0 | 24.8 / 24.4 / 4.8 | True |
| cpu_cal_true_rest_a | 3 | 0.0001 | 64 | 2025-10-28 | 1 | True | 0.00 | 0/6 | 0/6 | 0/6 | 15.2 / 15.1 / 2.3 | 23.4 / 23.3 / 2.3 | True |
| cpu_cal_true | 4 | 0.0001 | 256 | 2025-10-20 | 0 | True | 0.00 | 0/2 | 0/2 | 0/2 | 16.9 / 14.6 / 8.4 | 30.7 / 28.8 / 10.5 | True |
| cpu_cal_true_rest_b | 5 | 0.0001 | 256 | 2025-10-20 | 1 | True | 0.00 | 0/2 | 0/2 | 0/2 | 17.1 / 16.9 / 2.7 | 45.6 / 24.6 / 38.5 | True |
| cpu_cal_true_rest_b | 6 | 0.0001 | 256 | 2025-10-28 | 0 | True | 0.50 | 1/2 | 0/2 | 1/2 | 20.6 / 13.6 / 15.0 | 18.5 / 18.1 / 3.8 | True |
| cpu_cal_true_rest_b | 7 | 0.0001 | 256 | 2025-10-28 | 1 | True | 0.00 | 0/2 | 0/2 | 0/2 | 16.0 / 15.8 / 2.6 | 22.4 / 21.9 / 4.4 | True |
| cpu_cal_true | 8 | 0.001 | 64 | 2025-10-20 | 0 | True | 0.00 | 0/6 | 0/6 | 0/6 | 7.5 / 7.3 / 1.7 | 30.1 / 28.7 / 9.2 | True |
| cpu_cal_true | 12 | 0.001 | 256 | 2025-10-20 | 0 | True | 0.00 | 0/2 | 0/2 | 0/2 | 7.5 / 7.1 / 2.3 | 30.7 / 28.8 / 10.5 | True |

Cross-check: 20 trials carry the model's own per-epoch counters (`grad_clip_steps_*`, norm > clip on every step); in 20 of them the counts equal this script's per-step counts for both groups in every epoch.

### T1c. A one-epoch screen, as NT-423's smoke ran (`--epochs 1`): with `rules.clip_skip_epochs` unset the screen clamps the skip to 0, so the rule judges epoch 1

| device | calibrate | overrides | LR | trials | judged steps (epoch 1) | combined >= 20 | a group > 20 | rows whose share would be 1.0 | would fail: combined / per group |
|---|---|---|---|---|---|---|---|---|---|
| CPU | False | {'LAMBDA_VAR': 0.31} | 0.0001 | 2 | 8 | 6 | 5 | 1 | 2 / 1 |
| CPU | False | - | 0.0001 | 8 | 32 | 32 | 32 | 8 | 8 / 8 |
| CPU | False | - | 0.001 | 8 | 32 | 16 | 14 | 0 | 1 / 0 |
| CPU | True | - | 0.0001 | 8 | 32 | 25 | 24 | 4 | 7 / 6 |
| CPU | True | - | 0.001 | 2 | 8 | 2 | 2 | 0 | 0 / 0 |
| GPU | False | - | 0.0001 | 2 | 8 | 8 | 8 | 2 | 2 / 2 |
| GPU | False | - | 0.001 | 1 | 6 | 3 | 3 | 0 | 0 / 0 |

NT-423's CPU smoke (`data/nt423_smoke/`, copied from its scratch store; its specs' `run`: {"calibrate": false, "epochs": 1}): 8 rows over 4 arms, trials [0, 1]; `clipped_share` [1.0]; rows passed 0.

### T1b. By training step: the median over trials of the pre-clip norm at each update (combined / main / indicator; epoch 1 = steps the rule skips)

| device | calibrate | overrides | LR | batch | trials | step 1 | step 2 | step 3 | step 4 | step 5 | step 6 | step 7 | step 8 | step 9 | step 10 | step 11 | step 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CPU | False | {'LAMBDA_VAR': 0.31} | 0.0001 | 256 | 1 | e1 25.9 / 23.8 / 10.3 | e1 35.8 / 34.5 / 9.7 | 15.3 / 12.5 / 8.7 | 17.3 / 16.0 / 6.4 |  |  |  |  |  |  |  |  |
| CPU | False | {'LAMBDA_VAR': 0.31} | 0.0001 | 64 | 1 | e1 23.0 / 22.4 / 5.0 | e1 29.5 / 24.9 / 15.9 | e1 19.7 / 18.5 / 6.6 | e1 18.2 / 16.5 / 7.6 | e1 62.7 / 16.8 / 60.4 | e1 21.9 / 19.8 / 9.3 | 22.8 / 13.2 / 18.7 | 13.4 / 11.7 / 6.5 | 12.9 / 12.0 / 4.8 | 12.3 / 10.6 / 6.3 | 14.0 / 11.7 / 7.8 | 14.0 / 13.7 / 3.0 |
| CPU | False | - | 0.0001 | 256 | 4 | e1 38.1 / 36.4 / 10.7 | e1 34.4 / 33.3 / 9.4 | 47.2 / 25.8 / 34.7 | 25.7 / 25.3 / 4.8 |  |  |  |  |  |  |  |  |
| CPU | False | - | 0.0001 | 64 | 4 | e1 43.7 / 42.8 / 8.7 | e1 44.5 / 42.9 / 16.6 | e1 41.4 / 41.2 / 4.8 | e1 32.0 / 28.3 / 11.2 | e1 29.3 / 26.1 / 12.3 | e1 37.7 / 32.0 / 19.6 | 23.7 / 20.8 / 9.8 | 22.6 / 21.4 / 6.9 | 20.6 / 19.8 / 6.3 | 21.0 / 16.9 / 13.9 | 18.7 / 18.0 / 5.0 | 22.0 / 21.0 / 4.4 |
| CPU | False | - | 0.001 | 256 | 4 | e1 38.1 / 36.4 / 10.7 | e1 16.5 / 15.4 / 3.9 | 10.2 / 10.0 / 2.4 | 14.1 / 11.7 / 7.7 |  |  |  |  |  |  |  |  |
| CPU | False | - | 0.001 | 64 | 4 | e1 43.7 / 42.8 / 8.7 | e1 21.7 / 19.8 / 6.9 | e1 19.5 / 17.6 / 3.6 | e1 19.1 / 13.9 / 7.2 | e1 11.2 / 10.9 / 2.2 | e1 16.6 / 13.7 / 7.9 | 10.1 / 9.5 / 2.1 | 10.1 / 10.0 / 1.4 | 10.2 / 10.0 / 2.7 | 10.2 / 9.3 / 2.6 | 12.2 / 11.4 / 2.2 | 14.2 / 14.2 / 1.4 |
| CPU | True | - | 0.0001 | 256 | 4 | e1 26.5 / 23.3 / 7.4 | e1 39.6 / 24.3 / 29.9 | 15.8 / 14.8 / 4.8 | 18.0 / 16.0 / 6.5 |  |  |  |  |  |  |  |  |
| CPU | True | - | 0.0001 | 64 | 4 | e1 27.5 / 26.5 / 4.3 | e1 26.1 / 24.4 / 3.7 | e1 24.7 / 23.9 / 6.0 | e1 21.7 / 19.6 / 11.8 | e1 18.9 / 18.4 / 4.4 | e1 37.9 / 22.4 / 31.3 | 16.4 / 15.4 / 5.3 | 14.9 / 14.1 / 4.4 | 15.0 / 14.0 / 2.7 | 13.7 / 13.2 / 6.4 | 13.5 / 12.9 / 4.2 | 15.8 / 14.8 / 3.7 |
| CPU | True | - | 0.001 | 256 | 1 | e1 30.7 / 28.8 / 10.5 | e1 18.5 / 17.7 / 5.2 | 7.2 / 6.9 / 2.1 | 7.8 / 7.4 / 2.6 |  |  |  |  |  |  |  |  |
| CPU | True | - | 0.001 | 64 | 1 | e1 30.1 / 28.7 / 9.2 | e1 15.7 / 12.6 / 9.5 | e1 10.8 / 10.7 / 1.8 | e1 9.0 / 8.9 / 1.7 | e1 7.1 / 6.8 / 2.0 | e1 10.0 / 9.8 / 2.0 | 6.9 / 6.8 / 1.0 | 6.5 / 6.2 / 2.0 | 6.4 / 6.2 / 1.7 | 8.1 / 8.0 / 1.3 | 8.1 / 7.9 / 1.8 | 9.6 / 9.4 / 2.0 |
| GPU | False | - | 0.0001 | 256 | 1 | e1 70.3 / 59.6 / 37.2 | e1 94.5 / 87.0 / 37.0 | 27.7 / 26.1 / 9.2 | 36.5 / 33.6 / 14.3 |  |  |  |  |  |  |  |  |
| GPU | False | - | 0.0001 | 64 | 1 | e1 48.3 / 47.5 / 8.9 | e1 55.7 / 52.6 / 18.3 | e1 40.7 / 38.3 / 14.0 | e1 35.7 / 33.3 / 13.1 | e1 26.8 / 26.3 / 5.3 | e1 41.8 / 33.7 / 24.8 | 23.6 / 19.8 / 12.9 | 27.7 / 18.1 / 21.0 | 20.1 / 18.7 / 7.5 | 20.2 / 15.8 / 12.5 | 25.6 / 18.8 / 17.4 | 23.1 / 20.1 / 11.3 |
| GPU | False | - | 0.001 | 64 | 1 | e1 48.3 / 47.5 / 8.9 | e1 33.4 / 32.6 / 7.1 | e1 19.6 / 18.3 / 6.9 | e1 65.1 / 12.4 / 63.9 | e1 11.5 / 10.9 / 3.6 | e1 13.3 / 12.8 / 3.7 | 9.9 / 9.7 / 2.1 | 9.4 / 9.0 / 3.0 | 8.9 / 8.6 / 2.2 | 20.1 / 8.7 / 18.1 | 10.3 / 9.9 / 2.9 | 17.6 / 17.5 / 1.8 |

### T2. Pooled over trials: the mean share of judged steps over the clip, by grouping (combined: at or above 20; main, indicator: above 20)

| grouping | key | trials | row `clipped_share` mean | combined | main | indicator | median of the trials' median norm: combined / main / indicator | rows passed |
|---|---|---|---|---|---|---|---|---|
| file/calibrate/overrides | cpu_cal_false, calibrate False | 4 | 0.58 | 0.58 | 0.29 | 0.25 | 23.9 / 15.2 / 16.7 | 2 |
| file/calibrate/overrides | cpu_cal_false_lambda_var031, calibrate False | 2 | 0.08 | 0.08 | 0.00 | 0.00 | 15.0 / 13.1 / 7.0 | 2 |
| file/calibrate/overrides | cpu_cal_false_rest_a, calibrate False | 6 | 0.75 | 0.75 | 0.67 | 0.17 | 24.3 / 20.8 / 5.9 | 1 |
| file/calibrate/overrides | cpu_cal_false_rest_b, calibrate False | 6 | 0.03 | 0.03 | 0.00 | 0.03 | 12.1 / 10.9 / 2.4 | 6 |
| file/calibrate/overrides | cpu_cal_true, calibrate True | 4 | 0.04 | 0.04 | 0.00 | 0.04 | 11.4 / 10.2 / 4.7 | 4 |
| file/calibrate/overrides | cpu_cal_true_rest_a, calibrate True | 3 | 0.11 | 0.11 | 0.06 | 0.06 | 15.2 / 14.6 / 4.0 | 3 |
| file/calibrate/overrides | cpu_cal_true_rest_b, calibrate True | 3 | 0.17 | 0.17 | 0.00 | 0.17 | 17.1 / 15.8 / 2.7 | 3 |
| file/calibrate/overrides | gpu_cal_false, calibrate False | 3 | 0.72 | 0.72 | 0.39 | 0.06 | 23.4 / 18.7 / 11.7 | 1 |
| file/lr/batch | cpu_cal_false, 0.0001, 256 | 1 | 1.00 | 1.00 | 1.00 | 0.50 | 45.6 / 33.5 / 29.0 | 0 |
| file/lr/batch | cpu_cal_false, 0.0001, 64 | 1 | 0.83 | 0.83 | 0.17 | 0.00 | 21.6 / 18.4 / 10.6 | 0 |
| file/lr/batch | cpu_cal_false, 0.001, 256 | 1 | 0.50 | 0.50 | 0.00 | 0.50 | 26.3 / 12.0 / 22.9 | 1 |
| file/lr/batch | cpu_cal_false, 0.001, 64 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 10.2 / 9.3 / 2.7 | 1 |
| file/lr/batch | cpu_cal_false_lambda_var031, 0.0001, 256 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 16.3 / 14.3 / 7.6 | 1 |
| file/lr/batch | cpu_cal_false_lambda_var031, 0.0001, 64 | 1 | 0.17 | 0.17 | 0.00 | 0.00 | 13.7 / 11.8 / 6.4 | 1 |
| file/lr/batch | cpu_cal_false_rest_a, 0.0001, 256 | 3 | 0.83 | 0.83 | 0.83 | 0.33 | 45.7 / 25.8 / 31.8 | 1 |
| file/lr/batch | cpu_cal_false_rest_a, 0.0001, 64 | 3 | 0.67 | 0.67 | 0.50 | 0.00 | 22.1 / 20.6 / 5.3 | 0 |
| file/lr/batch | cpu_cal_false_rest_b, 0.001, 256 | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 12.0 / 10.7 / 4.4 | 3 |
| file/lr/batch | cpu_cal_false_rest_b, 0.001, 64 | 3 | 0.06 | 0.06 | 0.00 | 0.06 | 12.2 / 12.0 / 1.4 | 3 |
| file/lr/batch | cpu_cal_true, 0.0001, 256 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 16.9 / 14.6 / 8.4 | 1 |
| file/lr/batch | cpu_cal_true, 0.0001, 64 | 1 | 0.17 | 0.17 | 0.00 | 0.17 | 15.3 / 13.1 / 7.1 | 1 |
| file/lr/batch | cpu_cal_true, 0.001, 256 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 7.5 / 7.1 / 2.3 | 1 |
| file/lr/batch | cpu_cal_true, 0.001, 64 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 7.5 / 7.3 / 1.7 | 1 |
| file/lr/batch | cpu_cal_true_rest_a, 0.0001, 64 | 3 | 0.11 | 0.11 | 0.06 | 0.06 | 15.2 / 14.6 / 4.0 | 3 |
| file/lr/batch | cpu_cal_true_rest_b, 0.0001, 256 | 3 | 0.17 | 0.17 | 0.00 | 0.17 | 17.1 / 15.8 / 2.7 | 3 |
| file/lr/batch | gpu_cal_false, 0.0001, 256 | 1 | 1.00 | 1.00 | 1.00 | 0.00 | 32.1 / 29.9 / 11.7 | 0 |
| file/lr/batch | gpu_cal_false, 0.0001, 64 | 1 | 1.00 | 1.00 | 0.17 | 0.17 | 23.4 / 18.7 / 12.7 | 0 |
| file/lr/batch | gpu_cal_false, 0.001, 64 | 1 | 0.17 | 0.17 | 0.00 | 0.00 | 10.1 / 9.3 / 2.6 | 1 |
| file/slice | cpu_cal_false, 2025-10-20T00:00:00 | 4 | 0.58 | 0.58 | 0.29 | 0.25 | 23.9 / 15.2 / 16.7 | 2 |
| file/slice | cpu_cal_false_lambda_var031, 2025-10-20T00:00:00 | 2 | 0.08 | 0.08 | 0.00 | 0.00 | 15.0 / 13.1 / 7.0 | 2 |
| file/slice | cpu_cal_false_rest_a, 2025-10-20T00:00:00 | 2 | 0.83 | 0.83 | 0.75 | 0.00 | 24.3 / 23.2 / 5.1 | 0 |
| file/slice | cpu_cal_false_rest_a, 2025-10-28T00:00:00 | 4 | 0.71 | 0.71 | 0.62 | 0.25 | 33.9 / 20.5 / 18.6 | 1 |
| file/slice | cpu_cal_false_rest_b, 2025-10-20T00:00:00 | 2 | 0.08 | 0.08 | 0.00 | 0.08 | 12.2 / 11.3 / 3.3 | 2 |
| file/slice | cpu_cal_false_rest_b, 2025-10-28T00:00:00 | 4 | 0.00 | 0.00 | 0.00 | 0.00 | 10.5 / 9.8 / 2.4 | 4 |
| file/slice | cpu_cal_true, 2025-10-20T00:00:00 | 4 | 0.04 | 0.04 | 0.00 | 0.04 | 11.4 / 10.2 / 4.7 | 4 |
| file/slice | cpu_cal_true_rest_a, 2025-10-20T00:00:00 | 1 | 0.17 | 0.17 | 0.00 | 0.00 | 15.2 / 14.6 / 4.7 | 1 |
| file/slice | cpu_cal_true_rest_a, 2025-10-28T00:00:00 | 2 | 0.08 | 0.08 | 0.08 | 0.08 | 14.5 / 14.0 / 3.2 | 2 |
| file/slice | cpu_cal_true_rest_b, 2025-10-20T00:00:00 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 17.1 / 16.9 / 2.7 | 1 |
| file/slice | cpu_cal_true_rest_b, 2025-10-28T00:00:00 | 2 | 0.25 | 0.25 | 0.00 | 0.25 | 18.3 / 14.7 / 8.8 | 2 |
| file/slice | gpu_cal_false, 2025-10-20T00:00:00 | 3 | 0.72 | 0.72 | 0.39 | 0.06 | 23.4 / 18.7 / 11.7 | 1 |
| file/seed | cpu_cal_false, 0 | 4 | 0.58 | 0.58 | 0.29 | 0.25 | 23.9 / 15.2 / 16.7 | 2 |
| file/seed | cpu_cal_false_lambda_var031, 0 | 2 | 0.08 | 0.08 | 0.00 | 0.00 | 15.0 / 13.1 / 7.0 | 2 |
| file/seed | cpu_cal_false_rest_a, 0 | 2 | 0.58 | 0.58 | 0.42 | 0.25 | 42.5 / 19.1 / 30.3 | 1 |
| file/seed | cpu_cal_false_rest_a, 1 | 4 | 0.83 | 0.83 | 0.79 | 0.12 | 24.3 / 23.5 / 5.1 | 0 |
| file/seed | cpu_cal_false_rest_b, 0 | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 8.3 / 7.9 / 2.4 | 2 |
| file/seed | cpu_cal_false_rest_b, 1 | 4 | 0.04 | 0.04 | 0.00 | 0.04 | 12.2 / 11.5 / 2.9 | 4 |
| file/seed | cpu_cal_true, 0 | 4 | 0.04 | 0.04 | 0.00 | 0.04 | 11.4 / 10.2 / 4.7 | 4 |
| file/seed | cpu_cal_true_rest_a, 0 | 1 | 0.17 | 0.17 | 0.17 | 0.17 | 13.8 / 13.0 / 4.0 | 1 |
| file/seed | cpu_cal_true_rest_a, 1 | 2 | 0.08 | 0.08 | 0.00 | 0.00 | 15.2 / 14.8 / 3.5 | 2 |
| file/seed | cpu_cal_true_rest_b, 0 | 1 | 0.50 | 0.50 | 0.00 | 0.50 | 20.6 / 13.6 / 15.0 | 1 |
| file/seed | cpu_cal_true_rest_b, 1 | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 16.6 / 16.3 / 2.7 | 2 |
| file/seed | gpu_cal_false, 0 | 3 | 0.72 | 0.72 | 0.39 | 0.06 | 23.4 / 18.7 / 11.7 | 1 |

### T3. Which loss term carries the main group's gradient (fixed batch, training=False)

| source | trial | LR | batch | calibrate | when | loss | main-group norm of the total | NLL | point | CRPS | NLL norm / total norm | NLL's share of the term norms | indicator-group norm of the total | main-group norm / the first training step's (begin only; same initial weights) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpu_cal_false | 0 | 0.0001 | 64 | False | begin | 10.78 | 114.5 | 107.9 | 10.9 | 11.1 | 94% | 79% | 44.8 | 2.41 |
| gpu_cal_false | 0 | 0.0001 | 64 | False | after_epoch_1 | 7.70 | 26.4 | 19.9 | 5.6 | 5.0 | 75% | 53% | 7.3 | - |
| gpu_cal_false | 4 | 0.0001 | 256 | False | begin | 12.65 | 102.6 | 96.0 | 6.1 | 6.5 | 94% | 84% | 38.1 | 1.72 |
| gpu_cal_false | 4 | 0.0001 | 256 | False | after_epoch_1 | 9.98 | 20.4 | 13.9 | 4.4 | 4.1 | 68% | 53% | 14.8 | - |
| gpu_cal_false | 8 | 0.001 | 64 | False | begin | 10.78 | 114.5 | 107.9 | 10.9 | 11.1 | 94% | 79% | 44.8 | 2.41 |
| gpu_cal_false | 8 | 0.001 | 64 | False | after_epoch_1 | 6.44 | 14.1 | 7.2 | 4.0 | 3.6 | 51% | 36% | 6.6 | - |
| cpu_cal_false | 0 | 0.0001 | 64 | False | begin | 10.78 | 114.6 | 96.4 | 10.0 | 10.2 | 84% | 78% | 46.4 | 2.42 |
| cpu_cal_false | 0 | 0.0001 | 64 | False | after_epoch_1 | 7.71 | 26.7 | 18.5 | 5.2 | 4.6 | 69% | 53% | 8.0 | - |
| cpu_cal_false | 4 | 0.0001 | 256 | False | begin | 12.65 | 102.6 | 92.0 | 5.9 | 6.2 | 90% | 84% | 38.5 | 1.72 |
| cpu_cal_false | 4 | 0.0001 | 256 | False | after_epoch_1 | 9.98 | 20.8 | 13.4 | 4.2 | 3.9 | 64% | 53% | 17.7 | - |
| cpu_cal_false | 8 | 0.001 | 64 | False | begin | 10.78 | 114.6 | 96.4 | 10.0 | 10.2 | 84% | 78% | 46.4 | 2.42 |
| cpu_cal_false | 8 | 0.001 | 64 | False | after_epoch_1 | 6.44 | 14.4 | 6.9 | 3.7 | 3.4 | 48% | 36% | 7.2 | - |
| cpu_cal_false | 12 | 0.001 | 256 | False | begin | 12.65 | 102.6 | 92.0 | 5.9 | 6.2 | 90% | 84% | 38.5 | 1.72 |
| cpu_cal_false | 12 | 0.001 | 256 | False | after_epoch_1 | 8.66 | 9.9 | 4.5 | 2.8 | 2.4 | 45% | 35% | 2.1 | - |
| cpu_cal_false_lambda_var031 | 0 | 0.0001 | 64 | False | begin | 6.53 | 49.4 | 29.9 | 10.0 | 10.2 | 60% | 53% | 21.8 | 2.21 |
| cpu_cal_false_lambda_var031 | 0 | 0.0001 | 64 | False | after_epoch_1 | 4.94 | 15.2 | 6.1 | 5.3 | 4.7 | 40% | 27% | 5.3 | - |
| cpu_cal_false_lambda_var031 | 4 | 0.0001 | 256 | False | begin | 8.00 | 39.9 | 28.5 | 5.9 | 6.2 | 71% | 62% | 16.6 | 1.68 |
| cpu_cal_false_lambda_var031 | 4 | 0.0001 | 256 | False | after_epoch_1 | 6.74 | 12.8 | 4.4 | 4.2 | 4.0 | 35% | 27% | 12.9 | - |
| cpu_cal_true | 0 | 0.0001 | 64 | True | begin | 6.77 | 50.7 | 30.3 | 12.2 | 9.1 | 60% | 52% | 22.9 | 1.77 |
| cpu_cal_true | 0 | 0.0001 | 64 | True | after_epoch_1 | 5.13 | 15.4 | 4.4 | 6.8 | 4.2 | 29% | 20% | 5.2 | - |
| cpu_cal_true | 4 | 0.0001 | 256 | True | begin | 8.17 | 39.4 | 27.8 | 7.3 | 5.6 | 71% | 60% | 16.7 | 1.37 |
| cpu_cal_true | 4 | 0.0001 | 256 | True | after_epoch_1 | 6.88 | 12.8 | 4.5 | 5.3 | 3.3 | 35% | 27% | 7.2 | - |
| cpu_cal_true | 8 | 0.001 | 64 | True | begin | 6.77 | 50.7 | 30.3 | 12.2 | 9.1 | 60% | 52% | 22.9 | 1.77 |
| cpu_cal_true | 8 | 0.001 | 64 | True | after_epoch_1 | 4.40 | 10.2 | 2.0 | 4.8 | 3.2 | 19% | 13% | 2.1 | - |
| cpu_cal_true | 12 | 0.001 | 256 | True | begin | 8.17 | 39.4 | 27.8 | 7.3 | 5.6 | 71% | 60% | 16.7 | 1.37 |
| cpu_cal_true | 12 | 0.001 | 256 | True | after_epoch_1 | 6.07 | 7.3 | 1.2 | 3.6 | 2.1 | 17% | 12% | 2.4 | - |

### T4. Applied loss weights (calibrate true against false)

| source | trial | lambda_point | lambda_dir | lambda_var (NLL) | lambda_crps | lambda_vol |
|---|---|---|---|---|---|---|
| gpu_cal_false | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| gpu_cal_false | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| gpu_cal_false | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 7 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 9 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 10 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 11 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false | 12 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 13 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 14 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 15 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_lambda_var031 | 0 | 1.000 | 1.000 | 0.310 | 1.000 | 0.000 |
| cpu_cal_false_lambda_var031 | 4 | 1.000 | 1.000 | 0.310 | 1.000 | 0.000 |
| cpu_cal_true | 0 | 1.132 | 1.105 | 0.315 | 0.893 | 0.100 |
| cpu_cal_true_rest_a | 1 | 1.199 | 1.228 | 0.360 | 0.863 | 0.100 |
| cpu_cal_true_rest_a | 2 | 1.435 | 1.095 | 0.311 | 0.887 | 0.100 |
| cpu_cal_true_rest_a | 3 | 1.326 | 1.405 | 0.366 | 0.883 | 0.100 |
| cpu_cal_true | 4 | 1.116 | 1.023 | 0.302 | 0.899 | 0.100 |
| cpu_cal_true_rest_b | 5 | 1.246 | 1.192 | 0.355 | 0.869 | 0.100 |
| cpu_cal_true_rest_b | 6 | 1.297 | 1.121 | 0.317 | 0.897 | 0.100 |
| cpu_cal_true_rest_b | 7 | 1.266 | 1.492 | 0.351 | 0.869 | 0.100 |
| cpu_cal_true | 8 | 1.132 | 1.105 | 0.315 | 0.893 | 0.100 |
| cpu_cal_true | 12 | 1.116 | 1.023 | 0.302 | 0.899 | 0.100 |

Calibration's build cost, `build_s` calibrated minus uncalibrated for the same trial and device (10 pairs; the CPU was shared, so an indication): +2.6 to +63.1 s; by trial 0: +2.6, 1: +40.5, 2: +23.9, 3: +50.6, 4: +10.4, 5: +45.0, 6: +35.4, 7: +63.1, 8: +9.1, 12: +9.4.

### T5. Stored real trainings (calibrated): the exact per-group clip counters, as a share of each epoch's steps

368 runs read; 290 have the per-group counters (NT-037); 3 of those inject a defect on purpose (monitor_v5_inject, monitor_v6_pc) and are left out. "Hygiene bundle" true = VARIANCE_CONTEXT, TRUNK_INPUT_NORM standardize and DIRECTION_SKIP_INIT logistic (D-073: today's default and the study arms built on it); false = the earlier default and partial-bundle arms. Each epoch's share = the counter / the epoch's steps (ceil(n_train / batch); notebook 01's from its steps.jsonl). The combined norm's epoch mean is over the logged steps only (every TRAIN_METRICS_EVERY-th).

| layout | hygiene bundle | calibrate | batch | LR | cells | cell-epochs | main clipped (mean share) | first epoch | later epochs | indicator clipped | epoch-max main norm: median (max) | epoch-max indicator norm: median (max) | combined epoch mean, logged steps: p10 / median / p90 | epochs with >= 1 clip: main / indicator | p90 of the epoch clip share: main / indicator | p90 of the epoch-max norm: main / indicator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| binance_timed | False | True | 1024 | 0.001 | 89 | 906 | 6.2% | 2.7% | 6.6% | 8.4% | 24.6 (4360) | 49.7 (11952) | 2.5 / 9.8 / 29.0 | 56% / 72% | 20.9% / 23.3% | 111.6 / 353.6 |
| binance_timed | True | True | 1024 | 0.00025 | 10 | 99 | 0.8% | 3.5% | 0.5% | 2.5% | 10.2 (85) | 20.3 (499) | 1.2 / 5.2 / 13.7 | 24% / 51% | 2.3% / 7.0% | 29.6 / 68.8 |
| binance_timed | True | True | 1024 | 0.0005 | 12 | 105 | 2.6% | 2.5% | 2.6% | 3.5% | 17.5 (395) | 27.4 (611) | 1.3 / 7.8 / 17.8 | 45% / 61% | 9.3% / 9.3% | 43.4 / 153.4 |
| binance_timed | True | True | 1024 | 0.001 | 138 | 1126 | 2.1% | 1.8% | 2.2% | 3.4% | 16.6 (1120) | 23.9 (1890) | 1.6 / 7.3 / 16.9 | 42% / 55% | 4.7% / 9.3% | 49.4 / 150.2 |
| long_file | False | True | 1024 | 0.001 | 31 | 360 | 5.2% | 7.8% | 5.0% | 7.6% | 19.2 (1123) | 41.6 (1907) | 2.3 / 8.1 / 29.9 | 48% / 66% | 17.2% / 22.2% | 100.4 / 321.5 |
| reference_30d | True | True | 256 | 0.001 | 7 | 57 | 1.3% | 1.6% | 1.3% | 2.2% | 14.8 (688) | 14.2 (1222) | 2.3 / 4.3 / 15.2 | 40% / 44% | 5.9% / 6.7% | 99.4 / 201.0 |

Notebook 01's newest run (`20261202T223511Z-0d2047cd-dirty-09778eb4`, batch 256, LR 0.001, 119 steps per epoch from steps.jsonl: (step - batch) / epoch): main group clipped on [0, 1, 0, 0, 0, 0, 0, 1, 2] steps of each epoch, indicator group on [1, 0, 0, 0, 0, 0, 1, 2, 4]; epoch-max main norm [14.8, 22.5, 8.1, 8.5, 12.8, 11.1, 17.5, 99.4, 688.0], indicator [25.7, 12.4, 5.6, 11.4, 11.7, 12.1, 24.1, 79.1, 1222.5].
