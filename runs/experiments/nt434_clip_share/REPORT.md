# NT-434 (exploratory): why `example_6h`'s rule `max_clipped_share: 0.5` rejects today's default network

**Exploratory.** This diagnoses one screen rule. It has no SPEC and gives no verdict.

- **Who and where:** experimenter-maths, 2026-12-23, branch `nt-434`. The worktree is based on 88bf4ddc; `screen.py`
  and `custom_model.py` are as of c0e7c262.
- **Where the numbers come from.** Every number below comes from a file in this folder:
  - the per-step records `data/*.jsonl`, written by `measure_grad_norms.py`;
  - the stored runs' counters `data/stored_clip_stats.json`, from `stored_clip_stats.py`;
  - the summary `summary.json`, from `analyse.py`;
  - the tables T0-T5 in `tables.md`, which `report_tables.py` writes from those files. They are copied at the end.
- **No test block was read.** Training reads the train block, the screen's AUC reads the validation block, and
  calibration samples training batches.
- **Steps and epochs.** "Step" means one optimizer update. Epochs are numbered from 1 here: the rule skips epoch 1
  and judges epoch 2. In the code and the JSON files they are 0 and 1.

## The answer

**The rule is wrong; the clip is not shown to be wrong.** Uncalibrated, on the CPU, `example_6h` fails 7 of its 8
LR 1e-4 trials and none of its 8 LR 1e-3 trials (T0). It fails them for two reasons. Both lie in the screen (its rule
and its spec), not in training:

1. **The rule counts a norm that nothing clips.**
   - **The rule.** `clipped_share` is the share of judged steps on which the norm of all gradients together is at
     or above `GRAD_CLIP_NORM`, which is 20.
   - **The clip.** Training clips two groups separately, each against 20: the network weights ("main") and the
     indicator logits ("indicator").
   - **The gap.** Both groups carry norms of the same order. So their joint norm, √(main² + indicator²), reaches 20
     on steps where neither group is clipped.
   - **Measured.** Over the 8 uncalibrated LR 1e-4 trials, the joint norm was at or above 20 on 24 of 32 judged
     steps; a group was clipped on 17 (T0). Judged by each group's own clipped share, 4 of the 8 fail instead of 7.
   - **What exists.** The exact per-group counts exist since NT-037 (`grad_clip_steps_main` and
     `grad_clip_steps_indicator`). The screen does not read them, and its sampler's docstring calls its share an
     approximation.
2. **The spec judges an objective that no real training uses, inside its initial transient.**
   - **No calibration.** `example_6h` sets `run.calibrate: false`, although the screen's default is true and every
     stored real training calibrated (T5). Without calibration the NLL term keeps weight 1.0. Calibration sets it to
     0.302-0.315 (T4).
   - **The NLL term dominates.** At initialisation, on a fixed batch, the NLL term's gradient alone has 84-94% of the
     norm of the main group's whole gradient (T3).
   - **Few steps before judging.** The rule skips only epoch 1. With 360 training windows that is 6 steps at
     batch 64 and 2 at batch 256.
   - **The learning rate.** LR 1e-4 is 6.31 times below the lower edge of the measured LR band. The preflight warns
     that "the run may barely move these weights at this LR" (`console/gpu_console.log`).
   - **So the judged steps sit in the transient.** At LR 1e-4 and batch 64 the main group's median norm is 42.8 at
     the first step and 16.9-21.4 at the judged steps; at LR 1e-3 it is 9.3-14.2 (T1b).
   - **Calibrated, the trials pass.** ⟦CALREST⟧ With only the NLL weight set to the calibrated value and no
     calibration, trials 0 and 4 pass too: their row shares are 0.17 and 0.00, against 0.83 and 1.00 uncalibrated,
     and no group is clipped on a judged step (T0, T1).

**The clip itself.** In calibrated real trainings of today's network the clip acts on few steps (T5):

- Binance timed layout, batch 1024, LR 1e-3, 138 cells: the main group on 2.1% of steps, the indicator group on 3.4%;
- reference layout, batch 256, 7 cells: 1.3% and 2.2%.

It trims spikes there; it is not the operating regime. Whether 20 is the right value is NT-102's question, and nothing
here judges it.

**The backlog title overstates.** NT-434 says the rule fails every default trial with share 1.0. That came from two
trials of NT-423's CPU smoke: LR 1e-4, batch 64, slice 2025-10-20, seeds 0 and 1
(`runs/impl_logs/nt-423/measure_cpu_smoke.log`). Over the whole grid, uncalibrated on the CPU, the rule fails 7 of 16
trials, all of them at LR 1e-4, and 3 of the 16 rows record 1.0 (T1).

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
   re-run on the CPU under the new rule. ⟦EXPECT⟧
   - The cost: with calibration on, `build_s` rose by 2.6-10.4 s per trial here (`data/cpu_cal_*.jsonl`, rows'
     `timings`). That is an indication, not a timing: the CPU was shared.
5. **Optional, for the spec's author:**
   - count the transient skip in steps, not epochs, so the batch size does not change what is judged;
   - judge more than 2-6 steps, for example over 3 epochs. At batch 256 a share over 2 steps can only be 0, 0.5 or 1.

The item changes no default and no `Config` key, so `STORED_CONFIG_FILL` is not involved.

## What NT-102 gets from this

NT-102 is to re-choose `GRAD_CLIP_NORM` and the `max_clipped_share` rule.

- **Its premise is stale.**
  - **The premise:** "the mean gradient norm (about 20) sat at the clip". It comes from the maths report's probe with
    soft ECE on. There, soft ECE's norm alone was 10.15-17.35 (`docs/research/2026-09-30-math-report/A_losses.md`,
    section 7).
  - **Since then:** soft ECE has been off since D-057.
  - **Today, calibrated, real training:** the joint norm's epoch mean over logged steps has a median of 7.3 on the
    Binance timed layout and 4.3 on the reference layout. The p90s are 16.9 and 15.2 (T5).
- **The clip fires rarely, mostly on spikes.**
  - It acts on 2.1% of steps in the main group and 3.4% in the indicator group.
  - 42% and 55% of cell-epochs have at least one clipped step.
  - The epoch maxima have medians of 16.6 and 23.9 and p90s of 49.4 and 150.2 (T5, Binance timed, today's network).
- **The earlier pass rates do not judge the clip.** NT-102 cites "44% of screen trials failed only the clipped-share
  rule". The joint-norm rule on uncalibrated trials produces that, as it does here. NT-102's screen must judge per
  group and train calibrated, or its pass rates will measure the same artefact.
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

- **The weights.** Calibration sets the NLL weight to 0.302-0.315, CRPS to 0.89-0.90 and point to 1.12-1.13 (T4).
  It also lifts `lambda_vol` to its 0.1 floor and raises the h0 and h2 point weights to 1.40-1.64 and 1.17-1.24
  (`console/cpu_console_cal_true.log`, `λ_short` and `λ_long`). So "calibrated" changes several weights at once;
  the NLL-only run isolates one of them.
- **The decomposition** (fixed batch, `training=False`; see Method).
  - **At initialisation, uncalibrated:** the main group's norm is 102.6-114.6, and the NLL term's gradient alone is
    84-94% of it.
  - **Calibrated:** 39.4-50.7, with NLL at 60-71%.
  - **At the end of training:** NLL's share falls to 45-75% uncalibrated and 17-35% calibrated (T3).
- **The training steps.** Calibrated, the first step's main-group norm is 28.7-28.8 against 47.4-59.5 uncalibrated
  on the same trials (T1). At the judged steps of LR 1e-4 it is 13.1-14.6 against 18.4-33.5 (T1, trials 0 and 4).
- **The rule.** ⟦CALREST_DETAIL⟧
- **The NLL weight alone.** Trials 0 and 4 ran with `LAMBDA_VAR: 0.31` and no calibration, so every other weight
  stays at its uncalibrated value (T4).
  - **At initialisation** the main group's norm on the fixed batch is 49.4 and 39.9, with NLL at 60% and 71%. Calibrated,
    it is 50.7 and 39.4, with NLL at 60% and 71% (T3).
  - **The first training step's** main-group norm is 22.4 and 23.8, below the calibrated 28.7 and 28.8 (T1).
    Calibration also raises the point and direction weights (T4), which adds to the point term's gradient (T3).
  - **At the judged steps** the median main-group norm is 11.8 and 14.3, against 13.1 and 14.6 calibrated and 18.4
    and 33.5 uncalibrated (T1).
  - **So** the NLL weight alone accounts for what calibration does to the norm here. The other calibrated weights move
    it little.

### 3. The transient (T1b)

Medians over the 4 uncalibrated CPU trials of each cell (2 slices x 2 seeds), main group:

- **LR 1e-4, batch 64:** 42.8 at the first step, 26.1-42.9 over epoch 1, and 16.9-21.4 over the judged epoch 2.
- **LR 1e-3, batch 64:** 42.8, then 10.9-19.8, then 9.3-14.2.
- **LR 1e-4, batch 256:** 36.4 and 33.3, then 25.8 and 25.3 on the two judged steps.

At LR 1e-4 the norm sits near the clip when it is judged, at either batch size. At LR 1e-3 it has fallen to about half
the clip.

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
- **The indicator group's spikes.** The indicator group alone sometimes spikes on single steps:
  - in training: 387.5 on a step of calibrated trial 0, and 200.7 on a step of trial 2 (`data/*.jsonl`);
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
  - ⟦XCHECK⟧ trials record the model's own per-epoch counters. In each of them the counts over 20 equal the per-step
    records in every epoch, for both groups (T1, the line under it).
- **The decomposition's limits.**
  - **The batch.** It uses the first `BATCH_SIZE` training windows in time order, with `training=False`.
  - **Absolute values.** Its absolute norms are 1.8-2.4 times the first training step's, at the same initial weights
    (T3 against T1). Contiguous, overlapping windows and no dropout are the likely reasons; this was not tested.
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
    - the six other LR 1e-4 trials, calibrated, two processes, ⟦CALREST_TIME⟧.
  - Every CPU start waited for the machine gate's GO. The logs are in `console/`.
- **The devices compared.**
  - CPU and GPU agree on the main group's norm at the first step to within 0.2%: 47.42 against 47.45, and 59.51
    against 59.57 (T1).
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
