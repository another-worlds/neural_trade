# monitor_v6: SPEC (NT-421; fixed 2026-12-09 before any GPU time, before the code it needs exists, and before any cell of this study)

NT-421's criteria:
1. a SPEC, committed alone, chooses how `grad_share_low` is judged on the D-073 network and states the held-out size
   that a 5% budget needs, with its GPU time;
2. the measured rule's healthy false-alarm rate on held-out cells, with its interval, at this SPEC's m; at least one run
   at a smaller `PROBE_EVERY` or a lower main LR shows whether the transient fires;
3. the resulting thresholds file is frozen alone (D-064); registering it by name stays the lead's decision.

Decisions: D-064, D-074 reading 3, D-081, D-083 (R_W), D-020 (no test block for a choice); D-082, D-070 and D-048 are
read below. Role: `experimenter-maths` (D-077); QA: `qa-deep`.

- **Code.** Worktree `D:/Разобрать/nt/nt_exp_421`, branch `nt-421` from `origin/remediation/plan` 840356af. The branch
  changes nothing under `src/` or `tests/`. Every CPU and GPU process of this study runs with `PYTHONPATH` set to this
  worktree's `src`.
- **The code this study needs does not exist yet.** The monitor change ("The gate item" below) is an
  `implementer-maths` item that the lead files. It is merged before any calibration and any GPU cell of this study.

## The decisions in short

1. **How `grad_share_low` is judged.** Only at epochs that start after the main optimizer has trained a summed LR of at
   least 0.125: the clock c_e = sum over the earlier epochs of `lr_used` x `n_steps`. At the default LR 1e-3 and 43
   steps per epoch this is epoch index 3 on. `grad_share_high` gets the same gate. The thresholds come from NT-370's
   rule R_W with the structural bounds, on NT-356's 15 healthy probe-on cells replayed with the gate. Expected: 0.01
   and 0.5, both bounds binding.
2. **Monitor code must change first.** A thresholds file cannot gate an epoch.
3. **The cells.** One live positive control, four stress cells (`PROBE_EVERY` 10 on two windows, main LR 5e-4 on two)
   and up to 22 held-out cells on fresh windows, in the fixed order of "The cells", one cell at a time, until the
   3-GPU-hour cap.
   - Expected m: about 12-14 in the machine's slow regime and up to 22 in the fast one.
   - That catches gross misses only. The honest design needs m of at least 59: about 8.9 GPU-hours and more windows
     than the stored year has ("The honest design").
4. **Pass rules, order, failures and deviations:** the sections below. The file is frozen before any cell of this study
   exists.
5. **D-082 does not apply:** this is a thresholds calibration on the fast path, not a verdict study. **D-070 does not
   apply:** there are no arms.

## What is known

Sources: NT-356's 15 healthy probe-on cells (12 calibration, 3 held out; `runs/scenarios/monitor_v5_{cal_b,cal_a,
ho_h1,ho_h2}`), read as JSON by `nt356_shares.py` (no TensorFlow; committed after this SPEC with its output
`nt356_shares.txt`), and `runs/experiments/monitor_v5/REPORT.md`.

1. **v5** (frozen in 79e19fc2, sha256 `44707b23e527cf75276925a2bf7a671f3a58a67eea61c7ea73452491ebdcafcc`), on the
   Binance timed layout:
   - `grad_share_low` 0.003635: the smallest window statistic, A:-3's 0.0036357, rounded outward;
   - `grad_share_high` 0.5: the structural bound binds; the largest healthy value is 0.4738.
   - Held out: m = 3, 0 fires, Clopper-Pearson 95% 0%-70.8%.
2. **What v5's `grad_share_low` measures.**
   - In 14 of the 15 cells, a cell's smallest core share is dir's trunk share at the first probe (step 50). In H2:-8 it
     is dir's at step 100.
   - dir's trunk share at each probe (all 15 cells, `PROBE_EVERY` 50; the clock c is the summed LR at the probe):

     | probe step | c | median | min (window) | max |
     |---|---|---|---|---|
     | 50 | 0.05 | 0.0090 | 0.0036 (A:-3) | 0.0395 |
     | 100 | 0.10 | 0.0313 | 0.0133 (B:-6) | 0.0996 |
     | 150 | 0.15 | 0.0802 | 0.0498 (A:-10) | 0.1359 |
     | 200 | 0.20 | 0.2191 | 0.0870 (H1:-10) | 0.3662 |
     | 250 | 0.2325-0.25 | 0.2524 | 0.1456 (H1:-10) | 0.3665 |
     | 300 | 0.2575-0.279 | 0.3267 | 0.2003 (B:-10) | 0.4738 |

   - A window that starts slow need not stay slow: A:-3 has the smallest share at step 50 and the largest at step 150
     (0.1359).
3. **Why dir's share starts at 0.**
   - `DIRECTION_DEEP_ZERO_INIT` (D-073) starts the deep direction logit's Dense kernel at zero, so at step 0 the dir term
     sends no gradient into the trunk.
   - Under Adam each weight first moves by about the LR per step. So the kernel, and with it dir's gradient into the
     trunk, grows with the summed LR (the clock), not with the step count.
   - Across the medians, the share grows about as the square of the clock up to c = 0.15 (0.0090, 0.031 and 0.080 at
     0.05, 0.10 and 0.15). This is a model of the transient, and the stress cells test it.
   - A smaller `PROBE_EVERY` puts probes at smaller clocks (`PROBE_EVERY` 10: c = 0.01-0.04 in epoch 0). A lower LR
     reaches each clock at a later step (5e-4: c = 0.025 at step 50). So v5 would likely fire on healthy runs under
     either (NT-356 REPORT, "What this cannot show"; not measured).
4. **The high side.**
   - The largest shares come from two phases:
     - early: coherence 0.473 at step 50 (A:-6) and nll 0.460 at step 100 (H2:-8);
     - late: dir 0.4738 at step 300 (A:-8, epoch index 6).
   - So the old claim that a smaller `PROBE_EVERY` makes `grad_share_high` fire less is unsupported (qa-deep on
     NT-356). Coherence's share is largest at the first probe we have and may be larger before it.
5. **The rows the monitor reads.** Live and stored, each epoch row carries:
   - `lr_used`: the main optimizer's LR, read when the epoch starts by `LearningRateInEffect`, the first callback
     (`training/trainer.py`), so it is the epoch's LR;
   - `n_steps`: the epoch's step count (`TrainingMonitor._row`, the epoch logger).
   On NT-356's cells, every epoch has 43 steps, and `lr_used` is 1e-3, halved to 5e-4 by ReduceLROnPlateau at epoch
   index 5 or 6. The LR is constant within an epoch.
6. **The probe.**
   - It fires after the update when `optimizer.iterations % PROBE_EVERY == 0` (`training/custom_model.py`), so no probe
     sees step 0.
   - An epoch's share is the mean over its probes.
   - An epoch with no probe logs shares that sum to 0 and is not evaluated. At `PROBE_EVERY` 50 on this layout, epoch
     indices 0 and 7 have no probe.
7. **Costs, measured in the slow regime** (NT-415: no number here is a D-018 measurement):
   - NT-356's probe-on cells alone: 495-555 s (median 540 s), 8-9 epochs.
   - A probed epoch costs +4.9 s (1.9-8.0) over an unprobed one, for one probe.
   - NT-356's 3-epoch injected cell, alone: 300.2 s.
   - NT-408's LR 5e-4 cells (probe off): 360-431 s, 9-10 epochs, served epoch 3-4.
8. **The windows.** These are the stored grids of NT-356 and the fold audit (`runs/experiments/nt107_nt395_s2/
   fold_audit.txt`).
   - 22 windows that score only OOS tiles already used have never trained with the probe on:
     - NT-356's 18 items that were never launched;
     - grid B' folds -9..-6, whose OOS blocks B'(1)..B'(4) are used tiles like B'(0). NT-356 listed only B':-10
       because its 19 calibration windows were enough.

## The rule

### Why a gate on the clock

Four options were considered:
- **(a) A thresholds file only, with `PROBE_EVERY`, `LR` and `DIRECTION_DEEP_ZERO_INIT` added to `binance_timed`'s keys**
  (qa-deep's alternative on NT-356). Runs at another cadence or LR would fall back to v2's placeholders. The threshold
  would stay a floor on dir's growth at step 50. There, the healthy calibration cell A:-3 fires at a dir weight of
  x0.9998, almost no change at all (NT-356's CPU table). Rejected.
- **(b) Skip the first probed epoch, or judge from epoch index k** (a `min_epoch`, as `p_up_collapsed` has).
  - At `PROBE_EVERY` 10, the second probed epoch is epoch 1 (steps 50-80), still inside the transient.
  - At LR 5e-4, epoch k has half the clock.
  Rejected.
- **(c) A bound per epoch index:** it would be calibrated at `PROBE_EVERY` 50 and LR 1e-3, and tied to them. Rejected.
- **(d) A gate on the clock: chosen.** Every probe in a judged epoch then has a clock above the gate, at any
  `PROBE_EVERY`. Under Adam the gate follows the LR, including the schedule's halvings.

None of (b)-(d) can be written in a file. The two detectors' params are only `group` and `core_terms`, and
`Thresholds.spec` gives per-layout thresholds, not per-layout params or epochs. So monitor code changes.

### The gate item (an `implementer-maths` item, filed by the lead; QA `qa-deep`)

Files: `src/neural_trade/training/monitor.py` and its tests; the RUNBOOK's monitor text.

1. `_grad_share_low` and `_grad_share_high` take an optional param `min_lr_sum` (a float, default 0). When it is absent
   or 0, both detectors behave exactly as today.
2. With `min_lr_sum` > 0, for the epoch row `h[-1]` (0-based index e = len(h) - 1):
   - The clock is c_e = the sum over the earlier rows `h[:-1]` of `lr_used` x `n_steps`.
   - The existing checks run first: no `probe_grad_share_*` gives Skip; shares that sum below 0.5 give None.
   - Then, if an earlier row lacks a finite `lr_used` or `n_steps`: Skip, with a text that names the param and the key.
   - Else, if c_e < `min_lr_sum`: None (the epoch is not evaluated).
   - Else: as today.
3. **Tests:**
   - the boundary: c_e equal to `min_lr_sum` is evaluated, and the next float below it is not;
   - a missing key gives one "skipped" line;
   - an LR halving between epochs moves the first judged epoch as the sum says;
   - both detectors;
   - with the param absent, v1-v5 replayed on NT-356's 19 done cells give the same values and alarms as before;
   - the live epoch row carries `lr_used` and `n_steps` when the monitor evaluates it, so the gate works live and not
     only in a replay.
4. No thresholds file changes, and no default changes.

If the merged code differs from points 1-2 in a detail (the param's name, the Skip text), an addendum to this SPEC,
committed alone before the calibration, states the difference. The rule's meaning does not change: the clock, the gate
value, the bounds, R_W, the cells and the pass rules.

### The gate value: `min_lr_sum` = 0.125 (125 steps at LR 1e-3)

- **Probes excluded.** At the default, the gate excludes every probe at c <= 0.10: steps 50 and 100. Every cell's
  smallest core share lies there, and the smallest share at c = 0.10, 0.0133, is within 1.33x of the 0.01 bound.
- **First judged probe.** At `PROBE_EVERY` 50 it is at c = 0.15 (epoch index 3, starting at c = 0.129). The smallest
  share there is 0.0498: 5x the bound.
- **Why 0.125.** It is the midpoint of 0.10 and 0.15, so every judged probe has c > 0.125 at any LR or cadence.
- **The slowest windows at c = 0.125.** B:-6 and B:-10 interpolate to about 0.027 (geometric, between 0.10 and 0.15;
  not measured). The stress cells measure this range.
- **Where the gate opens** (43 steps per epoch, before any halving):
  - LR 1e-3: epoch index 3 (c = 0.129);
  - 5e-4: index 6 (0.129);
  - 2.5e-4: index 12 (0.129).
- **2.5e-4 is in effect never judged.** NT-408's 2.5e-4 cells stopped after 10-11 epochs. This is a stated limit.

### Thresholds: R_W with the structural bounds, on the gated statistics

This is NT-356's rule, unchanged except that only judged epochs count.

1. **Statistic.** A cell's statistic is its worst judged epoch: the smallest core share for `grad_share_low`, the largest
   share of any term for `grad_share_high`. A window is one (grid, fold), with one cell per window.
2. **Calibration set.** NT-356's 15 healthy probe-on cells: grid B folds -10, -7, -6, -5, -4 and -2; grid A folds -10,
   -9, -8, -6, -3 and -2; H1:-10 and H1:-6; H2:-8. So W = 15. The twelve of grids B and A were v5's calibration cells,
   the three of H1 and H2 its held-out cells. No v6 held-out cell is among them.
3. **k** = floor(0.05 (W + 1)) - 1 = -1, so the threshold is the most extreme window statistic.
4. **The stricter of it and the bound:** the smaller of it and 0.01 for `grad_share_low`, the larger of it and 0.5 for
   `grad_share_high` (NT-356 "Structural bounds"). Then round outward to 4 significant digits.
5. **Stated budget:** at most 1/(W + 1) = 1/16 = 6.25% of new runs on new windows (Beta(1, 15) 5%-95%: 0.34%-18.1%),
   windows exchangeable. When a bound binds, the rate is lower still, by an amount that is not measured.

**Expected values** (`nt356_shares.py`, gate applied to the stored rows):

| detector | worst | second | median | least extreme | judged epochs per cell |
|---|---|---|---|---|---|
| `grad_share_low` | 0.04978 (A:-10, index 3, dir) | 0.05005 (H1:-10) | 0.0802 | 0.1272 (A:-3, index 5, crps) | 4-5 |
| `grad_share_high` | 0.4738 (A:-8, index 6, dir) | 0.4265 (B:-2) | 0.3665 | 0.2998 (H2:-8) | 4-5 |

So the expected thresholds are 0.01 and 0.5, both bounds binding. The gate removes v5's step-50 transient and the early
maxima (coherence 0.473, nll 0.460).

## v6 (the only new file)

`calibrate_v6.py` writes `configs/monitor_thresholds_v6.yaml` from v5's text:
1. a new header (the rule, the gate, the cells, the numbers) and `version: 6`;
2. `grad_share_low` params `{"group": "trunk", "core_terms": ["point", "dir", "crps", "nll"], "min_lr_sum": 0.125}`;
3. `grad_share_high` params `{"group": "trunk", "min_lr_sum": 0.125}`;
4. the two detectors' `layout_thresholds` `binance_timed` values set by the rule;
5. nothing else: every other line is v5's, the `layouts` block included. Each substitution is checked, and the parsed
   file must equal v5 apart from these lines.

What v6 means:
- **On the Binance timed layout**, both detectors are judged from c >= 0.125 at the thresholds above.
- **On any other layout**, their top-level thresholds stay v2's placeholders (1e-4, 0.95). The gate applies there too,
  because params are global. This is the one way v6 differs from v5 and v2 off this layout.
- `PROBE_EVERY`, the LR and `DIRECTION_DEEP_ZERO_INIT` do not become layout keys: the gate replaces them.

v6 is frozen alone, before any GPU cell of this study. The sha256 of its LF bytes, as `load_thresholds` hashes it, goes
into the commit message, `thresholds_v6.sha256` and the REPORT. v1-v5 stay as they are. Registering v6 by name, and any
default, are the lead's decision; until then a run selects it by path.

## Population (fixed now)

- **v6's calibrated population:** probe-on runs of the default network (`configs/default.yaml`, the D-073 bundle) on the
  Binance timed layout:
  - train 43,200 minutes, val and cal 30,000, OOS 14,851; batch 1024; `SHUFFLE_BUFFER` 0; at most 14 epochs;
  - early stopping and the LR schedule at their defaults;
  - `PROBE_EVERY` 50, main LR 1e-3;
  - the fast cuDNN path.
  The calibration and the held-out cells are in this population.
- **The stress cells** change one knob each. They test whether the gate carries v6 to `PROBE_EVERY` 10 and to a main
  LR of 5e-4, on two windows each. That is evidence, not a rate.
- **Fast path only** (NT-373's clause: fast-path cells count as their own population). No cell is pooled with
  deterministic or probe-off cells.

## Order (fixed now)

1. This SPEC, alone.
2. The gate item is built, QA'd (`qa-deep`) and merged into `remediation/plan`, then merged into `nt-421` (a merge
   commit; no rebase, D-004). Any addendum ("The gate item") follows, alone.
3. The scenario files, `make_cell_specs.py` and `cell_specs/`, `order.json`, `driver.py`, `machine.py`, `study_lib.py`,
   `calibrate_v6.py` and `analyze_v6.py`, each committed before its first use.
4. **CPU calibration** (`calibrate_v6.py`, `CUDA_VISIBLE_DEVICES=-1`). It imports TensorFlow, so it counts toward the
   machine's two TensorFlow agents. The steps:
   - (a) **Regression check.** v5 replayed with the merged code on the 15 cells gives every detector's worst value as
     NT-356 recorded it, to a relative 1e-12 (bit-identical is expected): the 12 calibration cells in
     `monitor_v5/calibration/cell_statistics.json` and the 3 held-out cells in `monitor_v5/oos/results.json`. A
     difference stops the study, and the lead hears of it.
   - (b) **The gated replay.** A draft (v5 plus `min_lr_sum` 0.125) is replayed through `MonitorCore`, NT-356's way.
     For each epoch, the replay reads that epoch's `steps.jsonl` windows, then the epoch row: `metrics.jsonl` merged
     with that epoch's `probe.jsonl` statistics.
   - (c) **The cross-check.** Each cell's judged epochs and window statistics must equal `nt356_shares.json`'s to a
     relative 1e-9. A mismatch stops the study: the code then differs from this SPEC.
   - (d) R_W and the bounds.
   - (e) v6.
   - (f) The in-sample replay (analysis 2).
5. **v6 is committed alone.**
6. **Pin.** The GPU cells run from this worktree at the commit after step 5. The driver records that sha, and every run
   id carries it.
7. **The GPU cells,** in the order below, one at a time. They start after the GPU work queued before them (NT-417's),
   in a window that the lead grants and announces to the other sessions on this machine.
8. **The analysis** (`analyze_v6.py`). It refuses to run unless v6 is committed with the recorded sha256 and every new
   cell's `monitor.json` names that sha256. So every held-out number is read under a file frozen before the cell
   existed.
9. **The REPORT** against this SPEC.

## The cells

**Every cell:**
- the Binance file `D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv` and the population's overrides
  (NT-356's: `FOLD_LAYOUT` timed, the block lengths, `FOLD_STARTS` of the cell's grid, `N_FOLDS` 10, `SHUFFLE_BUFFER`
  0, `BATCH_SIZE` 1024, `EPOCHS` 14, `PROBE_GRADIENTS` true, `PROBE_EVERY` 50);
- `MONITOR_MODE: soft` (every alarm recorded, none stops a run, no trained number changes);
- `MONITOR_THRESHOLDS: configs/monitor_thresholds_v6.yaml`, so the live monitor is v6;
- one cell per process: `scenario run <per-cell spec> --store D:/Разобрать/nt/nt_exp_421/runs --max-cells 1`.

Fold -1, the lockbox, is never run. The analysis never reads an OOS score (`eval_report_*`, or `result.json`'s
`scores`), a stored prediction or a test block. It reads `metrics.jsonl`, `probe.jsonl`, `steps.jsonl`, `alarms.jsonl`,
`monitor.json`, `status.json`, `env.json` and `config.yaml`, and from `result.json` only `status` and the timings
(`train_s`, `score_s`, `wall_s`).

**The items, in launch order.** Seeds follow NT-356's grids: B, A and B' seed 0, H1 seed 11, H2 seed 12. The twin is
the stored NT-356 cell of the same window and seed at `PROBE_EVERY` 50 and LR 1e-3.

| slot | item | window | change from the population | why this window |
|---|---|---|---|---|
| 1 | PC (positive control) | B:-10 | `LAMBDA_DIR_OUTER` 0.001, `EPOCHS` 4, `PREFLIGHT` warn | NT-356's injected window and defect, one epoch longer |
| 2 | S1 | A:-6 | `PROBE_EVERY` 10 | coherence 0.473 at step 50, the largest early share (the high side) |
| 3 | S2 | A:-10 | `LR` 0.0005 | the smallest judged share (0.0498 at c = 0.15): the gate's narrowest margin |
| 4-7 | H1-H4 | H2:-10, H2:-7, B':-9, A:-5 | none | held out |
| 8 | S3 | A:-3 | `PROBE_EVERY` 10 | the smallest step-50 share (0.0036; it set v5) |
| 9 | S4 | A:-8 | `LR` 0.0005 | the largest judged share (0.4738, dir at index 6): the high side at a longer run |
| 10-27 | H5-H22 | B:-9, H2:-6, B':-8, B:-3, B':-10, B':-7, B:-8, H1:-4, H2:-9, H1:-5, H1:-7, H1:-3, H1:-9, B':-6, H1:-8, A:-4, A:-7, H1:-2 | none | held out |

- **The held-out order** (`heldout_order.py`).
  - The 22 fresh windows are sorted by training start.
  - They are then taken in the order of the base-2 van der Corput sequence: position floor(22 v_i), skipping positions
    already taken. Any prefix therefore spreads over the year. The first 12 cover the time positions 0-19 of 0-21.
  - The list was fixed by that rule, before any cell.
- **The stress cells come early**, so that a stop leaves both conditions tested. A budget cut falls only on the end of
  the held-out list.
- **The twins** (NT-356's run ids):
  - PC: `monitor_v5_inject/20261208T163837Z-e316be94-9d6ac961-dir_x0001__f-10__s0-f9d3f4` (3 epochs);
  - S1: `monitor_v5_cal_a/20261208T165320Z-e316be94-2c8c3548-probe__f-6__s0-547763`;
  - S2: `monitor_v5_cal_a/20261208T183313Z-e316be94-5759274c-probe__f-10__s0-547763`;
  - S3: `monitor_v5_cal_a/20261208T180602Z-e316be94-766956c2-probe__f-3__s0-547763`;
  - S4: `monitor_v5_cal_a/20261208T172033Z-e316be94-ca1be091-probe__f-8__s0-547763`.
  They ran on NT-356's code (e316be94), so a stress cell's difference from its twin mixes code drift, the fast path's
  run-to-run noise and the changed knob.

**Healthy (stress and held-out cells),** NT-356's four conditions:
1. `result.json` says done, and `metrics.jsonl` passes `calibrate_monitor.is_healthy`;
2. the run trained to its protocol's end (early stopping or 14 epochs);
3. `monitor.json` (v6, mode soft), `steps.jsonl` and `probe.jsonl` exist, and no line records a non-finite value;
4. `metrics.jsonl` carries `probe_grad_share_*_trunk`, and at least one epoch is judged under v6. A judged epoch holds a
   probe, and its start clock is at least 0.125.

An alarm never makes a cell unhealthy. An unhealthy cell is reported with its reason and leaves the denominators; it is
not replaced.

**Conventions:**
- Epochs are `metrics.jsonl`'s 0-based indices.
- An alarm's `epoch` field is the index + 1 (MonitorCore counts rows), and its `step` is the cumulative step at the
  epoch's end.

## Analysis and pass rules (fixed now)

1. **Calibration** (Order 4): the gated window statistics, the R_W table, v6.
2. **In sample.** v6 replayed (soft) on the 15 calibration cells.
   - **Pass:** `grad_share_low` and `grad_share_high` fire on none.
   - A fire means the derivation is wrong: no file is committed.
   - Every other detector's fires are counted, as information (they are v2's).
3. **Live check.**
   - v6 replayed on every new cell must reproduce its `alarms.jsonl` line for line: detector, severity, epoch, step and
     value, with "skipped" lines included.
   - The gate's audit: the judged epochs from the replay must equal those computed from `metrics.jsonl` by the JSON code
     (`nt356_shares.py`'s functions).
   - A mismatch marks that cell's v6 numbers "unverified".
4. **The positive control (PC).**
   - **Pass:** live, v6 fires `grad_share_low` at epoch index 3 (alarm `epoch` 4, `step` 172), and has no
     `grad_share_low` alarm at indices 0-2. This shows the gate closed at 1-2 and open at 3, on the GPU.
   - **A failure stops the driver before any further cell.** The code or this rule's reading is wrong, and the lead
     hears of it.
   - Information: v5 replayed on the PC, which is expected to fire at indices 1-3.
5. **Stress (criterion 2, second clause).** Per stress cell:
   - **v6, live and replayed. Pass:** neither grad_share detector fires on any stress cell.
     - A fire is reported with its epoch, clock, value and term, as "v6 is not shown to hold at <condition>". It limits
       v6's population; it is not a failure of the study.
     - The REPORT does not change v6. The lead decides any follow-up (a v7 under a new SPEC).
   - **The transient, under v5 (replayed).** For each detector: whether it fires, and at which epoch and clock. Also,
     ungated, at every probed epoch: the smallest core share, the largest share and its term.
     - Prediction, stated now and not a pass rule: from the c^2 model, v5's `grad_share_low` fires on most stress cells
       at their first probed epoch.
     - Whether v5's `grad_share_high` fires at `PROBE_EVERY` 10 in epochs 0-2 is not predicted. That answers the high
       side.
   - **The clock, descriptive.** dir's trunk share at matched clocks, against the twin's, with the ratio:
     - S1 and S3 at the same steps 50, 100, 150 and 200 (the same LR history as the twin);
     - S2 and S4 at steps 100, 200, 300 and 400 against the twin's steps 50, 100, 150 and 200 (c = 0.05, 0.10, 0.15 and
       0.20). Only while neither run has halved its LR.
     No pass rule: the run-to-run noise of one probe's share is not measured.
6. **Held out (criterion 2, first clause).**
   - **The test.** For each of v6's two grad_share detectors: m healthy held-out cells evaluate it, and y fire. Then
     p = P(Binomial(m, 0.05) >= y):
     - **within budget** if p >= 0.05;
     - **over budget** if p < 0.05, and the rate on this layout is restated as y/m.
   - Every result carries y/m and its Clopper-Pearson 95% interval. There is no correction for two detectors: a
     correction would make "over budget" harder to reach, the wrong direction for a false-alarm budget.
   - **Power, at 5% one-sided:**

     | m | over budget from | power at a true 10% | 15% | 20% | 30% | CP 95% upper end at 0 fires | at 1 fire |
     |---|---|---|---|---|---|---|---|
     | 12 | 3 fires | 0.11 | 0.26 | 0.44 | 0.75 | 26.5% | 38.5% |
     | 13 | 3 fires | 0.13 | 0.31 | 0.50 | 0.80 | 24.7% | 36.0% |
     | 14 | 3 fires | 0.16 | 0.35 | 0.55 | 0.84 | 23.2% | 33.9% |
     | 15 | 3 fires | 0.18 | 0.40 | 0.60 | 0.87 | 21.8% | 31.9% |
     | 16 | 3 fires | 0.21 | 0.44 | 0.65 | 0.90 | 20.6% | 30.2% |
     | 18 | 4 fires | 0.10 | 0.28 | 0.50 | 0.84 | 18.5% | 27.3% |
     | 22 | 4 fires | 0.17 | 0.42 | 0.67 | 0.93 | 15.4% | 22.8% |

     These m catch gross misses only. "Within budget" means "not shown to exceed".
   - **Information:**
     - the predictive tail P(>= y) under BetaBin(m, 1, 15) (P(>= 1) is 0.44 at m = 12 and 0.60 at m = 22);
     - each cell's worst judged value against the threshold;
     - every other v6 detector on the held-out cells (v2's values).
7. **CPU weight scaling, exact at a probed step** (NT-356 analysis 5, on judged epochs only).
   - **Method.** Multiplying a term's weight by c gives its share c s / (c s + 1 - s). For each healthy cell (the 15
     calibration cells and the healthy held-out cells), each core term and each judged epoch:
     - `grad_share_low` fires for c < tau (1 - s) / (s (1 - tau)) at threshold tau;
     - `grad_share_high` fires for c > theta (1 - s) / (s (1 - theta)) at threshold theta.
     A cell fires at the most lenient factor over its judged epochs. The table gives the median and range per term,
     beside v5's on the same cells.
   - **Pass:** every healthy cell fires `grad_share_low` at c = 0.001 and `grad_share_high` at c = 1000, for each core
     term.
   - **What this does not cover:** the training after such a weight (the PC covers one case), and anything before the
     gate opens.
8. **v5 on the new cells (secondary, information for the lead's registration decision).**
   - v5 replayed on the healthy held-out cells: y/m, p and the interval, as in analysis 6.
   - v5's healthy held-out cells now number 3 + m.
9. **GPU time and the machine.**
   - The occupancy and the process walls.
   - Each cell's `gpu_regime` from `env.json`: the link generation and width, P-state and synced-call latency.
   - The probe's cost at `PROBE_EVERY` 10: each PE 10 cell's median epoch time from index 1, against its twin's
     (indicative).

## GPU budget and the machine (D-024: 3 GPU-hours for this item; none used before this SPEC)

- **GPU time** is the occupancy: the union of the intervals during which a cell of this study runs, from launch to exit.
  The sum of the process walls is reported beside it.
- **The cap and the launch rule.**
  - The cap is 10,800 s.
  - A launch starts only if the occupancy so far plus the item's projection is at most 10,260 s (2.85 h).
  - The projection is the longest wall so far among this study's cells of the item's kind. Before the first of a kind:
    PC 450 s, `PROBE_EVERY` 10 900 s, LR 5e-4 650 s, held out 555 s.
  - The first item that does not fit stops the driver. Items are not skipped.
- **Expected walls in the slow regime** (estimates from "What is known" 7):

  | kind | cells | expected wall | basis |
  |---|---|---|---|
  | PC | 1 | 340-400 s | the 3-epoch injected cell (300.2 s), plus one epoch |
  | `PROBE_EVERY` 10 | 2 | 600-800 s | 540 s, plus about 30 more probes at 1.9-8.0 s |
  | LR 5e-4 | 2 | 530-650 s | NT-408's 360-431 s probe-off, plus the probe's cost, 9-10 epochs |
  | held out | up to 22 | 495-555 s | NT-356 |

  The five control and stress cells take about 2,600-3,300 s. The budget then admits about 12-14 held-out cells, for an
  occupancy of about 9,900-10,200 s. In the fast regime (epochs about 1.5x faster, NT-415) about 20-22 fit (an
  estimate: a cell's fixed costs need not speed up).
- **One cell at a time** (RUNBOOK "Traps on this machine": on this layout two cells over-fill the card). There is no
  pair mode.
- **Machine gates, before every launch** (the driver waits 60 s and checks again; a failed check counts as busy; the
  waits are not GPU time):
  - the GPU is free: `nvidia-smi dmon -s um -c 10`, median sm at most 30% and fb at most 2,000 MB;
  - the commit charge is under 55 GB (D-087's launch line: one cell needs about 19 GB);
  - C: has at least 10 GB free;
  - the lead keeps the machine within two agents running TensorFlow (RUNBOOK), this driver's cell counting as one.
- **While a cell runs:** C: is read every 15 s. Below 5 GB free, the driver kills the cell's process tree, records it
  and stops (RUNBOOK "Traps on this machine").
- **The window.**
  - The driver takes `--not-after`, the end of the GPU window that the lead grants. No launch may have a projected end
    past it.
  - A lock file `logs/GPU_JOB.lock` marks the job. One GPU job: this driver. The owner's other project is never
    touched.
- **Failures.**
  - A cell that failed in the machine is re-run once, alone, and both launches count. Machine failures are a
    MemoryError or a commit-limit signature, a GPU out-of-memory error, no `result.json`, or a kill by the C: guard.
  - A manual stop is recorded as `manual_stop` with its reason, never as a machine failure (qa-deep on NT-356). It is
    re-run once only when its reason is a machine condition; otherwise it is a finding.
  - Any other failure is a finding: recorded, not re-run. That includes a preflight block of a stress cell; the other
    cell of its condition still runs.
  - Two failures in a row of one item stop the driver for the experimenter.

## Readings of D-082, D-070 and D-048

- **D-082 (deterministic arms in verdict studies) does not apply.** A verdict study is a stage-3 confirmation or an A/B
  judged by the paired comparator. This study calibrates and tests a monitor threshold on the population it will
  watch: fast-path runs (the default, every screen and every sweep).
  - Deterministic cells would be another population (NT-373's clause).
  - They would also cost about +47.5% per step (lr_range_v3 F4), which would leave about 7 held-out cells within the
    cap instead of about 13.
  - The stress-twin comparisons are descriptive, so their run-to-run noise is stated, not removed.
  - No deterministic pilot is needed: NT-356's pilot showed that the probe changes no trained number (bit for bit at
    `PROBE_EVERY` 50), and the gate changes nothing that trains.
- **D-070 (3 seeds per judgement fold) does not apply.** There are no arms and no verdict between them. The unit is a
  window with one cell, because the budget is stated per new run on a new window. Seeds on one window would be
  correlated trials of that window.
- **D-048 (tiny first).** The question is a false-alarm rate on the layout whose thresholds these are. On this layout
  the transient lasts about 125 Adam steps at LR 1e-3. A screen trial (under 30 seconds, a few epochs on a 6-hour block)
  trains far fewer steps on another layout. The gate's logic is tested on the CPU by the gate item's tests and by the
  replay of stored cells (Order 4). Only the held-out rate and the stress behaviour need the GPU.

## Deviations

- Nothing in this SPEC changes after the first GPU cell.
- Before the calibration, an addendum committed alone may adapt the gate's implementation details to the merged code
  ("The gate item"). The rule's meaning cannot change.
- After v6 is frozen, a defect in v6 or in the gate is recorded and goes to a new file (v7) under a new SPEC. v6 is
  never edited (D-064).
- Machine re-runs and the budget's cut of the held-out list are not deviations; they are reported.
- Any other departure is reported in the REPORT with its reason and its effect on the numbers.

## What this cannot show

- **Held-out rates.** With 0 fires on m = 12-22 held-out cells, rates above 15-27% are excluded (95%), not rates above
  5% (power table).
- **The stated budget assumes exchangeable windows of one year** (2025-10 to 2026-10). Each fresh window shares about
  25 of its 30 training days with a neighbouring grid's window, some of them calibration windows.
- **Other settings.**
  - `PROBE_EVERY` and LR values other than 10 and 5e-4: two windows each, no rate.
  - Main LRs of 2.5e-4 and below: in effect never judged within 14 epochs (the gate's arithmetic above).
  - Other layouts: the gate applies, but the thresholds there stay v2's placeholders.
  - Other networks; the deterministic path.
- **A delay.** A defect is not seen by `grad_share_*` before the clock reaches 0.125: the end of epoch index 3 at the
  default LR, four epochs of about 40 s each after the run's setup in the slow regime (NT-356's cells). The preflight
  census and the value-share detectors still see the weights at the start.
- **Sensitivity** to defects other than a loss weight or a dead core path.
- **The clock model.** The share as a function of the summed LR is a model. The stress cells test it on four windows,
  not in general.

## The honest design, and what fits

- **To state "at most 5%"** at 95% one-sided with 0 fires, the held-out set needs m >= 59 healthy cells on new windows
  (72 for a two-sided interval; 93 if one fire is to be allowed).
  - A test with power 0.8 needs m = 52 against a true rate of 15% (three times the budget), m = 27 against 20% and
    m = 14 against 30%. Against 10% it needs m = 169.
- **Its GPU time:** 59 x 540 s, about 8.9 GPU-hours in the slow regime, or about 5.9 at the fast regime's speed (an
  estimate). That is over the 3-hour cap, which needs the owner.
- **Its windows:** the stored year has 22 fresh windows on the existing grids. More would need either new grid offsets,
  whose windows share about 27-28 of 30 days with existing ones (so they are not independent trials), or the long
  Binance history of STATUS question B (about eight years, so 90-odd non-overlapping 30-day training blocks).
- **So this SPEC runs what fits:** m about 12-14 in the slow regime, up to 22 in the fast one, within 3 GPU-hours. It
  catches a gross miss, as v5's m = 3 did, with a narrower interval. A statement at 5% waits for question B and an
  owner budget.

## Deliverables

- This SPEC, alone.
- `nt356_shares.py` with `nt356_shares.json` and `nt356_shares.txt`; `power.py` with `power.txt`; `heldout_order.py` with
  `heldout_order.txt`. These are CPU-only, with no TensorFlow, and reproduce this SPEC's numbers. They are committed
  after this SPEC.
- The gate item: the lead's, on its own branch.
- The scenario files `configs/scenarios/monitor_v6_*.yaml`, `make_cell_specs.py`, `cell_specs/`, `order.json`,
  `driver.py`, `machine.py`, `study_lib.py`, `calibrate_v6.py` and `analyze_v6.py`, each committed before its first use.
- `configs/monitor_thresholds_v6.yaml`, committed alone, with `thresholds_v6.sha256` and `calibration/`.
- `cells_wall.tsv`, `driver_log.txt`, the cells' light files (NT-010), `analysis/` and `REPORT.md` against this SPEC.

## Appendix: the grids and the fresh windows

The grids are NT-356's, all at 44,553-minute spacing; `FOLD_STARTS` index 0 is fold -10 and index 9 is the lockbox
(2026-07-22T20:12, never run).

| grid | fold -10 training block starts | stored scenario that defines it | seed | legitimate folds | fresh here |
|---|---|---|---|---|---|
| B | 2025-10-17T09:15 | `monitor_v2_noprobe` | 0 | -10..-2 | -9, -8, -3 |
| H1 | 2025-10-22T13:01 | `monitor_oos_v1_bt_h1` | 11 | -10..-2 | -9, -8, -7, -5, -4, -3, -2 |
| A | 2025-10-27T16:46 | `funnel_night_v1_screen` | 0 | -10..-2 | -7, -5, -4 |
| H2 | 2025-11-01T20:32 | `monitor_oos_v1_bt_h2` | 12 | -10..-6 | -10, -9, -7, -6 |
| B' | 2025-11-07T00:17 | `funnel_night_v1_confirm` | 0 | -10..-6 | -10, -9, -8, -7, -6 |

- **Legitimate** means that the fold's OOS block is a tile already used (fold audit). H2 and B' stop at fold -6 because
  B'(5)..B'(8) are never scored.
- **Fresh** means that no probe-on cell was run on the window. The probe-off cells of these windows never evaluated
  `grad_share_*`.
