# monitor_v2: SPEC (fixed 2026-12-03 ~20:45 local, before any GPU time)

NT-333, criteria 1 to 3. Criterion 4 (v1's test and text gaps) and every code change are an implementer's. Decisions:
D-074 (thresholds are pre-registered files calibrated on runs, as D-064), D-077 (`experimenter-maths`), D-080 (tonight's
GPU; this item keeps its 3-GPU-hour cap). The runs use the code of `remediation/plan` 130e449b: branch `nt-333-exp` changes
no file under `src/`; the run ids carry the sha of the commit that adds the scenario file.

## Why

- v1 (`configs/monitor_thresholds_v1.yaml`, sha256 98abc364...6cd5a, frozen) was calibrated on 166 stored runs: 97
  control-like and 69 with any hygiene switch on. Only 24 of the 69 are the full D-073 bundle, the default network since
  NT-323.
- Replayed on its own calibration runs, two soft detectors exceed the stated 5% on the hygiene runs: `gap_growth` fires
  on 7 of 69 (10.1%) and `val_far_below_baseline` on 6 of 69 (8.7%)
  (`runs/impl_logs/nt-327/calibration/false_alarm_rates_replayed.md`).
- No stored run carried the gradient probe, so `grad_share_low` and `grad_share_high` have structural values only (1e-4
  and 0.95).
- The output-probe detectors (`p_up_constant`, `sigma_collapse`, `sigma_explode`, `gru_saturation`) and the step
  detectors (`loss_spike`, `divergence`) were calibrated on 9 tiny CPU trainings on synthetic bars, with one-batch loss
  windows (`every_steps` 1). Live runs use 10-batch windows.

## The runs (criterion 1)

- **Scenario** `configs/scenarios/monitor_v2.yaml`, run by the engine, one cell per process (`scenario run --max-cells 1`)
  into this worktree's store (`D:/Разобрать/nt/nt_exp_333/runs`):
  - **network:** the default since NT-323, `configs/default.yaml` with no network override (D-073's six values);
  - **gradient probe on in every cell:** `PROBE_GRADIENTS: true`, `PROBE_EVERY: 50` (the Config default cadence);
  - **layout:** the Binance timed layout of acc_recheck_binance and funnel_night_v1. The data are BTCUSDT 1-minute bars of
    2025-10-01..2026-10-12. Train 30 days, val and cal 30,000 bars each, OOS 14,851 bars, purge gap 80. Batch 1024 (43
    steps per epoch), at most 14 epochs with `EARLY` 6, `SHUFFLE_BUFFER` 0. Horizons 10/15/20 bars, 60-bar window;
  - **folds:** acc_recheck_binance's original fold starts, 30.9 days apart. The 9 dev folds run in the order -10, -6,
    -2, -8, -4, -9, -5, -3, -7, so that a stop by the budget rule still spans the year. Fold -1, the engine's test fold,
    is not run;
  - **seeds:** 0 and 1, inside each fold. 18 cells.
- **Why this layout:**
  - the hygiene bundle was confirmed on it (D-073), and the project's latest experiments use it;
  - 24 stored hygiene cells of funnel_night_v1 on the same layout serve as a held-out check (other fold starts, other
    seeds; "Replay" below);
  - it is a micro layout in D-041's sense (minutes per run). The screen cannot be used: it runs no monitor and writes no
    `metrics.jsonl` (criterion 3 below).
- **Why the probe in every cell.** The probe forwards with `training=False`, restores the mask counters and draws no random
  numbers. A probe-on run therefore trains as the probe-off run does; NT-332's test holds this bitwise on the CPU, with
  `val_loss` within 4 ULP. So all 18 cells calibrate every detector, and `grad_share_*` gets 18 runs instead of a part.
- The live monitor in these cells runs v1, the trainer's default file. A v1 hard alarm stops a cell. Such a cell is not
  healthy (below) and is reported.

## Cost and budget

- **Measured, probe off.** funnel_night_v1_confirm's 15 hygiene cells (the same layout and network) took 96.2 minutes from
  the first launch to the last cell's end. That is 6.41 minutes per cell, with the process start, data, calibration pass,
  training and scoring (`runs/experiments/funnel_night_v1/driver_stage3.log`). In all 24 stored hygiene cells of
  funnel_night_v1, training alone took 192-327 s (median 220 s) over 8-9 epochs at 0.43-0.66 s/step (their
  `status.json`).
- **Not measured: the probe's GPU cost.** On the CPU the first probe step builds its graph (about 50 s), and a later one
  takes about 1.4 s on the tiny cell (NT-340). Here the probe fires on every 50th step: 6-7 times in a cell of 344-387
  steps, never in epoch 1 or 8. Estimate: 1 to 3 minutes more per cell, so 7.5-9.5 minutes per cell and 2.3-2.9 GPU-hours
  for 18 cells. The first cell measures it.
- **Cap and budget rule (fixed now).** The cap is 3.0 GPU-hours for the item (OPERATING_MODEL; D-080 does not lift it).
  - GPU time is the wall time of each cell's process, launch to exit (`runs/experiments/monitor_v2/cells_wall.tsv`).
  - The driver (`runs/experiments/monitor_v2/run_cells.sh`) launches the next cell only if the time used so far plus the
    longest cell so far is at most 2.85 hours. A stop by this rule is recorded with the cells it left out.
  - The driver stops at a cell that does not end `done`, so that the failure is looked at before more GPU time is spent.
- **If the probe fails on the GPU** (the first cell errors or runs out of memory in the probe), the remaining cells run
  with the probe off. That is `configs/scenarios/monitor_v2_noprobe.yaml`: the same layout, folds, seeds and order, with
  `PROBE_GRADIENTS: false`. `grad_share_*` then keeps v1's structural values in v2, and the failure is filed.
- **The machine.**
  - One GPU job at a time.
  - Before each cell, the RUNBOOK check: `nvidia-smi dmon -s um -c 10`, median sm at most 30% and fb at most 2,000 MB.
    The driver waits while it fails. The owner's other project is never touched.
  - No new cell after 07:30 local.
  - Other agents run CPU test suites tonight. These runs are not timing runs: the load only lengthens them, inside the
    budget rule.

## A healthy run (fixed now)

A cell of the scenario is in the calibration set when all of these hold:

1. its `result.json` says `done`: no error, no hard alarm, scored;
2. v1's rule on its `metrics.jsonl` (`calibrate_monitor.is_healthy`): every loss and val_loss finite; no non-finite
   gradient step; no masked loss term counted; NT-037's health fields present;
3. its monitor wrote `monitor.json` (with v1's sha256), `steps.jsonl` and `probe.jsonl`, and neither file records a
   non-finite value (their `nonfinite` field).

Nothing else is required. A weak run, an overfitting run or a run with v1 soft alarms is healthy, as in v1 ("nothing known
wrong"). The hygiene default overfits early: in funnel_night_v1 its best epoch was 2-3 and early stopping ended it at 8-9.
v2 therefore calibrates the alarms to the default network's normal behaviour. `gap_growth` and `val_far_below_baseline`
then flag only what goes beyond it.

## Calibration (criterion 2)

v1's rules, by v1's code (`scripts/calibrate_monitor.py`, unchanged), on the healthy cells only.

- **Epoch detectors read from `metrics.jsonl`:** `loss_flat`, `loss_growth`, `oscillation_clipped`, `grad_share_low`,
  `grad_share_high`, `value_share_low`, `value_share_high`, `p_up_collapsed`, `periods_at_bounds`, `lambda_at_clamp`,
  `gap_growth`, `val_far_below_baseline`. The script's `replay`, `run_statistic` and `derive` apply:
  - a run's statistic is its worst epoch value;
  - a soft threshold is the order statistic with at most floor(0.05 n) runs beyond it, made stricter by the script's
    structural bound where it has one;
  - the hard `loss_growth` is 1.5 times the worst value, the stricter of that and 2;
  - `grad_share_*` has no structural bound in the script: v1's 1e-4 and 0.95 are its fallback when no run carries the
    probe. With values, it gets the bare order statistic.
- **The output-probe and step detectors:** `p_up_constant`, `sigma_collapse`, `sigma_explode` and `gru_saturation`, and
  `loss_spike` and `divergence`. The script's `tiny_rule` applies, fed with the healthy cells' own values instead of tiny
  CPU trainings:
  - every epoch's statistics from `probe.jsonl`: the very numbers the live monitor evaluated;
  - the step ratios from replaying `steps.jsonl`'s 10-batch window losses through the monitor's `MonitorCore`, as
    `--tiny` records them.

  The rules are v1's:

  | detector | rule |
  |---|---|
  | `p_up_constant`, `sigma_collapse` (lt) | a tenth of the smallest healthy value |
  | `sigma_explode` (gt) | ten times the largest healthy value |
  | `gru_saturation` (gt) | 1.25 times the largest healthy value, at least 0.9 |
  | `loss_spike` (gt) | ten times the largest healthy window ratio, at least 4 |
  | `divergence` (gt, hard) | ten times the largest healthy ratio to the starting level, at least 20 |

  These keep v1's intent for these detectors: they fire only when the phenomenon is plainly present. The bare order
  statistic does not fit them: the script defines no structural bound for them, and with n about 18 (k = 0) it would put
  each threshold at the healthy extreme. For example, if no healthy cell saturates more than 1% of the Bi-GRU's outputs,
  a GRU "saturation" alarm would fire at 1%. As information, the REPORT gives the bare order statistic beside each.
- **Rounding** outward to 4 significant digits; severities, operators and params as v1 (the script's `build_yaml`).
- **Mechanics.** `runs/experiments/monitor_v2/calibrate_v2.py` (committed before its first use):
  - builds the healthy list;
  - writes the probe and step values in the script's `--tiny-json` format;
  - calls the script's functions on the list. The script's `main()` reads every `metrics.jsonl` under one root, failed
    cells included. When every cell is healthy, the driver also runs the CLI on the scenario directory and checks that
    both give the same thresholds;
  - the script's `build_yaml` writes "v1" into the header and `version: 1`. The driver replaces those comment lines, the
    rule wording that names tiny runs, and the version. Each substitution is checked; nothing in the `detectors:` block
    changes.
- **The file** `configs/monitor_thresholds_v2.yaml` is written once and committed alone. Its sha256 (of the LF bytes, as
  `load_thresholds` hashes) goes into the commit message, `runs/experiments/monitor_v2/thresholds_v2.sha256` and the
  REPORT. It is frozen from then on (D-064); a change is a v3.
- v1 stays as it is. Which file the trainer loads by default is not this item's: it is an implementer's change after the
  lead decides.

## Replay against the file (fixed now)

1. **In sample, every detector.** Each healthy cell is replayed through `MonitorCore` with the v2 file as written:
   - `steps.jsonl`'s window losses through the step detectors;
   - every epoch row through the epoch detectors. The row is `metrics.jsonl` merged with that epoch's `probe.jsonl`
     statistics: the row the live monitor built.

   The script's own `verify_file` runs too (epoch detectors from `metrics.jsonl`). **Pass:** every soft detector fires on
   at most floor(0.05 n) runs, and no hard detector fires on any. A failure means the derivation is wrong: stop, and no
   file is committed.
2. **Held out.** The 24 stored hygiene cells of funnel_night_v1 (stage 2, 9 cells; stage 3, 15 cells; ids in the
   appendix). They are healthy by rule 2, on the same layout and network, with other fold starts and seeds, and were
   trained before the monitor existed. Their `metrics.jsonl` is replayed against v2 and v1 (epoch detectors only; they
   have no probe or step files). Each rate gets its 95% Clopper-Pearson interval. 24 runs detect only a gross miss: 0 of
   24 has an upper bound of 14%.
3. **Information.** Every healthy stored run under `D:/Разобрать/nt/neural_trade/runs` (v1's calibration set and the
   runs stored since) is replayed against v2 by population, to show v2 outside its population.

## Diagnostics (information; none changes a threshold)

- **The expected rate on a new run.** With n healthy runs and k = floor(0.05 n), a soft order-statistic threshold fires on
  a new run of the same population with probability (k + 1)/(n + 1): 1/19 = 5.3% at n = 18 (k = 0). Runs on one fold share
  its data, so for a new fold the rate lies between 1/19 and 1/10 (9 folds).
- **Leave one fold out.** For each fold, thresholds are derived by the same functions from the other 8 folds' runs, and
  the fires on its own runs are counted. The sum over the 9 folds is reported per detector. A detector whose rate here
  exceeds 10% is flagged in the REPORT: its 5% is then not supported on new folds.
- **v1 on the new runs:**
  - the live `alarms.jsonl` of each cell: v1's real false-alarm rate on the default network, every detector;
  - the replay of v1 through the same merged rows, which must reproduce the live alarms. This checks the replay. If it
    does not reproduce them, the in-sample replay of the affected detectors is reported as unverified.
- **Probe cost:** each cell's epoch seconds with and without a probe step, and the cell walls.

## Criterion 3: should the screen carry the monitor?

Not as it is, and not with v2's thresholds:

1. **A screen trial is too short for most detectors.** example_6h trains 2 epochs of 360 windows at batch 64-256, so 2-6
   steps per epoch and 4-12 in all. `loss_flat` needs 3 epochs, `gap_growth` 4 and `oscillation_clipped` 5. The step
   detectors read 10-batch windows: `divergence` evaluates from the 6th window (batch 60), `loss_spike` from the 9th
   (batch 90).
2. **The thresholds do not transfer.** v2 is calibrated on 30-day blocks with 43 steps per epoch and 8-14 epochs, v1 on
   stored runs of a similar size. On a 6-hour block the loss, the gap and the probe statistics live on other scales, so
   the false-alarm rate there is unknown.
3. **The screen's rules already cover what the monitor could judge in 2 epochs:** non-finite values (`finite`,
   `max_nonfinite_grad_steps`), clipping (`max_clipped_share`), no loss drop (`min_train_loss_drop`), a dominant term
   (`max_term_share`).
4. **Cost.** The monitor compiles a probe model for each training run. The screen's reused-graph trials (NT-092) would pay
   that for every trial.

What the screen lacks and the monitor has: the output statistics (the spread of P(up), sigma against the target's spread,
GRU saturation). A screen rule on them needs its own thresholds, calibrated on a screen campaign. Proposed backlog item,
an implementer's: the screen's row records those statistics once at each trial's end; a later screen campaign calibrates
rules for them.

## What this cannot calibrate (stated now)

- **The hard detectors' sensitivity.** Their margins (10 times, 1.5 times, structural bounds) are rules, and no failing
  run is in the set. Whether each fires on its fault is NT-327's injected-fault tests.
- **Degenerate healthy statistics.** A detector whose healthy statistic is constant (in v1, `oscillation_clipped` and
  `lambda_at_clamp` were 0 on every run) keeps its structural bound.
- **Other layouts:** notebook 01's reference setup (the bundled file, batch 256, 119 steps per epoch), the long file, and
  the stability harness's tiny profiles. The stored-run replay shows the epoch detectors there; the probe and step
  detectors are not checked there.
- **`grad_share_*` at `PROBE_EVERY` 50 only** (one probe step per epoch here). A smaller `PROBE_EVERY` averages more steps
  per epoch, so its worst epoch is less extreme and v2 fires less often. A larger one leaves epochs unprobed.

## Deliverables

- The cells' light files (NT-010) under `runs/scenarios/monitor_v2/` in this worktree, committed by path. The heavy files
  stay ignored, in this worktree's `runs/` until the lead moves them.
- `configs/monitor_thresholds_v2.yaml` in its own commit; `runs/experiments/monitor_v2/thresholds_v2.sha256`; the
  `calibration/` outputs; `REPORT.md` against this SPEC; RUNBOOK "Training monitor" names v2 beside v1.
- Nothing in this SPEC changes after the first GPU cell. A deviation goes into the REPORT with its reason.

## Appendix: the held-out cells (funnel_night_v1, hygiene variant, code 006d0d20)

In `D:/Разобрать/nt/neural_trade/runs/scenarios/`:

- `funnel_night_v1_screen/`, set A, seed 0:
  - `20261201T175919Z-006d0d20-6c1f435d-hygiene__f-10__s0-7613b1`
  - `20261201T180348Z-006d0d20-243bd07e-hygiene__f-9__s0-7613b1`
  - `20261201T180816Z-006d0d20-414b0390-hygiene__f-8__s0-7613b1`
  - `20261201T181243Z-006d0d20-5baaf598-hygiene__f-7__s0-7613b1`
  - `20261201T181729Z-006d0d20-fd0a0406-hygiene__f-6__s0-7613b1`
  - `20261201T182155Z-006d0d20-b19716fd-hygiene__f-5__s0-7613b1`
  - `20261201T182622Z-006d0d20-d99ca4ae-hygiene__f-4__s0-7613b1`
  - `20261201T183050Z-006d0d20-d7b8fbeb-hygiene__f-3__s0-7613b1`
  - `20261201T183518Z-006d0d20-5c44e35f-hygiene__f-2__s0-7613b1`
- `funnel_night_v1_confirm/`, set B, seeds 0-2:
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
