# monitor_v5: SPEC (NT-356; fixed 2026-12-08 before any GPU time and before any probe-on cell of this study exists)

NT-356's criteria: (1) a SPEC, committed alone before any GPU time, names the probe-on cells of the default network
within 3 GPU-hours and states the probe's measured GPU cost; (2) the next thresholds file (v5, D-083) is v2 plus
`grad_share_*` calibrated on those cells, frozen alone (D-064) and replayed against them; v1-v4 stay; (3) out of sample,
on cells no calibration used, the false-alarm rate with its interval and its limits; (4) per term, the gradient-norm
share and the cosine with the total per epoch (median and range), with the value share beside it. Decisions: D-064,
D-074 reading 3, D-081, D-082, D-083 (R_W; v5 is the next file), D-087 (tonight's GPU), D-020 (no test block for a
choice). Role: `experimenter-maths` (D-077).

- **Code.** Worktree `D:/Разобрать/nt/nt_exp_356`, branch `nt-356` from `remediation/plan` 4f2e646a. The branch changes
  nothing under `src/` or `tests/`. Every cell runs with `PYTHONPATH` set to this worktree's `src`.
- **Order.** This SPEC is committed alone. Then the scenario files, the driver and the analysis scripts, before their
  first use. Then the GPU cells. `configs/monitor_thresholds_v5.yaml` is written by `calibrate_v5.py` from the
  calibration cells only and committed alone before any held-out cell is read. Then the held-out analysis and the
  REPORT. v5 is not made the trainer's default here; that is the lead's later decision.

## What is known

1. **v1-v4 have no calibrated `grad_share_*`.** v1's 1e-4 (`grad_share_low`) and 0.95 (`grad_share_high`) are
   structural placeholders (`calibrate_monitor.FIXED`), copied into v2-v4, because no stored run carried the gradient
   probe and the probe could not train on the GPU until NT-354.
2. **The detectors (unchanged code, `training/monitor.py`).** Both read the probe's `trunk` group
   (`params: {"group": "trunk"}`) from the epoch row.
   - `grad_share_low` (lt): the smallest trunk share `probe_grad_share_<t>_trunk` over the core terms point, dir, crps
     and nll whose weight is above 0.
   - `grad_share_high` (gt): the largest trunk share over all 17 terms.
   - A share is a term's gradient norm over the sum of the 17 terms' norms in the group, at a probed step. The epoch
     value is the mean over that epoch's probed steps. An epoch with no probed step logs 0 for every share and is not
     evaluated.
   - At `PROBE_EVERY` 50 on this layout (43 steps per epoch) a probe falls at steps 50, 100, 150, ..., so every epoch has
     exactly one probed step except epoch indices 0 and 7.
3. **The probe's GPU cost, measured (NT-354 repair round 2, `runs/experiments/nt354_gpu_r2/REPORT.md`).** This is the
   pilot the criterion asks for. One probe-on cell and one probe-off cell, this layout, fold -10 of grid B, seed 0, 4
   epochs, fast path, CPU at 91% (indicative):
   - a probed step takes about 8-10 s, the first one including the probe branch's graph build;
   - unprobed steps are within the noise of probe-off;
   - `sec_per_step` (status.json) 0.983 probe on against 0.655 probe off;
   - cell walls 6.8 and 6.3 minutes; GPU memory peak 9,970 MiB in both cells.
   This study re-measures the cost in its own pilot (below, deterministic and serial) and in every cell.
4. **What the author saw before fixing this SPEC.** That NT-354 cell's shares (`metrics.jsonl`; 3 probed epochs). Trunk
   group: the smallest core share is dir's, 0.0121, 0.0133 and 0.0752 at steps 50, 100 and 150; the largest share of any
   term is 0.245, 0.248 and 0.311. No other probe-on cell of the default network on the GPU exists. That cell is not used
   for any number below.
5. **The machine.** The slow regime of NT-415 holds (PCIe gen 1 x8 read at 21:00): epochs take about 1.5x a fast-regime
   epoch. No timing here is a D-018 measurement.

## Population (fixed now)

- **The population of v5's calibrated thresholds:** probe-on runs (`PROBE_GRADIENTS: true`, `PROBE_EVERY: 50`, the
  Config default cadence) of the default network (configs/default.yaml, the D-073 bundle, no network override) on the
  Binance timed layout (v3's `binance_timed` layout: train 43,200, val and cal 30,000, OOS 14,851 minutes; batch 1024;
  `SHUFFLE_BUFFER: 0`; at most 14 epochs; early stopping and the LR schedule at their defaults), on the fast cuDNN path
  (no `DETERMINISTIC_GRU`, D-082: this is not a verdict study).
- **Their own population, by rule.** NT-356's clause from QA of NT-373: cells on the fast path count as their own
  population. So `grad_share_*` are calibrated and judged on probe-on cells only, and no probe-on cell of this study is
  pooled with probe-off cells for any detector. Only probe-on runs evaluate `grad_share_*` at all.
- **The pilot (NT-373's clause)** still runs, first: whether a probe-on run trains the probe-off numbers on the GPU in
  deterministic mode. Its outcome is information. It changes no threshold and no label of the fast-path cells.
- **A paired comparison** (below) says whether the fast-path probe-on cells train like the stored probe-off cells of the
  same window and seed. Its outcome sets only the label of criterion 4's tables.

## Structural bounds (new; fixed now, before any cell of this study)

The rule below takes the stricter of a data-driven threshold and a structural bound, as v1 does for its epoch
detectors. A bound is where the named phenomenon is plainly present, so that an alarm means what its text says.

- **`grad_share_high` (one term dominates the trunk gradient): 0.5.** A share above 0.5 means that the term's gradient
  norm exceeds the sum of the other 16 terms' norms. Then, by the triangle inequality, the other terms together cannot
  cancel it: the sum of the 17 terms' gradients is that term's gradient plus a vector shorter than it, so their cosine
  is positive. Below 0.5 the other terms can outweigh it, so no alarm may fire there.
- **`grad_share_low` (a core term carries almost none of the trunk gradient): 0.01.** Under 1% of the summed term
  norms, the same 1% as `value_share_low`'s bound on the weighted loss (`calibrate_monitor.STRUCTURAL`).
- v1's 1e-4 and 0.95 were not bounds of this kind: they were the values used when no run carried the probe. They stay as
  v5's top-level values (below).

## The rule (criterion 2): R_W with the bounds

NT-370's rule R_W (`runs/experiments/monitor_oos_v1/SPEC.md`, "The rule for k at small n"; D-083), applied to both
detectors on the calibration cells:

1. **Statistics.** A cell's statistic is v1's: its worst evaluated epoch (the smallest value for `grad_share_low`, the
   largest for `grad_share_high`). A window is one training block (grid, fold). Each calibration window has one cell, so
   a window's statistic is its cell's.
2. **k.** With W healthy calibration windows that evaluate the detector, k = floor(0.05 (W + 1)) - 1.
3. **Threshold.** The (k + 1)-th most extreme window statistic; when k < 0 (W below 19), the most extreme one. Then the
   stricter of it and the bound: the smaller of it and 0.01 for `grad_share_low`, the larger of it and 0.5 for
   `grad_share_high`. Then rounded outward to 4 significant digits (`calibrate_monitor.round_outward`).
4. **Stated budget.** With exchangeable windows, a new run on a new window fires with expected probability at most
   (max(k, 0) + 1)/(W + 1). That is at most 5% from W = 19. Below W = 19 the budget is restated as 1/(W + 1), with the
   5%-95% range of Beta(1, W). When the bound binds, the rate is lower still, and the REPORT says so.
5. **Not used:** v1's run-level k = floor(0.05 n), which NT-370 showed to be above 5% out of sample for most n; a
   margin rule (a tenth of the smallest value), because these are epoch detectors with a 5% budget, not output-probe
   detectors that fire only on a plain fault.

## v5 (the only new file)

- **v5 = v2 plus calibrated `grad_share_*` on the Binance timed layout.** Written by `calibrate_v5.py` from v2's text:
  1. a new header (the rule, the cells, the numbers) and `version: 5`;
  2. a `layouts:` block that holds v3's `binance_timed` entry byte for byte, and no other layout;
  3. `grad_share_low` and `grad_share_high` each gain `layout_thresholds: {"binance_timed": <threshold>}`; their
     top-level thresholds stay v2's 1e-4 and 0.95, and their params stay v2's;
  4. nothing else changes. Each substitution is checked, and a diff against v2 must show only these lines.
- **What it means.** On the Binance timed layout `grad_share_*` use the calibrated values. On any other layout, a run
  matches no layout and v5 behaves exactly as v2. Every other detector is v2's everywhere. v3's and v4's per-layout
  overfitting values are not in v5: they stay opt-in (D-083).
- **Frozen alone**, before any held-out cell is read. Its sha256 of the LF bytes, as `load_thresholds` hashes it, goes
  into the commit message, `thresholds_v5.sha256` and the REPORT. v1-v4 stay as they are. Registering `v5` by name, and
  any default, are an implementer's item and the lead's decision. Until then a run selects it by path.

## The cells

Every cell: the Binance file `D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`, the layout above,
`MONITOR_MODE: soft` (every alarm recorded, none stops a run; the monitor changes no trained number), the default
monitor file v2, one cell per process (`scenario run <per-cell spec> --store D:/Разобрать/nt/nt_exp_356/runs
--max-cells 1`). Windows are named grid:fold. The grids are the stored ones (start times in the appendix). Fold -1, the
engine's test fold and the lockbox, is never run.

**Phase P, the pilot (NT-373's clause), 2 cells, serial and alone on the GPU.** Window B:-10, seed 0,
`DETERMINISTIC_GRU: true`, `EPOCHS: 3` (probed steps 50 and 100), everything else as the population. `det_off`
(`PROBE_GRADIENTS: false`) first, then `det_on` (`PROBE_GRADIENTS: true`, `PROBE_EVERY: 50`).

**Phase I, injected defects, 2 cells, launched together** (the test of two cells in parallel, below). Window B:-10, seed
0, fast path, probe on, `EPOCHS: 3`, `PREFLIGHT: warn` (so that the census cannot stop a deliberately broken run):
- `nll_x1000`: `LAMBDA_NLL_OUTER: 1000`;
- `dir_x0001`: `LAMBDA_DIR_OUTER: 0.001`.
The outer multipliers are not rescaled by the loss-weight calibration pass (`CALIB_OUTER` false).

**Phase C, calibration, 19 windows, one cell each:** grid B folds -10..-2 (seed 0), grid A folds -10..-2 (seed 0), grid
B' fold -10 (seed 0).

**Phase H, held out, 14 windows, one cell each:** grid H1 folds -10..-2 (seed 11), grid H2 folds -10..-6 (seed 12).
- No calibration window is held out, and no held-out window is calibrated on.
- H1 and H2 lie between calibration grids. Each held-out training block shares about 25 of its 30 days with a
  calibration window's (NT-370), so the held-out rate may sit closer to the in-sample rate than a new year's would.

**Every OOS block these cells score is a tile already used** (`runs/experiments/nt107_nt395_s2/fold_audit.txt`): B(k),
A(k), B'(0), and H1(k) = second half of B(k) + first half of A(k), H2(k) = second half of A(k) + first half of B'(k)
for k = 0..4. The five never-scored blocks (B'(-1), B'(5)..B'(8)) and the lockbox B(9) are untouched. The engine scores
each cell's OOS block, and no analysis here reads that score, `eval_report_*` or the stored predictions: the analysis
reads `metrics.jsonl`, `probe.jsonl`, `steps.jsonl`, `alarms.jsonl`, `monitor.json`, `status.json`, `result.json` and,
for the pilot, `weights.h5`.

**The order of phases C and H (fixed now):** three calibration cells, then one held-out cell, repeated:

C: B:-10, A:-6, B:-2, A:-8, B:-4, A:-9, B:-5, A:-3, B:-7, A:-10, B:-6, A:-2, B:-8, A:-4, B:-9, A:-5, B:-3, A:-7, B':-10.
H: H1:-10, H2:-8, H1:-6, H2:-10, H1:-2, H2:-6, H1:-8, H2:-9, H1:-4, H2:-7, H1:-9, H1:-5, H1:-3, H1:-7.

Interleaved as C1 C2 C3 H1 C4 C5 C6 H2 ... C16 C17 C18 H6 C19 H7, then H8..H14. The budget rule decides where the list
ends. A stop leaves W calibration windows and m held-out cells; both are reported. Expected: about 24-26 cells with two
cells in parallel (W 18-19, m 6-7), about 19-20 in series (W 15, m 4-5).

**Healthy (C and H), as NT-370's rule plus the probe:**
1. `result.json` says done; `metrics.jsonl` passes `calibrate_monitor.is_healthy`;
2. the run trained to its protocol's end (early stopping or 14 epochs);
3. `monitor.json` (v2, mode soft), `steps.jsonl` and `probe.jsonl` exist, and no line records a non-finite value;
4. `metrics.jsonl` carries `probe_grad_share_*_trunk` and at least one epoch evaluates the detector.
An alarm never makes a run unhealthy. An unhealthy cell is reported with its reason and leaves the denominators.

## Analysis (fixed now)

1. **Calibration** (`calibrate_v5.py`, CPU, on the healthy C cells only, after the last C cell ends): each detector's
   value at each epoch comes from replaying the cell through `MonitorCore` (the monitor's own detector code), as NT-370's
   `oos_lib.replay` does (each epoch's `steps.jsonl` windows, then the epoch row: `metrics.jsonl` merged with that
   epoch's `probe.jsonl` statistics). Then the rule above, and v5.
2. **In sample.** v5 replayed on every healthy C cell in soft mode. **Pass:** `grad_share_low` and `grad_share_high`
   fire on no C cell. A failure means the derivation is wrong: no file is committed. Every other detector's fires are
   counted as information (they are v2's).
3. **Live check.** v2 replayed on every C, H and I cell in soft mode must reproduce the cell's `alarms.jsonl` (detector,
   severity, epoch, step, value). If it does not, that detector's numbers are reported as unverified.
4. **Held out (criterion 3).** For each detector of v5, m healthy H cells evaluate it and y of them fire. p =
   P(Binomial(m, 0.05) >= y).
   - **Within budget** if p >= 0.05.
   - **Over budget** if p < 0.05. The rate on this layout is then restated as y/m with its Clopper-Pearson 95% interval.
   - Every result carries y/m and that interval. No correction for the number of detectors (it would make "over budget"
     harder to reach: the wrong direction for a false-alarm budget).
   - Power, at 5% one-sided:

     | m | over budget from | power at a true 20% | at 30% | 95% upper bound at 0 fires |
     |---|---|---|---|---|
     | 5 | 2 fires | 0.26 | 0.47 | 52% |
     | 7 | 2 fires | 0.42 | 0.67 | 41% |
     | 10 | 3 fires | 0.32 | 0.62 | 31% |
     | 14 | 3 fires | 0.55 | 0.84 | 23% |

     These cells catch gross misses only. "Within budget" means "not shown to exceed".
   - Information: the predictive tail P(>= y) under BetaBin(m, max(k, 0) + 1, W - max(k, 0)) (windows exchangeable);
     each H cell's worst value against the threshold; every other detector of v5 on the H cells.
5. **Injected defects.**
   - **GPU (phase I). Pass rule:** under v5, `nll_x1000` fires `grad_share_high`, and `dir_x0001` fires
     `grad_share_low`, at some evaluated epoch. A miss is reported as "not shown to fire on that defect".
   - **CPU, exact at the probed step.** Multiplying a term's weight by c multiplies its gradient by c, so at one probed
     step its trunk share becomes c s / (c s + 1 - s), and every other share is divided by (c s + 1 - s). For each
     healthy C and H cell, each core term and each evaluated epoch, this gives the factor at which each detector fires:
     c <= tau (1 - s) / (s (1 - tau)) for `grad_share_low` at threshold tau, c >= theta (1 - s) / (s (1 - theta)) for
     `grad_share_high` at theta. A cell fires at the most lenient factor over its epochs. Reported per term: the median
     and range over cells, for `grad_share_high` also for every non-core term with a non-zero share. **Pass rule:** every
     healthy cell fires `grad_share_low` at c = 0.001 and `grad_share_high` at c = 1000 for each core term. A dead path
     (c = 0) gives a share of 0 and fires `grad_share_low` for any core term by construction. What this does not cover:
     the training that follows such a weight; phase I covers that for two cases.
6. **The pilot (NT-373's clause).** `neural_trade.experiments.stability.same_training` on the two cells' epoch rows, and
   a sha256 over the sorted datasets of each cell's `weights.h5` (NT-312's method). **Outcome:** "identical" if both
   agree, else the first differing key. Information also: `det_off` against NT-312's deterministic runs D1-D3 (same
   window and seed, code 1211d6bd) over the epochs both have.
7. **Paired comparison (sets only criterion 4's label).** Pairs: each healthy C and H cell, and its twin: the stored
   probe-off cell of the same window and seed, network the D-073 bundle, done, trained to its protocol's end (NT-333's
   `monitor_v2_noprobe` for B, `funnel_night_v1_screen` hygiene for A, `funnel_night_v1_confirm` hygiene for B',
   `monitor_oos_v1_bt_h1` and `_h2` for H1 and H2; the latest done cell if there are several). Statistics: the served
   validation loss (`status.json` `weights_val_loss`), the epoch-1 validation loss, the served epoch. Tests: Wilcoxon
   signed-rank, two-sided, on the first two; a sign test on the third. **Label:** any p < 0.05 makes criterion 4 read
   "probe-on runs; they differ from the probe-off twins (the probe or the code since the twins)". Otherwise "probe-on
   runs; no difference from the probe-off twins was detected", with the median paired differences beside NT-312's
   fast-path run-to-run range on window B:-10 (served validation loss 6.5293-6.5334).
8. **Criterion 4.** Over the healthy C and H cells: for each term (17), group (trunk, head, indicator) and epoch index,
   the median, minimum and maximum over the cells that evaluate that epoch of `probe_grad_share_<t>_<g>` and
   `probe_cos_<t>_<g>`, with `probe_value_share_<t>` beside them. Also pooled: each cell's median over its evaluated
   epochs, then the median and range over cells. Written to `criterion4.json` and `criterion4.md`; the REPORT shows the
   trunk group and the core terms.
9. **The probe's cost.** The pilot: `det_on` minus `det_off` epoch seconds, epoch by epoch, and the two
   `sec_per_step`. The fast-path cells: each cell's median seconds of epochs with a probed step minus epochs without
   (epoch 0 excluded, it holds the graph build), labelled indicative when two cells shared the GPU.

## GPU budget and the machine (D-024: 3 GPU-hours for the item; none used before this SPEC)

- **Estimate.**
  - The default network's timed cells in the slow regime: wall 324-548 s, median 382 s, 7-9 epochs
    (`nt107_nt395_s2/cells_wall.tsv`, 21 cells, probe off).
  - The probe adds 6-7 probed steps of 8-10 s: a probe-on cell about 440 s alone (an estimate).
  - Deterministic mode costs +47.5% per step and +75.6% per evaluation (lr_range_v3 F4): a 3-epoch pilot cell about
    300-350 s. A 3-epoch injected cell about 200-250 s.
  - Two cells in parallel: NT-035 measured 1.33x the total throughput at N = 2 on the reference setup (batch 256).
    Here unknown; assumed 1.2x, so a pair takes about 730 s.
  - Total: phase P about 650 s, phase I about 400 s, then about 12 pairs or 19 single cells within the cap.
- **GPU time** is the GPU's occupancy by this study: the union of the intervals during which at least one of its
  processes runs, launch to exit. The sum of the process walls is reported beside it.
- **The cap and the launch rule.** Cap 10,800 s. A launch of one cell or a pair starts only if the occupancy so far plus
  its projection is at most 10,260 s (2.85 h). The projection is the longest pair occupancy so far in pair mode
  (1,000 s before the first), or the longest single-cell wall so far in serial mode (650 s before the first). A stop by
  this rule is recorded with the cells it left out.
- **Two cells in parallel (D-087: at most N = 2).** A timed cell's GPU pool grows to about 9.4 GB of the card's 12 GB
  when it trains alone (NT-415's `gpu_A1.csv`), so a cell launched next to a running one would find too little memory.
  Therefore cells launch only when none of this study's cells runs: in pair mode two at a time, together; in serial mode
  one. Phase I is the test.
  - **Pair mode** for phases C and H if both phase I cells end done with no GPU out-of-memory error.
  - **Serial mode** otherwise, and from any later GPU out-of-memory error on.
  - A pair is two consecutive items of the order above.
- **Machine gates, before every launch** (the driver waits 60 s and checks again; a failed check counts as busy; the
  waits are not GPU time):
  - the GPU is free: `nvidia-smi dmon -s um -c 10`, median sm at most 30% and fb at most 2,000 MB;
  - the commit charge now plus 19 GB per cell to launch is at most 74 GB: under 55 GB for one cell (the lead's gate,
    D-087), under 36 GB for a pair;
  - C: has at least 10 GB free;
  - while a `pytest ... -n` run is on the machine, a single cell only.
  - In pair mode, when a pair fails a gate that a single cell passes, the pair's first item launches alone and its
    second item opens the next launch, so the GPU does not wait.
- **While cells run:** C: is read every 15 s. Below 5 GB free, the driver kills its cells' process trees, records them
  and stops (the machine rule of RUNBOOK "Traps on this machine").
- **Failures.** A cell that failed in the machine (MemoryError and the commit-limit signatures, GPU out of memory, no
  `result.json`) is re-run once, serially; both launches count. Any other failure is a finding: recorded, not re-run.
  Two failures in a row of one item stop the driver for the experimenter.
- **No launch after 08:30 local** (D-087's night ends at 09:00). One GPU job: this driver. The owner's other project is
  never touched. A lock file `logs/GPU_JOB.lock` marks the job.

## What this cannot show

- With 0 fires on the held-out cells, a rate below 23% (m = 14) to 52% (m = 5) at 95% confidence (power above).
- `grad_share_*` on any other layout, batch or `PROBE_EVERY`: v5 keeps v2's placeholders there. A smaller `PROBE_EVERY`
  averages several probed steps per epoch, so its worst epoch is less extreme and v5 would fire less often; a larger one
  leaves more epochs unprobed.
- The deterministic path's shares (one pilot cell only).
- Sensitivity to defects other than a loss weight or a dead core path.
- Data outside 2025-10..2026-10; window exchangeability is assumed (windows of one year overlap), and the held-out cells
  test it only on this year.

## Deliverables

- This SPEC, alone.
- The scenario files `configs/scenarios/monitor_v5_*.yaml`, `make_cell_specs.py` and `cell_specs/`, `driver.py` and
  `machine.py`, `study_lib.py`, `calibrate_v5.py`, `oos_eval.py`, each committed before its first use.
- `cells_wall.tsv`, `driver_log.txt`; the cells' light files (NT-010).
- `configs/monitor_thresholds_v5.yaml`, committed alone, with `thresholds_v5.sha256` and `calibration/`.
- `oos/`, `criterion4.json` and `criterion4.md`; `REPORT.md` against this SPEC.

Nothing above changes after the first GPU cell. A deviation goes into the REPORT with its reason.

## Appendix: the grids (all at 44,553-minute spacing; `FOLD_STARTS` index 0 is fold -10, index 9 is the lockbox)

| grid | fold -10 training block starts | stored scenario that defines it | seed here | role |
|---|---|---|---|---|
| B | 2025-10-17T09:15 | `monitor_v2_noprobe` (NT-333) | 0 | pilot, injected, calibration |
| H1 | 2025-10-22T13:01 | `monitor_oos_v1_bt_h1` (NT-370) | 11 | held out |
| A | 2025-10-27T16:46 | `funnel_night_v1_screen` | 0 | calibration |
| H2 | 2025-11-01T20:32 | `monitor_oos_v1_bt_h2` (NT-370), folds -10..-6 only | 12 | held out |
| B' | 2025-11-07T00:17 | `funnel_night_v1_confirm`, fold -10 only | 0 | calibration |

Each grid's 10th start is 2026-07-22T20:12, the lockbox's, and is never run.
