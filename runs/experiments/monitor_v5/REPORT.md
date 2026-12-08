# monitor_v5: REPORT (NT-356)

Pre-registration: [SPEC.md](SPEC.md), committed alone in 71a9fec7 before any GPU time. Branch `nt-356` from
`remediation/plan` 4f2e646a; nothing under `src/` or `tests/` changed. Role: `experimenter-maths` (D-077). The machine
was in its slow regime throughout (NT-415; PCIe gen 1 x8 read at 21:00 and 23:36), so no timing here is a D-018
measurement.

_Written into this file by the lead from the experimenter's hand-back text (the harness refused the agent's own report
file); the text is the experimenter's._

Commits, in order:
- 71a9fec7: the SPEC, alone.
- 200a7d73: the scenario files, `make_cell_specs.py`, `cell_specs/`, `order.json`, `machine.py` and `driver.py`.
- e316be94: `study_lib.py`, `calibrate_v5.py` and `oos_eval.py`, before their first use.
- 8b33d9d4: `calibrate_v5.py`'s header text (deviation 3).
- 79e19fc2: `configs/monitor_thresholds_v5.yaml`, alone.
- db511d9a: `thresholds_v5.sha256`, `calibration/` and `report_tables.py`.
- 2f34fa9d: the launches' light files, `cells_wall.tsv`, `driver_log.txt`, `oos/`, `criterion4.json` and `criterion4.md`.

## Outcome

- **v5 exists, frozen alone in 79e19fc2.** The sha256 of its LF bytes is
  `44707b23e527cf75276925a2bf7a671f3a58a67eea61c7ea73452491ebdcafcc`, and `load_thresholds` gives the same hash. It is
  v2 plus v3's `binance_timed` layout entry and two per-layout thresholds on that layout:
  - `grad_share_low` 0.003635: the smallest of 12 windows' worst epochs (A:-3, 0.0036357), rounded outward. The 0.01
    bound does not bind. v2 has 1e-4.
  - `grad_share_high` 0.5: the structural bound binds. The largest healthy window was 0.4738 (A:-8). v2 has 0.95.
  - Everything else is v2's, byte for byte. v5 is not registered by name and is not the default.
- **Stated budget:** each detector fires on at most 1/13 = 7.7% of new probe-on runs on new windows (Beta(1, 12)
  5%-95%: 0.4%-22.1%). W is 12, not the 19 that a 5% budget needs.
- **In sample (criterion 2): pass.** Neither detector fires on any of the 12 calibration cells.
- **Held out (criterion 3): within budget, weakly.** There are m = 3 healthy held-out cells, and every v5 detector
  fires on 0 of them (p = 1.000; Clopper-Pearson 95% 0%-70.8%). This rules out only a gross miss.
- **Injected defects: pass.**
  - GPU: `nll_x1000` fires `grad_share_high` (0.998, 0.996), and `dir_x0001` fires `grad_share_low` (1.0e-5, 1.3e-5).
  - CPU: on all 15 healthy cells, every core term fires `grad_share_low` at x0.001 and `grad_share_high` at x1000,
    with wide margins.
- **Pilot (NT-373's clause): identical.** In deterministic mode, probe on and probe off train the same numbers bit for
  bit, with the same served weights as NT-312's three deterministic runs.
- **Paired comparison:** no difference from the probe-off twins was detected (15 pairs). Criterion 4's label is
  therefore "probe-on runs; no difference from the probe-off twins was detected".
- **What the thresholds measure on this network (new).** In 14 of the 15 healthy cells, `grad_share_low` is the
  direction term's trunk share at the first probe (step 50). That share is 0 at step 0 by construction, because the
  deep direction logit's kernel is zero-initialised (D-073). It grows to about a third of the trunk gradient by
  step 300.
- **GPU:** 9,890.5 s of occupancy (2.75 h) of the 3-hour cap; the process walls sum to 10,325.7 s. There were 20
  launches, one at a time after phase I.

## Deviations from the SPEC

1. **Phase I's pair: I stopped one cell by hand.**
   - The two cells launched together at 21:28:16. Each TensorFlow process created its GPU device with a 9,404 MB limit
     (TensorFlow's log): 18,808 MB together, on a card of 12,282 MiB.
   - From 35 s after launch, the card held 11,777-11,938 MiB, and its SM use alternated between 0 and 100%
     (`logs/gpu_group3.csv`, a local file in the worktree).
   - No out-of-memory error was raised. The likely cause is the Windows driver's system-memory fallback (driver
     596.49) over a PCIe link at gen 1 x8. This is not verified.
   - `nll_x1000`'s epoch 0 overlapped its partner throughout and took 232.4 s, against 125.4 s for the same layout
     alone (the re-run). Its epochs 1 and 2 ran alone and took 37.1 and 39.2 s.
   - `dir_x0001` started training at 21:32:41. Its first three batches ended at 124, 142 and 143 s.
   - At 21:35:31, 27 s after its third batch, I stopped it. It was progressing, not stalled; I judged that two cells
     do not fit this layout.
   - The driver recorded `no_result` (exit 15, a machine failure by its rule) and set serial mode, because the SPEC
     allows pair mode only if both phase I cells end done. It then re-ran the cell alone once (SPEC "Failures"). Both
     launches count in the GPU time.
   - Left alone, the cell might have ended done. The SPEC's rule would then have set pair mode for phases C and H, at
     about half speed per cell, with the card's memory over-committed.
   - The SPEC's failure signatures (MemoryError and the commit limit, GPU OOM, no `result.json`) do not cover a pair
     that runs but over-fills the card.
2. **Fewer cells than expected: W = 12 (15 expected in series) and m = 3 (4-5 expected).**
   - The cells took 495-555 s (median 540 s), against the estimated 440 s.
   - Phases P and I took 1,846 s of occupancy, against about 1,050 s.
   - The budget rule stopped the driver at 00:01:07, because 9,890 s of occupancy plus the projected 555 s exceeds
     10,260 s.
   - The 18 items not launched: H:H2:-10, C:B:-8, C:A:-4, C:B:-9, H:H1:-2, C:A:-5, C:B:-3, C:A:-7, H:H2:-6, C:B':-10,
     H:H1:-8, H:H2:-9, H:H1:-4, H:H2:-7, H:H1:-9, H:H1:-5, H:H1:-3 and H:H1:-7.
3. **`calibrate_v5.py`'s header text was corrected after its commit.**
   - The script wrote that the calibration cells lie in `monitor_v5_cal_b`, `monitor_v5_cal_a` and
     `monitor_v5_cal_bp`. B':-10 was never reached, so `monitor_v5_cal_bp` holds no cell.
   - 8b33d9d4 makes the header list the grids and folds actually used.
   - The first output (sha256 f04db3aa...) was never committed; I deleted it and regenerated v5. Both outputs have the
     same thresholds and body and differ only in comment lines.
4. **A dry run of `calibrate_v5.py` at about 23:17,** on the 8 calibration cells done by then, with every output in a
   temp folder that was then deleted.
   - It read no held-out cell and changed nothing; it checked that the script runs on real cells.
   - It is reported because the SPEC places the calibration after the last C cell. No rule or code changed after it,
     except for deviation 3.
5. **Code identity.** `det_off`'s run id carries 200a7d73; every later launch carries e316be94. e316be94 adds only the
   analysis scripts: `git diff 200a7d73 e316be94 -- src configs tests` is empty.
6. **Wall times are read at the driver's 15-s poll,** so each launch's wall, and the occupancy, may be overstated by up
   to 15 s per launch. That is at most 5 minutes in total, on the safe side of the cap.

**Order.**
- v5 was committed at 00:02:34. The held-out cells' monitor values were first read after that, by `oos_eval.py`, which
  refuses to run unless v5 is committed and unchanged.
- I looked at the injected cells' shares during the run, before v5 existed; they enter no threshold.

## Launches

Epochs are `metrics.jsonl`'s 0-based indices. "Trained (served)" is `status.json`'s `epochs_completed` and
`weights_epoch`. The worst values are each cell's worst evaluated epoch; v2 replays the C cells and v5 the H cells, but
the statistic does not depend on the file.

| slot | item | run id | wall s | status | trained (served) | `grad_share_low` worst | `grad_share_high` worst |
|---|---|---|---|---|---|---|---|
| 1 | P:det_off | 20261208T161159Z-200a7d73-ebca7751-det_off__f-10__s0-57d40c | 435.3 | done | 3 (2) | - | - |
| 2 | P:det_on | 20261208T161932Z-e316be94-a8f3f07e-det_on__f-10__s0-57d40c | 510.3 | done | 3 (2) | - | - |
| 3 | I:nll_x1000 (pair) | 20261208T162824Z-e316be94-2bd14c83-nll_x1000__f-10__s0-f9d3f4 | 600.3 | done | 3 (2) | injected | injected |
| 4 | I:dir_x0001 (pair) | 20261208T162824Z-e316be94-9d6ac961-dir_x0001__f-10__s0-f9d3f4 | 435.2 | no_result (stopped) | - | - | - |
| 5 | I:dir_x0001 (re-run) | 20261208T163837Z-e316be94-9d6ac961-dir_x0001__f-10__s0-f9d3f4 | 300.2 | done | 3 (2) | injected | injected |
| 6 | C:B:-10 | 20261208T164351Z-e316be94-a206606f-probe__f-10__s0-58c554 | 555.3 | done | 8 (2) | 0.01222 | 0.3288 |
| 7 | C:A:-6 | 20261208T165320Z-e316be94-2c8c3548-probe__f-6__s0-547763 | 510.3 | done | 8 (2) | 0.00719 | 0.4731 |
| 8 | C:B:-2 | 20261208T170204Z-e316be94-f6748645-probe__f-2__s0-58c554 | 555.2 | done | 9 (3) | 0.00599 | 0.4265 |
| 9 | H:H1:-10 | 20261208T171133Z-e316be94-88cba541-probe__f-10__s11-dfcfc2 | 525.3 | done | 8 (2) | 0.00618 | 0.3275 |
| 10 | C:A:-8 | 20261208T172033Z-e316be94-ca1be091-probe__f-8__s0-547763 | 495.3 | done | 8 (2) | 0.01084 | 0.4738 |
| 11 | C:B:-4 | 20261208T172902Z-e316be94-0e608b58-probe__f-4__s0-58c554 | 555.3 | done | 9 (3) | 0.00921 | 0.3571 |
| 12 | C:A:-9 | 20261208T173831Z-e316be94-ab7d7ce0-probe__f-9__s0-547763 | 540.3 | done | 9 (3) | 0.00901 | 0.3576 |
| 13 | H:H2:-8 | 20261208T174745Z-e316be94-9e39330b-probe__f-8__s12-dde067 | 510.3 | done | 8 (2) | 0.03189 | 0.4601 |
| 14 | C:B:-5 | 20261208T175631Z-e316be94-2238a08c-probe__f-5__s0-58c554 | 555.3 | done | 8 (2) | 0.01239 | 0.4142 |
| 15 | C:A:-3 | 20261208T180602Z-e316be94-766956c2-probe__f-3__s0-547763 | 555.3 | done | 8 (2) | 0.00364 | 0.3665 |
| 16 | C:B:-7 | 20261208T181530Z-e316be94-5571f561-probe__f-7__s0-58c554 | 510.3 | done | 8 (2) | 0.01363 | 0.3713 |
| 17 | H:H1:-6 | 20261208T182414Z-e316be94-4cb20a3c-probe__f-6__s11-dfcfc2 | 525.3 | done | 8 (2) | 0.00831 | 0.3237 |
| 18 | C:A:-10 | 20261208T183313Z-e316be94-5759274c-probe__f-10__s0-547763 | 555.3 | done | 8 (2) | 0.00589 | 0.4117 |
| 19 | C:B:-6 | 20261208T184244Z-e316be94-443bae23-probe__f-6__s0-58c554 | 540.3 | done | 8 (2) | 0.00642 | 0.4134 |
| 20 | C:A:-2 | 20261208T185159Z-e316be94-ae6135d3-probe__f-2__s0-547763 | 555.3 | done | 8 (2) | 0.01009 | 0.3625 |

- Every C and H cell is healthy by the SPEC's four conditions, and every one stopped by early stopping.
- The machine at each launch: commit charge 23.8-31.6 GB; C: 17.8-18.9 GB free; the GPU free (SM 0-1%, 370-565 MiB
  used).
- An implementer's pytest run was on the machine at 6 launches (slots 1, 14, 15, 18, 19 and 20). The CPU load at
  launch was 0.8-28.2%.
- A lone cell's GPU memory peaked at 9,805-9,877 MiB; the pair peaked at 11,938 MiB.

## Calibration (criterion 2)

The window statistics are each cell's worst evaluated epoch, one cell per window, from v2 replayed through
`MonitorCore`:

- `grad_share_low` (12 windows): A:-3 0.0036357, A:-10 0.005888, B:-2 0.005988, B:-6 0.0064249, A:-6 0.0071924, A:-9
  0.009008, B:-4 0.0092126, A:-2 0.010094, A:-8 0.010837, B:-10 0.012222, B:-5 0.012387, B:-7 0.013628.
- `grad_share_high` (12 windows): B:-10 0.32876, B:-4 0.35713, A:-9 0.35761, A:-2 0.36247, A:-3 0.36647, B:-7 0.37135,
  A:-10 0.41168, B:-6 0.41343, B:-5 0.41423, B:-2 0.42648, A:-6 0.47308, A:-8 0.47376.

| detector | W | k | order statistic | bound | binds | threshold | stated budget | Beta(1, 12) 5%-95% |
|---|---|---|---|---|---|---|---|---|
| grad_share_low | 12 | -1 | 0.00363568 (A:-3) | 0.01 | order statistic | 0.003635 | 1/13 = 0.0769 | 0.0043-0.2209 |
| grad_share_high | 12 | -1 | 0.473757 (A:-8) | 0.5 | structural bound | 0.5 | at most 0.0769 | 0.0043-0.2209 |

- **The bound.** For `grad_share_high` the bound binds, so its rate is below the stated 7.7% (SPEC rule 4). How far
  below is not measured.
- **The file against v2.** v5 differs from v2 only in:
  - the header;
  - `version: 5`;
  - the `layouts:` block holding v3's `binance_timed` entry, with its comment lines;
  - one `layout_thresholds` line under `grad_share_low` and one under `grad_share_high`.

  The list of these lines is in `calibration/thresholds.json` (`non_comment_lines_not_in_v2`), and `calibrate_v5.py`
  asserts that the parsed file equals v2 apart from them.
- **In sample (v5, soft replay, 12 cells):** `grad_share_low` and `grad_share_high` both fire on 0 of 12, so the check
  passes.
  - Of v2's other detectors, `gap_growth` and `val_far_below_baseline` fire on one cell, C:A:-8, at epochs 6 and 7.
    Those are early stopping's patience epochs, and the served epoch is 2.
  - Every other detector fires on 0 of 12. These are v2's values and are information only.

What the two statistics are on this network:
- **`grad_share_low`.** In all 15 healthy cells (C and H), the smallest core share is dir's: at epoch 1 (the probe at
  step 50) in 14 cells and at epoch 2 in one.
  - The deep direction logit's Dense kernel starts at zero (`DIRECTION_DEEP_ZERO_INIT`, D-073; `_direction_head` in
    `models/gru_attention.py`). So at step 0 the dir term sends no gradient into the trunk.
  - Its trunk share then grows. The median is 0.0090 at epoch 1, then 0.031, 0.080, 0.22, 0.25 and 0.33 at epochs 2-6
    (`criterion4.md`).
  - So v5's `grad_share_low` is in effect a floor on dir's trunk share at step 50.
- **`grad_share_high`.** The largest share belongs to point (epochs 3-4) in 6 cells, dir (epochs 5-8) in 5, coherence
  (epochs 1-2) in 2 and nll (epochs 2-3) in 2. The two highest are dir at epoch 6 (A:-8, 0.474) and coherence at
  epoch 1 (A:-6, 0.473).

## Held out (criterion 3)

There are m = 3 healthy held-out cells: H1:-10, H2:-8 and H1:-6. None is unhealthy.

| detectors | budget | v5 y/m | p = P(Bin(3, budget) >= y) | verdict | Clopper-Pearson 95% | v2 y/m |
|---|---|---|---|---|---|---|
| each of the 16 soft detectors | 0.05 | 0/3 | 1.000 | within budget | 0%-70.8% | 0/3 |
| `loss_growth`, `divergence` (hard) | 0.01 | 0/3 | 1.000 | within budget | 0%-70.8% | 0/3 |

The table for every detector is in `oos/summary.md`.

- **Worst values against v5.**
  - `grad_share_low` (threshold 0.003635): H1:-10 0.006177, H1:-6 0.008312 and H2:-8 0.031889, which are 1.7, 2.3 and
    8.8 times the threshold.
  - `grad_share_high` (threshold 0.5): H1:-6 0.3237, H1:-10 0.3275 and H2:-8 0.4601.
- **Predictive tail.** P(>= 0) under BetaBin(3, 1, 12) is 1.000 for both detectors.
- **Power.** With m = 3, "over budget" needs 2 fires (p = 0.007); one fire gives p = 0.143. Zero of three excludes only
  rates above 70.8%. The SPEC's power table starts at m = 5. At m = 3 the check catches only a detector that fires on
  most new runs.
- **Overlap.** Each held-out training block shares about 25 of its 30 days with a calibration window
  (SPEC "The cells").

## Live check (SPEC analysis 3)

On all 19 done cells (phases P, I, C and H), v2's soft replay reproduces `alarms.jsonl`: detector, severity, epoch,
step and value. Every detector number here is therefore the monitor's own.

## Injected defects

**GPU (phase I).** Window B:-10, seed 0, 3 epochs, replayed with v5. **Pass.**

| cell | expected | fired under v5 | `grad_share_low` (epochs 1, 2) | `grad_share_high` (epochs 1, 2) |
|---|---|---|---|---|
| `nll_x1000` (`LAMBDA_NLL_OUTER` 1000) | `grad_share_high` | `grad_share_high`, `grad_share_low`, `value_share_high`, `value_share_low` | 1.16e-5, 6.26e-5 | 0.998, 0.996 |
| `dir_x0001` (`LAMBDA_DIR_OUTER` 0.001) | `grad_share_low` | `grad_share_low`, `value_share_low` | 1.03e-5, 1.27e-5 | 0.238, 0.285 |

Both defects are gross. v2's placeholders also fired on them live (`alarms.jsonl`: 1.16e-5 is below 1e-4, and 0.998 is
above 0.95), and so did v2's value-share detectors. Where v5 differs is on milder defects (the CPU check below).

**CPU, exact at each probed step (SPEC analysis 5), on the 15 healthy C and H cells. Pass:** no cell fails for any core
term, at x0.001 for the low detector or at x1000 for the high one.

The table gives the factor c at which a cell fires: the most lenient over its epochs, as the median (range) over cells.

| term | `grad_share_low` fires at weight x c <= | `grad_share_high` fires at weight x c >= |
|---|---|---|
| point | 0.0152 (0.0111 to 0.0316) | 1.89 (1.41 to 2.59) |
| dir | 0.401 (0.111 to 0.9998) | 2.05 (1.11 to 3.99) |
| nll | 0.0191 (0.0166 to 0.0303) | 2.80 (1.17 to 3.91) |
| crps | 0.0211 (0.0166 to 0.0312) | 3.15 (2.79 to 4.06) |
| coherence | - | 3.23 (1.11 to 9.0) |
| t_perp | - | 6.69 (2.26 to 18.2) |
| hd | - | 34.9 (23.4 to 75.7) |
| ife | - | 36.9 (15.6 to 136) |
| vol | - | 134 (75.9 to 179) |
| casimir | - | 2,110 (926 to 6,160) |

- **What the factors mean.** Cutting the dir weight to a tenth fires `grad_share_low` on every cell, and so does cutting
  the point, nll or crps weight to a hundredth. Raising any core weight x4.1 fires `grad_share_high` on every cell.
- **Against v2.** The factor at a threshold t scales as t/(1 - t). So to fire, v2 needs a weight cut 36.5 times deeper
  than v5 (1e-4 against 0.003635) and a boost 19 times larger (0.95 against 0.5).
- **A:-3 sits at the threshold.** dir fires there at x0.9998, because the threshold is that cell's value rounded down.
- **A dead core path** (c = 0) gives a share of 0 and fires `grad_share_low` by construction.

## The pilot (NT-373's clause)

Window B:-10, seed 0, `DETERMINISTIC_GRU: true`, 3 epochs, one cell at a time, alone on the GPU.

- **Outcome: identical.**
  - `same_training` holds on the two cells' epoch rows, with no differing key.
  - The `weights.h5` hash (sha256 over the sorted datasets, first 16 hex characters) is `0efb52a85ed0a88d` for both.
  - So on the GPU in deterministic mode, a probe-on run trains the probe-off numbers bit for bit.
- **Against NT-312's deterministic runs D1-D3** (same window and seed, code 1211d6bd, 2026-12-03): `det_off` equals
  each of them over the 3 epochs both have, with 1,353 values equal and 0 different. NT-312's served `weights.h5` has
  the same hash, `0efb52a85ed0a88d`, at the same served epoch 2.

## Paired comparison (sets criterion 4's label)

15 pairs: each healthy C and H cell against its stored probe-off twin. The twins have the same window and seed and run
on older code:
- B: `monitor_v2_noprobe` at 31e4106a;
- A: `funnel_night_v1_screen` at 006d0d20;
- H1: `monitor_oos_v1_bt_h1` at b8da0d32;
- H2: `monitor_oos_v1_bt_h2` at ff914f88-dirty.

| statistic | median paired difference (probe on minus off) | range | median abs | test | p |
|---|---|---|---|---|---|
| served validation loss | -0.0020 | -0.0153 to +0.0348 | 0.0073 | Wilcoxon | 0.330 |
| epoch-1 validation loss | -0.0006 | -0.0094 to +0.0348 | 0.0078 | Wilcoxon | 0.762 |
| served epoch | 13 equal, 2 later (+1) | | | sign | 0.500 |

- **The label:** "probe-on runs; no difference from the probe-off twins was detected".
- **Weak evidence.** The median absolute difference, 0.0073, is about 1.8 times NT-312's fast-path run-to-run range on
  B:-10. That range, 6.5293-6.5334, is 0.0041 over three runs at an early served epoch.
- **What the pairs mix.** Code drift since the twins, the fast path's run-to-run noise and any effect of the probe. The
  pilot shows that the probe itself changes nothing in deterministic mode.

## Criterion 4: per-term gradient shares (`criterion4.md`, `criterion4.json`)

These are the 15 healthy probe-on cells. Each cell contributes its median over its probed epochs; the table gives the
median and range over cells. Trunk group:

| term | grad share | cosine with the total | value share |
|---|---|---|---|
| point | 0.265 (0.229 to 0.319) | 0.916 (0.825 to 0.958) | 0.183 (0.159 to 0.194) |
| dir | 0.160 (0.069 to 0.241) | 0.607 (0.317 to 0.784) | 0.336 (0.314 to 0.445) |
| nll | 0.200 (0.176 to 0.214) | 0.875 (0.771 to 0.942) | 0.215 (0.141 to 0.229) |
| crps | 0.183 (0.159 to 0.206) | 0.941 (0.875 to 0.962) | 0.210 (0.206 to 0.216) |
| t_perp | 0.058 (0.030 to 0.118) | 0.112 (-0.080 to 0.317) | 0.0008 (0.0003 to 0.0023) |
| coherence | 0.049 (0.020 to 0.106) | 0.128 (-0.010 to 0.305) | 0.024 (0.021 to 0.026) |
| hd | 0.013 (0.008 to 0.025) | 0.021 (-0.061 to 0.180) | 0.0037 (0.0019 to 0.0046) |
| ife | 0.006 (0.002 to 0.010) | 0.000 (-0.140 to 0.046) | 0.0005 (0.0001 to 0.0008) |
| vol | 0.005 (0.004 to 0.008) | -0.074 (-0.324 to 0.119) | 0.0009 (0.0008 to 0.0011) |
| casimir | 0.0001 (0.0000 to 0.0003) | -0.110 (-0.280 to 0.078) | 0.0000 |
| inter_reg | 0 | 0 | 0 |
| vac_overflow | 0 | 0 | 0.018 |

dir's trunk share by epoch: 0.009 at epoch 1 (range 0.004 to 0.040), then 0.031, 0.080, 0.219 and 0.252, and 0.327 at
epoch 6 (range 0.200 to 0.474).

- **The direction term.** dir carries about a third of the loss value throughout. Its share of the trunk gradient is
  under 1% at step 50 and reaches about a third by step 300, because of the zero-initialised deep direction kernel
  (above).
- **The physics terms' gradients are nearly orthogonal to the total.** t_perp, coherence, hd and ife have cosines of
  0.00-0.13 with the total trunk gradient.
- **Their gradient shares are much larger than their value shares.**
  - t_perp's trunk share is about 70 times its value share, and coherence's about twice.
  - At step 50, coherence carries 47% of the trunk gradient in A:-6, and t_perp carries 31% in A:-3.
  - This is information for NT-006 and NT-039. No effect on the forecasts is claimed.
- The head and indicator groups, and every epoch, are in `criterion4.md`.

## The probe's cost (SPEC analysis 9; slow regime, indicative)

- **The pilot (deterministic, alone on the GPU):**
  - Epoch 0: 123.2 s with the probe off and 193.9 s with it on, +70.8 s. Epoch 0 has no probed step, so this is the
    graph build of the probe branch.
  - Probed epochs 1 and 2: 49.4 s against 48.0 s, and 45.1 s against 54.7 s.
  - `sec_per_step`: 1.048 against 1.272 (+21%). Cell walls: 435.3 s against 510.3 s (+75 s, +17%).
  - `det_on` launched at 26.7% CPU load, `det_off` at 4.5%.
- **The fast path (15 cells, each alone on the GPU):**
  - Each cell's median probed-epoch time minus its unprobed epoch: +4.9 s (1.9 to 8.0). Probed epochs take 39.1 s (the
    median of 93); the unprobed epoch 7 takes 34.2 s (15).
  - Epoch 0, with every graph build: 131.3 s (124.5 to 161.8).
  - `sec_per_step`: 0.804 (0.732 to 1.012).
  - This study has no fast-path probe-off cell, so the probe's epoch-0 build cost on the fast path is not measured.

## GPU time

| item | seconds |
|---|---|
| occupancy (the union of process intervals; the SPEC's GPU time) | 9,890.5 (2.75 h; cap 10,800) |
| of which phase P | 945.6 |
| of which phase I (the pair 600.3, the re-run 300.2) | 900.5 |
| of which phase C | 6,483.5 |
| of which phase H | 1,560.9 |
| sum of process walls | 10,325.7 |

There were 20 launches in 19 groups: 19 done and 1 stopped.

## What this cannot show

These limits come from the SPEC, with the measured m.
- **Held-out rates.** Zero of three excludes only rates above 70.8%.
- **The stated budget.** It assumes exchangeable windows of one year (2025-10 to 2026-10). Even the 3 held-out windows
  overlap calibration windows by about 25 days.
- **Other settings.** Other layouts, batch sizes, learning rates or `PROBE_EVERY` values. Off this layout, v5 keeps v2's
  placeholders.
  - **A correction to the SPEC.** The SPEC said a smaller `PROBE_EVERY` makes v5 fire less often. For
    `grad_share_low` the opposite is likely. With `PROBE_EVERY` below 43, probes fall in epoch 0, before step 50, where
    dir's trunk share is smaller (it is exactly 0 at step 0), so a healthy run would likely fire it. This is not
    measured.
  - A lower main learning rate slows the zero-initialised kernel's growth and would likely do the same.
- **The deterministic path's shares:** only one pilot cell.
- **Other defects:** sensitivity to anything other than a loss weight or a dead core path.
- **Loss-weighting studies.** `grad_share_high`'s 0.5 sits 0.026 above the healthy maximum. Changing a core weight by a
  factor of 1.1-4 fires it on some windows (the CPU table), so a loss-weighting study (NT-039) should expect it to fire.
  The alarm's text, that one term dominates the trunk gradient, is then literally true.

## Follow-ups for the lead

1. **Using v5.**
   - Registering v5 by name, and any default, are an implementer item and the lead's decision.
   - A larger held-out set should come first: m = 3 is not evidence of a 5% rate.
   - Every future probe-on run of the default network on this layout, on a window no calibration used, is a held-out
     cell for v5.
2. **`grad_share_low` on the D-073 network** measures how far the zero-initialised direction kernel has grown by
   step 50. It could be judged from the second probed epoch on, or bounded over epochs. That is an implementer-maths
   item and a new frozen file (D-064).
3. **D-087's two cells in parallel do not work on the Binance timed layout.**
   - Two cells' TensorFlow pools (9,404 MB each) over-fill the 12,282 MiB card. No out-of-memory error is raised, and
     each cell runs at about half speed.
   - One cell at a time needs no new code. A per-process memory cap would need its own test.
   - A driver must watch the card's memory and the step rate, not only error signatures (RUNBOOK "GPU rules").
4. **The probe's graph build** adds about 71 s to epoch 0 in deterministic mode; the fast-path cost is unmeasured
   (NT-354, NT-340).
5. **Criterion 4's physics-term gradient shares** are evidence for NT-006 and NT-039.
