# monitor_v6 (NT-421): REPORT

- **Pre-registration:** `SPEC.md` (b9e799e8, sha256 11fe0d7a395f3f45...) and `SPEC_addendum_1.md` (8b2315f7, sha256 44930ec488d3528c...), both committed alone: the SPEC before any GPU time and before the gate's code, the addendum before the calibration.
- **v6:** `configs/monitor_thresholds_v6.yaml`, frozen alone in 2bbd8084, sha256 (LF) `7d35a7685266ae1bb95264a107bc96fada7e2544419156228b7fcbecc9eef622`. It is loaded by path (not registered by name). The GPU cells ran from the pinned commit 433c60eb (every run id carries it), with the live monitor on v6 in soft mode.
- **Code:** NT-426's gate (`min_lr_sum` in `grad_share_low` and `grad_share_high`), merged into `nt-421` in fa598ce9; nothing under `src/` or `tests/` changed on this branch.
- **Role:** experimenter-maths (D-077). QA: qa-deep. Not a verdict study: D-082 and D-070 do not apply (SPEC "Readings").

## The answers in short

- **Criterion 1 (the SPEC).** `grad_share_low` and `grad_share_high` are judged only at epochs that start after the main optimizer has trained a summed LR of at least 0.125 (the clock). The honest held-out size for a 5% budget is m >= 59 healthy cells on new windows (about 9.3 GPU-hours at this run's median held-out wall of 570 s in the slow regime, over the 3-hour cap, and over the stored year's 22 fresh windows); this study runs what fits (SPEC "The honest design").
- **Calibration (analyses 1-2).** On the judged epochs of NT-356's 15 healthy probe-on cells, R_W (W = 15, k = -1) gives the window statistics 0.04978 (`grad_share_low`, A:-10) and 0.4738 (`grad_share_high`, A:-8). The structural bounds bind on both, so v6's `binance_timed` thresholds are 0.01 and 0.5, as the SPEC expected. In sample, neither detector fires on the 15 cells (pass). v5 replayed with the merged code equals NT-356's record (420 values, largest relative difference 0); the gated statistics equal the SPEC's JSON code (156 values, largest relative difference 0).
- **Positive control (analysis 4): PASS.** On the GPU, live, every v6 `grad_share_low` alarm: epoch 4, step 172, 5.461e-05. The SPEC asks for alarm epoch 4 at step 172 and none before. The gate was closed at the probed epoch indices 1 (clock 0.0430), 2 (clock 0.0860) and open from index 3 (clock 0.1290). v5 replayed on the same cell fires at indices 1, 2, 3 (the SPEC expected 1-3).
- **Stress (analysis 5): PASS.** S1 A:-6 (PROBE_EVERY 10): v6 fires neither, v5 replayed fires neither; S2 A:-10 (LR 5e-4): v6 fires neither, v5 replayed fires `grad_share_low`; S3 A:-3 (PROBE_EVERY 10): v6 fires neither, v5 replayed fires neither; S4 A:-8 (LR 5e-4): v6 fires neither, v5 replayed fires `grad_share_low`.
- **Held out, v6 `grad_share_low` (analysis 6):** 0 of 11 healthy held-out cells fire; p = 1, so **within budget**; Clopper-Pearson 95% [0.0%, 28.5%].
- **Held out, v6 `grad_share_high` (analysis 6):** 0 of 11 healthy held-out cells fire; p = 1, so **within budget**; Clopper-Pearson 95% [0.0%, 28.5%].
- **Weight scaling (analysis 7): PASS** on 26 healthy cells: every cell fires `grad_share_low` at a core weight x0.001 and `grad_share_high` at x1000, for each core term.
- **v5 on the new held-out cells (analysis 8), `grad_share_low`:** 0/11 (p = 1, CP 95% [0.0%, 28.5%]); pooled with NT-356's 3 held-out cells 0/14 (p = 1, CP 95% [0.0%, 23.2%]).
- **v5 on the new held-out cells (analysis 8), `grad_share_high`:** 0/11 (p = 1, CP 95% [0.0%, 28.5%]); pooled with NT-356's 3 held-out cells 0/14 (p = 1, CP 95% [0.0%, 23.2%]).
- **GPU (analysis 9):** occupancy 9,680 s of the 10,800 s cap (2.69 h; 16 launches: 16 done). Not launched: H12:H1:-4, H13:H2:-9, H14:H1:-5, H15:H1:-7, H16:H1:-3, H17:H1:-9, H18:B':-6, H19:H1:-8, H20:A:-4, H21:A:-7, H22:H1:-2.
- **Live check (analysis 3):** 16 of 16 cells verified line for line.

## Analyses 1-2: calibration and in sample (CPU, before any GPU cell)

| detector | W | k | window statistic (window) | structural bound | binds | v6 threshold | stated budget | Beta 5%-95% |
|---|---|---|---|---|---|---|---|---|
| `grad_share_low` | 15 | -1 | 0.0497806 (A:-10) | 0.01 | structural bound | 0.01 | 6.2% | 0.3%-18.1% |
| `grad_share_high` | 15 | -1 | 0.473757 (A:-8) | 0.5 | structural bound | 0.5 | 6.2% | 0.3%-18.1% |

Window statistics on the judged epochs (sorted, most extreme first):

- `grad_share_low`: A:-10 0.04978, H1:-10 0.05005, B:-6 0.05353, B:-10 0.05389, B:-4 0.06178, H1:-6 0.06706, A:-2 0.07792, H2:-8 0.08021, B:-5 0.08501, B:-2 0.08747, A:-8 0.09462, A:-6 0.09803, B:-7 0.1059, A:-9 0.1139, A:-3 0.1272
- `grad_share_high`: A:-8 0.4738, B:-2 0.4265, B:-5 0.4142, B:-6 0.4134, A:-10 0.4117, A:-6 0.3775, B:-7 0.3713, A:-3 0.3665, A:-2 0.3625, A:-9 0.3576, B:-4 0.3571, H1:-10 0.3275, B:-10 0.3272, H1:-6 0.3237, H2:-8 0.2998

In sample (v6 replayed in soft mode on the 15 calibration cells), fired / evaluated: `loss_flat` 0/15, `loss_growth` 0/15, `oscillation_clipped` 0/15, `grad_share_low` 0/15, `grad_share_high` 0/15, `value_share_low` 0/15, `value_share_high` 0/15, `p_up_collapsed` 0/15, `p_up_constant` 0/15, `sigma_collapse` 0/15, `sigma_explode` 0/15, `gru_saturation` 0/15, `periods_at_bounds` 0/15, `lambda_at_clamp` 0/15, `gap_growth` 1/15, `val_far_below_baseline` 1/15, `loss_spike` 0/15, `divergence` 0/15. The pass rule is on the two `grad_share` detectors only; the others are v2's values, counted as information.

v6 differs from v5 in these non-comment lines only: `version: 6`; `params: {"group": "trunk", "core_terms": ["point", "dir", "crps", "nll"], "min_lr_sum": 0.125}`; `layout_thresholds: {"binance_timed": 0.01}`; `params: {"group": "trunk", "min_lr_sum": 0.125}`.

## Analysis 3: live check

| cell | window | alarm lines (live / replay) | equal | largest relative value difference | judged epochs (replay = JSON code) | verified |
|---|---|---|---|---|---|---|
| PC:B:-10 | B:-10 | 5 / 5 | yes | 0 | low [3]; high [3] (equal) | yes |
| S1:A:-6 | A:-6 | 0 / 0 | yes | 0 | low [3, 4, 5, 6, 7]; high [3, 4, 5, 6, 7] (equal) | yes |
| S2:A:-10 | A:-10 | 0 / 0 | yes | 0 | low [6, 8, 9]; high [6, 8, 9] (equal) | yes |
| H1:H2:-10 | H2:-10 | 0 / 0 | yes | 0 | low [3, 4, 5, 6]; high [3, 4, 5, 6] (equal) | yes |
| H2:H2:-7 | H2:-7 | 0 / 0 | yes | 0 | low [3, 4, 5, 6, 8]; high [3, 4, 5, 6, 8] (equal) | yes |
| H3:B':-9 | B':-9 | 0 / 0 | yes | 0 | low [3, 4, 5, 6]; high [3, 4, 5, 6] (equal) | yes |
| H4:A:-5 | A:-5 | 0 / 0 | yes | 0 | low [3, 4, 5, 6]; high [3, 4, 5, 6] (equal) | yes |
| S3:A:-3 | A:-3 | 0 / 0 | yes | 0 | low [3, 4, 5, 6, 7]; high [3, 4, 5, 6, 7] (equal) | yes |
| S4:A:-8 | A:-8 | 0 / 0 | yes | 0 | low [6, 8]; high [6, 8] (equal) | yes |
| H5:B:-9 | B:-9 | 0 / 0 | yes | 0 | low [3, 4, 5, 6]; high [3, 4, 5, 6] (equal) | yes |
| H6:H2:-6 | H2:-6 | 0 / 0 | yes | 0 | low [3, 4, 5, 6]; high [3, 4, 5, 6] (equal) | yes |
| H7:B':-8 | B':-8 | 0 / 0 | yes | 0 | low [3, 4, 5, 6]; high [3, 4, 5, 6] (equal) | yes |
| H8:B:-3 | B:-3 | 0 / 0 | yes | 0 | low [3, 4, 5, 6]; high [3, 4, 5, 6] (equal) | yes |
| H9:B':-10 | B':-10 | 0 / 0 | yes | 0 | low [3, 4, 5, 6, 8]; high [3, 4, 5, 6, 8] (equal) | yes |
| H10:B':-7 | B':-7 | 0 / 0 | yes | 0 | low [3, 4, 5, 6]; high [3, 4, 5, 6] (equal) | yes |
| H11:B:-8 | B:-8 | 2 / 2 | yes | 0 | low [3, 4, 5, 6]; high [3, 4, 5, 6] (equal) | yes |

## Analysis 4: the positive control

- Cell `20261209T005523Z-433c60eb-1a3eb385-dir_x0001__f-10__s0-ac86b2` (B:-10, `LAMBDA_DIR_OUTER` 0.001, 4 epochs, preflight warn): **PASS**.
- Live v6 alarms: `grad_share_low` epoch 4, step 172, 5.461e-05; other detectors that fired live: value_share_low.
- Judged epochs under v6: `grad_share_low` [3], `grad_share_high` [3].
- v5 replayed on the PC: `grad_share_low` fires at index 1 (clock 0.0430, 1.031e-05); index 2 (clock 0.0860, 1.407e-05); index 3 (clock 0.1290, 5.461e-05) (the clock at the epoch's start); NT-356's 3-epoch twin under v5 at indices 1, 2.
- Ungated per probed epoch (index, clock at start, probe steps, smallest core share (term), largest share (term)):
  - 1, 0.0430, [50], 1.031e-05 (dir), 0.2375 (nll)
  - 2, 0.0860, [100], 1.407e-05 (dir), 0.2818 (coherence)
  - 3, 0.1290, [150], 5.461e-05 (dir), 0.2621 (point)

## Analysis 5: stress cells

### S1: A:-6, PROBE_EVERY 10

- Healthy: yes; live check verified; 8 epochs, served weights: best validation epoch, restored by EarlyStopping (stopped at epoch 8).
- v6 `grad_share_low`: live fires none, replay fires none; judged indices [3, 4, 5, 6, 7]; worst judged 0.1309 (dir, index 3, clock 0.1290).
- v6 `grad_share_high`: live fires none, replay fires none; judged indices [3, 4, 5, 6, 7]; worst judged 0.3572 (point, index 3, clock 0.1290).
- v5 `grad_share_low` (threshold 0.003635, replayed): does not fire; worst 0.004218 (dir, index 0, clock 0.0000).
- v5 `grad_share_high` (threshold 0.5, replayed): does not fire; worst 0.3572 (point, index 3, clock 0.1290).
- Ungated, every probed epoch (index, clock at start, probe steps, smallest core share (term), largest share (term)):
  - 0, 0.0000, [10, 20, 30, 40], 0.004218 (dir), 0.2568 (coherence)
  - 1, 0.0430, [50, 60, 70, 80], 0.01334 (dir), 0.3187 (coherence)
  - 2, 0.0860, [90, 100, 110, 120], 0.03244 (dir), 0.3137 (point)
  - 3, 0.1290, [130, 140, 150, 160, 170], 0.1309 (dir), 0.3572 (point)
  - 4, 0.1720, [180, 190, 200, 210], 0.1993 (nll), 0.3171 (point)
  - 5, 0.2150, [220, 230, 240, 250], 0.1621 (crps), 0.2912 (dir)
  - 6, 0.2365, [260, 270, 280, 290, 300], 0.1556 (crps), 0.3527 (dir)
  - 7, 0.2580, [310, 320, 330, 340], 0.1629 (crps), 0.3318 (dir)
- dir's trunk share at matched clocks against the twin (descriptive; the share of an epoch is its mean over its probes):

  | step (twin step) | share (epoch, probes, mean probe clock) | twin share (mean probe clock) | ratio | clock (c^2) model's ratio | step-count model's ratio | LR halved |
  |---|---|---|---|---|---|---|
  | 50 (50) | 0.01334 (1, 4, 0.065) | 0.007192 (0.05) | 1.85 | 1.74 | same as the clock model (same LR) | no |
  | 100 (100) | 0.03244 (2, 4, 0.105) | 0.03134 (0.1) | 1.04 | 1.11 | same as the clock model (same LR) | no |
  | 150 (150) | 0.1309 (3, 5, 0.15) | 0.09803 (0.15) | 1.33 | 1.01 | same as the clock model (same LR) | no |
  | 200 (200) | 0.2113 (4, 4, 0.195) | 0.2388 (0.2) | 0.885 | 0.954 | same as the clock model (same LR) | no |

- Median epoch time from index 1: 62.14 s against the twin's 38.25 s (indicative: one cell each, different code and days).

### S2: A:-10, main LR 5e-4

- Healthy: yes; live check verified; 10 epochs, served weights: best validation epoch, restored by EarlyStopping (stopped at epoch 10).
- v6 `grad_share_low`: live fires none, replay fires none; judged indices [6, 8, 9]; worst judged 0.1527 (dir, index 6, clock 0.1290).
- v6 `grad_share_high`: live fires none, replay fires none; judged indices [6, 8, 9]; worst judged 0.3472 (point, index 6, clock 0.1290).
- v5 `grad_share_low` (threshold 0.003635, replayed): fires at index 1 (clock 0.0215, 0.003498, dir); worst 0.003498 (dir, index 1, clock 0.0215).
- v5 `grad_share_high` (threshold 0.5, replayed): does not fire; worst 0.4407 (point, index 4, clock 0.0860).
- Ungated, every probed epoch (index, clock at start, probe steps, smallest core share (term), largest share (term)):
  - 1, 0.0215, [50], 0.003498 (dir), 0.3959 (point)
  - 2, 0.0430, [100], 0.008976 (dir), 0.2668 (t_perp)
  - 3, 0.0645, [150], 0.02396 (dir), 0.2925 (point)
  - 4, 0.0860, [200], 0.05734 (dir), 0.4407 (point)
  - 5, 0.1075, [250], 0.07689 (dir), 0.4052 (point)
  - 6, 0.1290, [300], 0.1527 (dir), 0.3472 (point)
  - 8, 0.1613, [350], 0.1941 (nll), 0.3194 (point)
  - 9, 0.1720, [400], 0.1976 (crps), 0.2723 (point)
- dir's trunk share at matched clocks against the twin (descriptive; the share of an epoch is its mean over its probes):

  | step (twin step) | share (epoch, probes, mean probe clock) | twin share (mean probe clock) | ratio | clock (c^2) model's ratio | step-count model's ratio | LR halved |
  |---|---|---|---|---|---|---|
  | 100 (50) | 0.008976 (2, 1, 0.05) | 0.005888 (0.05) | 1.52 | 1 | 4.14 | no |
  | 200 (100) | 0.05734 (4, 1, 0.1) | 0.02436 (0.1) | 2.35 | 1 | 8.14 | no |
  | 300 (150) | 0.1527 (6, 1, 0.15) | 0.04978 (0.15) | 3.07 | 1 | n/a | no |
  | 400 (200) | 0.2493 (9, 1, 0.175) | 0.1982 (0.2) | n/a (LR halved) | n/a (LR halved) | n/a (LR halved) | yes |

### S3: A:-3, PROBE_EVERY 10

- Healthy: yes; live check verified; 8 epochs, served weights: best validation epoch, restored by EarlyStopping (stopped at epoch 8).
- v6 `grad_share_low`: live fires none, replay fires none; judged indices [3, 4, 5, 6, 7]; worst judged 0.1127 (dir, index 3, clock 0.1290).
- v6 `grad_share_high`: live fires none, replay fires none; judged indices [3, 4, 5, 6, 7]; worst judged 0.342 (point, index 3, clock 0.1290).
- v5 `grad_share_low` (threshold 0.003635, replayed): does not fire; worst 0.00427 (dir, index 0, clock 0.0000).
- v5 `grad_share_high` (threshold 0.5, replayed): does not fire; worst 0.342 (point, index 3, clock 0.1290).
- Ungated, every probed epoch (index, clock at start, probe steps, smallest core share (term), largest share (term)):
  - 0, 0.0000, [10, 20, 30, 40], 0.00427 (dir), 0.2351 (coherence)
  - 1, 0.0430, [50, 60, 70, 80], 0.01254 (dir), 0.2646 (point)
  - 2, 0.0860, [90, 100, 110, 120], 0.03696 (dir), 0.2872 (point)
  - 3, 0.1290, [130, 140, 150, 160, 170], 0.1127 (dir), 0.342 (point)
  - 4, 0.1720, [180, 190, 200, 210], 0.1892 (dir), 0.3262 (point)
  - 5, 0.2150, [220, 230, 240, 250], 0.162 (crps), 0.303 (dir)
  - 6, 0.2365, [260, 270, 280, 290, 300], 0.1648 (crps), 0.2925 (dir)
  - 7, 0.2580, [310, 320, 330, 340], 0.1589 (crps), 0.3116 (dir)
- dir's trunk share at matched clocks against the twin (descriptive; the share of an epoch is its mean over its probes):

  | step (twin step) | share (epoch, probes, mean probe clock) | twin share (mean probe clock) | ratio | clock (c^2) model's ratio | step-count model's ratio | LR halved |
  |---|---|---|---|---|---|---|
  | 50 (50) | 0.01254 (1, 4, 0.065) | 0.003636 (0.05) | 3.45 | 1.74 | same as the clock model (same LR) | no |
  | 100 (100) | 0.03696 (2, 4, 0.105) | 0.02929 (0.1) | 1.26 | 1.11 | same as the clock model (same LR) | no |
  | 150 (150) | 0.1127 (3, 5, 0.15) | 0.1359 (0.15) | 0.829 | 1.01 | same as the clock model (same LR) | no |
  | 200 (200) | 0.1892 (4, 4, 0.195) | 0.2925 (0.2) | 0.647 | 0.954 | same as the clock model (same LR) | no |

- Median epoch time from index 1: 71.24 s against the twin's 39.11 s (indicative: one cell each, different code and days).

### S4: A:-8, main LR 5e-4

- Healthy: yes; live check verified; 9 epochs, served weights: best validation epoch, restored by EarlyStopping (stopped at epoch 9).
- v6 `grad_share_low`: live fires none, replay fires none; judged indices [6, 8]; worst judged 0.1488 (dir, index 8, clock 0.1505).
- v6 `grad_share_high`: live fires none, replay fires none; judged indices [6, 8]; worst judged 0.3685 (point, index 6, clock 0.1290).
- v5 `grad_share_low` (threshold 0.003635, replayed): fires at index 1 (clock 0.0215, 0.003501, dir); worst 0.003501 (dir, index 1, clock 0.0215).
- v5 `grad_share_high` (threshold 0.5, replayed): does not fire; worst 0.3888 (point, index 3, clock 0.0645).
- Ungated, every probed epoch (index, clock at start, probe steps, smallest core share (term), largest share (term)):
  - 1, 0.0215, [50], 0.003501 (dir), 0.2532 (nll)
  - 2, 0.0430, [100], 0.01815 (dir), 0.2371 (nll)
  - 3, 0.0645, [150], 0.05676 (dir), 0.3888 (point)
  - 4, 0.0860, [200], 0.05464 (dir), 0.3755 (point)
  - 5, 0.1075, [250], 0.1744 (nll), 0.3527 (point)
  - 6, 0.1290, [300], 0.161 (nll), 0.3685 (point)
  - 8, 0.1505, [350], 0.1488 (dir), 0.3202 (point)
- dir's trunk share at matched clocks against the twin (descriptive; the share of an epoch is its mean over its probes):

  | step (twin step) | share (epoch, probes, mean probe clock) | twin share (mean probe clock) | ratio | clock (c^2) model's ratio | step-count model's ratio | LR halved |
  |---|---|---|---|---|---|---|
  | 100 (50) | 0.01815 (2, 1, 0.05) | 0.01084 (0.05) | 1.67 | 1 | 5.28 | no |
  | 200 (100) | 0.05464 (4, 1, 0.1) | 0.05719 (0.1) | 0.955 | 1 | 3.83 | no |
  | 300 (150) | 0.2122 (6, 1, 0.14) | 0.09462 (0.15) | n/a (LR halved) | n/a (LR halved) | n/a (LR halved) | yes |
  | 400 (200) | not reached (the cell trained 9 epochs) | 0.2191 (0.2) | n/a | n/a | n/a | no |

### What the stress cells show

- **v6 holds at both conditions on both windows: PASS.** The smallest judged core share on a stress cell is 0.1127 (S3), 11.3 times v6's 0.01; the largest judged share is 0.3685 (S4), against 0.5. The gate opened where its arithmetic says (SPEC "The gate value"): the first judged epoch is S1 index 3 (clock 0.1290); S2 index 6 (clock 0.1290); S3 index 3 (clock 0.1290); S4 index 6 (clock 0.1290).
- **v5's transient (replayed), `grad_share_low`.** At main LR 5e-4 it fires on 2 of 2 windows: S2 at index 1 (clock 0.0215, 0.003498); S4 at index 1 (clock 0.0215, 0.003501), as the SPEC predicted. At `PROBE_EVERY` 10 it fires on 0 of 2, against the SPEC's prediction ("fires on most stress cells at their first probed epoch"). The detector reads an epoch's mean share over its probes, and epoch 0 at `PROBE_EVERY` 10 holds four probes at clocks S1: [0.01, 0.02, 0.03, 0.04], mean share 0.004218; S3: [0.01, 0.02, 0.03, 0.04], mean share 0.00427, above v5's 0.003635. The SPEC reasoned per probe; the mean is weighted toward the epoch's last probes, where the share has grown. A window whose epoch-0 mean falls below v5's threshold would still fire v5; two windows do not measure how often that happens.
- **The high side.** v5's `grad_share_high` (threshold 0.5) fires on 0 of 4 stress cells. The SPEC left open whether it fires at `PROBE_EVERY` 10 in epochs 0-2: it does not. The largest share there is S1 0.3187 (coherence) at index 1; S3 0.2872 (point) at index 2. Each is an epoch mean over 4-5 probes; per-probe shares are not logged, so a single early probe above the threshold is not excluded. The detector, which reads the mean, does not fire.
- **The clock against the step count (LR 5e-4, descriptive).** In 4 of 4 rows where both models give a ratio, the observed ratio (0.955-2.35) is closer on a log scale to the clock model's 1 than to the step-count model's 3.83-8.14. So the summed LR, not the step count, carries most of the transient, as the gate assumes. At the lower LR the share at a matched clock tends to be larger (ratios up to 3.07), so there the gate opens later than the transient needs: conservative, not lenient.
- **The clock model at `PROBE_EVERY` 10 (descriptive).** At step 50 the observed ratios are S1 1.85, S3 3.45 against the c^2 model's 1.74; at steps 100-200 the observed ratio is 0.678-1.32 times the model's. One probe's run-to-run noise is not measured, and the twins ran on older code, so this is a description, not a test of the model.

## Analysis 6: held out

Healthy held-out cells: 11 of 11 finished.

| cell | window | epochs | served | judged indices | worst `grad_share_low` | worst `grad_share_high` | v6 fires (live) | other v6 detectors fired |
|---|---|---|---|---|---|---|---|---|
| H1:H2:-10 | H2:-10 | 8 | best validation epoch, restored by EarlyStopping (stopped at epoch 8) | [3, 4, 5, 6] | 0.06144 (dir, index 3, clock 0.1290) | 0.3043 (point, index 4, clock 0.1720) | none | none |
| H2:H2:-7 | H2:-7 | 9 | best validation epoch, restored by EarlyStopping (stopped at epoch 9) | [3, 4, 5, 6, 8] | 0.09672 (dir, index 3, clock 0.1290) | 0.3666 (dir, index 8, clock 0.3010) | none | none |
| H3:B':-9 | B':-9 | 8 | best validation epoch, restored by EarlyStopping (stopped at epoch 8) | [3, 4, 5, 6] | 0.07165 (dir, index 3, clock 0.1290) | 0.3044 (nll, index 4, clock 0.1720) | none | none |
| H4:A:-5 | A:-5 | 8 | best validation epoch, restored by EarlyStopping (stopped at epoch 8) | [3, 4, 5, 6] | 0.1121 (dir, index 3, clock 0.1290) | 0.3961 (dir, index 5, clock 0.2150) | none | none |
| H5:B:-9 | B:-9 | 8 | best validation epoch, restored by EarlyStopping (stopped at epoch 8) | [3, 4, 5, 6] | 0.04651 (dir, index 3, clock 0.1290) | 0.3641 (point, index 3, clock 0.1290) | none | none |
| H6:H2:-6 | H2:-6 | 8 | best validation epoch, restored by EarlyStopping (stopped at epoch 8) | [3, 4, 5, 6] | 0.08776 (dir, index 3, clock 0.1290) | 0.3556 (dir, index 6, clock 0.2365) | none | none |
| H7:B':-8 | B':-8 | 8 | best validation epoch, restored by EarlyStopping (stopped at epoch 8) | [3, 4, 5, 6] | 0.06305 (dir, index 3, clock 0.1290) | 0.3366 (point, index 4, clock 0.1720) | none | none |
| H8:B:-3 | B:-3 | 8 | best validation epoch, restored by EarlyStopping (stopped at epoch 8) | [3, 4, 5, 6] | 0.1218 (dir, index 3, clock 0.1290) | 0.337 (point, index 3, clock 0.1290) | none | none |
| H9:B':-10 | B':-10 | 9 | best validation epoch, restored by EarlyStopping (stopped at epoch 9) | [3, 4, 5, 6, 8] | 0.07883 (point, index 5, clock 0.2150) | 0.3798 (nll, index 5, clock 0.2150) | none | none |
| H10:B':-7 | B':-7 | 8 | best validation epoch, restored by EarlyStopping (stopped at epoch 8) | [3, 4, 5, 6] | 0.1034 (dir, index 3, clock 0.1290) | 0.4428 (dir, index 6, clock 0.2365) | none | none |
| H11:B:-8 | B:-8 | 8 | best validation epoch, restored by EarlyStopping (stopped at epoch 8) | [3, 4, 5, 6] | 0.06247 (dir, index 3, clock 0.1290) | 0.4645 (point, index 3, clock 0.1290) | none | gap_growth, val_far_below_baseline |

| detector | m | y | p = P(Bin(m, 0.05) >= y) | verdict | Clopper-Pearson 95% | P(>= y) under BetaBin(m, 1, 15) |
|---|---|---|---|---|---|---|
| `grad_share_low` | 11 | 0 | 1 | within budget | [0.0%, 28.5%] | 1 |
| `grad_share_high` | 11 | 0 | 1 | within budget | [0.0%, 28.5%] | 1 |

The healthy held-out cells' worst judged values: `grad_share_low` from 0.04651 to 0.1218 (median 0.07883) against the threshold 0.01; `grad_share_high` from 0.3043 to 0.4645 (median 0.3641) against 0.5. The calibration cells' ranges: `grad_share_low` 0.04978-0.1272, `grad_share_high` 0.2998-0.4738.

Every other v6 detector on the healthy held-out cells (fired / evaluated; v2's values): `loss_flat` 0/11, `loss_growth` 0/11, `oscillation_clipped` 0/11, `value_share_low` 0/11, `value_share_high` 0/11, `p_up_collapsed` 0/11, `p_up_constant` 0/11, `sigma_collapse` 0/11, `sigma_explode` 0/11, `gru_saturation` 0/11, `periods_at_bounds` 0/11, `lambda_at_clamp` 0/11, `gap_growth` 1/11, `val_far_below_baseline` 1/11, `loss_spike` 0/11, `divergence` 0/11.

### What the held-out cells show

- **`grad_share_low`: 0 of 11 fire, within budget.** Not shown to exceed the 5% budget: at this m the test calls "over budget" from 3 fires, with power 0.09 at a true 10%, 0.22 at a true 15%, 0.38 at a true 20%, 0.69 at a true 30%. The Clopper-Pearson upper end, 28.5%, is the rate the data exclude at 95%. The most extreme cell is H5:B:-9 at 0.04651, 4.7 times the threshold.
- **`grad_share_high`: 0 of 11 fire, within budget.** Not shown to exceed the 5% budget: at this m the test calls "over budget" from 3 fires, with power 0.09 at a true 10%, 0.22 at a true 15%, 0.38 at a true 20%, 0.69 at a true 30%. The Clopper-Pearson upper end, 28.5%, is the rate the data exclude at 95%. The most extreme cell is H11:B:-8 at 0.4645, 0.036 below the threshold.
- **Beyond the calibration windows.** A new window's statistic is more extreme than all 15 calibration windows with probability 1/16 if the windows are exchangeable, so about 0.7 of 11 held-out cells are expected there. Observed: `grad_share_low` 1 (H5:B:-9), `grad_share_high` 0 (none). Such a cell does not fire while the structural bound, not the most extreme calibration window, sets the threshold.
- **Where the smallest share sits.** In 10 of 11 healthy held-out cells the smallest judged core share is at the first judged epoch, and in all of them it is dir's: the end of the transient that the gate cuts, as on the calibration cells. So the gate value, more than the bound, sets the low side's margin on healthy runs.
- **v5 on the same cells** fires `grad_share_low` on 0 of 11 (pooled with NT-356's held-out cells: 0 of 14). At `PROBE_EVERY` 50 and LR 1e-3 its ungated floor does not misfire on these windows; on the stress cells it fired only at LR 5e-4 (analysis 5).

## Analysis 7: CPU weight scaling at the judged epochs

26 healthy cells (the 15 calibration cells and the healthy held-out cells). The factor is the most lenient one over a cell's judged epochs (v6) or its probed epochs (v5): `grad_share_low` fires for a weight factor below it, `grad_share_high` above it. Median [min, max]:

| term | v6 low | v5 low | v6 high | v5 high |
|---|---|---|---|---|
| point | 0.037 [0.0257, 0.118] | 0.0147 [0.0106, 0.0426] | 1.93 [1.15, 2.73] | 1.93 [1.15, 2.59] |
| dir | 0.112 [0.0612, 0.207] | 0.397 [0.111, 1] | 2.05 [1.11, 3.99] | 2.05 [1.11, 3.99] |
| crps | 0.0569 [0.0376, 0.0802] | 0.0208 [0.0146, 0.0416] | 3.5 [2.58, 4.58] | 3.18 [2.58, 4.53] |
| nll | 0.0519 [0.0364, 0.0839] | 0.0193 [0.0131, 0.0303] | 3.28 [1.63, 4.27] | 2.82 [1.17, 4.27] |

Pass rule (x0.001 fires low and x1000 fires high, every cell and core term): **PASS**.

## Analysis 8: v5 on the new held-out cells (information for the registration decision)

| detector | y/m (new) | p | CP 95% | pooled with NT-356's 3 | pooled p | pooled CP 95% |
|---|---|---|---|---|---|---|
| `grad_share_low` | 0/11 | 1 | [0.0%, 28.5%] | 0/14 | 1 | [0.0%, 23.2%] |
| `grad_share_high` | 0/11 | 1 | [0.0%, 28.5%] | 0/14 | 1 | [0.0%, 23.2%] |

v5's `grad_share_low` fires on the healthy held-out cells (cell: (index, clock)): none.

## Analysis 9: GPU time and the machine

- Occupancy 9,680 s (2.69 h) of the 10,800 s cap (launch cap 10,260 s); sum of process walls 9,680 s; 16 launches.
- Process walls by kind (min-max, n): pc 480-480 s (n 1); pe10 810-855 s (n 2); lr 615-675 s (n 2); heldout 525-600 s (n 11).
- `gpu_regime` (env.json, NT-416), read once at each cell's start, by link state:
  - ok: PCIe gen 1 x8 of gen 4 x16 at P2: 16 of 16 cells; GPU utilisation at the reading 2-33%; synced call 296-831 us.
- The driver's nvidia-smi log during the cells: the lowest PCIe link seen gen1x8; the peak GPU memory used 9,849-9,860 MiB.

## Deviations and notes

- **Matched clocks at `PROBE_EVERY` 10 (analysis 5) use epoch means.** `metrics.jsonl` logs each share as the mean over the epoch's probes; no per-probe share is stored. So the SPEC's "S1 and S3 at the same steps 50, 100, 150 and 200" is read as the epochs that hold those steps (indices 1-4): 4-5 probes each, against the twin's one probe. The table prints both sides' mean probe clocks and the ratio that the SPEC's c^2 model expects from those clocks alone, so the step-50 row (clocks 0.05-0.08 against 0.05) is read against that model ratio, not against 1. Descriptive only, as the SPEC says; no pass rule uses it.
- **A launch gate beyond the SPEC.** The lead's brief added "no full `pytest -n` suite running" to the SPEC's gates. Its first version (e8495902) also blocked a targeted `pytest <files> -n 4` of another agent; 433c60eb narrowed it to a full suite (no test file or node argument), as the lead's brief reads it (NT-428), before the first launch. Every cell ran under 433c60eb's gates; no SPEC rule changed.
- **`analyze_v6.py` was committed after its first use,** against SPEC "Order" 3 ("each committed before its first use"). The driver's pin (433c60eb) forbade any commit while the cells ran, from the first launch at 2026-12-09T05:55:14 to the last cell's end at 2026-12-09T08:40:14. So the script ran uncommitted on the partial cells, as a check during the run, and was committed in 07529f4b at 2026-12-09T08:41:13, after the driver stopped and before its final run, which wrote `analysis/`. After the first stress cell it gained descriptive columns only: the mean probe clock, the c^2 and step-count models' ratios, and the live alarm lines. The stress pass also reads the replayed fires, as SPEC analysis 5 says ("live and replayed"). No pass rule, threshold or statistic of the SPEC changed; the commit message says so. So QA can check the script only against the SPEC, not against a version committed before any result was seen.
- **Machine re-runs:** 0. **Manual stops:** 0. **Findings (failures not caused by the machine):** 0.
- **How the driver ended:** 2026-12-09T08:40:14 budget rule: occupancy 9680 s + projection 600 s > 10260 s; stop. Not launched: ['H12:H1:-4', 'H13:H2:-9', 'H14:H1:-5', 'H15:H1:-7', 'H16:H1:-3', 'H17:H1:-9', "H18:B':-6", 'H19:H1:-8', 'H20:A:-4', 'H21:A:-7', 'H22:H1:-2']. A cut of the held-out list by the budget or the window is not a deviation (SPEC "Deviations"); the items not launched are listed above.
- **The twins ran on NT-356's code** (e316be94), so a stress cell's difference from its twin mixes code drift, the fast path's run-to-run noise and the changed knob (SPEC "The cells").
- **The machine's slow regime** (NT-415, question N): every cell's `gpu_regime` is listed in analysis 9; the walls and epoch times here are slow-regime numbers and are not D-018 measurements.

## What this cannot show

- **The held-out rate at 5%.** With m = 11 healthy held-out cells, the test catches gross misses only (SPEC power table); the Clopper-Pearson upper ends above are the rates it excludes at 95%. Stating "at most 5%" needs m >= 59 cells on new windows: about 9.3 GPU-hours at this run's median held-out wall in the slow regime, more than the 3-hour cap, and more fresh windows than the stored year's 22 (STATUS question B).
- **Exchangeable windows of one year** (2025-10 to 2026-10): each fresh window shares about 25 of its 30 training days with a neighbouring grid's window, some of them calibration windows, so the held-out cells are not independent draws of a new year.
- **Other settings.** `PROBE_EVERY` 10 and main LR 5e-4 are two windows each: evidence, not a rate. Main LRs of 2.5e-4 and below are in effect never judged within 14 epochs. On other layouts the gate applies but the thresholds stay v2's placeholders. Other networks and the deterministic path are not covered.
- **A delay.** `grad_share_*` see nothing before the clock reaches 0.125: the start of epoch index 3 at the default LR (the held-out cells' first judged epoch). The preflight census and the value-share detectors still see the weights at the start (on the PC, `value_share_low` fired live at alarm epochs [1, 2, 3, 4]).
- **Sensitivity** to defects other than a loss weight (analysis 7, CPU) or the PC's dead-direction weight (GPU, one window).
- **The clock model** (the share as a function of the summed LR) is tested descriptively on four windows; the run-to-run noise of one epoch's share is not measured.

## For the lead

- **Registration.** v6 is frozen and loaded by path; registering it by name, or as the trainer's default, is the lead's decision (criterion 3). v2 stays the default (D-081, D-083).
- **NT-431** (from NT-426's QA): `scripts/calibrate_monitor.py` does not write `min_lr_sum`, and a negative, NaN, infinite, boolean or non-numeric `min_lr_sum` is refused at the first probed epoch rather than when the file loads. v6's value (0.125) is a valid float, so neither touches this study.
- **Items not launched:** H12:H1:-4, H13:H2:-9, H14:H1:-5, H15:H1:-7, H16:H1:-3, H17:H1:-9, H18:B':-6, H19:H1:-8, H20:A:-4, H21:A:-7, H22:H1:-2. The stated cap is spent: the launch cap leaves 580 s, less than the driver's projection for a held-out cell (the longest held-out wall, 600 s; the walls ran 525 s-600 s), so the committed driver stops at once by its budget rule. The 11 items need about 1.7 GPU-hours more at the median held-out wall, 4.4 hours in all: past the 3-hour cap, so the owner's decision (OPERATING_MODEL "Escalate to the owner"). With a grant, an addendum states the new cap and the driver's cap constant changes to it, both committed alone before the next launch; the driver then resumes at the first open item (`driver.py --not-after <end of the window>` in this worktree). The resumed cells run the same code, apart from the driver's cap, only if `git diff --quiet 433c60eb HEAD -- src configs scripts runs/experiments/monitor_v6/machine.py runs/experiments/monitor_v6/order.json runs/experiments/monitor_v6/cell_specs` is empty; their run ids carry the new HEAD, which the driver records as its pin.

## The launches

| launch | item | window | start (local) | status | wall s | cell |
|---|---|---|---|---|---|---|
| 1 | PC:B:-10 | B:-10 | 2026-12-09T05:55:14 | done | 480 | `20261209T005523Z-433c60eb-1a3eb385-dir_x0001__f-10__s0-ac86b2` |
| 2 | S1:A:-6 | A:-6 | 2026-12-09T06:03:29 | done | 855 | `20261209T010336Z-433c60eb-c33ff81d-pe10__f-6__s0-2d1d71` |
| 3 | S2:A:-10 | A:-10 | 2026-12-09T06:18:00 | done | 675 | `20261209T011807Z-433c60eb-6c20ea56-lr5e4__f-10__s0-2d1d71` |
| 4 | H1:H2:-10 | H2:-10 | 2026-12-09T06:29:30 | done | 585 | `20261209T012936Z-433c60eb-f02fac0a-probe__f-10__s12-dd1ef4` |
| 5 | H2:H2:-7 | H2:-7 | 2026-12-09T06:39:29 | done | 600 | `20261209T013936Z-433c60eb-67fbf2d9-probe__f-7__s12-dd1ef4` |
| 6 | H3:B':-9 | B':-9 | 2026-12-09T06:49:44 | done | 525 | `20261209T014951Z-433c60eb-e121cf27-probe__f-9__s0-d974a5` |
| 7 | H4:A:-5 | A:-5 | 2026-12-09T06:58:44 | done | 600 | `20261209T015850Z-433c60eb-a2f471a2-probe__f-5__s0-4b50c7` |
| 8 | S3:A:-3 | A:-3 | 2026-12-09T07:08:58 | done | 810 | `20261209T020906Z-433c60eb-2118cb63-pe10__f-3__s0-2d1d71` |
| 9 | S4:A:-8 | A:-8 | 2026-12-09T07:22:44 | done | 615 | `20261209T022251Z-433c60eb-f377543b-lr5e4__f-8__s0-2d1d71` |
| 10 | H5:B:-9 | B:-9 | 2026-12-09T07:33:14 | done | 600 | `20261209T023322Z-433c60eb-f7e1410f-probe__f-9__s0-025442` |
| 11 | H6:H2:-6 | H2:-6 | 2026-12-09T07:43:29 | done | 540 | `20261209T024335Z-433c60eb-2b90a58f-probe__f-6__s12-dd1ef4` |
| 12 | H7:B':-8 | B':-8 | 2026-12-09T07:52:44 | done | 555 | `20261209T025251Z-433c60eb-04ab52d3-probe__f-8__s0-d974a5` |
| 13 | H8:B:-3 | B:-3 | 2026-12-09T08:02:14 | done | 570 | `20261209T030221Z-433c60eb-0eed5a7c-probe__f-3__s0-025442` |
| 14 | H9:B':-10 | B':-10 | 2026-12-09T08:11:59 | done | 585 | `20261209T031205Z-433c60eb-b9e198b1-probe__f-10__s0-d974a5` |
| 15 | H10:B':-7 | B':-7 | 2026-12-09T08:21:59 | done | 540 | `20261209T032205Z-433c60eb-0f13112e-probe__f-7__s0-d974a5` |
| 16 | H11:B:-8 | B:-8 | 2026-12-09T08:31:14 | done | 540 | `20261209T033120Z-433c60eb-38215bc0-probe__f-8__s0-025442` |

## The driver's log (start, control, stops and findings)

```
2026-12-09T05:55:00 driver start: 27 items, pin 433c60eb631be922de225237d763585ca0c67e19, cap 10800 s, launch cap 10260 s, not after 2026-12-09T09:00:00, store D:\Разобрать\nt\nt_exp_421\runs; occupancy so far 0 s
2026-12-09T06:03:15 PC PASS: grad_share_low alarms (epoch, step, value): [(4, 172, 5.46117516933009e-05)]
2026-12-09T08:40:14 budget rule: occupancy 9680 s + projection 600 s > 10260 s; stop. Not launched: ['H12:H1:-4', 'H13:H2:-9', 'H14:H1:-5', 'H15:H1:-7', 'H16:H1:-3', 'H17:H1:-9', "H18:B':-6", 'H19:H1:-8', 'H20:A:-4', 'H21:A:-7', 'H22:H1:-2']
```

