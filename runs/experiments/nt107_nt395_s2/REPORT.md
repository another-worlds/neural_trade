# nt107_nt395_s2: REPORT (funnel stage 2 for NT-107 point (3) and NT-395; against SPEC.md of d02eca6d)

_Written by the lead from the text `experimenter-maths` returned; the harness refused the subagent's write of this file._

- **Setup:** Binance BTC/USDT 1-minute (`nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`, sha256 b2b28099...).
  - The timed layout of funnel_night_v1: train 30 days, val and cal 30,000 bars, OOS 14,851 bars, batch 1024, at most
    14 epochs.
  - The D-073 default network, a 60-bar window, horizons 10/15/20 minutes.
  - Seed 0, fast path: run-to-run noise is inside every difference.
- **Code:** pinned worktree `D:/Разобрать/nt/nt_exp_s2`, branch `nt395-s2`.
  - `src/` is that of 4d604034.
  - The SPEC was committed alone (d02eca6d, 10:24:31 local); then the scenario, driver and inputs (c0d9ba12, 10:26:52).
  - The first GPU launch was at 10:27:19. The run ids carry c0d9ba12; the results are in ce0a3dd6.
- **SPEC:** unchanged. The rules below are the SPEC's, applied as written.

## Answer

Both arms pass the stage-2 rule, on 7 folds. **The card verdict is `lead`.** A lead is not a win (D-084 reading 3).

| hypothesis (arm - control, 7 folds) | rule | mean | 95% t | folds > 0 | outcome |
|---|---|---|---|---|---|
| WS-crpss: h1 CRPSS | mean >= +0.010 and lower bound > 0 | +0.0102 | [+0.0027, +0.0178] | 6/7 | **pass** (at the effect) |
| WS-size: h1 size Spearman | mean >= +0.020 and lower bound > 0 | +0.0008 | [-0.0103, +0.0120] | 2/7 | fail |
| window_sigma guard: direction AUC | fails if upper bound < -0.005 | +0.0070 | [-0.0012, +0.0153] | 5/7 | holds |
| RF-crpss: h1 CRPSS | non-inferior if lower bound > -0.010 | -0.0006 | [-0.0023, +0.0011] | 2/7 | **pass** |
| RF-dir: direction AUC | non-inferior if lower bound > -0.005 | -0.0010 | [-0.0036, +0.0017] | 2/7 | **pass** |

- **`window_sigma` passes to stage 3** on h1 CRPSS alone, at exactly the minimum effect.
  - It improves the variance forecast at every horizon: h0 +0.0115 [+0.0057, +0.0173] (7/7 folds), h1 +0.0102, h2
    +0.0121 [+0.0026, +0.0215] (6/7).
  - It does not rank the size of moves better: h1 size +0.0008; h0 -0.0049 [-0.0111, +0.0013].
  - Its direction is not worse (+0.0070, the interval includes 0).
- **The network's variance head still loses to simple references, in every arm.** The references' h1 CRPSS on the same
  blocks: rv_gauss 0.0661 and HAR 0.0712.

  | h1 CRPSS | control | window_sigma | ratio_floor |
  |---|---|---|---|
  | the arm | 0.0513 | 0.0615 | 0.0507 |
  | minus rv_gauss | -0.0149 | -0.0046 | -0.0155 |
  | minus HAR | -0.0199 | -0.0097 | -0.0205 |

  `window_sigma` closes about two thirds of the gap to rv_gauss and half of the gap to HAR.
- **`ratio_floor` passes non-inferiority, because it changes almost nothing.**
  - Every fold's difference is at most 0.0073 in absolute value (direction, fold -9).
  - The sd of the fold differences is far below the SPEC's planning values: crpss 0.0019 against 0.0066, direction
    0.0028 against 0.0035.
- **The tries:** 2 arms; 4 decided hypotheses (WS-crpss, WS-size, RF-crpss, RF-dir) and 2 guard-rail checks
  (window_sigma's direction, and its CRPSS, moot once WS-crpss passed); 3 primary metrics.

## A stage 3 of window_sigma is a poor bet as specified

The screen's estimate sits at the minimum effect (+0.0102 against +0.010). It also passed a selection threshold, so it
is more likely too high than too low.

A stage 3 is judged by the comparator's rule (NT-032): confirmed only when the lower bound is at least +0.010.
`stage3_power.py` takes the noise this screen measured:

- the sd of a 1-seed fold difference, 0.0082;
- the within-fold seed sd, 0.0054 (from `power_inputs.json`);
- so an interaction sd of 0.0030.

| stage 3 design | P(confirm), true +0.0102 | true +0.015 | true +0.020 | true +0.025 |
|---|---|---|---|---|
| 5 folds x 3 seeds | 0.029 | 0.362 | 0.875 | 0.994 |
| 5 folds x 5 seeds | 0.030 | 0.467 | 0.949 | 1.000 |
| 7 folds x 3 seeds | 0.030 | 0.547 | 0.983 | 1.000 |

So a stage 3 at the SPEC's minimum effect confirms only if the true effect is about twice what this screen measured.
Only 5 never-scored blocks are left on this file (below), so the 7-fold row is not available on it.

## Secondaries (registered, not deciding)

| measure (mean over 7 folds) | control | window_sigma | ratio_floor | window_sigma - control | ratio_floor - control |
|---|---|---|---|---|---|
| \|ln E[r^2]/E[v]\| at h1 (adisp) | 0.2282 | 0.1192 | 0.2345 | -0.1090 [-0.2930, +0.0750], 2/7 | +0.0062 [-0.0177, +0.0302] |
| ln E[r^2]/E[v] at h1 (ldisp) | -0.0533 | -0.1016 | -0.0550 | -0.0483 [-0.2601, +0.1634] | -0.0017 [-0.0264, +0.0231] |
| coverage90 at h1 | 0.8992 | 0.8996 | 0.8994 | +0.0004 [-0.0005, +0.0013] | +0.0003 [-0.0006, +0.0011] |
| val_hd_loss at the served epoch | 0.0257 | 0.0242 | 0.0268 | -0.0015 [-0.0057, +0.0026] | +0.0011 [+0.0001, +0.0020], 7/7 |
| HD share of the validation loss | 0.0038 | 0.0042 | 0.0040 | +0.0004 [-0.0002, +0.0009] | +0.0002 [-0.0000, +0.0003] |

- **Dispersion (window_sigma's mechanism).** The mean dispersion error halves (0.2282 to 0.1192), but the interval
  includes 0 on 7 folds.
  - The clearest case is fold -2 (September 2026). There the control's E[r^2]/E[v] is 1.80, a variance too narrow by
    1.8 times, and window_sigma's is 1.06.
  - Yet fold -2's CRPSS does not move (0.0315 against 0.0312).
  - The largest CRPSS gains come on folds -10, -6 and -5 (+0.0225, +0.0174, +0.0146). There the ratio moves by 0.16,
    0.03 and 0.02. So the CRPSS gain is not explained by the level of dispersion alone.
- **On this layout the scale shift is small.** The control's E[r^2]/E[v] ranges 0.71-1.80 by fold, against 2.2-4.2 on
  capacity_v1's long-file folds (acc_recheck_v1 C1). This screen did not test window_sigma where its motivation is
  strongest.
- **The HD term** (NT-107's qa-deep caveat). No difference is read for window_sigma. ratio_floor's validation HD loss is
  higher on every fold, by 0.0011: descriptive only.
- **window_sigma's floor** (`WINDOW_SIGMA_FLOOR` 0.05, `artifacts/meta.json`): `n_floored` is 0 in every training and
  OOS block. It is 4 and 8 calibration windows on folds -10 and -9, and 43 validation windows on fold -2.
- **Training length.** Every cell stopped early, at epoch 7-9 of 14 (EARLY 6).
  - control and ratio_floor served epoch 2 (epoch 3 on fold -9).
  - window_sigma served epoch 1 in 6 of 7 folds (epoch 2 on fold -10).
  - At today's shared LR the best validation epoch comes after one or two passes, earliest under window_sigma. This
    fits the SPEC's warning that the shared, untested LR may not suit window_sigma.
- **Preflight and monitor.** All 21 cells passed the preflight under `block`. The only alarms are the skipped
  `grad_share_*` (the probe is off). No hard alarm.

## Material line (D-084 reading 2; the default strategy, mean over 7 folds, 95% t)

From the rescore `runs/scenarios/nt107_nt395_s2/rescore/nt107_nt395_s2_cost-20261205T080047Z/`. At fee 0 it reproduces
every cell's stored backtest exactly (max |diff| 0.0 over net Sharpe, total return and trade count).

| who | net Sharpe, cost 0 | P&L per block, cost 0 | net Sharpe, 10 bps per side | P&L per block, 10 bps per side | trades per block |
|---|---|---|---|---|---|
| control | +1.57 [-2.43, +5.57] | +1.22% [-2.06%, +4.49%] | -98.38 [-139.32, -57.43] | -58.55% [-73.37%, -43.74%] | 489 |
| window_sigma | +2.72 [-0.60, +6.04] | +2.17% [-0.39%, +4.74%] | -113.29 [-156.97, -69.61] | -63.95% [-75.83%, -52.07%] | 559 |
| ratio_floor | +1.46 [-1.79, +4.72] | +1.26% [-1.76%, +4.28%] | -99.37 [-139.54, -59.20] | -59.01% [-73.80%, -44.23%] | 495 |
| BH1 (buy-and-hold) | +1.97 [-2.50, +6.44] | +1.94% [-2.65%, +6.52%] | +1.79 [-2.68, +6.26] | +1.74% [-2.85%, +6.32%] | 1 |
| random entry at control's frequency | -0.25 [-0.55, +0.05] | -0.13% [-0.33%, +0.07%] | -117.41 [-157.39, -77.43] | -59.13% [-72.99%, -45.28%] | |
| random entry at window_sigma's | -0.09 [-0.56, +0.39] | -0.04% [-0.39%, +0.31%] | -124.20 [-167.11, -81.29] | -64.37% [-75.94%, -52.79%] | |
| random entry at ratio_floor's | -0.26 [-0.71, +0.18] | -0.13% [-0.49%, +0.22%] | -118.03 [-158.41, -77.65] | -59.43% [-73.46%, -45.40%] | |

- **At cost 0** no arm separates from buy-and-hold: every interval spans it.
- **The gross edge per trade:** control 0.43 bps [-0.25, +1.10], window_sigma 0.42 [-0.17, +1.01], ratio_floor 0.37
  [-0.21, +0.96]. This is the same 0.4-0.5 bps that vol_sizing_s1 found.
- **At 10 bps per side** every arm loses 58.6-64.0% of its equity per 10-day block. `window_sigma` loses most, because
  it trades most.
- The variance switch does not change what the strategy earns. The material line never decided a pass.

## Per-fold values (crpss / size / dir / E[r^2]/E[v] at h1)

| fold | OOS (2026) | control | window_sigma | ratio_floor |
|---|---|---|---|---|
| -10 | 01-07..01-17 | 0.1354 / 0.4760 / 0.5343 / 0.82 | 0.1579 / 0.4731 / 0.5566 / 0.98 | 0.1311 / 0.4740 / 0.5342 / 0.78 |
| -9 | 02-07..02-17 | 0.0216 / 0.2830 / 0.5549 / 0.90 | 0.0257 / 0.2814 / 0.5530 / 0.94 | 0.0226 / 0.2861 / 0.5476 / 0.92 |
| -8 | 03-10..03-20 | 0.0085 / 0.2591 / 0.5255 / 1.03 | 0.0171 / 0.2845 / 0.5393 / 0.91 | 0.0098 / 0.2592 / 0.5262 / 1.05 |
| -6 | 05-11..05-21 | 0.0851 / 0.2814 / 0.5153 / 0.71 | 0.1025 / 0.2681 / 0.5214 / 0.74 | 0.0839 / 0.2796 / 0.5153 / 0.71 |
| -5 | 06-11..06-21 | 0.0301 / 0.2360 / 0.5197 / 0.79 | 0.0447 / 0.2398 / 0.5167 / 0.77 | 0.0299 / 0.2376 / 0.5194 / 0.78 |
| -4 | 07-12..07-22 | 0.0466 / 0.3215 / 0.5300 / 0.89 | 0.0515 / 0.3164 / 0.5329 / 0.97 | 0.0463 / 0.3221 / 0.5308 / 0.91 |
| -2 | 09-12..09-22 | 0.0315 / 0.3948 / 0.5115 / 1.80 | 0.0312 / 0.3941 / 0.5203 / 1.06 | 0.0309 / 0.3914 / 0.5110 / 1.79 |

The run ids are in `results.json` (`cells.<arm>.<fold>.run`) and `cells_wall.tsv`.

## The folds left for a stage 3 (SPEC "The fold audit"; `fold_audit.py`)

This screen used set A only, whose OOS blocks earlier exploration had already used. **Exactly 5 OOS blocks of the
Binance file remain never scored for a forecast choice**, the minimum one stage 3 needs (D-046):

| slot | OOS anchors |
|---|---|
| B'(-1) | 2025-12-17 21:41 .. 12-28 05:11 (scored by nothing) |
| B'(5), set B fold -5 | 2026-06-21 12:59 .. 07-01 20:29 |
| B'(6), set B fold -4 | 2026-07-22 11:32 .. 08-01 19:02 |
| B'(7), set B fold -3 | 2026-08-22 10:05 .. 09-01 17:35 |
| B'(8), set B fold -2 | 2026-09-22 08:38 .. 10-02 16:08 |

- The funnel's CPU confirmation scored price-only models on B'(5..8), and NT-370's monitor-only cells scored the first
  halves of B'(5), B'(6) and B'(8). No network choice used them.
- After one stage 3 nothing fresh is left on this file except the lockbox. This is evidence for owner question B.

## GPU time and the machine

- **8,662 s = 2.41 GPU-hours (144 minutes) of the 2.5-hour cap.** That is 21 launches and 21 done cells, with no
  failure, retry or finding (`cells_wall.tsv`, `driver_log.txt`).
- **Budget rule.** The driver ran folds -10, -6, -2, -8, -4, -9 and -5. It stopped before fold -3: 8,662 s + 3 x 382 s
  > 9,000 s.
- **Walls:** 324-548 s per cell, median 382 s.
- **Step time.** The median `sec_per_step` per arm was 0.72-0.76 s, against about 0.43 s on a quiet machine
  (funnel_night_v1). The CPU load from other agents was 4-52% before the launches, so the screen reached 7 folds
  rather than 9. This is descriptive, not a timing study.
- **Checks before every launch passed, with no wait:** GPU median sm at most 3%, fb at most 578 MB, commit 27.2-52.5
  GB, C: 13.1-14.5 GB free. One GPU job at a time, no test suite, and the owner's other project untouched.
- **Before any GPU time (CPU):** the preflight check of the three arms (about 50 s each, no finding), the power
  inputs and the fold audit. The rescore took about 3 minutes.

## Deviations from the SPEC

None in the rules, the arms, the folds, the order or the budget. Notes:

1. The number of folds is 7, set by the budget rule (the SPEC's expectation was 6-9).
2. The first cell ran at 0.89 s per step under 52% CPU load. The rule's projection (15 x 548 s < 9,000 s) allowed the
   screen to continue.
3. The buy-and-hold line is keyed `BH1` in `results.json` and on the card, the hub's name for it. It is the scorer's
   buy-and-hold on the same blocks.

## Limitations

- **One seed, fast path.** Run-to-run noise is inside every difference (D-082), and this is a screen, not a verdict.
- **Shared LR.** All arms trained at LR 1e-3 and indicator LR 5e-3, untested per arm (D-086). window_sigma's best epoch
  is the first in 6 of 7 folds.
- **The layout.** The Binance timed layout keeps the training block next to the OOS block, so the dollar-scale shift
  window_sigma was built for is small here (above).
- **Data.** One year of one market (OOS blocks 2026-01 to 2026-09).

## What it means for the backlog

- **NT-107 (3):** a lead.
  - Before any stage 3, choose window_sigma's LR by the range test or a 3-value sweep on the screen layout (the SPEC
    and OPERATING_MODEL require it anyway). If a better LR lifts the effect toward +0.02, a stage 3 has power (0.88 at
    +0.020 with 5 folds x 3 seeds). At the measured +0.010 it has about 3%.
  - The stage 3 itself is about 30 deterministic cells, about 4-5 GPU-hours (an estimate). That is over the 3-hour cap,
    so it needs the owner. It would use the last 5 fresh blocks on this file.
  - A layout with the long-block scale shift, the long file or 2022-2025 Binance after question B, is where
    window_sigma's motivation is.
- **NT-395:** a lead for non-inferiority. The floor changes forecasts by at most a few thousandths here.
  - Its acceptance asks for a 3-seed deterministic stage 3 with its own margins.
  - That stage 3 can share NT-107's control cells.
  - Given differences that small, the lead may weigh whether a separate GPU confirmation of a robustness guard is worth
    the last fresh blocks.

## Files

- `SPEC.md` (d02eca6d, alone).
- Committed in c0d9ba12:
  - `power_inputs.py`, `.json` and `.txt`; `fold_audit.py`, `.json` and `.txt`; `preflight_check.py` and `.json`;
  - `make_fold_specs.py`, `fold_specs/`, `driver.py`;
  - `configs/scenarios/nt107_nt395_s2.yaml`, `configs/strategy_studies/nt107_nt395_s2_cost.yaml`.
- Committed in ce0a3dd6:
  - `analyze.py` with `results.json` and `tables.txt`; `stage3_power.py` with `stage3_power.json`;
  - `figure.py` with `nt107_nt395_s2.png`; `make_card.py` with `card.json`;
  - `cells_wall.tsv`, `driver_log.txt`;
  - the cells' light files under `runs/scenarios/nt107_nt395_s2/` (21 cells, the rescore and the engine's spec
    snapshots).
- The weights and predictions stay in the worktree (NT-010).

## Lead's check (2026-12-05, before the merge)

- The lead recomputed the pass table from the per-cell values in `results.json` at full precision, independently of its
  `pairs` block. Every row is identical. WS-crpss is +0.010228 [+0.002664, +0.017792], 0.00023 above its minimum effect.
  RF-crpss is -0.000602 [-0.002320, +0.001116] and RF-dir -0.000960 [-0.003594, +0.001674].
- `dir` equals the mean of `auc_h0`, `auc_h1` and `auc_h2` in all 21 cells. The served epochs, the references' h1
  CRPSS and the preflight mode (`block`, all passed) match the text above.
- The cells' own `wall_s` sum to 8,302 s, against the driver's 8,662 s. The driver also times process start and TF
  import, about 17 s per launch. The budget counted the larger figure.
