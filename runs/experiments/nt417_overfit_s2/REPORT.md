# nt417_overfit_s2: REPORT (funnel stage 2 for NT-417: more training data or less capacity, against the overfitting from the first steps)

- **SPEC:** `SPEC.md`, committed alone in b776b820 before any GPU time. The scripts (driver, analysis, figure, card, tables) were committed in 98ced76e at 00:38:58, before the first launch at 01:05:00.
- **Code:** every new cell ran on commit 1ba20f8e, whose `src/` equals 4f2e646a's. The 7 reused control cells ran on 4d604034's `src/`; the identity check below shows the two train the golden record identically.
- **Stage 2 of the funnel** (D-072): 1 seed, the fast path. A pass would be a lead, not a win (D-084).

## The answer

- **train90** (a 90-day training block, 3x control's): **stopped: undecided**. The mean d is +0.0072 [-0.0026, +0.0171] on 7 folds, 5 of 7 above 0. The mean is below the +0.010 minimum effect, and the interval holds both 0 and +0.010, so the screen makes no claim (SPEC "What the screen can claim").
- **compact** (no attention, mean pooling: no weights tied to a window position): **stopped: not a lever at +0.010**. The mean d is +0.0022 [-0.0042, +0.0085] on 9 folds, 6 of 9 above 0. A gain of +0.010 in h1 CRPSS is excluded at 95% on this layout.
- **train60** (a 60-day block) **did not run.** The driver's tail rule: "tail: used 167.9 + 5 x 10.2 > 180 min: train60 does not run".
- **No arm passes.** No default changes and no stage 3 follows. The hub card shows train90 -> stopped (SPEC "The pass rule": the passing arm with the largest d, else train90).
- **Every new cell trained** (18 launches, failed 0, no re-run). Every cell ran under `PREFLIGHT: block` and passed; no collapse ({"train90": [], "compact": [], "train60": []}).
- **GPU time:** 167.9 of 180 summed cell-minutes, one cell at a time.

## What the arms did (exploratory; the served points and the secondaries decide nothing)

- **train90 trains to a later point in steps, not in epochs.** Its served epoch is [1, 1, 2, 1, 2, 2, 2] on folds [-8, -7, -6, -5, -4, -3, -2] (3 at epoch 1), control's [2, 2, 2, 2, 2, 2, 2]. In training steps that is a median 254 against 86. On the folds served at epoch 1, no better point inside the first epoch is tested: the early stopping looks once per epoch.
- **train90's direction rose on 6 of 7 folds:** g = +0.0087 [+0.0030, +0.0144] in the mean AUC of h0-h2 (the SPEC's guard), with h1 AUC +0.0094 [+0.0035, +0.0152] and h2 AUC +0.0101 [+0.0023, +0.0179]. Its h1 sigma is more dispersed: sigma_dispersion +0.1194 [+0.0499, +0.1890]. These are a guard and secondaries, 1 seed, on set A's folds, which earlier screens used.
- **compact memorises less, and its forecast barely moves.** From the served epoch to the stop, its validation CRPS rises by a factor of 1.174 against control's 1.298. At the stop its training direction loss is 1.629 against 1.034, and its validation direction loss 2.372 against 3.331 (means). It is served later: a median 129 steps against 86. Yet h1 CRPSS moves by +0.0022, and its direction g is +0.0028 [-0.0048, +0.0105] (6 of 9 folds above 0).
- **Multiplicity:** of the 20 paired secondary intervals in the tables below, 5 exclude 0: train90 auc_h1, train90 auc_h2, train90 sigma_dispersion_h1, compact crpss_c_h0, compact crpss_c_h2. About 1.0 would by chance alone at 95%, and the three AUCs of one arm share most of their information.
- **Served epochs against the SPEC's expectation** (train90 and train60 about 1-2, control 2, compact 2-4): train90 1-2, control 2-3, compact 2-5.
- **The levels:** on its folds train90 closes 0.39 of control's gap to HAR in crpss_c, compact 0.12. Both arms still trail rv_gauss and HAR there.
- **The yardstick shift of train90:** its stored h1 CRPSS minus crpss_c is +0.0159 [-0.0290, +0.0609], and its const_var CRPS ratio per fold is 0.9369 to 1.1006. The stored CRPSS of a data arm is not comparable with control's; the primary uses crpss_c.
- **Fold -10:** the temperature fit found no direction signal at h1 and h2 for control ({"h0": "ok", "h1": "none", "h2": "none"}) and compact ({"h0": "ok", "h1": "none", "h2": "none"}) alike: a property of the fold (D-066).

## Tables (report_tables.py, from results.json)

### Outcome per arm (crpss_c: h1 CRPSS on control's 30-day const_var of the fold)

| arm | complete folds | mean d [95% CI] | sd | folds d > 0 | mean g (dir AUC) [95% CI] | guard | collapse | outcome |
|---|---|---|---|---|---|---|---|---|
| train90 | 7 (-8, -7, -6, -5, -4, -3, -2) | +0.0072 [-0.0026, +0.0171] | 0.0106 | 5/7 | +0.0087 [+0.0030, +0.0144] | holds | none | stopped: undecided |
| compact | 9 (-10, -9, -8, -7, -6, -5, -4, -3, -2) | +0.0022 [-0.0042, +0.0085] | 0.0082 | 6/9 | +0.0028 [-0.0048, +0.0105] | holds | none | stopped: not a lever at +0.010 |
| train60 | 0 () | | | | | | | no outcome: 0 complete folds (fewer than 5) |

Missing folds (planned, not complete): train90: none; compact: none; train60: [-9, -8, -7, -6, -5, -4, -3, -2]

### Per fold

| arm | fold | crpss_c arm | crpss_c control | d | stored crpss arm | const_var ratio | dir arm | dir control | g | served arm (steps) | served control (steps) | epochs run arm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train90 | -8 | +0.0113 | +0.0085 | +0.0028 | +0.0368 | 1.0265 | 0.5373 | 0.5255 | +0.0118 | 1 (127) | 2 (86) | 7 |
| train90 | -7 | +0.1509 | +0.1423 | +0.0086 | +0.0937 | 0.9369 | 0.5442 | 0.5336 | +0.0105 | 1 (127) | 2 (86) | 7 |
| train90 | -6 | +0.1138 | +0.0851 | +0.0287 | +0.1360 | 1.0257 | 0.5290 | 0.5153 | +0.0137 | 2 (254) | 2 (86) | 8 |
| train90 | -5 | +0.0293 | +0.0301 | -0.0009 | +0.1180 | 1.1006 | 0.5259 | 0.5197 | +0.0062 | 1 (127) | 2 (86) | 7 |
| train90 | -4 | +0.0437 | +0.0466 | -0.0030 | +0.0951 | 1.0568 | 0.5263 | 0.5300 | -0.0037 | 2 (254) | 2 (86) | 8 |
| train90 | -3 | +0.1561 | +0.1454 | +0.0106 | +0.1262 | 0.9658 | 0.5148 | 0.5006 | +0.0142 | 2 (254) | 2 (86) | 8 |
| train90 | -2 | +0.0353 | +0.0315 | +0.0038 | +0.0460 | 1.0112 | 0.5200 | 0.5115 | +0.0085 | 2 (254) | 2 (86) | 8 |
| compact | -10 | +0.1411 | +0.1354 | +0.0057 | +0.1411 | 1.0000 | 0.5612 | 0.5343 | +0.0269 | 3 (129) | 2 (86) | 9 |
| compact | -9 | +0.0135 | +0.0216 | -0.0081 | +0.0135 | 1.0000 | 0.5561 | 0.5549 | +0.0012 | 3 (129) | 3 (129) | 9 |
| compact | -8 | +0.0109 | +0.0085 | +0.0024 | +0.0109 | 1.0000 | 0.5264 | 0.5255 | +0.0009 | 2 (86) | 2 (86) | 8 |
| compact | -7 | +0.1354 | +0.1423 | -0.0069 | +0.1354 | 1.0000 | 0.5334 | 0.5336 | -0.0002 | 2 (86) | 2 (86) | 8 |
| compact | -6 | +0.0921 | +0.0851 | +0.0070 | +0.0921 | 1.0000 | 0.5159 | 0.5153 | +0.0006 | 2 (86) | 2 (86) | 8 |
| compact | -5 | +0.0488 | +0.0301 | +0.0186 | +0.0488 | 1.0000 | 0.5115 | 0.5197 | -0.0082 | 3 (129) | 2 (86) | 9 |
| compact | -4 | +0.0420 | +0.0466 | -0.0046 | +0.0420 | 1.0000 | 0.5261 | 0.5300 | -0.0040 | 2 (86) | 2 (86) | 8 |
| compact | -3 | +0.1493 | +0.1454 | +0.0039 | +0.1493 | 1.0000 | 0.5082 | 0.5006 | +0.0076 | 5 (215) | 2 (86) | 11 |
| compact | -2 | +0.0329 | +0.0315 | +0.0014 | +0.0329 | 1.0000 | 0.5122 | 0.5115 | +0.0008 | 3 (129) | 2 (86) | 9 |

### Levels on one yardstick (mean crpss_c over the arm's folds)

| arm | arm | control | rv_gauss | HAR | control's gap to HAR | share of the gap the arm closes |
|---|---|---|---|---|---|---|
| train90 | +0.0772 [+0.0205, +0.1338] | +0.0699 [+0.0185, +0.1214] | +0.0826 | +0.0887 | +0.0187 | +0.39 |
| compact | +0.0740 [+0.0308, +0.1172] | +0.0718 [+0.0288, +0.1149] | +0.0850 | +0.0905 | +0.0186 | +0.12 |

### The yardstick shift of the data arms (stored h1 CRPSS minus crpss_c)

- train90: +0.0159 [-0.0290, +0.0609]; const_var CRPS ratio (arm block / control block) 0.9369 .. 1.1006

### Secondaries (mean over the arm's folds; paired arm - control with its 95% CI)


train90 (folds [-8, -7, -6, -5, -4, -3, -2]; served at epoch 1: arm 3, control 0; censored: arm [], control [])

| metric | arm mean | arm median | control mean | control median | paired arm - control |
|---|---|---|---|---|---|
| served | 1.5714 | 2.0000 | 2.0000 | 2.0000 |  |
| served_steps | 199.5714 | 254.0000 | 86.0000 | 86.0000 |  |
| ran | 7.5714 | 8.0000 | 8.0000 | 8.0000 |  |
| crpss_c_h0 | 0.0816 | 0.0529 | 0.0730 | 0.0515 | +0.0086 [-0.0010, +0.0181] |
| crpss_c_h2 | 0.0744 | 0.0406 | 0.0671 | 0.0427 | +0.0073 [-0.0047, +0.0192] |
| size | 0.3461 | 0.3048 | 0.3392 | 0.2994 | +0.0069 [-0.0053, +0.0191] |
| ldisp | 0.0010 | -0.0614 | 0.0258 | -0.1113 | -0.0248 [-0.2025, +0.1529] |
| adisp | 0.2491 | 0.2527 | 0.2812 | 0.2405 | -0.0321 [-0.1991, +0.1349] |
| auc_h0 | 0.5260 | 0.5271 | 0.5193 | 0.5212 | +0.0067 [-0.0002, +0.0137] |
| auc_h1 | 0.5297 | 0.5294 | 0.5203 | 0.5218 | +0.0094 [+0.0035, +0.0152] |
| auc_h2 | 0.5289 | 0.5234 | 0.5188 | 0.5160 | +0.0101 [+0.0023, +0.0179] |
| cov90_h1 | 0.9012 | 0.9007 | 0.9015 | 0.9029 | -0.0003 [-0.0015, +0.0010] |
| sigma_dispersion_h1 | 0.4226 | 0.4086 | 0.3032 | 0.2936 | +0.1194 [+0.0499, +0.1890] |
| fit_val_served_over_e1 | 0.9970 | 1.0000 | 0.9852 | 0.9878 |  |
| fit_val_stop_over_served | 1.2600 | 1.2634 | 1.2963 | 1.3032 |  |
| fit_train_stop_over_e1 | 0.6181 | 0.6319 | 0.5722 | 0.5679 |  |
| train_dir_e1 | 2.0740 | 2.0738 | 2.0723 | 2.0723 |  |
| train_dir_stop | 1.0907 | 1.1607 | 1.0206 | 0.9214 |  |
| val_dir_e1 | 2.0768 | 2.0767 | 2.0804 | 2.0805 |  |
| val_dir_stop | 3.2845 | 3.3508 | 3.3913 | 3.4757 |  |
| pred_scale | 186.1228 | 205.4393 | 169.4774 | 168.8753 |  |
| epoch_s_med | 79.9119 | 82.1791 | 31.5779 | 30.7962 |  |
| sec_per_step_med | 0.6292 | 0.6471 | 0.7344 | 0.7162 |  |
| wall_s | 766.0864 | 783.7582 | 385.4807 | 378.3840 |  |

direction-signal states (arm): {"-8": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-7": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-6": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-5": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-4": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-3": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-2": {"h0": "ok", "h1": "ok", "h2": "ok"}}

compact (folds [-10, -9, -8, -7, -6, -5, -4, -3, -2]; served at epoch 1: arm 0, control 0; censored: arm [], control [])

| metric | arm mean | arm median | control mean | control median | paired arm - control |
|---|---|---|---|---|---|
| served | 2.7778 | 3.0000 | 2.1111 | 2.0000 |  |
| served_steps | 119.4444 | 129.0000 | 90.7778 | 86.0000 |  |
| ran | 8.7778 | 9.0000 | 8.1111 | 8.0000 |  |
| crpss_c_h0 | 0.0800 | 0.0506 | 0.0745 | 0.0515 | +0.0055 [+0.0005, +0.0104] |
| crpss_c_h2 | 0.0753 | 0.0444 | 0.0690 | 0.0427 | +0.0063 [+0.0000, +0.0126] |
| size | 0.3536 | 0.2943 | 0.3481 | 0.2994 | +0.0055 [-0.0061, +0.0170] |
| ldisp | -0.0240 | -0.1313 | -0.0128 | -0.1113 | -0.0113 [-0.0826, +0.0601] |
| adisp | 0.2446 | 0.1787 | 0.2516 | 0.2045 | -0.0070 [-0.0742, +0.0601] |
| auc_h0 | 0.5252 | 0.5217 | 0.5235 | 0.5212 | +0.0017 [-0.0036, +0.0070] |
| auc_h1 | 0.5306 | 0.5289 | 0.5258 | 0.5288 | +0.0048 [-0.0036, +0.0133] |
| auc_h2 | 0.5279 | 0.5231 | 0.5259 | 0.5272 | +0.0020 [-0.0078, +0.0118] |
| cov90_h1 | 0.9005 | 0.9028 | 0.9002 | 0.9029 | +0.0002 [-0.0005, +0.0010] |
| sigma_dispersion_h1 | 0.3581 | 0.3389 | 0.3155 | 0.3154 | +0.0426 [-0.0030, +0.0882] |
| fit_val_served_over_e1 | 0.9892 | 0.9890 | 0.9833 | 0.9867 |  |
| fit_val_stop_over_served | 1.1740 | 1.1740 | 1.2985 | 1.3032 |  |
| fit_train_stop_over_e1 | 0.7077 | 0.7336 | 0.5715 | 0.5679 |  |
| train_dir_e1 | 2.0728 | 2.0724 | 2.0730 | 2.0723 |  |
| train_dir_stop | 1.6290 | 1.6804 | 1.0343 | 0.9371 |  |
| val_dir_e1 | 2.0801 | 2.0807 | 2.0800 | 2.0805 |  |
| val_dir_stop | 2.3724 | 2.4364 | 3.3306 | 3.2974 |  |
| pred_scale | 185.3917 | 172.2501 | 185.3917 | 172.2501 |  |
| epoch_s_med | 30.3696 | 31.6309 | 32.4792 | 31.3468 |  |
| sec_per_step_med | 0.7063 | 0.7356 | 0.7553 | 0.7290 |  |
| wall_s | 410.0293 | 409.9702 | 412.0010 | 391.5232 |  |

direction-signal states (arm): {"-10": {"h0": "ok", "h1": "none", "h2": "none"}, "-9": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-8": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-7": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-6": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-5": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-4": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-3": {"h0": "ok", "h1": "ok", "h2": "ok"}, "-2": {"h0": "ok", "h1": "ok", "h2": "ok"}}

### The material line (nt417_overfit_s2_cost-20261209T001933Z; at cost 0 the rescore reproduces the stored backtests to 0)

| arm's folds | who | cost (bps per side) | net Sharpe [95% CI] | P&L per block, % [95% CI] | trades per block | gross edge per trade, bps | random entry: net Sharpe, P&L % |
|---|---|---|---|---|---|---|---|
| train90 | train90 | 0 | +3.79 [-0.64, +8.22] | +2.94 [-1.22, +7.09] | 446 | +0.79 | -0.27, -0.11 |
| train90 | train90 | 10 | -88.13 [-109.51, -66.76] | -55.66 [-69.61, -41.71] | 446 | +0.79 | -107.81, -56.91 |
| train90 | control@train90 | 0 | +0.91 [-4.33, +6.16] | +0.32 [-4.05, +4.69] | 441 | +0.31 | -0.11, -0.04 |
| train90 | control@train90 | 10 | -90.42 [-113.71, -67.13] | -56.52 [-69.12, -43.92] | 441 | +0.31 | -109.18, -57.02 |
| train90 | buy-and-hold@train90 | 0 | +4.30 [-2.09, +10.68] | +5.15 [-2.66, +12.95] |  |  |  |
| train90 | buy-and-hold@train90 | 10 | +4.11 [-2.28, +10.51] | +4.94 [-2.86, +12.74] |  |  |  |
| train90 | train90 - control (paired, descriptive) | 0 | +2.88 [-0.39, +6.15] | | | | |
| compact | compact | 0 | +2.56 [-0.44, +5.55] | +1.92 [-0.70, +4.53] | 494 | +0.52 | -0.13, -0.04 |
| compact | compact | 10 | -96.38 [-122.78, -69.98] | -59.50 [-70.68, -48.31] | 494 | +0.52 | -115.71, -60.05 |
| compact | control@compact | 0 | +1.14 [-2.83, +5.11] | +0.78 [-2.69, +4.26] | 503 | +0.36 | -0.10, -0.03 |
| compact | control@compact | 10 | -98.69 [-129.24, -68.14] | -60.08 [-71.78, -48.39] | 503 | +0.36 | -117.86, -60.61 |
| compact | buy-and-hold@compact | 0 | +3.79 [-0.92, +8.50] | +4.40 [-1.37, +10.18] |  |  |  |
| compact | buy-and-hold@compact | 10 | +3.61 [-1.10, +8.32] | +4.20 [-1.57, +9.97] |  |  |  |
| compact | compact - control (paired, descriptive) | 0 | +1.41 [-0.36, +3.19] | | | | |

### Cost

- GPU time 167.9 of 180 summed cell-minutes, one cell at a time (18 launches; failed launches 0: [])

| arm | cells | launch wall, median s | launch wall, sum min | epoch s, median | commit at launch, median GB | commit rise during a cell, median GB | peak commit, max GB | PCIe link |
|---|---|---|---|---|---|---|---|---|
| control | 2 | 404 | 13.5 | 31.0 | 25.8 | 22.3 | 49.6 | gen1 x8 |
| train90 | 7 | 796 | 91.0 | 82.2 | 24.5 | 31.5 | 69.5 | gen1 x8 |
| compact | 9 | 424 | 63.4 | 31.6 | 24.6 | 19.9 | 67.6 | gen1 x8 |

machine_log.tsv: 188 rows; commit max 69.08 GB; C: free min 16.65 GB; GPU memory max 9856.0 MB; PCIe ['gen1 x8']

Checks: {"config": 18, "blocks": 18, "references": 16, "yardstick": 18, "steps_per_epoch_measured": {"control": [43], "train90": [127], "compact": [43], "train60": []}, "steps_per_epoch_equals_spec": true}; preflight exempt: []; failed cells: []
Card: train90 -> stopped

## The material line, read

- At cost 0, train90's default strategy makes a net Sharpe of +3.79 [-0.64, +8.22], control on the same folds +0.91 [-4.33, +6.16], and buy-and-hold +4.30 [-2.09, +10.68]. The paired difference to control, +2.88 [-0.39, +6.15], is descriptive and decides nothing.
- At 10 bps per side every network row loses: train90 -55.66 [-69.61, -41.71]% per block at 446 trades per block, with a gross edge of +0.79 bps per trade against 20 bps of round-trip cost. compact: -59.50 [-70.68, -48.31]%. Buy-and-hold keeps +4.94 [-2.86, +12.74]% (question L).

## Cost

- **GPU time:** 10074 s = 167.9 summed cell-minutes of 180, in 18 launches, one at a time. The 2-slot gain g is not measured (results.json records g = 1 for 1 slot).
- **Walls:** a train90 cell takes a median 796 s, 1.97x a control cell's 404 s; compact 424 s (1.05x). Steps per epoch, measured from each cell's steps.jsonl, equal the SPEC's: {"control": [43], "train90": [127], "compact": [43], "train60": []}.
- **Memory:** the commit charge rose during a cell by a median 31.5 GB for train90, 22.3 GB for control and 19.9 GB for compact; the SPEC estimated 1-2 GB more for a 90-day cell, not measured then. These readings include other processes on the machine (the implementer's tests ran between and beside the cells). The peak was 69.5 GB; C: never fell below 16.65 GB free; the GPU memory peaked at 9856 MB.
- **Waits:** the driver ran from 01:01:13 to 05:13:35 (252.4 min). The cells ran 167.9 min of it (66.5%); 83.5 min went to the launch gate. The gate waited 12 times, 12 of them for a pytest run with -n and 0 for the commit charge (the SPEC's gate, after RUNBOOK: a GPU cell launches only while no full suite runs).
- **PCIe link:** gen1 x8 at every launch and every minute: the machine's slow regime (NT-415, question N). Every wall here is a slow-regime wall.
- **CPU work, not GPU time:** the identity check's record 299.3 s and verify 221.4 s (peak commit 60.96 and 52.58 GB), the preflight censuses train60 66.1 s, train90 0.0 s (from the cache), compact 59.5 s, the rescore and the analysis.

## Checks

- **Identity** (equal: the reuse holds): the golden record of the stored cells' code (`nt_exp_s2` at 69fc951b, `src/` = 4d604034) and of this worktree's (192af427) are equal in 466 arrays at atol 0, rtol 0.
- **Preflight** (every configuration passes): train60: pass, 0 violations, 0 warnings, census key 458826684cb2; train90: pass, 0 violations, 0 warnings, census key 458826684cb2 (cached); compact: pass, 0 violations, 0 warnings, census key 1560ebcb3d49. The LR-band check (advisory): train60 no_band_for_configuration, train90 no_band_for_configuration, compact no_band_for_configuration.
- **The analysis** ({"config": 18, "blocks": 18, "references": 16, "yardstick": 18, "steps_per_epoch_equals_spec": true}): every new cell's config and blocks equal control's of its fold outside the arm's keys; the references agree; control's and compact's stored h1 CRPSS are recomputed from crpss_c to 1e-12; at cost 0 the rescore reproduces the stored backtests to 0.

## Deviations from the SPEC

1. **One cell at a time** (the lead, 2026-12-09, before the first launch): NT-356 measured that two cells in parallel over-fill the GPU memory on this layout (branch nt-356, `runs/experiments/monitor_v5/REPORT.md`, "Deviations" 1). So the second slot, its F1 memory check and the 2-slot gain g were not used; GPU time is the sum of the walls, which with one slot equals the union of the launch intervals.
2. **The cap's reading.** The lead read the cap as 180 summed cell-minutes, train60 only if the core left room. The SPEC said that under a summed reading "the tail does not run"; the driver applied the tail rule instead. With one slot the two readings coincide, and train60 did not run under either.
3. **The new control cells' config check** compares them with the stored fold -8 control cell and frees `FOLD_INDEX` (it must equal the cell's fold), besides the paths. The SPEC said "differ in the paths only", which no cell of another fold can meet.
4. **After the results were read:** `analyze.py`'s check `steps_per_epoch_equals_spec` was fixed to skip an arm without cells (it read false only because train60 has none); `figure.py` draws one line per distinct pair of served steps with its fold count, and puts train60's note in paper coordinates with the driver log's tail line. No number and no rule changed.
5. **The figure's PNG** comes from `figure.py`'s `render_png`, not `leaderboard_fig.write_png`: on this machine Edge's launcher returns before the headless browser has written the PNG, so `write_png` finds no file, deletes the page under the browser and returns False every time (a finding for the lead; `src/` is not this study's to edit). `render_png` passes the same arguments and waits for the file.

## What it means (SPEC "What a pass would mean": no arm passes)

- **compact:** removing the time-tied weights is not a lever of +0.010 in h1 CRPSS on this layout, though it cuts the memorisation the stop-over-served ratios show. This is the screen result for NT-105 point (3) (off-plan, D-077) at that effect on this layout.
- **train90:** undecided. Three times the data moved the served point later in steps and did not reach the minimum effect in mean. A stage 3 of a long block cannot run on this file (SPEC: only 4 of the 5 never-scored blocks hold a 90-day training block); it needs question B's data.
- **train60:** no outcome.
- **Next candidates** (SPEC): the objective (the direction term memorises most), dropout (no Config field), a smaller trunk (`gru_small` lacks `VARIANCE_CONTEXT`). train90's direction and sigma-dispersion secondaries are exploratory leads for the lead to weigh, not results.

## Not claimed, not verified

- No verdict; 1 seed; the shared LR (1e-3) is untested per arm; the fast cuDNN path, not the deterministic one.
- For compact, which of its two switches carries what effect.
- Anything on other layouts, the reference setup, the long file, or knobs outside the arms.
- The commit rise of a 90-day cell alone: the readings include other processes.
- The hub card's check ran against this text (`make_card.py <text>`), not against REPORT.md itself.

## Tries

- This screen: 2 arms ran (train90, compact), each with 1 decided hypothesis on 1 primary, 1 direction guard and 1 collapse check; train60 did not run. Set A's blocks carried earlier tries (SPEC "Tries").

## Files

- `SPEC.md`, `spec_inputs.*`, `make_cell_specs.py`, `cell_specs/`, `nt417_machine.py`, `identity_check.*`, `preflight_check.*`, `driver.py`, `cells_wall.tsv`, `driver_log.txt`, `machine_log.tsv`, `analyze.py`, `results.json`, `tables.txt`, `report_tables.py`, `report_text.py`, `figure.py`, `nt417_overfit_s2.png`, `make_card.py`, `card.json`.
- The cells: `runs/scenarios/nt417_overfit_s2/` (18 cells; the rescore `nt417_overfit_s2_cost-20261209T001933Z`). The 7 reused control cells: `runs/scenarios/nt107_nt395_s2/`.
- driver end: GPU time used 10074 s (167.9 summed cell-minutes); dropped []
