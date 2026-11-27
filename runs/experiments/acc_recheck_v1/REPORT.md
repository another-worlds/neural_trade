# acc_recheck_v1: how accurate are the project's networks, and what could raise their predictive power

Owner request 2026-11-27 (D-069): "Перепроверь точности сетей проекта. проведи эксперименты и приведи догадки по
повышению предсказательной силы." Lead: the overnight MVP session of 2026-11-27/28. Status of this file: **DRAFT
while the night's experiments run**; sections marked PENDING are filled from their runs.

Evidence: CPU re-check workflow `wf_f92848a3-26d` (9 agents; scripts and outputs in [cpu_recheck/](cpu_recheck/), full
structured results in [workflow_A_results.json](workflow_A_results.json)); adversarial verification workflow
`wf_559abf2b-323` (PENDING); GPU parts S, B, H1, H2 ([SPEC_seeds.md](SPEC_seeds.md), [SPEC_binance.md](SPEC_binance.md)).

## 1. Short answer

- **The stored numbers are computed correctly.** Every score of 39 stored cells was recomputed from the saved
  predictions with independent code and matches `result.json` to 7e-13 (the Binance repo file to float32 rounding);
  no leakage between blocks; the target is close[t+h] - close[t]; a next-open entry changes AUC by < 0.002.
- **What they show is weaker than the MVP's summaries say.** The default network `gru_attention` and the two smaller
  arms have weak direction skill (capacity_v1 control h1 AUC 0.535, interval excludes 0.5) but **lose to the
  project's own linear baseline `logreg_lags` in about 90% of the 97 stored engine cells**, and a single
  fitting-free feature (minus the trailing 15-bar return) beats the network on the MVP's judgement folds. The
  network adds nothing to a 13-feature logistic regression in a stack. Its calibrated P(up) is no better than a
  constant. Its variance head, reported as skilful (CRPSS +0.02 to +0.06), is **worse than a trailing 60-bar
  realised-volatility Gaussian** on CRPS in 45 of 45 cell-horizons and worse than a HAR forecast in all 30 control cells.
- **The data the verdicts were judged on is not the reference market.** `Bitcoin_BTCUSDT.csv` is not Binance
  BTC/USDT (likely Bitstamp BTC/USD; clock UTC+4/+5 before a splice on 2024-09-13). The MVP's two pre-registered
  studies were judged on its 2023 folds, which overstate today's direction predictability by about 0.02 AUC.
- **The weakness has concrete, fixable causes in the pipeline** (section 5): dollar-unit inputs and targets with one
  train-fit scale, unnormalised indicator channels, EWMA indicators that restart at the window's first bar, a data
  layout that trains on fewer windows than it spends on validation and calibration, and a temperature-only calibrator.
- Tonight's experiments (section 6, PENDING) re-measure the network on real Binance BTC/USDT and test three
  pre-registered fixes.

## 2. Re-check of the stored numbers (are they right?)

| check | result | evidence |
|---|---|---|
| Recompute AUC, Brier, CRPS, CRPSS, coverage90, Spearman, n_masked, logreg_lags and const_var from `predictions_oos.npz` (capacity_v1 15 cells, loss_prune_v1 15 + the suspect ece0 f-39 original, reference_default 9) | all match `result.json` to 7e-13; the Binance repo file to 1.5e-5 (float32 at ~$110k) | cpu_recheck/recompute/ |
| Refit `logreg_lags` with the package's `BaselineSet` as the scorer calls it | identical per fold (h1 0.5327, 0.5749, 0.5638, 0.5204, 0.5695) | cpu_recheck/eval-audit/logreg_probe.txt |
| Raw vs calibrated P(up) AUC | equal in 45 of 45 (temperature is monotone), also at the D-066 bound | cpu_recheck/eval-audit/capacity_rescore.txt |
| Purge and fitting blocks | 80-bar gap keeps every training label before the next block's first input bar (margin 2 bars tscv, 1 bar timed); scalers, normaliser, volume scale and baselines fit on train; temperature, shrinkage, conformal and strategy knobs on cal | cpu_recheck/eval-audit/purge_probe.txt |
| Target and entry | close[t+h] - close[t]; with a next-open entry control h1 AUC 0.53473 vs 0.53474 | capacity_rescore.txt |
| Noise estimates | the report's block bootstrap (block 80) is about right (4.7-6.7% false positives at a nominal 5%); Hanley on n_eff is 1.2-1.6x too wide | cpu_recheck/eval-audit/synth_probe*.txt |
| The remote session's head-to-head (origin/ccr-40a50ab5-yqkrbq) | it tested the legacy root `model.py` (pre-remediation, Keras 3 / TF 2.20 venv), not the current package; its numbers neither confirm nor refute the MVP's | cpu_recheck/remote-evidence/ |

## 3. What the numbers say: the networks against simple baselines

### 3.1 Direction (P(up) per horizon)

| study / arm (seed 0) | data, OOS | AUC h0 / h1 / h2 | logreg_lags h0 / h1 / h2 | network minus logreg, h1 (95% CI) |
|---|---|---|---|---|
| capacity_v1 control `gru_attention` (5 folds) | long file, 2023-01-13..03-15 | 0.497 / 0.535 / 0.523 | 0.550 / 0.552 / 0.551 | -0.018 (p 0.046); h0 -0.053 (p 0.017), h2 -0.029 (p 0.044) |
| capacity_v1 `gru_small` | same | 0.513 / 0.523 / 0.526 | same | -0.030 (p 0.037) |
| capacity_v1 `linear_indicators` | same | 0.529 / 0.509 / 0.516 | same | -0.044 (p 0.013) |
| loss_prune_v1 control (5 folds) | long file, 2023-12-08..2024-03-02 | 0.503 / 0.516 / 0.507 | 0.527 / 0.532 / 0.531 | -0.016 ± 0.012 |
| reference_default (3 folds x 3 seeds) | Binance repo file, 2025-10-26..11-10 | 0.507 / 0.504 / 0.512 | 0.519 / 0.520 / 0.517 | -0.016 ± 0.018 |
| all 97 stored engine cells | four periods, both files | network > logreg in 6 / 11 / 8 of 97 cells (h0 / h1 / h2); mean gap -0.030 / -0.020 / -0.016 | | (cells share blocks: the count is descriptive) |

- On the 10 control folds of the two pre-registered studies: network minus logreg_lags at h1 -0.0168 [-0.0248,
  -0.0088]; below it in 30/30 cells at h0, 27/30 at h1, 29/30 at h2. A 13-feature logistic regression scores the same
  as logreg_lags (+0.002, n.s.).
- **One feature beats the network.** Minus the trailing 15-bar return, its sign fixed on the training block, scores
  h1 AUC 0.554 on capacity_v1's folds (network 0.535): +0.019 (t 2.5), h0 +0.054 (t 5.3), h2 +0.026 (t 6.7); the
  position in the 60-bar range scores 0.558. This feature is inside the network's own `DIRECTION_SKIP` input.
- **The network adds nothing to a linear model.** A cal-block stack of [network logit + 13-feature logistic] does not
  raise out-of-sample h1 AUC over the logistic alone (stack minus logistic -0.0005 to -0.005 in every arm).
- **Weak skill is real but small.** capacity_v1 control h1 0.535 ± 0.028 excludes 0.5; STATUS's "no direction skill"
  overstates it. The honest statement: weak skill, below a linear baseline, all of it a 10-60-minute reversal effect.
- **Calibrated P(up) is never better than a constant.** Brier minus the class-prior Brier is >= 0 in every study (h1
  +0.0032 [+0.0007, +0.0056] over 10 folds). Cause: the calibrator is temperature-only (no intercept), while the raw
  heads are biased (control fold -93 h0: mean P 0.613 on the cal block at an up-rate of 0.498). Platt scaling with an
  intercept on the same cal block reaches 0.2496 at h1 (the constant 0.5 scores 0.2500): no calibrated skill either way.

### 3.2 Variance and intervals

- The reported CRPSS (+0.02 to +0.06) is measured against `const_var` (the training mean and standard deviation), a
  weak reference. A trailing 60-bar realised-volatility Gaussian with one scale fitted on the cal block beats
  `const_var` by +0.037 to +0.040, and **every capacity_v1 arm's variance head is worse than that trivial reference in
  45 of 45 cell-horizons** (control h1 -0.021, SE 0.006).
- A HAR forecast (log realised variance over 15/60/240/1,440 bars + hour) beats the head on Spearman with the
  realised move in all 30 control cells (h1 -0.067 [-0.103, -0.031]), and on CRPS and QLIKE. A stack of the head with
  HAR features does not beat HAR alone.
- The head's Gaussian sigma is too small (cal block y^2/v about 2.4; plain +-1.645 sigma covers 0.78); the conformal
  intervals repair coverage (0.90-0.91 everywhere).

### 3.3 Trading (zero cost, D-044)

capacity_v1 zero-cost net Sharpe 4.3 ± 2.9 (control), 3.9 ± 6.7, 7.6 ± 4.9 against buy-and-hold 1.6; loss_prune_v1
control 0.6 ± 4.7 against buy-and-hold 3.5. On Binance BTC/USDT the best linear direction signal has a top-minus-bottom
decile spread of about 1 bp at 15 minutes (interval includes 0) against a mean |move| of 14.6 bps.

## 4. The data: the long file is not the reference market

- **Not Binance BTC/USDT.** Whole-dollar closes from 2022-08-11 (Binance ticks 0.01); in June 2025 15.6x less total
  volume (about 90x lower median per minute), 0.6% zero-volume minutes (Binance 0), a steady +4.4 bps premium; 1-minute
  returns correlate 0.92 with Binance at lag 0. Binance BTC/USDT also did not trade before 2017-08; the file starts
  2017-01-01. Likely Bitstamp BTC/USD (the venue cannot be proven offline).
- **Shifted clock before 2024-09-13.** The 08:30 ET US-data volume spike sits at UTC+4 in US summer and UTC+5 in winter
  (2022-2024), at UTC+0 after the splice; +51 bps one-minute jump at 2024-09-13 08:01; 11 of 15 DST seams before the
  splice carry a jump above that year's 99th percentile (2018-03-11 08:00: -108.8 bps). One 1,160-minute gap ending
  2025-03-15 19:21. No time features are in the default preprocessors, so the clock does not reach today's inputs.
- **Impact.** Both pre-registered studies (capacity_v1 -96..-92, loss_prune_v1 -39..-35) were judged on pre-splice,
  shifted-clock, $1-tick blocks. The one-feature reversal rule scores 0.542 (monthly mean) before the splice, 0.522
  after, 0.524 on Binance 2025-10..2026-09: those folds overstate today's predictability by about 0.02 AUC. 54 of the
  97 stored cells (every 2025 long-file study: long_360d*, micro_*, the micro loop) are post-splice and mostly inside
  the span protected since 2025-07-20, so none of them can inform new choices.
- **The bar to clear on Binance BTC/USDT** (monthly walk-forward, 2026-01..10, 3-month training, 5 bps mask): direction
  AUC h10 0.530 [0.523, 0.537], h15 0.531 [0.521, 0.541], h20 0.531 [0.521, 0.542] (lag and 13-indicator features
  alike; 7-day training 0.524 / 0.526 / 0.529; 90 days add +0.006 to +0.010; gradient boosting is worse than linear);
  HAR Spearman with |move| 0.399 / 0.392 / 0.389, ahead of the trailing 60-bar variance in 10 of 10 months. logreg_lags
  with 10-day training reaches only 0.512 at h1 on Binance against 0.552 on the long file's 2023 folds.

## 5. Why the networks are weak: causes found in the code (verification PENDING)

| # | finding | numbers | where |
|---|---|---|---|
| C1 | Inputs and targets are dollars divided by one train-fit scale, not scale-free | capacity_v1 judgement folds: test/train std of the h1 dollar delta 2.10 / 2.08 / 1.52 / 2.64 / 2.18 (bps 1.1-1.9); over 89 folds 52% outside [0.67, 1.5]; inside one training block the dollar std grows 4.1x (median) | data/scaling.py:31-34, 88-93; trainer.py:326-327; splits.py (expanding tscv) |
| C2 | The 82 indicator channels reach the Bi-GRU unnormalised | std 0.059 / 1.62 / 228.8 (min / median / max), 27 channels above 10, abs max 1,466; test/train std ratio median 2.2 | learnable_indicators.py:276-279; gru_attention.py:151 |
| C3 | Every EWMA restarts at the window's first bar | weight on bar 0 at the last step: period 30 2%, 40 5.2%, 55 11.7%, 75 20.7% | utils/math.py:187-189, 236-241 |
| C4 | The layout trains on fewer windows than it spends on val + cal; epochs are chosen on a composite loss | capacity_v1: train 14k-73k windows, val 30k + cal 30k in every fold; the default reference fold selects epochs on n_eff 234 by a ~15-term val_loss | splits.py; losses/functions.py:971-989 |
| C5 | The 5 bps deadband masks many labels and selects the evaluation set on the outcome | 37-58% of h0 training labels masked; the evaluation mask raises AUC by 0.004-0.007 (both model and baseline) | functions.py:686-690; metrics/direction_labels.py:40-41 |
| C6 | Temperature-only calibration (no intercept) | calibrated Brier > 0.25 in every arm; Platt 0.2496 | calibration/temperature_scaling.py |
| C7 | Nothing checks prediction alignment | a 1-bar shift is not detected; future information scores 1.0 without a warning | experiments/scorer.py:301-303; evaluation/frame.py:47-53 |

## 6. Tonight's experiments (PENDING)

- Part S (seed noise, reproducibility, 3-seed ensemble on capacity_v1's folds): PENDING.
- Part B (the default network on Binance BTC/USDT, 10 folds): PENDING.
- H1 (DIRECTION_DEEP_ZERO_INIT; TRUNK_INPUT_NORM standardize; pre-registered verdicts on 9 Binance folds): PENDING.
- H2 (VARIANCE_CONTEXT; pre-registered verdict on 9 Binance folds): PENDING.

## 7. Hypotheses for more predictive power (PENDING: ranked after the experiments)

## 8. Process record

- GPU use: PENDING (stated in STATUS before each launch).
- Agents: workflow A 9 agents (Opus 5.5 high, 2.05M tokens, 36 min); PENDING.
