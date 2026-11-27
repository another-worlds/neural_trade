# acc_recheck_v1: how accurate are the project's networks, and what could raise their predictive power

Owner request 2026-11-27 (D-069): "Перепроверь точности сетей проекта. проведи эксперименты и приведи догадки по
повышению предсказательной силы." Lead: the overnight MVP session of 2026-11-27/28. Audience: the owner.

Evidence: CPU re-check workflow `wf_f92848a3-26d` (9 agents; scripts and outputs in [cpu_recheck/](cpu_recheck/), full
structured results in [workflow_A_results.json](workflow_A_results.json)); adversarial verification workflow
`wf_559abf2b-323` ([workflow_B_results.json](workflow_B_results.json)); CPU experiments `wf_895d7670-7c6`
([workflow_C_results.json](workflow_C_results.json)); GPU parts S, B, H1, H2 ([SPEC_seeds.md](SPEC_seeds.md),
[SPEC_binance.md](SPEC_binance.md), REPORT_seeds.txt, REPORT_binance.txt, REPORT_h.txt); qa-deep of this report (section 8).

## 1. Short answer

- **The stored numbers are computed correctly.** Every score of 39 stored cells was recomputed from the saved
  predictions with independent code and matches `result.json` to 7e-13 (the Binance repo file to float32 rounding);
  no leakage between blocks; the target is close[t+h] - close[t]; a next-open entry changes AUC by < 0.002.
- **What they show is weaker than the MVP's summaries say.** The default network `gru_attention` and the two smaller
  arms have weak direction skill (capacity_v1 control h1 AUC 0.535, interval excludes 0.5) but **lose to the
  project's own linear baseline `logreg_lags` in about 90% of the 97 stored engine cells**, and a single
  fitting-free feature (minus the trailing 15-bar return) beats the network on the MVP's judgement folds. The
  network adds nothing to a 13-feature logistic regression in a stack. Its calibrated P(up) is at the level of a
  constant (with today's calibration fit; the stored runs' Brier above 0.25 came from an old under-converged fit). Its
  variance head, reported as skilful (CRPSS +0.02 to +0.06), is **worse than a trailing 60-bar realised-volatility
  Gaussian** on CRPS in 45 of 45 cell-horizons and trails a HAR forecast by about 0.08 Spearman in all 30 control cells.
- **The single biggest defect found: the direction skip is effectively untrained.** Each skip weight moves at most
  0.25 from its random initialisation (cos 0.88-0.99 with it), and seed 0 draws the same kernel in every MVP study. It
  adds a large anti-predictive logit at h0 (sd 2-5 logits) and h2 (0.6-1.5) and a small, near-neutral one at h1 (sd
  0.2-0.5); the network's deep part alone has h0 AUC 0.54-0.57 where the served heads have 0.47-0.53 (C0 below).
  Removing the skip before training (H1 `no_skip`) did not raise h1 AUC (-0.0055 [-0.018, +0.007]); h0 +0.015 and
  h2 +0.013 went the predicted way with intervals that include 0.
- **The data the verdicts were judged on is not the reference market.** `Bitcoin_BTCUSDT.csv` is not Binance
  BTC/USDT (likely Bitstamp BTC/USD; clock UTC+4/+5 before a splice on 2024-09-13). The MVP's two pre-registered
  studies were judged on its 2023 folds, which overstate today's direction predictability by about 0.02 AUC.
- **On real Binance BTC/USDT (tonight's part B, 9 folds) the default network has no usable skill.** Direction AUC
  0.495 / 0.527 / 0.506 (h0 / h1 / h2): h1 only ties a logistic regression or a one-feature reversal score, h0 and h2
  are below every baseline; P(up) at the constant level; the variance head trails HAR by 0.068 Spearman; the zero-cost
  backtest loses (Sharpe -4.4, below the random null's median in 7 of 9 dev folds). In cal-fitted stacks the network
  adds nothing over a 13-feature logistic or over HAR.
- **The noise floor is high.** Two runs of the same code, seed and fold differ by up to 0.035 AUC (h1 0.011): the
  default mode trains the attention model's cuDNN GRU non-deterministically (`DETERMINISTIC_GRU` off, NT-074).
  Seed-plus-run-to-run noise moves the h1 AUC about as much as folds do (sd 0.025); seed 0's 0.535 happens to be the
  highest of the three seeds' 5-fold means (0.535 / 0.513 / 0.521). Single-run, 5-fold verdicts cannot resolve
  0.01-0.02 effects (D-070).
- **The weakness has concrete causes in the pipeline** (section 5): the untrained skip (C0), dollar-unit inputs and
  targets with one train-fit scale (the main cause of the variance head's under-dispersion), unnormalised indicator
  channels (92% of the GRU's input gates saturated), EWMA indicators that restart at the window's first bar, a layout
  that trains on fewer windows than it spends on validation and calibration, and a momentum prior in the loss.
- **Three pre-registered fixes, one seed, nine Binance folds: all inconclusive** (section 6.4). Removing the skip
  lifts h0/h2 and makes the heads coherent but costs variance quality; standardised trunk inputs give small positive
  effects everywhere; the HAR context for the variance heads raises the variance ranking by +0.04 to +0.06 Spearman at
  every horizon (intervals above 0) while its primary CRPSS gain is not significant.
- **Where predictive power can grow** (section 7): first repair (train the skip, scale-free units, HAR information,
  HAR-scaled intervals, ensembles) to reach the baselines the network now loses to; then aim at what this market makes
  predictable: volatility and unsigned targets (barrier hits AUC 0.57-0.61, big moves 0.70-0.73 against direction's
  0.53). Direction at the minute scale has a linear ceiling of about 0.53 AUC on Binance, about 1 bp of decile spread.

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
  -0.0088]; below it in 30/30 cells at h0, 27/30 at h1, 29/30 at h2 (29/29, 26/29, 28/29 without the ece0 f-39 rerun, which
  lives outside runs/scenarios/loss_prune_v1). A 13-feature logistic regression scores the same
  as logreg_lags (+0.002, n.s.).
- **One feature beats the network.** Minus the trailing 15-bar return, its sign fixed on the training block, scores
  h1 AUC 0.554 on capacity_v1's folds (network 0.535): +0.019 (t 2.5), h0 +0.054 (t 5.3), h2 +0.026 (t 6.7); the
  position in the 60-bar range scores 0.558. This feature is inside the network's own `DIRECTION_SKIP` input.
- **The network adds nothing to a linear model.** A cal-block stack of [network logit + 13-feature logistic] does not
  raise out-of-sample h1 AUC over the logistic alone: the change is -0.0003 to +0.0009 depending on the design, with
  fold-level 95% intervals inside [-0.0034, +0.0025], so any gain is below about +0.003 AUC (verified; the first pass's
  "-0.0005 to -0.005 in every arm" did not reproduce: the signs are mixed).
- **Weak skill is real but small.** capacity_v1 control h1 0.535 ± 0.028 excludes 0.5; STATUS's "no direction skill"
  overstates it. The honest statement: weak skill, below a linear baseline, all of it a 10-60-minute reversal effect.
- **Calibrated P(up) is never better than a constant.** As stored, Brier minus the class-prior Brier is >= 0 in every
  study (h1 +0.0032 [+0.0007, +0.0056] over 10 folds) and above 0.25 in all 45 capacity_v1 cell-horizons. Verified
  cause (verification `calibration`): those cells were calibrated by the pre-NT-124 gradient-descent temperature fit,
  which stopped under-converged at T = 1.6-3.2 while the optimum lies at T = 5-1000. Refitting with today's bounded
  search gives 0.2500 (pooled over 45 cells: 0.24999); Platt with an intercept adds nothing (+0.0002 to +0.0009, all
  intervals include 0). So with today's code the calibrated P(up) is exactly at the constant level: no calibrated
  skill, but no longer worse than a constant. Calibrated Brier/ECE of runs before 3dc03fac (2026-10-06) are artefacts.

### 3.2 Variance and intervals

- The reported CRPSS (+0.02 to +0.06) is measured against `const_var` (the training mean and standard deviation), a
  weak reference. A trailing 60-bar realised-volatility Gaussian with one scale fitted on the cal block beats
  `const_var` by +0.037 to +0.040, and **every capacity_v1 arm's variance head is worse than that trivial reference in
  45 of 45 cell-horizons** (control h1 -0.021, SE 0.006).
- A HAR forecast (log realised variance over 15/60/240/1,440 bars + hour, fitted on the cal block) beats the head on
  Spearman with |move| in all 30 control cell-horizons: h1 -0.084 [-0.125, -0.044], h0 -0.085, h2 -0.081 (verified;
  the first pass's -0.067 used a weaker HAR). The plain trailing 60-bar realised-volatility rank also beats the head
  (h1 -0.069 [-0.108, -0.029]). A stack [head + HAR] adds +0.0004 [-0.0012, +0.0019] over HAR: the head carries no
  variance information beyond HAR. Rescaling the head's sigma on cal does not close the CRPS gap.
- The head's Gaussian sigma is too small out of sample (cal mean y^2/v 0.7-5.2, mean 2.6; test E[r^2]/E[v] 2.2-4.2; the
  head's log-variance moves with slope 0.35-1.2 on the input's log realised variance, against 2 for a head that scales
  with it). Verified cause: the dollar scale (C1): matching each block's input scale to training (a diagnostic oracle)
  brings test E[r^2]/E[v] from 3.3 to 1.3. The conformal intervals repair coverage (0.90-0.91 everywhere).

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

## 5. Why the networks are weak: causes found in the code (adversarially verified, `wf_559abf2b-323`)

Each row was re-derived by an independent skeptic (xhigh effort) before entering this table; "verified" states what
reproduced and what did not.

| # | finding | numbers | where | verified |
|---|---|---|---|---|
| C0 | **The direction skip is effectively untrained and injects a fixed random, anti-predictive logit at h0 and h2.** `DIRECTION_SKIP` (Dense(1), no bias, glorot init, L2 1e-4) reads 8 unstandardised features (scaled-dollar trailing changes, sd 0.4-5.3, plus the log of the window's 1-bar close-change volatility; gru_attention.py:31-36); with Adam at 1e-3 and 150-800 steps each weight moves at most 0.25 from its random start (cos 0.88-0.99 with it); seed 0 draws the same kernel in every study, other seeds unrelated ones | capacity_v1 control, every fold: the skip logit's AUC 0.436-0.512 at every horizon, sd 2.3-4.9 logits at h0; the deep part alone h0 AUC 0.538-0.566 vs the served total 0.471-0.533 (h2 0.524-0.575 vs 0.503-0.543); corr(skip, deep) -0.4 to -0.87; within-fold seed-plus-run-to-run sd of h1 AUC 0.0315 (fold -95: 0.559 / 0.476 / 0.552) | models/gru_attention.py:26-36, 91-92; models/head_kit.py:121 | found by the completeness critic from weights.h5 and the stored predictions (cpu_recheck/critic/skiplogit*.txt, initcmp_out.txt, seedspread_out.txt) and on Binance (cpu_recheck/cpu-skip-split/); H1 `no_skip` on GPU did not confirm a gain at h1 (h0/h2 moved the predicted way, intervals include 0) |
| C1 | Inputs and targets are dollars divided by one train-fit scale, not scale-free | capacity_v1 judgement folds: test/train std of the h1 dollar delta 2.10 / 2.08 / 1.52 / 2.64 / 2.18 (bps 1.13-1.86: the price level is 34-71% of the shift); 5-16% of test windows above the training p99 of scaled realised vol | data/scaling.py:31-34, 88-93; trainer.py:326-327 | partly: ratios exact; it is the main cause of the variance head's under-dispersion (oracle rescale 3.3 -> 1.3) but only about 36% of the h1 BCE excess over ln 2; "4x growth inside a training block" holds for long blocks ending 2024-25, not for these folds (they shrink 0.37-0.84x) |
| C2 | The 82 indicator channels reach the Bi-GRU unnormalised | std from 0.02-0.11 (macd_hist) to 220-390 (CCI), 27 oscillator channels above 10 hold 99.9% of the input variance; about 92% of the Bi-GRU input-gate pre-activations are saturated (beyond 3) at initialisation and still after training | learnable_indicators.py:276-279; gru_attention.py:151 | partly: mechanism and the 27 channels exact; the extreme values depend on the seed |
| C3 | Every EWMA restarts at the window's first bar | weight on bar 0 at the last step: period 30 2%, 40 5.2%, 60 14%, at trained periods 85-95 up to 26-29%; cascaded and ratio families are worse (VWAP 40 about 24-29% error, CCI 40 14%, ADX 28 19-20%); Donchian is exact | utils/math.py:187-189, 236-241 | partly: at textbook periods 67-75 of 81 channels are within 5% at the last bar; the learned-vs-frozen A/B stays a controlled comparison (both arms restart), but long learned periods are not "textbook indicators" |
| C4 | The layout trains on fewer windows than it spends on val + cal; epochs are chosen on a composite loss | capacity_v1: train 14k-73k windows, val 30k + cal 30k in every fold; best-epoch val direction BCE is below ln 2 in only 16 / 29 / 19 of 105 stored cells (h0 / h1 / h2); the smaller capacity arms hit the 14-epoch cap (linear_indicators: last epoch in 5 of 5 folds) | splits.py; losses/functions.py:971-989 | critic (cpu_recheck/critic/epochs_out.txt) |
| C5 | A momentum prior contradicts the only signal | `extended_trend_loss` (LAMBDA_EXTENDED_TREND 0.1) pulls each price head toward the past delta over the same 10/15/20 bars, while the data's signal is a 10-60-minute reversal; never ablated | losses/functions.py:322-358 | critic, by reading; not tested tonight |
| C6 | The 5 bps deadband masks many labels and selects the evaluation set on the outcome | 37-58% of h0 training labels masked; the evaluation mask raises AUC by 0.004-0.007 (model and baseline alike) | functions.py:686-690; metrics/direction_labels.py:40-41 | eval-audit |
| C7 | Nothing checks prediction alignment | a 1-bar shift is not detected; future information scores 1.0 without a warning | experiments/scorer.py:301-303; evaluation/frame.py:47-53 | eval-audit (no number is wrong today) |
| C8 | The heads disagree across horizons and the price head is unused | P(up) Spearman between horizons from -0.62 to +0.76 although the targets correlate about 0.8; the served delta is exactly 0 (beta = 0) in about a third of the runs | heads (critic heads_out.txt) | critic |

## 6. Tonight's experiments

### 6.1 Part S: reproducibility, seed noise and a 3-seed ensemble (descriptive; long file, capacity_v1 folds -96..-92)

SPEC_seeds.md; 11 cells (experimenter, 2.15 GPU-hours incl. one lost attempt that died at epoch 12 without a
traceback and was re-run); full tables: [REPORT_seeds.txt](REPORT_seeds.txt), [summary_seeds.json](summary_seeds.json).
The experimenter's recomputation from `predictions_oos.npz` equals `result.json` exactly in all 15 cells.

- **R1: same-seed runs of `gru_attention` are not reproducible run-to-run** (verified by qa-deep). The re-run of fold
  -92 seed 0 on 034e70ee starts from bit-identical initial weights (same sha256 under 61014d0 and 034e70ee), data,
  scaler and indicator periods, and diverges in training from epoch 0 (train loss differs by 5.6e-5); AUC h0 0.4974 vs
  0.4857, h1 0.5273 vs 0.5318, h2 0.5120 vs 0.5098. These differences (+0.012 / -0.0045 / +0.002) lie inside the
  run-to-run floor that tonight's gate measured on unchanged default code (0.035 / 0.011 / 0.020; 6.4). The cause is
  the attention model's cuDNN GRU with `DETERMINISTIC_GRU` off and no `seed_everything(deterministic=True)` (NT-074's
  check found the same: same-seed processes differ until the GRU leaves cuDNN; `gru_small` re-runs were bit-identical).
  No training-path code change is shown; the calibrated Brier differs additionally through NT-124's intended new
  temperature fit. **Erratum:** SPEC_seeds.md expected bit-identity "since NT-114/NT-074"; that held only for the
  deterministic mode, not for the default. What holds: a stored cell is one random draw, and the MVP's single-run
  verdicts carry this noise on top of the seed noise (NT-312, D-070).
- **R2: seed-plus-run-to-run noise is about as large as fold noise.** 5-fold mean h1 AUC by seed: 0.5347 (stored seed 0) / 0.5134 / 0.5213
  (3-seed mean 0.5231). Pooled within-fold seed sd: h0 0.019, h1 0.025, h2 0.015 (fold sd of seed 0: 0.023, 0.023,
  0.018); per fold h1 0.011 / 0.046 / 0.027 / 0.005 / 0.013. **Seed 0's 0.535 happens to be the highest of the three seeds' 5-fold means (0.535 / 0.513 / 0.521).**
  A 1-seed 5-fold mean has a t half-width of 0.028: it cannot separate 0.535 from 0.52 (NT-314). The variance head
  is stable across seeds (CRPSS seed sd 0.005 against a fold sd of 0.02).
- **R3: a 3-seed ensemble helps.** Ensemble (mean of raw logits) minus the mean single seed, 5 folds, 95% t interval:
  AUC h0 -0.0004 [-0.0097, +0.0089], **h1 +0.0161 [+0.0064, +0.0258], h2 +0.0131 [+0.0058, +0.0204]**; CRPSS +0.0053 /
  +0.0042 / +0.0045 (all intervals above 0); calibrated Brier -0.003 to -0.005. Ensemble AUC 0.508 / 0.539 / 0.540.
  Descriptive: these folds were used by capacity_v1's verdict (NT-315). (An earlier draft explained the gain by the
  averaging of the random skip draws; the gain is 0 at h0, where the skip is largest, so that explanation is not
  supported.)
- **R4: still below the linear baseline.** logreg_lags on the same blocks: 0.5495 / 0.5523 / 0.5513; every single seed
  and the ensemble are 0.013-0.039 below it at h1.
### 6.2 Part B: the default network on real Binance BTC/USDT (descriptive; 9 dev folds + the test fold)

SPEC_binance.md part B; 10 cells (experimenter, about 72 GPU-minutes; the timed layout trained end to end; block
dates of every cell equal the SPEC's table; recomputed scores equal `result.json` exactly); full tables:
[REPORT_binance.txt](REPORT_binance.txt), [summary_binance.json](summary_binance.json). Data: Binance spot 1-minute,
OOS blocks 2025-12-28..2026-09-12 (folds -10..-2, about 10.3 days each), 30-day training blocks, seed 0. Means over the
9 dev folds with 95% t intervals (8 df), h0 / h1 / h2:

| | network | logreg_lags | lr13 (13 features) | contrarian (-r15) |
|---|---|---|---|---|
| direction AUC (5 bps mask) | 0.495 [0.475, 0.514] / **0.527 [0.520, 0.534]** / 0.506 [0.492, 0.520] | 0.524 / 0.527 / 0.528 | 0.523 / 0.525 / 0.527 | 0.527 / 0.528 / 0.526 |
| network minus baseline | | h0 -0.029 [-0.052, -0.007], h1 +0.000 [-0.009, +0.010], h2 -0.022 [-0.036, -0.007] | -0.028 / +0.002 / -0.021 | -0.032 / -0.001 / -0.021 |

- **Direction:** only h1 is above chance, and it only ties a logistic regression or a one-feature reversal score; h0
  and h2 are below every baseline. Unmasked AUC 0.498 / 0.521 / 0.506. Calibrated P(up): Brier minus the class
  prior +0.0003 / -0.0001 / +0.0005 (constant level); BCE 0.6937 / 0.6928 / 0.6941 against ln 2 = 0.6931.
- **Variance:** Spearman of the predicted variance with |move| 0.293 / 0.291 / 0.283 against HAR 0.361 / 0.357 / 0.350
  (network minus HAR -0.068 [-0.104, -0.032] at h0, similar at h1, h2) and the trailing-RV Gaussian 0.355 / 0.351 /
  0.344; QLIKE worse than HAR (+0.09 to +0.12); CRPS equal to HAR's within noise (h1 +0.004 [-1.42, +1.43] $); CRPSS
  +0.075 against `const_var` but -0.021 [-0.036, -0.006] at h1 against `rv_gauss`; coverage90 0.897-0.899.
- **Trading at zero cost** (calibrated_quantile, next-open fills): net Sharpe -4.36 [-7.50, -1.21], total return -4.3%
  per 10-day block [-7.9%, -0.7%], about 600 trades per block; buy-and-hold +1.47; the random null at the same trade
  count 0.00; the network sits below the null's median in 7 of 9 dev folds (null percentiles 32, 11, 38, 66, 8, 8,
  1, 18, 56; 8 of 10 with the test fold).
- **Fold -1 (test, shown only, never ranks):** AUC 0.496 / 0.506 / 0.504 against lr13 0.530 / 0.528 / 0.531.
- The h0 / h2 failure with an acceptable h1 matches the size of seed 0's skip logit by horizon (C0: sd 2.3-4.9 /
  0.2-0.5 / 0.7-1.5 logits at h0 / h1 / h2 on capacity_v1). H1's `no_skip` arm did not confirm it at the pre-registered
  level: h1 -0.0055 [-0.018, +0.007]; h0 +0.015 and h2 +0.013 with intervals that include 0 (6.4).
- Deviations (stated by the experimenter before reading results): `rv_gauss`'s scale is the CRPS-optimal k on the cal
  block (grid 0.3-5; k 0.85-0.90 on every fold) because the Gaussian MLE of k exploded on fold -2, whose cal block holds
  a near-zero trailing realised vol; HAR is least squares on log(y^2 + 1) with Duan smearing, fitted on the training
  block. The H experimenter's gate cell ran between two part B cells (part B's GPU-free check made it wait 9 minutes),
  so no two GPU jobs overlapped.
### 6.3 CPU experiments on the stored predictions (descriptive; workflow `wf_895d7670-7c6`)

Four read-only agents on part B's Binance cells and part S's seed cells; each first checked that its recomputed
network AUC equals `result.json` (max differences 0 to 7.6e-6). Evidence: [cpu_recheck/cpu-*](cpu_recheck/),
[workflow_C_results.json](workflow_C_results.json).

- **C0 on Binance, sharpened.** Across all 75 cell-horizons the trained skip kernel is its random initialisation
  (cos(trained, init) median 0.974, no weight moves more than 0.25). **Seed 0 builds the same initial kernel in every
  study and code version** (today's, 61014d0, configs/default.yaml), loaded on momentum at h0 and h2: every seed-0
  study of the MVP carries the same systematic anti-predictive skip, not random noise. On Binance the skip logit's
  AUC is 0.470 [0.463, 0.477] at h0 and 0.477 at h2 (below 0.5 in 9 of 9 folds); deleting it after training lifts the
  served AUC by +0.033 [+0.016, +0.051] at h0, +0.019 at h2, 0 at h1. The deep part alone then ties the linear
  baselines at every horizon (deep minus lr13 +0.005 / +0.000 / -0.002, intervals about +-0.01). A logistic regression
  on the skip's own 8 inputs scores 0.526 / 0.530 / 0.531: the input carries the signal, the untrained kernel does not
  use it. Across seeds the skip kernels are unrelated (cos -0.25 to +0.46); the agent's attribution of 55% / 7% / 44%
  of the within-fold seed spread to the skip is unverified, and the same-seed run-to-run noise (6.4) undercuts it.
- **The network adds nothing on the reference market.** Cal-fitted stacks scored out of sample: [network logit + lr13]
  minus lr13 -0.0015 / +0.0000 / -0.0019 AUC (all intervals include 0); [network log variance + HAR] minus HAR +0.001 /
  -0.001 / -0.002 Spearman, QLIKE -0.010 to -0.015 (n.s.); the CRPS-optimal blend gives the network 2-3% of the
  variance and ties HAR; the network's variance alone is worse than HAR on CRPS (+0.8%, 8 of 9 folds, p 0.01).
- **Unsigned targets are where the predictability is.** With a 4-feature HAR logistic, vol-normalised barrier hits
  (|r_h| > k sigma sqrt(h), end or path, k = 1 or 2) reach AUC 0.57-0.61 against direction's 0.527 (about three times
  the edge over 0.5; paired t 5 to 19); big moves (|r_h| > 20 bps) 0.70-0.73, almost all of it the volatility level
  (trailing rv60 alone is within 0.005 of HAR). The network's variance head ranks every unsigned target worse than HAR
  (big moves -0.035 AUC, t -4.4 to -5.2; normalised k = 1 barriers -0.02 to -0.04).
- **HAR-scaled intervals beat the realised-vol scale (D-008) on the network's own predictions.** Same conformal
  construction, same cal block, 90% target: interval score -1.97% [-3.04, -0.91] at h0, -2.17% [-3.37, -0.96] at h1,
  -2.26% [-3.70, -0.81] at h2 (HAR better in 9, 8, 7 of 9 folds); 4.2-4.8% narrower at equal coverage; coverage flat
  across volatility terciles (0.89 each, against 0.873 / 0.898 / 0.925); the network's mean adds nothing to the
  intervals. This is consistent with tactical H85/H87, at the low end of its 2-4.5% range (branch
  `nt-tactical-harscale`).

### 6.4 The gate, H1 and H2: pre-registered verdicts on 9 Binance folds (all inconclusive)

SPEC_binance.md (H1 as amended by A1, A2); 28 cells from one pinned commit (e3f02624; experimenter, about 3.3
GPU-hours: gate 8 min, H1 120 min, H2 67 min, within the caps); control = part B's cells; comparator NT-032 (paired t
over folds -10..-2, 8 df); full tables: [REPORT_h.txt](REPORT_h.txt), [summary_h.json](summary_h.json),
`runs/compares/acc_recheck_h*`. Each compare spec's registration time is its git commit time, before any H cell.

- **The gate failed: runs are not reproducible run-to-run.** The default model, same seed, same fold (-2), trained
  from the H commit, differs from part B's cell in all 24 prediction and head arrays (the 20 data arrays are equal):
  AUC +0.035 / +0.011 / +0.020 (h0 / h1 / h2),
  CRPSS -0.0006 / -0.0001 / +0.0005. The default path's code is unchanged between the two commits (every change is
  behind a switch that is off; the 159 initial weights hash identically; scaler and data arrays equal), and the
  attention model's cuDNN GRU trains non-deterministically with `DETERMINISTIC_GRU` off (NT-074), so this is
  run-to-run noise of the size of the seed noise (epoch-0 losses already differ). A2 binds for H1 (its effects, 0.0055
  and 0.0009, are below twice the h1 AUC floor, 0.023); for H2 it does not bind (floor 0.0001 CRPSS), and H2 is
  inconclusive by the comparator alone. Part S's R1 difference lies inside this floor (6.1). A floor taken from a single
  difference is crude; a future gate needs the deterministic mode or two or more re-runs (NT-312).

| arm vs control | primary | mean difference [95% CI] | guard-rails (arm minus control) | verdict |
|---|---|---|---|---|
| H1 `no_skip` (`DIRECTION_SKIP: false`) | h1 AUC | -0.0055 [-0.0181, +0.0071] | AUC h0 +0.015, h2 +0.013 (pass; intervals include 0); **CRPSS h1 -0.0144 [-0.0254, -0.0035], h2 -0.0095 [-0.0167, -0.0022]: undecided (intervals straddle -0.005 and lie wholly below 0)**, h0 -0.0080 [-0.0161, +0.0002]; h1 Brier -0.0003 (comparator sign, + = arm better): pass | inconclusive |
| H1 `chan_norm` (`TRUNK_INPUT_NORM: standardize`) | h1 AUC | +0.0009 [-0.0118, +0.0137] | AUC h0 +0.009, h2 +0.010; CRPSS +0.007 / +0.009 / +0.011; Brier +0.00001 (all pass) | inconclusive |
| H2 `var_context` (`VARIANCE_CONTEXT: true`) | h1 CRPSS | +0.0026 [-0.0064, +0.0117] | CRPSS h0 +0.0109 [+0.0004, +0.0214], h2 +0.0052; h1 AUC +0.006; Brier pass | inconclusive |

With 95% half-widths of 0.009-0.013 (paired standard errors 0.004-0.0055; one seed, nine folds, plus the run-to-run
noise) these read "not shown", not "no effect". The SPEC worded "better" as "the interval excludes 0 and the mean
reaches the minimum effect"; the comparator applies the stricter "lower bound >= minimum effect"; tonight's verdicts
are inconclusive under either. Pre-registered secondaries (paired over the 9 folds, not judged):

- `no_skip` makes the three heads agree (within-fold Spearman of P(up) between horizons 0.25 / 0.47 / 0.58 ->
  0.73 / 0.89 / 0.65 for h0-h1 / h1-h2 / h0-h2; the first two intervals exclude 0) and lifts h0 and h2 as C0 predicts,
  but it costs variance quality (CRPSS h1 -0.014) and leaves h1 at the linear floor (vs lr13 -0.005 [-0.019, +0.009]).
  Removing the skip is not the fix; training it is (NT-307).
- `chan_norm`: every effect small and positive (mean AUC over horizons +0.0066 [-0.0055, +0.0187], CRPSS +0.007 to
  +0.011), none significant.
- `var_context` improves the variance ranking at every horizon: Spearman of sigma with |move| **+0.056 [+0.023,
  +0.090] / +0.044 [+0.015, +0.072] / +0.042 [+0.015, +0.069]**; QLIKE -0.086 [-0.138, -0.035] / -0.039 [-0.090, +0.012] /
  -0.065 [-0.122, -0.009]; CRPSS against `rv_gauss` +0.0125 [+0.0003, +0.0247] at h0; coverage unchanged. It closes 64-79%
  of the Spearman gap to HAR (h0 79%, h1 65%, h2 64%; h1 0.335 against HAR 0.358 and the control's 0.291) but stays below HAR and below
  `rv_gauss` on CRPSS (h1 -0.018 against -0.021). Its inputs were chosen after HAR was measured on months that overlap
  fold -10 (A1): a confirmation needs fresh folds and several seeds (D-070).
- Process: the H driver's wait pattern matched part B's single-cell inspection line and launched the gate while part B
  had cells left; part B's GPU-free check made it wait (no two GPU jobs overlapped); the experimenter then restarted
  its driver with the strict marker.

## 7. Hypotheses for more predictive power, ranked

Ranked by the strength of tonight's evidence times the expected gain, cheapest first within a tier. "Ceiling" says how
far the gain can go on what the data allows today. Each has a backlog item; none changes a default without its own
pre-registered study (D-025, D-070: at least 3 seeds per fold or at least 15 folds).

**Tier 1: repair what makes the network worse than trivial baselines** (the evidence is direct; the ceiling is the
baselines themselves: about 0.527 direction AUC and HAR-level variance on Binance)

1. **Train the direction skip** (NT-307). The skip is a fixed random linear logit; seed 0's draw loads on momentum at
   h0 and h2 in every MVP study. Deleting it after training lifts Binance h0 by +0.033 and h2 by +0.019; removing it
   before training (H1 `no_skip`) moved h0/h2 by about +0.014 (intervals include 0) and made the heads coherent, but
   cost CRPSS. Fix:
   standardised skip inputs and a logistic warm start (the skip's own 8 inputs reach 0.526-0.531 in a logistic fit).
   Expected: h0/h2 to the linear floor, much less seed noise.
2. **Give the variance heads what HAR knows, in scale-free units** (NT-306 merged; NT-107). `var_context` raised the
   variance ranking by +0.04 to +0.06 Spearman at every horizon (intervals above 0) and QLIKE, closing 64-79% of the gap
   to HAR (64-79%); the dollar units explain the head's under-dispersion (oracle 3.3 -> 1.3). Expected with both: HAR level
   (+0.06 to +0.08 Spearman over today), CRPSS against `rv_gauss` from -0.02 to about 0.
3. **HAR-scaled conformal intervals** (NT-319, a ready opt-in branch). -2.0% to -2.3% interval score, 4-5% narrower at
   equal coverage, coverage flat across volatility regimes, on the network's own predictions.
4. **Seed ensembles** (NT-315). +0.016 h1 AUC and +0.004 CRPSS from 3 seeds on the long file (folds already used by a
   verdict); averaging also removes run-to-run noise; re-measure after NT-307. Costs k times the training.
5. **Standardised trunk inputs** (NT-305 merged): small positive effects everywhere (AUC +0.009 to +0.010 at h0/h2,
   CRPSS +0.007 to +0.011), not significant with one seed; worth carrying into the multi-seed confirmation of 1-2.
6. **Drop the momentum prior** (NT-311): `extended_trend_loss` pulls the price heads toward momentum while the data
   reverts; untested (a screen-layout check first).
7. **Select the served epoch on direction and CRPS** (NT-103): validation direction BCE beats ln 2 in few cells.

**Tier 2: aim the network at what this market makes predictable** (the ceiling is above today's baselines only if the
network adds something they lack; it did not tonight)

8. **Unsigned targets** (NT-320): vol-normalised barrier hits reach AUC 0.57-0.61 and big moves 0.70-0.73 with a HAR
   logistic, against direction's 0.527; useful for sizing and the owner's drawdown goal. The network currently ranks
   them worse than HAR: a head is worth it only if it beats the HAR logistic in a study.
9. **Longer training blocks once the units are scale-free.** The network has 65-340 parameters per effective label in
   the micro layout; a logistic gains +0.006 to +0.010 AUC from 90 instead of 7 days of Binance data.
10. **Volatility as the product.** Tactical H53/H72: volatility predictability grew since 2018 (HAR Spearman 0.29 ->
    0.40) and the next-hour volatility change is predictable beyond HAR (+0.02 to +0.03).

**Tier 3: measure so that any gain is visible** (no predictive power by itself, but without it tonight's effects
cannot be resolved)

11. Judge on the reference market (NT-308: the long file is not Binance BTC/USDT), on recent folds, with at least 3
    seeds per fold (D-070; the run-to-run and seed noise are each as large as the effects sought); report against
    `rv_gauss`, HAR and the contrarian score, with unmasked AUC (NT-309); guard the prediction alignment (NT-310).

**What the evidence says will not raise predictive power** (to save GPU time):

- More capacity or other sequence architectures for direction (capacity_v1; tactical H28, H35, H36: MLP, GRU, TCN,
  PatchTST never beat a 13-feature logistic); foundation models (the remote session: direction AUC 0.45-0.53).
- Learned indicator periods for direction (tactical H21-H26: learned = textbook = none); in window mode the long
  learned periods are not even textbook indicators (C3).
- Chasing direction itself at the minute scale: on Binance BTC/USDT the linear ceiling is about 0.53 AUC, a top-minus-
  bottom decile spread of about 1 bp at 15 minutes against a 14.6 bps mean move; the default network's zero-cost
  backtest loses (Sharpe -4.4). Without a new information source (D-050) direction is not where predictive power can grow.

## 8. Process record

- **GPU (D-069, each part stated in STATUS before launch):** part S 2.15 h (one lost attempt re-run), part B about 1.2
  h, gate + H1 + H2 about 3.3 h: **about 6.7 GPU-hours in total**, every part within its cap; one GPU job at a time
  (the early gate launch waited behind part B's GPU-free check).
- **Agents (Agent tool and workflows):** workflow A (9 Opus agents, high; 2.05M tokens, 36 min); workflow B (6
  skeptics at xhigh + a critic; 1.42M tokens, 62 min); workflow C (4 Opus agents, high; 0.71M tokens, 22 min);
  experimenters (Sonnet 5.5 medium) S 204k, B 215k, H 204k tokens; implementers (Opus per call, medium) NT-305 222k and
  NT-306 307k; QA (Opus medium) NT-305 148k, NT-306 168k; qa-deep of this REPORT (Opus high) 231k: verdicts and
  pre-registration PASS, the REPORT FAIL on wording and four numbers, all corrected in this version (R1, the skip's
  wording, the null count, the paired SEs, the share of the HAR gap closed, the array count). About 6.3M subagent tokens
  in total (ultracode was on).
- **Code merged:** NT-305 (`TRUNK_INPUT_NORM`) and NT-306 (`VARIANCE_CONTEXT`), opt-in, golden 455/455, fast suite
  3556 passed + 1 pre-existing local failure (NT-313), slow suite 44 passed, CI green on 7aaab0a3 (run 46052696422).
- **SPEC changes, all before the cells they concern:** A1 (the deep_zero arm withdrawn after the critic showed that
  the skip is random and that the arm shifts the RNG; no_skip in its place), A2 (one shared gate; what a failed gate
  means). The first commit of A1 (49cb5193) carried only a file rename; its content followed in af614b7f, still
  before any H1 cell.
- **Not done:** the repro bisect (NT-312, now restated), a multi-seed confirmation of `var_context` and `chan_norm`,
  the tactical HAR-scale branch merge (NT-319), the unsigned head (NT-320).
