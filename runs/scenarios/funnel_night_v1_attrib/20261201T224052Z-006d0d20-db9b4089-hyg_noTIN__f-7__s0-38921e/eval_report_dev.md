# Evaluation report - dev split - run `20261201T224052Z-006d0d20-db9b4089-hyg_noTIN__f-7__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9950 | 10794 | 11303 |
| n_eff of the scored moves (n scored // bars ahead) | 995 | 719 | 565 |
| true up-rate | 0.5172 | 0.5207 | 0.5198 |
| calls up (predicted up-rate) | 0.3863 | 0.3596 | 0.2744 |
| accuracy | 0.5184 | 0.5271 | 0.5277 |
| balanced accuracy | 0.5223 | 0.5330 | 0.5367 |
| precision (up) | 0.5460 | 0.5665 | 0.5866 |
| recall / sensitivity (up) | 0.4079 | 0.3913 | 0.3096 |
| specificity (down) | 0.6368 | 0.6747 | 0.7638 |
| F1 (up) | 0.4670 | 0.4628 | 0.4053 |
| MCC | 0.0458 | 0.0687 | 0.0822 |
| AUC | 0.5286 | 0.5373 | 0.5405 |
| Brier | 0.2501 | 0.2497 | 0.2494 |
| ECE (positive class) | 0.0277 | 0.0317 | 0.0342 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0172 | 0.0207 | 0.0198 |
| TP / FP / TN / FN | 2099 / 1745 / 3059 / 3047 | 2199 / 1683 / 3491 / 3421 | 1819 / 1282 / 4146 / 4056 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.8011 | 0.7943 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | -0.0289 | -0.0072 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.4884 | 0.4978 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2500 | 0.2499 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0167 | 0.0162 |
| Gaussian readout of the raw heads: calls up | 0.3395 | 0.8011 | 0.7943 |
| Gaussian readout of the raw heads: MCC | 0.0178 | -0.0289 | -0.0072 |
| Gaussian readout of the raw heads: AUC | 0.5079 | 0.4884 | 0.4978 |
| Gaussian readout of the raw heads: Brier | 0.2505 | 0.2517 | 0.2526 |
| Gaussian readout of the raw heads: ECE | 0.0250 | 0.0348 | 0.0394 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 124.94 | 153.44 | 177.13 |
| RMSE ($), raw heads | 125.61 | 154.41 | 178.58 |
| RMSE ($), zero prediction | 124.94 | 153.35 | 177.09 |
| MAE ($), served | 85.93 | 105.71 | 122.01 |
| MAE ($), raw heads | 86.25 | 106.21 | 122.88 |
| MAE ($), zero prediction | 85.93 | 105.70 | 122.06 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0012 | -0.0005 |
| skill vs zero, raw heads | -0.0109 | -0.0139 | -0.0169 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0014 | -0.0008 |
| EV, raw heads | -0.0096 | -0.0144 | -0.0160 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0508 | -0.0663 | -0.0454 |
| corr, Spearman, raw heads | -0.0125 | -0.0168 | 0.0009 |
| mean predicted ($), served | 0.00 | 0.84 | 1.15 |
| mean predicted ($), raw heads | -2.54 | 5.93 | 12.76 |
| mean realised ($) | 2.68 | 3.99 | 5.24 |
| share predicted up, raw heads | 0.3504 | 0.8197 | 0.8156 |
| share realised up | 0.5113 | 0.5193 | 0.5196 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.1413 | 0.0903 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.22 | 78.07 | 90.45 |
| CRPSS vs constant variance | 0.1525 | 0.1458 | 0.1414 |
| NLL | 6.1788 | 6.4122 | 6.5478 |
| PIT KS | 0.0449 | 0.0439 | 0.0577 |
| var / err^2 Spearman | 0.3026 | 0.2955 | 0.2990 |
| coverage of the 90% interval | 0.9053 | 0.9046 | 0.9036 |
| width of the 90% interval ($) | 392.92 | 485.94 | 562.01 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0278 | [-0.0054, 0.0666] | NOISE |
| h1 | 0.0284 | [-0.0103, 0.0688] | NOISE |
| h2 | 0.0116 | [-0.0240, 0.0487] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.141 / h2 0.090) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7266 | n/a (beta = 0: served delta is 0) | 0.5972 |
| abs(d h1) <= abs(d h2) | 0.7727 | 0.5672 | 0.5736 |
| full chain h0 <= h1 <= h2 | 0.5678 | n/a (beta = 0: served delta is 0) | 0.3075 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6841 | 0.4799 | 0.4091 | 0.2627 |
| expected if the two signs were independent | 0.5350 | 0.4074 | 0.3542 | 0.1674 |

- P(up) unanimity (all three horizons call the same side): 0.8260

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0458 vs 0.0527 (-0.0069): does not beat, noise (boot z -0.57) | 0.0687 vs 0.0799 (-0.0112): does not beat, noise (boot z -0.87) | 0.0822 vs 0.0776 (+0.0046): beats, noise (boot z +0.45) |
| logreg_lags | direction/auc | 0.5286 vs 0.5297 (-0.0011): does not beat, noise (boot z -0.44) | 0.5373 vs 0.5412 (-0.0039): does not beat, noise (boot z -1.16) | 0.5405 vs 0.5441 (-0.0036): does not beat, noise (boot z -1.01) |
| logreg_lags | direction/brier | 0.2501 vs 0.2498 (-0.0003): does not beat, noise (DM z -0.49) | 0.2497 vs 0.2496 (-0.0001): does not beat, noise (DM z -0.21) | 0.2494 vs 0.2495 (+0.0001): beats, noise (DM z +0.24) |
| logreg_lags | direction/ece_pos | 0.0277 vs 0.0246 (-0.0031): does not beat, noise (boot z -0.55) | 0.0317 vs 0.0294 (-0.0023): does not beat, noise (boot z -0.40) | 0.0342 vs 0.0312 (-0.0031): does not beat, noise (boot z -1.04) |
| logreg_lags | direction/acc | 0.5184 vs 0.5148 (+0.0036): beats, noise (DM z +0.55) | 0.5271 vs 0.5245 (+0.0027): beats, noise (DM z +0.41) | 0.5277 vs 0.5198 (+0.0080): beats, noise (DM z +1.64) |
| logreg_lags | direction/bal_acc | 0.5223 vs 0.5231 (-0.0008): does not beat, noise (boot z -0.13) | 0.5330 vs 0.5347 (-0.0017): does not beat, noise (boot z -0.29) | 0.5367 vs 0.5314 (+0.0053): beats, noise (boot z +1.19) |
| class_prior | direction/mcc | 0.0458 vs 0.0000 (+0.0458): beats (boot z +2.21) | 0.0687 vs 0.0000 (+0.0687): beats (boot z +3.21) | 0.0822 vs 0.0000 (+0.0822): beats (boot z +4.09) |
| class_prior | direction/auc | 0.5286 vs 0.5000 (+0.0286): beats (boot z +2.13) | 0.5373 vs 0.5000 (+0.0373): beats (boot z +2.54) | 0.5405 vs 0.5000 (+0.0405): beats (boot z +2.87) |
| class_prior | direction/brier | 0.2501 vs 0.2502 (+0.0001): beats, noise (DM z +0.10) | 0.2497 vs 0.2503 (+0.0006): beats, noise (DM z +0.58) | 0.2494 vs 0.2503 (+0.0009): beats, noise (DM z +1.09) |
| class_prior | direction/ece_pos | 0.0277 vs 0.0225 (-0.0052): does not beat, noise (boot z -1.31) | 0.0317 vs 0.0268 (-0.0049): does not beat, noise (boot z -1.05) | 0.0342 vs 0.0260 (-0.0082): does not beat, noise (boot z -1.93) |
| class_prior | direction/acc | 0.5184 vs 0.4828 (+0.0356): beats (DM z +2.48) | 0.5271 vs 0.4793 (+0.0478): beats (DM z +3.26) | 0.5277 vs 0.4802 (+0.0475): beats (DM z +3.99) |
| class_prior | direction/bal_acc | 0.5223 vs 0.5000 (+0.0223): beats (boot z +2.20) | 0.5330 vs 0.5000 (+0.0330): beats (boot z +3.19) | 0.5367 vs 0.5000 (+0.0367): beats (boot z +4.06) |
| zero_delta | delta/rmse | 124.94 vs 124.94 (+0.00, +0.00%): does not beat | 153.44 vs 153.35 (-0.09, -0.06%): does not beat, noise (DM z -1.65) | 177.13 vs 177.09 (-0.04, -0.02%): does not beat, noise (DM z -0.70) |
| zero_delta | delta/mae | 85.93 vs 85.93 (+0.00, +0.00%): does not beat | 105.71 vs 105.70 (-0.01, -0.01%): does not beat, noise (DM z -0.27) | 122.01 vs 122.06 (+0.04, +0.04%): beats, noise (DM z +0.96) |
| mean_delta | delta/rmse | 124.94 vs 125.18 (+0.24, +0.19%): beats, noise (DM z +1.84) | 153.44 vs 153.79 (+0.35, +0.23%): beats, noise (DM z +1.36) | 177.13 vs 177.76 (+0.63, +0.36%): beats, noise (DM z +1.60) |
| mean_delta | delta/mae | 85.93 vs 86.21 (+0.28, +0.32%): beats (DM z +2.56) | 105.71 vs 106.28 (+0.56, +0.53%): beats (DM z +2.59) | 122.01 vs 122.89 (+0.88, +0.72%): beats (DM z +2.70) |
| const_var | variance/crps | 63.22 vs 74.59 (+11.37, +15.25%): beats (DM z +25.74) | 78.07 vs 91.38 (+13.32, +14.58%): beats (DM z +19.70) | 90.45 vs 105.35 (+14.90, +14.14%): beats (DM z +18.13) |
| const_var | variance/nll | 6.1788 vs 6.4531 (+0.2743): beats (DM z +6.86) | 6.4122 vs 6.6533 (+0.2411): beats (DM z +4.23) | 6.5478 vs 6.7937 (+0.2459): beats (DM z +4.86) |
| const_var | variance/pit_ks | 0.0449 vs 0.1888 (+0.1439): beats (boot z +22.47) | 0.0439 vs 0.1882 (+0.1443): beats (boot z +15.43) | 0.0577 vs 0.1886 (+0.1309): beats (boot z +13.22) |
| const_var | variance/corr_var_err2_spearman | 0.3026 vs 0.0000 (+0.3026): beats (boot z +12.12) | 0.2955 vs 0.0000 (+0.2955): beats (boot z +10.68) | 0.2990 vs 0.0000 (+0.2990): beats (boot z +10.35) |

## Backtest (costs included)

- n_trades: 458
- total_return: 0.0823
- sharpe_net: 9.4058
- sharpe_gross: 9.4058
- sortino: 12.8674
- max_drawdown: 0.0279
- hit_rate: 0.6332
- hit_rate_gross: 0.6332
- profit_factor: 1.2136
- avg_hold_bars: 10.9672
- exposure: 0.3382
- turnover: 954.3678
- fees_paid: 0.0000
- traded_notional: 9544053.5499
- breakeven_cost_bps: 1.7239
- gross_edge_per_trade_bps: 1.7520
- costs_paid: 0.0000
- gross_pnl: 822.6562
- net_pnl: 822.6562

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 186.3657, indicator 720.5847 (clip 20).
Clipped steps over the run: main 20.0000, indicator 32.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 37.8127 / 24.4965 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3978.0000 / 4192.0000 / 4309.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1426 / 2.9504 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3943.0000 / 4166.0000 / 4276.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 14.9057 / 93.2853 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3971.0000 / 4181.0000 / 4290.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.6375 / 46.0225 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4805.0000 / 4994.0000 / 5165.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 34.4472 / 64.8195 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3967.0000 / 4197.0000 / 4299.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 55.7093 / 508.5103 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 4017.0000 / 4209.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 27.7727 / 72.5091 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 4179.0000 / 4356.0000 / 4462.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 31.8087 / 269.1730 | 4.0000 / 6.0000 | 9.3% / 14.0% | 0.0000 | 3953.0000 / 4154.0000 / 4285.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 186.3657 / 720.5847 | 11.0000 / 12.0000 | 25.6% / 27.9% | 0.0000 | 3978.0000 / 4169.0000 / 4314.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.969 (corr skip/tower=0.203), h1=0.981 (corr skip/tower=0.093), h2=0.973 (corr skip/tower=0.068).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2723, long_above 0.5311, short_below 0.4517, median 0.4928. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +8.23% | +9.41 | +2.79% | 458 |
| buy and hold | +5.54% | +4.90 | +5.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.80% .. +6.04%) | +0.26% | +0.42 | | |

The random null enters at the strategy's rate (0.0466 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 95% on net Sharpe and 98% on gross return.
