# Evaluation report - dev split - run `20261209T030221Z-433c60eb-0eed5a7c-probe__f-3__s0-025442`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7013 | 7937 | 8590 |
| n_eff of the scored moves (n scored // bars ahead) | 701 | 529 | 429 |
| true up-rate | 0.4939 | 0.4989 | 0.4960 |
| calls up (predicted up-rate) | 0.4335 | 0.3573 | 0.3095 |
| accuracy | 0.5360 | 0.5469 | 0.5395 |
| balanced accuracy | 0.5352 | 0.5466 | 0.5380 |
| precision (up) | 0.5345 | 0.5642 | 0.5574 |
| recall / sensitivity (up) | 0.4691 | 0.4040 | 0.3478 |
| specificity (down) | 0.6013 | 0.6892 | 0.7281 |
| F1 (up) | 0.4997 | 0.4709 | 0.4283 |
| MCC | 0.0710 | 0.0973 | 0.0821 |
| AUC | 0.5463 | 0.5595 | 0.5555 |
| AUC unmasked (every bar that moved, no deadband) | 0.5237 | 0.5303 | 0.5320 |
| Brier | 0.2488 | 0.2484 | 0.2486 |
| ECE (positive class) | 0.0203 | 0.0308 | 0.0245 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0061 | 0.0011 | 0.0040 |
| TP / FP / TN / FN | 1625 / 1415 / 2134 / 1839 | 1600 / 1236 / 2741 / 2360 | 1482 / 1177 / 3152 / 2779 |
| Gaussian readout: calls up | 0.7298 | 0.4663 | 0.6162 |
| Gaussian readout: MCC | 0.0122 | 0.0225 | -0.0079 |
| Gaussian readout: AUC | 0.5101 | 0.5146 | 0.4952 |
| Gaussian readout: Brier | 0.2502 | 0.2500 | 0.2502 |
| Gaussian readout: ECE | 0.0123 | 0.0044 | 0.0109 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 65.32 | 79.37 | 90.98 |
| RMSE ($), raw heads | 66.05 | 80.09 | 93.61 |
| RMSE ($), zero prediction | 65.27 | 79.36 | 90.94 |
| MAE ($), served | 44.43 | 54.20 | 62.64 |
| MAE ($), raw heads | 45.42 | 55.00 | 65.55 |
| MAE ($), zero prediction | 44.35 | 54.18 | 62.58 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0013 | -0.0003 | -0.0009 |
| skill vs zero, raw heads | -0.0239 | -0.0184 | -0.0595 |
| EV, served | -0.0015 | -0.0002 | -0.0010 |
| EV, raw heads | -0.0201 | -0.0181 | -0.0576 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0206 | 0.0052 | -0.0179 |
| corr, Spearman, raw heads | 0.0078 | 0.0135 | -0.0083 |
| mean predicted ($), served | 0.93 | -0.11 | 0.51 |
| mean predicted ($), raw heads | 4.95 | -0.73 | 5.97 |
| mean realised ($) | 0.81 | 1.22 | 1.63 |
| share predicted up, raw heads | 0.7891 | 0.5044 | 0.6453 |
| share realised up | 0.4876 | 0.4843 | 0.4882 |
| shrink beta (served = beta x raw, fit on cal) | 0.1886 | 0.1483 | 0.0855 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 34.17 | 41.49 | 48.56 |
| CRPSS vs constant variance | 0.1945 | 0.1975 | 0.1828 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.2331 | 0.2296 | 0.2265 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.2277 | 0.2239 | 0.2206 |
| NLL | 5.5526 | 5.7365 | 5.9116 |
| PIT KS | 0.1097 | 0.1049 | 0.1142 |
| var / err^2 Spearman | 0.3999 | 0.3858 | 0.3855 |
| coverage of the 90% interval | 0.8871 | 0.8861 | 0.8820 |
| width of the 90% interval ($) | 200.54 | 250.05 | 289.76 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0392 | [-0.0054, 0.0814] | NOISE |
| h1 | 0.0292 | [-0.0141, 0.0697] | NOISE |
| h2 | 0.0389 | [-0.0122, 0.0840] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.189 / h1 0.148 / h2 0.085) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4812 | 0.3988 | 0.6042 |
| abs(d h1) <= abs(d h2) | 0.7627 | 0.5351 | 0.5874 |
| full chain h0 <= h1 <= h2 | 0.3065 | 0.0949 | 0.3289 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6441 | 0.6523 | 0.5767 | 0.4012 |
| expected if the two signs were independent | 0.5268 | 0.4997 | 0.4722 | 0.2680 |

- P(up) unanimity (all three horizons call the same side): 0.8166

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0710 vs 0.0427 (+0.0283): beats, noise (boot z +0.93) | 0.0973 vs 0.0643 (+0.0330): beats, noise (boot z +0.94) | 0.0821 vs 0.0604 (+0.0217): beats, noise (boot z +0.61) |
| logreg_lags | direction/auc | 0.5463 vs 0.5309 (+0.0155): beats, noise (boot z +1.16) | 0.5595 vs 0.5389 (+0.0207): beats, noise (boot z +1.06) | 0.5555 vs 0.5381 (+0.0174): beats, noise (boot z +0.88) |
| logreg_lags | direction/brier | 0.2488 vs 0.2494 (+0.0006): beats, noise (DM z +1.14) | 0.2484 vs 0.2494 (+0.0010): beats, noise (DM z +1.46) | 0.2486 vs 0.2494 (+0.0008): beats, noise (DM z +1.15) |
| logreg_lags | direction/ece_pos | 0.0203 vs 0.0078 (-0.0125): does not beat, noise (boot z -1.00) | 0.0308 vs 0.0174 (-0.0133): does not beat, noise (boot z -0.79) | 0.0245 vs 0.0148 (-0.0096): does not beat, noise (boot z -0.65) |
| logreg_lags | direction/acc | 0.5360 vs 0.5180 (+0.0180): beats, noise (DM z +1.09) | 0.5469 vs 0.5156 (+0.0314): beats, noise (DM z +1.79) | 0.5395 vs 0.5186 (+0.0208): beats, noise (DM z +1.19) |
| logreg_lags | direction/bal_acc | 0.5352 vs 0.5133 (+0.0219): beats, noise (boot z +1.60) | 0.5466 vs 0.5146 (+0.0320): beats (boot z +2.20) | 0.5380 vs 0.5152 (+0.0228): beats, noise (boot z +1.55) |
| contrarian | direction/mcc | 0.0710 vs 0.0459 (+0.0251): beats, noise (boot z +0.76) | 0.0973 vs 0.0366 (+0.0607): beats, noise (boot z +1.68) | 0.0821 vs 0.0476 (+0.0346): beats, noise (boot z +0.84) |
| contrarian | direction/auc | 0.5463 vs 0.5211 (+0.0252): beats, noise (boot z +1.38) | 0.5595 vs 0.5292 (+0.0304): beats, noise (boot z +1.41) | 0.5555 vs 0.5461 (+0.0095): beats, noise (boot z +0.38) |
| contrarian | direction/brier | 0.2488 vs 0.2498 (+0.0010): beats, noise (DM z +1.47) | 0.2484 vs 0.2498 (+0.0014): beats, noise (DM z +1.90) | 0.2486 vs 0.2495 (+0.0009): beats, noise (DM z +1.18) |
| contrarian | direction/ece_pos | 0.0203 vs 0.0099 (-0.0104): does not beat, noise (boot z -0.75) | 0.0308 vs 0.0159 (-0.0149): does not beat, noise (boot z -0.85) | 0.0245 vs 0.0138 (-0.0106): does not beat, noise (boot z -0.67) |
| contrarian | direction/acc | 0.5360 vs 0.5146 (+0.0214): beats, noise (DM z +1.15) | 0.5469 vs 0.5074 (+0.0396): beats (DM z +2.19) | 0.5395 vs 0.5111 (+0.0284): beats, noise (DM z +1.54) |
| contrarian | direction/bal_acc | 0.5352 vs 0.5090 (+0.0262): beats, noise (boot z +1.86) | 0.5466 vs 0.5064 (+0.0403): beats (boot z +2.76) | 0.5380 vs 0.5073 (+0.0307): beats (boot z +2.04) |
| class_prior | direction/mcc | 0.0710 vs 0.0000 (+0.0710): beats (boot z +2.55) | 0.0973 vs 0.0000 (+0.0973): beats (boot z +3.32) | 0.0821 vs 0.0000 (+0.0821): beats (boot z +2.63) |
| class_prior | direction/auc | 0.5463 vs 0.5000 (+0.0463): beats (boot z +2.68) | 0.5595 vs 0.5000 (+0.0595): beats (boot z +3.20) | 0.5555 vs 0.5000 (+0.0555): beats (boot z +2.87) |
| class_prior | direction/brier | 0.2488 vs 0.2500 (+0.0013): beats, noise (DM z +1.78) | 0.2484 vs 0.2502 (+0.0018): beats (DM z +2.34) | 0.2486 vs 0.2502 (+0.0015): beats (DM z +2.02) |
| class_prior | direction/ece_pos | 0.0203 vs 0.0092 (-0.0111): does not beat, noise (boot z -0.74) | 0.0308 vs 0.0150 (-0.0158): does not beat, noise (boot z -0.87) | 0.0245 vs 0.0129 (-0.0116): does not beat, noise (boot z -0.69) |
| class_prior | direction/acc | 0.5360 vs 0.5061 (+0.0299): beats, noise (DM z +1.60) | 0.5469 vs 0.5011 (+0.0459): beats (DM z +2.52) | 0.5395 vs 0.5040 (+0.0355): beats, noise (DM z +1.92) |
| class_prior | direction/bal_acc | 0.5352 vs 0.5000 (+0.0352): beats (boot z +2.55) | 0.5466 vs 0.5000 (+0.0466): beats (boot z +3.32) | 0.5380 vs 0.5000 (+0.0380): beats (boot z +2.63) |
| zero_delta | delta/rmse | 65.32 vs 65.27 (-0.04, -0.07%): does not beat, noise (DM z -0.99) | 79.37 vs 79.36 (-0.01, -0.01%): does not beat, noise (DM z -0.18) | 90.98 vs 90.94 (-0.04, -0.04%): does not beat, noise (DM z -0.59) |
| zero_delta | delta/mae | 44.43 vs 44.35 (-0.08, -0.17%): does not beat, significantly worse (DM z -2.20) | 54.20 vs 54.18 (-0.02, -0.04%): does not beat, noise (DM z -0.61) | 62.64 vs 62.58 (-0.06, -0.10%): does not beat, noise (DM z -1.38) |
| mean_delta | delta/rmse | 65.32 vs 65.39 (+0.07, +0.10%): beats, noise (DM z +0.76) | 79.37 vs 79.57 (+0.20, +0.25%): beats, noise (DM z +1.62) | 90.98 vs 91.26 (+0.28, +0.31%): beats, noise (DM z +1.38) |
| mean_delta | delta/mae | 44.43 vs 44.41 (-0.02, -0.04%): does not beat, noise (DM z -0.21) | 54.20 vs 54.25 (+0.05, +0.09%): beats, noise (DM z +0.42) | 62.64 vs 62.73 (+0.08, +0.13%): beats, noise (DM z +0.44) |
| const_var | variance/crps | 34.17 vs 42.43 (+8.25, +19.45%): beats (DM z +35.34) | 41.49 vs 51.70 (+10.21, +19.75%): beats (DM z +28.56) | 48.56 vs 59.42 (+10.86, +18.28%): beats (DM z +25.94) |
| const_var | variance/nll | 5.5526 vs 5.9299 (+0.3773): beats (DM z +25.03) | 5.7365 vs 6.1252 (+0.3887): beats (DM z +20.37) | 5.9116 vs 6.2634 (+0.3518): beats (DM z +21.11) |
| const_var | variance/pit_ks | 0.1097 vs 0.2107 (+0.1010): beats (boot z +12.04) | 0.1049 vs 0.2125 (+0.1075): beats (boot z +14.89) | 0.1142 vs 0.2136 (+0.0995): beats (boot z +10.87) |
| const_var | variance/corr_var_err2_spearman | 0.3999 vs 0.0000 (+0.3999): beats (boot z +14.68) | 0.3858 vs 0.0000 (+0.3858): beats (boot z +13.48) | 0.3855 vs 0.0000 (+0.3855): beats (boot z +13.44) |
| rv_gauss | variance/crps | 34.17 vs 32.77 (-1.41, -4.29%): does not beat, significantly worse (DM z -9.79) | 41.49 vs 40.13 (-1.36, -3.40%): does not beat, significantly worse (DM z -7.23) | 48.56 vs 46.31 (-2.25, -4.85%): does not beat, significantly worse (DM z -7.69) |
| rv_gauss | variance/nll | 5.5526 vs 5.6198 (+0.0672): beats, noise (DM z +1.43) | 5.7365 vs 5.8500 (+0.1135): beats (DM z +2.01) | 5.9116 vs 5.9969 (+0.0852): beats, noise (DM z +1.28) |
| rv_gauss | variance/pit_ks | 0.1097 vs 0.0351 (-0.0745): does not beat, significantly worse (boot z -7.33) | 0.1049 vs 0.0375 (-0.0674): does not beat, significantly worse (boot z -6.44) | 0.1142 vs 0.0421 (-0.0720): does not beat, significantly worse (boot z -5.79) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3999 vs 0.4024 (-0.0025): does not beat, noise (boot z -0.32) | 0.3858 vs 0.3861 (-0.0002): does not beat, noise (boot z -0.03) | 0.3855 vs 0.3788 (+0.0067): beats, noise (boot z +0.74) |
| har | variance/crps | 34.17 vs 32.54 (-1.64, -5.03%): does not beat, significantly worse (DM z -12.16) | 41.49 vs 39.83 (-1.66, -4.16%): does not beat, significantly worse (DM z -9.59) | 48.56 vs 45.96 (-2.60, -5.66%): does not beat, significantly worse (DM z -9.74) |
| har | variance/nll | 5.5526 vs 5.5377 (-0.0149): does not beat, noise (DM z -0.35) | 5.7365 vs 5.7325 (-0.0040): does not beat, noise (DM z -0.09) | 5.9116 vs 5.8683 (-0.0433): does not beat, noise (DM z -0.87) |
| har | variance/pit_ks | 0.1097 vs 0.0284 (-0.0813): does not beat, significantly worse (boot z -9.21) | 0.1049 vs 0.0275 (-0.0774): does not beat, significantly worse (boot z -9.35) | 0.1142 vs 0.0303 (-0.0839): does not beat, significantly worse (boot z -8.52) |
| har | variance/corr_var_err2_spearman | 0.3999 vs 0.4184 (-0.0185): does not beat, significantly worse (boot z -2.49) | 0.3858 vs 0.3975 (-0.0116): does not beat, noise (boot z -1.36) | 0.3855 vs 0.3879 (-0.0023): does not beat, noise (boot z -0.23) |

## Backtest (costs included)

- n_trades: 441
- total_return: 0.0659
- sharpe_net: 14.2554
- sharpe_gross: 14.2554
- sortino: 19.8479
- max_drawdown: 0.0197
- hit_rate: 0.5828
- hit_rate_gross: 0.5828
- profit_factor: 1.3642
- avg_hold_bars: 12.6667
- exposure: 0.3761
- turnover: 914.4211
- fees_paid: 0.0000
- traded_notional: 9144195.8472
- breakeven_cost_bps: 1.4405
- gross_edge_per_trade_bps: 1.4549
- costs_paid: 0.0000
- gross_pnl: 658.6207
- net_pnl: 658.6207

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 114.1495, indicator 469.4387 (clip 20).
Clipped steps over the run: main 10.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.2633 / 8.8578 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3443.0000 / 3694.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0554 / 2.1859 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3504.0000 / 3774.0000 / 3906.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.5999 / 7.3756 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3479.0000 / 3729.0000 / 3899.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.4605 / 30.9595 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4141.0000 / 4442.0000 / 4658.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.5414 / 15.5695 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3445.0000 / 3779.0000 / 3950.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 39.1889 / 132.7332 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3468.0000 / 3743.0000 / 3917.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 114.1495 / 469.4387 | 5.0000 / 3.0000 | 11.6% / 7.0% | 0.0000 | 3601.0000 / 3877.0000 / 4055.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 31.4839 / 87.8559 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3484.0000 / 3757.0000 / 3929.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.970 (corr skip/tower=0.114), h1=0.886 (corr skip/tower=0.325), h2=0.892 (corr skip/tower=0.179).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-01T19:03:00 .. 2026-08-12T02:33:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.375, long_above 0.5181, short_below 0.4629, median 0.4928. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +6.59% | +14.26 | +1.97% | 441 |
| buy and hold | +2.01% | +3.06 | +3.30% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.68% .. +3.63%) | +0.13% | +0.30 | | |

The random null enters at the strategy's rate (0.0476 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 99% on net Sharpe and 100% on gross return.
