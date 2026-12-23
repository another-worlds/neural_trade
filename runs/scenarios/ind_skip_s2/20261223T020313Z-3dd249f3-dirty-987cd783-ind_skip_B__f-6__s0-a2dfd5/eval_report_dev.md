# Evaluation report - dev split - run `20261223T020313Z-3dd249f3-dirty-987cd783-ind_skip_B__f-6__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8416 | 9439 | 10135 |
| n_eff of the scored moves (n scored // bars ahead) | 841 | 629 | 506 |
| true up-rate | 0.4958 | 0.4925 | 0.4926 |
| calls up (predicted up-rate) | 0.5184 | 0.5210 | 0.4856 |
| accuracy | 0.5240 | 0.5181 | 0.5214 |
| balanced accuracy | 0.5242 | 0.5184 | 0.5212 |
| precision (up) | 0.5191 | 0.5102 | 0.5144 |
| recall / sensitivity (up) | 0.5428 | 0.5397 | 0.5071 |
| specificity (down) | 0.5055 | 0.4971 | 0.5352 |
| F1 (up) | 0.5307 | 0.5245 | 0.5107 |
| MCC | 0.0483 | 0.0368 | 0.0423 |
| AUC | 0.5353 | 0.5287 | 0.5296 |
| AUC unmasked (every bar that moved, no deadband) | 0.5247 | 0.5218 | 0.5169 |
| Brier | 0.2491 | 0.2493 | 0.2493 |
| ECE (positive class) | 0.0065 | 0.0097 | 0.0105 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0042 | 0.0075 | 0.0074 |
| TP / FP / TN / FN | 2265 / 2098 / 2145 / 1908 | 2509 / 2409 / 2381 / 2140 | 2532 / 2390 / 2752 / 2461 |
| Gaussian readout: calls up | 0.7281 | 0.3997 | 0.3852 |
| Gaussian readout: MCC | 0.0003 | 0.0284 | 0.0124 |
| Gaussian readout: AUC | 0.4928 | 0.5131 | 0.5062 |
| Gaussian readout: Brier | 0.2502 | 0.2499 | 0.2500 |
| Gaussian readout: ECE | 0.0089 | 0.0124 | 0.0066 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 102.27 | 124.10 | 141.52 |
| RMSE ($), raw heads | 102.97 | 124.73 | 143.32 |
| RMSE ($), zero prediction | 102.23 | 124.13 | 141.53 |
| MAE ($), served | 67.06 | 82.27 | 95.11 |
| MAE ($), raw heads | 67.65 | 83.01 | 96.94 |
| MAE ($), zero prediction | 67.02 | 82.29 | 95.11 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0007 | 0.0004 | 0.0000 |
| skill vs zero, raw heads | -0.0146 | -0.0097 | -0.0256 |
| EV, served | -0.0004 | 0.0003 | -0.0001 |
| EV, raw heads | -0.0110 | -0.0103 | -0.0263 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0004 | 0.0201 | -0.0032 |
| corr, Spearman, raw heads | -0.0059 | 0.0237 | 0.0030 |
| mean predicted ($), served | 0.77 | -0.34 | -0.23 |
| mean predicted ($), raw heads | 4.32 | -4.65 | -6.48 |
| mean realised ($) | -2.19 | -3.30 | -4.34 |
| share predicted up, raw heads | 0.7348 | 0.3890 | 0.3769 |
| share realised up | 0.4918 | 0.4926 | 0.4983 |
| shrink beta (served = beta x raw, fit on cal) | 0.1779 | 0.0739 | 0.0361 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 50.35 | 61.67 | 71.81 |
| CRPSS vs constant variance | 0.0967 | 0.0940 | 0.0816 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1099 | 0.1057 | 0.1017 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1040 | 0.0988 | 0.0932 |
| NLL | 5.9142 | 6.1227 | 6.2886 |
| PIT KS | 0.0765 | 0.0752 | 0.0935 |
| var / err^2 Spearman | 0.2796 | 0.2844 | 0.2818 |
| coverage of the 90% interval | 0.8973 | 0.8921 | 0.8893 |
| width of the 90% interval ($) | 302.65 | 367.55 | 418.49 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0451 | [0.0057, 0.0807] | WORKS |
| h1 | 0.0390 | [0.0025, 0.0733] | WORKS |
| h2 | 0.0230 | [-0.0187, 0.0612] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.178 / h1 0.074 / h2 0.036) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5577 | 0.3355 | 0.6010 |
| abs(d h1) <= abs(d h2) | 0.7933 | 0.4273 | 0.5814 |
| full chain h0 <= h1 <= h2 | 0.4257 | 0.0848 | 0.3140 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5842 | 0.6386 | 0.6680 | 0.3388 |
| expected if the two signs were independent | 0.5024 | 0.4976 | 0.5057 | 0.2271 |

- P(up) unanimity (all three horizons call the same side): 0.8457

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0483 vs 0.0487 (-0.0004): does not beat, noise (boot z -0.02) | 0.0368 vs 0.0355 (+0.0013): beats, noise (boot z +0.06) | 0.0423 vs 0.0510 (-0.0087): does not beat, noise (boot z -0.43) |
| logreg_lags | direction/auc | 0.5353 vs 0.5319 (+0.0034): beats, noise (boot z +0.44) | 0.5287 vs 0.5258 (+0.0029): beats, noise (boot z +0.34) | 0.5296 vs 0.5346 (-0.0049): does not beat, noise (boot z -0.52) |
| logreg_lags | direction/brier | 0.2491 vs 0.2491 (+0.0000): beats, noise (DM z +0.04) | 0.2493 vs 0.2495 (+0.0002): beats, noise (DM z +0.31) | 0.2493 vs 0.2492 (-0.0001): does not beat, noise (DM z -0.12) |
| logreg_lags | direction/ece_pos | 0.0065 vs 0.0054 (-0.0011): does not beat, noise (boot z -0.20) | 0.0097 vs 0.0077 (-0.0021): does not beat, noise (boot z -0.34) | 0.0105 vs 0.0084 (-0.0021): does not beat, noise (boot z -0.32) |
| logreg_lags | direction/acc | 0.5240 vs 0.5245 (-0.0005): does not beat, noise (DM z -0.06) | 0.5181 vs 0.5186 (-0.0005): does not beat, noise (DM z -0.05) | 0.5214 vs 0.5262 (-0.0048): does not beat, noise (DM z -0.47) |
| logreg_lags | direction/bal_acc | 0.5242 vs 0.5243 (-0.0002): does not beat, noise (boot z -0.02) | 0.5184 vs 0.5176 (+0.0008): beats, noise (boot z +0.08) | 0.5212 vs 0.5254 (-0.0042): does not beat, noise (boot z -0.41) |
| contrarian | direction/mcc | 0.0483 vs 0.0509 (-0.0026): does not beat, noise (boot z -0.12) | 0.0368 vs 0.0506 (-0.0138): does not beat, noise (boot z -0.74) | 0.0423 vs 0.0827 (-0.0404): does not beat, significantly worse (boot z -1.98) |
| contrarian | direction/auc | 0.5353 vs 0.5313 (+0.0040): beats, noise (boot z +0.32) | 0.5287 vs 0.5281 (+0.0006): beats, noise (boot z +0.06) | 0.5296 vs 0.5410 (-0.0114): does not beat, noise (boot z -1.05) |
| contrarian | direction/brier | 0.2491 vs 0.2494 (+0.0003): beats, noise (DM z +0.57) | 0.2493 vs 0.2495 (+0.0002): beats, noise (DM z +0.28) | 0.2493 vs 0.2493 (+0.0000): beats, noise (DM z +0.06) |
| contrarian | direction/ece_pos | 0.0065 vs 0.0134 (+0.0068): beats, noise (boot z +0.94) | 0.0097 vs 0.0115 (+0.0018): beats, noise (boot z +0.24) | 0.0105 vs 0.0253 (+0.0147): beats, noise (boot z +1.67) |
| contrarian | direction/acc | 0.5240 vs 0.5258 (-0.0018): does not beat, noise (DM z -0.15) | 0.5181 vs 0.5258 (-0.0077): does not beat, noise (DM z -0.76) | 0.5214 vs 0.5405 (-0.0191): does not beat, noise (DM z -1.82) |
| contrarian | direction/bal_acc | 0.5242 vs 0.5251 (-0.0010): does not beat, noise (boot z -0.09) | 0.5184 vs 0.5252 (-0.0069): does not beat, noise (boot z -0.73) | 0.5212 vs 0.5412 (-0.0200): does not beat, significantly worse (boot z -1.97) |
| class_prior | direction/mcc | 0.0483 vs 0.0000 (+0.0483): beats (boot z +2.10) | 0.0368 vs 0.0000 (+0.0368): beats, noise (boot z +1.50) | 0.0423 vs 0.0000 (+0.0423): beats, noise (boot z +1.63) |
| class_prior | direction/auc | 0.5353 vs 0.5000 (+0.0353): beats (boot z +2.52) | 0.5287 vs 0.5000 (+0.0287): beats, noise (boot z +1.85) | 0.5296 vs 0.5000 (+0.0296): beats, noise (boot z +1.76) |
| class_prior | direction/brier | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.39) | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +0.94) | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +1.64) |
| class_prior | direction/ece_pos | 0.0065 vs 0.0014 (-0.0052): does not beat, noise (boot z -0.82) | 0.0097 vs 0.0054 (-0.0043): does not beat, noise (boot z -0.77) | 0.0105 vs 0.0085 (-0.0020): does not beat, noise (boot z -0.27) |
| class_prior | direction/acc | 0.5240 vs 0.5042 (+0.0198): beats, noise (DM z +1.05) | 0.5181 vs 0.5075 (+0.0106): beats, noise (DM z +0.49) | 0.5214 vs 0.4926 (+0.0287): beats, noise (DM z +1.33) |
| class_prior | direction/bal_acc | 0.5242 vs 0.5000 (+0.0242): beats (boot z +2.10) | 0.5184 vs 0.5000 (+0.0184): beats, noise (boot z +1.50) | 0.5212 vs 0.5000 (+0.0212): beats, noise (boot z +1.63) |
| zero_delta | delta/rmse | 102.27 vs 102.23 (-0.04, -0.04%): does not beat, noise (DM z -0.55) | 124.10 vs 124.13 (+0.03, +0.02%): beats, noise (DM z +0.54) | 141.52 vs 141.53 (+0.00, +0.00%): beats, noise (DM z +0.07) |
| zero_delta | delta/mae | 67.06 vs 67.02 (-0.04, -0.06%): does not beat, noise (DM z -1.01) | 82.27 vs 82.29 (+0.02, +0.02%): beats, noise (DM z +0.62) | 95.11 vs 95.11 (-0.00, -0.00%): does not beat, noise (DM z -0.08) |
| mean_delta | delta/rmse | 102.27 vs 102.24 (-0.03, -0.03%): does not beat, noise (DM z -0.43) | 124.10 vs 124.15 (+0.04, +0.03%): beats, noise (DM z +0.75) | 141.52 vs 141.55 (+0.03, +0.02%): beats, noise (DM z +0.64) |
| mean_delta | delta/mae | 67.06 vs 67.03 (-0.03, -0.05%): does not beat, noise (DM z -0.87) | 82.27 vs 82.30 (+0.02, +0.03%): beats, noise (DM z +0.79) | 95.11 vs 95.12 (+0.00, +0.00%): beats, noise (DM z +0.13) |
| const_var | variance/crps | 50.35 vs 55.74 (+5.39, +9.67%): beats (DM z +23.06) | 61.67 vs 68.08 (+6.40, +9.40%): beats (DM z +19.15) | 71.81 vs 78.19 (+6.38, +8.16%): beats (DM z +17.47) |
| const_var | variance/nll | 5.9142 vs 6.1318 (+0.2177): beats (DM z +10.85) | 6.1227 vs 6.3275 (+0.2048): beats (DM z +9.29) | 6.2886 vs 6.4611 (+0.1725): beats (DM z +9.69) |
| const_var | variance/pit_ks | 0.0765 vs 0.1567 (+0.0802): beats (boot z +17.19) | 0.0752 vs 0.1561 (+0.0809): beats (boot z +17.12) | 0.0935 vs 0.1556 (+0.0621): beats (boot z +15.15) |
| const_var | variance/corr_var_err2_spearman | 0.2796 vs 0.0000 (+0.2796): beats (boot z +10.77) | 0.2844 vs 0.0000 (+0.2844): beats (boot z +10.11) | 0.2818 vs 0.0000 (+0.2818): beats (boot z +9.33) |
| rv_gauss | variance/crps | 50.35 vs 49.95 (-0.41, -0.81%): does not beat, significantly worse (DM z -3.07) | 61.67 vs 61.35 (-0.32, -0.53%): does not beat, noise (DM z -1.64) | 71.81 vs 70.90 (-0.91, -1.28%): does not beat, significantly worse (DM z -2.92) |
| rv_gauss | variance/nll | 5.9142 vs 5.9685 (+0.0543): beats (DM z +2.28) | 6.1227 vs 6.1938 (+0.0711): beats (DM z +2.26) | 6.2886 vs 6.3496 (+0.0610): beats, noise (DM z +1.43) |
| rv_gauss | variance/pit_ks | 0.0765 vs 0.0258 (-0.0506): does not beat, significantly worse (boot z -8.46) | 0.0752 vs 0.0303 (-0.0449): does not beat, significantly worse (boot z -5.80) | 0.0935 vs 0.0321 (-0.0613): does not beat, significantly worse (boot z -5.94) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2796 vs 0.2809 (-0.0013): does not beat, noise (boot z -0.15) | 0.2844 vs 0.2774 (+0.0070): beats, noise (boot z +0.68) | 0.2818 vs 0.2647 (+0.0171): beats, noise (boot z +1.67) |
| har | variance/crps | 50.35 vs 49.61 (-0.74, -1.49%): does not beat, significantly worse (DM z -6.68) | 61.67 vs 60.88 (-0.79, -1.30%): does not beat, significantly worse (DM z -4.97) | 71.81 vs 70.24 (-1.58, -2.24%): does not beat, significantly worse (DM z -6.40) |
| har | variance/nll | 5.9142 vs 5.9180 (+0.0038): beats, noise (DM z +0.23) | 6.1227 vs 6.1362 (+0.0135): beats, noise (DM z +0.60) | 6.2886 vs 6.2856 (-0.0030): does not beat, noise (DM z -0.09) |
| har | variance/pit_ks | 0.0765 vs 0.0251 (-0.0513): does not beat, significantly worse (boot z -11.09) | 0.0752 vs 0.0267 (-0.0485): does not beat, significantly worse (boot z -10.88) | 0.0935 vs 0.0268 (-0.0667): does not beat, significantly worse (boot z -11.70) |
| har | variance/corr_var_err2_spearman | 0.2796 vs 0.3003 (-0.0206): does not beat, significantly worse (boot z -2.37) | 0.2844 vs 0.2944 (-0.0100): does not beat, noise (boot z -0.87) | 0.2818 vs 0.2852 (-0.0034): does not beat, noise (boot z -0.30) |

## Backtest (costs included)

- n_trades: 425
- total_return: 0.0289
- sharpe_net: 5.3473
- sharpe_gross: 5.3473
- sortino: 7.5413
- max_drawdown: 0.0211
- hit_rate: 0.5553
- hit_rate_gross: 0.5553
- profit_factor: 1.1256
- avg_hold_bars: 12.0353
- exposure: 0.3445
- turnover: 866.1539
- fees_paid: 0.0000
- traded_notional: 8661195.2142
- breakeven_cost_bps: 0.6662
- gross_edge_per_trade_bps: 0.6833
- costs_paid: 0.0000
- gross_pnl: 288.5100
- net_pnl: 288.5100

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 254.7489, indicator 486.5273 (clip 20).
Clipped steps over the run: main 10.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.2919 / 3.6472 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3545.0000 / 3884.0000 / 4043.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.6965 / 1.4399 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3573.0000 / 3838.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.4762 / 7.9578 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3586.0000 / 3862.0000 / 4043.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.0576 / 10.7882 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4253.0000 / 4592.0000 / 4835.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 22.1326 / 60.7273 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3560.0000 / 3794.0000 / 3982.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 254.7489 / 404.5712 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3538.0000 / 3829.0000 / 4001.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 166.6817 / 486.5273 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3715.0000 / 4006.0000 / 4156.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 85.9812 / 344.0358 | 5.0000 / 3.0000 | 11.6% / 7.0% | 0.0000 | 3571.0000 / 3869.0000 / 4017.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.980 (corr skip/tower=0.260), h1=0.954 (corr skip/tower=0.186), h2=0.966 (corr skip/tower=0.386).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-21T14:26:00 .. 2026-05-31T21:56:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5056, long_above 0.5231, short_below 0.4729, median 0.4993. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.89% | +5.35 | +2.11% | 425 |
| buy and hold | -3.96% | -4.43 | +7.03% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.71% .. +4.65%) | -0.04% | -0.10 | | |

The random null enters at the strategy's rate (0.0437 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 87% of its seeds on net return, 86% on net Sharpe and 87% on gross return.
