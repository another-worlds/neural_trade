# Evaluation report - dev split - run `20261203T164749Z-31e4106a-35208446-noprobe__f-3__s1-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7013 | 7937 | 8590 |
| n_eff of the scored moves (n scored // bars ahead) | 701 | 529 | 429 |
| true up-rate | 0.4939 | 0.4989 | 0.4960 |
| calls up (predicted up-rate) | 0.5909 | 0.3951 | 0.4710 |
| accuracy | 0.5272 | 0.5444 | 0.5445 |
| balanced accuracy | 0.5283 | 0.5442 | 0.5442 |
| precision (up) | 0.5179 | 0.5548 | 0.5430 |
| recall / sensitivity (up) | 0.6195 | 0.4394 | 0.5156 |
| specificity (down) | 0.4370 | 0.6490 | 0.5729 |
| F1 (up) | 0.5641 | 0.4904 | 0.5290 |
| MCC | 0.0575 | 0.0904 | 0.0886 |
| AUC | 0.5521 | 0.5701 | 0.5640 |
| AUC unmasked (every bar that moved, no deadband) | 0.5261 | 0.5370 | 0.5382 |
| Brier | 0.2487 | 0.2480 | 0.2483 |
| ECE (positive class) | 0.0111 | 0.0278 | 0.0294 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0061 | 0.0011 | 0.0040 |
| TP / FP / TN / FN | 2146 / 1998 / 1551 / 1318 | 1740 / 1396 / 2581 / 2220 | 2197 / 1849 / 2480 / 2064 |
| Gaussian readout: calls up | 0.5303 | 0.4671 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0012 | 0.0558 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5083 | 0.5259 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | 0.2498 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0070 | 0.0234 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5303 | 0.4671 | 0.7772 |
| Gaussian readout of the raw heads: MCC | 0.0012 | 0.0558 | 0.0232 |
| Gaussian readout of the raw heads: AUC | 0.5083 | 0.5259 | 0.5273 |
| Gaussian readout of the raw heads: Brier | 0.2534 | 0.2532 | 0.2578 |
| Gaussian readout of the raw heads: ECE | 0.0467 | 0.0334 | 0.0776 |

beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 65.27 | 79.35 | 90.94 |
| RMSE ($), raw heads | 65.87 | 80.71 | 93.89 |
| RMSE ($), zero prediction | 65.27 | 79.36 | 90.94 |
| MAE ($), served | 44.37 | 54.18 | 62.58 |
| MAE ($), raw heads | 45.28 | 55.71 | 66.31 |
| MAE ($), zero prediction | 44.35 | 54.18 | 62.58 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0001 | 0.0002 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0183 | -0.0343 | -0.0659 |
| EV, served | 0.0001 | 0.0002 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0183 | -0.0346 | -0.0480 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0093 | 0.0148 | 0.0153 |
| corr, Spearman, raw heads | 0.0104 | 0.0380 | 0.0354 |
| mean predicted ($), served | 0.15 | 0.08 | 0.00 |
| mean predicted ($), raw heads | 1.61 | 1.04 | 13.90 |
| mean realised ($) | 0.81 | 1.22 | 1.63 |
| share predicted up, raw heads | 0.5711 | 0.4951 | 0.8058 |
| share realised up | 0.4876 | 0.4843 | 0.4882 |
| shrink beta (served = beta x raw, fit on cal) | 0.0952 | 0.0729 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 34.05 | 41.64 | 48.11 |
| CRPSS vs constant variance | 0.1973 | 0.1947 | 0.1903 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.2331 | 0.2296 | 0.2265 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.2277 | 0.2239 | 0.2206 |
| NLL | 5.5387 | 5.7400 | 5.8887 |
| PIT KS | 0.1096 | 0.1089 | 0.1092 |
| var / err^2 Spearman | 0.4079 | 0.3842 | 0.3753 |
| coverage of the 90% interval | 0.8871 | 0.8867 | 0.8830 |
| width of the 90% interval ($) | 200.16 | 250.36 | 289.73 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0770 | [0.0325, 0.1219] | WORKS |
| h1 | 0.0714 | [0.0196, 0.1180] | WORKS |
| h2 | 0.0613 | [0.0154, 0.1123] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.095 / h1 0.073 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6998 | 0.5817 | 0.6042 |
| abs(d h1) <= abs(d h2) | 0.7298 | n/a (beta = 0: served delta is 0) | 0.5874 |
| full chain h0 <= h1 <= h2 | 0.4674 | n/a (beta = 0: served delta is 0) | 0.3289 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6262 | 0.6730 | 0.6899 | 0.4030 |
| expected if the two signs were independent | 0.5269 | 0.5001 | 0.5323 | 0.2543 |

- P(up) unanimity (all three horizons call the same side): 0.7650

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0575 vs 0.0427 (+0.0148): beats, noise (boot z +0.44) | 0.0904 vs 0.0643 (+0.0261): beats, noise (boot z +0.79) | 0.0886 vs 0.0604 (+0.0282): beats, noise (boot z +0.76) |
| logreg_lags | direction/auc | 0.5521 vs 0.5309 (+0.0213): beats, noise (boot z +1.44) | 0.5701 vs 0.5389 (+0.0312): beats, noise (boot z +1.88) | 0.5640 vs 0.5381 (+0.0259): beats, noise (boot z +1.39) |
| logreg_lags | direction/brier | 0.2487 vs 0.2494 (+0.0006): beats, noise (DM z +0.91) | 0.2480 vs 0.2494 (+0.0014): beats (DM z +2.06) | 0.2483 vs 0.2494 (+0.0011): beats, noise (DM z +1.27) |
| logreg_lags | direction/ece_pos | 0.0111 vs 0.0078 (-0.0033): does not beat, noise (boot z -0.28) | 0.0278 vs 0.0174 (-0.0103): does not beat, noise (boot z -0.62) | 0.0294 vs 0.0148 (-0.0146): does not beat, noise (boot z -0.83) |
| logreg_lags | direction/acc | 0.5272 vs 0.5180 (+0.0091): beats, noise (DM z +0.44) | 0.5444 vs 0.5156 (+0.0289): beats, noise (DM z +1.55) | 0.5445 vs 0.5186 (+0.0258): beats, noise (DM z +1.13) |
| logreg_lags | direction/bal_acc | 0.5283 vs 0.5133 (+0.0150): beats, noise (boot z +1.01) | 0.5442 vs 0.5146 (+0.0296): beats (boot z +2.09) | 0.5442 vs 0.5152 (+0.0290): beats, noise (boot z +1.76) |
| contrarian | direction/mcc | 0.0575 vs 0.0459 (+0.0116): beats, noise (boot z +0.32) | 0.0904 vs 0.0366 (+0.0538): beats, noise (boot z +1.55) | 0.0886 vs 0.0476 (+0.0411): beats, noise (boot z +0.96) |
| contrarian | direction/auc | 0.5521 vs 0.5211 (+0.0310): beats, noise (boot z +1.60) | 0.5701 vs 0.5292 (+0.0409): beats (boot z +2.04) | 0.5640 vs 0.5461 (+0.0179): beats, noise (boot z +0.75) |
| contrarian | direction/brier | 0.2487 vs 0.2498 (+0.0010): beats, noise (DM z +1.22) | 0.2480 vs 0.2498 (+0.0018): beats (DM z +2.45) | 0.2483 vs 0.2495 (+0.0012): beats, noise (DM z +1.31) |
| contrarian | direction/ece_pos | 0.0111 vs 0.0099 (-0.0012): does not beat, noise (boot z -0.09) | 0.0278 vs 0.0159 (-0.0119): does not beat, noise (boot z -0.68) | 0.0294 vs 0.0138 (-0.0156): does not beat, noise (boot z -0.86) |
| contrarian | direction/acc | 0.5272 vs 0.5146 (+0.0125): beats, noise (DM z +0.55) | 0.5444 vs 0.5074 (+0.0370): beats, noise (DM z +1.92) | 0.5445 vs 0.5111 (+0.0334): beats, noise (DM z +1.39) |
| contrarian | direction/bal_acc | 0.5283 vs 0.5090 (+0.0192): beats, noise (boot z +1.28) | 0.5442 vs 0.5064 (+0.0378): beats (boot z +2.63) | 0.5442 vs 0.5073 (+0.0370): beats (boot z +2.22) |
| class_prior | direction/mcc | 0.0575 vs 0.0000 (+0.0575): beats (boot z +1.99) | 0.0904 vs 0.0000 (+0.0904): beats (boot z +3.15) | 0.0886 vs 0.0000 (+0.0886): beats (boot z +2.75) |
| class_prior | direction/auc | 0.5521 vs 0.5000 (+0.0521): beats (boot z +2.90) | 0.5701 vs 0.5000 (+0.0701): beats (boot z +3.85) | 0.5640 vs 0.5000 (+0.0640): beats (boot z +3.23) |
| class_prior | direction/brier | 0.2487 vs 0.2500 (+0.0013): beats, noise (DM z +1.54) | 0.2480 vs 0.2502 (+0.0022): beats (DM z +2.87) | 0.2483 vs 0.2502 (+0.0018): beats (DM z +2.02) |
| class_prior | direction/ece_pos | 0.0111 vs 0.0092 (-0.0018): does not beat, noise (boot z -0.13) | 0.0278 vs 0.0150 (-0.0127): does not beat, noise (boot z -0.71) | 0.0294 vs 0.0129 (-0.0166): does not beat, noise (boot z -0.88) |
| class_prior | direction/acc | 0.5272 vs 0.5061 (+0.0211): beats, noise (DM z +0.93) | 0.5444 vs 0.5011 (+0.0433): beats (DM z +2.22) | 0.5445 vs 0.5040 (+0.0405): beats, noise (DM z +1.68) |
| class_prior | direction/bal_acc | 0.5283 vs 0.5000 (+0.0283): beats (boot z +1.99) | 0.5442 vs 0.5000 (+0.0442): beats (boot z +3.14) | 0.5442 vs 0.5000 (+0.0442): beats (boot z +2.75) |
| zero_delta | delta/rmse | 65.27 vs 65.27 (+0.00, +0.01%): beats, noise (DM z +0.17) | 79.35 vs 79.36 (+0.01, +0.01%): beats, noise (DM z +0.25) | 90.94 vs 90.94 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 44.37 vs 44.35 (-0.02, -0.04%): does not beat, noise (DM z -0.99) | 54.18 vs 54.18 (-0.00, -0.01%): does not beat, noise (DM z -0.13) | 62.58 vs 62.58 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 65.27 vs 65.39 (+0.12, +0.18%): beats, noise (DM z +1.59) | 79.35 vs 79.57 (+0.22, +0.27%): beats, noise (DM z +1.72) | 90.94 vs 91.26 (+0.32, +0.35%): beats, noise (DM z +1.62) |
| mean_delta | delta/mae | 44.37 vs 44.41 (+0.04, +0.09%): beats, noise (DM z +0.63) | 54.18 vs 54.25 (+0.07, +0.13%): beats, noise (DM z +0.59) | 62.58 vs 62.73 (+0.15, +0.23%): beats, noise (DM z +0.87) |
| const_var | variance/crps | 34.05 vs 42.43 (+8.37, +19.73%): beats (DM z +33.75) | 41.64 vs 51.70 (+10.07, +19.47%): beats (DM z +27.51) | 48.11 vs 59.42 (+11.31, +19.03%): beats (DM z +24.21) |
| const_var | variance/nll | 5.5387 vs 5.9299 (+0.3912): beats (DM z +23.86) | 5.7400 vs 6.1252 (+0.3852): beats (DM z +19.91) | 5.8887 vs 6.2634 (+0.3746): beats (DM z +18.71) |
| const_var | variance/pit_ks | 0.1096 vs 0.2107 (+0.1011): beats (boot z +15.19) | 0.1089 vs 0.2125 (+0.1036): beats (boot z +13.32) | 0.1092 vs 0.2136 (+0.1045): beats (boot z +11.54) |
| const_var | variance/corr_var_err2_spearman | 0.4079 vs 0.0000 (+0.4079): beats (boot z +15.14) | 0.3842 vs 0.0000 (+0.3842): beats (boot z +13.74) | 0.3753 vs 0.0000 (+0.3753): beats (boot z +13.01) |
| rv_gauss | variance/crps | 34.05 vs 32.77 (-1.29, -3.93%): does not beat, significantly worse (DM z -9.50) | 41.64 vs 40.13 (-1.51, -3.76%): does not beat, significantly worse (DM z -7.89) | 48.11 vs 46.31 (-1.80, -3.89%): does not beat, significantly worse (DM z -7.05) |
| rv_gauss | variance/nll | 5.5387 vs 5.6198 (+0.0811): beats, noise (DM z +1.76) | 5.7400 vs 5.8500 (+0.1100): beats, noise (DM z +1.95) | 5.8887 vs 5.9969 (+0.1081): beats, noise (DM z +1.67) |
| rv_gauss | variance/pit_ks | 0.1096 vs 0.0351 (-0.0745): does not beat, significantly worse (boot z -8.15) | 0.1089 vs 0.0375 (-0.0714): does not beat, significantly worse (boot z -6.92) | 0.1092 vs 0.0421 (-0.0670): does not beat, significantly worse (boot z -5.52) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4079 vs 0.4024 (+0.0055): beats, noise (boot z +0.68) | 0.3842 vs 0.3861 (-0.0019): does not beat, noise (boot z -0.20) | 0.3753 vs 0.3788 (-0.0035): does not beat, noise (boot z -0.35) |
| har | variance/crps | 34.05 vs 32.54 (-1.52, -4.67%): does not beat, significantly worse (DM z -12.12) | 41.64 vs 39.83 (-1.80, -4.53%): does not beat, significantly worse (DM z -10.29) | 48.11 vs 45.96 (-2.15, -4.69%): does not beat, significantly worse (DM z -9.19) |
| har | variance/nll | 5.5387 vs 5.5377 (-0.0010): does not beat, noise (DM z -0.02) | 5.7400 vs 5.7325 (-0.0076): does not beat, noise (DM z -0.17) | 5.8887 vs 5.8683 (-0.0204): does not beat, noise (DM z -0.43) |
| har | variance/pit_ks | 0.1096 vs 0.0284 (-0.0812): does not beat, significantly worse (boot z -10.13) | 0.1089 vs 0.0275 (-0.0814): does not beat, significantly worse (boot z -10.23) | 0.1092 vs 0.0303 (-0.0789): does not beat, significantly worse (boot z -8.21) |
| har | variance/corr_var_err2_spearman | 0.4079 vs 0.4184 (-0.0105): does not beat, noise (boot z -1.34) | 0.3842 vs 0.3975 (-0.0133): does not beat, noise (boot z -1.47) | 0.3753 vs 0.3879 (-0.0126): does not beat, noise (boot z -1.16) |

## Backtest (costs included)

- n_trades: 386
- total_return: 0.0470
- sharpe_net: 10.5486
- sharpe_gross: 10.5486
- sortino: 14.6550
- max_drawdown: 0.0203
- hit_rate: 0.5596
- hit_rate_gross: 0.5596
- profit_factor: 1.2858
- avg_hold_bars: 13.4560
- exposure: 0.3497
- turnover: 792.1151
- fees_paid: 0.0000
- traded_notional: 7920962.1275
- breakeven_cost_bps: 1.1876
- gross_edge_per_trade_bps: 1.2000
- costs_paid: 0.0000
- gross_pnl: 470.3665
- net_pnl: 470.3665

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 24.1678, indicator 142.3011 (clip 20).
Clipped steps over the run: main 4.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 13.0049 / 14.7613 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3472.0000 / 3765.0000 / 3933.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.7551 / 2.4146 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3438.0000 / 3710.0000 / 3920.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.8954 / 2.5020 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3456.0000 / 3726.0000 / 3944.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 3.5244 / 4.9912 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4148.0000 / 4485.0000 / 4710.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.0901 / 30.6946 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3494.0000 / 3732.0000 / 3977.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 21.4785 / 142.3011 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3455.0000 / 3776.0000 / 3902.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 13.3162 / 42.1117 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3667.0000 / 3930.0000 / 4129.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.8655 / 18.8774 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3448.0000 / 3724.0000 / 3883.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 24.1678 / 93.9222 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3490.0000 / 3770.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.712 (corr skip/tower=0.174), h1=0.782 (corr skip/tower=0.202), h2=0.746 (corr skip/tower=0.142).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-01T19:03:00 .. 2026-08-12T02:33:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3865, long_above 0.5244, short_below 0.4706, median 0.4989. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.70% | +10.55 | +2.03% | 386 |
| buy and hold | +2.01% | +3.06 | +3.30% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.33% .. +3.38%) | -0.06% | -0.16 | | |

The random null enters at the strategy's rate (0.0400 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 97% on net Sharpe and 98% on gross return.
