# Evaluation report - dev split - run `20261209T020906Z-433c60eb-2118cb63-pe10__f-3__s0-2d1d71`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.1693 | 0.1564 | 0.0948 |
| accuracy | 0.4905 | 0.4933 | 0.4911 |
| balanced accuracy | 0.5060 | 0.5127 | 0.5160 |
| precision (up) | 0.5410 | 0.5685 | 0.6148 |
| recall / sensitivity (up) | 0.1751 | 0.1683 | 0.1098 |
| specificity (down) | 0.8369 | 0.8570 | 0.9222 |
| F1 (up) | 0.2645 | 0.2598 | 0.1864 |
| MCC | 0.0159 | 0.0348 | 0.0545 |
| AUC | 0.5000 | 0.5003 | 0.5016 |
| AUC unmasked (every bar that moved, no deadband) | 0.5062 | 0.5057 | 0.5004 |
| Brier | 0.2545 | 0.2555 | 0.2546 |
| ECE (positive class) | 0.0548 | 0.0596 | 0.0602 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 706 / 599 / 3074 / 3327 | 772 / 586 / 3512 / 3814 | 549 / 344 / 4076 / 4449 |
| Gaussian readout: calls up | 0.5724 | 0.4549 | 0.4120 |
| Gaussian readout: MCC | -0.0349 | -0.0111 | 0.0082 |
| Gaussian readout: AUC | 0.4765 | 0.4788 | 0.5006 |
| Gaussian readout: Brier | 0.2504 | 0.2505 | 0.2502 |
| Gaussian readout: ECE | 0.0222 | 0.0291 | 0.0320 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.75 | 160.47 | 185.82 |
| RMSE ($), raw heads | 133.46 | 161.91 | 187.40 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.55 | 86.19 | 100.14 |
| MAE ($), raw heads | 71.49 | 87.64 | 101.94 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0019 | -0.0019 | -0.0009 |
| skill vs zero, raw heads | -0.0128 | -0.0200 | -0.0180 |
| EV, served | -0.0024 | -0.0015 | -0.0005 |
| EV, raw heads | -0.0148 | -0.0174 | -0.0146 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0712 | -0.0451 | -0.0154 |
| corr, Spearman, raw heads | -0.0375 | -0.0291 | -0.0093 |
| mean predicted ($), served | 0.50 | -0.38 | -0.35 |
| mean predicted ($), raw heads | 2.26 | -2.46 | -3.12 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.6781 | 0.5444 | 0.4654 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.2212 | 0.1526 | 0.1121 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.57 | 65.17 | 76.68 |
| CRPSS vs constant variance | 0.1438 | 0.1461 | 0.1335 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1610 | 0.1609 | 0.1598 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1570 | 0.1533 | 0.1501 |
| NLL | 5.8628 | 6.0524 | 6.2720 |
| PIT KS | 0.0948 | 0.0949 | 0.1183 |
| var / err^2 Spearman | 0.5871 | 0.5797 | 0.5947 |
| coverage of the 90% interval | 0.8954 | 0.9030 | 0.8997 |
| width of the 90% interval ($) | 330.63 | 416.46 | 485.05 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0032 | [-0.0495, 0.0388] | NOISE |
| h1 | -0.0117 | [-0.0619, 0.0376] | NOISE |
| h2 | -0.0096 | [-0.0712, 0.0513] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.221 / h1 0.153 / h2 0.112) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6237 | 0.4825 | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.6614 | 0.5120 | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.3534 | 0.1733 | 0.3343 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5023 | 0.5395 | 0.5825 | 0.3009 |
| expected if the two signs were independent | 0.4110 | 0.4729 | 0.5278 | 0.2372 |

- P(up) unanimity (all three horizons call the same side): 0.7827

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0159 vs 0.0415 (-0.0255): does not beat, noise (boot z -1.33) | 0.0348 vs 0.0396 (-0.0048): does not beat, noise (boot z -0.22) | 0.0545 vs 0.0503 (+0.0043): beats, noise (boot z +0.29) |
| logreg_lags | direction/auc | 0.5000 vs 0.5137 (-0.0136): does not beat, noise (boot z -1.43) | 0.5003 vs 0.5180 (-0.0176): does not beat, noise (boot z -1.17) | 0.5016 vs 0.5112 (-0.0097): does not beat, noise (boot z -0.70) |
| logreg_lags | direction/brier | 0.2545 vs 0.2521 (-0.0024): does not beat, significantly worse (DM z -3.27) | 0.2555 vs 0.2524 (-0.0031): does not beat, significantly worse (DM z -2.96) | 0.2546 vs 0.2532 (-0.0014): does not beat, noise (DM z -1.81) |
| logreg_lags | direction/ece_pos | 0.0548 vs 0.0499 (-0.0049): does not beat, noise (boot z -1.57) | 0.0596 vs 0.0571 (-0.0025): does not beat, noise (boot z -0.88) | 0.0602 vs 0.0621 (+0.0018): beats, noise (boot z +1.00) |
| logreg_lags | direction/acc | 0.4905 vs 0.4922 (-0.0017): does not beat, noise (DM z -0.23) | 0.4933 vs 0.4870 (+0.0063): beats, noise (DM z +0.88) | 0.4911 vs 0.4868 (+0.0042): beats, noise (DM z +0.98) |
| logreg_lags | direction/bal_acc | 0.5060 vs 0.5116 (-0.0056): does not beat, noise (boot z -0.85) | 0.5127 vs 0.5107 (+0.0020): beats, noise (boot z +0.28) | 0.5160 vs 0.5131 (+0.0029): beats, noise (boot z +0.69) |
| contrarian | direction/mcc | 0.0159 vs 0.0547 (-0.0388): does not beat, noise (boot z -1.59) | 0.0348 vs 0.0285 (+0.0063): beats, noise (boot z +0.23) | 0.0545 vs 0.0694 (-0.0149): does not beat, noise (boot z -0.50) |
| contrarian | direction/auc | 0.5000 vs 0.5238 (-0.0237): does not beat, noise (boot z -1.30) | 0.5003 vs 0.5226 (-0.0223): does not beat, noise (boot z -1.04) | 0.5016 vs 0.5171 (-0.0156): does not beat, noise (boot z -0.69) |
| contrarian | direction/brier | 0.2545 vs 0.2510 (-0.0035): does not beat, significantly worse (DM z -2.92) | 0.2555 vs 0.2514 (-0.0040): does not beat, significantly worse (DM z -2.89) | 0.2546 vs 0.2517 (-0.0029): does not beat, significantly worse (DM z -2.16) |
| contrarian | direction/ece_pos | 0.0548 vs 0.0445 (-0.0102): does not beat, significantly worse (boot z -2.68) | 0.0596 vs 0.0503 (-0.0094): does not beat, significantly worse (boot z -2.97) | 0.0602 vs 0.0543 (-0.0060): does not beat, significantly worse (boot z -2.44) |
| contrarian | direction/acc | 0.4905 vs 0.4874 (+0.0031): beats, noise (DM z +0.34) | 0.4933 vs 0.4781 (+0.0152): beats, noise (DM z +1.68) | 0.4911 vs 0.4804 (+0.0107): beats, noise (DM z +1.34) |
| contrarian | direction/bal_acc | 0.5060 vs 0.5094 (-0.0034): does not beat, noise (boot z -0.43) | 0.5127 vs 0.5047 (+0.0080): beats, noise (boot z +0.95) | 0.5160 vs 0.5098 (+0.0062): beats, noise (boot z +0.81) |
| class_prior | direction/mcc | 0.0159 vs 0.0000 (+0.0159): beats, noise (boot z +0.77) | 0.0348 vs 0.0000 (+0.0348): beats, noise (boot z +1.53) | 0.0545 vs 0.0000 (+0.0545): beats (boot z +2.12) |
| class_prior | direction/auc | 0.5000 vs 0.5000 (+0.0000): beats, noise (boot z +0.00) | 0.5003 vs 0.5000 (+0.0003): beats, noise (boot z +0.02) | 0.5016 vs 0.5000 (+0.0016): beats, noise (boot z +0.07) |
| class_prior | direction/brier | 0.2545 vs 0.2513 (-0.0032): does not beat, significantly worse (DM z -2.46) | 0.2555 vs 0.2515 (-0.0040): does not beat, significantly worse (DM z -2.52) | 0.2546 vs 0.2518 (-0.0028): does not beat, noise (DM z -1.83) |
| class_prior | direction/ece_pos | 0.0548 vs 0.0427 (-0.0121): does not beat, significantly worse (boot z -2.94) | 0.0596 vs 0.0482 (-0.0114): does not beat, significantly worse (boot z -3.20) | 0.0602 vs 0.0523 (-0.0080): does not beat, significantly worse (boot z -2.71) |
| class_prior | direction/acc | 0.4905 vs 0.4766 (+0.0139): beats, noise (DM z +1.52) | 0.4933 vs 0.4719 (+0.0214): beats (DM z +2.31) | 0.4911 vs 0.4693 (+0.0218): beats (DM z +2.68) |
| class_prior | direction/bal_acc | 0.5060 vs 0.5000 (+0.0060): beats, noise (boot z +0.76) | 0.5127 vs 0.5000 (+0.0127): beats, noise (boot z +1.51) | 0.5160 vs 0.5000 (+0.0160): beats (boot z +2.07) |
| zero_delta | delta/rmse | 132.75 vs 132.62 (-0.13, -0.10%): does not beat, significantly worse (DM z -2.15) | 160.47 vs 160.32 (-0.15, -0.09%): does not beat, noise (DM z -1.65) | 185.82 vs 185.74 (-0.08, -0.04%): does not beat, noise (DM z -0.85) |
| zero_delta | delta/mae | 70.55 vs 70.44 (-0.11, -0.16%): does not beat, significantly worse (DM z -2.86) | 86.19 vs 86.07 (-0.12, -0.13%): does not beat, significantly worse (DM z -2.19) | 100.14 vs 100.08 (-0.07, -0.07%): does not beat, noise (DM z -1.12) |
| mean_delta | delta/rmse | 132.75 vs 132.88 (+0.13, +0.10%): beats, noise (DM z +1.59) | 160.47 vs 160.80 (+0.34, +0.21%): beats (DM z +3.01) | 185.82 vs 186.49 (+0.67, +0.36%): beats (DM z +3.34) |
| mean_delta | delta/mae | 70.55 vs 70.68 (+0.13, +0.18%): beats, noise (DM z +1.55) | 86.19 vs 86.42 (+0.23, +0.27%): beats, noise (DM z +1.93) | 100.14 vs 100.60 (+0.45, +0.45%): beats (DM z +2.46) |
| const_var | variance/crps | 53.57 vs 62.57 (+9.00, +14.38%): beats (DM z +30.34) | 65.17 vs 76.32 (+11.15, +14.61%): beats (DM z +25.03) | 76.68 vs 88.50 (+11.81, +13.35%): beats (DM z +22.79) |
| const_var | variance/nll | 5.8628 vs 6.3116 (+0.4487): beats (DM z +16.05) | 6.0524 vs 6.5037 (+0.4513): beats (DM z +15.56) | 6.2720 vs 6.6512 (+0.3792): beats (DM z +14.52) |
| const_var | variance/pit_ks | 0.0948 vs 0.1940 (+0.0992): beats (boot z +15.52) | 0.0949 vs 0.1981 (+0.1033): beats (boot z +15.56) | 0.1183 vs 0.2031 (+0.0847): beats (boot z +16.29) |
| const_var | variance/corr_var_err2_spearman | 0.5871 vs 0.0000 (+0.5871): beats (boot z +24.62) | 0.5797 vs 0.0000 (+0.5797): beats (boot z +23.55) | 0.5947 vs 0.0000 (+0.5947): beats (boot z +24.98) |
| rv_gauss | variance/crps | 53.57 vs 52.75 (-0.83, -1.57%): does not beat, significantly worse (DM z -3.36) | 65.17 vs 64.62 (-0.55, -0.85%): does not beat, noise (DM z -1.40) | 76.68 vs 75.21 (-1.47, -1.96%): does not beat, significantly worse (DM z -2.54) |
| rv_gauss | variance/nll | 5.8628 vs 562.1159 (+556.2531): beats, noise (DM z +1.02) | 6.0524 vs 1417.4171 (+1411.3647): beats, noise (DM z +1.02) | 6.2720 vs 563.1772 (+556.9052): beats, noise (DM z +1.02) |
| rv_gauss | variance/pit_ks | 0.0948 vs 0.0341 (-0.0607): does not beat, significantly worse (boot z -7.82) | 0.0949 vs 0.0351 (-0.0598): does not beat, significantly worse (boot z -6.98) | 0.1183 vs 0.0392 (-0.0791): does not beat, significantly worse (boot z -7.54) |
| rv_gauss | variance/corr_var_err2_spearman | 0.5871 vs 0.5974 (-0.0103): does not beat, significantly worse (boot z -2.17) | 0.5797 vs 0.5836 (-0.0039): does not beat, noise (boot z -0.75) | 0.5947 vs 0.5916 (+0.0032): beats, noise (boot z +0.63) |
| har | variance/crps | 53.57 vs 52.50 (-1.08, -2.05%): does not beat, significantly worse (DM z -5.08) | 65.17 vs 64.04 (-1.13, -1.77%): does not beat, significantly worse (DM z -4.33) | 76.68 vs 74.36 (-2.32, -3.12%): does not beat, significantly worse (DM z -6.31) |
| har | variance/nll | 5.8628 vs 6.7119 (+0.8490): beats, noise (DM z +1.21) | 6.0524 vs 6.8866 (+0.8342): beats, noise (DM z +1.11) | 6.2720 vs 6.5496 (+0.2776): beats, noise (DM z +0.98) |
| har | variance/pit_ks | 0.0948 vs 0.0336 (-0.0612): does not beat, significantly worse (boot z -8.17) | 0.0949 vs 0.0334 (-0.0614): does not beat, significantly worse (boot z -7.59) | 0.1183 vs 0.0365 (-0.0819): does not beat, significantly worse (boot z -8.42) |
| har | variance/corr_var_err2_spearman | 0.5871 vs 0.6033 (-0.0162): does not beat, significantly worse (boot z -3.62) | 0.5797 vs 0.5876 (-0.0079): does not beat, noise (boot z -1.61) | 0.5947 vs 0.5966 (-0.0019): does not beat, noise (boot z -0.41) |

## Backtest (costs included)

- n_trades: 670
- total_return: -0.0784
- sharpe_net: -7.9963
- sharpe_gross: -7.9963
- sortino: -10.8032
- max_drawdown: 0.1348
- hit_rate: 0.5881
- hit_rate_gross: 0.5881
- profit_factor: 0.8438
- avg_hold_bars: 10.1299
- exposure: 0.4571
- turnover: 1291.6830
- fees_paid: 0.0000
- traded_notional: 12918262.9522
- breakeven_cost_bps: -1.2145
- gross_edge_per_trade_bps: -1.1943
- costs_paid: 0.0000
- gross_pnl: -784.4413
- net_pnl: -784.4413

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 45.2179, indicator 67.0130 (clip 20).
Clipped steps over the run: main 7.0000, indicator 5.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.0384 / 6.1996 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3754.0000 / 3966.0000 / 4150.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3862 / 1.7244 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3704.0000 / 3953.0000 / 4090.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.1653 / 2.4343 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3730.0000 / 3961.0000 / 4105.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.4930 / 38.1719 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4493.0000 / 4780.0000 / 4958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 23.8040 / 20.6221 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3671.0000 / 3942.0000 / 4112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 21.2602 / 27.4644 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3718.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 21.7162 / 59.6309 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3847.0000 / 4129.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 45.2179 / 67.0130 | 3.0000 / 1.0000 | 7.0% / 2.3% | 0.0000 | 3651.0000 / 3964.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.935 (corr skip/tower=0.394), h1=0.861 (corr skip/tower=0.301), h2=0.923 (corr skip/tower=0.209).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2785, long_above 0.5037, short_below 0.4582, median 0.4869. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -7.84% | -8.00 | +13.48% | 670 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.30% .. +8.69%) | +0.37% | +0.36 | | |

The random null enters at the strategy's rate (0.0831 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 5% of its seeds on net return, 6% on net Sharpe and 5% on gross return.
