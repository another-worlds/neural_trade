# Evaluation report - dev split - run `20261208T180602Z-e316be94-766956c2-probe__f-3__s0-547763`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.1670 | 0.1589 | 0.1008 |
| accuracy | 0.4905 | 0.4956 | 0.4898 |
| balanced accuracy | 0.5061 | 0.5148 | 0.5144 |
| precision (up) | 0.5416 | 0.5746 | 0.6017 |
| recall / sensitivity (up) | 0.1728 | 0.1729 | 0.1142 |
| specificity (down) | 0.8394 | 0.8568 | 0.9145 |
| F1 (up) | 0.2620 | 0.2658 | 0.1920 |
| MCC | 0.0163 | 0.0405 | 0.0476 |
| AUC | 0.4998 | 0.4991 | 0.5003 |
| AUC unmasked (every bar that moved, no deadband) | 0.5059 | 0.5044 | 0.4996 |
| Brier | 0.2546 | 0.2555 | 0.2546 |
| ECE (positive class) | 0.0548 | 0.0597 | 0.0602 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 697 / 590 / 3083 / 3336 | 793 / 587 / 3511 / 3793 | 571 / 378 / 4042 / 4427 |
| Gaussian readout: calls up | 0.6269 | 0.4104 | 0.4833 |
| Gaussian readout: MCC | -0.0448 | -0.0109 | 0.0010 |
| Gaussian readout: AUC | 0.4700 | 0.4862 | 0.4941 |
| Gaussian readout: Brier | 0.2503 | 0.2504 | 0.2502 |
| Gaussian readout: ECE | 0.0215 | 0.0297 | 0.0311 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.67 | 160.42 | 185.79 |
| RMSE ($), raw heads | 133.26 | 161.58 | 187.04 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.52 | 86.16 | 100.17 |
| MAE ($), raw heads | 71.54 | 87.46 | 102.01 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0008 | -0.0013 | -0.0006 |
| skill vs zero, raw heads | -0.0097 | -0.0159 | -0.0140 |
| EV, served | -0.0013 | -0.0008 | -0.0005 |
| EV, raw heads | -0.0124 | -0.0125 | -0.0134 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0543 | -0.0220 | -0.0098 |
| corr, Spearman, raw heads | -0.0446 | -0.0186 | -0.0094 |
| mean predicted ($), served | 0.51 | -0.45 | -0.10 |
| mean predicted ($), raw heads | 3.31 | -3.05 | -0.70 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.7303 | 0.4940 | 0.5450 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.1530 | 0.1484 | 0.1365 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.58 | 65.10 | 76.72 |
| CRPSS vs constant variance | 0.1437 | 0.1470 | 0.1331 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1610 | 0.1609 | 0.1598 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1570 | 0.1533 | 0.1501 |
| NLL | 5.8620 | 6.0505 | 6.2717 |
| PIT KS | 0.0971 | 0.0937 | 0.1186 |
| var / err^2 Spearman | 0.5880 | 0.5807 | 0.5938 |
| coverage of the 90% interval | 0.8957 | 0.9028 | 0.9003 |
| width of the 90% interval ($) | 330.98 | 416.14 | 484.85 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0044 | [-0.0511, 0.0375] | NOISE |
| h1 | -0.0229 | [-0.0738, 0.0237] | NOISE |
| h2 | -0.0062 | [-0.0664, 0.0543] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.153 / h1 0.148 / h2 0.136) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5559 | 0.5441 | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.6818 | 0.6434 | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.3182 | 0.2800 | 0.3343 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4604 | 0.5804 | 0.5087 | 0.2673 |
| expected if the two signs were independent | 0.3844 | 0.5036 | 0.4643 | 0.2102 |

- P(up) unanimity (all three horizons call the same side): 0.7843

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0163 vs 0.0415 (-0.0252): does not beat, noise (boot z -1.31) | 0.0405 vs 0.0396 (+0.0009): beats, noise (boot z +0.05) | 0.0476 vs 0.0503 (-0.0026): does not beat, noise (boot z -0.18) |
| logreg_lags | direction/auc | 0.4998 vs 0.5137 (-0.0139): does not beat, noise (boot z -1.46) | 0.4991 vs 0.5180 (-0.0189): does not beat, noise (boot z -1.26) | 0.5003 vs 0.5112 (-0.0110): does not beat, noise (boot z -0.81) |
| logreg_lags | direction/brier | 0.2546 vs 0.2521 (-0.0024): does not beat, significantly worse (DM z -3.33) | 0.2555 vs 0.2524 (-0.0031): does not beat, significantly worse (DM z -2.98) | 0.2546 vs 0.2532 (-0.0014): does not beat, noise (DM z -1.88) |
| logreg_lags | direction/ece_pos | 0.0548 vs 0.0499 (-0.0049): does not beat, noise (boot z -1.57) | 0.0597 vs 0.0571 (-0.0025): does not beat, noise (boot z -0.91) | 0.0602 vs 0.0621 (+0.0019): beats, noise (boot z +1.00) |
| logreg_lags | direction/acc | 0.4905 vs 0.4922 (-0.0017): does not beat, noise (DM z -0.24) | 0.4956 vs 0.4870 (+0.0086): beats, noise (DM z +1.22) | 0.4898 vs 0.4868 (+0.0030): beats, noise (DM z +0.66) |
| logreg_lags | direction/bal_acc | 0.5061 vs 0.5116 (-0.0055): does not beat, noise (boot z -0.83) | 0.5148 vs 0.5107 (+0.0042): beats, noise (boot z +0.62) | 0.5144 vs 0.5131 (+0.0013): beats, noise (boot z +0.29) |
| contrarian | direction/mcc | 0.0163 vs 0.0547 (-0.0384): does not beat, noise (boot z -1.56) | 0.0405 vs 0.0285 (+0.0120): beats, noise (boot z +0.46) | 0.0476 vs 0.0694 (-0.0218): does not beat, noise (boot z -0.72) |
| contrarian | direction/auc | 0.4998 vs 0.5238 (-0.0240): does not beat, noise (boot z -1.31) | 0.4991 vs 0.5226 (-0.0235): does not beat, noise (boot z -1.10) | 0.5003 vs 0.5171 (-0.0169): does not beat, noise (boot z -0.75) |
| contrarian | direction/brier | 0.2546 vs 0.2510 (-0.0036): does not beat, significantly worse (DM z -2.95) | 0.2555 vs 0.2514 (-0.0040): does not beat, significantly worse (DM z -2.88) | 0.2546 vs 0.2517 (-0.0029): does not beat, significantly worse (DM z -2.18) |
| contrarian | direction/ece_pos | 0.0548 vs 0.0445 (-0.0103): does not beat, significantly worse (boot z -2.65) | 0.0597 vs 0.0503 (-0.0094): does not beat, significantly worse (boot z -3.05) | 0.0602 vs 0.0543 (-0.0059): does not beat, significantly worse (boot z -2.18) |
| contrarian | direction/acc | 0.4905 vs 0.4874 (+0.0031): beats, noise (DM z +0.35) | 0.4956 vs 0.4781 (+0.0175): beats, noise (DM z +1.94) | 0.4898 vs 0.4804 (+0.0094): beats, noise (DM z +1.12) |
| contrarian | direction/bal_acc | 0.5061 vs 0.5094 (-0.0033): does not beat, noise (boot z -0.41) | 0.5148 vs 0.5047 (+0.0102): beats, noise (boot z +1.25) | 0.5144 vs 0.5098 (+0.0045): beats, noise (boot z +0.56) |
| class_prior | direction/mcc | 0.0163 vs 0.0000 (+0.0163): beats, noise (boot z +0.78) | 0.0405 vs 0.0000 (+0.0405): beats, noise (boot z +1.79) | 0.0476 vs 0.0000 (+0.0476): beats, noise (boot z +1.79) |
| class_prior | direction/auc | 0.4998 vs 0.5000 (-0.0002): does not beat, noise (boot z -0.01) | 0.4991 vs 0.5000 (-0.0009): does not beat, noise (boot z -0.05) | 0.5003 vs 0.5000 (+0.0003): beats, noise (boot z +0.01) |
| class_prior | direction/brier | 0.2546 vs 0.2513 (-0.0033): does not beat, significantly worse (DM z -2.50) | 0.2555 vs 0.2515 (-0.0040): does not beat, significantly worse (DM z -2.51) | 0.2546 vs 0.2518 (-0.0029): does not beat, noise (DM z -1.85) |
| class_prior | direction/ece_pos | 0.0548 vs 0.0427 (-0.0121): does not beat, significantly worse (boot z -2.91) | 0.0597 vs 0.0482 (-0.0115): does not beat, significantly worse (boot z -3.24) | 0.0602 vs 0.0523 (-0.0079): does not beat, significantly worse (boot z -2.55) |
| class_prior | direction/acc | 0.4905 vs 0.4766 (+0.0139): beats, noise (DM z +1.54) | 0.4956 vs 0.4719 (+0.0237): beats (DM z +2.53) | 0.4898 vs 0.4693 (+0.0205): beats (DM z +2.38) |
| class_prior | direction/bal_acc | 0.5061 vs 0.5000 (+0.0061): beats, noise (boot z +0.77) | 0.5148 vs 0.5000 (+0.0148): beats, noise (boot z +1.77) | 0.5144 vs 0.5000 (+0.0144): beats, noise (boot z +1.75) |
| zero_delta | delta/rmse | 132.67 vs 132.62 (-0.05, -0.04%): does not beat, noise (DM z -0.94) | 160.42 vs 160.32 (-0.10, -0.06%): does not beat, noise (DM z -1.16) | 185.79 vs 185.74 (-0.05, -0.03%): does not beat, noise (DM z -0.50) |
| zero_delta | delta/mae | 70.52 vs 70.44 (-0.08, -0.12%): does not beat, significantly worse (DM z -2.79) | 86.16 vs 86.07 (-0.09, -0.11%): does not beat, noise (DM z -1.77) | 100.17 vs 100.08 (-0.09, -0.09%): does not beat, noise (DM z -1.23) |
| mean_delta | delta/rmse | 132.67 vs 132.88 (+0.21, +0.16%): beats (DM z +2.17) | 160.42 vs 160.80 (+0.39, +0.24%): beats (DM z +3.04) | 185.79 vs 186.49 (+0.69, +0.37%): beats (DM z +3.21) |
| mean_delta | delta/mae | 70.52 vs 70.68 (+0.16, +0.23%): beats (DM z +2.03) | 86.16 vs 86.42 (+0.26, +0.30%): beats (DM z +2.19) | 100.17 vs 100.60 (+0.43, +0.43%): beats (DM z +2.23) |
| const_var | variance/crps | 53.58 vs 62.57 (+8.99, +14.37%): beats (DM z +30.19) | 65.10 vs 76.32 (+11.22, +14.70%): beats (DM z +24.92) | 76.72 vs 88.50 (+11.78, +13.31%): beats (DM z +22.55) |
| const_var | variance/nll | 5.8620 vs 6.3116 (+0.4495): beats (DM z +16.29) | 6.0505 vs 6.5037 (+0.4532): beats (DM z +16.17) | 6.2717 vs 6.6512 (+0.3795): beats (DM z +15.06) |
| const_var | variance/pit_ks | 0.0971 vs 0.1940 (+0.0969): beats (boot z +15.70) | 0.0937 vs 0.1981 (+0.1044): beats (boot z +15.41) | 0.1186 vs 0.2031 (+0.0845): beats (boot z +15.69) |
| const_var | variance/corr_var_err2_spearman | 0.5880 vs 0.0000 (+0.5880): beats (boot z +24.56) | 0.5807 vs 0.0000 (+0.5807): beats (boot z +23.76) | 0.5938 vs 0.0000 (+0.5938): beats (boot z +24.91) |
| rv_gauss | variance/crps | 53.58 vs 52.75 (-0.83, -1.57%): does not beat, significantly worse (DM z -3.39) | 65.10 vs 64.62 (-0.48, -0.74%): does not beat, noise (DM z -1.23) | 76.72 vs 75.21 (-1.50, -2.00%): does not beat, significantly worse (DM z -2.62) |
| rv_gauss | variance/nll | 5.8620 vs 562.1159 (+556.2539): beats, noise (DM z +1.02) | 6.0505 vs 1417.4171 (+1411.3666): beats, noise (DM z +1.02) | 6.2717 vs 563.1772 (+556.9055): beats, noise (DM z +1.02) |
| rv_gauss | variance/pit_ks | 0.0971 vs 0.0341 (-0.0630): does not beat, significantly worse (boot z -8.19) | 0.0937 vs 0.0351 (-0.0586): does not beat, significantly worse (boot z -6.80) | 0.1186 vs 0.0392 (-0.0794): does not beat, significantly worse (boot z -7.64) |
| rv_gauss | variance/corr_var_err2_spearman | 0.5880 vs 0.5974 (-0.0094): does not beat, significantly worse (boot z -1.98) | 0.5807 vs 0.5836 (-0.0029): does not beat, noise (boot z -0.59) | 0.5938 vs 0.5916 (+0.0022): beats, noise (boot z +0.43) |
| har | variance/crps | 53.58 vs 52.50 (-1.08, -2.06%): does not beat, significantly worse (DM z -5.18) | 65.10 vs 64.04 (-1.07, -1.66%): does not beat, significantly worse (DM z -4.12) | 76.72 vs 74.36 (-2.36, -3.17%): does not beat, significantly worse (DM z -6.49) |
| har | variance/nll | 5.8620 vs 6.7119 (+0.8498): beats, noise (DM z +1.21) | 6.0505 vs 6.8866 (+0.8361): beats, noise (DM z +1.12) | 6.2717 vs 6.5496 (+0.2779): beats, noise (DM z +0.98) |
| har | variance/pit_ks | 0.0971 vs 0.0336 (-0.0635): does not beat, significantly worse (boot z -8.54) | 0.0937 vs 0.0334 (-0.0603): does not beat, significantly worse (boot z -7.41) | 0.1186 vs 0.0365 (-0.0821): does not beat, significantly worse (boot z -8.55) |
| har | variance/corr_var_err2_spearman | 0.5880 vs 0.6033 (-0.0153): does not beat, significantly worse (boot z -3.52) | 0.5807 vs 0.5876 (-0.0069): does not beat, noise (boot z -1.51) | 0.5938 vs 0.5966 (-0.0028): does not beat, noise (boot z -0.63) |

## Backtest (costs included)

- n_trades: 677
- total_return: -0.0739
- sharpe_net: -7.5401
- sharpe_gross: -7.5401
- sortino: -10.2330
- max_drawdown: 0.1343
- hit_rate: 0.5835
- hit_rate_gross: 0.5835
- profit_factor: 0.8519
- avg_hold_bars: 10.2171
- exposure: 0.4658
- turnover: 1305.5918
- fees_paid: 0.0000
- traded_notional: 13057539.1514
- breakeven_cost_bps: -1.1322
- gross_edge_per_trade_bps: -1.1098
- costs_paid: 0.0000
- gross_pnl: -739.2102
- net_pnl: -739.2102

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 32.4160, indicator 90.5620 (clip 20).
Clipped steps over the run: main 10.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.0384 / 15.7016 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3754.0000 / 3966.0000 / 4150.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5142 / 8.6872 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3704.0000 / 3953.0000 / 4090.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.1786 / 7.5695 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3730.0000 / 3961.0000 / 4105.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.0446 / 20.9418 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4493.0000 / 4780.0000 / 4958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.5543 / 12.1349 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3671.0000 / 3942.0000 / 4112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 32.4160 / 90.5620 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3718.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.9155 / 26.2104 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3847.0000 / 4129.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 30.8071 / 37.0251 | 7.0000 / 2.0000 | 16.3% / 4.7% | 0.0000 | 3651.0000 / 3964.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.938 (corr skip/tower=0.385), h1=0.859 (corr skip/tower=0.311), h2=0.919 (corr skip/tower=0.216).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2758, long_above 0.5037, short_below 0.4580, median 0.4866. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -7.39% | -7.54 | +13.43% | 677 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.69% .. +7.64%) | +0.48% | +0.51 | | |

The random null enters at the strategy's rate (0.0853 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 6% of its seeds on net return, 7% on net Sharpe and 6% on gross return.
