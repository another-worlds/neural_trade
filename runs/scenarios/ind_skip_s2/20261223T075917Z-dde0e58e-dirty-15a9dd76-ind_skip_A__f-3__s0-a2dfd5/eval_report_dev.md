# Evaluation report - dev split - run `20261223T075917Z-dde0e58e-dirty-15a9dd76-ind_skip_A__f-3__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.3216 | 0.3447 | 0.3304 |
| accuracy | 0.4909 | 0.4974 | 0.4908 |
| balanced accuracy | 0.4993 | 0.5061 | 0.5012 |
| precision (up) | 0.5222 | 0.5369 | 0.5325 |
| recall / sensitivity (up) | 0.3209 | 0.3504 | 0.3315 |
| specificity (down) | 0.6776 | 0.6618 | 0.6708 |
| F1 (up) | 0.3975 | 0.4241 | 0.4086 |
| MCC | -0.0016 | 0.0128 | 0.0025 |
| AUC | 0.5014 | 0.5022 | 0.4988 |
| AUC unmasked (every bar that moved, no deadband) | 0.5050 | 0.5042 | 0.5044 |
| Brier | 0.2503 | 0.2505 | 0.2511 |
| ECE (positive class) | 0.0261 | 0.0326 | 0.0385 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 1294 / 1184 / 2489 / 2739 | 1607 / 1386 / 2712 / 2979 | 1657 / 1455 / 2965 / 3341 |
| Gaussian readout: calls up | 0.6135 | 0.5099 | 0.5555 |
| Gaussian readout: MCC | -0.0461 | -0.0099 | -0.0015 |
| Gaussian readout: AUC | 0.4731 | 0.4812 | 0.4943 |
| Gaussian readout: Brier | 0.2503 | 0.2502 | 0.2501 |
| Gaussian readout: ECE | 0.0243 | 0.0281 | 0.0298 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.72 | 160.39 | 185.76 |
| RMSE ($), raw heads | 133.42 | 161.66 | 187.08 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.54 | 86.13 | 100.12 |
| MAE ($), raw heads | 71.51 | 87.59 | 102.44 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0015 | -0.0009 | -0.0003 |
| skill vs zero, raw heads | -0.0121 | -0.0168 | -0.0145 |
| EV, served | -0.0020 | -0.0008 | -0.0005 |
| EV, raw heads | -0.0146 | -0.0158 | -0.0174 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0767 | -0.0342 | -0.0235 |
| corr, Spearman, raw heads | -0.0407 | -0.0286 | -0.0084 |
| mean predicted ($), served | 0.55 | -0.12 | 0.25 |
| mean predicted ($), raw heads | 2.95 | -1.12 | 3.00 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.7312 | 0.6084 | 0.6352 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.1857 | 0.1034 | 0.0829 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.47 | 65.12 | 76.64 |
| CRPSS vs constant variance | 0.1453 | 0.1468 | 0.1340 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1610 | 0.1609 | 0.1598 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1570 | 0.1533 | 0.1501 |
| NLL | 5.8564 | 6.0511 | 6.2701 |
| PIT KS | 0.0926 | 0.0931 | 0.1170 |
| var / err^2 Spearman | 0.5877 | 0.5824 | 0.5961 |
| coverage of the 90% interval | 0.8952 | 0.9032 | 0.9013 |
| width of the 90% interval ($) | 330.61 | 416.17 | 484.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0142 | [-0.0279, 0.0482] | NOISE |
| h1 | -0.0236 | [-0.0635, 0.0123] | NOISE |
| h2 | -0.0058 | [-0.0463, 0.0330] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.186 / h1 0.103 / h2 0.083) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6269 | 0.3837 | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.6833 | 0.5746 | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.3659 | 0.1400 | 0.3343 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5097 | 0.5693 | 0.5169 | 0.3528 |
| expected if the two signs were independent | 0.4325 | 0.4717 | 0.4578 | 0.2775 |

- P(up) unanimity (all three horizons call the same side): 0.8657

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0016 vs 0.0415 (-0.0431): does not beat, noise (boot z -1.40) | 0.0128 vs 0.0396 (-0.0268): does not beat, noise (boot z -0.74) | 0.0025 vs 0.0503 (-0.0478): does not beat, noise (boot z -1.31) |
| logreg_lags | direction/auc | 0.5014 vs 0.5137 (-0.0122): does not beat, noise (boot z -0.72) | 0.5022 vs 0.5180 (-0.0158): does not beat, noise (boot z -0.81) | 0.4988 vs 0.5112 (-0.0124): does not beat, noise (boot z -0.66) |
| logreg_lags | direction/brier | 0.2503 vs 0.2521 (+0.0019): beats (DM z +1.96) | 0.2505 vs 0.2524 (+0.0019): beats, noise (DM z +1.70) | 0.2511 vs 0.2532 (+0.0021): beats, noise (DM z +1.59) |
| logreg_lags | direction/ece_pos | 0.0261 vs 0.0499 (+0.0238): beats (boot z +3.37) | 0.0326 vs 0.0571 (+0.0246): beats (boot z +3.68) | 0.0385 vs 0.0621 (+0.0236): beats (boot z +3.26) |
| logreg_lags | direction/acc | 0.4909 vs 0.4922 (-0.0013): does not beat, noise (DM z -0.09) | 0.4974 vs 0.4870 (+0.0104): beats, noise (DM z +0.63) | 0.4908 vs 0.4868 (+0.0039): beats, noise (DM z +0.24) |
| logreg_lags | direction/bal_acc | 0.4993 vs 0.5116 (-0.0124): does not beat, noise (boot z -0.96) | 0.5061 vs 0.5107 (-0.0046): does not beat, noise (boot z -0.31) | 0.5012 vs 0.5131 (-0.0119): does not beat, noise (boot z -0.84) |
| contrarian | direction/mcc | -0.0016 vs 0.0547 (-0.0563): does not beat, noise (boot z -1.85) | 0.0128 vs 0.0285 (-0.0157): does not beat, noise (boot z -0.48) | 0.0025 vs 0.0694 (-0.0669): does not beat, significantly worse (boot z -2.07) |
| contrarian | direction/auc | 0.5014 vs 0.5238 (-0.0223): does not beat, noise (boot z -1.30) | 0.5022 vs 0.5226 (-0.0204): does not beat, noise (boot z -1.11) | 0.4988 vs 0.5171 (-0.0183): does not beat, noise (boot z -1.00) |
| contrarian | direction/brier | 0.2503 vs 0.2510 (+0.0007): beats, noise (DM z +1.15) | 0.2505 vs 0.2514 (+0.0009): beats, noise (DM z +1.19) | 0.2511 vs 0.2517 (+0.0006): beats, noise (DM z +0.67) |
| contrarian | direction/ece_pos | 0.0261 vs 0.0445 (+0.0185): beats (boot z +2.82) | 0.0326 vs 0.0503 (+0.0177): beats (boot z +2.91) | 0.0385 vs 0.0543 (+0.0158): beats (boot z +2.41) |
| contrarian | direction/acc | 0.4909 vs 0.4874 (+0.0035): beats, noise (DM z +0.24) | 0.4974 vs 0.4781 (+0.0192): beats, noise (DM z +1.15) | 0.4908 vs 0.4804 (+0.0104): beats, noise (DM z +0.61) |
| contrarian | direction/bal_acc | 0.4993 vs 0.5094 (-0.0101): does not beat, noise (boot z -0.81) | 0.5061 vs 0.5047 (+0.0014): beats, noise (boot z +0.11) | 0.5012 vs 0.5098 (-0.0087): does not beat, noise (boot z -0.67) |
| class_prior | direction/mcc | -0.0016 vs 0.0000 (-0.0016): does not beat, noise (boot z -0.06) | 0.0128 vs 0.0000 (+0.0128): beats, noise (boot z +0.47) | 0.0025 vs 0.0000 (+0.0025): beats, noise (boot z +0.09) |
| class_prior | direction/auc | 0.5014 vs 0.5000 (+0.0014): beats, noise (boot z +0.09) | 0.5022 vs 0.5000 (+0.0022): beats, noise (boot z +0.13) | 0.4988 vs 0.5000 (-0.0012): does not beat, noise (boot z -0.07) |
| class_prior | direction/brier | 0.2503 vs 0.2513 (+0.0010): beats, noise (DM z +1.92) | 0.2505 vs 0.2515 (+0.0010): beats, noise (DM z +1.51) | 0.2511 vs 0.2518 (+0.0007): beats, noise (DM z +0.80) |
| class_prior | direction/ece_pos | 0.0261 vs 0.0427 (+0.0166): beats (boot z +2.50) | 0.0326 vs 0.0482 (+0.0157): beats (boot z +2.59) | 0.0385 vs 0.0523 (+0.0138): beats (boot z +2.01) |
| class_prior | direction/acc | 0.4909 vs 0.4766 (+0.0143): beats, noise (DM z +0.99) | 0.4974 vs 0.4719 (+0.0254): beats, noise (DM z +1.52) | 0.4908 vs 0.4693 (+0.0214): beats, noise (DM z +1.25) |
| class_prior | direction/bal_acc | 0.4993 vs 0.5000 (-0.0007): does not beat, noise (boot z -0.06) | 0.5061 vs 0.5000 (+0.0061): beats, noise (boot z +0.46) | 0.5012 vs 0.5000 (+0.0012): beats, noise (boot z +0.09) |
| zero_delta | delta/rmse | 132.72 vs 132.62 (-0.10, -0.08%): does not beat, noise (DM z -1.86) | 160.39 vs 160.32 (-0.07, -0.04%): does not beat, noise (DM z -1.15) | 185.76 vs 185.74 (-0.02, -0.01%): does not beat, noise (DM z -0.36) |
| zero_delta | delta/mae | 70.54 vs 70.44 (-0.10, -0.14%): does not beat, significantly worse (DM z -3.00) | 86.13 vs 86.07 (-0.06, -0.07%): does not beat, noise (DM z -1.71) | 100.12 vs 100.08 (-0.05, -0.05%): does not beat, noise (DM z -0.99) |
| mean_delta | delta/rmse | 132.72 vs 132.88 (+0.16, +0.12%): beats (DM z +1.96) | 160.39 vs 160.80 (+0.42, +0.26%): beats (DM z +3.47) | 185.76 vs 186.49 (+0.72, +0.39%): beats (DM z +3.42) |
| mean_delta | delta/mae | 70.54 vs 70.68 (+0.14, +0.20%): beats, noise (DM z +1.75) | 86.13 vs 86.42 (+0.29, +0.33%): beats (DM z +2.36) | 100.12 vs 100.60 (+0.47, +0.47%): beats (DM z +2.40) |
| const_var | variance/crps | 53.47 vs 62.57 (+9.09, +14.53%): beats (DM z +30.16) | 65.12 vs 76.32 (+11.20, +14.68%): beats (DM z +25.07) | 76.64 vs 88.50 (+11.86, +13.40%): beats (DM z +22.76) |
| const_var | variance/nll | 5.8564 vs 6.3116 (+0.4551): beats (DM z +16.73) | 6.0511 vs 6.5037 (+0.4526): beats (DM z +15.98) | 6.2701 vs 6.6512 (+0.3811): beats (DM z +15.22) |
| const_var | variance/pit_ks | 0.0926 vs 0.1940 (+0.1014): beats (boot z +15.54) | 0.0931 vs 0.1981 (+0.1050): beats (boot z +15.66) | 0.1170 vs 0.2031 (+0.0861): beats (boot z +15.87) |
| const_var | variance/corr_var_err2_spearman | 0.5877 vs 0.0000 (+0.5877): beats (boot z +24.64) | 0.5824 vs 0.0000 (+0.5824): beats (boot z +24.01) | 0.5961 vs 0.0000 (+0.5961): beats (boot z +25.21) |
| rv_gauss | variance/crps | 53.47 vs 52.75 (-0.73, -1.38%): does not beat, significantly worse (DM z -2.99) | 65.12 vs 64.62 (-0.49, -0.77%): does not beat, noise (DM z -1.26) | 76.64 vs 75.21 (-1.43, -1.90%): does not beat, significantly worse (DM z -2.50) |
| rv_gauss | variance/nll | 5.8564 vs 562.1159 (+556.2595): beats, noise (DM z +1.02) | 6.0511 vs 1417.4171 (+1411.3660): beats, noise (DM z +1.02) | 6.2701 vs 563.1772 (+556.9071): beats, noise (DM z +1.02) |
| rv_gauss | variance/pit_ks | 0.0926 vs 0.0341 (-0.0585): does not beat, significantly worse (boot z -7.60) | 0.0931 vs 0.0351 (-0.0580): does not beat, significantly worse (boot z -6.77) | 0.1170 vs 0.0392 (-0.0778): does not beat, significantly worse (boot z -7.48) |
| rv_gauss | variance/corr_var_err2_spearman | 0.5877 vs 0.5974 (-0.0097): does not beat, significantly worse (boot z -2.07) | 0.5824 vs 0.5836 (-0.0012): does not beat, noise (boot z -0.26) | 0.5961 vs 0.5916 (+0.0045): beats, noise (boot z +0.94) |
| har | variance/crps | 53.47 vs 52.50 (-0.98, -1.86%): does not beat, significantly worse (DM z -4.71) | 65.12 vs 64.04 (-1.08, -1.69%): does not beat, significantly worse (DM z -4.15) | 76.64 vs 74.36 (-2.28, -3.07%): does not beat, significantly worse (DM z -6.31) |
| har | variance/nll | 5.8564 vs 6.7119 (+0.8554): beats, noise (DM z +1.22) | 6.0511 vs 6.8866 (+0.8355): beats, noise (DM z +1.12) | 6.2701 vs 6.5496 (+0.2795): beats, noise (DM z +0.98) |
| har | variance/pit_ks | 0.0926 vs 0.0336 (-0.0590): does not beat, significantly worse (boot z -7.97) | 0.0931 vs 0.0334 (-0.0597): does not beat, significantly worse (boot z -7.38) | 0.1170 vs 0.0365 (-0.0805): does not beat, significantly worse (boot z -8.40) |
| har | variance/corr_var_err2_spearman | 0.5877 vs 0.6033 (-0.0156): does not beat, significantly worse (boot z -3.43) | 0.5824 vs 0.5876 (-0.0053): does not beat, noise (boot z -1.18) | 0.5961 vs 0.5966 (-0.0005): does not beat, noise (boot z -0.12) |

## Backtest (costs included)

- n_trades: 485
- total_return: -0.0424
- sharpe_net: -7.3117
- sharpe_gross: -7.3117
- sortino: -9.4750
- max_drawdown: 0.0618
- hit_rate: 0.5258
- hit_rate_gross: 0.5258
- profit_factor: 0.8013
- avg_hold_bars: 10.8041
- exposure: 0.3528
- turnover: 961.5283
- fees_paid: 0.0000
- traded_notional: 9615834.1817
- breakeven_cost_bps: -0.8824
- gross_edge_per_trade_bps: -0.8834
- costs_paid: 0.0000
- gross_pnl: -424.2616
- net_pnl: -424.2616

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 47.3844, indicator 159.9587 (clip 20).
Clipped steps over the run: main 11.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.0356 / 29.8833 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3754.0000 / 3966.0000 / 4150.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.2279 / 4.2762 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3704.0000 / 3953.0000 / 4090.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.8434 / 4.4415 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3730.0000 / 3961.0000 / 4105.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.0127 / 15.9139 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4493.0000 / 4780.0000 / 4958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 20.3002 / 30.0469 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3671.0000 / 3942.0000 / 4112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 21.5142 / 34.0686 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3718.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.4507 / 40.0356 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3847.0000 / 4129.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 47.3844 / 159.9587 | 5.0000 / 4.0000 | 11.6% / 9.3% | 0.0000 | 3651.0000 / 3964.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.990 (corr skip/tower=0.139), h1=0.976 (corr skip/tower=0.125), h2=0.980 (corr skip/tower=0.182).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2755, long_above 0.5111, short_below 0.4828, median 0.4971. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -4.24% | -7.31 | +6.18% | 485 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.19% .. +7.79%) | +0.49% | +0.63 | | |

The random null enters at the strategy's rate (0.0505 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 16% of its seeds on net return, 12% on net Sharpe and 16% on gross return.
