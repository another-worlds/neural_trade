# Evaluation report - dev split - run `20261208T234454Z-1ba20f8e-29b60e02-control__f-3__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.1636 | 0.1317 | 0.0952 |
| accuracy | 0.4913 | 0.4942 | 0.4896 |
| balanced accuracy | 0.5070 | 0.5150 | 0.5145 |
| precision (up) | 0.5448 | 0.5848 | 0.6065 |
| recall / sensitivity (up) | 0.1703 | 0.1459 | 0.1088 |
| specificity (down) | 0.8437 | 0.8841 | 0.9201 |
| F1 (up) | 0.2595 | 0.2335 | 0.1846 |
| MCC | 0.0190 | 0.0442 | 0.0493 |
| AUC | 0.5005 | 0.5005 | 0.5009 |
| AUC unmasked (every bar that moved, no deadband) | 0.5065 | 0.5064 | 0.4998 |
| Brier | 0.2545 | 0.2553 | 0.2546 |
| ECE (positive class) | 0.0548 | 0.0596 | 0.0602 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 687 / 574 / 3099 / 3346 | 669 / 475 / 3623 / 3917 | 544 / 353 / 4067 / 4454 |
| Gaussian readout: calls up | 0.6174 | 0.4640 | 0.4672 |
| Gaussian readout: MCC | -0.0546 | -0.0147 | 0.0085 |
| Gaussian readout: AUC | 0.4727 | 0.4822 | 0.5029 |
| Gaussian readout: Brier | 0.2504 | 0.2506 | 0.2502 |
| Gaussian readout: ECE | 0.0296 | 0.0290 | 0.0312 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.72 | 160.49 | 185.77 |
| RMSE ($), raw heads | 133.40 | 161.89 | 186.90 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.57 | 86.22 | 100.14 |
| MAE ($), raw heads | 71.64 | 87.77 | 101.85 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0016 | -0.0022 | -0.0003 |
| skill vs zero, raw heads | -0.0118 | -0.0197 | -0.0126 |
| EV, served | -0.0023 | -0.0018 | -0.0002 |
| EV, raw heads | -0.0146 | -0.0175 | -0.0117 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0670 | -0.0373 | -0.0009 |
| corr, Spearman, raw heads | -0.0456 | -0.0205 | 0.0031 |
| mean predicted ($), served | 0.74 | -0.40 | -0.12 |
| mean predicted ($), raw heads | 3.45 | -2.11 | -0.93 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.7315 | 0.5572 | 0.5249 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.2147 | 0.1880 | 0.1268 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.62 | 65.22 | 76.70 |
| CRPSS vs constant variance | 0.1430 | 0.1454 | 0.1333 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1610 | 0.1609 | 0.1598 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1570 | 0.1533 | 0.1501 |
| NLL | 5.8626 | 6.0523 | 6.2683 |
| PIT KS | 0.0961 | 0.0947 | 0.1196 |
| var / err^2 Spearman | 0.5872 | 0.5805 | 0.5950 |
| coverage of the 90% interval | 0.8956 | 0.9029 | 0.9003 |
| width of the 90% interval ($) | 330.64 | 416.33 | 485.14 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0002 | [-0.0471, 0.0441] | NOISE |
| h1 | -0.0209 | [-0.0726, 0.0270] | NOISE |
| h2 | -0.0011 | [-0.0636, 0.0608] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.215 / h1 0.188 / h2 0.127) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6045 | 0.5485 | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.6268 | 0.4325 | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.3128 | 0.1393 | 0.3343 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4500 | 0.5119 | 0.5252 | 0.2606 |
| expected if the two signs were independent | 0.3803 | 0.4609 | 0.4800 | 0.2140 |

- P(up) unanimity (all three horizons call the same side): 0.8013

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0190 vs 0.0415 (-0.0225): does not beat, noise (boot z -1.20) | 0.0442 vs 0.0396 (+0.0047): beats, noise (boot z +0.24) | 0.0493 vs 0.0503 (-0.0010): does not beat, noise (boot z -0.07) |
| logreg_lags | direction/auc | 0.5005 vs 0.5137 (-0.0132): does not beat, noise (boot z -1.40) | 0.5005 vs 0.5180 (-0.0175): does not beat, noise (boot z -1.19) | 0.5009 vs 0.5112 (-0.0103): does not beat, noise (boot z -0.75) |
| logreg_lags | direction/brier | 0.2545 vs 0.2521 (-0.0024): does not beat, significantly worse (DM z -3.27) | 0.2553 vs 0.2524 (-0.0028): does not beat, significantly worse (DM z -2.96) | 0.2546 vs 0.2532 (-0.0014): does not beat, noise (DM z -1.85) |
| logreg_lags | direction/ece_pos | 0.0548 vs 0.0499 (-0.0049): does not beat, noise (boot z -1.70) | 0.0596 vs 0.0571 (-0.0025): does not beat, noise (boot z -1.01) | 0.0602 vs 0.0621 (+0.0019): beats, noise (boot z +1.04) |
| logreg_lags | direction/acc | 0.4913 vs 0.4922 (-0.0009): does not beat, noise (DM z -0.13) | 0.4942 vs 0.4870 (+0.0073): beats, noise (DM z +1.25) | 0.4896 vs 0.4868 (+0.0028): beats, noise (DM z +0.63) |
| logreg_lags | direction/bal_acc | 0.5070 vs 0.5116 (-0.0046): does not beat, noise (boot z -0.72) | 0.5150 vs 0.5107 (+0.0043): beats, noise (boot z +0.73) | 0.5145 vs 0.5131 (+0.0014): beats, noise (boot z +0.33) |
| contrarian | direction/mcc | 0.0190 vs 0.0547 (-0.0357): does not beat, noise (boot z -1.49) | 0.0442 vs 0.0285 (+0.0157): beats, noise (boot z +0.58) | 0.0493 vs 0.0694 (-0.0202): does not beat, noise (boot z -0.66) |
| contrarian | direction/auc | 0.5005 vs 0.5238 (-0.0233): does not beat, noise (boot z -1.28) | 0.5005 vs 0.5226 (-0.0221): does not beat, noise (boot z -1.03) | 0.5009 vs 0.5171 (-0.0162): does not beat, noise (boot z -0.71) |
| contrarian | direction/brier | 0.2545 vs 0.2510 (-0.0035): does not beat, significantly worse (DM z -2.91) | 0.2553 vs 0.2514 (-0.0038): does not beat, significantly worse (DM z -2.86) | 0.2546 vs 0.2517 (-0.0029): does not beat, significantly worse (DM z -2.18) |
| contrarian | direction/ece_pos | 0.0548 vs 0.0445 (-0.0102): does not beat, significantly worse (boot z -2.77) | 0.0596 vs 0.0503 (-0.0094): does not beat, significantly worse (boot z -3.36) | 0.0602 vs 0.0543 (-0.0059): does not beat, significantly worse (boot z -2.35) |
| contrarian | direction/acc | 0.4913 vs 0.4874 (+0.0039): beats, noise (DM z +0.44) | 0.4942 vs 0.4781 (+0.0161): beats (DM z +2.04) | 0.4896 vs 0.4804 (+0.0092): beats, noise (DM z +1.14) |
| contrarian | direction/bal_acc | 0.5070 vs 0.5094 (-0.0023): does not beat, noise (boot z -0.30) | 0.5150 vs 0.5047 (+0.0103): beats, noise (boot z +1.35) | 0.5145 vs 0.5098 (+0.0047): beats, noise (boot z +0.60) |
| class_prior | direction/mcc | 0.0190 vs 0.0000 (+0.0190): beats, noise (boot z +0.93) | 0.0442 vs 0.0000 (+0.0442): beats (boot z +1.99) | 0.0493 vs 0.0000 (+0.0493): beats, noise (boot z +1.89) |
| class_prior | direction/auc | 0.5005 vs 0.5000 (+0.0005): beats, noise (boot z +0.03) | 0.5005 vs 0.5000 (+0.0005): beats, noise (boot z +0.03) | 0.5009 vs 0.5000 (+0.0009): beats, noise (boot z +0.04) |
| class_prior | direction/brier | 0.2545 vs 0.2513 (-0.0032): does not beat, significantly worse (DM z -2.47) | 0.2553 vs 0.2515 (-0.0037): does not beat, significantly worse (DM z -2.48) | 0.2546 vs 0.2518 (-0.0028): does not beat, noise (DM z -1.85) |
| class_prior | direction/ece_pos | 0.0548 vs 0.0427 (-0.0121): does not beat, significantly worse (boot z -3.03) | 0.0596 vs 0.0482 (-0.0114): does not beat, significantly worse (boot z -3.52) | 0.0602 vs 0.0523 (-0.0079): does not beat, significantly worse (boot z -2.68) |
| class_prior | direction/acc | 0.4913 vs 0.4766 (+0.0147): beats, noise (DM z +1.65) | 0.4942 vs 0.4719 (+0.0223): beats (DM z +2.73) | 0.4896 vs 0.4693 (+0.0203): beats (DM z +2.47) |
| class_prior | direction/bal_acc | 0.5070 vs 0.5000 (+0.0070): beats, noise (boot z +0.92) | 0.5150 vs 0.5000 (+0.0150): beats, noise (boot z +1.96) | 0.5145 vs 0.5000 (+0.0145): beats, noise (boot z +1.86) |
| zero_delta | delta/rmse | 132.72 vs 132.62 (-0.10, -0.08%): does not beat, noise (DM z -1.37) | 160.49 vs 160.32 (-0.17, -0.11%): does not beat, noise (DM z -1.49) | 185.77 vs 185.74 (-0.03, -0.02%): does not beat, noise (DM z -0.30) |
| zero_delta | delta/mae | 70.57 vs 70.44 (-0.13, -0.18%): does not beat, significantly worse (DM z -3.08) | 86.22 vs 86.07 (-0.15, -0.17%): does not beat, significantly worse (DM z -2.16) | 100.14 vs 100.08 (-0.07, -0.07%): does not beat, noise (DM z -0.99) |
| mean_delta | delta/rmse | 132.72 vs 132.88 (+0.16, +0.12%): beats, noise (DM z +1.48) | 160.49 vs 160.80 (+0.32, +0.20%): beats (DM z +2.50) | 185.77 vs 186.49 (+0.72, +0.38%): beats (DM z +3.30) |
| mean_delta | delta/mae | 70.57 vs 70.68 (+0.12, +0.16%): beats, noise (DM z +1.32) | 86.22 vs 86.42 (+0.20, +0.23%): beats, noise (DM z +1.56) | 100.14 vs 100.60 (+0.45, +0.45%): beats (DM z +2.36) |
| const_var | variance/crps | 53.62 vs 62.57 (+8.94, +14.30%): beats (DM z +30.14) | 65.22 vs 76.32 (+11.10, +14.54%): beats (DM z +24.97) | 76.70 vs 88.50 (+11.79, +13.33%): beats (DM z +22.63) |
| const_var | variance/nll | 5.8626 vs 6.3116 (+0.4489): beats (DM z +16.18) | 6.0523 vs 6.5037 (+0.4514): beats (DM z +16.04) | 6.2683 vs 6.6512 (+0.3829): beats (DM z +14.96) |
| const_var | variance/pit_ks | 0.0961 vs 0.1940 (+0.0979): beats (boot z +14.96) | 0.0947 vs 0.1981 (+0.1034): beats (boot z +15.24) | 0.1196 vs 0.2031 (+0.0835): beats (boot z +15.77) |
| const_var | variance/corr_var_err2_spearman | 0.5872 vs 0.0000 (+0.5872): beats (boot z +24.71) | 0.5805 vs 0.0000 (+0.5805): beats (boot z +23.88) | 0.5950 vs 0.0000 (+0.5950): beats (boot z +25.16) |
| rv_gauss | variance/crps | 53.62 vs 52.75 (-0.88, -1.66%): does not beat, significantly worse (DM z -3.56) | 65.22 vs 64.62 (-0.60, -0.93%): does not beat, noise (DM z -1.51) | 76.70 vs 75.21 (-1.49, -1.98%): does not beat, significantly worse (DM z -2.62) |
| rv_gauss | variance/nll | 5.8626 vs 562.1159 (+556.2533): beats, noise (DM z +1.02) | 6.0523 vs 1417.4171 (+1411.3648): beats, noise (DM z +1.02) | 6.2683 vs 563.1772 (+556.9090): beats, noise (DM z +1.02) |
| rv_gauss | variance/pit_ks | 0.0961 vs 0.0341 (-0.0620): does not beat, significantly worse (boot z -7.87) | 0.0947 vs 0.0351 (-0.0597): does not beat, significantly worse (boot z -7.05) | 0.1196 vs 0.0392 (-0.0804): does not beat, significantly worse (boot z -7.72) |
| rv_gauss | variance/corr_var_err2_spearman | 0.5872 vs 0.5974 (-0.0101): does not beat, significantly worse (boot z -2.15) | 0.5805 vs 0.5836 (-0.0031): does not beat, noise (boot z -0.61) | 0.5950 vs 0.5916 (+0.0035): beats, noise (boot z +0.70) |
| har | variance/crps | 53.62 vs 52.50 (-1.13, -2.15%): does not beat, significantly worse (DM z -5.37) | 65.22 vs 64.04 (-1.18, -1.85%): does not beat, significantly worse (DM z -4.48) | 76.70 vs 74.36 (-2.35, -3.15%): does not beat, significantly worse (DM z -6.47) |
| har | variance/nll | 5.8626 vs 6.7119 (+0.8492): beats, noise (DM z +1.21) | 6.0523 vs 6.8866 (+0.8343): beats, noise (DM z +1.11) | 6.2683 vs 6.5496 (+0.2813): beats, noise (DM z +0.99) |
| har | variance/pit_ks | 0.0961 vs 0.0336 (-0.0625): does not beat, significantly worse (boot z -8.24) | 0.0947 vs 0.0334 (-0.0613): does not beat, significantly worse (boot z -7.68) | 0.1196 vs 0.0365 (-0.0831): does not beat, significantly worse (boot z -8.63) |
| har | variance/corr_var_err2_spearman | 0.5872 vs 0.6033 (-0.0160): does not beat, significantly worse (boot z -3.65) | 0.5805 vs 0.5876 (-0.0071): does not beat, noise (boot z -1.53) | 0.5950 vs 0.5966 (-0.0016): does not beat, noise (boot z -0.35) |

## Backtest (costs included)

- n_trades: 683
- total_return: -0.0715
- sharpe_net: -7.2631
- sharpe_gross: -7.2631
- sortino: -9.8552
- max_drawdown: 0.1303
- hit_rate: 0.5930
- hit_rate_gross: 0.5930
- profit_factor: 0.8566
- avg_hold_bars: 10.0059
- exposure: 0.4602
- turnover: 1322.1903
- fees_paid: 0.0000
- traded_notional: 13223371.5868
- breakeven_cost_bps: -1.0807
- gross_edge_per_trade_bps: -1.0615
- costs_paid: 0.0000
- gross_pnl: -714.5475
- net_pnl: -714.5475

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 45.0512, indicator 157.6668 (clip 20).
Clipped steps over the run: main 11.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.0384 / 6.1996 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3754.0000 / 3966.0000 / 4150.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3447 / 2.1535 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3704.0000 / 3953.0000 / 4090.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.6544 / 20.7185 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3730.0000 / 3961.0000 / 4105.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 18.1879 / 157.6668 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4493.0000 / 4780.0000 / 4958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 27.2783 / 12.8711 | 2.0000 / 0.0000 | 4.7% / 0.0% | 0.0000 | 3671.0000 / 3942.0000 / 4112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.4826 / 55.1948 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3718.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 45.0512 / 45.1896 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3847.0000 / 4129.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 35.7828 / 57.3335 | 7.0000 / 6.0000 | 16.3% / 14.0% | 0.0000 | 3651.0000 / 3964.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.942 (corr skip/tower=0.372), h1=0.880 (corr skip/tower=0.268), h2=0.936 (corr skip/tower=0.152).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2809, long_above 0.5028, short_below 0.4585, median 0.4862. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -7.15% | -7.26 | +13.03% | 683 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.93% .. +7.98%) | +0.52% | +0.57 | | |

The random null enters at the strategy's rate (0.0852 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 6% of its seeds on net return, 9% on net Sharpe and 6% on gross return.
