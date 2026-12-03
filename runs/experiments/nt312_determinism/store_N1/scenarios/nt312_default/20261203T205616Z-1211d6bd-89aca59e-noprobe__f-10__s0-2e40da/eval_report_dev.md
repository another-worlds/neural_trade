# Evaluation report - dev split - run `20261203T205616Z-1211d6bd-89aca59e-noprobe__f-10__s0-2e40da`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5869 | 0.6978 | 0.6787 |
| accuracy | 0.5211 | 0.5283 | 0.5334 |
| balanced accuracy | 0.5195 | 0.5237 | 0.5290 |
| precision (up) | 0.5258 | 0.5286 | 0.5339 |
| recall / sensitivity (up) | 0.6060 | 0.7210 | 0.7069 |
| specificity (down) | 0.4329 | 0.3264 | 0.3510 |
| F1 (up) | 0.5631 | 0.6100 | 0.6083 |
| MCC | 0.0396 | 0.0515 | 0.0620 |
| AUC | 0.5209 | 0.5285 | 0.5396 |
| AUC unmasked (every bar that moved, no deadband) | 0.5192 | 0.5199 | 0.5281 |
| Brier | 0.2496 | 0.2495 | 0.2492 |
| ECE (positive class) | 0.0116 | 0.0174 | 0.0217 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2672 / 2410 / 1840 / 1737 | 3581 / 3193 / 1547 / 1386 | 3729 / 3256 / 1761 / 1546 |
| Gaussian readout: calls up | 0.8220 | 0.7603 | 0.7444 |
| Gaussian readout: MCC | 0.0246 | 0.0332 | 0.0368 |
| Gaussian readout: AUC | 0.5254 | 0.5259 | 0.5170 |
| Gaussian readout: Brier | 0.2498 | 0.2495 | 0.2498 |
| Gaussian readout: ECE | 0.0110 | 0.0089 | 0.0166 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.27 | 154.33 | 178.54 |
| RMSE ($), raw heads | 126.70 | 155.37 | 182.90 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.28 | 101.65 | 118.16 |
| MAE ($), raw heads | 84.50 | 103.42 | 124.16 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0004 | 0.0013 | 0.0004 |
| skill vs zero, raw heads | -0.0225 | -0.0123 | -0.0490 |
| EV, served | 0.0001 | 0.0007 | -0.0002 |
| EV, raw heads | -0.0129 | -0.0101 | -0.0373 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0135 | 0.0264 | -0.0007 |
| corr, Spearman, raw heads | 0.0264 | 0.0192 | 0.0094 |
| mean predicted ($), served | 0.89 | 2.25 | 1.58 |
| mean predicted ($), raw heads | 15.55 | 12.96 | 26.12 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.8616 | 0.7930 | 0.7745 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0572 | 0.1733 | 0.0605 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.29 | 76.60 | 89.96 |
| CRPSS vs constant variance | 0.1469 | 0.1425 | 0.1298 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1483 | 6.3458 | 6.5208 |
| PIT KS | 0.0970 | 0.0875 | 0.1064 |
| var / err^2 Spearman | 0.3496 | 0.3334 | 0.3366 |
| coverage of the 90% interval | 0.8919 | 0.8840 | 0.8789 |
| width of the 90% interval ($) | 346.50 | 417.75 | 478.15 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0044 | [-0.0297, 0.0376] | NOISE |
| h1 | -0.0058 | [-0.0457, 0.0266] | NOISE |
| h2 | 0.0087 | [-0.0383, 0.0474] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.057 / h1 0.173 / h2 0.060) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4673 | 0.9425 | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.8274 | 0.1986 | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.3693 | 0.1553 | 0.3277 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6570 | 0.7628 | 0.7707 | 0.5777 |
| expected if the two signs were independent | 0.5890 | 0.6331 | 0.6110 | 0.4623 |

- P(up) unanimity (all three horizons call the same side): 0.8115

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0396 vs 0.0008 (+0.0388): beats (boot z +2.50) | 0.0515 vs 0.0176 (+0.0339): beats, noise (boot z +1.41) | 0.0620 vs 0.0411 (+0.0209): beats, noise (boot z +0.79) |
| logreg_lags | direction/auc | 0.5209 vs 0.5127 (+0.0081): beats, noise (boot z +1.85) | 0.5285 vs 0.5147 (+0.0138): beats (boot z +1.98) | 0.5396 vs 0.5271 (+0.0125): beats, noise (boot z +1.34) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.95) | 0.2495 vs 0.2498 (+0.0004): beats, noise (DM z +1.13) | 0.2492 vs 0.2495 (+0.0003): beats, noise (DM z +0.98) |
| logreg_lags | direction/ece_pos | 0.0116 vs 0.0173 (+0.0058): beats, noise (boot z +0.50) | 0.0174 vs 0.0174 (-0.0000): does not beat, noise (boot z -0.00) | 0.0217 vs 0.0170 (-0.0046): does not beat, noise (boot z -0.46) |
| logreg_lags | direction/acc | 0.5211 vs 0.4986 (+0.0225): beats (DM z +2.41) | 0.5283 vs 0.5060 (+0.0223): beats, noise (DM z +1.49) | 0.5334 vs 0.5179 (+0.0155): beats, noise (DM z +1.00) |
| logreg_lags | direction/bal_acc | 0.5195 vs 0.5004 (+0.0191): beats (boot z +2.51) | 0.5237 vs 0.5086 (+0.0151): beats, noise (boot z +1.33) | 0.5290 vs 0.5202 (+0.0088): beats, noise (boot z +0.70) |
| contrarian | direction/mcc | 0.0396 vs 0.0009 (+0.0387): beats, noise (boot z +1.86) | 0.0515 vs 0.0099 (+0.0416): beats, noise (boot z +1.56) | 0.0620 vs 0.0239 (+0.0381): beats, noise (boot z +1.31) |
| contrarian | direction/auc | 0.5209 vs 0.5048 (+0.0161): beats, noise (boot z +1.88) | 0.5285 vs 0.5139 (+0.0146): beats, noise (boot z +1.62) | 0.5396 vs 0.5316 (+0.0080): beats, noise (boot z +0.75) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.42) | 0.2495 vs 0.2499 (+0.0005): beats, noise (DM z +1.33) | 0.2492 vs 0.2494 (+0.0002): beats, noise (DM z +0.57) |
| contrarian | direction/ece_pos | 0.0116 vs 0.0150 (+0.0034): beats, noise (boot z +0.32) | 0.0174 vs 0.0169 (-0.0005): does not beat, noise (boot z -0.05) | 0.0217 vs 0.0167 (-0.0050): does not beat, noise (boot z -0.44) |
| contrarian | direction/acc | 0.5211 vs 0.4976 (+0.0234): beats, noise (DM z +1.92) | 0.5283 vs 0.5015 (+0.0268): beats, noise (DM z +1.62) | 0.5334 vs 0.5075 (+0.0259): beats, noise (DM z +1.41) |
| contrarian | direction/bal_acc | 0.5195 vs 0.5004 (+0.0191): beats, noise (boot z +1.90) | 0.5237 vs 0.5048 (+0.0189): beats, noise (boot z +1.51) | 0.5290 vs 0.5114 (+0.0176): beats, noise (boot z +1.28) |
| class_prior | direction/mcc | 0.0396 vs 0.0000 (+0.0396): beats, noise (boot z +1.73) | 0.0515 vs 0.0000 (+0.0515): beats (boot z +2.16) | 0.0620 vs 0.0000 (+0.0620): beats (boot z +2.23) |
| class_prior | direction/auc | 0.5209 vs 0.5000 (+0.0209): beats, noise (boot z +1.47) | 0.5285 vs 0.5000 (+0.0285): beats, noise (boot z +1.88) | 0.5396 vs 0.5000 (+0.0396): beats (boot z +2.34) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.41) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.49) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +1.83) |
| class_prior | direction/ece_pos | 0.0116 vs 0.0131 (+0.0015): beats, noise (boot z +0.19) | 0.0174 vs 0.0150 (-0.0024): does not beat, noise (boot z -0.26) | 0.0217 vs 0.0157 (-0.0060): does not beat, noise (boot z -0.53) |
| class_prior | direction/acc | 0.5211 vs 0.4908 (+0.0303): beats, noise (DM z +1.49) | 0.5283 vs 0.4883 (+0.0400): beats, noise (DM z +1.55) | 0.5334 vs 0.4875 (+0.0460): beats, noise (DM z +1.66) |
| class_prior | direction/bal_acc | 0.5195 vs 0.5000 (+0.0195): beats, noise (boot z +1.73) | 0.5237 vs 0.5000 (+0.0237): beats (boot z +2.18) | 0.5290 vs 0.5000 (+0.0290): beats (boot z +2.24) |
| zero_delta | delta/rmse | 125.27 vs 125.30 (+0.03, +0.02%): beats, noise (DM z +1.10) | 154.33 vs 154.43 (+0.10, +0.06%): beats, noise (DM z +0.93) | 178.54 vs 178.57 (+0.03, +0.02%): beats, noise (DM z +0.46) |
| zero_delta | delta/mae | 82.28 vs 82.32 (+0.04, +0.04%): beats, noise (DM z +1.45) | 101.65 vs 101.69 (+0.04, +0.04%): beats, noise (DM z +0.40) | 118.16 vs 118.17 (+0.01, +0.01%): beats, noise (DM z +0.15) |
| mean_delta | delta/rmse | 125.27 vs 125.37 (+0.09, +0.08%): beats, noise (DM z +1.46) | 154.33 vs 154.55 (+0.22, +0.14%): beats, noise (DM z +1.36) | 178.54 vs 178.76 (+0.22, +0.12%): beats, noise (DM z +1.24) |
| mean_delta | delta/mae | 82.28 vs 82.39 (+0.11, +0.13%): beats, noise (DM z +1.67) | 101.65 vs 101.77 (+0.12, +0.12%): beats, noise (DM z +0.78) | 118.16 vs 118.30 (+0.14, +0.12%): beats, noise (DM z +0.83) |
| const_var | variance/crps | 62.29 vs 73.01 (+10.73, +14.69%): beats (DM z +32.45) | 76.60 vs 89.33 (+12.73, +14.25%): beats (DM z +23.25) | 89.96 vs 103.37 (+13.41, +12.98%): beats (DM z +21.81) |
| const_var | variance/nll | 6.1483 vs 6.4391 (+0.2908): beats (DM z +15.71) | 6.3458 vs 6.6337 (+0.2879): beats (DM z +12.35) | 6.5208 vs 6.7746 (+0.2538): beats (DM z +12.74) |
| const_var | variance/pit_ks | 0.0970 vs 0.1872 (+0.0902): beats (boot z +19.71) | 0.0875 vs 0.1888 (+0.1013): beats (boot z +13.72) | 0.1064 vs 0.1889 (+0.0825): beats (boot z +17.52) |
| const_var | variance/corr_var_err2_spearman | 0.3496 vs 0.0000 (+0.3496): beats (boot z +12.99) | 0.3334 vs 0.0000 (+0.3334): beats (boot z +11.38) | 0.3366 vs 0.0000 (+0.3366): beats (boot z +11.14) |
| rv_gauss | variance/crps | 62.29 vs 60.31 (-1.97, -3.27%): does not beat, significantly worse (DM z -8.93) | 76.60 vs 74.73 (-1.87, -2.50%): does not beat, significantly worse (DM z -5.76) | 89.96 vs 87.11 (-2.85, -3.27%): does not beat, significantly worse (DM z -6.24) |
| rv_gauss | variance/nll | 6.1483 vs 6.1853 (+0.0371): beats, noise (DM z +0.94) | 6.3458 vs 6.4271 (+0.0813): beats, noise (DM z +1.78) | 6.5208 vs 6.5912 (+0.0704): beats, noise (DM z +1.32) |
| rv_gauss | variance/pit_ks | 0.0970 vs 0.0285 (-0.0685): does not beat, significantly worse (boot z -7.88) | 0.0875 vs 0.0362 (-0.0513): does not beat, significantly worse (boot z -4.78) | 0.1064 vs 0.0405 (-0.0659): does not beat, significantly worse (boot z -5.82) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3496 vs 0.3612 (-0.0116): does not beat, noise (boot z -1.41) | 0.3334 vs 0.3506 (-0.0172): does not beat, noise (boot z -1.79) | 0.3366 vs 0.3413 (-0.0046): does not beat, noise (boot z -0.51) |
| har | variance/crps | 62.29 vs 60.06 (-2.23, -3.71%): does not beat, significantly worse (DM z -10.13) | 76.60 vs 74.29 (-2.31, -3.10%): does not beat, significantly worse (DM z -7.21) | 89.96 vs 86.52 (-3.43, -3.97%): does not beat, significantly worse (DM z -8.05) |
| har | variance/nll | 6.1483 vs 6.1874 (+0.0391): beats, noise (DM z +0.75) | 6.3458 vs 6.3925 (+0.0467): beats, noise (DM z +0.92) | 6.5208 vs 6.5343 (+0.0135): beats, noise (DM z +0.26) |
| har | variance/pit_ks | 0.0970 vs 0.0277 (-0.0693): does not beat, significantly worse (boot z -7.91) | 0.0875 vs 0.0310 (-0.0565): does not beat, significantly worse (boot z -5.31) | 0.1064 vs 0.0331 (-0.0733): does not beat, significantly worse (boot z -6.58) |
| har | variance/corr_var_err2_spearman | 0.3496 vs 0.3674 (-0.0178): does not beat, significantly worse (boot z -2.53) | 0.3334 vs 0.3568 (-0.0234): does not beat, significantly worse (boot z -2.49) | 0.3366 vs 0.3464 (-0.0098): does not beat, noise (boot z -1.03) |

## Backtest (costs included)

- n_trades: 404
- total_return: 0.0030
- sharpe_net: 0.5812
- sharpe_gross: 0.5812
- sortino: 0.8029
- max_drawdown: 0.0301
- hit_rate: 0.5965
- hit_rate_gross: 0.5965
- profit_factor: 1.0109
- avg_hold_bars: 10.4134
- exposure: 0.2833
- turnover: 815.6179
- fees_paid: 0.0000
- traded_notional: 8156211.6806
- breakeven_cost_bps: 0.0733
- gross_edge_per_trade_bps: 0.0919
- costs_paid: 0.0000
- gross_pnl: 29.8892
- net_pnl: 29.8892

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 152.7093, indicator 283.7630 (clip 20).
Clipped steps over the run: main 6.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9597 / 14.3171 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.7051 / 8.0634 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.0622 / 2.0028 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.1589 / 26.6890 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.0280 / 34.0148 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3556.0000 / 3857.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.0057 / 31.7292 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3642.0000 / 3841.0000 / 4029.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 152.7093 / 283.7630 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3744.0000 / 4002.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.4794 / 82.6198 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3617.0000 / 3836.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.982 (corr skip/tower=0.381), h1=0.957 (corr skip/tower=0.266), h2=0.946 (corr skip/tower=0.376).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4798, long_above 0.5161, short_below 0.4828, median 0.5036. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.30% | +0.58 | +3.01% | 404 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.48% .. +4.02%) | +0.03% | +0.05 | | |

The random null enters at the strategy's rate (0.0380 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 49% of its seeds on net return, 49% on net Sharpe and 49% on gross return.
