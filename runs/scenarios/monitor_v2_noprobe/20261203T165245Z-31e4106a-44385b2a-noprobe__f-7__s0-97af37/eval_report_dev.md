# Evaluation report - dev split - run `20261203T165245Z-31e4106a-44385b2a-noprobe__f-7__s0-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9904 | 10749 | 11190 |
| n_eff of the scored moves (n scored // bars ahead) | 990 | 716 | 559 |
| true up-rate | 0.4979 | 0.4939 | 0.5013 |
| calls up (predicted up-rate) | 0.2900 | 0.2783 | 0.2505 |
| accuracy | 0.5219 | 0.5201 | 0.5044 |
| balanced accuracy | 0.5210 | 0.5174 | 0.5050 |
| precision (up) | 0.5341 | 0.5252 | 0.5112 |
| recall / sensitivity (up) | 0.3111 | 0.2959 | 0.2555 |
| specificity (down) | 0.7309 | 0.7390 | 0.7545 |
| F1 (up) | 0.3932 | 0.3786 | 0.3407 |
| MCC | 0.0463 | 0.0389 | 0.0115 |
| AUC | 0.5311 | 0.5245 | 0.5203 |
| AUC unmasked (every bar that moved, no deadband) | 0.5272 | 0.5228 | 0.5167 |
| Brier | 0.2502 | 0.2504 | 0.2507 |
| ECE (positive class) | 0.0168 | 0.0148 | 0.0281 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0021 | 0.0061 | 0.0013 |
| TP / FP / TN / FN | 1534 / 1338 / 3635 / 3397 | 1571 / 1420 / 4020 / 3738 | 1433 / 1370 / 4211 / 4176 |
| Gaussian readout: calls up | 0.2829 | 0.2317 | 0.2932 |
| Gaussian readout: MCC | 0.0296 | 0.0043 | 0.0057 |
| Gaussian readout: AUC | 0.5233 | 0.5160 | 0.5064 |
| Gaussian readout: Brier | 0.2498 | 0.2500 | 0.2501 |
| Gaussian readout: ECE | 0.0078 | 0.0156 | 0.0094 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.26 | 153.99 | 177.08 |
| RMSE ($), raw heads | 126.16 | 155.52 | 180.57 |
| RMSE ($), zero prediction | 125.18 | 153.33 | 176.76 |
| MAE ($), served | 84.48 | 103.98 | 119.61 |
| MAE ($), raw heads | 84.90 | 104.76 | 122.25 |
| MAE ($), zero prediction | 84.51 | 103.93 | 119.52 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0013 | -0.0086 | -0.0036 |
| skill vs zero, raw heads | -0.0156 | -0.0288 | -0.0436 |
| EV, served | -0.0009 | -0.0060 | -0.0024 |
| EV, raw heads | -0.0120 | -0.0210 | -0.0323 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0168 | -0.0217 | -0.0273 |
| corr, Spearman, raw heads | 0.0264 | 0.0204 | 0.0045 |
| mean predicted ($), served | -0.94 | -4.58 | -2.56 |
| mean predicted ($), raw heads | -5.07 | -9.76 | -13.64 |
| mean realised ($) | 3.05 | 4.55 | 6.11 |
| share predicted up, raw heads | 0.3000 | 0.2352 | 0.2809 |
| share realised up | 0.4955 | 0.4931 | 0.4966 |
| shrink beta (served = beta x raw, fit on cal) | 0.1853 | 0.4695 | 0.1880 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.49 | 77.67 | 89.64 |
| CRPSS vs constant variance | 0.1479 | 0.1502 | 0.1503 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1728 | 0.1705 | 0.1717 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1695 | 0.1675 | 0.1695 |
| NLL | 6.1394 | 6.3254 | 6.4747 |
| PIT KS | 0.0901 | 0.0828 | 0.0875 |
| var / err^2 Spearman | 0.4001 | 0.3854 | 0.3913 |
| coverage of the 90% interval | 0.8987 | 0.8986 | 0.8991 |
| width of the 90% interval ($) | 362.91 | 448.67 | 520.09 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0059 | [-0.0431, 0.0298] | NOISE |
| h1 | -0.0045 | [-0.0417, 0.0361] | NOISE |
| h2 | 0.0250 | [-0.0078, 0.0624] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.185 / h1 0.470 / h2 0.188) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7082 | 0.9086 | 0.5952 |
| abs(d h1) <= abs(d h2) | 0.7514 | 0.3067 | 0.5662 |
| full chain h0 <= h1 <= h2 | 0.5218 | 0.2326 | 0.3056 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7076 | 0.7456 | 0.7579 | 0.5522 |
| expected if the two signs were independent | 0.5962 | 0.6322 | 0.6192 | 0.4295 |

- P(up) unanimity (all three horizons call the same side): 0.8725

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0463 vs 0.0362 (+0.0101): beats, noise (boot z +1.48) | 0.0389 vs 0.0215 (+0.0174): beats (boot z +2.15) | 0.0115 vs 0.0162 (-0.0046): does not beat, noise (boot z -0.56) |
| logreg_lags | direction/auc | 0.5311 vs 0.5296 (+0.0015): beats, noise (boot z +0.69) | 0.5245 vs 0.5212 (+0.0033): beats, noise (boot z +0.69) | 0.5203 vs 0.5193 (+0.0010): beats, noise (boot z +0.20) |
| logreg_lags | direction/brier | 0.2502 vs 0.2495 (-0.0007): does not beat, noise (DM z -0.98) | 0.2504 vs 0.2497 (-0.0007): does not beat, noise (DM z -0.97) | 0.2507 vs 0.2500 (-0.0008): does not beat, noise (DM z -1.21) |
| logreg_lags | direction/ece_pos | 0.0168 vs 0.0078 (-0.0090): does not beat, noise (boot z -1.30) | 0.0148 vs 0.0064 (-0.0083): does not beat, noise (boot z -1.68) | 0.0281 vs 0.0132 (-0.0149): does not beat, significantly worse (boot z -2.20) |
| logreg_lags | direction/acc | 0.5219 vs 0.5168 (+0.0051): beats, noise (DM z +1.66) | 0.5201 vs 0.5123 (+0.0078): beats (DM z +2.00) | 0.5044 vs 0.5060 (-0.0016): does not beat, noise (DM z -0.44) |
| logreg_lags | direction/bal_acc | 0.5210 vs 0.5157 (+0.0053): beats, noise (boot z +1.72) | 0.5174 vs 0.5090 (+0.0085): beats (boot z +2.33) | 0.5050 vs 0.5067 (-0.0017): does not beat, noise (boot z -0.48) |
| contrarian | direction/mcc | 0.0463 vs 0.0237 (+0.0226): beats, noise (boot z +1.43) | 0.0389 vs 0.0400 (-0.0011): does not beat, noise (boot z -0.08) | 0.0115 vs 0.0176 (-0.0060): does not beat, noise (boot z -0.37) |
| contrarian | direction/auc | 0.5311 vs 0.5228 (+0.0082): beats, noise (boot z +0.91) | 0.5245 vs 0.5341 (-0.0096): does not beat, noise (boot z -1.27) | 0.5203 vs 0.5191 (+0.0012): beats, noise (boot z +0.14) |
| contrarian | direction/brier | 0.2502 vs 0.2497 (-0.0005): does not beat, noise (DM z -0.59) | 0.2504 vs 0.2495 (-0.0009): does not beat, noise (DM z -1.10) | 0.2507 vs 0.2498 (-0.0009): does not beat, noise (DM z -1.09) |
| contrarian | direction/ece_pos | 0.0168 vs 0.0059 (-0.0108): does not beat, noise (boot z -1.58) | 0.0148 vs 0.0056 (-0.0092): does not beat, noise (boot z -0.92) | 0.0281 vs 0.0091 (-0.0191): does not beat, noise (boot z -1.88) |
| contrarian | direction/acc | 0.5219 vs 0.5110 (+0.0109): beats, noise (DM z +1.46) | 0.5201 vs 0.5201 (+0.0000): does not beat, noise (DM z +0.00) | 0.5044 vs 0.5068 (-0.0024): does not beat, noise (DM z -0.33) |
| contrarian | direction/bal_acc | 0.5210 vs 0.5098 (+0.0112): beats, noise (boot z +1.60) | 0.5174 vs 0.5169 (+0.0006): beats, noise (boot z +0.09) | 0.5050 vs 0.5075 (-0.0025): does not beat, noise (boot z -0.35) |
| class_prior | direction/mcc | 0.0463 vs 0.0000 (+0.0463): beats (boot z +2.00) | 0.0389 vs 0.0000 (+0.0389): beats, noise (boot z +1.51) | 0.0115 vs 0.0000 (+0.0115): beats, noise (boot z +0.46) |
| class_prior | direction/auc | 0.5311 vs 0.5000 (+0.0311): beats (boot z +2.17) | 0.5245 vs 0.5000 (+0.0245): beats, noise (boot z +1.56) | 0.5203 vs 0.5000 (+0.0203): beats, noise (boot z +1.27) |
| class_prior | direction/brier | 0.2502 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.14) | 0.2504 vs 0.2500 (-0.0004): does not beat, noise (DM z -0.38) | 0.2507 vs 0.2501 (-0.0007): does not beat, noise (DM z -0.59) |
| class_prior | direction/ece_pos | 0.0168 vs 0.0046 (-0.0121): does not beat, noise (boot z -1.70) | 0.0148 vs 0.0019 (-0.0129): does not beat, noise (boot z -1.43) | 0.0281 vs 0.0076 (-0.0205): does not beat, noise (boot z -1.82) |
| class_prior | direction/acc | 0.5219 vs 0.5021 (+0.0198): beats, noise (DM z +1.58) | 0.5201 vs 0.5061 (+0.0140): beats, noise (DM z +1.01) | 0.5044 vs 0.4987 (+0.0056): beats, noise (DM z +0.41) |
| class_prior | direction/bal_acc | 0.5210 vs 0.5000 (+0.0210): beats (boot z +2.01) | 0.5174 vs 0.5000 (+0.0174): beats, noise (boot z +1.52) | 0.5050 vs 0.5000 (+0.0050): beats, noise (boot z +0.46) |
| zero_delta | delta/rmse | 125.26 vs 125.18 (-0.08, -0.07%): does not beat, noise (DM z -1.21) | 153.99 vs 153.33 (-0.66, -0.43%): does not beat, noise (DM z -1.35) | 177.08 vs 176.76 (-0.32, -0.18%): does not beat, noise (DM z -1.34) |
| zero_delta | delta/mae | 84.48 vs 84.51 (+0.03, +0.04%): beats, noise (DM z +0.81) | 103.98 vs 103.93 (-0.05, -0.05%): does not beat, noise (DM z -0.21) | 119.61 vs 119.52 (-0.09, -0.08%): does not beat, noise (DM z -0.61) |
| mean_delta | delta/rmse | 125.26 vs 125.48 (+0.22, +0.17%): beats, noise (DM z +1.85) | 153.99 vs 153.88 (-0.11, -0.07%): does not beat, noise (DM z -0.26) | 177.08 vs 177.61 (+0.53, +0.30%): beats, noise (DM z +1.46) |
| mean_delta | delta/mae | 84.48 vs 84.69 (+0.21, +0.25%): beats, noise (DM z +1.87) | 103.98 vs 104.18 (+0.20, +0.19%): beats, noise (DM z +0.86) | 119.61 vs 120.03 (+0.42, +0.35%): beats, noise (DM z +1.41) |
| const_var | variance/crps | 63.49 vs 74.51 (+11.02, +14.79%): beats (DM z +27.32) | 77.67 vs 91.41 (+13.73, +15.02%): beats (DM z +19.76) | 89.64 vs 105.50 (+15.85, +15.03%): beats (DM z +18.41) |
| const_var | variance/nll | 6.1394 vs 6.4525 (+0.3130): beats (DM z +18.16) | 6.3254 vs 6.6528 (+0.3273): beats (DM z +12.02) | 6.4747 vs 6.7939 (+0.3192): beats (DM z +12.50) |
| const_var | variance/pit_ks | 0.0901 vs 0.1880 (+0.0979): beats (boot z +16.64) | 0.0828 vs 0.1936 (+0.1108): beats (boot z +17.06) | 0.0875 vs 0.1974 (+0.1099): beats (boot z +17.41) |
| const_var | variance/corr_var_err2_spearman | 0.4001 vs 0.0000 (+0.4001): beats (boot z +16.36) | 0.3854 vs 0.0000 (+0.3854): beats (boot z +13.79) | 0.3913 vs 0.0000 (+0.3913): beats (boot z +13.31) |
| rv_gauss | variance/crps | 63.49 vs 61.88 (-1.61, -2.60%): does not beat, significantly worse (DM z -8.13) | 77.67 vs 76.09 (-1.58, -2.08%): does not beat, significantly worse (DM z -5.45) | 89.64 vs 87.62 (-2.02, -2.31%): does not beat, significantly worse (DM z -5.82) |
| rv_gauss | variance/nll | 6.1394 vs 6.1562 (+0.0168): beats, noise (DM z +0.39) | 6.3254 vs 6.3579 (+0.0325): beats, noise (DM z +0.79) | 6.4747 vs 6.4922 (+0.0175): beats, noise (DM z +0.40) |
| rv_gauss | variance/pit_ks | 0.0901 vs 0.0274 (-0.0627): does not beat, significantly worse (boot z -7.71) | 0.0828 vs 0.0309 (-0.0519): does not beat, significantly worse (boot z -5.13) | 0.0875 vs 0.0309 (-0.0566): does not beat, significantly worse (boot z -5.17) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4001 vs 0.4010 (-0.0009): does not beat, noise (boot z -0.13) | 0.3854 vs 0.3986 (-0.0132): does not beat, noise (boot z -1.58) | 0.3913 vs 0.3986 (-0.0073): does not beat, noise (boot z -0.96) |
| har | variance/crps | 63.49 vs 61.63 (-1.86, -3.01%): does not beat, significantly worse (DM z -9.64) | 77.67 vs 75.82 (-1.85, -2.44%): does not beat, significantly worse (DM z -6.14) | 89.64 vs 87.38 (-2.26, -2.59%): does not beat, significantly worse (DM z -6.40) |
| har | variance/nll | 6.1394 vs 6.1023 (-0.0371): does not beat, noise (DM z -1.49) | 6.3254 vs 6.3066 (-0.0189): does not beat, noise (DM z -0.87) | 6.4747 vs 6.4489 (-0.0257): does not beat, noise (DM z -0.97) |
| har | variance/pit_ks | 0.0901 vs 0.0201 (-0.0700): does not beat, significantly worse (boot z -10.82) | 0.0828 vs 0.0205 (-0.0622): does not beat, significantly worse (boot z -6.65) | 0.0875 vs 0.0208 (-0.0667): does not beat, significantly worse (boot z -8.70) |
| har | variance/corr_var_err2_spearman | 0.4001 vs 0.4110 (-0.0108): does not beat, noise (boot z -1.66) | 0.3854 vs 0.4091 (-0.0237): does not beat, significantly worse (boot z -2.72) | 0.3913 vs 0.4076 (-0.0163): does not beat, noise (boot z -1.81) |

## Backtest (costs included)

- n_trades: 380
- total_return: -0.0474
- sharpe_net: -5.5217
- sharpe_gross: -5.5217
- sortino: -7.3342
- max_drawdown: 0.0593
- hit_rate: 0.5579
- hit_rate_gross: 0.5579
- profit_factor: 0.8799
- avg_hold_bars: 11.9474
- exposure: 0.3057
- turnover: 747.5188
- fees_paid: 0.0000
- traded_notional: 7475452.3919
- breakeven_cost_bps: -1.2685
- gross_edge_per_trade_bps: -1.2460
- costs_paid: 0.0000
- gross_pnl: -474.1384
- net_pnl: -474.1384

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 66.3132, indicator 215.6917 (clip 20).
Clipped steps over the run: main 4.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.8526 / 16.7606 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3750.0000 / 3982.0000 / 4104.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.6293 / 11.8220 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3769.0000 / 3960.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.2444 / 12.3942 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3789.0000 / 3983.0000 / 4088.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.9516 / 16.0004 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4541.0000 / 4801.0000 / 4937.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.3921 / 17.7081 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3753.0000 / 3993.0000 / 4144.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.1140 / 33.2679 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3754.0000 / 3975.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.2822 / 62.9727 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3929.0000 / 4148.0000 / 4263.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 66.3132 / 215.6917 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3747.0000 / 3966.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.959 (corr skip/tower=0.059), h1=0.942 (corr skip/tower=-0.023), h2=0.953 (corr skip/tower=-0.047).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-31T00:51:00 .. 2026-04-10T08:21:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3607, long_above 0.5309, short_below 0.4421, median 0.4823. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -4.74% | -5.52 | +5.93% | 380 |
| buy and hold | +6.89% | +5.91 | +5.00% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.59% .. +7.08%) | +0.06% | +0.07 | | |

The random null enters at the strategy's rate (0.0369 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 10% of its seeds on net return, 16% on net Sharpe and 10% on gross return.
