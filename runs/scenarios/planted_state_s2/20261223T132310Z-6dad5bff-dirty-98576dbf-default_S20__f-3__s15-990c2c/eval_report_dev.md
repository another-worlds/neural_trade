# Evaluation report - dev split - run `20261223T132310Z-6dad5bff-dirty-98576dbf-default_S20__f-3__s15-990c2c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7685 | 8570 | 9209 |
| n_eff of the scored moves (n scored // bars ahead) | 768 | 571 | 460 |
| true up-rate | 0.5154 | 0.5138 | 0.5144 |
| calls up (predicted up-rate) | 0.5922 | 0.3371 | 0.2987 |
| accuracy | 0.5139 | 0.4943 | 0.4853 |
| balanced accuracy | 0.5110 | 0.4988 | 0.4911 |
| precision (up) | 0.5247 | 0.5119 | 0.4995 |
| recall / sensitivity (up) | 0.6029 | 0.3359 | 0.2901 |
| specificity (down) | 0.4192 | 0.6616 | 0.6921 |
| F1 (up) | 0.5611 | 0.4057 | 0.3670 |
| MCC | 0.0224 | -0.0026 | -0.0195 |
| AUC | 0.5205 | 0.5083 | 0.4935 |
| AUC unmasked (every bar that moved, no deadband) | 0.5212 | 0.5099 | 0.5014 |
| Brier | 0.2511 | 0.2508 | 0.2512 |
| ECE (positive class) | 0.0289 | 0.0289 | 0.0357 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0154 | 0.0138 | 0.0144 |
| TP / FP / TN / FN | 2388 / 2163 / 1561 / 1573 | 1479 / 1410 / 2757 / 2924 | 1374 / 1377 / 3095 / 3363 |
| Gaussian readout: calls up | 0.3135 | 0.2153 | 0.2457 |
| Gaussian readout: MCC | -0.0026 | 0.0165 | 0.0197 |
| Gaussian readout: AUC | 0.5058 | 0.5192 | 0.5141 |
| Gaussian readout: Brier | 0.2501 | 0.2499 | 0.2500 |
| Gaussian readout: ECE | 0.0214 | 0.0173 | 0.0181 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 279.16 | 355.86 | 420.98 |
| RMSE ($), raw heads | 283.15 | 362.29 | 430.27 |
| RMSE ($), zero prediction | 279.39 | 356.00 | 421.07 |
| MAE ($), served | 131.11 | 165.56 | 196.60 |
| MAE ($), raw heads | 136.09 | 173.52 | 214.24 |
| MAE ($), zero prediction | 131.08 | 165.62 | 196.59 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0016 | 0.0008 | 0.0004 |
| skill vs zero, raw heads | -0.0271 | -0.0357 | -0.0442 |
| EV, served | 0.0026 | 0.0013 | 0.0009 |
| EV, raw heads | -0.0182 | -0.0227 | -0.0232 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0550 | 0.0509 | 0.0518 |
| corr, Spearman, raw heads | 0.0160 | 0.0204 | 0.0233 |
| mean predicted ($), served | -3.04 | -2.03 | -1.94 |
| mean predicted ($), raw heads | -17.86 | -27.68 | -43.25 |
| mean realised ($) | 10.67 | 16.03 | 21.51 |
| share predicted up, raw heads | 0.3042 | 0.1801 | 0.2125 |
| share realised up | 0.5080 | 0.5085 | 0.5133 |
| shrink beta (served = beta x raw, fit on cal) | 0.1702 | 0.0735 | 0.0449 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 104.88 | 133.87 | 157.94 |
| CRPSS vs constant variance | 0.1442 | 0.1382 | 0.1399 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1775 | 0.1724 | 0.1649 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1691 | 0.1609 | 0.1526 |
| NLL | 6.6183 | 6.8592 | 7.0322 |
| PIT KS | 0.1379 | 0.1458 | 0.1296 |
| var / err^2 Spearman | 0.5239 | 0.5103 | 0.4654 |
| coverage of the 90% interval | 0.8944 | 0.8894 | 0.8908 |
| width of the 90% interval ($) | 651.14 | 826.76 | 977.17 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0189 | [-0.0139, 0.0541] | NOISE |
| h1 | 0.0062 | [-0.0321, 0.0516] | NOISE |
| h2 | 0.0107 | [-0.0274, 0.0588] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.170 / h1 0.073 / h2 0.045) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6269 | 0.2489 | 0.6068 |
| abs(d h1) <= abs(d h2) | 0.7986 | 0.5722 | 0.5829 |
| full chain h0 <= h1 <= h2 | 0.4845 | 0.1364 | 0.3308 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5454 | 0.7386 | 0.8127 | 0.3955 |
| expected if the two signs were independent | 0.4334 | 0.6147 | 0.6324 | 0.2534 |

- P(up) unanimity (all three horizons call the same side): 0.5068

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0224 vs 0.0170 (+0.0054): beats, noise (boot z +0.22) | -0.0026 vs -0.0011 (-0.0015): does not beat, noise (boot z -0.05) | -0.0195 vs 0.0119 (-0.0314): does not beat, noise (boot z -0.93) |
| logreg_lags | direction/auc | 0.5205 vs 0.5191 (+0.0014): beats, noise (boot z +0.17) | 0.5083 vs 0.4995 (+0.0088): beats, noise (boot z +0.57) | 0.4935 vs 0.5051 (-0.0116): does not beat, noise (boot z -0.64) |
| logreg_lags | direction/brier | 0.2511 vs 0.2500 (-0.0011): does not beat, noise (DM z -0.97) | 0.2508 vs 0.2508 (-0.0001): does not beat, noise (DM z -0.08) | 0.2512 vs 0.2507 (-0.0004): does not beat, noise (DM z -0.66) |
| logreg_lags | direction/ece_pos | 0.0289 vs 0.0217 (-0.0071): does not beat, noise (boot z -0.50) | 0.0289 vs 0.0225 (-0.0064): does not beat, noise (boot z -0.69) | 0.0357 vs 0.0245 (-0.0112): does not beat, noise (boot z -0.96) |
| logreg_lags | direction/acc | 0.5139 vs 0.5014 (+0.0125): beats, noise (DM z +0.84) | 0.4943 vs 0.4914 (+0.0029): beats, noise (DM z +0.21) | 0.4853 vs 0.4944 (-0.0091): does not beat, noise (DM z -0.61) |
| logreg_lags | direction/bal_acc | 0.5110 vs 0.5078 (+0.0033): beats, noise (boot z +0.28) | 0.4988 vs 0.4996 (-0.0008): does not beat, noise (boot z -0.06) | 0.4911 vs 0.5043 (-0.0133): does not beat, noise (boot z -0.93) |
| contrarian | direction/mcc | 0.0224 vs 0.0070 (+0.0155): beats, noise (boot z +0.44) | -0.0026 vs -0.0049 (+0.0022): beats, noise (boot z +0.07) | -0.0195 vs -0.0023 (-0.0172): does not beat, noise (boot z -0.49) |
| contrarian | direction/auc | 0.5205 vs 0.4969 (+0.0236): beats, noise (boot z +1.09) | 0.5083 vs 0.4915 (+0.0168): beats, noise (boot z +0.80) | 0.4935 vs 0.4810 (+0.0125): beats, noise (boot z +0.73) |
| contrarian | direction/brier | 0.2511 vs 0.2501 (-0.0010): does not beat, noise (DM z -0.66) | 0.2508 vs 0.2504 (-0.0004): does not beat, noise (DM z -0.50) | 0.2512 vs 0.2506 (-0.0006): does not beat, noise (DM z -0.78) |
| contrarian | direction/ece_pos | 0.0289 vs 0.0206 (-0.0083): does not beat, noise (boot z -0.54) | 0.0289 vs 0.0206 (-0.0083): does not beat, noise (boot z -0.84) | 0.0357 vs 0.0230 (-0.0127): does not beat, noise (boot z -1.07) |
| contrarian | direction/acc | 0.5139 vs 0.4904 (+0.0234): beats, noise (DM z +1.16) | 0.4943 vs 0.4862 (+0.0081): beats, noise (DM z +0.49) | 0.4853 vs 0.4871 (-0.0018): does not beat, noise (DM z -0.12) |
| contrarian | direction/bal_acc | 0.5110 vs 0.5022 (+0.0088): beats, noise (boot z +0.60) | 0.4988 vs 0.4992 (-0.0004): does not beat, noise (boot z -0.03) | 0.4911 vs 0.4994 (-0.0083): does not beat, noise (boot z -0.63) |
| class_prior | direction/mcc | 0.0224 vs 0.0000 (+0.0224): beats, noise (boot z +0.93) | -0.0026 vs 0.0000 (-0.0026): does not beat, noise (boot z -0.09) | -0.0195 vs 0.0000 (-0.0195): does not beat, noise (boot z -0.68) |
| class_prior | direction/auc | 0.5205 vs 0.5000 (+0.0205): beats, noise (boot z +1.40) | 0.5083 vs 0.5000 (+0.0083): beats, noise (boot z +0.46) | 0.4935 vs 0.5000 (-0.0065): does not beat, noise (boot z -0.34) |
| class_prior | direction/brier | 0.2511 vs 0.2502 (-0.0009): does not beat, noise (DM z -0.55) | 0.2508 vs 0.2502 (-0.0006): does not beat, noise (DM z -0.66) | 0.2512 vs 0.2503 (-0.0009): does not beat, noise (DM z -1.09) |
| class_prior | direction/ece_pos | 0.0289 vs 0.0212 (-0.0076): does not beat, noise (boot z -0.48) | 0.0289 vs 0.0199 (-0.0090): does not beat, noise (boot z -0.93) | 0.0357 vs 0.0220 (-0.0137): does not beat, noise (boot z -1.11) |
| class_prior | direction/acc | 0.5139 vs 0.4846 (+0.0293): beats, noise (DM z +1.38) | 0.4943 vs 0.4862 (+0.0081): beats, noise (DM z +0.48) | 0.4853 vs 0.4856 (-0.0003): does not beat, noise (DM z -0.02) |
| class_prior | direction/bal_acc | 0.5110 vs 0.5000 (+0.0110): beats, noise (boot z +0.93) | 0.4988 vs 0.5000 (-0.0012): does not beat, noise (boot z -0.09) | 0.4911 vs 0.5000 (-0.0089): does not beat, noise (boot z -0.68) |
| zero_delta | delta/rmse | 279.16 vs 279.39 (+0.23, +0.08%): beats, noise (DM z +0.74) | 355.86 vs 356.00 (+0.14, +0.04%): beats, noise (DM z +0.72) | 420.98 vs 421.07 (+0.09, +0.02%): beats, noise (DM z +0.65) |
| zero_delta | delta/mae | 131.11 vs 131.08 (-0.03, -0.02%): does not beat, noise (DM z -0.18) | 165.56 vs 165.62 (+0.06, +0.04%): beats, noise (DM z +0.50) | 196.60 vs 196.59 (-0.01, -0.01%): does not beat, noise (DM z -0.14) |
| mean_delta | delta/rmse | 279.16 vs 279.70 (+0.53, +0.19%): beats, noise (DM z +1.59) | 355.86 vs 356.54 (+0.68, +0.19%): beats (DM z +2.17) | 420.98 vs 421.89 (+0.90, +0.21%): beats, noise (DM z +1.94) |
| mean_delta | delta/mae | 131.11 vs 131.54 (+0.43, +0.33%): beats (DM z +2.57) | 165.56 vs 166.35 (+0.79, +0.48%): beats (DM z +3.80) | 196.60 vs 197.68 (+1.07, +0.54%): beats (DM z +3.48) |
| const_var | variance/crps | 104.88 vs 122.54 (+17.67, +14.42%): beats (DM z +24.46) | 133.87 vs 155.33 (+21.46, +13.82%): beats (DM z +20.12) | 157.94 vs 183.63 (+25.69, +13.99%): beats (DM z +17.89) |
| const_var | variance/nll | 6.6183 vs 7.0547 (+0.4364): beats (DM z +5.56) | 6.8592 vs 7.2964 (+0.4373): beats (DM z +5.45) | 7.0322 vs 7.4641 (+0.4320): beats (DM z +6.06) |
| const_var | variance/pit_ks | 0.1379 vs 0.2041 (+0.0662): beats (boot z +11.18) | 0.1458 vs 0.2092 (+0.0633): beats (boot z +11.22) | 0.1296 vs 0.2091 (+0.0795): beats (boot z +12.13) |
| const_var | variance/corr_var_err2_spearman | 0.5239 vs 0.0000 (+0.5239): beats (boot z +19.79) | 0.5103 vs 0.0000 (+0.5103): beats (boot z +18.53) | 0.4654 vs 0.0000 (+0.4654): beats (boot z +15.35) |
| rv_gauss | variance/crps | 104.88 vs 101.82 (-3.06, -3.00%): does not beat, significantly worse (DM z -5.90) | 133.87 vs 130.35 (-3.53, -2.71%): does not beat, significantly worse (DM z -4.44) | 157.94 vs 155.61 (-2.33, -1.50%): does not beat, significantly worse (DM z -2.22) |
| rv_gauss | variance/nll | 6.6183 vs 523.9958 (+517.3774): beats, noise (DM z +1.02) | 6.8592 vs 303.3983 (+296.5391): beats, noise (DM z +1.02) | 7.0322 vs 256.8256 (+249.7934): beats, noise (DM z +1.02) |
| rv_gauss | variance/pit_ks | 0.1379 vs 0.0463 (-0.0917): does not beat, significantly worse (boot z -13.77) | 0.1458 vs 0.0459 (-0.0999): does not beat, significantly worse (boot z -11.95) | 0.1296 vs 0.0471 (-0.0825): does not beat, significantly worse (boot z -8.81) |
| rv_gauss | variance/corr_var_err2_spearman | 0.5239 vs 0.5492 (-0.0253): does not beat, significantly worse (boot z -3.39) | 0.5103 vs 0.5207 (-0.0105): does not beat, noise (boot z -1.56) | 0.4654 vs 0.5120 (-0.0466): does not beat, significantly worse (boot z -3.93) |
| har | variance/crps | 104.88 vs 100.79 (-4.09, -4.06%): does not beat, significantly worse (DM z -9.85) | 133.87 vs 128.56 (-5.31, -4.13%): does not beat, significantly worse (DM z -9.20) | 157.94 vs 153.34 (-4.59, -3.00%): does not beat, significantly worse (DM z -6.48) |
| har | variance/nll | 6.6183 vs 7.4158 (+0.7975): beats, noise (DM z +1.25) | 6.8592 vs 7.1941 (+0.3349): beats, noise (DM z +1.63) | 7.0322 vs 7.3099 (+0.2777): beats (DM z +1.98) |
| har | variance/pit_ks | 0.1379 vs 0.0465 (-0.0914): does not beat, significantly worse (boot z -13.68) | 0.1458 vs 0.0468 (-0.0990): does not beat, significantly worse (boot z -14.52) | 0.1296 vs 0.0460 (-0.0836): does not beat, significantly worse (boot z -11.01) |
| har | variance/corr_var_err2_spearman | 0.5239 vs 0.5710 (-0.0471): does not beat, significantly worse (boot z -5.53) | 0.5103 vs 0.5381 (-0.0278): does not beat, significantly worse (boot z -3.88) | 0.4654 vs 0.5272 (-0.0618): does not beat, significantly worse (boot z -4.73) |

## Backtest (costs included)

- n_trades: 646
- total_return: 0.1171
- sharpe_net: 10.5179
- sharpe_gross: 10.5179
- sortino: 17.1001
- max_drawdown: 0.0383
- hit_rate: 0.4412
- hit_rate_gross: 0.4412
- profit_factor: 1.2427
- avg_hold_bars: 9.0542
- exposure: 0.3939
- turnover: 1331.4329
- fees_paid: 0.0000
- traded_notional: 13316180.0745
- breakeven_cost_bps: 1.7588
- gross_edge_per_trade_bps: 1.7618
- costs_paid: 0.0000
- gross_pnl: 1170.9984
- net_pnl: 1170.9984

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 39.9329, indicator 59.0416 (clip 20).
Clipped steps over the run: main 3.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 39.9329 / 28.8834 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3646.0000 / 3881.0000 / 4047.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.3928 / 3.4260 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3692.0000 / 3897.0000 / 4088.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.5615 / 8.6772 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3649.0000 / 3904.0000 / 4083.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.5058 / 25.4574 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4348.0000 / 4724.0000 / 4875.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.1569 / 7.4845 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3682.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.0909 / 29.3126 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3681.0000 / 3906.0000 / 4067.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 13.8005 / 12.3078 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3738.0000 / 4039.0000 / 4189.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.8767 / 59.0416 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3661.0000 / 3916.0000 / 4070.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 21.1109 / 27.5473 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3704.0000 / 3922.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.683 (corr skip/tower=0.315), h1=0.329 (corr skip/tower=0.080), h2=0.283 (corr skip/tower=0.101).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2805, long_above 0.5301, short_below 0.4778, median 0.5032. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +11.71% | +10.52 | +3.83% | 646 |
| buy and hold | +13.85% | +10.77 | +10.43% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.31% .. +10.25%) | -0.51% | -0.75 | | |

The random null enters at the strategy's rate (0.0718 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 93% on net Sharpe and 98% on gross return.
