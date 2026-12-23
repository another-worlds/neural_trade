# Evaluation report - dev split - run `20261223T073908Z-ed804368-dirty-8431c0c2-ind_skip_A__f-7__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9950 | 10794 | 11303 |
| n_eff of the scored moves (n scored // bars ahead) | 995 | 719 | 565 |
| true up-rate | 0.5172 | 0.5207 | 0.5198 |
| calls up (predicted up-rate) | 0.4653 | 0.4542 | 0.4136 |
| accuracy | 0.5093 | 0.5076 | 0.5118 |
| balanced accuracy | 0.5106 | 0.5095 | 0.5153 |
| precision (up) | 0.5285 | 0.5311 | 0.5382 |
| recall / sensitivity (up) | 0.4755 | 0.4633 | 0.4283 |
| specificity (down) | 0.5456 | 0.5557 | 0.6022 |
| F1 (up) | 0.5006 | 0.4949 | 0.4770 |
| MCC | 0.0211 | 0.0191 | 0.0309 |
| AUC | 0.5117 | 0.5142 | 0.5207 |
| AUC unmasked (every bar that moved, no deadband) | 0.5137 | 0.5084 | 0.5169 |
| Brier | 0.2510 | 0.2513 | 0.2504 |
| ECE (positive class) | 0.0236 | 0.0301 | 0.0275 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0172 | 0.0207 | 0.0198 |
| TP / FP / TN / FN | 2447 / 2183 / 2621 / 2699 | 2604 / 2299 / 2875 / 3016 | 2516 / 2159 / 3269 / 3359 |
| Gaussian readout: calls up | 0.4449 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0265 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5165 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2499 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0172 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4449 | 0.3464 | 0.3984 |
| Gaussian readout of the raw heads: MCC | 0.0265 | 0.0005 | 0.0045 |
| Gaussian readout of the raw heads: AUC | 0.5165 | 0.4981 | 0.5028 |
| Gaussian readout of the raw heads: Brier | 0.2518 | 0.2555 | 0.2555 |
| Gaussian readout of the raw heads: ECE | 0.0326 | 0.0589 | 0.0595 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 124.92 | 153.35 | 177.09 |
| RMSE ($), raw heads | 125.26 | 154.61 | 179.05 |
| RMSE ($), zero prediction | 124.94 | 153.35 | 177.09 |
| MAE ($), served | 85.92 | 105.70 | 122.06 |
| MAE ($), raw heads | 86.36 | 106.86 | 123.62 |
| MAE ($), zero prediction | 85.93 | 105.70 | 122.06 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0003 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0052 | -0.0165 | -0.0223 |
| EV, served | 0.0003 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0047 | -0.0132 | -0.0206 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0330 | 0.0065 | 0.0006 |
| corr, Spearman, raw heads | 0.0137 | -0.0052 | 0.0083 |
| mean predicted ($), served | -0.05 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -1.04 | -5.63 | -3.72 |
| mean realised ($) | 2.68 | 3.99 | 5.24 |
| share predicted up, raw heads | 0.4555 | 0.3434 | 0.3831 |
| share realised up | 0.5113 | 0.5193 | 0.5196 |
| shrink beta (served = beta x raw, fit on cal) | 0.0467 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.20 | 77.69 | 89.97 |
| CRPSS vs constant variance | 0.1528 | 0.1499 | 0.1460 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1582 | 0.1552 | 0.1541 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1527 | 0.1489 | 0.1476 |
| NLL | 6.1747 | 6.4103 | 6.5475 |
| PIT KS | 0.0460 | 0.0363 | 0.0478 |
| var / err^2 Spearman | 0.3119 | 0.2996 | 0.3022 |
| coverage of the 90% interval | 0.9057 | 0.9049 | 0.9040 |
| width of the 90% interval ($) | 393.15 | 486.19 | 562.36 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0052 | [-0.0266, 0.0346] | NOISE |
| h1 | 0.0230 | [-0.0124, 0.0553] | NOISE |
| h2 | 0.0214 | [-0.0180, 0.0573] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.047 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6834 | n/a (beta = 0: served delta is 0) | 0.5972 |
| abs(d h1) <= abs(d h2) | 0.6385 | n/a (beta = 0: served delta is 0) | 0.5736 |
| full chain h0 <= h1 <= h2 | 0.3862 | n/a (beta = 0: served delta is 0) | 0.3075 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5423 | 0.5871 | 0.5676 | 0.3365 |
| expected if the two signs were independent | 0.5033 | 0.5128 | 0.5188 | 0.2800 |

- P(up) unanimity (all three horizons call the same side): 0.8578

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0211 vs 0.0527 (-0.0316): does not beat, noise (boot z -1.69) | 0.0191 vs 0.0799 (-0.0608): does not beat, significantly worse (boot z -2.74) | 0.0309 vs 0.0776 (-0.0467): does not beat, noise (boot z -1.89) |
| logreg_lags | direction/auc | 0.5117 vs 0.5297 (-0.0180): does not beat, noise (boot z -1.85) | 0.5142 vs 0.5412 (-0.0271): does not beat, significantly worse (boot z -2.47) | 0.5207 vs 0.5441 (-0.0234): does not beat, significantly worse (boot z -2.07) |
| logreg_lags | direction/brier | 0.2510 vs 0.2498 (-0.0012): does not beat, noise (DM z -1.52) | 0.2513 vs 0.2496 (-0.0016): does not beat, noise (DM z -1.66) | 0.2504 vs 0.2495 (-0.0009): does not beat, noise (DM z -1.10) |
| logreg_lags | direction/ece_pos | 0.0236 vs 0.0246 (+0.0010): beats, noise (boot z +0.10) | 0.0301 vs 0.0294 (-0.0007): does not beat, noise (boot z -0.06) | 0.0275 vs 0.0312 (+0.0037): beats, noise (boot z +0.48) |
| logreg_lags | direction/acc | 0.5093 vs 0.5148 (-0.0054): does not beat, noise (DM z -0.52) | 0.5076 vs 0.5245 (-0.0169): does not beat, noise (DM z -1.37) | 0.5118 vs 0.5198 (-0.0080): does not beat, noise (DM z -0.60) |
| logreg_lags | direction/bal_acc | 0.5106 vs 0.5231 (-0.0125): does not beat, noise (boot z -1.40) | 0.5095 vs 0.5347 (-0.0252): does not beat, significantly worse (boot z -2.36) | 0.5153 vs 0.5314 (-0.0162): does not beat, noise (boot z -1.39) |
| contrarian | direction/mcc | 0.0211 vs 0.0416 (-0.0204): does not beat, noise (boot z -0.87) | 0.0191 vs 0.0705 (-0.0514): does not beat, significantly worse (boot z -2.03) | 0.0309 vs 0.0775 (-0.0466): does not beat, noise (boot z -1.70) |
| contrarian | direction/auc | 0.5117 vs 0.5233 (-0.0116): does not beat, noise (boot z -0.98) | 0.5142 vs 0.5366 (-0.0224): does not beat, noise (boot z -1.80) | 0.5207 vs 0.5462 (-0.0256): does not beat, noise (boot z -1.90) |
| contrarian | direction/brier | 0.2510 vs 0.2500 (-0.0010): does not beat, noise (DM z -1.17) | 0.2513 vs 0.2499 (-0.0014): does not beat, noise (DM z -1.37) | 0.2504 vs 0.2497 (-0.0007): does not beat, noise (DM z -0.82) |
| contrarian | direction/ece_pos | 0.0236 vs 0.0231 (-0.0005): does not beat, noise (boot z -0.05) | 0.0301 vs 0.0284 (-0.0017): does not beat, noise (boot z -0.16) | 0.0275 vs 0.0274 (-0.0001): does not beat, noise (boot z -0.01) |
| contrarian | direction/acc | 0.5093 vs 0.5089 (+0.0004): beats, noise (DM z +0.03) | 0.5076 vs 0.5205 (-0.0129): does not beat, noise (DM z -0.98) | 0.5118 vs 0.5216 (-0.0098): does not beat, noise (DM z -0.71) |
| contrarian | direction/bal_acc | 0.5106 vs 0.5178 (-0.0073): does not beat, noise (boot z -0.66) | 0.5095 vs 0.5307 (-0.0212): does not beat, noise (boot z -1.78) | 0.5153 vs 0.5325 (-0.0172): does not beat, noise (boot z -1.36) |
| class_prior | direction/mcc | 0.0211 vs 0.0000 (+0.0211): beats, noise (boot z +0.99) | 0.0191 vs 0.0000 (+0.0191): beats, noise (boot z +0.80) | 0.0309 vs 0.0000 (+0.0309): beats, noise (boot z +1.23) |
| class_prior | direction/auc | 0.5117 vs 0.5000 (+0.0117): beats, noise (boot z +0.88) | 0.5142 vs 0.5000 (+0.0142): beats, noise (boot z +0.94) | 0.5207 vs 0.5000 (+0.0207): beats, noise (boot z +1.32) |
| class_prior | direction/brier | 0.2510 vs 0.2502 (-0.0008): does not beat, noise (DM z -0.82) | 0.2513 vs 0.2503 (-0.0010): does not beat, noise (DM z -0.81) | 0.2504 vs 0.2503 (-0.0001): does not beat, noise (DM z -0.07) |
| class_prior | direction/ece_pos | 0.0236 vs 0.0225 (-0.0012): does not beat, noise (boot z -0.12) | 0.0301 vs 0.0268 (-0.0032): does not beat, noise (boot z -0.29) | 0.0275 vs 0.0260 (-0.0014): does not beat, noise (boot z -0.22) |
| class_prior | direction/acc | 0.5093 vs 0.4828 (+0.0265): beats, noise (DM z +1.68) | 0.5076 vs 0.4793 (+0.0283): beats, noise (DM z +1.62) | 0.5118 vs 0.4802 (+0.0316): beats, noise (DM z +1.79) |
| class_prior | direction/bal_acc | 0.5106 vs 0.5000 (+0.0106): beats, noise (boot z +0.99) | 0.5095 vs 0.5000 (+0.0095): beats, noise (boot z +0.80) | 0.5153 vs 0.5000 (+0.0153): beats, noise (boot z +1.23) |
| zero_delta | delta/rmse | 124.92 vs 124.94 (+0.02, +0.01%): beats, noise (DM z +1.27) | 153.35 vs 153.35 (+0.00, +0.00%): does not beat | 177.09 vs 177.09 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 85.92 vs 85.93 (+0.01, +0.01%): beats, noise (DM z +0.74) | 105.70 vs 105.70 (+0.00, +0.00%): does not beat | 122.06 vs 122.06 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 124.92 vs 125.18 (+0.26, +0.21%): beats (DM z +1.99) | 153.35 vs 153.79 (+0.44, +0.29%): beats, noise (DM z +1.84) | 177.09 vs 177.76 (+0.67, +0.38%): beats, noise (DM z +1.84) |
| mean_delta | delta/mae | 85.92 vs 86.21 (+0.29, +0.33%): beats (DM z +2.63) | 105.70 vs 106.28 (+0.58, +0.54%): beats (DM z +2.93) | 122.06 vs 122.89 (+0.84, +0.68%): beats (DM z +2.84) |
| const_var | variance/crps | 63.20 vs 74.59 (+11.40, +15.28%): beats (DM z +25.99) | 77.69 vs 91.38 (+13.70, +14.99%): beats (DM z +20.25) | 89.97 vs 105.35 (+15.38, +14.60%): beats (DM z +18.15) |
| const_var | variance/nll | 6.1747 vs 6.4531 (+0.2784): beats (DM z +6.29) | 6.4103 vs 6.6533 (+0.2430): beats (DM z +3.60) | 6.5475 vs 6.7937 (+0.2462): beats (DM z +3.83) |
| const_var | variance/pit_ks | 0.0460 vs 0.1888 (+0.1428): beats (boot z +20.55) | 0.0363 vs 0.1882 (+0.1519): beats (boot z +16.90) | 0.0478 vs 0.1886 (+0.1408): beats (boot z +15.08) |
| const_var | variance/corr_var_err2_spearman | 0.3119 vs 0.0000 (+0.3119): beats (boot z +12.98) | 0.2996 vs 0.0000 (+0.2996): beats (boot z +11.09) | 0.3022 vs 0.0000 (+0.3022): beats (boot z +10.51) |
| rv_gauss | variance/crps | 63.20 vs 63.20 (+0.01, +0.01%): beats, noise (DM z +0.05) | 77.69 vs 77.78 (+0.09, +0.12%): beats, noise (DM z +0.53) | 89.97 vs 89.80 (-0.16, -0.18%): does not beat, noise (DM z -0.64) |
| rv_gauss | variance/nll | 6.1747 vs 6.2683 (+0.0936): beats (DM z +3.44) | 6.4103 vs 6.5126 (+0.1023): beats (DM z +2.94) | 6.5475 vs 6.6740 (+0.1265): beats (DM z +2.17) |
| rv_gauss | variance/pit_ks | 0.0460 vs 0.0204 (-0.0256): does not beat, significantly worse (boot z -5.10) | 0.0363 vs 0.0247 (-0.0116): does not beat, noise (boot z -1.82) | 0.0478 vs 0.0225 (-0.0253): does not beat, significantly worse (boot z -3.13) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3119 vs 0.2901 (+0.0218): beats (boot z +2.63) | 0.2996 vs 0.2788 (+0.0208): beats (boot z +2.09) | 0.3022 vs 0.2815 (+0.0206): beats, noise (boot z +1.84) |
| har | variance/crps | 63.20 vs 62.79 (-0.41, -0.65%): does not beat, significantly worse (DM z -4.20) | 77.69 vs 77.21 (-0.48, -0.62%): does not beat, significantly worse (DM z -3.55) | 89.97 vs 89.12 (-0.85, -0.95%): does not beat, significantly worse (DM z -4.44) |
| har | variance/nll | 6.1747 vs 6.1923 (+0.0176): beats, noise (DM z +1.12) | 6.4103 vs 6.4195 (+0.0092): beats, noise (DM z +0.56) | 6.5475 vs 6.5682 (+0.0208): beats, noise (DM z +0.64) |
| har | variance/pit_ks | 0.0460 vs 0.0243 (-0.0217): does not beat, significantly worse (boot z -5.80) | 0.0363 vs 0.0277 (-0.0086): does not beat, noise (boot z -1.58) | 0.0478 vs 0.0251 (-0.0227): does not beat, significantly worse (boot z -3.87) |
| har | variance/corr_var_err2_spearman | 0.3119 vs 0.3103 (+0.0016): beats, noise (boot z +0.23) | 0.2996 vs 0.3016 (-0.0020): does not beat, noise (boot z -0.23) | 0.3022 vs 0.3101 (-0.0079): does not beat, noise (boot z -0.82) |

## Backtest (costs included)

- n_trades: 563
- total_return: 0.0011
- sharpe_net: 0.2817
- sharpe_gross: 0.2817
- sortino: 0.3811
- max_drawdown: 0.0526
- hit_rate: 0.5897
- hit_rate_gross: 0.5897
- profit_factor: 1.0028
- avg_hold_bars: 10.7726
- exposure: 0.4085
- turnover: 1135.2617
- fees_paid: 0.0000
- traded_notional: 11353149.7357
- breakeven_cost_bps: 0.0197
- gross_edge_per_trade_bps: 0.0364
- costs_paid: 0.0000
- gross_pnl: 11.1968
- net_pnl: 11.1968

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 31.0879, indicator 66.2686 (clip 20).
Clipped steps over the run: main 2.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.0879 / 20.5848 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3978.0000 / 4192.0000 / 4309.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0531 / 3.9790 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3943.0000 / 4166.0000 / 4276.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.7650 / 19.4153 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3971.0000 / 4181.0000 / 4290.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.4825 / 9.8127 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4805.0000 / 4994.0000 / 5165.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.3527 / 23.3635 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3967.0000 / 4197.0000 / 4299.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.9172 / 17.6794 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4017.0000 / 4209.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 11.4573 / 18.6890 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4179.0000 / 4356.0000 / 4462.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.4086 / 40.7086 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3953.0000 / 4154.0000 / 4285.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 17.7611 / 66.2686 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3978.0000 / 4169.0000 / 4314.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.955 (corr skip/tower=0.230), h1=0.928 (corr skip/tower=0.064), h2=0.955 (corr skip/tower=0.065).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2631, long_above 0.5491, short_below 0.4467, median 0.4965. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.11% | +0.28 | +5.26% | 563 |
| buy and hold | +5.54% | +4.90 | +5.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.18% .. +7.11%) | +0.12% | +0.18 | | |

The random null enters at the strategy's rate (0.0641 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 51% of its seeds on net return, 51% on net Sharpe and 51% on gross return.
