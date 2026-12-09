# Evaluation report - dev split - run `20261208T200506Z-1ba20f8e-d6cbbe7d-train90__f-8__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.5088 | 0.5558 | 0.6152 |
| accuracy | 0.5207 | 0.5244 | 0.5221 |
| balanced accuracy | 0.5207 | 0.5239 | 0.5216 |
| precision (up) | 0.5198 | 0.5256 | 0.5197 |
| recall / sensitivity (up) | 0.5296 | 0.5795 | 0.6366 |
| specificity (down) | 0.5118 | 0.4683 | 0.4065 |
| F1 (up) | 0.5246 | 0.5513 | 0.5722 |
| MCC | 0.0414 | 0.0482 | 0.0443 |
| AUC | 0.5271 | 0.5417 | 0.5429 |
| AUC unmasked (every bar that moved, no deadband) | 0.5247 | 0.5329 | 0.5355 |
| Brier | 0.2494 | 0.2486 | 0.2485 |
| ECE (positive class) | 0.0049 | 0.0041 | 0.0049 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2921 / 2699 / 2830 / 2595 | 3414 / 3081 / 2714 / 2477 | 3921 / 3624 / 2482 / 2238 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7515 | 0.6725 | 0.5454 |
| Gaussian readout of the raw heads: MCC | 0.0331 | 0.0402 | 0.0419 |
| Gaussian readout of the raw heads: AUC | 0.5226 | 0.5355 | 0.5375 |
| Gaussian readout of the raw heads: Brier | 0.2498 | 0.2488 | 0.2490 |
| Gaussian readout of the raw heads: ECE | 0.0178 | 0.0099 | 0.0100 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.33 | 188.86 | 216.76 |
| RMSE ($), raw heads | 155.70 | 189.22 | 217.23 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.76 | 132.39 | 153.19 |
| MAE ($), raw heads | 108.70 | 132.21 | 153.05 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0047 | -0.0038 | -0.0043 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0031 | -0.0030 | -0.0042 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0030 | 0.0214 | 0.0188 |
| corr, Spearman, raw heads | 0.0314 | 0.0414 | 0.0434 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 5.33 | 4.06 | 1.09 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.7476 | 0.6676 | 0.5333 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.20 | 97.93 | 112.93 |
| CRPSS vs constant variance | 0.0398 | 0.0368 | 0.0342 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0542 | 0.0512 | 0.0510 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0499 | 0.0465 | 0.0465 |
| NLL | 6.3802 | 6.5927 | 6.7337 |
| PIT KS | 0.0642 | 0.0606 | 0.0677 |
| var / err^2 Spearman | 0.3176 | 0.2879 | 0.2879 |
| coverage of the 90% interval | 0.9018 | 0.9036 | 0.9053 |
| width of the 90% interval ($) | 474.23 | 587.07 | 685.41 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0199 | [-0.0048, 0.0445] | NOISE |
| h1 | 0.0569 | [0.0172, 0.0904] | WORKS |
| h2 | 0.0667 | [0.0266, 0.1042] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6705 | n/a (beta = 0: served delta is 0) | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.6245 | n/a (beta = 0: served delta is 0) | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.3903 | n/a (beta = 0: served delta is 0) | 0.3171 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6554 | 0.7744 | 0.7709 | 0.5159 |
| expected if the two signs were independent | 0.4970 | 0.5154 | 0.5071 | 0.2933 |

- P(up) unanimity (all three horizons call the same side): 0.8111

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0414 vs 0.0302 (+0.0112): beats, noise (boot z +1.42) | 0.0482 vs 0.0451 (+0.0031): beats, noise (boot z +0.34) | 0.0443 vs 0.0481 (-0.0038): does not beat, noise (boot z -0.36) |
| logreg_lags | direction/auc | 0.5271 vs 0.5267 (+0.0004): beats, noise (boot z +0.13) | 0.5417 vs 0.5411 (+0.0006): beats, noise (boot z +0.19) | 0.5429 vs 0.5429 (+0.0000): beats, noise (boot z +0.01) |
| logreg_lags | direction/brier | 0.2494 vs 0.2494 (+0.0000): beats, noise (DM z +0.16) | 0.2486 vs 0.2489 (+0.0003): beats, noise (DM z +1.04) | 0.2485 vs 0.2487 (+0.0002): beats, noise (DM z +0.64) |
| logreg_lags | direction/ece_pos | 0.0049 vs 0.0026 (-0.0023): does not beat, noise (boot z -0.46) | 0.0041 vs 0.0087 (+0.0046): beats, noise (boot z +0.96) | 0.0049 vs 0.0089 (+0.0040): beats, noise (boot z +0.75) |
| logreg_lags | direction/acc | 0.5207 vs 0.5149 (+0.0058): beats, noise (DM z +1.15) | 0.5244 vs 0.5222 (+0.0022): beats, noise (DM z +0.42) | 0.5221 vs 0.5241 (-0.0020): does not beat, noise (DM z -0.30) |
| logreg_lags | direction/bal_acc | 0.5207 vs 0.5148 (+0.0059): beats, noise (boot z +1.51) | 0.5239 vs 0.5225 (+0.0015): beats, noise (boot z +0.32) | 0.5216 vs 0.5241 (-0.0025): does not beat, noise (boot z -0.48) |
| contrarian | direction/mcc | 0.0414 vs 0.0178 (+0.0236): beats, noise (boot z +1.34) | 0.0482 vs 0.0153 (+0.0328): beats, noise (boot z +1.74) | 0.0443 vs 0.0307 (+0.0136): beats, noise (boot z +0.68) |
| contrarian | direction/auc | 0.5271 vs 0.5233 (+0.0038): beats, noise (boot z +0.35) | 0.5417 vs 0.5236 (+0.0181): beats, noise (boot z +1.66) | 0.5429 vs 0.5263 (+0.0167): beats, noise (boot z +1.60) |
| contrarian | direction/brier | 0.2494 vs 0.2496 (+0.0002): beats, noise (DM z +0.66) | 0.2486 vs 0.2494 (+0.0008): beats, noise (DM z +1.74) | 0.2485 vs 0.2493 (+0.0008): beats, noise (DM z +1.73) |
| contrarian | direction/ece_pos | 0.0049 vs 0.0028 (-0.0021): does not beat, noise (boot z -0.34) | 0.0041 vs 0.0048 (+0.0008): beats, noise (boot z +0.11) | 0.0049 vs 0.0019 (-0.0030): does not beat, noise (boot z -0.44) |
| contrarian | direction/acc | 0.5207 vs 0.5086 (+0.0120): beats, noise (DM z +1.21) | 0.5244 vs 0.5074 (+0.0170): beats, noise (DM z +1.69) | 0.5221 vs 0.5154 (+0.0067): beats, noise (DM z +0.63) |
| contrarian | direction/bal_acc | 0.5207 vs 0.5085 (+0.0122): beats, noise (boot z +1.43) | 0.5239 vs 0.5076 (+0.0163): beats, noise (boot z +1.73) | 0.5216 vs 0.5153 (+0.0062): beats, noise (boot z +0.63) |
| class_prior | direction/mcc | 0.0414 vs 0.0000 (+0.0414): beats (boot z +2.59) | 0.0482 vs 0.0000 (+0.0482): beats (boot z +2.04) | 0.0443 vs 0.0000 (+0.0443): beats, noise (boot z +1.70) |
| class_prior | direction/auc | 0.5271 vs 0.5000 (+0.0271): beats (boot z +2.76) | 0.5417 vs 0.5000 (+0.0417): beats (boot z +2.89) | 0.5429 vs 0.5000 (+0.0429): beats (boot z +2.66) |
| class_prior | direction/brier | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +1.52) | 0.2486 vs 0.2500 (+0.0014): beats (DM z +2.18) | 0.2485 vs 0.2500 (+0.0015): beats (DM z +2.20) |
| class_prior | direction/ece_pos | 0.0049 vs 0.0026 (-0.0022): does not beat, noise (boot z -0.37) | 0.0041 vs 0.0047 (+0.0006): beats, noise (boot z +0.09) | 0.0049 vs 0.0012 (-0.0037): does not beat, noise (boot z -0.50) |
| class_prior | direction/acc | 0.5207 vs 0.5006 (+0.0201): beats, noise (DM z +1.27) | 0.5244 vs 0.4959 (+0.0285): beats, noise (DM z +1.38) | 0.5221 vs 0.5022 (+0.0199): beats, noise (DM z +1.19) |
| class_prior | direction/bal_acc | 0.5207 vs 0.5000 (+0.0207): beats (boot z +2.59) | 0.5239 vs 0.5000 (+0.0239): beats (boot z +2.04) | 0.5216 vs 0.5000 (+0.0216): beats, noise (boot z +1.69) |
| zero_delta | delta/rmse | 155.33 vs 155.33 (+0.00, +0.00%): does not beat | 188.86 vs 188.86 (+0.00, +0.00%): does not beat | 216.76 vs 216.76 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 108.76 vs 108.76 (+0.00, +0.00%): does not beat | 132.39 vs 132.39 (+0.00, +0.00%): does not beat | 153.19 vs 153.19 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 155.33 vs 155.33 (+0.00, +0.00%): beats, noise (DM z +0.02) | 188.86 vs 188.87 (+0.00, +0.00%): beats, noise (DM z +0.01) | 216.76 vs 216.76 (+0.00, +0.00%): beats, noise (DM z +0.01) |
| mean_delta | delta/mae | 108.76 vs 108.78 (+0.01, +0.01%): beats, noise (DM z +0.29) | 132.39 vs 132.44 (+0.05, +0.03%): beats, noise (DM z +0.66) | 153.19 vs 153.27 (+0.08, +0.05%): beats, noise (DM z +0.74) |
| const_var | variance/crps | 80.20 vs 83.52 (+3.32, +3.98%): beats (DM z +11.77) | 97.93 vs 101.67 (+3.74, +3.68%): beats (DM z +9.12) | 112.93 vs 116.93 (+4.00, +3.42%): beats (DM z +7.22) |
| const_var | variance/nll | 6.3802 vs 6.4845 (+0.1044): beats (DM z +7.48) | 6.5927 vs 6.6808 (+0.0881): beats (DM z +4.44) | 6.7337 vs 6.8209 (+0.0872): beats (DM z +3.90) |
| const_var | variance/pit_ks | 0.0642 vs 0.0965 (+0.0323): beats (boot z +4.90) | 0.0606 vs 0.0943 (+0.0337): beats (boot z +4.63) | 0.0677 vs 0.0944 (+0.0268): beats (boot z +2.79) |
| const_var | variance/corr_var_err2_spearman | 0.3176 vs 0.0000 (+0.3176): beats (boot z +12.00) | 0.2879 vs 0.0000 (+0.2879): beats (boot z +10.32) | 0.2879 vs 0.0000 (+0.2879): beats (boot z +9.93) |
| rv_gauss | variance/crps | 80.20 vs 79.35 (-0.84, -1.06%): does not beat, significantly worse (DM z -4.10) | 97.93 vs 96.94 (-0.99, -1.02%): does not beat, significantly worse (DM z -3.45) | 112.93 vs 111.50 (-1.43, -1.29%): does not beat, significantly worse (DM z -3.97) |
| rv_gauss | variance/nll | 6.3802 vs 6.4555 (+0.0754): beats (DM z +2.50) | 6.5927 vs 6.6668 (+0.0742): beats (DM z +2.28) | 6.7337 vs 6.8028 (+0.0690): beats, noise (DM z +1.88) |
| rv_gauss | variance/pit_ks | 0.0642 vs 0.0231 (-0.0411): does not beat, significantly worse (boot z -5.63) | 0.0606 vs 0.0246 (-0.0360): does not beat, significantly worse (boot z -4.45) | 0.0677 vs 0.0249 (-0.0428): does not beat, significantly worse (boot z -4.24) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3176 vs 0.3149 (+0.0027): beats, noise (boot z +0.30) | 0.2879 vs 0.2873 (+0.0006): beats, noise (boot z +0.06) | 0.2879 vs 0.2917 (-0.0038): does not beat, noise (boot z -0.34) |
| har | variance/crps | 80.20 vs 78.99 (-1.21, -1.53%): does not beat, significantly worse (DM z -6.67) | 97.93 vs 96.47 (-1.46, -1.52%): does not beat, significantly worse (DM z -5.79) | 112.93 vs 110.97 (-1.96, -1.77%): does not beat, significantly worse (DM z -5.95) |
| har | variance/nll | 6.3802 vs 6.4020 (+0.0218): beats, noise (DM z +0.96) | 6.5927 vs 6.6089 (+0.0162): beats, noise (DM z +0.70) | 6.7337 vs 6.7439 (+0.0102): beats, noise (DM z +0.41) |
| har | variance/pit_ks | 0.0642 vs 0.0172 (-0.0470): does not beat, significantly worse (boot z -8.29) | 0.0606 vs 0.0158 (-0.0447): does not beat, significantly worse (boot z -7.36) | 0.0677 vs 0.0166 (-0.0510): does not beat, significantly worse (boot z -5.93) |
| har | variance/corr_var_err2_spearman | 0.3176 vs 0.3264 (-0.0088): does not beat, noise (boot z -1.10) | 0.2879 vs 0.2969 (-0.0089): does not beat, noise (boot z -0.91) | 0.2879 vs 0.2963 (-0.0084): does not beat, noise (boot z -0.77) |

## Backtest (costs included)

- n_trades: 611
- total_return: 0.0735
- sharpe_net: 6.7879
- sharpe_gross: 6.7879
- sortino: 9.5106
- max_drawdown: 0.0345
- hit_rate: 0.6219
- hit_rate_gross: 0.6219
- profit_factor: 1.1313
- avg_hold_bars: 9.6645
- exposure: 0.3976
- turnover: 1267.2320
- fees_paid: 0.0000
- traded_notional: 12671860.6639
- breakeven_cost_bps: 1.1602
- gross_edge_per_trade_bps: 1.1925
- costs_paid: 0.0000
- gross_pnl: 735.0981
- net_pnl: 735.0981

## Training health

7 epoch(s). Pre-clip gradient norm maximum over the run: main 243.7254, indicator 191.0069 (clip 20).
Clipped steps over the run: main 21.0000, indicator 42.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.0265 / 8.3608 | 1.0000 / 0.0000 | 0.8% / 0.0% | 0.0000 | 8752.0000 / 9580.0000 / 10026.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.1416 / 4.8350 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 9523.0000 / 10252.0000 / 10695.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.8386 / 22.0065 | 0.0000 / 1.0000 | 0.0% / 0.8% | 0.0000 | 9193.0000 / 9924.0000 / 10453.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 118.8836 / 171.8976 | 3.0000 / 7.0000 | 2.4% / 5.5% | 0.0000 | 8835.0000 / 9456.0000 / 9991.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 30.1214 / 74.8333 | 1.0000 / 8.0000 | 0.8% / 6.3% | 0.0000 | 9520.0000 / 10321.0000 / 10880.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 243.7254 / 191.0069 | 9.0000 / 14.0000 | 7.1% / 11.0% | 0.0000 | 9443.0000 / 10263.0000 / 10759.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 40.5556 / 134.7029 | 7.0000 / 12.0000 | 5.5% / 9.4% | 0.0000 | 8791.0000 / 9516.0000 / 10036.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.989 (corr skip/tower=-0.088), h1=0.988 (corr skip/tower=-0.253), h2=0.992 (corr skip/tower=-0.265).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7836, long_above 0.5315, short_below 0.4790, median 0.5023. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +7.35% | +6.79 | +3.45% | 611 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.66% .. +9.28%) | +0.22% | +0.28 | | |

The random null enters at the strategy's rate (0.0683 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 89% of its seeds on net return, 84% on net Sharpe and 89% on gross return.
