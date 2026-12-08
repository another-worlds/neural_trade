# Evaluation report - dev split - run `20261208T174745Z-e316be94-9e39330b-probe__f-8__s12-dde067`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10875 | 11596 | 12168 |
| n_eff of the scored moves (n scored // bars ahead) | 1087 | 773 | 608 |
| true up-rate | 0.4951 | 0.4972 | 0.5001 |
| calls up (predicted up-rate) | 0.4179 | 0.4413 | 0.4495 |
| accuracy | 0.5280 | 0.5408 | 0.5357 |
| balanced accuracy | 0.5272 | 0.5405 | 0.5358 |
| precision (up) | 0.5276 | 0.5431 | 0.5399 |
| recall / sensitivity (up) | 0.4454 | 0.4820 | 0.4853 |
| specificity (down) | 0.6090 | 0.5990 | 0.5862 |
| F1 (up) | 0.4830 | 0.5107 | 0.5111 |
| MCC | 0.0551 | 0.0815 | 0.0719 |
| AUC | 0.5417 | 0.5544 | 0.5528 |
| AUC unmasked (every bar that moved, no deadband) | 0.5374 | 0.5434 | 0.5464 |
| Brier | 0.2488 | 0.2482 | 0.2484 |
| ECE (positive class) | 0.0110 | 0.0209 | 0.0168 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0049 | 0.0028 | 0.0001 |
| TP / FP / TN / FN | 2398 / 2147 / 3344 / 2986 | 2779 / 2338 / 3492 / 2987 | 2953 / 2517 / 3566 / 3132 |
| Gaussian readout: calls up | 0.3100 | 0.4392 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0394 | 0.0739 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5362 | 0.5440 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2499 | 0.2497 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0191 | 0.0328 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3100 | 0.4392 | 0.3908 |
| Gaussian readout of the raw heads: MCC | 0.0394 | 0.0739 | 0.0448 |
| Gaussian readout of the raw heads: AUC | 0.5362 | 0.5440 | 0.5289 |
| Gaussian readout of the raw heads: Brier | 0.2509 | 0.2501 | 0.2542 |
| Gaussian readout of the raw heads: ECE | 0.0329 | 0.0226 | 0.0484 |

beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 161.19 | 196.79 | 225.48 |
| RMSE ($), raw heads | 162.57 | 198.43 | 229.53 |
| RMSE ($), zero prediction | 161.21 | 196.83 | 225.48 |
| MAE ($), served | 107.17 | 131.40 | 152.61 |
| MAE ($), raw heads | 108.39 | 132.46 | 155.87 |
| MAE ($), zero prediction | 107.19 | 131.49 | 152.61 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0001 | 0.0005 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0170 | -0.0163 | -0.0362 |
| EV, served | 0.0001 | 0.0005 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0135 | -0.0158 | -0.0311 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0257 | 0.0255 | 0.0331 |
| corr, Spearman, raw heads | 0.0513 | 0.0614 | 0.0437 |
| mean predicted ($), served | -0.18 | -0.36 | 0.00 |
| mean predicted ($), raw heads | -9.72 | -4.51 | -16.60 |
| mean realised ($) | -0.20 | -0.33 | -0.49 |
| share predicted up, raw heads | 0.2972 | 0.4335 | 0.3971 |
| share realised up | 0.4961 | 0.4963 | 0.4984 |
| shrink beta (served = beta x raw, fit on cal) | 0.0183 | 0.0805 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.72 | 98.76 | 113.66 |
| CRPSS vs constant variance | 0.0056 | 0.0067 | 0.0082 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0318 | 0.0278 | 0.0267 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0274 | 0.0231 | 0.0220 |
| NLL | 6.4696 | 6.7046 | 6.8326 |
| PIT KS | 0.0882 | 0.0760 | 0.0736 |
| var / err^2 Spearman | 0.3001 | 0.2750 | 0.2659 |
| coverage of the 90% interval | 0.8974 | 0.8990 | 0.9020 |
| width of the 90% interval ($) | 463.83 | 575.98 | 670.60 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0365 | [0.0034, 0.0732] | WORKS |
| h1 | 0.0399 | [0.0060, 0.0758] | WORKS |
| h2 | 0.0491 | [0.0098, 0.0894] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.018 / h1 0.081 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5503 | 0.9054 | 0.5946 |
| abs(d h1) <= abs(d h2) | 0.6818 | n/a (beta = 0: served delta is 0) | 0.5768 |
| full chain h0 <= h1 <= h2 | 0.3237 | n/a (beta = 0: served delta is 0) | 0.3117 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7064 | 0.7233 | 0.6499 | 0.5068 |
| expected if the two signs were independent | 0.5431 | 0.5107 | 0.5143 | 0.3340 |

- P(up) unanimity (all three horizons call the same side): 0.8858

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0551 vs 0.0366 (+0.0186): beats, noise (boot z +1.90) | 0.0815 vs 0.0515 (+0.0300): beats (boot z +2.49) | 0.0719 vs 0.0705 (+0.0014): beats, noise (boot z +0.12) |
| logreg_lags | direction/auc | 0.5417 vs 0.5362 (+0.0054): beats, noise (boot z +1.25) | 0.5544 vs 0.5473 (+0.0070): beats, noise (boot z +1.30) | 0.5528 vs 0.5464 (+0.0065): beats, noise (boot z +1.15) |
| logreg_lags | direction/brier | 0.2488 vs 0.2487 (-0.0001): does not beat, noise (DM z -0.33) | 0.2482 vs 0.2482 (-0.0000): does not beat, noise (DM z -0.09) | 0.2484 vs 0.2483 (-0.0001): does not beat, noise (DM z -0.25) |
| logreg_lags | direction/ece_pos | 0.0110 vs 0.0079 (-0.0032): does not beat, noise (boot z -0.30) | 0.0209 vs 0.0030 (-0.0179): does not beat, noise (boot z -1.51) | 0.0168 vs 0.0092 (-0.0076): does not beat, noise (boot z -1.16) |
| logreg_lags | direction/acc | 0.5280 vs 0.5189 (+0.0091): beats, noise (DM z +1.92) | 0.5408 vs 0.5259 (+0.0149): beats (DM z +2.47) | 0.5357 vs 0.5352 (+0.0006): beats, noise (DM z +0.10) |
| logreg_lags | direction/bal_acc | 0.5272 vs 0.5179 (+0.0093): beats, noise (boot z +1.93) | 0.5405 vs 0.5255 (+0.0150): beats (boot z +2.51) | 0.5358 vs 0.5352 (+0.0006): beats, noise (boot z +0.10) |
| contrarian | direction/mcc | 0.0551 vs 0.0290 (+0.0261): beats, noise (boot z +1.26) | 0.0815 vs 0.0274 (+0.0541): beats (boot z +2.65) | 0.0719 vs 0.0512 (+0.0207): beats, noise (boot z +1.11) |
| contrarian | direction/auc | 0.5417 vs 0.5276 (+0.0141): beats, noise (boot z +1.18) | 0.5544 vs 0.5296 (+0.0248): beats (boot z +2.12) | 0.5528 vs 0.5395 (+0.0133): beats, noise (boot z +1.27) |
| contrarian | direction/brier | 0.2488 vs 0.2492 (+0.0004): beats, noise (DM z +0.93) | 0.2482 vs 0.2490 (+0.0008): beats, noise (DM z +1.53) | 0.2484 vs 0.2486 (+0.0002): beats, noise (DM z +0.40) |
| contrarian | direction/ece_pos | 0.0110 vs 0.0040 (-0.0070): does not beat, noise (boot z -0.78) | 0.0209 vs 0.0101 (-0.0109): does not beat, noise (boot z -0.76) | 0.0168 vs 0.0046 (-0.0121): does not beat, noise (boot z -1.17) |
| contrarian | direction/acc | 0.5280 vs 0.5153 (+0.0127): beats, noise (DM z +1.31) | 0.5408 vs 0.5140 (+0.0268): beats (DM z +2.70) | 0.5357 vs 0.5255 (+0.0103): beats, noise (DM z +1.09) |
| contrarian | direction/bal_acc | 0.5272 vs 0.5139 (+0.0133): beats, noise (boot z +1.31) | 0.5405 vs 0.5135 (+0.0270): beats (boot z +2.66) | 0.5358 vs 0.5255 (+0.0103): beats, noise (boot z +1.10) |
| class_prior | direction/mcc | 0.0551 vs 0.0000 (+0.0551): beats (boot z +2.47) | 0.0815 vs 0.0000 (+0.0815): beats (boot z +3.10) | 0.0719 vs 0.0000 (+0.0719): beats (boot z +2.54) |
| class_prior | direction/auc | 0.5417 vs 0.5000 (+0.0417): beats (boot z +3.21) | 0.5544 vs 0.5000 (+0.0544): beats (boot z +3.48) | 0.5528 vs 0.5000 (+0.0528): beats (boot z +3.06) |
| class_prior | direction/brier | 0.2488 vs 0.2500 (+0.0012): beats (DM z +2.45) | 0.2482 vs 0.2500 (+0.0018): beats (DM z +2.81) | 0.2484 vs 0.2500 (+0.0016): beats (DM z +2.54) |
| class_prior | direction/ece_pos | 0.0110 vs 0.0004 (-0.0106): does not beat, noise (boot z -1.27) | 0.0209 vs 0.0013 (-0.0196): does not beat, noise (boot z -1.62) | 0.0168 vs 0.0017 (-0.0151): does not beat, noise (boot z -1.32) |
| class_prior | direction/acc | 0.5280 vs 0.5049 (+0.0231): beats, noise (DM z +1.55) | 0.5408 vs 0.5028 (+0.0380): beats (DM z +2.15) | 0.5357 vs 0.4999 (+0.0358): beats, noise (DM z +1.82) |
| class_prior | direction/bal_acc | 0.5272 vs 0.5000 (+0.0272): beats (boot z +2.48) | 0.5405 vs 0.5000 (+0.0405): beats (boot z +3.11) | 0.5358 vs 0.5000 (+0.0358): beats (boot z +2.54) |
| zero_delta | delta/rmse | 161.19 vs 161.21 (+0.01, +0.01%): beats, noise (DM z +1.09) | 196.79 vs 196.83 (+0.05, +0.02%): beats, noise (DM z +0.75) | 225.48 vs 225.48 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 107.17 vs 107.19 (+0.02, +0.02%): beats (DM z +2.32) | 131.40 vs 131.49 (+0.09, +0.07%): beats, noise (DM z +1.73) | 152.61 vs 152.61 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 161.19 vs 161.23 (+0.03, +0.02%): beats, noise (DM z +0.51) | 196.79 vs 196.88 (+0.09, +0.05%): beats, noise (DM z +0.62) | 225.48 vs 225.55 (+0.07, +0.03%): beats, noise (DM z +0.34) |
| mean_delta | delta/mae | 107.17 vs 107.20 (+0.03, +0.03%): beats, noise (DM z +0.50) | 131.40 vs 131.52 (+0.12, +0.09%): beats, noise (DM z +1.02) | 152.61 vs 152.67 (+0.06, +0.04%): beats, noise (DM z +0.38) |
| const_var | variance/crps | 80.72 vs 81.17 (+0.45, +0.56%): beats, noise (DM z +1.78) | 98.76 vs 99.43 (+0.66, +0.67%): beats, noise (DM z +1.68) | 113.66 vs 114.59 (+0.94, +0.82%): beats (DM z +2.03) |
| const_var | variance/nll | 6.4696 vs 6.5025 (+0.0329): beats (DM z +2.59) | 6.7046 vs 6.7024 (-0.0022): does not beat, noise (DM z -0.08) | 6.8326 vs 6.8381 (+0.0055): beats, noise (DM z +0.18) |
| const_var | variance/pit_ks | 0.0882 vs 0.0728 (-0.0153): does not beat, noise (boot z -1.88) | 0.0760 vs 0.0729 (-0.0031): does not beat, noise (boot z -0.29) | 0.0736 vs 0.0670 (-0.0066): does not beat, noise (boot z -0.55) |
| const_var | variance/corr_var_err2_spearman | 0.3001 vs 0.0000 (+0.3001): beats (boot z +11.27) | 0.2750 vs 0.0000 (+0.2750): beats (boot z +9.44) | 0.2659 vs 0.0000 (+0.2659): beats (boot z +8.55) |
| rv_gauss | variance/crps | 80.72 vs 78.95 (-1.77, -2.24%): does not beat, significantly worse (DM z -6.77) | 98.76 vs 97.13 (-1.64, -1.68%): does not beat, significantly worse (DM z -4.88) | 113.66 vs 112.07 (-1.59, -1.42%): does not beat, significantly worse (DM z -3.72) |
| rv_gauss | variance/nll | 6.4696 vs 6.6325 (+0.1629): beats, noise (DM z +1.93) | 6.7046 vs 6.8984 (+0.1938): beats, noise (DM z +1.93) | 6.8326 vs 7.0799 (+0.2474): beats, noise (DM z +1.79) |
| rv_gauss | variance/pit_ks | 0.0882 vs 0.0226 (-0.0656): does not beat, significantly worse (boot z -9.12) | 0.0760 vs 0.0235 (-0.0525): does not beat, significantly worse (boot z -6.37) | 0.0736 vs 0.0252 (-0.0483): does not beat, significantly worse (boot z -4.72) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3001 vs 0.3097 (-0.0096): does not beat, noise (boot z -1.21) | 0.2750 vs 0.2883 (-0.0133): does not beat, noise (boot z -1.29) | 0.2659 vs 0.2982 (-0.0322): does not beat, significantly worse (boot z -2.37) |
| har | variance/crps | 80.72 vs 78.59 (-2.13, -2.71%): does not beat, significantly worse (DM z -8.90) | 98.76 vs 96.66 (-2.10, -2.18%): does not beat, significantly worse (DM z -6.93) | 113.66 vs 111.54 (-2.12, -1.90%): does not beat, significantly worse (DM z -5.52) |
| har | variance/nll | 6.4696 vs 6.5944 (+0.1248): beats, noise (DM z +1.45) | 6.7046 vs 6.8604 (+0.1559): beats, noise (DM z +1.49) | 6.8326 vs 7.0353 (+0.2028): beats, noise (DM z +1.46) |
| har | variance/pit_ks | 0.0882 vs 0.0166 (-0.0716): does not beat, significantly worse (boot z -14.08) | 0.0760 vs 0.0160 (-0.0599): does not beat, significantly worse (boot z -11.08) | 0.0736 vs 0.0159 (-0.0577): does not beat, significantly worse (boot z -7.27) |
| har | variance/corr_var_err2_spearman | 0.3001 vs 0.3117 (-0.0116): does not beat, noise (boot z -1.33) | 0.2750 vs 0.2856 (-0.0106): does not beat, noise (boot z -1.00) | 0.2659 vs 0.2930 (-0.0271): does not beat, noise (boot z -1.90) |

## Backtest (costs included)

- n_trades: 364
- total_return: -0.0294
- sharpe_net: -2.8775
- sharpe_gross: -2.8775
- sortino: -3.8803
- max_drawdown: 0.0686
- hit_rate: 0.5385
- hit_rate_gross: 0.5385
- profit_factor: 0.9248
- avg_hold_bars: 12.9808
- exposure: 0.3182
- turnover: 725.1973
- fees_paid: 0.0000
- traded_notional: 7252014.9470
- breakeven_cost_bps: -0.8100
- gross_edge_per_trade_bps: -0.7797
- costs_paid: 0.0000
- gross_pnl: -293.6939
- net_pnl: -293.6939

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 131.8233, indicator 174.8149 (clip 20).
Clipped steps over the run: main 7.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 81.3160 / 26.9287 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3150.0000 / 3478.0000 / 3661.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.7787 / 10.9653 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3131.0000 / 3454.0000 / 3682.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 12.3317 / 26.7685 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3179.0000 / 3509.0000 / 3700.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.8135 / 13.6740 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3782.0000 / 4197.0000 / 4455.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.0070 / 20.3035 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3126.0000 / 3468.0000 / 3695.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 62.0731 / 174.8149 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3157.0000 / 3401.0000 / 3619.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.0195 / 56.6575 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3276.0000 / 3621.0000 / 3798.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 131.8233 / 166.5815 | 3.0000 / 8.0000 | 7.0% / 18.6% | 0.0000 | 3180.0000 / 3463.0000 / 3696.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.888 (corr skip/tower=0.460), h1=0.915 (corr skip/tower=0.240), h2=0.833 (corr skip/tower=0.555).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-15T13:35:00 .. 2026-03-25T21:05:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.249, long_above 0.5298, short_below 0.4732, median 0.4971. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -2.94% | -2.88 | +6.86% | 364 |
| buy and hold | -0.69% | -0.23 | +11.27% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.08% .. +9.10%) | +0.18% | +0.23 | | |

The random null enters at the strategy's rate (0.0360 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 27% of its seeds on net return, 29% on net Sharpe and 27% on gross return.
