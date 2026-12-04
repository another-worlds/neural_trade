# Evaluation report - dev split - run `20261204T083819Z-ff914f88-dirty-7bb0fc03-default__f-2__s12-7fde53`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 4965 | 5381 | 5650 |
| n_eff of the scored moves (n scored // bars ahead) | 496 | 358 | 282 |
| true up-rate | 0.4634 | 0.4620 | 0.4664 |
| calls up (predicted up-rate) | 0.7488 | 0.8045 | 0.8154 |
| accuracy | 0.4757 | 0.4679 | 0.4804 |
| balanced accuracy | 0.4939 | 0.4910 | 0.5016 |
| precision (up) | 0.4594 | 0.4565 | 0.4673 |
| recall / sensitivity (up) | 0.7423 | 0.7949 | 0.8171 |
| specificity (down) | 0.2455 | 0.1872 | 0.1861 |
| F1 (up) | 0.5675 | 0.5799 | 0.5946 |
| MCC | -0.0140 | -0.0225 | 0.0040 |
| AUC | 0.4990 | 0.4966 | 0.5047 |
| AUC unmasked (every bar that moved, no deadband) | 0.5008 | 0.4963 | 0.5061 |
| Brier | 0.2503 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0400 | 0.0380 | 0.0336 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0366 | 0.0380 | 0.0336 |
| TP / FP / TN / FN | 1708 / 2010 / 654 / 593 | 1976 / 2353 / 542 / 510 | 2153 / 2454 / 561 / 482 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.9196 | 0.9569 | 0.9290 |
| Gaussian readout of the raw heads: MCC | 0.0236 | -0.0382 | -0.0691 |
| Gaussian readout of the raw heads: AUC | 0.4988 | 0.5038 | 0.5114 |
| Gaussian readout of the raw heads: Brier | 0.2539 | 0.2547 | 0.2563 |
| Gaussian readout of the raw heads: ECE | 0.0679 | 0.0811 | 0.0978 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 219.46 | 270.05 | 317.32 |
| RMSE ($), raw heads | 220.24 | 271.65 | 320.20 |
| RMSE ($), zero prediction | 219.46 | 270.05 | 317.32 |
| MAE ($), served | 149.54 | 182.77 | 213.96 |
| MAE ($), raw heads | 150.43 | 184.17 | 216.52 |
| MAE ($), zero prediction | 149.54 | 182.77 | 213.96 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0071 | -0.0119 | -0.0182 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0003 | -0.0028 | -0.0046 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0092 | -0.0350 | -0.0438 |
| corr, Spearman, raw heads | 0.0066 | -0.0001 | 0.0336 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 10.13 | 14.22 | 21.26 |
| mean realised ($) | -10.99 | -16.34 | -21.63 |
| share predicted up, raw heads | 0.9339 | 0.9616 | 0.9399 |
| share realised up | 0.4823 | 0.4779 | 0.4780 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 109.25 | 134.31 | 157.84 |
| CRPSS vs constant variance | 0.0458 | 0.0413 | 0.0382 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0424 | 0.0365 | 0.0308 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0522 | 0.0494 | 0.0493 |
| NLL | 6.6664 | 6.9083 | 7.0755 |
| PIT KS | 0.0429 | 0.0327 | 0.0370 |
| var / err^2 Spearman | 0.4741 | 0.4560 | 0.4529 |
| coverage of the 90% interval | 0.9232 | 0.9279 | 0.9250 |
| width of the 90% interval ($) | 733.91 | 910.25 | 1047.26 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0073 | [-0.0565, 0.0571] | NOISE |
| h1 | 0.0037 | [-0.0580, 0.0579] | NOISE |
| h2 | -0.0199 | [-0.0773, 0.0352] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7116 | n/a (beta = 0: served delta is 0) | 0.6074 |
| abs(d h1) <= abs(d h2) | 0.8590 | n/a (beta = 0: served delta is 0) | 0.5966 |
| full chain h0 <= h1 <= h2 | 0.6096 | n/a (beta = 0: served delta is 0) | 0.3308 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7872 | 0.8324 | 0.8393 | 0.7273 |
| expected if the two signs were independent | 0.7478 | 0.8045 | 0.7937 | 0.6841 |

- P(up) unanimity (all three horizons call the same side): 0.8888

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0140 vs -0.0196 (+0.0056): beats, noise (boot z +0.18) | -0.0225 vs -0.0258 (+0.0033): beats, noise (boot z +0.09) | 0.0040 vs -0.0067 (+0.0107): beats, noise (boot z +0.27) |
| logreg_lags | direction/auc | 0.4990 vs 0.4973 (+0.0017): beats, noise (boot z +0.21) | 0.4966 vs 0.4916 (+0.0050): beats, noise (boot z +0.52) | 0.5047 vs 0.4990 (+0.0057): beats, noise (boot z +0.45) |
| logreg_lags | direction/brier | 0.2503 vs 0.2518 (+0.0015): beats, noise (DM z +1.17) | 0.2500 vs 0.2515 (+0.0015): beats, noise (DM z +1.25) | 0.2500 vs 0.2514 (+0.0014): beats, noise (DM z +1.46) |
| logreg_lags | direction/ece_pos | 0.0400 vs 0.0398 (-0.0002): does not beat, noise (boot z -0.01) | 0.0380 vs 0.0413 (+0.0033): beats, noise (boot z +0.28) | 0.0336 vs 0.0389 (+0.0053): beats, noise (boot z +0.66) |
| logreg_lags | direction/acc | 0.4757 vs 0.4959 (-0.0201): does not beat, noise (DM z -1.07) | 0.4679 vs 0.4912 (-0.0232): does not beat, noise (DM z -1.06) | 0.4804 vs 0.4966 (-0.0163): does not beat, noise (DM z -0.73) |
| logreg_lags | direction/bal_acc | 0.4939 vs 0.4903 (+0.0036): beats, noise (boot z +0.24) | 0.4910 vs 0.4871 (+0.0039): beats, noise (boot z +0.23) | 0.5016 vs 0.4966 (+0.0049): beats, noise (boot z +0.28) |
| contrarian | direction/mcc | -0.0140 vs -0.0235 (+0.0095): beats, noise (boot z +0.32) | -0.0225 vs 0.0009 (-0.0234): does not beat, noise (boot z -0.71) | 0.0040 vs 0.0245 (-0.0204): does not beat, noise (boot z -0.57) |
| contrarian | direction/auc | 0.4990 vs 0.4998 (-0.0008): does not beat, noise (boot z -0.10) | 0.4966 vs 0.4962 (+0.0003): beats, noise (boot z +0.04) | 0.5047 vs 0.5111 (-0.0064): does not beat, noise (boot z -0.43) |
| contrarian | direction/brier | 0.2503 vs 0.2513 (+0.0010): beats, noise (DM z +0.98) | 0.2500 vs 0.2511 (+0.0011): beats, noise (DM z +1.02) | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +0.70) |
| contrarian | direction/ece_pos | 0.0400 vs 0.0407 (+0.0007): beats, noise (boot z +0.06) | 0.0380 vs 0.0412 (+0.0032): beats, noise (boot z +0.41) | 0.0336 vs 0.0370 (+0.0033): beats, noise (boot z +0.56) |
| contrarian | direction/acc | 0.4757 vs 0.4931 (-0.0173): does not beat, noise (DM z -0.98) | 0.4679 vs 0.5016 (-0.0336): does not beat, noise (DM z -1.62) | 0.4804 vs 0.5080 (-0.0276): does not beat, noise (DM z -1.38) |
| contrarian | direction/bal_acc | 0.4939 vs 0.4883 (+0.0056): beats, noise (boot z +0.40) | 0.4910 vs 0.5004 (-0.0094): does not beat, noise (boot z -0.60) | 0.5016 vs 0.5122 (-0.0106): does not beat, noise (boot z -0.64) |
| class_prior | direction/mcc | -0.0140 vs 0.0000 (-0.0140): does not beat, noise (boot z -0.49) | -0.0225 vs 0.0000 (-0.0225): does not beat, noise (boot z -0.78) | 0.0040 vs 0.0000 (+0.0040): beats, noise (boot z +0.12) |
| class_prior | direction/auc | 0.4990 vs 0.5000 (-0.0010): does not beat, noise (boot z -0.05) | 0.4966 vs 0.5000 (-0.0034): does not beat, noise (boot z -0.18) | 0.5047 vs 0.5000 (+0.0047): beats, noise (boot z +0.21) |
| class_prior | direction/brier | 0.2503 vs 0.2496 (-0.0007): does not beat, noise (DM z -1.67) | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -1.70) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +1.42) |
| class_prior | direction/ece_pos | 0.0400 vs 0.0309 (-0.0091): does not beat, noise (boot z -1.84) | 0.0380 vs 0.0359 (-0.0021): does not beat, noise (boot z -0.38) | 0.0336 vs 0.0346 (+0.0009): beats, noise (boot z +0.19) |
| class_prior | direction/acc | 0.4757 vs 0.5366 (-0.0608): does not beat, noise (DM z -1.91) | 0.4679 vs 0.5380 (-0.0701): does not beat, noise (DM z -1.87) | 0.4804 vs 0.4664 (+0.0140): beats, noise (DM z +0.91) |
| class_prior | direction/bal_acc | 0.4939 vs 0.5000 (-0.0061): does not beat, noise (boot z -0.49) | 0.4910 vs 0.5000 (-0.0090): does not beat, noise (boot z -0.78) | 0.5016 vs 0.5000 (+0.0016): beats, noise (boot z +0.12) |
| zero_delta | delta/rmse | 219.46 vs 219.46 (+0.00, +0.00%): does not beat | 270.05 vs 270.05 (+0.00, +0.00%): does not beat | 317.32 vs 317.32 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 149.54 vs 149.54 (+0.00, +0.00%): does not beat | 182.77 vs 182.77 (+0.00, +0.00%): does not beat | 213.96 vs 213.96 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 219.46 vs 219.53 (+0.07, +0.03%): beats, noise (DM z +1.51) | 270.05 vs 270.18 (+0.13, +0.05%): beats, noise (DM z +1.50) | 317.32 vs 317.51 (+0.19, +0.06%): beats, noise (DM z +1.50) |
| mean_delta | delta/mae | 149.54 vs 149.59 (+0.05, +0.03%): beats, noise (DM z +1.28) | 182.77 vs 182.86 (+0.10, +0.05%): beats, noise (DM z +1.35) | 213.96 vs 214.09 (+0.13, +0.06%): beats, noise (DM z +1.20) |
| const_var | variance/crps | 109.25 vs 114.49 (+5.24, +4.58%): beats (DM z +11.51) | 134.31 vs 140.10 (+5.79, +4.13%): beats (DM z +7.91) | 157.84 vs 164.11 (+6.27, +3.82%): beats (DM z +6.84) |
| const_var | variance/nll | 6.6664 vs 6.8110 (+0.1446): beats (DM z +7.99) | 6.9083 vs 7.0201 (+0.1118): beats (DM z +4.06) | 7.0755 vs 7.1849 (+0.1094): beats (DM z +3.70) |
| const_var | variance/pit_ks | 0.0429 vs 0.0957 (+0.0528): beats (boot z +7.53) | 0.0327 vs 0.1002 (+0.0675): beats (boot z +4.47) | 0.0370 vs 0.0955 (+0.0585): beats (boot z +3.44) |
| const_var | variance/corr_var_err2_spearman | 0.4741 vs 0.0000 (+0.4741): beats (boot z +15.37) | 0.4560 vs 0.0000 (+0.4560): beats (boot z +13.10) | 0.4529 vs 0.0000 (+0.4529): beats (boot z +11.66) |
| rv_gauss | variance/crps | 109.25 vs 108.51 (-0.74, -0.68%): does not beat, noise (DM z -1.73) | 134.31 vs 133.18 (-1.13, -0.85%): does not beat, noise (DM z -1.55) | 157.84 vs 156.02 (-1.82, -1.17%): does not beat, noise (DM z -1.70) |
| rv_gauss | variance/nll | 6.6664 vs 6.6733 (+0.0069): beats, noise (DM z +0.22) | 6.9083 vs 6.8798 (-0.0284): does not beat, noise (DM z -0.74) | 7.0755 vs 7.0188 (-0.0567): does not beat, noise (DM z -1.30) |
| rv_gauss | variance/pit_ks | 0.0429 vs 0.0291 (-0.0138): does not beat, noise (boot z -1.43) | 0.0327 vs 0.0325 (-0.0002): does not beat, noise (boot z -0.03) | 0.0370 vs 0.0310 (-0.0059): does not beat, noise (boot z -0.80) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4741 vs 0.4651 (+0.0090): beats, noise (boot z +1.20) | 0.4560 vs 0.4428 (+0.0132): beats, noise (boot z +1.42) | 0.4529 vs 0.4392 (+0.0137): beats, noise (boot z +1.24) |
| har | variance/crps | 109.25 vs 109.64 (+0.39, +0.35%): beats, noise (DM z +1.35) | 134.31 vs 134.99 (+0.68, +0.50%): beats, noise (DM z +1.43) | 157.84 vs 159.06 (+1.22, +0.77%): beats, noise (DM z +1.76) |
| har | variance/nll | 6.6664 vs 6.6778 (+0.0114): beats, noise (DM z +0.62) | 6.9083 vs 6.9010 (-0.0073): does not beat, noise (DM z -0.29) | 7.0755 vs 7.0687 (-0.0068): does not beat, noise (DM z -0.23) |
| har | variance/pit_ks | 0.0429 vs 0.0390 (-0.0038): does not beat, noise (boot z -0.90) | 0.0327 vs 0.0423 (+0.0095): beats, noise (boot z +1.00) | 0.0370 vs 0.0513 (+0.0143): beats, noise (boot z +1.15) |
| har | variance/corr_var_err2_spearman | 0.4741 vs 0.4127 (+0.0614): beats (boot z +3.58) | 0.4560 vs 0.3879 (+0.0682): beats (boot z +3.23) | 0.4529 vs 0.3620 (+0.0909): beats (boot z +3.46) |

## Backtest (costs included)

- n_trades: 230
- total_return: -0.0104
- sharpe_net: -1.7935
- sharpe_gross: -1.7935
- sortino: -2.4921
- max_drawdown: 0.0579
- hit_rate: 0.5913
- hit_rate_gross: 0.5913
- profit_factor: 0.9591
- avg_hold_bars: 10.1913
- exposure: 0.3241
- turnover: 466.3189
- fees_paid: 0.0000
- traded_notional: 4662956.6111
- breakeven_cost_bps: -0.4448
- gross_edge_per_trade_bps: -0.4188
- costs_paid: 0.0000
- gross_pnl: -103.6958
- net_pnl: -103.6958

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 347.7314, indicator 928.9468 (clip 20).
Clipped steps over the run: main 5.0000, indicator 21.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 347.7314 / 928.9468 | 2.0000 / 3.0000 | 2.2% / 3.3% | 0.0000 | 1654.0000 / 1748.0000 / 1808.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 8.2407 / 17.2824 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1624.0000 / 1751.0000 / 1833.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.8610 / 2.6936 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1652.0000 / 1737.0000 / 1835.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 4.1469 / 6.1846 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1656.0000 / 1739.0000 / 1819.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 60.5885 / 200.9689 | 1.0000 / 3.0000 | 1.1% / 3.3% | 0.0000 | 1622.0000 / 1743.0000 / 1824.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.1227 / 84.4044 | 1.0000 / 3.0000 | 1.1% / 3.3% | 0.0000 | 1615.0000 / 1709.0000 / 1815.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 46.0377 / 162.1410 | 1.0000 / 2.0000 | 1.1% / 2.2% | 0.0000 | 1670.0000 / 1774.0000 / 1864.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 18.6071 / 41.6459 | 0.0000 / 10.0000 | 0.0% / 11.1% | 0.0000 | 1643.0000 / 1731.0000 / 1835.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.016 (corr skip/tower=-0.289), h1=1.005 (corr skip/tower=-0.136), h2=0.995 (corr skip/tower=-0.083).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 4, 5 usable folds); this report scores the fold's out-of-sample block: 7236 sequences, 2025-10-31T05:58:00+00:00 .. 2025-11-05T06:33:00+00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6324, long_above 0.5106, short_below 0.4949, median 0.5033. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.04% | -1.79 | +5.79% | 230 |
| buy and hold | -7.22% | -10.83 | +11.06% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.82% .. +4.96%) | +0.08% | +0.25 | | |

The random null enters at the strategy's rate (0.0470 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 37% of its seeds on net return, 42% on net Sharpe and 37% on gross return.
