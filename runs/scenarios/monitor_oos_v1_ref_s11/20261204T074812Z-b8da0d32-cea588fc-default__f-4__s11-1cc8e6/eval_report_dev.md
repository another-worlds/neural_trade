# Evaluation report - dev split - run `20261204T074812Z-b8da0d32-cea588fc-default__f-4__s11-1cc8e6`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 4785 | 5175 | 5413 |
| n_eff of the scored moves (n scored // bars ahead) | 478 | 345 | 270 |
| true up-rate | 0.5087 | 0.5157 | 0.5199 |
| calls up (predicted up-rate) | 0.2146 | 0.2019 | 0.1886 |
| accuracy | 0.5083 | 0.4960 | 0.4807 |
| balanced accuracy | 0.5132 | 0.5054 | 0.4931 |
| precision (up) | 0.5394 | 0.5292 | 0.5015 |
| recall / sensitivity (up) | 0.2276 | 0.2072 | 0.1819 |
| specificity (down) | 0.7988 | 0.8037 | 0.8042 |
| F1 (up) | 0.3201 | 0.2978 | 0.2670 |
| MCC | 0.0322 | 0.0135 | -0.0177 |
| AUC | 0.5202 | 0.5081 | 0.4950 |
| AUC unmasked (every bar that moved, no deadband) | 0.5155 | 0.5011 | 0.4987 |
| Brier | 0.2500 | 0.2513 | 0.2521 |
| ECE (positive class) | 0.0222 | 0.0346 | 0.0464 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0087 | 0.0157 | 0.0199 |
| TP / FP / TN / FN | 554 / 473 / 1878 / 1880 | 553 / 492 / 2014 / 2116 | 512 / 509 / 2090 / 2302 |
| Gaussian readout: calls up | 0.1208 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0513 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4860 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2503 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0148 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.1208 | 0.1260 | 0.2119 |
| Gaussian readout of the raw heads: MCC | 0.0513 | 0.0242 | 0.0368 |
| Gaussian readout of the raw heads: AUC | 0.4860 | 0.5260 | 0.5112 |
| Gaussian readout of the raw heads: Brier | 0.2558 | 0.2579 | 0.2726 |
| Gaussian readout of the raw heads: ECE | 0.0508 | 0.0878 | 0.1254 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 202.12 | 245.99 | 282.80 |
| RMSE ($), raw heads | 204.09 | 252.75 | 300.81 |
| RMSE ($), zero prediction | 202.13 | 245.99 | 282.80 |
| MAE ($), served | 133.38 | 160.32 | 184.39 |
| MAE ($), raw heads | 136.01 | 166.48 | 202.30 |
| MAE ($), zero prediction | 133.33 | 160.32 | 184.39 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0001 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0195 | -0.0558 | -0.1314 |
| EV, served | 0.0008 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0089 | -0.0255 | -0.0802 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0310 | 0.0068 | -0.0383 |
| corr, Spearman, raw heads | -0.0042 | 0.0500 | 0.0246 |
| mean predicted ($), served | -2.36 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -16.32 | -35.83 | -54.53 |
| mean realised ($) | 5.09 | 7.68 | 10.35 |
| share predicted up, raw heads | 0.1061 | 0.1104 | 0.1917 |
| share realised up | 0.5117 | 0.5077 | 0.5126 |
| shrink beta (served = beta x raw, fit on cal) | 0.1444 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 101.69 | 122.62 | 140.20 |
| CRPSS vs constant variance | 0.0464 | 0.0407 | 0.0436 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0732 | 0.0651 | 0.0610 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0797 | 0.0767 | 0.0783 |
| NLL | 6.6354 | 6.8400 | 6.9844 |
| PIT KS | 0.1022 | 0.1021 | 0.0892 |
| var / err^2 Spearman | 0.3367 | 0.3403 | 0.3418 |
| coverage of the 90% interval | 0.9075 | 0.9116 | 0.9120 |
| width of the 90% interval ($) | 609.52 | 736.34 | 835.13 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0172 | [-0.0342, 0.0751] | NOISE |
| h1 | 0.0082 | [-0.0624, 0.0792] | NOISE |
| h2 | 0.0032 | [-0.0744, 0.0854] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.144 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8071 | n/a (beta = 0: served delta is 0) | 0.5828 |
| abs(d h1) <= abs(d h2) | 0.7828 | n/a (beta = 0: served delta is 0) | 0.5652 |
| full chain h0 <= h1 <= h2 | 0.6327 | n/a (beta = 0: served delta is 0) | 0.2937 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8445 | 0.8794 | 0.8894 | 0.7591 |
| expected if the two signs were independent | 0.7568 | 0.7576 | 0.7063 | 0.6191 |

- P(up) unanimity (all three horizons call the same side): 0.9352

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0322 vs 0.0451 (-0.0129): does not beat, significantly worse (boot z -2.07) | 0.0135 vs 0.0149 (-0.0014): does not beat, noise (boot z -0.22) | -0.0177 vs -0.0162 (-0.0016): does not beat, noise (boot z -0.22) |
| logreg_lags | direction/auc | 0.5202 vs 0.5384 (-0.0181): does not beat, significantly worse (boot z -3.29) | 0.5081 vs 0.5229 (-0.0148): does not beat, significantly worse (boot z -2.94) | 0.4950 vs 0.5108 (-0.0158): does not beat, significantly worse (boot z -2.90) |
| logreg_lags | direction/brier | 0.2500 vs 0.2525 (+0.0024): beats, noise (DM z +1.30) | 0.2513 vs 0.2557 (+0.0044): beats (DM z +2.23) | 0.2521 vs 0.2564 (+0.0043): beats (DM z +2.28) |
| logreg_lags | direction/ece_pos | 0.0222 vs 0.0509 (+0.0287): beats (boot z +3.17) | 0.0346 vs 0.0714 (+0.0367): beats (boot z +5.36) | 0.0464 vs 0.0812 (+0.0348): beats (boot z +6.06) |
| logreg_lags | direction/acc | 0.5083 vs 0.5137 (-0.0054): does not beat, significantly worse (DM z -2.08) | 0.4960 vs 0.4966 (-0.0006): does not beat, noise (DM z -0.24) | 0.4807 vs 0.4816 (-0.0009): does not beat, noise (DM z -0.33) |
| logreg_lags | direction/bal_acc | 0.5132 vs 0.5186 (-0.0054): does not beat, significantly worse (boot z -2.09) | 0.5054 vs 0.5060 (-0.0006): does not beat, noise (boot z -0.23) | 0.4931 vs 0.4935 (-0.0005): does not beat, noise (boot z -0.17) |
| contrarian | direction/mcc | 0.0322 vs 0.0570 (-0.0248): does not beat, noise (boot z -0.82) | 0.0135 vs 0.0590 (-0.0455): does not beat, noise (boot z -1.42) | -0.0177 vs 0.0493 (-0.0671): does not beat, noise (boot z -1.89) |
| contrarian | direction/auc | 0.5202 vs 0.5546 (-0.0344): does not beat, noise (boot z -1.79) | 0.5081 vs 0.5526 (-0.0445): does not beat, noise (boot z -1.84) | 0.4950 vs 0.5599 (-0.0649): does not beat, significantly worse (boot z -2.18) |
| contrarian | direction/brier | 0.2500 vs 0.2489 (-0.0011): does not beat, noise (DM z -0.91) | 0.2513 vs 0.2498 (-0.0015): does not beat, noise (DM z -1.12) | 0.2521 vs 0.2501 (-0.0020): does not beat, noise (DM z -1.56) |
| contrarian | direction/ece_pos | 0.0222 vs 0.0309 (+0.0087): beats, noise (boot z +1.41) | 0.0346 vs 0.0367 (+0.0021): beats, noise (boot z +0.27) | 0.0464 vs 0.0376 (-0.0088): does not beat, noise (boot z -0.64) |
| contrarian | direction/acc | 0.5083 vs 0.5187 (-0.0104): does not beat, noise (DM z -0.90) | 0.4960 vs 0.5127 (-0.0166): does not beat, noise (DM z -1.29) | 0.4807 vs 0.5029 (-0.0222): does not beat, noise (DM z -1.64) |
| contrarian | direction/bal_acc | 0.5132 vs 0.5236 (-0.0104): does not beat, noise (boot z -0.85) | 0.5054 vs 0.5227 (-0.0173): does not beat, noise (boot z -1.35) | 0.4931 vs 0.5172 (-0.0241): does not beat, noise (boot z -1.73) |
| class_prior | direction/mcc | 0.0322 vs 0.0000 (+0.0322): beats, noise (boot z +1.01) | 0.0135 vs 0.0000 (+0.0135): beats, noise (boot z +0.36) | -0.0177 vs 0.0000 (-0.0177): does not beat, noise (boot z -0.40) |
| class_prior | direction/auc | 0.5202 vs 0.5000 (+0.0202): beats, noise (boot z +1.04) | 0.5081 vs 0.5000 (+0.0081): beats, noise (boot z +0.35) | 0.4950 vs 0.5000 (-0.0050): does not beat, noise (boot z -0.18) |
| class_prior | direction/brier | 0.2500 vs 0.2508 (+0.0007): beats, noise (DM z +1.13) | 0.2513 vs 0.2510 (-0.0003): does not beat, noise (DM z -0.28) | 0.2521 vs 0.2509 (-0.0012): does not beat, noise (DM z -1.06) |
| class_prior | direction/ece_pos | 0.0222 vs 0.0289 (+0.0067): beats, noise (boot z +1.01) | 0.0346 vs 0.0351 (+0.0005): beats, noise (boot z +0.07) | 0.0464 vs 0.0364 (-0.0100): does not beat, noise (boot z -0.79) |
| class_prior | direction/acc | 0.5083 vs 0.4913 (+0.0169): beats, noise (DM z +1.11) | 0.4960 vs 0.4843 (+0.0118): beats, noise (DM z +0.67) | 0.4807 vs 0.4801 (+0.0006): beats, noise (DM z +0.03) |
| class_prior | direction/bal_acc | 0.5132 vs 0.5000 (+0.0132): beats, noise (boot z +1.04) | 0.5054 vs 0.5000 (+0.0054): beats, noise (boot z +0.37) | 0.4931 vs 0.5000 (-0.0069): does not beat, noise (boot z -0.41) |
| zero_delta | delta/rmse | 202.12 vs 202.13 (+0.01, +0.00%): beats, noise (DM z +0.06) | 245.99 vs 245.99 (+0.00, +0.00%): does not beat | 282.80 vs 282.80 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 133.38 vs 133.33 (-0.05, -0.04%): does not beat, noise (DM z -0.43) | 160.32 vs 160.32 (+0.00, +0.00%): does not beat | 184.39 vs 184.39 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 202.12 vs 202.25 (+0.13, +0.06%): beats, noise (DM z +1.12) | 245.99 vs 246.21 (+0.23, +0.09%): beats, noise (DM z +1.02) | 282.80 vs 283.15 (+0.36, +0.13%): beats, noise (DM z +1.03) |
| mean_delta | delta/mae | 133.38 vs 133.46 (+0.08, +0.06%): beats, noise (DM z +0.93) | 160.32 vs 160.48 (+0.17, +0.10%): beats, noise (DM z +0.93) | 184.39 vs 184.70 (+0.32, +0.17%): beats, noise (DM z +1.18) |
| const_var | variance/crps | 101.69 vs 106.64 (+4.95, +4.64%): beats (DM z +12.14) | 122.62 vs 127.82 (+5.20, +4.07%): beats (DM z +12.01) | 140.20 vs 146.60 (+6.40, +4.36%): beats (DM z +10.45) |
| const_var | variance/nll | 6.6354 vs 6.7571 (+0.1217): beats (DM z +8.63) | 6.8400 vs 6.9471 (+0.1070): beats (DM z +6.92) | 6.9844 vs 7.0834 (+0.0990): beats (DM z +6.97) |
| const_var | variance/pit_ks | 0.1022 vs 0.1282 (+0.0259): beats (boot z +6.47) | 0.1021 vs 0.1305 (+0.0283): beats (boot z +5.99) | 0.0892 vs 0.1283 (+0.0391): beats (boot z +5.64) |
| const_var | variance/corr_var_err2_spearman | 0.3367 vs 0.0000 (+0.3367): beats (boot z +10.21) | 0.3403 vs 0.0000 (+0.3403): beats (boot z +9.61) | 0.3418 vs 0.0000 (+0.3418): beats (boot z +9.37) |
| rv_gauss | variance/crps | 101.69 vs 98.14 (-3.55, -3.62%): does not beat, significantly worse (DM z -6.53) | 122.62 vs 118.02 (-4.60, -3.90%): does not beat, significantly worse (DM z -5.47) | 140.20 vs 135.12 (-5.08, -3.76%): does not beat, significantly worse (DM z -4.88) |
| rv_gauss | variance/nll | 6.6354 vs 6.6354 (+0.0000): beats, noise (DM z +0.00) | 6.8400 vs 6.8161 (-0.0239): does not beat, noise (DM z -0.30) | 6.9844 vs 6.9312 (-0.0532): does not beat, noise (DM z -0.66) |
| rv_gauss | variance/pit_ks | 0.1022 vs 0.0264 (-0.0758): does not beat, significantly worse (boot z -6.32) | 0.1021 vs 0.0261 (-0.0760): does not beat, significantly worse (boot z -6.07) | 0.0892 vs 0.0264 (-0.0627): does not beat, significantly worse (boot z -4.81) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3367 vs 0.4043 (-0.0677): does not beat, significantly worse (boot z -5.22) | 0.3403 vs 0.4024 (-0.0621): does not beat, significantly worse (boot z -4.23) | 0.3418 vs 0.4011 (-0.0592): does not beat, significantly worse (boot z -4.32) |
| har | variance/crps | 101.69 vs 98.83 (-2.85, -2.89%): does not beat, significantly worse (DM z -6.05) | 122.62 vs 119.50 (-3.12, -2.61%): does not beat, significantly worse (DM z -4.54) | 140.20 vs 137.65 (-2.54, -1.85%): does not beat, significantly worse (DM z -3.17) |
| har | variance/nll | 6.6354 vs 6.6490 (+0.0136): beats, noise (DM z +0.30) | 6.8400 vs 6.8680 (+0.0279): beats, noise (DM z +0.55) | 6.9844 vs 7.0019 (+0.0175): beats, noise (DM z +0.36) |
| har | variance/pit_ks | 0.1022 vs 0.0264 (-0.0759): does not beat, significantly worse (boot z -8.88) | 0.1021 vs 0.0326 (-0.0695): does not beat, significantly worse (boot z -8.66) | 0.0892 vs 0.0372 (-0.0519): does not beat, significantly worse (boot z -6.75) |
| har | variance/corr_var_err2_spearman | 0.3367 vs 0.3314 (+0.0052): beats, noise (boot z +0.27) | 0.3403 vs 0.2814 (+0.0589): beats (boot z +2.24) | 0.3418 vs 0.2629 (+0.0789): beats (boot z +2.51) |

## Backtest (costs included)

- n_trades: 267
- total_return: -0.0027
- sharpe_net: -0.4359
- sharpe_gross: -0.4359
- sortino: -0.6023
- max_drawdown: 0.0366
- hit_rate: 0.5393
- hit_rate_gross: 0.5393
- profit_factor: 0.9875
- avg_hold_bars: 13.7715
- exposure: 0.5083
- turnover: 530.1009
- fees_paid: 0.0000
- traded_notional: 5301779.1769
- breakeven_cost_bps: -0.1014
- gross_edge_per_trade_bps: -0.0717
- costs_paid: 0.0000
- gross_pnl: -26.8784
- net_pnl: -26.8784

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 142.8773, indicator 346.6451 (clip 20).
Clipped steps over the run: main 4.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 19.5317 / 13.5459 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 790.0000 / 825.0000 / 862.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.1622 / 4.2856 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 785.0000 / 819.0000 / 857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.3123 / 4.6212 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 991.0000 / 1026.0000 / 1068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.9620 / 4.5137 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 773.0000 / 833.0000 / 844.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.9908 / 8.2019 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 808.0000 / 823.0000 / 861.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 12.3537 / 13.9764 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 768.0000 / 809.0000 / 850.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 26.0126 / 13.3593 | 2.0000 / 0.0000 | 5.9% / 0.0% | 0.0000 | 794.0000 / 823.0000 / 849.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 142.8773 / 346.6451 | 2.0000 / 4.0000 | 5.9% / 11.8% | 0.0000 | 1001.0000 / 1019.0000 / 1057.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.984 (corr skip/tower=0.423), h1=0.978 (corr skip/tower=0.349), h2=0.932 (corr skip/tower=0.703).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 2, 5 usable folds); this report scores the fold's out-of-sample block: 7236 sequences, 2025-10-21T04:46:00+00:00 .. 2025-10-26T05:21:00+00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7653, long_above 0.4995, short_below 0.4630, median 0.4783. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.27% | -0.44 | +3.66% | 267 |
| buy and hold | +3.28% | +5.64 | +6.29% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.48% .. +5.92%) | -0.16% | -0.32 | | |

The random null enters at the strategy's rate (0.0750 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 47% of its seeds on net return, 47% on net Sharpe and 47% on gross return.
