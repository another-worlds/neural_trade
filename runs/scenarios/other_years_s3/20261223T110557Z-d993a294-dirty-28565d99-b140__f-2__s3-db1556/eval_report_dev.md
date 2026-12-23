# Evaluation report - dev split - run `20261223T110557Z-d993a294-dirty-28565d99-b140__f-2__s3-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11388 | 11983 | 12363 |
| n_eff of the scored moves (n scored // bars ahead) | 1138 | 798 | 618 |
| true up-rate | 0.4851 | 0.4832 | 0.4812 |
| calls up (predicted up-rate) | 0.3428 | 0.4870 | 0.2026 |
| accuracy | 0.5242 | 0.5300 | 0.5409 |
| balanced accuracy | 0.5196 | 0.5296 | 0.5297 |
| precision (up) | 0.5136 | 0.5135 | 0.5545 |
| recall / sensitivity (up) | 0.3630 | 0.5176 | 0.2335 |
| specificity (down) | 0.6762 | 0.5416 | 0.8260 |
| F1 (up) | 0.4253 | 0.5156 | 0.3286 |
| MCC | 0.0412 | 0.0592 | 0.0739 |
| AUC | 0.5286 | 0.5393 | 0.5521 |
| AUC unmasked (every bar that moved, no deadband) | 0.5269 | 0.5352 | 0.5421 |
| Brier | 0.2499 | 0.2494 | 0.2500 |
| ECE (positive class) | 0.0227 | 0.0225 | 0.0409 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0149 | 0.0168 | 0.0188 |
| TP / FP / TN / FN | 2005 / 1899 / 3965 / 3519 | 2997 / 2839 / 3354 / 2793 | 1389 / 1116 / 5298 / 4560 |
| Gaussian readout: calls up | 0.5892 | n/a (beta = 0: readout is the constant 0.5) | 0.6713 |
| Gaussian readout: MCC | 0.0601 | n/a (beta = 0: readout is the constant 0.5) | 0.1167 |
| Gaussian readout: AUC | 0.5386 | n/a (beta = 0: readout is the constant 0.5) | 0.5694 |
| Gaussian readout: Brier | 0.2499 | n/a (beta = 0: readout is the constant 0.5) | 0.2499 |
| Gaussian readout: ECE | 0.0257 | n/a (beta = 0: readout is the constant 0.5) | 0.0476 |
| Gaussian readout of the raw heads: calls up | 0.5892 | 0.4144 | 0.6713 |
| Gaussian readout of the raw heads: MCC | 0.0601 | 0.0998 | 0.1167 |
| Gaussian readout of the raw heads: AUC | 0.5386 | 0.5689 | 0.5694 |
| Gaussian readout of the raw heads: Brier | 0.2494 | 0.2466 | 0.2486 |
| Gaussian readout of the raw heads: ECE | 0.0261 | 0.0110 | 0.0498 |


**No usable direction signal on h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 107.89 | 130.74 | 150.22 |
| RMSE ($), raw heads | 108.07 | 130.46 | 151.53 |
| RMSE ($), zero prediction | 107.92 | 130.74 | 150.24 |
| MAE ($), served | 71.63 | 86.49 | 99.83 |
| MAE ($), raw heads | 71.87 | 86.08 | 100.47 |
| MAE ($), zero prediction | 71.66 | 86.49 | 99.86 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0005 | n/a (beta = 0: served delta is 0) | 0.0003 |
| skill vs zero, raw heads | -0.0028 | 0.0043 | -0.0172 |
| EV, served | 0.0006 | n/a (beta = 0: served delta is 0) | 0.0004 |
| EV, raw heads | 0.0005 | 0.0033 | -0.0028 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0697 | 0.0865 | 0.0837 |
| corr, Spearman, raw heads | 0.0564 | 0.1000 | 0.1132 |
| mean predicted ($), served | 0.11 | 0.00 | 0.16 |
| mean predicted ($), raw heads | 3.43 | -1.69 | 11.90 |
| mean realised ($) | -3.91 | -5.85 | -7.77 |
| share predicted up, raw heads | 0.5952 | 0.4111 | 0.6745 |
| share realised up | 0.4874 | 0.4838 | 0.4858 |
| shrink beta (served = beta x raw, fit on cal) | 0.0324 | 0.0000 | 0.0136 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.39 | 66.78 | 77.28 |
| CRPSS vs constant variance | 0.0749 | 0.0816 | 0.0765 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1135 | 0.1135 | 0.1087 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1073 | 0.1068 | 0.1016 |
| NLL | 6.0637 | 6.2516 | 6.4013 |
| PIT KS | 0.1209 | 0.1134 | 0.1181 |
| var / err^2 Spearman | 0.2710 | 0.2248 | 0.2203 |
| coverage of the 90% interval | 0.9139 | 0.9146 | 0.9061 |
| width of the 90% interval ($) | 340.32 | 413.45 | 473.64 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0181 | [-0.0145, 0.0486] | NOISE |
| h1 | 0.0331 | [-0.0048, 0.0648] | NOISE |
| h2 | 0.0368 | [0.0014, 0.0720] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.032 / h1 0.000 / h2 0.014) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6544 | n/a (beta = 0: served delta is 0) | 0.5831 |
| abs(d h1) <= abs(d h2) | 0.6497 | n/a (beta = 0: served delta is 0) | 0.5699 |
| full chain h0 <= h1 <= h2 | 0.3328 | n/a (beta = 0: served delta is 0) | 0.2960 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5746 | 0.6912 | 0.4450 | 0.3223 |
| expected if the two signs were independent | 0.4674 | 0.5024 | 0.3916 | 0.1982 |

- P(up) unanimity (all three horizons call the same side): 0.6478

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0412 vs 0.0344 (+0.0068): beats, noise (boot z +0.82) | 0.0592 vs 0.0515 (+0.0077): beats, noise (boot z +0.59) | 0.0739 vs 0.0717 (+0.0023): beats, noise (boot z +0.19) |
| logreg_lags | direction/auc | 0.5286 vs 0.5188 (+0.0098): beats (boot z +2.81) | 0.5393 vs 0.5345 (+0.0048): beats, noise (boot z +1.06) | 0.5521 vs 0.5442 (+0.0079): beats (boot z +2.50) |
| logreg_lags | direction/brier | 0.2499 vs 0.2498 (-0.0001): does not beat, noise (DM z -0.14) | 0.2494 vs 0.2492 (-0.0002): does not beat, noise (DM z -0.56) | 0.2500 vs 0.2485 (-0.0015): does not beat, significantly worse (DM z -1.96) |
| logreg_lags | direction/ece_pos | 0.0227 vs 0.0111 (-0.0116): does not beat, noise (boot z -1.46) | 0.0225 vs 0.0140 (-0.0086): does not beat, noise (boot z -1.37) | 0.0409 vs 0.0210 (-0.0199): does not beat, significantly worse (boot z -2.64) |
| logreg_lags | direction/acc | 0.5242 vs 0.5206 (+0.0036): beats, noise (DM z +1.00) | 0.5300 vs 0.5291 (+0.0009): beats, noise (DM z +0.13) | 0.5409 vs 0.5403 (+0.0006): beats, noise (DM z +0.09) |
| logreg_lags | direction/bal_acc | 0.5196 vs 0.5165 (+0.0030): beats, noise (boot z +0.76) | 0.5296 vs 0.5250 (+0.0046): beats, noise (boot z +0.72) | 0.5297 vs 0.5330 (-0.0033): does not beat, noise (boot z -0.62) |
| contrarian | direction/mcc | 0.0412 vs 0.0688 (-0.0276): does not beat, noise (boot z -1.24) | 0.0592 vs 0.0681 (-0.0090): does not beat, noise (boot z -0.46) | 0.0739 vs 0.0530 (+0.0210): beats, noise (boot z +1.03) |
| contrarian | direction/auc | 0.5286 vs 0.5541 (-0.0256): does not beat, noise (boot z -1.83) | 0.5393 vs 0.5365 (+0.0028): beats, noise (boot z +0.27) | 0.5521 vs 0.5280 (+0.0241): beats (boot z +2.89) |
| contrarian | direction/brier | 0.2499 vs 0.2494 (-0.0005): does not beat, significantly worse (DM z -3.23) | 0.2494 vs 0.2492 (-0.0002): does not beat, noise (DM z -0.49) | 0.2500 vs 0.2493 (-0.0007): does not beat, noise (DM z -1.11) |
| contrarian | direction/ece_pos | 0.0227 vs 0.0288 (+0.0061): beats, noise (boot z +0.72) | 0.0225 vs 0.0230 (+0.0005): beats, noise (boot z +0.06) | 0.0409 vs 0.0149 (-0.0259): does not beat, significantly worse (boot z -2.61) |
| contrarian | direction/acc | 0.5242 vs 0.5354 (-0.0112): does not beat, noise (DM z -1.09) | 0.5300 vs 0.5372 (-0.0072): does not beat, noise (DM z -0.73) | 0.5409 vs 0.5312 (+0.0097): beats, noise (DM z +0.99) |
| contrarian | direction/bal_acc | 0.5196 vs 0.5253 (-0.0057): does not beat, noise (boot z -0.62) | 0.5296 vs 0.5330 (-0.0034): does not beat, noise (boot z -0.35) | 0.5297 vs 0.5250 (+0.0047): beats, noise (boot z +0.53) |
| class_prior | direction/mcc | 0.0412 vs 0.0000 (+0.0412): beats (boot z +2.45) | 0.0592 vs 0.0000 (+0.0592): beats (boot z +2.73) | 0.0739 vs 0.0000 (+0.0739): beats (boot z +2.98) |
| class_prior | direction/auc | 0.5286 vs 0.5000 (+0.0286): beats (boot z +2.62) | 0.5393 vs 0.5000 (+0.0393): beats (boot z +2.87) | 0.5521 vs 0.5000 (+0.0521): beats (boot z +3.45) |
| class_prior | direction/brier | 0.2499 vs 0.2499 (-0.0000): does not beat, noise (DM z -0.14) | 0.2494 vs 0.2499 (+0.0005): beats, noise (DM z +1.67) | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.95) |
| class_prior | direction/ece_pos | 0.0227 vs 0.0099 (-0.0128): does not beat, noise (boot z -1.64) | 0.0225 vs 0.0125 (-0.0100): does not beat, noise (boot z -1.04) | 0.0409 vs 0.0115 (-0.0294): does not beat, significantly worse (boot z -2.50) |
| class_prior | direction/acc | 0.5242 vs 0.5149 (+0.0093): beats, noise (DM z +0.81) | 0.5300 vs 0.5168 (+0.0132): beats, noise (DM z +0.75) | 0.5409 vs 0.5188 (+0.0221): beats, noise (DM z +1.95) |
| class_prior | direction/bal_acc | 0.5196 vs 0.5000 (+0.0196): beats (boot z +2.46) | 0.5296 vs 0.5000 (+0.0296): beats (boot z +2.73) | 0.5297 vs 0.5000 (+0.0297): beats (boot z +3.03) |
| zero_delta | delta/rmse | 107.89 vs 107.92 (+0.03, +0.03%): beats, noise (DM z +1.91) | 130.74 vs 130.74 (+0.00, +0.00%): does not beat | 150.22 vs 150.24 (+0.02, +0.01%): beats (DM z +2.03) |
| zero_delta | delta/mae | 71.63 vs 71.66 (+0.02, +0.03%): beats (DM z +2.96) | 86.49 vs 86.49 (+0.00, +0.00%): does not beat | 99.83 vs 99.86 (+0.03, +0.03%): beats (DM z +3.78) |
| mean_delta | delta/rmse | 107.89 vs 107.86 (-0.03, -0.03%): does not beat, noise (DM z -0.53) | 130.74 vs 130.62 (-0.11, -0.09%): does not beat, noise (DM z -1.06) | 150.22 vs 150.07 (-0.15, -0.10%): does not beat, noise (DM z -0.90) |
| mean_delta | delta/mae | 71.63 vs 71.64 (+0.01, +0.01%): beats, noise (DM z +0.15) | 86.49 vs 86.46 (-0.04, -0.04%): does not beat, noise (DM z -0.41) | 99.83 vs 99.84 (+0.01, +0.01%): beats, noise (DM z +0.09) |
| const_var | variance/crps | 55.39 vs 59.88 (+4.49, +7.49%): beats (DM z +23.27) | 66.78 vs 72.71 (+5.94, +8.16%): beats (DM z +18.04) | 77.28 vs 83.68 (+6.40, +7.65%): beats (DM z +15.98) |
| const_var | variance/nll | 6.0637 vs 6.2128 (+0.1491): beats (DM z +14.03) | 6.2516 vs 6.4077 (+0.1561): beats (DM z +9.76) | 6.4013 vs 6.5431 (+0.1418): beats (DM z +8.72) |
| const_var | variance/pit_ks | 0.1209 vs 0.1596 (+0.0387): beats (boot z +9.26) | 0.1134 vs 0.1670 (+0.0536): beats (boot z +10.86) | 0.1181 vs 0.1630 (+0.0448): beats (boot z +7.34) |
| const_var | variance/corr_var_err2_spearman | 0.2710 vs 0.0000 (+0.2710): beats (boot z +11.32) | 0.2248 vs 0.0000 (+0.2248): beats (boot z +8.30) | 0.2203 vs 0.0000 (+0.2203): beats (boot z +7.56) |
| rv_gauss | variance/crps | 55.39 vs 53.46 (-1.94, -3.62%): does not beat, significantly worse (DM z -9.74) | 66.78 vs 64.95 (-1.83, -2.82%): does not beat, significantly worse (DM z -7.02) | 77.28 vs 75.18 (-2.10, -2.79%): does not beat, significantly worse (DM z -5.98) |
| rv_gauss | variance/nll | 6.0637 vs 6.1316 (+0.0680): beats, noise (DM z +1.51) | 6.2516 vs 6.3442 (+0.0926): beats, noise (DM z +1.93) | 6.4013 vs 6.5003 (+0.0990): beats, noise (DM z +1.85) |
| rv_gauss | variance/pit_ks | 0.1209 vs 0.0312 (-0.0897): does not beat, significantly worse (boot z -18.30) | 0.1134 vs 0.0355 (-0.0779): does not beat, significantly worse (boot z -15.42) | 0.1181 vs 0.0365 (-0.0817): does not beat, significantly worse (boot z -14.29) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2710 vs 0.2522 (+0.0188): beats (boot z +2.26) | 0.2248 vs 0.2179 (+0.0069): beats, noise (boot z +0.76) | 0.2203 vs 0.2140 (+0.0063): beats, noise (boot z +0.64) |
| har | variance/crps | 55.39 vs 53.09 (-2.31, -4.35%): does not beat, significantly worse (DM z -12.99) | 66.78 vs 64.46 (-2.31, -3.59%): does not beat, significantly worse (DM z -9.89) | 77.28 vs 74.58 (-2.70, -3.62%): does not beat, significantly worse (DM z -8.88) |
| har | variance/nll | 6.0637 vs 6.1685 (+0.1048): beats, noise (DM z +0.87) | 6.2516 vs 6.3215 (+0.0699): beats, noise (DM z +0.99) | 6.4013 vs 6.4449 (+0.0437): beats, noise (DM z +0.84) |
| har | variance/pit_ks | 0.1209 vs 0.0385 (-0.0825): does not beat, significantly worse (boot z -20.45) | 0.1134 vs 0.0424 (-0.0710): does not beat, significantly worse (boot z -16.08) | 0.1181 vs 0.0432 (-0.0749): does not beat, significantly worse (boot z -16.51) |
| har | variance/corr_var_err2_spearman | 0.2710 vs 0.2680 (+0.0030): beats, noise (boot z +0.48) | 0.2248 vs 0.2329 (-0.0082): does not beat, noise (boot z -1.05) | 0.2203 vs 0.2257 (-0.0054): does not beat, noise (boot z -0.55) |

## Backtest (costs included)

- n_trades: 329
- total_return: 0.0508
- sharpe_net: 4.3130
- sharpe_gross: 4.3130
- sortino: 5.9161
- max_drawdown: 0.0660
- hit_rate: 0.5775
- hit_rate_gross: 0.5775
- profit_factor: 1.1207
- avg_hold_bars: 12.1824
- exposure: 0.2699
- turnover: 671.7724
- fees_paid: 0.0000
- traded_notional: 6717725.6238
- breakeven_cost_bps: 1.5126
- gross_edge_per_trade_bps: 1.5774
- costs_paid: 0.0000
- gross_pnl: 508.0770
- net_pnl: 508.0770

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 57.7616, indicator 102.4478 (clip 20).
Clipped steps over the run: main 7.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 14.9312 / 11.8413 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4174.0000 / 4380.0000 / 4451.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.7941 / 1.8347 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4146.0000 / 4340.0000 / 4431.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.1975 / 1.4729 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4167.0000 / 4315.0000 / 4436.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.5552 / 4.6692 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4962.0000 / 5209.0000 / 5347.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 57.7616 / 58.8439 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 4165.0000 / 4371.0000 / 4480.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 26.9801 / 102.4478 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 4160.0000 / 4370.0000 / 4476.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 24.4318 / 23.1232 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 4304.0000 / 4470.0000 / 4615.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 50.8933 / 59.3048 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 4178.0000 / 4400.0000 / 4477.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 31.1102 / 30.4098 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 4198.0000 / 4376.0000 / 4473.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.908 (corr skip/tower=0.267), h1=0.896 (corr skip/tower=0.334), h2=0.878 (corr skip/tower=0.279).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2022-02-11T20:20:00 .. 2022-02-22T03:50:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6121, long_above 0.5059, short_below 0.4923, median 0.4989. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.08% | +4.31 | +6.60% | 329 |
| buy and hold | -13.91% | -8.01 | +18.61% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.62% .. +7.26%) | -1.16% | -1.24 | | |

The random null enters at the strategy's rate (0.0303 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 88% of its seeds on net return, 83% on net Sharpe and 88% on gross return.
