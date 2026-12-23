# Evaluation report - dev split - run `20261223T120609Z-0c3ec009-dirty-92f56e53-b214__f-2__s10-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12398 | 12780 | 13116 |
| n_eff of the scored moves (n scored // bars ahead) | 1239 | 852 | 655 |
| true up-rate | 0.5001 | 0.5020 | 0.5012 |
| calls up (predicted up-rate) | 0.5876 | 0.5740 | 0.6061 |
| accuracy | 0.5126 | 0.5103 | 0.5139 |
| balanced accuracy | 0.5126 | 0.5100 | 0.5136 |
| precision (up) | 0.5108 | 0.5108 | 0.5125 |
| recall / sensitivity (up) | 0.6002 | 0.5840 | 0.6197 |
| specificity (down) | 0.4250 | 0.4360 | 0.4075 |
| F1 (up) | 0.5519 | 0.5449 | 0.5610 |
| MCC | 0.0255 | 0.0203 | 0.0279 |
| AUC | 0.5226 | 0.5216 | 0.5233 |
| AUC unmasked (every bar that moved, no deadband) | 0.5201 | 0.5204 | 0.5218 |
| Brier | 0.2494 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0078 | 0.0106 | 0.0095 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0001 | 0.0020 | 0.0012 |
| TP / FP / TN / FN | 3721 / 3564 / 2634 / 2479 | 3747 / 3589 / 2775 / 2669 | 4074 / 3876 / 2666 / 2500 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7204 | 0.5935 | 0.5214 |
| Gaussian readout of the raw heads: MCC | 0.0183 | 0.0003 | -0.0012 |
| Gaussian readout of the raw heads: AUC | 0.5145 | 0.4962 | 0.4977 |
| Gaussian readout of the raw heads: Brier | 0.2542 | 0.2591 | 0.2619 |
| Gaussian readout of the raw heads: ECE | 0.0536 | 0.0729 | 0.0894 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 206.79 | 247.93 | 284.78 |
| RMSE ($), raw heads | 207.85 | 250.45 | 288.68 |
| RMSE ($), zero prediction | 206.79 | 247.93 | 284.78 |
| MAE ($), served | 151.37 | 181.26 | 208.82 |
| MAE ($), raw heads | 152.09 | 183.22 | 211.77 |
| MAE ($), zero prediction | 151.37 | 181.26 | 208.82 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0103 | -0.0205 | -0.0276 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0071 | -0.0191 | -0.0274 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0162 | -0.0209 | -0.0082 |
| corr, Spearman, raw heads | 0.0112 | -0.0145 | -0.0091 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 12.21 | 9.97 | 4.97 |
| mean realised ($) | 0.61 | 0.93 | 1.22 |
| share predicted up, raw heads | 0.7115 | 0.5862 | 0.5144 |
| share realised up | 0.4997 | 0.5018 | 0.4993 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 111.77 | 135.17 | 156.00 |
| CRPSS vs constant variance | 0.0515 | 0.0416 | 0.0416 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0700 | 0.0676 | 0.0699 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0700 | 0.0675 | 0.0693 |
| NLL | 6.8963 | 7.1723 | 7.3485 |
| PIT KS | 0.0674 | 0.0819 | 0.0855 |
| var / err^2 Spearman | 0.2398 | 0.2629 | 0.1959 |
| coverage of the 90% interval | 0.9034 | 0.9085 | 0.9094 |
| width of the 90% interval ($) | 669.74 | 825.16 | 950.03 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0262 | [-0.0037, 0.0531] | NOISE |
| h1 | 0.0277 | [-0.0010, 0.0583] | NOISE |
| h2 | 0.0277 | [-0.0010, 0.0584] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6645 | n/a (beta = 0: served delta is 0) | 0.5894 |
| abs(d h1) <= abs(d h2) | 0.7274 | n/a (beta = 0: served delta is 0) | 0.5796 |
| full chain h0 <= h1 <= h2 | 0.4680 | n/a (beta = 0: served delta is 0) | 0.3058 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6522 | 0.6821 | 0.7362 | 0.4627 |
| expected if the two signs were independent | 0.5345 | 0.5122 | 0.5030 | 0.2951 |

- P(up) unanimity (all three horizons call the same side): 0.7843

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0255 vs 0.0306 (-0.0050): does not beat, noise (boot z -0.51) | 0.0203 vs 0.0312 (-0.0110): does not beat, noise (boot z -1.28) | 0.0279 vs 0.0435 (-0.0156): does not beat, noise (boot z -1.16) |
| logreg_lags | direction/auc | 0.5226 vs 0.5273 (-0.0047): does not beat, noise (boot z -1.16) | 0.5216 vs 0.5251 (-0.0035): does not beat, noise (boot z -1.14) | 0.5233 vs 0.5327 (-0.0093): does not beat, noise (boot z -1.55) |
| logreg_lags | direction/brier | 0.2494 vs 0.2494 (+0.0000): beats, noise (DM z +0.10) | 0.2495 vs 0.2498 (+0.0002): beats, noise (DM z +0.54) | 0.2495 vs 0.2492 (-0.0002): does not beat, noise (DM z -0.59) |
| logreg_lags | direction/ece_pos | 0.0078 vs 0.0169 (+0.0091): beats, noise (boot z +1.53) | 0.0106 vs 0.0161 (+0.0055): beats, noise (boot z +1.41) | 0.0095 vs 0.0093 (-0.0002): does not beat, noise (boot z -0.05) |
| logreg_lags | direction/acc | 0.5126 vs 0.5152 (-0.0027): does not beat, noise (DM z -0.56) | 0.5103 vs 0.5157 (-0.0054): does not beat, noise (DM z -1.31) | 0.5139 vs 0.5217 (-0.0078): does not beat, noise (DM z -1.29) |
| logreg_lags | direction/bal_acc | 0.5126 vs 0.5152 (-0.0027): does not beat, noise (boot z -0.54) | 0.5100 vs 0.5156 (-0.0055): does not beat, noise (boot z -1.31) | 0.5136 vs 0.5215 (-0.0078): does not beat, noise (boot z -1.20) |
| contrarian | direction/mcc | 0.0255 vs 0.0622 (-0.0367): does not beat, significantly worse (boot z -2.17) | 0.0203 vs 0.0337 (-0.0134): does not beat, noise (boot z -1.33) | 0.0279 vs 0.0278 (+0.0001): beats, noise (boot z +0.00) |
| contrarian | direction/auc | 0.5226 vs 0.5352 (-0.0126): does not beat, noise (boot z -1.39) | 0.5216 vs 0.5225 (-0.0009): does not beat, noise (boot z -0.21) | 0.5233 vs 0.5235 (-0.0001): does not beat, noise (boot z -0.01) |
| contrarian | direction/brier | 0.2494 vs 0.2491 (-0.0003): does not beat, noise (DM z -0.85) | 0.2495 vs 0.2499 (+0.0004): beats, noise (DM z +1.00) | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.01) |
| contrarian | direction/ece_pos | 0.0078 vs 0.0094 (+0.0016): beats, noise (boot z +0.20) | 0.0106 vs 0.0136 (+0.0030): beats, noise (boot z +0.64) | 0.0095 vs 0.0137 (+0.0041): beats, noise (boot z +0.64) |
| contrarian | direction/acc | 0.5126 vs 0.5311 (-0.0185): does not beat, significantly worse (DM z -2.21) | 0.5103 vs 0.5169 (-0.0066): does not beat, noise (DM z -1.31) | 0.5139 vs 0.5140 (-0.0001): does not beat, noise (DM z -0.01) |
| contrarian | direction/bal_acc | 0.5126 vs 0.5310 (-0.0185): does not beat, significantly worse (boot z -2.21) | 0.5100 vs 0.5168 (-0.0068): does not beat, noise (boot z -1.36) | 0.5136 vs 0.5138 (-0.0002): does not beat, noise (boot z -0.03) |
| class_prior | direction/mcc | 0.0255 vs 0.0000 (+0.0255): beats, noise (boot z +1.40) | 0.0203 vs 0.0000 (+0.0203): beats, noise (boot z +1.01) | 0.0279 vs 0.0000 (+0.0279): beats, noise (boot z +1.31) |
| class_prior | direction/auc | 0.5226 vs 0.5000 (+0.0226): beats (boot z +2.05) | 0.5216 vs 0.5000 (+0.0216): beats, noise (boot z +1.73) | 0.5233 vs 0.5000 (+0.0233): beats, noise (boot z +1.72) |
| class_prior | direction/brier | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +1.24) | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +0.72) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.80) |
| class_prior | direction/ece_pos | 0.0078 vs 0.0015 (-0.0063): does not beat, noise (boot z -0.96) | 0.0106 vs 0.0009 (-0.0097): does not beat, noise (boot z -1.26) | 0.0095 vs 0.0018 (-0.0077): does not beat, noise (boot z -1.01) |
| class_prior | direction/acc | 0.5126 vs 0.5001 (+0.0125): beats, noise (DM z +0.95) | 0.5103 vs 0.5020 (+0.0083): beats, noise (DM z +0.53) | 0.5139 vs 0.5012 (+0.0127): beats, noise (DM z +0.80) |
| class_prior | direction/bal_acc | 0.5126 vs 0.5000 (+0.0126): beats, noise (boot z +1.40) | 0.5100 vs 0.5000 (+0.0100): beats, noise (boot z +1.01) | 0.5136 vs 0.5000 (+0.0136): beats, noise (boot z +1.31) |
| zero_delta | delta/rmse | 206.79 vs 206.79 (+0.00, +0.00%): does not beat | 247.93 vs 247.93 (+0.00, +0.00%): does not beat | 284.78 vs 284.78 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 151.37 vs 151.37 (+0.00, +0.00%): does not beat | 181.26 vs 181.26 (+0.00, +0.00%): does not beat | 208.82 vs 208.82 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 206.79 vs 206.79 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 247.93 vs 247.93 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 284.78 vs 284.78 (-0.00, -0.00%): does not beat, noise (DM z -0.13) |
| mean_delta | delta/mae | 151.37 vs 151.37 (+0.00, +0.00%): beats, noise (DM z +0.03) | 181.26 vs 181.26 (-0.00, -0.00%): does not beat, noise (DM z -0.15) | 208.82 vs 208.82 (+0.00, +0.00%): beats, noise (DM z +0.05) |
| const_var | variance/crps | 111.77 vs 117.84 (+6.07, +5.15%): beats (DM z +17.42) | 135.17 vs 141.04 (+5.87, +4.16%): beats (DM z +15.73) | 156.00 vs 162.77 (+6.77, +4.16%): beats (DM z +10.78) |
| const_var | variance/nll | 6.8963 vs 7.8026 (+0.9063): beats (DM z +12.03) | 7.1723 vs 7.9473 (+0.7751): beats (DM z +10.59) | 7.3485 vs 8.1260 (+0.7775): beats (DM z +8.61) |
| const_var | variance/pit_ks | 0.0674 vs 0.1371 (+0.0697): beats (boot z +15.57) | 0.0819 vs 0.1324 (+0.0505): beats (boot z +12.46) | 0.0855 vs 0.1407 (+0.0552): beats (boot z +11.94) |
| const_var | variance/corr_var_err2_spearman | 0.2398 vs 0.0000 (+0.2398): beats (boot z +11.11) | 0.2629 vs 0.0000 (+0.2629): beats (boot z +10.93) | 0.1959 vs 0.0000 (+0.1959): beats (boot z +6.71) |
| rv_gauss | variance/crps | 111.77 vs 109.60 (-2.17, -1.98%): does not beat, significantly worse (DM z -7.05) | 135.17 vs 131.51 (-3.66, -2.78%): does not beat, significantly worse (DM z -6.85) | 156.00 vs 151.49 (-4.51, -2.97%): does not beat, significantly worse (DM z -6.91) |
| rv_gauss | variance/nll | 6.8963 vs 6.7094 (-0.1869): does not beat, significantly worse (DM z -8.66) | 7.1723 vs 6.8940 (-0.2783): does not beat, significantly worse (DM z -8.20) | 7.3485 vs 7.0417 (-0.3068): does not beat, significantly worse (DM z -8.67) |
| rv_gauss | variance/pit_ks | 0.0674 vs 0.0187 (-0.0487): does not beat, significantly worse (boot z -10.62) | 0.0819 vs 0.0179 (-0.0640): does not beat, significantly worse (boot z -10.10) | 0.0855 vs 0.0194 (-0.0661): does not beat, significantly worse (boot z -9.16) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2398 vs 0.2810 (-0.0412): does not beat, significantly worse (boot z -3.26) | 0.2629 vs 0.2761 (-0.0133): does not beat, noise (boot z -0.96) | 0.1959 vs 0.2781 (-0.0821): does not beat, significantly worse (boot z -4.97) |
| har | variance/crps | 111.77 vs 109.59 (-2.18, -1.99%): does not beat, significantly worse (DM z -6.78) | 135.17 vs 131.50 (-3.67, -2.79%): does not beat, significantly worse (DM z -6.64) | 156.00 vs 151.39 (-4.61, -3.04%): does not beat, significantly worse (DM z -6.99) |
| har | variance/nll | 6.8963 vs 6.6965 (-0.1998): does not beat, significantly worse (DM z -8.54) | 7.1723 vs 6.8731 (-0.2991): does not beat, significantly worse (DM z -8.04) | 7.3485 vs 7.0101 (-0.3385): does not beat, significantly worse (DM z -8.70) |
| har | variance/pit_ks | 0.0674 vs 0.0141 (-0.0533): does not beat, significantly worse (boot z -9.52) | 0.0819 vs 0.0140 (-0.0680): does not beat, significantly worse (boot z -8.24) | 0.0855 vs 0.0160 (-0.0695): does not beat, significantly worse (boot z -8.10) |
| har | variance/corr_var_err2_spearman | 0.2398 vs 0.2826 (-0.0428): does not beat, significantly worse (boot z -3.41) | 0.2629 vs 0.2804 (-0.0175): does not beat, noise (boot z -1.27) | 0.1959 vs 0.2842 (-0.0883): does not beat, significantly worse (boot z -5.56) |

## Backtest (costs included)

- n_trades: 669
- total_return: 0.0774
- sharpe_net: 4.8730
- sharpe_gross: 4.8730
- sortino: 6.9808
- max_drawdown: 0.0588
- hit_rate: 0.5815
- hit_rate_gross: 0.5815
- profit_factor: 1.0769
- avg_hold_bars: 9.7160
- exposure: 0.4377
- turnover: 1402.4411
- fees_paid: 0.0000
- traded_notional: 14023221.2990
- breakeven_cost_bps: 1.1033
- gross_edge_per_trade_bps: 1.1773
- costs_paid: 0.0000
- gross_pnl: 773.5919
- net_pnl: 773.5919

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 111.9132, indicator 55.0505 (clip 20).
Clipped steps over the run: main 5.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 23.1552 / 14.2406 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3702.0000 / 3885.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 6.7890 / 3.9725 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3715.0000 / 3921.0000 / 4079.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.7152 / 4.9495 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3680.0000 / 3891.0000 / 4049.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.9180 / 9.9870 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4420.0000 / 4691.0000 / 4869.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 21.3853 / 11.0178 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3712.0000 / 3896.0000 / 4098.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.0952 / 55.0505 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3665.0000 / 3908.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.3789 / 14.4602 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3844.0000 / 4043.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 111.9132 / 53.1143 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3720.0000 / 3897.0000 / 4094.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 30.3208 / 43.5640 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3695.0000 / 3922.0000 / 4041.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.873 (corr skip/tower=-0.097), h1=0.799 (corr skip/tower=0.083), h2=0.786 (corr skip/tower=-0.056).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2024-03-16T00:34:00 .. 2024-03-26T08:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.44, long_above 0.5307, short_below 0.4819, median 0.5007. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +7.74% | +4.87 | +5.88% | 669 |
| buy and hold | +1.29% | +0.98 | +12.98% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -13.61% .. +13.81%) | -1.01% | -0.75 | | |

The random null enters at the strategy's rate (0.0801 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 86% of its seeds on net return, 82% on net Sharpe and 86% on gross return.
