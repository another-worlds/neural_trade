# Evaluation report - test split - run `20261202T122410Z-55554c6f-dirty-09778eb4`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.1429 | 0.2659 | 0.1265 |
| accuracy | 0.4988 | 0.5041 | 0.5010 |
| balanced accuracy | 0.5087 | 0.5110 | 0.5152 |
| precision (up) | 0.5445 | 0.5353 | 0.5787 |
| recall / sensitivity (up) | 0.1514 | 0.2766 | 0.1411 |
| specificity (down) | 0.8661 | 0.7454 | 0.8892 |
| F1 (up) | 0.2370 | 0.3647 | 0.2269 |
| MCC | 0.0250 | 0.0249 | 0.0456 |
| AUC | 0.5057 | 0.5039 | 0.5150 |
| Brier | 0.2501 | 0.2499 | 0.2501 |
| ECE (positive class) | 0.0207 | 0.0158 | 0.0292 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 416 / 348 / 2250 / 2331 | 811 / 704 / 2061 / 2121 | 430 / 313 / 2513 / 2618 |
| Gaussian readout: calls up | 0.6498 | 0.6282 | 0.8155 |
| Gaussian readout: MCC | -0.0133 | -0.0196 | -0.0198 |
| Gaussian readout: AUC | 0.4862 | 0.4902 | 0.4991 |
| Gaussian readout: Brier | 0.2507 | 0.2505 | 0.2500 |
| Gaussian readout: ECE | 0.0189 | 0.0175 | 0.0135 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.39 | 236.21 | 269.05 |
| RMSE ($), raw heads | 196.41 | 237.73 | 272.05 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.94 | 175.88 | 199.85 |
| MAE ($), raw heads | 145.96 | 177.05 | 202.05 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0018 | -0.0009 | 0.0004 |
| skill vs zero, raw heads | -0.0020 | -0.0138 | -0.0220 |
| EV, served | -0.0025 | -0.0017 | -0.0006 |
| EV, raw heads | -0.0027 | -0.0154 | -0.0233 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0198 | 0.0107 | 0.0031 |
| corr, Spearman, raw heads | -0.0163 | -0.0061 | 0.0047 |
| mean predicted ($), served | 2.61 | 3.02 | 3.44 |
| mean predicted ($), raw heads | 2.69 | 7.58 | 19.82 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6505 | 0.6389 | 0.8221 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.9732 | 0.3980 | 0.1736 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.31 | 126.90 | 145.10 |
| CRPSS vs constant variance | 0.0237 | 0.0200 | 0.0186 |
| NLL | 6.6334 | 6.8292 | 6.9654 |
| PIT KS | 0.0438 | 0.0445 | 0.0500 |
| var / err^2 Spearman | 0.2996 | 0.2828 | 0.2773 |
| coverage of the 90% interval | 0.9002 | 0.9074 | 0.9127 |
| width of the 90% interval ($) | 638.75 | 788.11 | 911.89 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0023 | [-0.0471, 0.0531] | NOISE |
| h1 | -0.0097 | [-0.0684, 0.0470] | NOISE |
| h2 | -0.0070 | [-0.0688, 0.0552] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.973 / h1 0.398 / h2 0.174) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8427 | 0.4454 | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8445 | 0.4368 | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.6978 | 0.1549 | 0.3159 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4530 | 0.5720 | 0.2966 | 0.2588 |
| expected if the two signs were independent | 0.3883 | 0.4347 | 0.2561 | 0.1881 |

- P(up) unanimity (all three horizons call the same side): 0.8328

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0250 vs 0.0390 (-0.0140): does not beat, noise (boot z -0.42) | 0.0249 vs 0.0397 (-0.0148): does not beat, noise (boot z -0.45) | 0.0456 vs 0.0411 (+0.0044): beats, noise (boot z +0.11) |
| logreg_lags | direction/auc | 0.5057 vs 0.5241 (-0.0185): does not beat, noise (boot z -1.27) | 0.5039 vs 0.5228 (-0.0190): does not beat, noise (boot z -1.06) | 0.5150 vs 0.5319 (-0.0169): does not beat, noise (boot z -0.82) |
| logreg_lags | direction/brier | 0.2501 vs 0.2495 (-0.0005): does not beat, noise (DM z -0.62) | 0.2499 vs 0.2493 (-0.0006): does not beat, noise (DM z -0.70) | 0.2501 vs 0.2492 (-0.0009): does not beat, noise (DM z -1.34) |
| logreg_lags | direction/ece_pos | 0.0207 vs 0.0211 (+0.0003): beats, noise (boot z +0.04) | 0.0158 vs 0.0197 (+0.0038): beats, noise (boot z +0.45) | 0.0292 vs 0.0231 (-0.0060): does not beat, noise (boot z -0.85) |
| logreg_lags | direction/acc | 0.4988 vs 0.5160 (-0.0172): does not beat, noise (DM z -1.09) | 0.5041 vs 0.5166 (-0.0125): does not beat, noise (DM z -0.83) | 0.5010 vs 0.5157 (-0.0146): does not beat, noise (DM z -0.75) |
| logreg_lags | direction/bal_acc | 0.5087 vs 0.5190 (-0.0103): does not beat, noise (boot z -0.71) | 0.5110 vs 0.5195 (-0.0085): does not beat, noise (boot z -0.56) | 0.5152 vs 0.5200 (-0.0049): does not beat, noise (boot z -0.28) |
| class_prior | direction/mcc | 0.0250 vs 0.0000 (+0.0250): beats, noise (boot z +0.86) | 0.0249 vs 0.0000 (+0.0249): beats, noise (boot z +0.75) | 0.0456 vs 0.0000 (+0.0456): beats, noise (boot z +1.22) |
| class_prior | direction/auc | 0.5057 vs 0.5000 (+0.0057): beats, noise (boot z +0.32) | 0.5039 vs 0.5000 (+0.0039): beats, noise (boot z +0.19) | 0.5150 vs 0.5000 (+0.0150): beats, noise (boot z +0.67) |
| class_prior | direction/brier | 0.2501 vs 0.2502 (+0.0002): beats, noise (DM z +0.68) | 0.2499 vs 0.2502 (+0.0002): beats, noise (DM z +0.96) | 0.2501 vs 0.2502 (+0.0001): beats, noise (DM z +0.14) |
| class_prior | direction/ece_pos | 0.0207 vs 0.0208 (+0.0001): beats, noise (boot z +0.03) | 0.0158 vs 0.0196 (+0.0038): beats, noise (boot z +0.46) | 0.0292 vs 0.0234 (-0.0058): does not beat, noise (boot z -1.37) |
| class_prior | direction/acc | 0.4988 vs 0.4861 (+0.0127): beats, noise (DM z +1.22) | 0.5041 vs 0.4853 (+0.0188): beats, noise (DM z +1.12) | 0.5010 vs 0.4811 (+0.0199): beats, noise (DM z +1.52) |
| class_prior | direction/bal_acc | 0.5087 vs 0.5000 (+0.0087): beats, noise (boot z +0.87) | 0.5110 vs 0.5000 (+0.0110): beats, noise (boot z +0.75) | 0.5152 vs 0.5000 (+0.0152): beats, noise (boot z +1.23) |
| zero_delta | delta/rmse | 196.39 vs 196.21 (-0.17, -0.09%): does not beat, noise (DM z -0.28) | 236.21 vs 236.10 (-0.10, -0.04%): does not beat, noise (DM z -0.17) | 269.05 vs 269.11 (+0.06, +0.02%): beats, noise (DM z +0.14) |
| zero_delta | delta/mae | 145.94 vs 145.66 (-0.29, -0.20%): does not beat, noise (DM z -0.83) | 175.88 vs 175.66 (-0.22, -0.13%): does not beat, noise (DM z -0.56) | 199.85 vs 199.93 (+0.08, +0.04%): beats, noise (DM z +0.28) |
| mean_delta | delta/rmse | 196.39 vs 196.24 (-0.15, -0.08%): does not beat, noise (DM z -0.24) | 236.21 vs 236.14 (-0.06, -0.03%): does not beat, noise (DM z -0.10) | 269.05 vs 269.17 (+0.12, +0.05%): beats, noise (DM z +0.27) |
| mean_delta | delta/mae | 145.94 vs 145.68 (-0.27, -0.18%): does not beat, noise (DM z -0.76) | 175.88 vs 175.69 (-0.19, -0.11%): does not beat, noise (DM z -0.47) | 199.85 vs 199.97 (+0.12, +0.06%): beats, noise (DM z +0.41) |
| const_var | variance/crps | 105.31 vs 107.87 (+2.56, +2.37%): beats (DM z +5.55) | 126.90 vs 129.50 (+2.59, +2.00%): beats (DM z +4.64) | 145.10 vs 147.86 (+2.75, +1.86%): beats (DM z +4.53) |
| const_var | variance/nll | 6.6334 vs 6.7057 (+0.0724): beats (DM z +4.37) | 6.8292 vs 6.8904 (+0.0612): beats (DM z +3.62) | 6.9654 vs 7.0219 (+0.0565): beats (DM z +3.67) |
| const_var | variance/pit_ks | 0.0438 vs 0.0663 (+0.0225): beats (boot z +3.44) | 0.0445 vs 0.0614 (+0.0169): beats (boot z +2.16) | 0.0500 vs 0.0644 (+0.0143): beats, noise (boot z +1.82) |
| const_var | variance/corr_var_err2_spearman | 0.2996 vs 0.0000 (+0.2996): beats (boot z +8.85) | 0.2828 vs 0.0000 (+0.2828): beats (boot z +7.54) | 0.2773 vs 0.0000 (+0.2773): beats (boot z +6.93) |
