# Evaluation report - test split - run `20261202T223511Z-0d2047cd-dirty-09778eb4`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.5018 | 0.5017 | 0.4932 |
| accuracy | 0.4988 | 0.4871 | 0.4871 |
| balanced accuracy | 0.4987 | 0.4870 | 0.4873 |
| precision (up) | 0.5127 | 0.5017 | 0.5060 |
| recall / sensitivity (up) | 0.5005 | 0.4891 | 0.4810 |
| specificity (down) | 0.4969 | 0.4850 | 0.4936 |
| F1 (up) | 0.5065 | 0.4953 | 0.4932 |
| MCC | -0.0025 | -0.0259 | -0.0254 |
| AUC | 0.5002 | 0.4961 | 0.4838 |
| AUC unmasked (every bar that moved, no deadband) | 0.4998 | 0.4988 | 0.4867 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0139 | 0.0147 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1375 / 1307 / 1291 / 1372 | 1434 / 1424 / 1341 / 1498 | 1466 / 1431 / 1395 / 1582 |
| Gaussian readout: calls up | 0.7188 | n/a (beta = 0: readout is the constant 0.5) | 0.6602 |
| Gaussian readout: MCC | -0.0721 | n/a (beta = 0: readout is the constant 0.5) | -0.0801 |
| Gaussian readout: AUC | 0.4717 | n/a (beta = 0: readout is the constant 0.5) | 0.4576 |
| Gaussian readout: Brier | 0.2514 | n/a (beta = 0: readout is the constant 0.5) | 0.2511 |
| Gaussian readout: ECE | 0.0397 | n/a (beta = 0: readout is the constant 0.5) | 0.0407 |
| Gaussian readout of the raw heads: calls up | 0.7188 | 0.6445 | 0.6602 |
| Gaussian readout of the raw heads: MCC | -0.0721 | -0.0718 | -0.0801 |
| Gaussian readout of the raw heads: AUC | 0.4717 | 0.4617 | 0.4576 |
| Gaussian readout of the raw heads: Brier | 0.2556 | 0.2575 | 0.2628 |
| Gaussian readout of the raw heads: ECE | 0.0643 | 0.0743 | 0.0953 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 197.11 | 236.10 | 270.16 |
| RMSE ($), raw heads | 199.78 | 241.76 | 281.36 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 146.25 | 175.66 | 200.55 |
| MAE ($), raw heads | 148.04 | 179.39 | 208.34 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0092 | n/a (beta = 0: served delta is 0) | -0.0078 |
| skill vs zero, raw heads | -0.0367 | -0.0485 | -0.0931 |
| EV, served | -0.0092 | n/a (beta = 0: served delta is 0) | -0.0079 |
| EV, raw heads | -0.0366 | -0.0477 | -0.0935 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0813 | -0.1075 | -0.1258 |
| corr, Spearman, raw heads | -0.0494 | -0.0678 | -0.0691 |
| mean predicted ($), served | -0.16 | 0.00 | 0.06 |
| mean predicted ($), raw heads | -0.46 | -2.17 | 0.46 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.7416 | 0.6625 | 0.6710 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.3501 | 0.0000 | 0.1373 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.44 | 126.57 | 145.36 |
| CRPSS vs constant variance | 0.0225 | 0.0226 | 0.0169 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0174 | 0.0072 | -0.0015 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0260 | 0.0220 | 0.0218 |
| NLL | 6.6284 | 6.8199 | 6.9620 |
| PIT KS | 0.0424 | 0.0430 | 0.0499 |
| var / err^2 Spearman | 0.3075 | 0.2918 | 0.2977 |
| coverage of the 90% interval | 0.9035 | 0.9059 | 0.9117 |
| width of the 90% interval ($) | 646.31 | 781.37 | 911.18 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0090 | [-0.0313, 0.0529] | NOISE |
| h1 | 0.0284 | [-0.0136, 0.0782] | NOISE |
| h2 | -0.0139 | [-0.0556, 0.0404] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.350 / h1 0.000 / h2 0.137) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7977 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8858 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.7020 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6274 | 0.6866 | 0.7195 | 0.5464 |
| expected if the two signs were independent | 0.5112 | 0.5058 | 0.5034 | 0.3705 |

- P(up) unanimity (all three horizons call the same side): 0.8060

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0025 vs 0.0390 (-0.0415): does not beat, noise (boot z -1.75) | -0.0259 vs 0.0397 (-0.0656): does not beat, significantly worse (boot z -2.40) | -0.0254 vs 0.0411 (-0.0665): does not beat, noise (boot z -1.78) |
| logreg_lags | direction/auc | 0.5002 vs 0.5241 (-0.0239): does not beat, significantly worse (boot z -2.16) | 0.4961 vs 0.5228 (-0.0267): does not beat, significantly worse (boot z -2.08) | 0.4838 vs 0.5319 (-0.0480): does not beat, significantly worse (boot z -2.50) |
| logreg_lags | direction/brier | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -0.46) | 0.2500 vs 0.2493 (-0.0007): does not beat, noise (DM z -0.71) | 0.2500 vs 0.2492 (-0.0008): does not beat, noise (DM z -1.08) |
| logreg_lags | direction/ece_pos | 0.0139 vs 0.0211 (+0.0071): beats, noise (boot z +1.02) | 0.0147 vs 0.0197 (+0.0050): beats, noise (boot z +0.54) | 0.0189 vs 0.0231 (+0.0042): beats, noise (boot z +0.37) |
| logreg_lags | direction/acc | 0.4988 vs 0.5160 (-0.0172): does not beat, noise (DM z -1.28) | 0.4871 vs 0.5166 (-0.0295): does not beat, significantly worse (DM z -1.97) | 0.4871 vs 0.5157 (-0.0286): does not beat, noise (DM z -1.42) |
| logreg_lags | direction/bal_acc | 0.4987 vs 0.5190 (-0.0203): does not beat, noise (boot z -1.73) | 0.4870 vs 0.5195 (-0.0324): does not beat, significantly worse (boot z -2.39) | 0.4873 vs 0.5200 (-0.0327): does not beat, noise (boot z -1.78) |
| contrarian | direction/mcc | -0.0025 vs 0.0489 (-0.0515): does not beat, significantly worse (boot z -2.14) | -0.0259 vs 0.0646 (-0.0905): does not beat, significantly worse (boot z -2.79) | -0.0254 vs 0.0889 (-0.1143): does not beat, significantly worse (boot z -2.44) |
| contrarian | direction/auc | 0.5002 vs 0.5283 (-0.0280): does not beat, significantly worse (boot z -2.64) | 0.4961 vs 0.5475 (-0.0513): does not beat, significantly worse (boot z -3.07) | 0.4838 vs 0.5652 (-0.0814): does not beat, significantly worse (boot z -3.19) |
| contrarian | direction/brier | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.26) | 0.2500 vs 0.2486 (-0.0014): does not beat, noise (DM z -1.79) | 0.2500 vs 0.2488 (-0.0012): does not beat, significantly worse (DM z -2.48) |
| contrarian | direction/ece_pos | 0.0139 vs 0.0217 (+0.0078): beats, noise (boot z +1.13) | 0.0147 vs 0.0207 (+0.0061): beats, noise (boot z +0.48) | 0.0189 vs 0.0240 (+0.0051): beats, noise (boot z +0.35) |
| contrarian | direction/acc | 0.4988 vs 0.5205 (-0.0217): does not beat, noise (DM z -1.60) | 0.4871 vs 0.5280 (-0.0409): does not beat, significantly worse (DM z -2.34) | 0.4871 vs 0.5337 (-0.0466): does not beat, noise (DM z -1.85) |
| contrarian | direction/bal_acc | 0.4987 vs 0.5238 (-0.0250): does not beat, significantly worse (boot z -2.10) | 0.4870 vs 0.5314 (-0.0444): does not beat, significantly worse (boot z -2.77) | 0.4873 vs 0.5410 (-0.0537): does not beat, significantly worse (boot z -2.39) |
| class_prior | direction/mcc | -0.0025 vs 0.0000 (-0.0025): does not beat, noise (boot z -0.09) | -0.0259 vs 0.0000 (-0.0259): does not beat, noise (boot z -0.83) | -0.0254 vs 0.0000 (-0.0254): does not beat, noise (boot z -0.75) |
| class_prior | direction/auc | 0.5002 vs 0.5000 (+0.0002): beats, noise (boot z +0.01) | 0.4961 vs 0.5000 (-0.0039): does not beat, noise (boot z -0.20) | 0.4838 vs 0.5000 (-0.0162): does not beat, noise (boot z -0.77) |
| class_prior | direction/brier | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.99) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.86) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.95) |
| class_prior | direction/ece_pos | 0.0139 vs 0.0208 (+0.0069): beats, noise (boot z +0.80) | 0.0147 vs 0.0196 (+0.0049): beats, noise (boot z +0.42) | 0.0189 vs 0.0234 (+0.0045): beats, noise (boot z +0.37) |
| class_prior | direction/acc | 0.4988 vs 0.4861 (+0.0127): beats, noise (DM z +0.56) | 0.4871 vs 0.4853 (+0.0018): beats, noise (DM z +0.07) | 0.4871 vs 0.4811 (+0.0060): beats, noise (DM z +0.21) |
| class_prior | direction/bal_acc | 0.4987 vs 0.5000 (-0.0013): does not beat, noise (boot z -0.09) | 0.4870 vs 0.5000 (-0.0130): does not beat, noise (boot z -0.83) | 0.4873 vs 0.5000 (-0.0127): does not beat, noise (boot z -0.75) |
| zero_delta | delta/rmse | 197.11 vs 196.21 (-0.90, -0.46%): does not beat, significantly worse (DM z -2.82) | 236.10 vs 236.10 (+0.00, +0.00%): does not beat | 270.16 vs 269.11 (-1.05, -0.39%): does not beat, significantly worse (DM z -2.96) |
| zero_delta | delta/mae | 146.25 vs 145.66 (-0.59, -0.40%): does not beat, significantly worse (DM z -2.64) | 175.66 vs 175.66 (+0.00, +0.00%): does not beat | 200.55 vs 199.93 (-0.62, -0.31%): does not beat, significantly worse (DM z -2.32) |
| mean_delta | delta/rmse | 197.11 vs 196.24 (-0.88, -0.45%): does not beat, significantly worse (DM z -2.78) | 236.10 vs 236.14 (+0.04, +0.02%): beats, noise (DM z +1.09) | 270.16 vs 269.17 (-0.99, -0.37%): does not beat, significantly worse (DM z -2.86) |
| mean_delta | delta/mae | 146.25 vs 145.68 (-0.57, -0.39%): does not beat, significantly worse (DM z -2.54) | 175.66 vs 175.69 (+0.03, +0.02%): beats, noise (DM z +0.94) | 200.55 vs 199.97 (-0.58, -0.29%): does not beat, significantly worse (DM z -2.09) |
| const_var | variance/crps | 105.44 vs 107.87 (+2.43, +2.25%): beats (DM z +6.18) | 126.57 vs 129.50 (+2.93, +2.26%): beats (DM z +6.75) | 145.36 vs 147.86 (+2.50, +1.69%): beats (DM z +4.63) |
| const_var | variance/nll | 6.6284 vs 6.7057 (+0.0773): beats (DM z +5.55) | 6.8199 vs 6.8904 (+0.0705): beats (DM z +5.30) | 6.9620 vs 7.0219 (+0.0599): beats (DM z +4.71) |
| const_var | variance/pit_ks | 0.0424 vs 0.0663 (+0.0239): beats (boot z +4.05) | 0.0430 vs 0.0614 (+0.0185): beats (boot z +3.43) | 0.0499 vs 0.0644 (+0.0145): beats (boot z +2.51) |
| const_var | variance/corr_var_err2_spearman | 0.3075 vs 0.0000 (+0.3075): beats (boot z +9.53) | 0.2918 vs 0.0000 (+0.2918): beats (boot z +7.89) | 0.2977 vs 0.0000 (+0.2977): beats (boot z +7.75) |
| rv_gauss | variance/crps | 105.44 vs 105.07 (-0.37, -0.36%): does not beat, noise (DM z -1.29) | 126.57 vs 126.64 (+0.08, +0.06%): beats, noise (DM z +0.20) | 145.36 vs 144.64 (-0.72, -0.50%): does not beat, noise (DM z -1.33) |
| rv_gauss | variance/nll | 6.6284 vs 6.6613 (+0.0329): beats, noise (DM z +1.59) | 6.8199 vs 6.8591 (+0.0392): beats, noise (DM z +1.50) | 6.9620 vs 6.9888 (+0.0268): beats, noise (DM z +0.97) |
| rv_gauss | variance/pit_ks | 0.0424 vs 0.0212 (-0.0213): does not beat, significantly worse (boot z -2.26) | 0.0430 vs 0.0185 (-0.0244): does not beat, significantly worse (boot z -2.22) | 0.0499 vs 0.0245 (-0.0254): does not beat, significantly worse (boot z -2.92) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3075 vs 0.2861 (+0.0215): beats, noise (boot z +1.80) | 0.2918 vs 0.2711 (+0.0207): beats, noise (boot z +1.59) | 0.2977 vs 0.2680 (+0.0297): beats (boot z +2.11) |
| har | variance/crps | 105.44 vs 106.00 (+0.56, +0.52%): beats, noise (DM z +1.79) | 126.57 vs 128.57 (+2.00, +1.56%): beats (DM z +4.45) | 145.36 vs 148.09 (+2.73, +1.84%): beats (DM z +4.12) |
| har | variance/nll | 6.6284 vs 6.6503 (+0.0219): beats (DM z +2.73) | 6.8199 vs 6.8576 (+0.0377): beats (DM z +3.84) | 6.9620 vs 7.0093 (+0.0474): beats (DM z +4.13) |
| har | variance/pit_ks | 0.0424 vs 0.0459 (+0.0035): beats, noise (boot z +0.73) | 0.0430 vs 0.0513 (+0.0083): beats, noise (boot z +1.53) | 0.0499 vs 0.0623 (+0.0125): beats (boot z +2.30) |
| har | variance/corr_var_err2_spearman | 0.3075 vs 0.2500 (+0.0576): beats (boot z +2.93) | 0.2918 vs 0.2161 (+0.0757): beats (boot z +3.34) | 0.2977 vs 0.2066 (+0.0911): beats (boot z +3.38) |
