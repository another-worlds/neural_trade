# Evaluation report - test split - run `20261202T213019Z-2fa04183-09778eb4`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.4110 | 0.3797 | 0.4219 |
| accuracy | 0.4937 | 0.4996 | 0.4913 |
| balanced accuracy | 0.4962 | 0.5031 | 0.4943 |
| precision (up) | 0.5093 | 0.5187 | 0.5121 |
| recall / sensitivity (up) | 0.4074 | 0.3827 | 0.4163 |
| specificity (down) | 0.5851 | 0.6235 | 0.5722 |
| F1 (up) | 0.4527 | 0.4404 | 0.4593 |
| MCC | -0.0077 | 0.0064 | -0.0116 |
| AUC | 0.4973 | 0.5017 | 0.4825 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0140 | 0.0147 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1119 / 1078 / 1520 / 1628 | 1122 / 1041 / 1724 / 1810 | 1269 / 1209 / 1617 / 1779 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6666 | 0.6444 | 0.6471 |
| Gaussian readout of the raw heads: MCC | -0.0295 | -0.0369 | -0.0537 |
| Gaussian readout of the raw heads: AUC | 0.4922 | 0.4784 | 0.4784 |
| Gaussian readout of the raw heads: Brier | 0.2625 | 0.2623 | 0.2669 |
| Gaussian readout of the raw heads: ECE | 0.0730 | 0.0777 | 0.1022 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 207.59 | 248.92 | 292.75 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 152.96 | 184.02 | 215.86 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.1194 | -0.1116 | -0.1834 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.1114 | -0.1064 | -0.1752 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0501 | -0.0686 | -0.0912 |
| corr, Spearman, raw heads | -0.0189 | -0.0481 | -0.0579 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -12.40 | -10.33 | -15.46 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6886 | 0.6620 | 0.6632 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.62 | 127.04 | 145.85 |
| CRPSS vs constant variance | 0.0208 | 0.0190 | 0.0136 |
| NLL | 6.6400 | 6.8283 | 6.9747 |
| PIT KS | 0.0555 | 0.0508 | 0.0589 |
| var / err^2 Spearman | 0.2978 | 0.2830 | 0.2727 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0027 | [-0.0579, 0.0589] | NOISE |
| h1 | -0.0200 | [-0.0860, 0.0512] | NOISE |
| h2 | -0.0764 | [-0.1491, -0.0013] | INVERTED |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8036 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.9099 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.7351 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7105 | 0.6609 | 0.7685 | 0.5983 |
| expected if the two signs were independent | 0.4698 | 0.4628 | 0.4792 | 0.3559 |

- P(up) unanimity (all three horizons call the same side): 0.8459

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0077 vs 0.0390 (-0.0467): does not beat, noise (boot z -1.29) | 0.0064 vs 0.0397 (-0.0333): does not beat, noise (boot z -0.87) | -0.0116 vs 0.0411 (-0.0527): does not beat, noise (boot z -1.22) |
| logreg_lags | direction/auc | 0.4973 vs 0.5241 (-0.0268): does not beat, noise (boot z -1.27) | 0.5017 vs 0.5228 (-0.0211): does not beat, noise (boot z -0.93) | 0.4825 vs 0.5319 (-0.0494): does not beat, noise (boot z -1.83) |
| logreg_lags | direction/brier | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -0.46) | 0.2500 vs 0.2493 (-0.0007): does not beat, noise (DM z -0.71) | 0.2500 vs 0.2492 (-0.0008): does not beat, noise (DM z -1.09) |
| logreg_lags | direction/ece_pos | 0.0140 vs 0.0211 (+0.0071): beats, noise (boot z +0.80) | 0.0147 vs 0.0197 (+0.0050): beats, noise (boot z +0.61) | 0.0189 vs 0.0231 (+0.0042): beats, noise (boot z +0.47) |
| logreg_lags | direction/acc | 0.4937 vs 0.5160 (-0.0223): does not beat, noise (DM z -1.30) | 0.4996 vs 0.5166 (-0.0170): does not beat, noise (DM z -0.96) | 0.4913 vs 0.5157 (-0.0243): does not beat, noise (DM z -1.10) |
| logreg_lags | direction/bal_acc | 0.4962 vs 0.5190 (-0.0228): does not beat, noise (boot z -1.28) | 0.5031 vs 0.5195 (-0.0164): does not beat, noise (boot z -0.88) | 0.4943 vs 0.5200 (-0.0258): does not beat, noise (boot z -1.21) |
| class_prior | direction/mcc | -0.0077 vs 0.0000 (-0.0077): does not beat, noise (boot z -0.26) | 0.0064 vs 0.0000 (+0.0064): beats, noise (boot z +0.19) | -0.0116 vs 0.0000 (-0.0116): does not beat, noise (boot z -0.34) |
| class_prior | direction/auc | 0.4973 vs 0.5000 (-0.0027): does not beat, noise (boot z -0.15) | 0.5017 vs 0.5000 (+0.0017): beats, noise (boot z +0.08) | 0.4825 vs 0.5000 (-0.0175): does not beat, noise (boot z -0.81) |
| class_prior | direction/brier | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.99) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.86) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.93) |
| class_prior | direction/ece_pos | 0.0140 vs 0.0208 (+0.0069): beats, noise (boot z +0.76) | 0.0147 vs 0.0196 (+0.0049): beats, noise (boot z +0.59) | 0.0189 vs 0.0234 (+0.0045): beats, noise (boot z +0.48) |
| class_prior | direction/acc | 0.4937 vs 0.4861 (+0.0077): beats, noise (DM z +0.37) | 0.4996 vs 0.4853 (+0.0142): beats, noise (DM z +0.65) | 0.4913 vs 0.4811 (+0.0102): beats, noise (DM z +0.40) |
| class_prior | direction/bal_acc | 0.4962 vs 0.5000 (-0.0038): does not beat, noise (boot z -0.26) | 0.5031 vs 0.5000 (+0.0031): beats, noise (boot z +0.19) | 0.4943 vs 0.5000 (-0.0057): does not beat, noise (boot z -0.34) |
| zero_delta | delta/rmse | 196.21 vs 196.21 (+0.00, +0.00%): does not beat | 236.10 vs 236.10 (+0.00, +0.00%): does not beat | 269.11 vs 269.11 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 145.66 vs 145.66 (+0.00, +0.00%): does not beat | 175.66 vs 175.66 (+0.00, +0.00%): does not beat | 199.93 vs 199.93 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 196.21 vs 196.24 (+0.02, +0.01%): beats, noise (DM z +1.05) | 236.10 vs 236.14 (+0.04, +0.02%): beats, noise (DM z +1.09) | 269.11 vs 269.17 (+0.06, +0.02%): beats, noise (DM z +1.12) |
| mean_delta | delta/mae | 145.66 vs 145.68 (+0.02, +0.01%): beats, noise (DM z +1.01) | 175.66 vs 175.69 (+0.03, +0.02%): beats, noise (DM z +0.94) | 199.93 vs 199.97 (+0.05, +0.02%): beats, noise (DM z +0.91) |
| const_var | variance/crps | 105.62 vs 107.87 (+2.25, +2.08%): beats (DM z +5.52) | 127.04 vs 129.50 (+2.46, +1.90%): beats (DM z +4.80) | 145.85 vs 147.86 (+2.01, +1.36%): beats (DM z +2.88) |
| const_var | variance/nll | 6.6400 vs 6.7057 (+0.0657): beats (DM z +4.63) | 6.8283 vs 6.8904 (+0.0621): beats (DM z +4.03) | 6.9747 vs 7.0219 (+0.0472): beats (DM z +2.96) |
| const_var | variance/pit_ks | 0.0555 vs 0.0663 (+0.0108): beats, noise (boot z +1.77) | 0.0508 vs 0.0614 (+0.0107): beats, noise (boot z +1.54) | 0.0589 vs 0.0644 (+0.0055): beats, noise (boot z +0.83) |
| const_var | variance/corr_var_err2_spearman | 0.2978 vs 0.0000 (+0.2978): beats (boot z +8.90) | 0.2830 vs 0.0000 (+0.2830): beats (boot z +7.51) | 0.2727 vs 0.0000 (+0.2727): beats (boot z +6.72) |
