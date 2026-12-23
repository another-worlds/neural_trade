# Evaluation report - test split - run `20261223T044444Z-1a3b3249-dirty-d2a037b4`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.2513 | 0.2041 | 0.2549 |
| accuracy | 0.4870 | 0.4848 | 0.4731 |
| balanced accuracy | 0.4939 | 0.4935 | 0.4823 |
| precision (up) | 0.5019 | 0.4987 | 0.4843 |
| recall / sensitivity (up) | 0.2454 | 0.1978 | 0.2379 |
| specificity (down) | 0.7425 | 0.7892 | 0.7268 |
| F1 (up) | 0.3296 | 0.2833 | 0.3190 |
| MCC | -0.0140 | -0.0162 | -0.0405 |
| AUC | 0.4919 | 0.4866 | 0.4799 |
| AUC unmasked (every bar that moved, no deadband) | 0.4869 | 0.4944 | 0.4838 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0180 | 0.0164 | 0.0270 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 674 / 669 / 1929 / 2073 | 580 / 583 / 2182 / 2352 | 725 / 772 / 2054 / 2323 |
| Gaussian readout: calls up | 0.2385 | 0.2496 | 0.2477 |
| Gaussian readout: MCC | -0.0204 | -0.0510 | -0.0410 |
| Gaussian readout: AUC | 0.4942 | 0.4799 | 0.4749 |
| Gaussian readout: Brier | 0.2505 | 0.2506 | 0.2502 |
| Gaussian readout: ECE | 0.0333 | 0.0415 | 0.0323 |


**No usable direction signal on h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.47 | 236.45 | 269.22 |
| RMSE ($), raw heads | 207.31 | 251.68 | 293.30 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.95 | 175.81 | 200.02 |
| MAE ($), raw heads | 154.52 | 187.56 | 218.20 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0026 | -0.0030 | -0.0009 |
| skill vs zero, raw heads | -0.1163 | -0.1363 | -0.1879 |
| EV, served | -0.0019 | -0.0021 | -0.0005 |
| EV, raw heads | -0.1092 | -0.1187 | -0.1717 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0099 | -0.0131 | -0.0067 |
| corr, Spearman, raw heads | -0.0228 | -0.0405 | -0.0397 |
| mean predicted ($), served | -1.85 | -2.43 | -1.00 |
| mean predicted ($), raw heads | -11.59 | -23.52 | -24.47 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.2217 | 0.2363 | 0.2360 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.1598 | 0.1034 | 0.0409 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.47 | 127.07 | 144.95 |
| CRPSS vs constant variance | 0.0222 | 0.0188 | 0.0196 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0174 | 0.0072 | -0.0015 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0260 | 0.0220 | 0.0218 |
| NLL | 6.6370 | 6.8275 | 6.9607 |
| PIT KS | 0.0548 | 0.0520 | 0.0513 |
| var / err^2 Spearman | 0.3056 | 0.2838 | 0.2870 |
| coverage of the 90% interval | 0.9024 | 0.9066 | 0.9132 |
| width of the 90% interval ($) | 643.24 | 783.27 | 914.66 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0540 | [-0.0009, 0.1021] | NOISE |
| h1 | 0.0382 | [-0.0188, 0.0916] | NOISE |
| h2 | 0.0513 | [-0.0184, 0.1167] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.160 / h1 0.103 / h2 0.041) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8163 | 0.3596 | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8167 | 0.0377 | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.6656 | 0.0058 | 0.3159 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.9074 | 0.9460 | 0.9330 | 0.8668 |
| expected if the two signs were independent | 0.6474 | 0.6617 | 0.6340 | 0.5759 |

- P(up) unanimity (all three horizons call the same side): 0.9219

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96; "not resolved": no noise test could be run on this cell (a block too short for two chunks, or ECE, which the jackknife cannot test), so "beats" there is only the point values. "DM z" (the per-sample loss difference of RMSE and skill, MAE, Brier, accuracy, CRPS, NLL): Diebold-Mariano, batch means: the mean loss difference over the standard error of the means of at most 10 contiguous chunks of at least 720 scored bars, a t test on chunks - 1 degrees of freedom, shown as the normal z with the same p-value (no z on a block under 1440 bars). On a short block "noise" is weak evidence: an oracle sigma against a constant one is told apart in 0.12 of the draws at 1,500 bars, 0.52 at 3,000 and 0.86 at 4,500 (runs/impl_logs/nt-127/dm_floor_check.md). "chunk z" (MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman): paired delete-a-chunk jackknife: the block cut into at most 10 contiguous chunks of at least 720 bars, the model and the baseline rescored with each chunk left out, margin / its jackknife standard error as a t on chunks - 1 degrees of freedom, shown as the normal z with the same p-value (no z on a block under 1440 bars; none for ECE, a sum of absolute values, which the jackknife cannot test). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0140 vs 0.0390 (-0.0530): does not beat, noise (chunk z -1.24) | -0.0162 vs 0.0397 (-0.0558): does not beat, noise (chunk z -1.26) | -0.0405 vs 0.0411 (-0.0816): does not beat, significantly worse (chunk z -2.02) |
| logreg_lags | direction/auc | 0.4919 vs 0.5241 (-0.0322): does not beat, noise (chunk z -1.38) | 0.4866 vs 0.5228 (-0.0362): does not beat, noise (chunk z -1.69) | 0.4799 vs 0.5319 (-0.0519): does not beat, significantly worse (chunk z -2.13) |
| logreg_lags | direction/brier | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -0.61) | 0.2500 vs 0.2493 (-0.0007): does not beat, noise (DM z -0.91) | 0.2500 vs 0.2492 (-0.0008): does not beat, noise (DM z -0.87) |
| logreg_lags | direction/ece_pos | 0.0180 vs 0.0211 (+0.0031): beats, not resolved (no noise test) | 0.0164 vs 0.0197 (+0.0033): beats, not resolved (no noise test) | 0.0270 vs 0.0231 (-0.0039): does not beat, not resolved (no noise test) |
| logreg_lags | direction/acc | 0.4870 vs 0.5160 (-0.0290): does not beat, noise (DM z -1.17) | 0.4848 vs 0.5166 (-0.0318): does not beat, noise (DM z -1.54) | 0.4731 vs 0.5157 (-0.0426): does not beat, noise (DM z -1.61) |
| logreg_lags | direction/bal_acc | 0.4939 vs 0.5190 (-0.0251): does not beat, noise (chunk z -1.31) | 0.4935 vs 0.5195 (-0.0260): does not beat, noise (chunk z -1.43) | 0.4823 vs 0.5200 (-0.0377): does not beat, significantly worse (chunk z -2.25) |
| contrarian | direction/mcc | -0.0140 vs 0.0489 (-0.0629): does not beat, noise (chunk z -1.31) | -0.0162 vs 0.0646 (-0.0807): does not beat, noise (chunk z -1.42) | -0.0405 vs 0.0889 (-0.1294): does not beat, significantly worse (chunk z -2.23) |
| contrarian | direction/auc | 0.4919 vs 0.5283 (-0.0364): does not beat, noise (chunk z -1.41) | 0.4866 vs 0.5475 (-0.0609): does not beat, significantly worse (chunk z -2.04) | 0.4799 vs 0.5652 (-0.0853): does not beat, significantly worse (chunk z -2.22) |
| contrarian | direction/brier | 0.2500 vs 0.2498 (-0.0003): does not beat, noise (DM z -0.34) | 0.2500 vs 0.2486 (-0.0014): does not beat, significantly worse (DM z -2.16) | 0.2500 vs 0.2488 (-0.0012): does not beat, significantly worse (DM z -2.69) |
| contrarian | direction/ece_pos | 0.0180 vs 0.0217 (+0.0038): beats, not resolved (no noise test) | 0.0164 vs 0.0207 (+0.0044): beats, not resolved (no noise test) | 0.0270 vs 0.0240 (-0.0030): does not beat, not resolved (no noise test) |
| contrarian | direction/acc | 0.4870 vs 0.5205 (-0.0335): does not beat, noise (DM z -1.38) | 0.4848 vs 0.5280 (-0.0432): does not beat, noise (DM z -1.46) | 0.4731 vs 0.5337 (-0.0606): does not beat, significantly worse (DM z -1.99) |
| contrarian | direction/bal_acc | 0.4939 vs 0.5238 (-0.0299): does not beat, noise (chunk z -1.39) | 0.4935 vs 0.5314 (-0.0379): does not beat, noise (chunk z -1.58) | 0.4823 vs 0.5410 (-0.0587): does not beat, significantly worse (chunk z -2.38) |
| class_prior | direction/mcc | -0.0140 vs 0.0000 (-0.0140): does not beat, noise (chunk z -0.38) | -0.0162 vs 0.0000 (-0.0162): does not beat, noise (chunk z -0.34) | -0.0405 vs 0.0000 (-0.0405): does not beat, noise (chunk z -0.81) |
| class_prior | direction/auc | 0.4919 vs 0.5000 (-0.0081): does not beat, noise (chunk z -0.40) | 0.4866 vs 0.5000 (-0.0134): does not beat, noise (chunk z -0.59) | 0.4799 vs 0.5000 (-0.0201): does not beat, noise (chunk z -0.72) |
| class_prior | direction/brier | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.58) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.82) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.84) |
| class_prior | direction/ece_pos | 0.0180 vs 0.0208 (+0.0029): beats, not resolved (no noise test) | 0.0164 vs 0.0196 (+0.0032): beats, not resolved (no noise test) | 0.0270 vs 0.0234 (-0.0036): does not beat, not resolved (no noise test) |
| class_prior | direction/acc | 0.4870 vs 0.4861 (+0.0009): beats, noise (DM z +0.04) | 0.4848 vs 0.4853 (-0.0005): does not beat, noise (DM z -0.02) | 0.4731 vs 0.4811 (-0.0080): does not beat, noise (DM z -0.32) |
| class_prior | direction/bal_acc | 0.4939 vs 0.5000 (-0.0061): does not beat, noise (chunk z -0.39) | 0.4935 vs 0.5000 (-0.0065): does not beat, noise (chunk z -0.35) | 0.4823 vs 0.5000 (-0.0177): does not beat, noise (chunk z -0.84) |
| zero_delta | delta/rmse | 196.47 vs 196.21 (-0.25, -0.13%): does not beat, noise (DM z -0.40) | 236.45 vs 236.10 (-0.35, -0.15%): does not beat, noise (DM z -0.67) | 269.22 vs 269.11 (-0.12, -0.04%): does not beat, noise (DM z -0.40) |
| zero_delta | delta/mae | 145.95 vs 145.66 (-0.29, -0.20%): does not beat, noise (DM z -0.92) | 175.81 vs 175.66 (-0.15, -0.09%): does not beat, noise (DM z -0.52) | 200.02 vs 199.93 (-0.09, -0.04%): does not beat, noise (DM z -0.50) |
| mean_delta | delta/rmse | 196.47 vs 196.24 (-0.23, -0.12%): does not beat, noise (DM z -0.36) | 236.45 vs 236.14 (-0.31, -0.13%): does not beat, noise (DM z -0.59) | 269.22 vs 269.17 (-0.05, -0.02%): does not beat, noise (DM z -0.17) |
| mean_delta | delta/mae | 145.95 vs 145.68 (-0.27, -0.19%): does not beat, noise (DM z -0.88) | 175.81 vs 175.69 (-0.12, -0.07%): does not beat, noise (DM z -0.44) | 200.02 vs 199.97 (-0.04, -0.02%): does not beat, noise (DM z -0.27) |
| const_var | variance/crps | 105.47 vs 107.87 (+2.40, +2.22%): beats (DM z +2.04) | 127.07 vs 129.50 (+2.43, +1.88%): beats, noise (DM z +1.92) | 144.95 vs 147.86 (+2.91, +1.96%): beats (DM z +2.01) |
| const_var | variance/nll | 6.6370 vs 6.7057 (+0.0688): beats (DM z +2.44) | 6.8275 vs 6.8904 (+0.0629): beats (DM z +2.31) | 6.9607 vs 7.0219 (+0.0612): beats (DM z +2.25) |
| const_var | variance/pit_ks | 0.0548 vs 0.0663 (+0.0115): beats, noise (chunk z +1.03) | 0.0520 vs 0.0614 (+0.0094): beats, noise (chunk z +0.71) | 0.0513 vs 0.0644 (+0.0131): beats, noise (chunk z +0.97) |
| const_var | variance/corr_var_err2_spearman | 0.3056 vs 0.0000 (+0.3056): beats (chunk z +3.36) | 0.2838 vs 0.0000 (+0.2838): beats (chunk z +3.38) | 0.2870 vs 0.0000 (+0.2870): beats (chunk z +3.45) |
| rv_gauss | variance/crps | 105.47 vs 105.07 (-0.40, -0.38%): does not beat, noise (DM z -1.08) | 127.07 vs 126.64 (-0.42, -0.33%): does not beat, noise (DM z -0.84) | 144.95 vs 144.64 (-0.31, -0.22%): does not beat, noise (DM z -0.49) |
| rv_gauss | variance/nll | 6.6370 vs 6.6613 (+0.0243): beats, noise (DM z +1.77) | 6.8275 vs 6.8591 (+0.0316): beats, noise (DM z +1.87) | 6.9607 vs 6.9888 (+0.0281): beats (DM z +2.37) |
| rv_gauss | variance/pit_ks | 0.0548 vs 0.0212 (-0.0336): does not beat, significantly worse (chunk z -2.99) | 0.0520 vs 0.0185 (-0.0335): does not beat, significantly worse (chunk z -2.84) | 0.0513 vs 0.0245 (-0.0268): does not beat, significantly worse (chunk z -2.14) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3056 vs 0.2861 (+0.0195): beats, noise (chunk z +1.80) | 0.2838 vs 0.2711 (+0.0126): beats, noise (chunk z +1.19) | 0.2870 vs 0.2680 (+0.0190): beats, noise (chunk z +1.26) |
| har | variance/crps | 105.47 vs 106.00 (+0.53, +0.50%): beats, noise (DM z +1.13) | 127.07 vs 128.57 (+1.50, +1.17%): beats (DM z +2.31) | 144.95 vs 148.09 (+3.13, +2.12%): beats (DM z +2.96) |
| har | variance/nll | 6.6370 vs 6.6503 (+0.0133): beats, noise (DM z +1.46) | 6.8275 vs 6.8576 (+0.0301): beats (DM z +2.57) | 6.9607 vs 7.0093 (+0.0486): beats (DM z +2.70) |
| har | variance/pit_ks | 0.0548 vs 0.0459 (-0.0088): does not beat, noise (chunk z -1.12) | 0.0520 vs 0.0513 (-0.0007): does not beat, noise (chunk z -0.09) | 0.0513 vs 0.0623 (+0.0111): beats, noise (chunk z +1.13) |
| har | variance/corr_var_err2_spearman | 0.3056 vs 0.2500 (+0.0556): beats (chunk z +2.73) | 0.2838 vs 0.2161 (+0.0677): beats (chunk z +2.57) | 0.2870 vs 0.2066 (+0.0804): beats (chunk z +2.72) |
