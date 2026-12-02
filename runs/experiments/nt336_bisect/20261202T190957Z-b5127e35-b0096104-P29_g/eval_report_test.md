# Evaluation report - test split - run `20261202T190957Z-b5127e35-b0096104-P29_g`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.7283 | 0.1603 | 0.7336 |
| accuracy | 0.5210 | 0.5045 | 0.4898 |
| balanced accuracy | 0.5147 | 0.5144 | 0.4809 |
| precision (up) | 0.5240 | 0.5597 | 0.5059 |
| recall / sensitivity (up) | 0.7426 | 0.1743 | 0.7152 |
| specificity (down) | 0.2868 | 0.8546 | 0.2466 |
| F1 (up) | 0.6145 | 0.2658 | 0.5926 |
| MCC | 0.0330 | 0.0394 | -0.0431 |
| AUC | 0.5229 | 0.5279 | 0.4693 |
| Brier | 0.2513 | 0.2551 | 0.2564 |
| ECE (positive class) | 0.0425 | 0.0641 | 0.0626 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 2040 / 1853 / 745 / 707 | 511 / 402 / 2363 / 2421 | 2180 / 2129 / 697 / 868 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.4567 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0486 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5216 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2514 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0267 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7008 | 0.4567 | 0.8732 |
| Gaussian readout of the raw heads: MCC | 0.0603 | 0.0486 | -0.0271 |
| Gaussian readout of the raw heads: AUC | 0.5321 | 0.5216 | 0.4974 |
| Gaussian readout of the raw heads: Brier | 0.2497 | 0.2514 | 0.2518 |
| Gaussian readout of the raw heads: ECE | 0.0168 | 0.0267 | 0.0433 |

beta = 0 for h0, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 237.19 | 269.11 |
| RMSE ($), raw heads | 196.42 | 237.19 | 270.07 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 176.11 | 199.93 |
| MAE ($), raw heads | 145.72 | 176.11 | 200.70 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0093 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0021 | -0.0093 | -0.0072 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0070 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0029 | -0.0070 | -0.0079 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0391 | 0.0026 | -0.0155 |
| corr, Spearman, raw heads | 0.0408 | 0.0219 | -0.0101 |
| mean predicted ($), served | 0.00 | -5.24 | 0.00 |
| mean predicted ($), raw heads | 9.50 | -5.24 | 22.24 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.7215 | 0.4695 | 0.8747 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 1.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.26 | 128.13 | 145.72 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6730 | 6.8956 | 6.9892 |
| PIT KS | 0.0470 | 0.0301 | 0.0376 |
| var / err^2 Spearman | 0.2021 | 0.1973 | 0.1844 |
| coverage of the 90% interval | 0.9027 | 0.9087 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 796.63 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0365 | [-0.0138, 0.0935] | NOISE |
| h1 | 0.0129 | [-0.0361, 0.0613] | NOISE |
| h2 | -0.0082 | [-0.0583, 0.0405] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 1.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.3747 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7271 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.1627 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6030 | 0.5287 | 0.6663 | 0.1996 |
| expected if the two signs were independent | 0.6046 | 0.5206 | 0.6744 | 0.1768 |

- P(up) unanimity (all three horizons call the same side): 0.0775
