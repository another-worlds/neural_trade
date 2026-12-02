# Evaluation report - test split - run `20261202T174601Z-feab7d87-65ee4ad4-P14_a`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.2840 | 0.7536 | 0.1233 |
| accuracy | 0.5179 | 0.4855 | 0.5015 |
| balanced accuracy | 0.5239 | 0.4781 | 0.5158 |
| precision (up) | 0.5560 | 0.5001 | 0.5829 |
| recall / sensitivity (up) | 0.3072 | 0.7323 | 0.1385 |
| specificity (down) | 0.7406 | 0.2239 | 0.8931 |
| F1 (up) | 0.3958 | 0.5943 | 0.2238 |
| MCC | 0.0530 | -0.0509 | 0.0480 |
| AUC | 0.5477 | 0.4796 | 0.5087 |
| Brier | 0.2492 | 0.2555 | 0.2575 |
| ECE (positive class) | 0.0444 | 0.0689 | 0.0775 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 844 / 674 / 1924 / 1903 | 2147 / 2146 / 619 / 785 | 422 / 302 / 2524 / 2626 |
| Gaussian readout: calls up | 0.5364 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.1017 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4486 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2510 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0596 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5364 | 0.7207 | 0.7778 |
| Gaussian readout of the raw heads: MCC | -0.1017 | -0.0972 | -0.0376 |
| Gaussian readout of the raw heads: AUC | 0.4486 | 0.4427 | 0.4581 |
| Gaussian readout of the raw heads: Brier | 0.2533 | 0.2550 | 0.2576 |
| Gaussian readout of the raw heads: ECE | 0.0761 | 0.0750 | 0.0658 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.66 | 236.10 | 269.11 |
| RMSE ($), raw heads | 197.78 | 239.52 | 274.43 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 146.05 | 175.66 | 199.93 |
| MAE ($), raw heads | 147.03 | 178.30 | 205.18 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0046 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0160 | -0.0292 | -0.0400 |
| EV, served | -0.0047 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0164 | -0.0308 | -0.0384 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0619 | -0.1167 | -0.1003 |
| corr, Spearman, raw heads | -0.0849 | -0.1146 | -0.0882 |
| mean predicted ($), served | 0.52 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 1.36 | 9.92 | 28.88 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5551 | 0.7377 | 0.7886 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.3819 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.96 | 128.29 | 146.62 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6719 | 6.8532 | 6.9868 |
| PIT KS | 0.0634 | 0.0633 | 0.0633 |
| var / err^2 Spearman | 0.2518 | 0.2432 | 0.2126 |
| coverage of the 90% interval | 0.9035 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 645.88 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0483 | [0.0114, 0.0959] | WORKS |
| h1 | 0.0046 | [-0.0332, 0.0400] | NOISE |
| h2 | -0.0136 | [-0.0556, 0.0311] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.382 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7406 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7432 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.5471 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3919 | 0.7852 | 0.2605 | 0.0690 |
| expected if the two signs were independent | 0.4740 | 0.6267 | 0.2817 | 0.0420 |

- P(up) unanimity (all three horizons call the same side): 0.1067
