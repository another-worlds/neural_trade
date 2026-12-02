# Evaluation report - test split - run `20261202T194817Z-d1f6fa93-34f53647-E_F3`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3497 | 0.7450 | 0.1738 |
| accuracy | 0.5087 | 0.4920 | 0.4768 |
| balanced accuracy | 0.5129 | 0.4848 | 0.4892 |
| precision (up) | 0.5324 | 0.5045 | 0.4878 |
| recall / sensitivity (up) | 0.3622 | 0.7302 | 0.1634 |
| specificity (down) | 0.6636 | 0.2394 | 0.8149 |
| F1 (up) | 0.4311 | 0.5967 | 0.2448 |
| MCC | 0.0270 | -0.0348 | -0.0286 |
| AUC | 0.5332 | 0.4890 | 0.4907 |
| Brier | 0.2499 | 0.2551 | 0.2577 |
| ECE (positive class) | 0.0465 | 0.0653 | 0.0857 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 995 / 874 / 1724 / 1752 | 2141 / 2103 / 662 / 791 | 498 / 523 / 2303 / 2550 |
| Gaussian readout: calls up | 0.5233 | n/a (beta = 0: readout is the constant 0.5) | 0.5106 |
| Gaussian readout: MCC | -0.0573 | n/a (beta = 0: readout is the constant 0.5) | -0.0785 |
| Gaussian readout: AUC | 0.4643 | n/a (beta = 0: readout is the constant 0.5) | 0.4578 |
| Gaussian readout: Brier | 0.2518 | n/a (beta = 0: readout is the constant 0.5) | 0.2520 |
| Gaussian readout: ECE | 0.0464 | n/a (beta = 0: readout is the constant 0.5) | 0.0580 |
| Gaussian readout of the raw heads: calls up | 0.5233 | 0.5743 | 0.5106 |
| Gaussian readout of the raw heads: MCC | -0.0573 | -0.0923 | -0.0785 |
| Gaussian readout of the raw heads: AUC | 0.4643 | 0.4432 | 0.4578 |
| Gaussian readout of the raw heads: Brier | 0.2527 | 0.2550 | 0.2569 |
| Gaussian readout of the raw heads: ECE | 0.0528 | 0.0767 | 0.0868 |

beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 197.15 | 236.10 | 270.67 |
| RMSE ($), raw heads | 197.61 | 239.59 | 274.35 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 146.35 | 175.66 | 200.95 |
| MAE ($), raw heads | 146.70 | 178.17 | 203.91 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0096 | n/a (beta = 0: served delta is 0) | -0.0116 |
| skill vs zero, raw heads | -0.0143 | -0.0298 | -0.0394 |
| EV, served | -0.0095 | n/a (beta = 0: served delta is 0) | -0.0117 |
| EV, raw heads | -0.0142 | -0.0303 | -0.0396 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0600 | -0.1185 | -0.0880 |
| corr, Spearman, raw heads | -0.0608 | -0.1030 | -0.0767 |
| mean predicted ($), served | -0.26 | 0.00 | 0.24 |
| mean predicted ($), raw heads | -0.35 | 1.49 | 0.60 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5499 | 0.5920 | 0.5220 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.7415 | 0.0000 | 0.3977 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 107.07 | 128.22 | 147.02 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6695 | 6.8499 | 6.9854 |
| PIT KS | 0.0606 | 0.0578 | 0.0539 |
| var / err^2 Spearman | 0.2388 | 0.2280 | 0.2135 |
| coverage of the 90% interval | 0.9012 | 0.9059 | 0.9139 |
| width of the 90% interval ($) | 642.35 | 781.37 | 920.57 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0673 | [0.0219, 0.1133] | WORKS |
| h1 | -0.0047 | [-0.0460, 0.0349] | NOISE |
| h2 | 0.0178 | [-0.0213, 0.0608] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.741 / h1 0.000 / h2 0.398) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7740 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7691 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.5753 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3677 | 0.6944 | 0.5727 | 0.1287 |
| expected if the two signs were independent | 0.4834 | 0.5480 | 0.4858 | 0.0843 |

- P(up) unanimity (all three horizons call the same side): 0.1212
