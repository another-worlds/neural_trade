# Evaluation report - test split - run `20261202T200211Z-a24f52fd-d1d9b985-P12_a`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.4881 | 0.4488 | 0.6018 |
| accuracy | 0.5020 | 0.4961 | 0.4997 |
| balanced accuracy | 0.5023 | 0.4975 | 0.4958 |
| precision (up) | 0.5163 | 0.5119 | 0.5154 |
| recall / sensitivity (up) | 0.4904 | 0.4465 | 0.5978 |
| specificity (down) | 0.5142 | 0.5486 | 0.3938 |
| F1 (up) | 0.5030 | 0.4770 | 0.5535 |
| MCC | 0.0046 | -0.0049 | -0.0086 |
| AUC | 0.5146 | 0.4891 | 0.4948 |
| Brier | 0.2518 | 0.2550 | 0.2526 |
| ECE (positive class) | 0.0446 | 0.0490 | 0.0415 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1347 / 1262 / 1336 / 1400 | 1309 / 1248 / 1517 / 1623 | 1822 / 1713 / 1113 / 1226 |
| Gaussian readout: calls up | 0.4907 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0188 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4942 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0139 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4907 | 0.4573 | 0.3900 |
| Gaussian readout of the raw heads: MCC | -0.0188 | -0.1020 | -0.0599 |
| Gaussian readout of the raw heads: AUC | 0.4942 | 0.4432 | 0.4698 |
| Gaussian readout of the raw heads: Brier | 0.2530 | 0.2604 | 0.2562 |
| Gaussian readout of the raw heads: ECE | 0.0473 | 0.1046 | 0.0754 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.22 | 236.10 | 269.11 |
| RMSE ($), raw heads | 198.26 | 242.55 | 274.42 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.67 | 175.66 | 199.93 |
| MAE ($), raw heads | 147.18 | 180.86 | 203.67 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0001 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0209 | -0.0553 | -0.0399 |
| EV, served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0203 | -0.0548 | -0.0377 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0007 | -0.0914 | -0.0913 |
| corr, Spearman, raw heads | -0.0152 | -0.0932 | -0.0646 |
| mean predicted ($), served | -0.08 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -1.86 | -1.67 | -5.38 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5207 | 0.4686 | 0.3923 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0434 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 107.03 | 129.09 | 146.65 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6852 | 6.8819 | 7.0013 |
| PIT KS | 0.0633 | 0.0637 | 0.0556 |
| var / err^2 Spearman | 0.1873 | 0.1460 | 0.1635 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 642.57 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0454 | [0.0014, 0.0851] | WORKS |
| h1 | -0.0107 | [-0.0538, 0.0313] | NOISE |
| h2 | 0.0112 | [-0.0303, 0.0550] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.043 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7260 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.4364 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.2478 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4802 | 0.6613 | 0.5008 | 0.1341 |
| expected if the two signs were independent | 0.4991 | 0.5029 | 0.4796 | 0.1060 |

- P(up) unanimity (all three horizons call the same side): 0.1609
