# Evaluation report - test split - run `20261202T174212Z-d1f6fa93-34f53647-B_F1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3035 | 0.6035 | 0.3778 |
| accuracy | 0.5119 | 0.4850 | 0.5054 |
| balanced accuracy | 0.5174 | 0.4819 | 0.5101 |
| precision (up) | 0.5425 | 0.4997 | 0.5322 |
| recall / sensitivity (up) | 0.3203 | 0.5859 | 0.3875 |
| specificity (down) | 0.7144 | 0.3779 | 0.6327 |
| F1 (up) | 0.4028 | 0.5394 | 0.4485 |
| MCC | 0.0378 | -0.0369 | 0.0208 |
| AUC | 0.5368 | 0.4879 | 0.5156 |
| Brier | 0.2508 | 0.2553 | 0.2534 |
| ECE (positive class) | 0.0492 | 0.0704 | 0.0464 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 880 / 742 / 1856 / 1867 | 1718 / 1720 / 1045 / 1214 | 1181 / 1038 / 1788 / 1867 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.0419 | 0.5533 | 0.2070 |
| Gaussian readout of the raw heads: MCC | 0.0259 | -0.0609 | -0.0160 |
| Gaussian readout of the raw heads: AUC | 0.4768 | 0.4520 | 0.4766 |
| Gaussian readout of the raw heads: Brier | 0.2572 | 0.2548 | 0.2594 |
| Gaussian readout of the raw heads: ECE | 0.0632 | 0.0579 | 0.0702 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 198.98 | 239.03 | 277.38 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 148.27 | 177.98 | 206.31 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0284 | -0.0249 | -0.0625 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0122 | -0.0229 | -0.0429 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0321 | -0.0729 | -0.0753 |
| corr, Spearman, raw heads | -0.0319 | -0.0843 | -0.0599 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -19.50 | -4.94 | -27.38 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.0369 | 0.5594 | 0.2037 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.05 | 127.00 | 145.45 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6647 | 6.8412 | 6.9727 |
| PIT KS | 0.0446 | 0.0294 | 0.0512 |
| var / err^2 Spearman | 0.2234 | 0.2382 | 0.2374 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0394 | [-0.0023, 0.0883] | NOISE |
| h1 | 0.0107 | [-0.0413, 0.0661] | NOISE |
| h2 | 0.0357 | [-0.0068, 0.0787] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.2778 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8318 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.1972 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6833 | 0.6794 | 0.6020 | 0.2855 |
| expected if the two signs were independent | 0.6875 | 0.5139 | 0.5768 | 0.1930 |

- P(up) unanimity (all three horizons call the same side): 0.1386
