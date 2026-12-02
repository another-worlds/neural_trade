# Evaluation report - test split - run `20261202T182845Z-feab7d87-65ee4ad4-P14_c`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.7422 | 0.3300 | 0.4716 |
| accuracy | 0.5255 | 0.4997 | 0.4886 |
| balanced accuracy | 0.5188 | 0.5047 | 0.4897 |
| precision (up) | 0.5266 | 0.5218 | 0.5079 |
| recall / sensitivity (up) | 0.7605 | 0.3346 | 0.4616 |
| specificity (down) | 0.2771 | 0.6749 | 0.5177 |
| F1 (up) | 0.6223 | 0.4077 | 0.4837 |
| MCC | 0.0430 | 0.0100 | -0.0207 |
| AUC | 0.5314 | 0.5180 | 0.4928 |
| Brier | 0.2490 | 0.2525 | 0.2531 |
| ECE (positive class) | 0.0216 | 0.0442 | 0.0510 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 2089 / 1878 / 720 / 658 | 981 / 899 / 1866 / 1951 | 1407 / 1363 / 1463 / 1641 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.6932 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0096 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.4865 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2508 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0089 |
| Gaussian readout of the raw heads: calls up | 0.6533 | 0.7794 | 0.6932 |
| Gaussian readout of the raw heads: MCC | 0.0136 | 0.0008 | 0.0096 |
| Gaussian readout of the raw heads: AUC | 0.5125 | 0.4857 | 0.4865 |
| Gaussian readout of the raw heads: Brier | 0.2498 | 0.2513 | 0.2529 |
| Gaussian readout of the raw heads: ECE | 0.0073 | 0.0194 | 0.0277 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.75 |
| RMSE ($), raw heads | 195.90 | 236.78 | 271.23 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 200.31 |
| MAE ($), raw heads | 145.61 | 176.20 | 201.65 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0048 |
| skill vs zero, raw heads | 0.0032 | -0.0057 | -0.0158 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0061 |
| EV, raw heads | 0.0023 | -0.0072 | -0.0179 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0481 | -0.0158 | -0.0410 |
| corr, Spearman, raw heads | 0.0329 | -0.0046 | -0.0297 |
| mean predicted ($), served | 0.00 | 0.00 | 4.95 |
| mean predicted ($), raw heads | 4.31 | 11.34 | 10.34 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6336 | 0.7888 | 0.7026 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.4788 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 107.04 | 129.10 | 146.77 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6746 | 6.8709 | 6.9882 |
| PIT KS | 0.0681 | 0.0738 | 0.0618 |
| var / err^2 Spearman | 0.2557 | 0.2493 | 0.2309 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9117 |
| width of the 90% interval ($) | 643.12 | 781.37 | 914.13 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0556 | [0.0106, 0.1040] | WORKS |
| h1 | 0.0319 | [-0.0051, 0.0802] | NOISE |
| h2 | 0.0011 | [-0.0378, 0.0367] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.479) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8331 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7025 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.5486 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5504 | 0.4479 | 0.4747 | 0.0989 |
| expected if the two signs were independent | 0.5652 | 0.4102 | 0.4837 | 0.0873 |

- P(up) unanimity (all three horizons call the same side): 0.1421
