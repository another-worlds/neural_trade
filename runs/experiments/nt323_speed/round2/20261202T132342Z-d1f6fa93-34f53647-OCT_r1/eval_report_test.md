# Evaluation report - test split - run `20261202T132342Z-d1f6fa93-34f53647-OCT_r1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3353 | 0.5745 | 0.4072 |
| accuracy | 0.5093 | 0.4897 | 0.4886 |
| balanced accuracy | 0.5139 | 0.4875 | 0.4921 |
| precision (up) | 0.5346 | 0.5038 | 0.5092 |
| recall / sensitivity (up) | 0.3487 | 0.5624 | 0.3996 |
| specificity (down) | 0.6790 | 0.4127 | 0.5846 |
| F1 (up) | 0.4221 | 0.5315 | 0.4478 |
| MCC | 0.0294 | -0.0252 | -0.0161 |
| AUC | 0.5273 | 0.4958 | 0.4939 |
| Brier | 0.2513 | 0.2538 | 0.2560 |
| ECE (positive class) | 0.0442 | 0.0646 | 0.0591 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 958 / 834 / 1764 / 1789 | 1649 / 1624 / 1141 / 1283 | 1218 / 1174 / 1652 / 1830 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5906 | 0.3737 | 0.5100 |
| Gaussian readout of the raw heads: MCC | -0.1047 | -0.0629 | -0.0986 |
| Gaussian readout of the raw heads: AUC | 0.4346 | 0.4568 | 0.4536 |
| Gaussian readout of the raw heads: Brier | 0.2579 | 0.2567 | 0.2574 |
| Gaussian readout of the raw heads: ECE | 0.0896 | 0.0740 | 0.0924 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 199.83 | 240.49 | 275.25 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 148.95 | 179.41 | 204.95 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0372 | -0.0375 | -0.0462 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0343 | -0.0316 | -0.0393 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0737 | -0.0597 | -0.0742 |
| corr, Spearman, raw heads | -0.1076 | -0.0783 | -0.0918 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -6.11 | -11.05 | -13.18 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6056 | 0.3624 | 0.5166 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.06 | 127.59 | 145.75 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6598 | 6.8429 | 6.9758 |
| PIT KS | 0.0516 | 0.0504 | 0.0533 |
| var / err^2 Spearman | 0.2502 | 0.2399 | 0.2358 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0329 | [-0.0123, 0.0764] | NOISE |
| h1 | 0.0357 | [-0.0073, 0.0827] | NOISE |
| h2 | 0.0044 | [-0.0383, 0.0545] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6758 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.6834 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.4319 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3910 | 0.6052 | 0.4229 | 0.1142 |
| expected if the two signs were independent | 0.4622 | 0.4752 | 0.4969 | 0.0895 |

- P(up) unanimity (all three horizons call the same side): 0.1477
