# Evaluation report - test split - run `20261202T181612Z-d1f6fa93-34f53647-C_F1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.2653 | 0.6958 | 0.3088 |
| accuracy | 0.5108 | 0.4790 | 0.5049 |
| balanced accuracy | 0.5173 | 0.4733 | 0.5122 |
| precision (up) | 0.5465 | 0.4955 | 0.5386 |
| recall / sensitivity (up) | 0.2821 | 0.6698 | 0.3205 |
| specificity (down) | 0.7525 | 0.2767 | 0.7038 |
| F1 (up) | 0.3721 | 0.5696 | 0.4019 |
| MCC | 0.0392 | -0.0581 | 0.0263 |
| AUC | 0.5388 | 0.4686 | 0.5215 |
| Brier | 0.2507 | 0.2559 | 0.2522 |
| ECE (positive class) | 0.0494 | 0.0717 | 0.0431 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 775 / 643 / 1955 / 1972 | 1964 / 2000 / 765 / 968 | 977 / 837 / 1989 / 2071 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5254 | 0.5756 | 0.4743 |
| Gaussian readout of the raw heads: MCC | -0.0848 | -0.0885 | -0.1076 |
| Gaussian readout of the raw heads: AUC | 0.4428 | 0.4326 | 0.4399 |
| Gaussian readout of the raw heads: Brier | 0.2579 | 0.2582 | 0.2589 |
| Gaussian readout of the raw heads: ECE | 0.0857 | 0.0831 | 0.1025 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 199.90 | 240.94 | 275.81 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 149.10 | 179.60 | 205.07 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0380 | -0.0414 | -0.0504 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0389 | -0.0427 | -0.0493 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0849 | -0.1083 | -0.1255 |
| corr, Spearman, raw heads | -0.0990 | -0.1145 | -0.1205 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 8.69 | 5.00 | -3.20 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5391 | 0.5836 | 0.4856 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.14 | 127.33 | 145.46 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6599 | 6.8377 | 6.9729 |
| PIT KS | 0.0510 | 0.0448 | 0.0494 |
| var / err^2 Spearman | 0.2387 | 0.2455 | 0.2248 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0421 | [-0.0003, 0.0823] | NOISE |
| h1 | 0.0117 | [-0.0316, 0.0554] | NOISE |
| h2 | 0.0243 | [-0.0130, 0.0670] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6218 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.6947 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.4183 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3571 | 0.6813 | 0.4699 | 0.0967 |
| expected if the two signs were independent | 0.4809 | 0.5353 | 0.5056 | 0.0826 |

- P(up) unanimity (all three horizons call the same side): 0.1110
