# Evaluation report - test split - run `20261202T173427Z-d1f6fa93-34f53647-A_F2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3963 | 0.6814 | 0.2089 |
| accuracy | 0.5081 | 0.4994 | 0.4928 |
| balanced accuracy | 0.5110 | 0.4941 | 0.5039 |
| precision (up) | 0.5279 | 0.5103 | 0.5281 |
| recall / sensitivity (up) | 0.4070 | 0.6756 | 0.2126 |
| specificity (down) | 0.6151 | 0.3125 | 0.7951 |
| F1 (up) | 0.4596 | 0.5814 | 0.3032 |
| MCC | 0.0226 | -0.0127 | 0.0095 |
| AUC | 0.5292 | 0.4990 | 0.4942 |
| Brier | 0.2502 | 0.2532 | 0.2564 |
| ECE (positive class) | 0.0446 | 0.0480 | 0.0656 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1118 / 1000 / 1598 / 1629 | 1981 / 1901 / 864 / 951 | 648 / 579 / 2247 / 2400 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.0973 | 0.7137 | 0.5157 |
| Gaussian readout of the raw heads: MCC | -0.0698 | -0.0774 | -0.0571 |
| Gaussian readout of the raw heads: AUC | 0.4523 | 0.4380 | 0.4615 |
| Gaussian readout of the raw heads: Brier | 0.2567 | 0.2546 | 0.2575 |
| Gaussian readout of the raw heads: ECE | 0.0736 | 0.0639 | 0.0785 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 199.36 | 238.76 | 275.13 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 148.42 | 177.80 | 204.75 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0323 | -0.0226 | -0.0453 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0211 | -0.0241 | -0.0437 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0693 | -0.0933 | -0.0846 |
| corr, Spearman, raw heads | -0.0900 | -0.1076 | -0.0813 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -15.45 | 6.44 | -4.10 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.0913 | 0.7221 | 0.5265 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.04 | 127.29 | 145.51 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6617 | 6.8392 | 6.9737 |
| PIT KS | 0.0473 | 0.0409 | 0.0470 |
| var / err^2 Spearman | 0.2387 | 0.2419 | 0.2197 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0644 | [0.0210, 0.1058] | WORKS |
| h1 | 0.0061 | [-0.0386, 0.0454] | NOISE |
| h2 | -0.0128 | [-0.0575, 0.0264] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5626 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7778 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.3785 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5797 | 0.7709 | 0.4829 | 0.1996 |
| expected if the two signs were independent | 0.5913 | 0.5860 | 0.4846 | 0.1290 |

- P(up) unanimity (all three horizons call the same side): 0.1501
