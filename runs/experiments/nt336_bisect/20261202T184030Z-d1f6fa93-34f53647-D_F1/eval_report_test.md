# Evaluation report - test split - run `20261202T184030Z-d1f6fa93-34f53647-D_F1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3190 | 0.7174 | 0.1319 |
| accuracy | 0.5121 | 0.4989 | 0.4946 |
| balanced accuracy | 0.5171 | 0.4925 | 0.5085 |
| precision (up) | 0.5408 | 0.5094 | 0.5510 |
| recall / sensitivity (up) | 0.3356 | 0.7101 | 0.1401 |
| specificity (down) | 0.6986 | 0.2749 | 0.8769 |
| F1 (up) | 0.4142 | 0.5932 | 0.2234 |
| MCC | 0.0367 | -0.0167 | 0.0250 |
| AUC | 0.5297 | 0.4978 | 0.4810 |
| Brier | 0.2514 | 0.2556 | 0.2614 |
| ECE (positive class) | 0.0448 | 0.0629 | 0.0814 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 922 / 783 / 1815 / 1825 | 2082 / 2005 / 760 / 850 | 427 / 348 / 2478 / 2621 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4642 | 0.6447 | 0.5089 |
| Gaussian readout of the raw heads: MCC | -0.1029 | -0.1155 | -0.0784 |
| Gaussian readout of the raw heads: AUC | 0.4370 | 0.4297 | 0.4555 |
| Gaussian readout of the raw heads: Brier | 0.2599 | 0.2614 | 0.2602 |
| Gaussian readout of the raw heads: ECE | 0.1017 | 0.1081 | 0.0959 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 200.82 | 243.33 | 277.65 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 149.72 | 181.55 | 206.71 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0475 | -0.0621 | -0.0645 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0457 | -0.0625 | -0.0605 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0952 | -0.1160 | -0.0969 |
| corr, Spearman, raw heads | -0.1107 | -0.1352 | -0.0931 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -4.15 | 0.67 | -9.03 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.4820 | 0.6617 | 0.5239 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.18 | 127.30 | 145.60 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6607 | 6.8375 | 6.9758 |
| PIT KS | 0.0534 | 0.0404 | 0.0510 |
| var / err^2 Spearman | 0.2420 | 0.2371 | 0.2322 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0302 | [-0.0172, 0.0778] | NOISE |
| h1 | 0.0064 | [-0.0364, 0.0448] | NOISE |
| h2 | -0.0433 | [-0.0933, 0.0098] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7116 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.6812 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.5039 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4070 | 0.7920 | 0.4473 | 0.1128 |
| expected if the two signs were independent | 0.5070 | 0.5744 | 0.4824 | 0.0772 |

- P(up) unanimity (all three horizons call the same side): 0.0959
