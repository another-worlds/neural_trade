# Evaluation report - test split - run `20261202T192208Z-d1f6fa93-34f53647-E_F2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3407 | 0.5352 | 0.3449 |
| accuracy | 0.4982 | 0.5041 | 0.4937 |
| balanced accuracy | 0.5027 | 0.5031 | 0.4996 |
| precision (up) | 0.5178 | 0.5175 | 0.5183 |
| recall / sensitivity (up) | 0.3433 | 0.5382 | 0.3445 |
| specificity (down) | 0.6620 | 0.4680 | 0.6546 |
| F1 (up) | 0.4129 | 0.5277 | 0.4139 |
| MCC | 0.0056 | 0.0062 | -0.0009 |
| AUC | 0.5070 | 0.5079 | 0.5005 |
| Brier | 0.2519 | 0.2521 | 0.2547 |
| ECE (positive class) | 0.0481 | 0.0414 | 0.0533 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 943 / 878 / 1720 / 1804 | 1578 / 1471 / 1294 / 1354 | 1050 / 976 / 1850 / 1998 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.2870 | 0.5852 | 0.5599 |
| Gaussian readout of the raw heads: MCC | -0.0185 | -0.1047 | -0.0979 |
| Gaussian readout of the raw heads: AUC | 0.4811 | 0.4371 | 0.4474 |
| Gaussian readout of the raw heads: Brier | 0.2567 | 0.2590 | 0.2628 |
| Gaussian readout of the raw heads: ECE | 0.0635 | 0.0976 | 0.1078 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 198.55 | 241.14 | 279.11 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 148.29 | 179.86 | 207.55 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0240 | -0.0431 | -0.0757 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0163 | -0.0427 | -0.0725 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0053 | -0.1074 | -0.1015 |
| corr, Spearman, raw heads | -0.0310 | -0.1219 | -0.1080 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -12.03 | -1.33 | -7.66 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.2851 | 0.6032 | 0.5692 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.72 | 127.18 | 145.47 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6583 | 6.8413 | 6.9782 |
| PIT KS | 0.0388 | 0.0348 | 0.0449 |
| var / err^2 Spearman | 0.2470 | 0.2371 | 0.2157 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0256 | [-0.0158, 0.0598] | NOISE |
| h1 | 0.0133 | [-0.0278, 0.0565] | NOISE |
| h2 | -0.0146 | [-0.0563, 0.0330] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6404 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7023 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.4187 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6715 | 0.6325 | 0.5692 | 0.2316 |
| expected if the two signs were independent | 0.5733 | 0.5093 | 0.4778 | 0.1145 |

- P(up) unanimity (all three horizons call the same side): 0.2472
