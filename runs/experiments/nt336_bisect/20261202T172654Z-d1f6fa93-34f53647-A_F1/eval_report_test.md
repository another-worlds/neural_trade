# Evaluation report - test split - run `20261202T172654Z-d1f6fa93-34f53647-A_F1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3016 | 0.6302 | 0.2894 |
| accuracy | 0.5194 | 0.4811 | 0.5145 |
| balanced accuracy | 0.5249 | 0.4773 | 0.5225 |
| precision (up) | 0.5552 | 0.4967 | 0.5576 |
| recall / sensitivity (up) | 0.3258 | 0.6081 | 0.3110 |
| specificity (down) | 0.7240 | 0.3465 | 0.7339 |
| F1 (up) | 0.4106 | 0.5468 | 0.3993 |
| MCC | 0.0543 | -0.0470 | 0.0495 |
| AUC | 0.5456 | 0.4811 | 0.5256 |
| Brier | 0.2505 | 0.2572 | 0.2530 |
| ECE (positive class) | 0.0470 | 0.0746 | 0.0486 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 895 / 717 / 1881 / 1852 | 1783 / 1807 / 958 / 1149 | 948 / 752 / 2074 / 2100 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3003 | 0.4118 | 0.3204 |
| Gaussian readout of the raw heads: MCC | -0.0979 | -0.0952 | -0.1056 |
| Gaussian readout of the raw heads: AUC | 0.4400 | 0.4364 | 0.4294 |
| Gaussian readout of the raw heads: Brier | 0.2591 | 0.2557 | 0.2608 |
| Gaussian readout of the raw heads: ECE | 0.0959 | 0.0785 | 0.1009 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 200.05 | 239.78 | 277.51 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 149.15 | 178.55 | 206.56 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0395 | -0.0314 | -0.0634 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0319 | -0.0274 | -0.0527 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0781 | -0.1049 | -0.1243 |
| corr, Spearman, raw heads | -0.1008 | -0.1195 | -0.1346 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -11.99 | -8.27 | -18.32 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.3075 | 0.4212 | 0.3308 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.36 | 127.19 | 145.76 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6668 | 6.8394 | 6.9811 |
| PIT KS | 0.0551 | 0.0351 | 0.0489 |
| var / err^2 Spearman | 0.2316 | 0.2342 | 0.2090 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0411 | [-0.0007, 0.0844] | NOISE |
| h1 | -0.0008 | [-0.0409, 0.0451] | NOISE |
| h2 | 0.0269 | [-0.0166, 0.0688] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.3132 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7837 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.1744 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4548 | 0.6133 | 0.5189 | 0.1331 |
| expected if the two signs were independent | 0.5827 | 0.4764 | 0.5714 | 0.1245 |

- P(up) unanimity (all three horizons call the same side): 0.1021
