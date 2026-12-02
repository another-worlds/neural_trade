# Evaluation report - test split - run `20261202T204527Z-a24f52fd-d1d9b985-P12_c`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3811 | 0.5248 | 0.4033 |
| accuracy | 0.5196 | 0.5169 | 0.5065 |
| balanced accuracy | 0.5229 | 0.5162 | 0.5101 |
| precision (up) | 0.5439 | 0.5301 | 0.5314 |
| recall / sensitivity (up) | 0.4033 | 0.5406 | 0.4131 |
| specificity (down) | 0.6424 | 0.4919 | 0.6072 |
| F1 (up) | 0.4632 | 0.5353 | 0.4648 |
| MCC | 0.0471 | 0.0325 | 0.0207 |
| AUC | 0.5366 | 0.5241 | 0.5060 |
| Brier | 0.2497 | 0.2504 | 0.2525 |
| ECE (positive class) | 0.0271 | 0.0214 | 0.0316 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1108 / 929 / 1669 / 1639 | 1585 / 1405 / 1360 / 1347 | 1259 / 1110 / 1716 / 1789 |
| Gaussian readout: calls up | 0.4161 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0008 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4951 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2502 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0153 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4161 | 0.5889 | 0.4729 |
| Gaussian readout of the raw heads: MCC | 0.0008 | -0.0397 | -0.0290 |
| Gaussian readout of the raw heads: AUC | 0.4951 | 0.4531 | 0.4641 |
| Gaussian readout of the raw heads: Brier | 0.2518 | 0.2643 | 0.2618 |
| Gaussian readout of the raw heads: ECE | 0.0260 | 0.0800 | 0.0761 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.28 | 236.10 | 269.11 |
| RMSE ($), raw heads | 197.05 | 246.65 | 281.30 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.76 | 175.66 | 199.93 |
| MAE ($), raw heads | 146.49 | 183.57 | 209.14 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0007 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0085 | -0.0914 | -0.0927 |
| EV, served | -0.0004 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0069 | -0.0925 | -0.0944 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0019 | -0.1050 | -0.1022 |
| corr, Spearman, raw heads | -0.0122 | -0.0853 | -0.0698 |
| mean predicted ($), served | -0.84 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -3.80 | 14.98 | 5.81 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.4208 | 0.5987 | 0.4751 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.2206 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 107.31 | 129.25 | 147.46 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6863 | 6.8813 | 7.0075 |
| PIT KS | 0.0657 | 0.0655 | 0.0679 |
| var / err^2 Spearman | 0.1960 | 0.1663 | 0.1984 |
| coverage of the 90% interval | 0.9031 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 644.98 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0233 | [-0.0169, 0.0590] | NOISE |
| h1 | 0.0229 | [-0.0089, 0.0618] | NOISE |
| h2 | 0.0014 | [-0.0365, 0.0387] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.221 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8108 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.5720 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.4118 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5017 | 0.5958 | 0.4907 | 0.1434 |
| expected if the two signs were independent | 0.5212 | 0.5065 | 0.5055 | 0.1204 |

- P(up) unanimity (all three horizons call the same side): 0.2231
