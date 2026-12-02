# Evaluation report - test split - run `20261202T214024Z-2fa04183-dirty-93a5d5d0-CLI1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.5661 | 0.6073 | 0.6903 |
| accuracy | 0.5134 | 0.5124 | 0.5051 |
| balanced accuracy | 0.5115 | 0.5092 | 0.4979 |
| precision (up) | 0.5241 | 0.5223 | 0.5174 |
| recall / sensitivity (up) | 0.5774 | 0.6163 | 0.6883 |
| specificity (down) | 0.4457 | 0.4022 | 0.3075 |
| F1 (up) | 0.5495 | 0.5654 | 0.5907 |
| MCC | 0.0233 | 0.0189 | -0.0045 |
| AUC | 0.5074 | 0.5040 | 0.5031 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0139 | 0.0146 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1586 / 1440 / 1158 / 1161 | 1807 / 1653 / 1112 / 1125 | 2098 / 1957 / 869 / 950 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6668 | 0.7028 | 0.6336 |
| Gaussian readout of the raw heads: MCC | -0.0196 | -0.0051 | -0.0151 |
| Gaussian readout of the raw heads: AUC | 0.4902 | 0.4967 | 0.4951 |
| Gaussian readout of the raw heads: Brier | 0.2608 | 0.2673 | 0.2687 |
| Gaussian readout of the raw heads: ECE | 0.0811 | 0.1085 | 0.1183 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 205.99 | 256.11 | 291.57 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 152.58 | 189.15 | 215.35 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.1022 | -0.1767 | -0.1739 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0992 | -0.1642 | -0.1716 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0136 | 0.0072 | 0.0066 |
| corr, Spearman, raw heads | -0.0262 | -0.0260 | -0.0257 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 18.78 | 37.69 | 30.93 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6722 | 0.7108 | 0.6334 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.24 | 126.59 | 143.94 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6302 | 6.8164 | 6.9418 |
| PIT KS | 0.0502 | 0.0396 | 0.0378 |
| var / err^2 Spearman | 0.3069 | 0.2885 | 0.2980 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0087 | [-0.0540, 0.0418] | NOISE |
| h1 | -0.0238 | [-0.0824, 0.0359] | NOISE |
| h2 | -0.0004 | [-0.0623, 0.0601] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8980 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.6223 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.5402 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6668 | 0.8564 | 0.8198 | 0.5933 |
| expected if the two signs were independent | 0.5288 | 0.5506 | 0.5523 | 0.3698 |

- P(up) unanimity (all three horizons call the same side): 0.7528
