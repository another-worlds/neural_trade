# Evaluation report - test split - run `20261202T134908Z-55554c6f-dirty-93a5d5d0-NEW_nomon_r2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.5257 | 0.6198 | 0.5572 |
| accuracy | 0.5003 | 0.4925 | 0.4976 |
| balanced accuracy | 0.4996 | 0.4890 | 0.4954 |
| precision (up) | 0.5135 | 0.5058 | 0.5148 |
| recall / sensitivity (up) | 0.5253 | 0.6091 | 0.5528 |
| specificity (down) | 0.4738 | 0.3689 | 0.4381 |
| F1 (up) | 0.5193 | 0.5527 | 0.5331 |
| MCC | -0.0009 | -0.0226 | -0.0092 |
| AUC | 0.5038 | 0.5049 | 0.5017 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0139 | 0.0146 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1443 / 1367 / 1231 / 1304 | 1786 / 1745 / 1020 / 1146 | 1685 / 1588 / 1238 / 1363 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4331 | 0.6003 | 0.5678 |
| Gaussian readout of the raw heads: MCC | 0.0515 | -0.0467 | -0.0444 |
| Gaussian readout of the raw heads: AUC | 0.5175 | 0.4867 | 0.4902 |
| Gaussian readout of the raw heads: Brier | 0.2510 | 0.2600 | 0.2701 |
| Gaussian readout of the raw heads: ECE | 0.0213 | 0.0859 | 0.1274 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 197.45 | 243.13 | 288.66 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 146.67 | 181.02 | 213.86 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0126 | -0.0604 | -0.1506 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0117 | -0.0606 | -0.1478 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0309 | -0.0346 | -0.0389 |
| corr, Spearman, raw heads | 0.0320 | -0.0310 | -0.0151 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -2.34 | 0.46 | -7.12 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.4345 | 0.6017 | 0.5788 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.08 | 126.37 | 144.74 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6279 | 6.8158 | 6.9571 |
| PIT KS | 0.0468 | 0.0398 | 0.0486 |
| var / err^2 Spearman | 0.3063 | 0.2962 | 0.2927 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0141 | [-0.0585, 0.0336] | NOISE |
| h1 | 0.0355 | [-0.0142, 0.0904] | NOISE |
| h2 | 0.0013 | [-0.0502, 0.0652] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7168 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8805 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.6280 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6303 | 0.7793 | 0.8633 | 0.5155 |
| expected if the two signs were independent | 0.4942 | 0.5277 | 0.5114 | 0.2708 |

- P(up) unanimity (all three horizons call the same side): 0.7866
