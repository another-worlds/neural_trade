# Evaluation report - test split - run `20261209T004111Z-c2aeef06-95df26da-nt424m_pair1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.4797 | 0.4222 | 0.3369 |
| accuracy | 0.5051 | 0.5076 | 0.4935 |
| balanced accuracy | 0.5057 | 0.5099 | 0.4997 |
| precision (up) | 0.5199 | 0.5264 | 0.5184 |
| recall / sensitivity (up) | 0.4853 | 0.4318 | 0.3366 |
| specificity (down) | 0.5262 | 0.5881 | 0.6628 |
| F1 (up) | 0.5020 | 0.4744 | 0.4082 |
| MCC | 0.0114 | 0.0201 | -0.0006 |
| AUC | 0.5108 | 0.5138 | 0.4909 |
| AUC unmasked (every bar that moved, no deadband) | 0.5082 | 0.5132 | 0.4956 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0139 | 0.0147 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1333 / 1231 / 1367 / 1414 | 1266 / 1139 / 1626 / 1666 | 1026 / 953 / 1873 / 2022 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6750 | 0.5857 | 0.5552 |
| Gaussian readout of the raw heads: MCC | -0.0394 | -0.0602 | -0.0357 |
| Gaussian readout of the raw heads: AUC | 0.4740 | 0.4545 | 0.4617 |
| Gaussian readout of the raw heads: Brier | 0.2527 | 0.2549 | 0.2578 |
| Gaussian readout of the raw heads: ECE | 0.0437 | 0.0594 | 0.0641 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 197.10 | 238.33 | 275.39 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 146.57 | 177.65 | 204.92 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0090 | -0.0190 | -0.0472 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0097 | -0.0196 | -0.0445 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0222 | -0.0682 | -0.0607 |
| corr, Spearman, raw heads | -0.0285 | -0.0724 | -0.0654 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 2.37 | 1.71 | -6.63 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6964 | 0.5983 | 0.5647 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.33 | 126.77 | 145.37 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6329 | 6.8258 | 6.9695 |
| PIT KS | 0.0511 | 0.0454 | 0.0560 |
| var / err^2 Spearman | 0.3005 | 0.2824 | 0.2845 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0049 | [-0.0426, 0.0501] | NOISE |
| h1 | 0.0194 | [-0.0311, 0.0621] | NOISE |
| h2 | -0.0203 | [-0.0719, 0.0266] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6794 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8798 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.6292 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5515 | 0.4653 | 0.6335 | 0.3332 |
| expected if the two signs were independent | 0.4973 | 0.4850 | 0.4808 | 0.2644 |

- P(up) unanimity (all three horizons call the same side): 0.6881
