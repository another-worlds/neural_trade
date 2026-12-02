# Evaluation report - test split - run `20261202T131955Z-55554c6f-28c04e42-OLD_r1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.4539 | 0.6352 | 0.5890 |
| accuracy | 0.5209 | 0.4778 | 0.5155 |
| balanced accuracy | 0.5222 | 0.4738 | 0.5121 |
| precision (up) | 0.5383 | 0.4941 | 0.5292 |
| recall / sensitivity (up) | 0.4754 | 0.6098 | 0.6007 |
| specificity (down) | 0.5689 | 0.3378 | 0.4236 |
| F1 (up) | 0.5049 | 0.5459 | 0.5627 |
| MCC | 0.0445 | -0.0544 | 0.0247 |
| AUC | 0.5446 | 0.4766 | 0.5134 |
| Brier | 0.2500 | 0.2500 | 0.2498 |
| ECE (positive class) | 0.0208 | 0.0223 | 0.0179 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1306 / 1120 / 1478 / 1441 | 1788 / 1831 / 934 / 1144 | 1831 / 1629 / 1197 / 1217 |
| Gaussian readout: calls up | 0.5235 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0854 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4520 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2514 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0544 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5235 | 0.6389 | 0.5225 |
| Gaussian readout of the raw heads: MCC | -0.0854 | -0.1012 | -0.0535 |
| Gaussian readout of the raw heads: AUC | 0.4520 | 0.4357 | 0.4668 |
| Gaussian readout of the raw heads: Brier | 0.2550 | 0.2529 | 0.2558 |
| Gaussian readout of the raw heads: ECE | 0.0764 | 0.0643 | 0.0744 |


**No usable direction signal on h0, h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.98 | 236.10 | 269.11 |
| RMSE ($), raw heads | 198.95 | 237.98 | 273.70 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 146.25 | 175.66 | 199.93 |
| MAE ($), raw heads | 147.92 | 177.18 | 203.11 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0078 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0281 | -0.0160 | -0.0345 |
| EV, served | -0.0076 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0274 | -0.0167 | -0.0354 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0872 | -0.1203 | -0.0845 |
| corr, Spearman, raw heads | -0.0862 | -0.1101 | -0.0683 |
| mean predicted ($), served | -0.67 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -1.87 | 2.37 | 2.94 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5441 | 0.6512 | 0.5363 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.3598 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 107.35 | 128.34 | 145.73 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6790 | 6.8552 | 6.9756 |
| PIT KS | 0.0686 | 0.0625 | 0.0522 |
| var / err^2 Spearman | 0.2485 | 0.2389 | 0.2252 |
| coverage of the 90% interval | 0.9053 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 647.33 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0714 | [0.0319, 0.1101] | WORKS |
| h1 | 0.0188 | [-0.0219, 0.0535] | NOISE |
| h2 | 0.0127 | [-0.0272, 0.0503] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.360 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.3347 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8185 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.2166 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3485 | 0.6697 | 0.5462 | 0.1088 |
| expected if the two signs were independent | 0.4943 | 0.5464 | 0.5066 | 0.1147 |

- P(up) unanimity (all three horizons call the same side): 0.1669
