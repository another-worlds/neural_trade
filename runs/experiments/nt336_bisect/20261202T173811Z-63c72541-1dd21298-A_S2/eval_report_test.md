# Evaluation report - test split - run `20261202T173811Z-63c72541-1dd21298-A_S2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.7068 | 0.0839 | 0.9491 |
| accuracy | 0.5134 | 0.5004 | 0.5112 |
| balanced accuracy | 0.5076 | 0.5126 | 0.4943 |
| precision (up) | 0.5193 | 0.5900 | 0.5159 |
| recall / sensitivity (up) | 0.7142 | 0.0962 | 0.9436 |
| specificity (down) | 0.3010 | 0.9291 | 0.0449 |
| F1 (up) | 0.6014 | 0.1654 | 0.6671 |
| MCC | 0.0167 | 0.0456 | -0.0261 |
| AUC | 0.5122 | 0.5435 | 0.4811 |
| Brier | 0.2500 | 0.2499 | 0.2500 |
| ECE (positive class) | 0.0138 | 0.0191 | 0.0187 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1962 / 1816 / 782 / 785 | 282 / 196 / 2569 / 2650 | 2876 / 2699 / 127 / 172 |
| Gaussian readout: calls up | 0.4501 | 0.7852 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0267 | 0.0453 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5058 | 0.5283 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2510 | 0.2499 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0175 | 0.0255 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4501 | 0.7852 | 0.9471 |
| Gaussian readout of the raw heads: MCC | 0.0267 | 0.0453 | -0.0359 |
| Gaussian readout of the raw heads: AUC | 0.5058 | 0.5283 | 0.4981 |
| Gaussian readout of the raw heads: Brier | 0.2513 | 0.2522 | 0.2605 |
| Gaussian readout of the raw heads: ECE | 0.0209 | 0.0440 | 0.0943 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.89 | 236.07 | 269.11 |
| RMSE ($), raw heads | 197.05 | 236.53 | 273.57 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 146.10 | 175.63 | 199.93 |
| MAE ($), raw heads | 146.23 | 175.93 | 204.84 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0069 | 0.0003 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0085 | -0.0036 | -0.0334 |
| EV, served | -0.0062 | 0.0001 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0077 | -0.0036 | -0.0150 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0030 | 0.0337 | -0.0320 |
| corr, Spearman, raw heads | 0.0025 | 0.0644 | -0.0057 |
| mean predicted ($), served | -1.93 | 0.36 | 0.00 |
| mean predicted ($), raw heads | -2.16 | 18.66 | 50.89 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.4751 | 0.7894 | 0.9472 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.8951 | 0.0196 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.92 | 127.42 | 145.66 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6771 | 6.8762 | 6.9868 |
| PIT KS | 0.0553 | 0.0269 | 0.0374 |
| var / err^2 Spearman | 0.2071 | 0.2116 | 0.1732 |
| coverage of the 90% interval | 0.9069 | 0.9069 | 0.9124 |
| width of the 90% interval ($) | 653.85 | 783.14 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0210 | [-0.0282, 0.0815] | NOISE |
| h1 | 0.0411 | [-0.0113, 0.0941] | NOISE |
| h2 | -0.0256 | [-0.0760, 0.0281] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.895 / h1 0.020 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8121 | 0.0198 | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8747 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.7171 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4605 | 0.2750 | 0.9019 | 0.0708 |
| expected if the two signs were independent | 0.4893 | 0.2594 | 0.9017 | 0.0830 |

- P(up) unanimity (all three horizons call the same side): 0.0528
