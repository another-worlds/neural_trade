# Evaluation report - test split - run `20261202T133125Z-55554c6f-dirty-93a5d5d0-NEW_nomon_r1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.5878 | 0.5659 | 0.5569 |
| accuracy | 0.4969 | 0.4882 | 0.4898 |
| balanced accuracy | 0.4945 | 0.4862 | 0.4876 |
| precision (up) | 0.5092 | 0.5025 | 0.5078 |
| recall / sensitivity (up) | 0.5825 | 0.5525 | 0.5449 |
| specificity (down) | 0.4065 | 0.4199 | 0.4303 |
| F1 (up) | 0.5434 | 0.5263 | 0.5257 |
| MCC | -0.0113 | -0.0278 | -0.0249 |
| AUC | 0.5005 | 0.4923 | 0.4853 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0139 | 0.0147 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1600 / 1542 / 1056 / 1147 | 1620 / 1604 / 1161 / 1312 | 1661 / 1610 / 1216 / 1387 |
| Gaussian readout: calls up | 0.3240 | n/a (beta = 0: readout is the constant 0.5) | 0.3301 |
| Gaussian readout: MCC | -0.0049 | n/a (beta = 0: readout is the constant 0.5) | -0.0131 |
| Gaussian readout: AUC | 0.4842 | n/a (beta = 0: readout is the constant 0.5) | 0.4765 |
| Gaussian readout: Brier | 0.2503 | n/a (beta = 0: readout is the constant 0.5) | 0.2520 |
| Gaussian readout: ECE | 0.0157 | n/a (beta = 0: readout is the constant 0.5) | 0.0328 |
| Gaussian readout of the raw heads: calls up | 0.3240 | 0.3093 | 0.3301 |
| Gaussian readout of the raw heads: MCC | -0.0049 | -0.0014 | -0.0131 |
| Gaussian readout of the raw heads: AUC | 0.4842 | 0.4913 | 0.4765 |
| Gaussian readout of the raw heads: Brier | 0.2552 | 0.2561 | 0.2613 |
| Gaussian readout of the raw heads: ECE | 0.0472 | 0.0562 | 0.0789 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.37 | 236.10 | 271.19 |
| RMSE ($), raw heads | 199.02 | 241.38 | 279.78 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.78 | 175.66 | 201.23 |
| MAE ($), raw heads | 147.90 | 179.27 | 207.46 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0016 | n/a (beta = 0: served delta is 0) | -0.0155 |
| skill vs zero, raw heads | -0.0288 | -0.0452 | -0.0809 |
| EV, served | -0.0013 | n/a (beta = 0: served delta is 0) | -0.0126 |
| EV, raw heads | -0.0251 | -0.0363 | -0.0661 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0586 | -0.0671 | -0.0845 |
| corr, Spearman, raw heads | -0.0364 | -0.0488 | -0.0603 |
| mean predicted ($), served | -0.69 | 0.00 | -6.83 |
| mean predicted ($), raw heads | -7.34 | -14.86 | -22.73 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.3065 | 0.2980 | 0.3163 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0941 | 0.0000 | 0.3003 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.21 | 126.59 | 145.89 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6298 | 6.8217 | 6.9679 |
| PIT KS | 0.0428 | 0.0405 | 0.0595 |
| var / err^2 Spearman | 0.2949 | 0.2815 | 0.2905 |
| coverage of the 90% interval | 0.9026 | 0.9059 | 0.9118 |
| width of the 90% interval ($) | 642.82 | 781.37 | 913.03 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0281 | [-0.0150, 0.0793] | NOISE |
| h1 | 0.0079 | [-0.0375, 0.0569] | NOISE |
| h2 | -0.0100 | [-0.0564, 0.0440] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.094 / h1 0.000 / h2 0.300) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7779 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7934 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.5965 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4623 | 0.5332 | 0.5721 | 0.3314 |
| expected if the two signs were independent | 0.4586 | 0.4656 | 0.4744 | 0.2827 |

- P(up) unanimity (all three horizons call the same side): 0.7841
