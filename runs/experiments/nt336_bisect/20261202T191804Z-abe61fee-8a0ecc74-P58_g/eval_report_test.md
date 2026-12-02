# Evaluation report - test split - run `20261202T191804Z-abe61fee-8a0ecc74-P58_g`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.2941 | 0.7600 | 0.2669 |
| accuracy | 0.5007 | 0.5159 | 0.4876 |
| balanced accuracy | 0.5064 | 0.5083 | 0.4964 |
| precision (up) | 0.5248 | 0.5201 | 0.5121 |
| recall / sensitivity (up) | 0.3003 | 0.7681 | 0.2635 |
| specificity (down) | 0.7125 | 0.2485 | 0.7293 |
| F1 (up) | 0.3820 | 0.6202 | 0.3479 |
| MCC | 0.0140 | 0.0194 | -0.0082 |
| AUC | 0.5222 | 0.5270 | 0.4923 |
| Brier | 0.2500 | 0.2500 | 0.2514 |
| ECE (positive class) | 0.0140 | 0.0158 | 0.0319 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 825 / 747 / 1851 / 1922 | 2252 / 2078 / 687 / 680 | 803 / 765 / 2061 / 2245 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.2992 | 0.5994 | 0.4419 |
| Gaussian readout of the raw heads: MCC | -0.0293 | -0.0764 | -0.0446 |
| Gaussian readout of the raw heads: AUC | 0.4744 | 0.4609 | 0.4693 |
| Gaussian readout of the raw heads: Brier | 0.2539 | 0.2539 | 0.2581 |
| Gaussian readout of the raw heads: ECE | 0.0449 | 0.0609 | 0.0739 |


**No usable direction signal on h0, h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 197.84 | 238.86 | 276.96 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 147.24 | 177.77 | 205.51 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0167 | -0.0235 | -0.0592 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0134 | -0.0227 | -0.0490 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0441 | -0.0863 | -0.0854 |
| corr, Spearman, raw heads | -0.0471 | -0.0905 | -0.0702 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -6.52 | -2.25 | -17.68 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.2917 | 0.6077 | 0.4555 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.16 | 127.38 | 145.39 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6638 | 6.8428 | 6.9720 |
| PIT KS | 0.0499 | 0.0462 | 0.0478 |
| var / err^2 Spearman | 0.2346 | 0.2417 | 0.2264 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0450 | [-0.0012, 0.0899] | NOISE |
| h1 | 0.0299 | [-0.0188, 0.0720] | NOISE |
| h2 | -0.0056 | [-0.0498, 0.0414] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6405 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8415 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.5271 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5040 | 0.5742 | 0.6678 | 0.1649 |
| expected if the two signs were independent | 0.5882 | 0.5578 | 0.5202 | 0.1231 |

- P(up) unanimity (all three horizons call the same side): 0.1524
