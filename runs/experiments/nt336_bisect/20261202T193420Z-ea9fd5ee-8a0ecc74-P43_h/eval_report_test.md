# Evaluation report - test split - run `20261202T193420Z-ea9fd5ee-8a0ecc74-P43_h`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3446 | 0.7179 | 0.1677 |
| accuracy | 0.5059 | 0.4931 | 0.4901 |
| balanced accuracy | 0.5102 | 0.4867 | 0.5027 |
| precision (up) | 0.5288 | 0.5054 | 0.5269 |
| recall / sensitivity (up) | 0.3546 | 0.7050 | 0.1703 |
| specificity (down) | 0.6659 | 0.2684 | 0.8351 |
| F1 (up) | 0.4245 | 0.5887 | 0.2574 |
| MCC | 0.0215 | -0.0296 | 0.0072 |
| AUC | 0.5310 | 0.4859 | 0.5104 |
| Brier | 0.2500 | 0.2500 | 0.2502 |
| ECE (positive class) | 0.0140 | 0.0146 | 0.0277 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 974 / 868 / 1730 / 1773 | 2067 / 2023 / 742 / 865 | 519 / 466 / 2360 / 2529 |
| Gaussian readout: calls up | 0.5218 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0917 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4507 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2512 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0571 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5218 | 0.7581 | 0.5739 |
| Gaussian readout of the raw heads: MCC | -0.0917 | -0.0761 | -0.0511 |
| Gaussian readout of the raw heads: AUC | 0.4507 | 0.4423 | 0.4549 |
| Gaussian readout of the raw heads: Brier | 0.2529 | 0.2548 | 0.2562 |
| Gaussian readout of the raw heads: ECE | 0.0695 | 0.0632 | 0.0674 |


**No usable direction signal on h0, h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.85 | 236.10 | 269.11 |
| RMSE ($), raw heads | 197.74 | 238.88 | 274.27 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 146.15 | 175.66 | 199.93 |
| MAE ($), raw heads | 146.89 | 178.08 | 204.10 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0065 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0156 | -0.0237 | -0.0387 |
| EV, served | -0.0068 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0161 | -0.0247 | -0.0409 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0874 | -0.1196 | -0.1118 |
| corr, Spearman, raw heads | -0.0833 | -0.1223 | -0.0939 |
| mean predicted ($), served | 0.93 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 1.90 | 15.21 | 11.03 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5430 | 0.7706 | 0.5890 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.4915 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 107.48 | 128.60 | 146.73 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6828 | 6.8595 | 6.9909 |
| PIT KS | 0.0682 | 0.0673 | 0.0652 |
| var / err^2 Spearman | 0.2533 | 0.2446 | 0.2293 |
| coverage of the 90% interval | 0.9037 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 644.75 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0550 | [0.0126, 0.1022] | WORKS |
| h1 | -0.0028 | [-0.0443, 0.0373] | NOISE |
| h2 | 0.0253 | [-0.0177, 0.0740] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.492 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7490 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7248 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.5326 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4313 | 0.6917 | 0.3817 | 0.0821 |
| expected if the two signs were independent | 0.4855 | 0.6269 | 0.4401 | 0.0981 |

- P(up) unanimity (all three horizons call the same side): 0.1130
