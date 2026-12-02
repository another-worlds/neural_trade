# Evaluation report - test split - run `20261202T173036Z-63c72541-1dd21298-A_S1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3957 | 0.6331 | 0.2635 |
| accuracy | 0.5091 | 0.4862 | 0.5029 |
| balanced accuracy | 0.5120 | 0.4823 | 0.5118 |
| precision (up) | 0.5291 | 0.5007 | 0.5413 |
| recall / sensitivity (up) | 0.4074 | 0.6160 | 0.2749 |
| specificity (down) | 0.6166 | 0.3486 | 0.7488 |
| F1 (up) | 0.4603 | 0.5524 | 0.3647 |
| MCC | 0.0245 | -0.0367 | 0.0269 |
| AUC | 0.5315 | 0.4812 | 0.5179 |
| Brier | 0.2500 | 0.2500 | 0.2502 |
| ECE (positive class) | 0.0140 | 0.0146 | 0.0278 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1119 / 996 / 1602 / 1628 | 1806 / 1801 / 964 / 1126 | 838 / 710 / 2116 / 2210 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5820 | 0.6835 | 0.4556 |
| Gaussian readout of the raw heads: MCC | -0.0925 | -0.0703 | -0.0907 |
| Gaussian readout of the raw heads: AUC | 0.4507 | 0.4387 | 0.4448 |
| Gaussian readout of the raw heads: Brier | 0.2623 | 0.2568 | 0.2602 |
| Gaussian readout of the raw heads: ECE | 0.1108 | 0.0702 | 0.0991 |


**No usable direction signal on h0, h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 201.86 | 240.10 | 276.78 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 150.90 | 178.97 | 205.98 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0584 | -0.0341 | -0.0578 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0594 | -0.0354 | -0.0538 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0649 | -0.0786 | -0.1028 |
| corr, Spearman, raw heads | -0.0890 | -0.1119 | -0.1113 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 7.48 | 4.92 | -8.87 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5992 | 0.6973 | 0.4714 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.34 | 127.62 | 145.59 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6656 | 6.8427 | 6.9753 |
| PIT KS | 0.0545 | 0.0480 | 0.0492 |
| var / err^2 Spearman | 0.2391 | 0.2339 | 0.2134 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0484 | [0.0041, 0.0952] | WORKS |
| h1 | -0.0039 | [-0.0448, 0.0425] | NOISE |
| h2 | 0.0123 | [-0.0261, 0.0600] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.3261 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.6653 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.1888 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3367 | 0.7909 | 0.4574 | 0.1242 |
| expected if the two signs were independent | 0.4782 | 0.5591 | 0.5137 | 0.0994 |

- P(up) unanimity (all three horizons call the same side): 0.1053
