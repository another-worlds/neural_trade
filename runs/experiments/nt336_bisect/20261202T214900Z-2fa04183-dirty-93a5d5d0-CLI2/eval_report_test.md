# Evaluation report - test split - run `20261202T214900Z-2fa04183-dirty-93a5d5d0-CLI2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3497 | 0.2861 | 0.3880 |
| accuracy | 0.5016 | 0.5092 | 0.4881 |
| balanced accuracy | 0.5058 | 0.5155 | 0.4923 |
| precision (up) | 0.5222 | 0.5417 | 0.5090 |
| recall / sensitivity (up) | 0.3553 | 0.3012 | 0.3806 |
| specificity (down) | 0.6563 | 0.7298 | 0.6040 |
| F1 (up) | 0.4229 | 0.3871 | 0.4355 |
| MCC | 0.0121 | 0.0343 | -0.0158 |
| AUC | 0.5007 | 0.5073 | 0.4950 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0140 | 0.0147 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 976 / 893 / 1705 / 1771 | 883 / 747 / 2018 / 2049 | 1160 / 1119 / 1707 / 1888 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6629 | 0.6454 | 0.7150 |
| Gaussian readout of the raw heads: MCC | -0.0530 | -0.0113 | -0.0403 |
| Gaussian readout of the raw heads: AUC | 0.4838 | 0.5007 | 0.4937 |
| Gaussian readout of the raw heads: Brier | 0.2550 | 0.2523 | 0.2548 |
| Gaussian readout of the raw heads: ECE | 0.0580 | 0.0417 | 0.0693 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 199.15 | 238.68 | 273.95 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 147.66 | 177.29 | 203.38 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0301 | -0.0220 | -0.0363 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0292 | -0.0227 | -0.0385 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0264 | -0.0037 | -0.0086 |
| corr, Spearman, raw heads | -0.0290 | -0.0071 | -0.0088 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -2.37 | 2.11 | 11.77 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6803 | 0.6640 | 0.7248 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.14 | 126.67 | 144.53 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6288 | 6.8227 | 6.9551 |
| PIT KS | 0.0467 | 0.0458 | 0.0454 |
| var / err^2 Spearman | 0.2967 | 0.2888 | 0.2916 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0070 | [-0.0559, 0.0459] | NOISE |
| h1 | 0.0015 | [-0.0572, 0.0596] | NOISE |
| h2 | -0.0100 | [-0.0742, 0.0557] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8143 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8939 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.7282 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5907 | 0.5734 | 0.6527 | 0.4637 |
| expected if the two signs were independent | 0.4511 | 0.4338 | 0.4562 | 0.3032 |

- P(up) unanimity (all three horizons call the same side): 0.7821
