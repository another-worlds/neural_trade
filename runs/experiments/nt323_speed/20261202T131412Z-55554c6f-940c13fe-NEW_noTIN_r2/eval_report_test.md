# Evaluation report - test split - run `20261202T131412Z-55554c6f-940c13fe-NEW_noTIN_r2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.4370 | 0.4604 | 0.4528 |
| accuracy | 0.5134 | 0.5094 | 0.5080 |
| balanced accuracy | 0.5151 | 0.5106 | 0.5098 |
| precision (up) | 0.5312 | 0.5261 | 0.5297 |
| recall / sensitivity (up) | 0.4518 | 0.4707 | 0.4623 |
| specificity (down) | 0.5785 | 0.5505 | 0.5573 |
| F1 (up) | 0.4883 | 0.4968 | 0.4937 |
| MCC | 0.0305 | 0.0212 | 0.0197 |
| AUC | 0.5191 | 0.5185 | 0.5176 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0139 | 0.0147 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1241 / 1095 / 1503 / 1506 | 1380 / 1243 / 1522 / 1552 | 1409 / 1251 / 1575 / 1639 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0228 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.1015 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5400 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2501 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0328 |
| Gaussian readout of the raw heads: calls up | 0.7527 | 1.0000 | 0.0228 |
| Gaussian readout of the raw heads: MCC | -0.0005 | 0.0000 | 0.1015 |
| Gaussian readout of the raw heads: AUC | 0.4945 | 0.4956 | 0.5400 |
| Gaussian readout of the raw heads: Brier | 0.2501 | 0.2505 | 0.2501 |
| Gaussian readout of the raw heads: ECE | 0.0063 | 0.0105 | 0.0328 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.14 |
| RMSE ($), raw heads | 196.13 | 236.11 | 269.14 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.96 |
| MAE ($), raw heads | 145.58 | 175.71 | 199.96 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0003 |
| skill vs zero, raw heads | 0.0008 | -0.0001 | -0.0003 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0038 |
| EV, raw heads | -0.0001 | -0.0015 | 0.0038 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0085 | -0.0157 | 0.1115 |
| corr, Spearman, raw heads | 0.0149 | -0.0057 | 0.0455 |
| mean predicted ($), served | 0.00 | 0.00 | -8.72 |
| mean predicted ($), raw heads | 4.54 | 12.29 | -8.72 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.7663 | 1.0000 | 0.0207 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 1.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.68 | 127.14 | 145.15 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6417 | 6.8316 | 6.9655 |
| PIT KS | 0.0565 | 0.0531 | 0.0650 |
| var / err^2 Spearman | 0.2951 | 0.2801 | 0.2781 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9128 |
| width of the 90% interval ($) | 643.12 | 781.37 | 915.05 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0087 | [-0.0386, 0.0518] | NOISE |
| h1 | 0.0244 | [-0.0208, 0.0694] | NOISE |
| h2 | 0.0159 | [-0.0372, 0.0649] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 1.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8850 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.3426 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.2456 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5022 | 0.4649 | 0.5348 | 0.0431 |
| expected if the two signs were independent | 0.4687 | 0.4649 | 0.5411 | 0.0454 |

- P(up) unanimity (all three horizons call the same side): 0.8053
