# Evaluation report - test split - run `20261202T193008Z-b5127e35-b0096104-P29_h`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.7016 | 0.1896 | 0.8398 |
| accuracy | 0.5171 | 0.5047 | 0.5034 |
| balanced accuracy | 0.5115 | 0.5138 | 0.4905 |
| precision (up) | 0.5221 | 0.5509 | 0.5133 |
| recall / sensitivity (up) | 0.7128 | 0.2029 | 0.8307 |
| specificity (down) | 0.3102 | 0.8246 | 0.1504 |
| F1 (up) | 0.6027 | 0.2966 | 0.6345 |
| MCC | 0.0251 | 0.0351 | -0.0257 |
| AUC | 0.5263 | 0.5252 | 0.4947 |
| Brier | 0.2507 | 0.2552 | 0.2539 |
| ECE (positive class) | 0.0424 | 0.0628 | 0.0525 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1958 / 1792 / 806 / 789 | 595 / 485 / 2280 / 2337 | 2532 / 2401 / 425 / 516 |
| Gaussian readout: calls up | 0.6473 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0766 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5382 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2493 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0306 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6473 | 0.7565 | 0.9159 |
| Gaussian readout of the raw heads: MCC | 0.0766 | 0.0571 | 0.0139 |
| Gaussian readout of the raw heads: AUC | 0.5382 | 0.5341 | 0.5073 |
| Gaussian readout of the raw heads: Brier | 0.2491 | 0.2500 | 0.2523 |
| Gaussian readout of the raw heads: ECE | 0.0084 | 0.0251 | 0.0437 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.01 | 236.10 | 269.11 |
| RMSE ($), raw heads | 196.27 | 235.90 | 270.18 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.41 | 175.66 | 199.93 |
| MAE ($), raw heads | 145.53 | 175.39 | 201.11 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0021 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0005 | 0.0017 | -0.0080 |
| EV, served | 0.0017 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0015 | 0.0008 | -0.0040 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0469 | 0.0492 | 0.0189 |
| corr, Spearman, raw heads | 0.0558 | 0.0720 | 0.0139 |
| mean predicted ($), served | 1.05 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 4.41 | 15.57 | 33.25 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6592 | 0.7564 | 0.9089 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.2378 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.44 | 127.40 | 145.89 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6738 | 6.8653 | 6.9923 |
| PIT KS | 0.0520 | 0.0188 | 0.0400 |
| var / err^2 Spearman | 0.2083 | 0.2072 | 0.1666 |
| coverage of the 90% interval | 0.9031 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 644.70 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0439 | [-0.0051, 0.0978] | NOISE |
| h1 | 0.0104 | [-0.0382, 0.0628] | NOISE |
| h2 | 0.0179 | [-0.0291, 0.0633] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.238 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6137 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7594 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.4382 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5347 | 0.3554 | 0.8051 | 0.1162 |
| expected if the two signs were independent | 0.5661 | 0.3489 | 0.7709 | 0.1101 |

- P(up) unanimity (all three horizons call the same side): 0.0927
