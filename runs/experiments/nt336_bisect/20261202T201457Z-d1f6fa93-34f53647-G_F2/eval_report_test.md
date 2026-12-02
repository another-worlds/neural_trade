# Evaluation report - test split - run `20261202T201457Z-d1f6fa93-34f53647-G_F2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3287 | 0.5471 | 0.2339 |
| accuracy | 0.5023 | 0.4957 | 0.5002 |
| balanced accuracy | 0.5071 | 0.4943 | 0.5102 |
| precision (up) | 0.5248 | 0.5095 | 0.5408 |
| recall / sensitivity (up) | 0.3356 | 0.5416 | 0.2438 |
| specificity (down) | 0.6786 | 0.4470 | 0.7767 |
| F1 (up) | 0.4094 | 0.5250 | 0.3360 |
| MCC | 0.0151 | -0.0114 | 0.0242 |
| AUC | 0.5251 | 0.4866 | 0.5123 |
| Brier | 0.2516 | 0.2541 | 0.2545 |
| ECE (positive class) | 0.0557 | 0.0474 | 0.0546 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 922 / 835 / 1763 / 1825 | 1588 / 1529 / 1236 / 1344 | 743 / 631 / 2195 / 2305 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3173 | 0.7430 | 0.5271 |
| Gaussian readout of the raw heads: MCC | -0.0729 | -0.0840 | -0.0897 |
| Gaussian readout of the raw heads: AUC | 0.4510 | 0.4240 | 0.4416 |
| Gaussian readout of the raw heads: Brier | 0.2547 | 0.2577 | 0.2634 |
| Gaussian readout of the raw heads: ECE | 0.0664 | 0.0754 | 0.1083 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 198.53 | 240.44 | 279.69 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 147.71 | 179.39 | 208.58 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0237 | -0.0371 | -0.0802 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0213 | -0.0387 | -0.0799 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0862 | -0.1046 | -0.1251 |
| corr, Spearman, raw heads | -0.0942 | -0.1383 | -0.1189 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -5.20 | 8.79 | -1.37 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.3091 | 0.7561 | 0.5410 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.02 | 127.52 | 145.92 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6614 | 6.8415 | 6.9787 |
| PIT KS | 0.0469 | 0.0467 | 0.0540 |
| var / err^2 Spearman | 0.2404 | 0.2411 | 0.2150 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0461 | [-0.0002, 0.0895] | NOISE |
| h1 | -0.0241 | [-0.0723, 0.0208] | NOISE |
| h2 | 0.0077 | [-0.0387, 0.0525] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8394 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7840 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.6368 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5072 | 0.6361 | 0.4863 | 0.1599 |
| expected if the two signs were independent | 0.5666 | 0.5287 | 0.4779 | 0.1226 |

- P(up) unanimity (all three horizons call the same side): 0.1900
