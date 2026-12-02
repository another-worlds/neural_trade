# Evaluation report - test split - run `20261202T134135Z-d1f6fa93-34f53647-OCT_r2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.2208 | 0.8631 | 0.1547 |
| accuracy | 0.5070 | 0.4985 | 0.4959 |
| balanced accuracy | 0.5148 | 0.4879 | 0.5090 |
| precision (up) | 0.5475 | 0.5076 | 0.5479 |
| recall / sensitivity (up) | 0.2352 | 0.8513 | 0.1634 |
| specificity (down) | 0.7945 | 0.1244 | 0.8546 |
| F1 (up) | 0.3290 | 0.6360 | 0.2517 |
| MCC | 0.0357 | -0.0353 | 0.0248 |
| AUC | 0.5370 | 0.4766 | 0.5124 |
| Brier | 0.2529 | 0.2557 | 0.2570 |
| ECE (positive class) | 0.0624 | 0.0643 | 0.0728 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 646 / 534 / 2064 / 2101 | 2496 / 2421 / 344 / 436 | 498 / 411 / 2415 / 2550 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5661 | 0.8199 | 0.6454 |
| Gaussian readout of the raw heads: MCC | -0.0945 | -0.0630 | -0.0870 |
| Gaussian readout of the raw heads: AUC | 0.4407 | 0.4430 | 0.4393 |
| Gaussian readout of the raw heads: Brier | 0.2555 | 0.2551 | 0.2575 |
| Gaussian readout of the raw heads: ECE | 0.0785 | 0.0582 | 0.0802 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 198.79 | 238.81 | 275.65 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 147.77 | 178.15 | 205.13 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0264 | -0.0231 | -0.0493 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0273 | -0.0235 | -0.0513 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0971 | -0.0887 | -0.1144 |
| corr, Spearman, raw heads | -0.1008 | -0.0960 | -0.1102 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 3.29 | 17.53 | 9.09 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5826 | 0.8302 | 0.6537 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.26 | 127.57 | 145.81 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6639 | 6.8399 | 6.9761 |
| PIT KS | 0.0521 | 0.0473 | 0.0531 |
| var / err^2 Spearman | 0.2298 | 0.2324 | 0.2154 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0367 | [-0.0030, 0.0793] | NOISE |
| h1 | -0.0100 | [-0.0563, 0.0409] | NOISE |
| h2 | 0.0205 | [-0.0261, 0.0638] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6819 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.5966 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.3214 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3903 | 0.7955 | 0.3883 | 0.1334 |
| expected if the two signs were independent | 0.4522 | 0.7467 | 0.3925 | 0.1233 |

- P(up) unanimity (all three horizons call the same side): 0.0607
