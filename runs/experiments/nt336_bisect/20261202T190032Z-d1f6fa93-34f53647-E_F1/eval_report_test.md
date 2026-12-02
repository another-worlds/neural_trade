# Evaluation report - test split - run `20261202T190032Z-d1f6fa93-34f53647-E_F1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.6866 | 0.1360 | 0.9562 |
| accuracy | 0.5108 | 0.5038 | 0.5126 |
| balanced accuracy | 0.5056 | 0.5145 | 0.4953 |
| precision (up) | 0.5180 | 0.5677 | 0.5165 |
| recall / sensitivity (up) | 0.6920 | 0.1501 | 0.9518 |
| specificity (down) | 0.3191 | 0.8788 | 0.0389 |
| F1 (up) | 0.5925 | 0.2374 | 0.6696 |
| MCC | 0.0120 | 0.0421 | -0.0227 |
| AUC | 0.5120 | 0.5433 | 0.4820 |
| Brier | 0.2528 | 0.2556 | 0.2561 |
| ECE (positive class) | 0.0493 | 0.0756 | 0.0585 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1901 / 1769 / 829 / 846 | 440 / 335 / 2430 / 2492 | 2901 / 2716 / 110 / 147 |
| Gaussian readout: calls up | 0.3850 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0275 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4840 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2508 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0301 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3850 | 0.8225 | 0.9915 |
| Gaussian readout of the raw heads: MCC | -0.0275 | 0.0509 | -0.0558 |
| Gaussian readout of the raw heads: AUC | 0.4840 | 0.5423 | 0.5283 |
| Gaussian readout of the raw heads: Brier | 0.2519 | 0.2540 | 0.2575 |
| Gaussian readout of the raw heads: ECE | 0.0415 | 0.0672 | 0.0922 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.68 | 236.10 | 269.11 |
| RMSE ($), raw heads | 197.28 | 236.38 | 271.69 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.98 | 175.66 | 199.93 |
| MAE ($), raw heads | 146.46 | 175.97 | 203.17 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0048 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0109 | -0.0024 | -0.0193 |
| EV, served | -0.0041 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0094 | 0.0040 | 0.0019 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0411 | 0.0726 | 0.0499 |
| corr, Spearman, raw heads | -0.0394 | 0.0867 | 0.0703 |
| mean predicted ($), served | -1.91 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -3.52 | 30.46 | 53.41 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.4067 | 0.8277 | 0.9912 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.5425 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.95 | 127.60 | 145.59 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6792 | 6.8953 | 6.9900 |
| PIT KS | 0.0600 | 0.0319 | 0.0330 |
| var / err^2 Spearman | 0.2104 | 0.2173 | 0.1760 |
| coverage of the 90% interval | 0.9028 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 645.76 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0216 | [-0.0245, 0.0791] | NOISE |
| h1 | 0.0371 | [-0.0155, 0.0893] | NOISE |
| h2 | -0.0096 | [-0.0587, 0.0386] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.543 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8275 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8901 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.7284 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4139 | 0.3032 | 0.9472 | 0.0839 |
| expected if the two signs were independent | 0.4639 | 0.2637 | 0.9477 | 0.0964 |

- P(up) unanimity (all three horizons call the same side): 0.0872
