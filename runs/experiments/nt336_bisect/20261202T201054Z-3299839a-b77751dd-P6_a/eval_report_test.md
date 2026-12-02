# Evaluation report - test split - run `20261202T201054Z-3299839a-b77751dd-P6_a`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.2312 | 0.5406 | 0.3619 |
| accuracy | 0.4999 | 0.5215 | 0.4995 |
| balanced accuracy | 0.5074 | 0.5203 | 0.5047 |
| precision (up) | 0.5299 | 0.5334 | 0.5254 |
| recall / sensitivity (up) | 0.2384 | 0.5604 | 0.3665 |
| specificity (down) | 0.7764 | 0.4803 | 0.6430 |
| F1 (up) | 0.3289 | 0.5466 | 0.4318 |
| MCC | 0.0176 | 0.0408 | 0.0098 |
| AUC | 0.5160 | 0.5266 | 0.5023 |
| Brier | 0.2523 | 0.2507 | 0.2529 |
| ECE (positive class) | 0.0450 | 0.0212 | 0.0368 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 655 / 581 / 2017 / 2092 | 1643 / 1437 / 1328 / 1289 | 1117 / 1009 / 1817 / 1931 |
| Gaussian readout: calls up | 0.6432 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0337 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5269 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2497 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0156 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6432 | 0.3955 | 0.2668 |
| Gaussian readout of the raw heads: MCC | 0.0337 | -0.0155 | -0.0617 |
| Gaussian readout of the raw heads: AUC | 0.5269 | 0.4800 | 0.4617 |
| Gaussian readout of the raw heads: Brier | 0.2492 | 0.2587 | 0.2622 |
| Gaussian readout of the raw heads: ECE | 0.0062 | 0.0632 | 0.1024 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 195.95 | 236.10 | 269.11 |
| RMSE ($), raw heads | 195.46 | 243.77 | 278.47 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.50 | 175.66 | 199.93 |
| MAE ($), raw heads | 145.24 | 181.18 | 207.93 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0027 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | 0.0077 | -0.0660 | -0.0708 |
| EV, served | 0.0024 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | 0.0069 | -0.0634 | -0.0575 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0829 | -0.0692 | -0.0649 |
| corr, Spearman, raw heads | 0.0604 | -0.0442 | -0.0726 |
| mean predicted ($), served | 0.72 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 3.52 | -6.07 | -21.22 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6368 | 0.3964 | 0.2660 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.2035 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.96 | 128.32 | 146.70 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6839 | 6.8642 | 6.9960 |
| PIT KS | 0.0602 | 0.0547 | 0.0552 |
| var / err^2 Spearman | 0.1620 | 0.1849 | 0.1757 |
| coverage of the 90% interval | 0.9038 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 645.70 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0297 | [-0.0118, 0.0712] | NOISE |
| h1 | 0.0282 | [-0.0201, 0.0654] | NOISE |
| h2 | -0.0095 | [-0.0463, 0.0289] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.203 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7928 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.6475 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.4526 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4111 | 0.5781 | 0.6043 | 0.1096 |
| expected if the two signs were independent | 0.4233 | 0.4905 | 0.5687 | 0.0999 |

- P(up) unanimity (all three horizons call the same side): 0.2301
