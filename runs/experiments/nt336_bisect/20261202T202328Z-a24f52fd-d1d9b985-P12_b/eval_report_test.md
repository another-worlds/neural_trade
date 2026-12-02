# Evaluation report - test split - run `20261202T202328Z-a24f52fd-d1d9b985-P12_b`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.4331 | 0.6256 | 0.3313 |
| accuracy | 0.5289 | 0.5011 | 0.5039 |
| balanced accuracy | 0.5308 | 0.4975 | 0.5103 |
| precision (up) | 0.5495 | 0.5126 | 0.5344 |
| recall / sensitivity (up) | 0.4631 | 0.6231 | 0.3412 |
| specificity (down) | 0.5985 | 0.3718 | 0.6794 |
| F1 (up) | 0.5026 | 0.5625 | 0.4165 |
| MCC | 0.0621 | -0.0053 | 0.0219 |
| AUC | 0.5398 | 0.5008 | 0.5196 |
| Brier | 0.2491 | 0.2518 | 0.2522 |
| ECE (positive class) | 0.0212 | 0.0378 | 0.0407 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1272 / 1043 / 1555 / 1475 | 1827 / 1737 / 1028 / 1105 | 1040 / 906 / 1920 / 2008 |
| Gaussian readout: calls up | 0.6917 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0243 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5208 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2497 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0129 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6917 | 0.3946 | 0.4785 |
| Gaussian readout of the raw heads: MCC | 0.0243 | -0.0503 | -0.0257 |
| Gaussian readout of the raw heads: AUC | 0.5208 | 0.4641 | 0.4862 |
| Gaussian readout of the raw heads: Brier | 0.2492 | 0.2567 | 0.2546 |
| Gaussian readout of the raw heads: ECE | 0.0110 | 0.0658 | 0.0552 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.12 | 236.10 | 269.11 |
| RMSE ($), raw heads | 196.18 | 242.42 | 275.26 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.54 | 175.66 | 199.93 |
| MAE ($), raw heads | 145.30 | 179.73 | 203.89 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0009 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | 0.0004 | -0.0543 | -0.0463 |
| EV, served | 0.0008 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0005 | -0.0523 | -0.0462 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0394 | -0.1031 | -0.0761 |
| corr, Spearman, raw heads | 0.0368 | -0.0719 | -0.0450 |
| mean predicted ($), served | 0.49 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 3.66 | -4.93 | -0.57 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.7155 | 0.4109 | 0.4786 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.1330 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 107.14 | 128.95 | 147.72 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6853 | 6.8751 | 7.0099 |
| PIT KS | 0.0637 | 0.0674 | 0.0686 |
| var / err^2 Spearman | 0.2099 | 0.1979 | 0.1708 |
| coverage of the 90% interval | 0.9023 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 642.54 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0457 | [0.0077, 0.0831] | WORKS |
| h1 | 0.0143 | [-0.0232, 0.0466] | NOISE |
| h2 | 0.0350 | [-0.0085, 0.0737] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.133 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6777 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.6132 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.3729 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4661 | 0.5792 | 0.5630 | 0.1343 |
| expected if the two signs were independent | 0.4650 | 0.4760 | 0.5076 | 0.0996 |

- P(up) unanimity (all three horizons call the same side): 0.1891
