# Evaluation report - test split - run `20261202T205457Z-a24f52fd-d1d9b985-P12_d`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.5222 | 0.4824 | 0.4057 |
| accuracy | 0.4990 | 0.5103 | 0.4843 |
| balanced accuracy | 0.4984 | 0.5108 | 0.4879 |
| precision (up) | 0.5124 | 0.5258 | 0.5040 |
| recall / sensitivity (up) | 0.5206 | 0.4928 | 0.3940 |
| specificity (down) | 0.4761 | 0.5288 | 0.5817 |
| F1 (up) | 0.5164 | 0.5088 | 0.4423 |
| MCC | -0.0033 | 0.0216 | -0.0247 |
| AUC | 0.5045 | 0.5148 | 0.4863 |
| Brier | 0.2518 | 0.2517 | 0.2540 |
| ECE (positive class) | 0.0408 | 0.0271 | 0.0581 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1430 / 1361 / 1237 / 1317 | 1445 / 1303 / 1462 / 1487 | 1201 / 1182 / 1644 / 1847 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4829 | 0.6054 | 0.4314 |
| Gaussian readout of the raw heads: MCC | -0.0041 | -0.0582 | -0.0453 |
| Gaussian readout of the raw heads: AUC | 0.5023 | 0.4498 | 0.4651 |
| Gaussian readout of the raw heads: Brier | 0.2509 | 0.2638 | 0.2595 |
| Gaussian readout of the raw heads: ECE | 0.0267 | 0.0896 | 0.0800 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 196.76 | 245.67 | 277.78 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 146.27 | 183.00 | 206.55 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0056 | -0.0827 | -0.0655 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0050 | -0.0844 | -0.0620 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0013 | -0.1249 | -0.0891 |
| corr, Spearman, raw heads | 0.0060 | -0.0946 | -0.0681 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -1.51 | 10.74 | -8.00 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.4762 | 0.6176 | 0.4359 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.42 | 128.04 | 145.92 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6814 | 6.8751 | 6.9912 |
| PIT KS | 0.0455 | 0.0379 | 0.0462 |
| var / err^2 Spearman | 0.1984 | 0.1222 | 0.1979 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0219 | [-0.0221, 0.0632] | NOISE |
| h1 | 0.0184 | [-0.0192, 0.0597] | NOISE |
| h2 | 0.0010 | [-0.0402, 0.0435] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8253 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.4775 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.3331 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5448 | 0.5334 | 0.5680 | 0.1528 |
| expected if the two signs were independent | 0.4993 | 0.5000 | 0.5135 | 0.1038 |

- P(up) unanimity (all three horizons call the same side): 0.1522
