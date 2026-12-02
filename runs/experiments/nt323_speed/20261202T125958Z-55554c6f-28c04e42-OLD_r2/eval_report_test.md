# Evaluation report - test split - run `20261202T125958Z-55554c6f-28c04e42-OLD_r2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3581 | 0.7746 | 0.1016 |
| accuracy | 0.5022 | 0.4939 | 0.4928 |
| balanced accuracy | 0.5061 | 0.4859 | 0.5079 |
| precision (up) | 0.5225 | 0.5056 | 0.5578 |
| recall / sensitivity (up) | 0.3640 | 0.7609 | 0.1093 |
| specificity (down) | 0.6482 | 0.2108 | 0.9066 |
| F1 (up) | 0.4291 | 0.6075 | 0.1827 |
| MCC | 0.0127 | -0.0338 | 0.0262 |
| AUC | 0.5254 | 0.4950 | 0.4886 |
| Brier | 0.2500 | 0.2500 | 0.2517 |
| ECE (positive class) | 0.0140 | 0.0146 | 0.0406 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1000 / 914 / 1684 / 1747 | 2231 / 2182 / 583 / 701 | 333 / 264 / 2562 / 2715 |
| Gaussian readout: calls up | 0.1482 | n/a (beta = 0: readout is the constant 0.5) | 0.3602 |
| Gaussian readout: MCC | -0.0401 | n/a (beta = 0: readout is the constant 0.5) | -0.0852 |
| Gaussian readout: AUC | 0.4568 | n/a (beta = 0: readout is the constant 0.5) | 0.4456 |
| Gaussian readout: Brier | 0.2516 | n/a (beta = 0: readout is the constant 0.5) | 0.2513 |
| Gaussian readout: ECE | 0.0393 | n/a (beta = 0: readout is the constant 0.5) | 0.0557 |
| Gaussian readout of the raw heads: calls up | 0.1482 | 0.5766 | 0.3602 |
| Gaussian readout of the raw heads: MCC | -0.0401 | -0.1007 | -0.0852 |
| Gaussian readout of the raw heads: AUC | 0.4568 | 0.4285 | 0.4456 |
| Gaussian readout of the raw heads: Brier | 0.2538 | 0.2571 | 0.2561 |
| Gaussian readout of the raw heads: ECE | 0.0529 | 0.0846 | 0.0800 |


**No usable direction signal on h0, h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 197.05 | 236.10 | 270.30 |
| RMSE ($), raw heads | 198.12 | 240.78 | 274.61 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 146.33 | 175.66 | 200.73 |
| MAE ($), raw heads | 147.20 | 179.46 | 203.96 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0086 | n/a (beta = 0: served delta is 0) | -0.0089 |
| skill vs zero, raw heads | -0.0195 | -0.0400 | -0.0413 |
| EV, served | -0.0057 | n/a (beta = 0: served delta is 0) | -0.0071 |
| EV, raw heads | -0.0125 | -0.0385 | -0.0324 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0729 | -0.1017 | -0.1125 |
| corr, Spearman, raw heads | -0.0846 | -0.1254 | -0.1078 |
| mean predicted ($), served | -6.00 | 0.00 | -4.49 |
| mean predicted ($), raw heads | -11.34 | -4.04 | -15.99 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.1520 | 0.5913 | 0.3755 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.5287 | 0.0000 | 0.2810 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.48 | 127.65 | 146.23 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6612 | 6.8435 | 6.9779 |
| PIT KS | 0.0591 | 0.0494 | 0.0558 |
| var / err^2 Spearman | 0.2458 | 0.2316 | 0.2254 |
| coverage of the 90% interval | 0.9046 | 0.9059 | 0.9135 |
| width of the 90% interval ($) | 646.40 | 781.37 | 916.96 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0495 | [0.0043, 0.0975] | WORKS |
| h1 | 0.0175 | [-0.0243, 0.0620] | NOISE |
| h2 | -0.0191 | [-0.0609, 0.0286] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.529 / h1 0.000 / h2 0.281) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7449 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.5209 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.3177 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5426 | 0.7000 | 0.6009 | 0.1852 |
| expected if the two signs were independent | 0.6093 | 0.5526 | 0.5993 | 0.1482 |

- P(up) unanimity (all three horizons call the same side): 0.0994
