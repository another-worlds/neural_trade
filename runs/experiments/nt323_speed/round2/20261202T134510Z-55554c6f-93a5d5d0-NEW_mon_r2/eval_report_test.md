# Evaluation report - test split - run `20261202T134510Z-55554c6f-93a5d5d0-NEW_mon_r2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3895 | 0.5075 | 0.4697 |
| accuracy | 0.4973 | 0.4939 | 0.5194 |
| balanced accuracy | 0.5004 | 0.4937 | 0.5206 |
| precision (up) | 0.5144 | 0.5085 | 0.5408 |
| recall / sensitivity (up) | 0.3899 | 0.5014 | 0.4895 |
| specificity (down) | 0.6109 | 0.4861 | 0.5517 |
| F1 (up) | 0.4436 | 0.5049 | 0.5139 |
| MCC | 0.0008 | -0.0126 | 0.0412 |
| AUC | 0.5042 | 0.5002 | 0.5304 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0140 | 0.0147 | 0.0194 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1071 / 1011 / 1587 / 1676 | 1470 / 1421 / 1344 / 1462 | 1492 / 1267 / 1559 / 1556 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.5793 | 0.5640 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | -0.0188 | -0.0358 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.4921 | 0.4738 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2501 | 0.2524 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0149 | 0.0397 |
| Gaussian readout of the raw heads: calls up | 0.4245 | 0.5793 | 0.5640 |
| Gaussian readout of the raw heads: MCC | 0.0052 | -0.0188 | -0.0358 |
| Gaussian readout of the raw heads: AUC | 0.4731 | 0.4921 | 0.4738 |
| Gaussian readout of the raw heads: Brier | 0.2586 | 0.2560 | 0.2647 |
| Gaussian readout of the raw heads: ECE | 0.0384 | 0.0556 | 0.0979 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.15 | 271.18 |
| RMSE ($), raw heads | 200.50 | 240.77 | 281.72 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.70 | 201.35 |
| MAE ($), raw heads | 148.89 | 179.02 | 209.33 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0004 | -0.0155 |
| skill vs zero, raw heads | -0.0442 | -0.0399 | -0.0960 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0004 | -0.0148 |
| EV, raw heads | -0.0386 | -0.0381 | -0.0935 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0676 | -0.0204 | -0.0701 |
| corr, Spearman, raw heads | -0.0483 | -0.0288 | -0.0576 |
| mean predicted ($), served | 0.00 | -0.20 | -1.81 |
| mean predicted ($), raw heads | -9.62 | -4.58 | -6.26 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.4294 | 0.5926 | 0.5749 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0427 | 0.2890 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.13 | 126.64 | 145.57 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6284 | 6.8218 | 6.9598 |
| PIT KS | 0.0459 | 0.0387 | 0.0431 |
| var / err^2 Spearman | 0.2990 | 0.2843 | 0.2861 |
| coverage of the 90% interval | 0.9027 | 0.9067 | 0.9145 |
| width of the 90% interval ($) | 643.12 | 783.80 | 918.69 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0087 | [-0.0401, 0.0580] | NOISE |
| h1 | 0.0202 | [-0.0260, 0.0708] | NOISE |
| h2 | 0.0265 | [-0.0208, 0.0830] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.043 / h2 0.289) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7843 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8724 | 0.9819 | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.6669 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6208 | 0.7135 | 0.6864 | 0.4467 |
| expected if the two signs were independent | 0.5150 | 0.5044 | 0.4965 | 0.2752 |

- P(up) unanimity (all three horizons call the same side): 0.7398
