# Evaluation report - test split - run `20261202T130748Z-55554c6f-8bc76293-NEW_noVC_r2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.5113 | 0.4397 | 0.4591 |
| accuracy | 0.5080 | 0.4869 | 0.4813 |
| balanced accuracy | 0.5076 | 0.4887 | 0.4828 |
| precision (up) | 0.5214 | 0.5018 | 0.5002 |
| recall / sensitivity (up) | 0.5187 | 0.4287 | 0.4426 |
| specificity (down) | 0.4965 | 0.5486 | 0.5230 |
| F1 (up) | 0.5201 | 0.4624 | 0.4696 |
| MCC | 0.0153 | -0.0228 | -0.0345 |
| AUC | 0.5054 | 0.4879 | 0.4748 |
| Brier | 0.2500 | 0.2503 | 0.2500 |
| ECE (positive class) | 0.0139 | 0.0182 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1425 / 1308 / 1290 / 1322 | 1257 / 1248 / 1517 / 1675 | 1349 / 1348 / 1478 / 1699 |
| Gaussian readout: calls up | 0.3276 | 0.5294 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0151 | -0.0550 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4836 | 0.4568 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2503 | 0.2501 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0169 | 0.0272 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3276 | 0.5294 | 0.6192 |
| Gaussian readout of the raw heads: MCC | -0.0151 | -0.0550 | -0.0809 |
| Gaussian readout of the raw heads: AUC | 0.4836 | 0.4568 | 0.4512 |
| Gaussian readout of the raw heads: Brier | 0.2529 | 0.2607 | 0.2684 |
| Gaussian readout of the raw heads: ECE | 0.0389 | 0.0858 | 0.1131 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.42 | 236.15 | 269.11 |
| RMSE ($), raw heads | 198.55 | 244.54 | 290.31 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.78 | 175.69 | 199.93 |
| MAE ($), raw heads | 147.07 | 180.91 | 212.30 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0021 | -0.0004 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0240 | -0.0728 | -0.1638 |
| EV, served | -0.0015 | -0.0004 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0195 | -0.0675 | -0.1555 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0238 | -0.0921 | -0.1153 |
| corr, Spearman, raw heads | -0.0318 | -0.0794 | -0.0972 |
| mean predicted ($), served | -1.53 | -0.11 | 0.00 |
| mean predicted ($), raw heads | -8.22 | -10.37 | -15.59 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.3271 | 0.5503 | 0.6316 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.1857 | 0.0104 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.36 | 126.50 | 144.14 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6366 | 6.8219 | 6.9502 |
| PIT KS | 0.0408 | 0.0318 | 0.0360 |
| var / err^2 Spearman | 0.2790 | 0.2773 | 0.2764 |
| coverage of the 90% interval | 0.9023 | 0.9062 | 0.9124 |
| width of the 90% interval ($) | 640.57 | 781.74 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0138 | [-0.0615, 0.0299] | NOISE |
| h1 | 0.0059 | [-0.0408, 0.0506] | NOISE |
| h2 | -0.0259 | [-0.0832, 0.0425] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.186 / h1 0.010 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8943 | 0.1059 | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7894 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.6978 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5066 | 0.7876 | 0.7901 | 0.3809 |
| expected if the two signs were independent | 0.4879 | 0.4963 | 0.4952 | 0.2248 |

- P(up) unanimity (all three horizons call the same side): 0.8094
