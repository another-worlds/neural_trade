# Evaluation report - test split - run `20261202T130349Z-55554c6f-93a5d5d0-NEW_r2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.5457 | 0.5952 | 0.5167 |
| accuracy | 0.5147 | 0.5126 | 0.5037 |
| balanced accuracy | 0.5134 | 0.5098 | 0.5031 |
| precision (up) | 0.5262 | 0.5229 | 0.5219 |
| recall / sensitivity (up) | 0.5588 | 0.6047 | 0.5197 |
| specificity (down) | 0.4681 | 0.4148 | 0.4866 |
| F1 (up) | 0.5420 | 0.5608 | 0.5208 |
| MCC | 0.0269 | 0.0199 | 0.0062 |
| AUC | 0.5139 | 0.5095 | 0.5000 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0147 | 0.0147 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1535 / 1382 / 1216 / 1212 | 1773 / 1618 / 1147 / 1159 | 1584 / 1451 / 1375 / 1464 |
| Gaussian readout: calls up | 0.4640 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0064 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4934 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0133 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4640 | 0.5101 | 0.5431 |
| Gaussian readout of the raw heads: MCC | -0.0064 | 0.0087 | 0.0196 |
| Gaussian readout of the raw heads: AUC | 0.4934 | 0.4990 | 0.4908 |
| Gaussian readout of the raw heads: Brier | 0.2643 | 0.2704 | 0.2765 |
| Gaussian readout of the raw heads: ECE | 0.0930 | 0.1149 | 0.1324 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.23 | 236.10 | 269.11 |
| RMSE ($), raw heads | 204.85 | 251.31 | 294.39 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 153.09 | 187.84 | 220.02 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0001 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0900 | -0.1330 | -0.1967 |
| EV, served | -0.0002 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0902 | -0.1341 | -0.1976 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0151 | -0.0176 | -0.0344 |
| corr, Spearman, raw heads | -0.0183 | -0.0100 | -0.0124 |
| mean predicted ($), served | 0.26 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 12.10 | 15.59 | 23.19 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.4574 | 0.5019 | 0.5404 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0216 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.30 | 126.60 | 145.17 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6292 | 6.8200 | 6.9645 |
| PIT KS | 0.0507 | 0.0415 | 0.0520 |
| var / err^2 Spearman | 0.3020 | 0.2841 | 0.2775 |
| coverage of the 90% interval | 0.9028 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.58 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0066 | [-0.0507, 0.0400] | NOISE |
| h1 | -0.0082 | [-0.0679, 0.0528] | NOISE |
| h2 | -0.0133 | [-0.0720, 0.0354] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.022 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8807 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8662 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.7771 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6241 | 0.7305 | 0.7843 | 0.5489 |
| expected if the two signs were independent | 0.4945 | 0.5004 | 0.5021 | 0.3440 |

- P(up) unanimity (all three horizons call the same side): 0.7821
