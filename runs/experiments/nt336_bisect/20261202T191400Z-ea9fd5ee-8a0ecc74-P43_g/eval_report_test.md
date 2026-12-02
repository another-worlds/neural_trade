# Evaluation report - test split - run `20261202T191400Z-ea9fd5ee-8a0ecc74-P43_g`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3038 | 0.5154 | 0.1333 |
| accuracy | 0.5123 | 0.5036 | 0.4942 |
| balanced accuracy | 0.5177 | 0.5032 | 0.5081 |
| precision (up) | 0.5431 | 0.5177 | 0.5492 |
| recall / sensitivity (up) | 0.3211 | 0.5184 | 0.1411 |
| specificity (down) | 0.7144 | 0.4879 | 0.8751 |
| F1 (up) | 0.4036 | 0.5181 | 0.2245 |
| MCC | 0.0386 | 0.0063 | 0.0238 |
| AUC | 0.5434 | 0.5027 | 0.5010 |
| Brier | 0.2499 | 0.2500 | 0.2513 |
| ECE (positive class) | 0.0147 | 0.0147 | 0.0361 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 882 / 742 / 1856 / 1865 | 1520 / 1416 / 1349 / 1412 | 430 / 353 / 2473 / 2618 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5089 | 0.6340 | 0.6125 |
| Gaussian readout of the raw heads: MCC | -0.0883 | -0.0947 | -0.0860 |
| Gaussian readout of the raw heads: AUC | 0.4393 | 0.4418 | 0.4528 |
| Gaussian readout of the raw heads: Brier | 0.2593 | 0.2567 | 0.2607 |
| Gaussian readout of the raw heads: ECE | 0.0946 | 0.0841 | 0.1036 |


**No usable direction signal on h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 200.31 | 239.67 | 276.88 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 149.39 | 178.63 | 206.61 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0422 | -0.0304 | -0.0586 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0433 | -0.0313 | -0.0608 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0825 | -0.1087 | -0.1076 |
| corr, Spearman, raw heads | -0.0970 | -0.1166 | -0.1004 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 5.92 | 2.94 | 10.48 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5102 | 0.6491 | 0.6215 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.09 | 127.10 | 145.94 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6632 | 6.8401 | 6.9818 |
| PIT KS | 0.0485 | 0.0293 | 0.0515 |
| var / err^2 Spearman | 0.2247 | 0.2327 | 0.1848 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0446 | [-0.0006, 0.0911] | NOISE |
| h1 | -0.0046 | [-0.0503, 0.0435] | NOISE |
| h2 | -0.0054 | [-0.0512, 0.0388] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5156 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8630 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.4831 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3332 | 0.6540 | 0.3972 | 0.1112 |
| expected if the two signs were independent | 0.4958 | 0.5080 | 0.4104 | 0.0875 |

- P(up) unanimity (all three horizons call the same side): 0.2362
