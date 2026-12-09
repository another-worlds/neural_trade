# Evaluation report - dev split - run `20261208T222406Z-1ba20f8e-98753151-compact__f-10__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.1031 | 0.1367 | 0.0981 |
| accuracy | 0.5091 | 0.5152 | 0.5065 |
| balanced accuracy | 0.5138 | 0.5227 | 0.5156 |
| precision (up) | 0.5730 | 0.5933 | 0.5910 |
| recall / sensitivity (up) | 0.1167 | 0.1589 | 0.1134 |
| specificity (down) | 0.9109 | 0.8865 | 0.9179 |
| F1 (up) | 0.1940 | 0.2507 | 0.1903 |
| MCC | 0.0455 | 0.0661 | 0.0525 |
| AUC | 0.5372 | 0.5645 | 0.5819 |
| AUC unmasked (every bar that moved, no deadband) | 0.5259 | 0.5558 | 0.5698 |
| Brier | 0.2498 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0124 | 0.0152 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 514 / 383 / 3916 / 3889 | 785 / 538 / 4202 / 4155 | 604 / 418 / 4672 / 4723 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.1230 | 0.1611 | 0.2122 |
| Gaussian readout of the raw heads: MCC | 0.0459 | 0.1042 | 0.0742 |
| Gaussian readout of the raw heads: AUC | 0.5483 | 0.5725 | 0.5548 |
| Gaussian readout of the raw heads: Brier | 0.2520 | 0.2525 | 0.2530 |
| Gaussian readout of the raw heads: ECE | 0.0620 | 0.0820 | 0.0701 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.63 | 172.52 | 197.34 |
| RMSE ($), raw heads | 143.70 | 174.49 | 200.37 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.83 | 113.81 | 131.31 |
| MAE ($), raw heads | 94.26 | 116.14 | 133.52 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0151 | -0.0230 | -0.0310 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0008 | 0.0026 | -0.0143 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0480 | 0.0848 | 0.0551 |
| corr, Spearman, raw heads | 0.0558 | 0.1044 | 0.0722 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -15.02 | -24.47 | -21.38 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.0939 | 0.1333 | 0.2071 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.37 | 84.68 | 96.47 |
| CRPSS vs constant variance | 0.1450 | 0.1411 | 0.1501 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1666 | 0.1631 | 0.1661 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1616 | 0.1579 | 0.1606 |
| NLL | 6.1908 | 6.4013 | 6.5068 |
| PIT KS | 0.0903 | 0.0882 | 0.0804 |
| var / err^2 Spearman | 0.4770 | 0.4867 | 0.4968 |
| coverage of the 90% interval | 0.8811 | 0.8852 | 0.8931 |
| width of the 90% interval ($) | 390.54 | 482.45 | 559.74 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0335 | [-0.0033, 0.0684] | NOISE |
| h1 | 0.0592 | [0.0223, 0.0971] | WORKS |
| h2 | 0.1104 | [0.0639, 0.1614] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8322 | n/a (beta = 0: served delta is 0) | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.5241 | n/a (beta = 0: served delta is 0) | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.4128 | n/a (beta = 0: served delta is 0) | 0.3260 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8991 | 0.8919 | 0.8399 | 0.7599 |
| expected if the two signs were independent | 0.8416 | 0.7872 | 0.7453 | 0.6712 |

- P(up) unanimity (all three horizons call the same side): 0.8978

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0455 vs 0.0327 (+0.0127): beats, noise (boot z +1.09) | 0.0661 vs 0.0296 (+0.0365): beats, noise (boot z +1.94) | 0.0525 vs 0.0107 (+0.0419): beats (boot z +2.00) |
| logreg_lags | direction/auc | 0.5372 vs 0.5254 (+0.0118): beats (boot z +2.11) | 0.5645 vs 0.5321 (+0.0324): beats (boot z +3.63) | 0.5819 vs 0.5523 (+0.0297): beats (boot z +2.75) |
| logreg_lags | direction/brier | 0.2498 vs 0.2501 (+0.0003): beats, noise (DM z +0.94) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0124 vs 0.0225 (+0.0101): beats, noise (boot z +1.25) | 0.0152 vs 0.0291 (+0.0140): beats, noise (boot z +0.85) | 0.0114 vs 0.0299 (+0.0185): beats, noise (boot z +1.26) |
| logreg_lags | direction/acc | 0.5091 vs 0.5040 (+0.0051): beats, noise (DM z +1.54) | 0.5152 vs 0.4961 (+0.0191): beats (DM z +2.84) | 0.5065 vs 0.4912 (+0.0153): beats (DM z +2.44) |
| logreg_lags | direction/bal_acc | 0.5138 vs 0.5090 (+0.0048): beats, noise (boot z +1.37) | 0.5227 vs 0.5056 (+0.0171): beats (boot z +2.71) | 0.5156 vs 0.5019 (+0.0138): beats (boot z +2.33) |
| contrarian | direction/mcc | 0.0455 vs 0.0307 (+0.0148): beats, noise (boot z +0.58) | 0.0661 vs 0.0375 (+0.0286): beats, noise (boot z +1.06) | 0.0525 vs 0.0584 (-0.0059): does not beat, noise (boot z -0.24) |
| contrarian | direction/auc | 0.5372 vs 0.5223 (+0.0150): beats, noise (boot z +1.27) | 0.5645 vs 0.5451 (+0.0194): beats, noise (boot z +1.53) | 0.5819 vs 0.5628 (+0.0191): beats, noise (boot z +1.16) |
| contrarian | direction/brier | 0.2498 vs 0.2502 (+0.0005): beats, noise (DM z +1.57) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.49) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.14) |
| contrarian | direction/ece_pos | 0.0124 vs 0.0223 (+0.0099): beats, noise (boot z +1.15) | 0.0152 vs 0.0277 (+0.0125): beats, noise (boot z +0.77) | 0.0114 vs 0.0277 (+0.0163): beats, noise (boot z +1.20) |
| contrarian | direction/acc | 0.5091 vs 0.4964 (+0.0126): beats (DM z +2.16) | 0.5152 vs 0.4923 (+0.0229): beats (DM z +2.80) | 0.5065 vs 0.4949 (+0.0116): beats, noise (DM z +1.50) |
| contrarian | direction/bal_acc | 0.5138 vs 0.5023 (+0.0115): beats, noise (boot z +1.89) | 0.5227 vs 0.5025 (+0.0202): beats (boot z +2.74) | 0.5156 vs 0.5060 (+0.0096): beats, noise (boot z +1.38) |
| class_prior | direction/mcc | 0.0455 vs 0.0000 (+0.0455): beats (boot z +2.31) | 0.0661 vs 0.0000 (+0.0661): beats (boot z +3.05) | 0.0525 vs 0.0000 (+0.0525): beats (boot z +2.18) |
| class_prior | direction/auc | 0.5372 vs 0.5000 (+0.0372): beats (boot z +3.06) | 0.5645 vs 0.5000 (+0.0645): beats (boot z +4.38) | 0.5819 vs 0.5000 (+0.0819): beats (boot z +4.84) |
| class_prior | direction/brier | 0.2498 vs 0.2504 (+0.0007): beats (DM z +2.33) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0124 vs 0.0220 (+0.0096): beats, noise (boot z +1.10) | 0.0152 vs 0.0274 (+0.0122): beats, noise (boot z +0.74) | 0.0114 vs 0.0272 (+0.0158): beats, noise (boot z +1.12) |
| class_prior | direction/acc | 0.5091 vs 0.4940 (+0.0151): beats (DM z +2.55) | 0.5152 vs 0.4897 (+0.0255): beats (DM z +3.10) | 0.5065 vs 0.4886 (+0.0179): beats (DM z +2.29) |
| class_prior | direction/bal_acc | 0.5138 vs 0.5000 (+0.0138): beats (boot z +2.33) | 0.5227 vs 0.5000 (+0.0227): beats (boot z +3.12) | 0.5156 vs 0.5000 (+0.0156): beats (boot z +2.22) |
| zero_delta | delta/rmse | 142.63 vs 142.63 (+0.00, +0.00%): does not beat | 172.52 vs 172.52 (+0.00, +0.00%): does not beat | 197.34 vs 197.34 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 92.83 vs 92.83 (+0.00, +0.00%): does not beat | 113.81 vs 113.81 (+0.00, +0.00%): does not beat | 131.31 vs 131.31 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 142.63 vs 142.87 (+0.25, +0.17%): beats, noise (DM z +1.65) | 172.52 vs 172.98 (+0.46, +0.26%): beats, noise (DM z +1.71) | 197.34 vs 198.05 (+0.71, +0.36%): beats, noise (DM z +1.77) |
| mean_delta | delta/mae | 92.83 vs 93.12 (+0.30, +0.32%): beats (DM z +2.30) | 113.81 vs 114.38 (+0.57, +0.50%): beats (DM z +2.48) | 131.31 vs 132.08 (+0.77, +0.59%): beats (DM z +2.25) |
| const_var | variance/crps | 69.37 vs 81.14 (+11.77, +14.50%): beats (DM z +26.87) | 84.68 vs 98.59 (+13.91, +14.11%): beats (DM z +22.19) | 96.47 vs 113.51 (+17.04, +15.01%): beats (DM z +19.18) |
| const_var | variance/nll | 6.1908 vs 6.5293 (+0.3385): beats (DM z +22.13) | 6.4013 vs 6.7201 (+0.3188): beats (DM z +17.47) | 6.5068 vs 6.8607 (+0.3539): beats (DM z +15.97) |
| const_var | variance/pit_ks | 0.0903 vs 0.1771 (+0.0867): beats (boot z +10.74) | 0.0882 vs 0.1768 (+0.0887): beats (boot z +8.51) | 0.0804 vs 0.1837 (+0.1033): beats (boot z +9.73) |
| const_var | variance/corr_var_err2_spearman | 0.4770 vs 0.0000 (+0.4770): beats (boot z +20.91) | 0.4867 vs 0.0000 (+0.4867): beats (boot z +20.69) | 0.4968 vs 0.0000 (+0.4968): beats (boot z +19.84) |
| rv_gauss | variance/crps | 69.37 vs 68.03 (-1.35, -1.98%): does not beat, significantly worse (DM z -6.20) | 84.68 vs 83.02 (-1.66, -2.00%): does not beat, significantly worse (DM z -5.13) | 96.47 vs 95.28 (-1.19, -1.25%): does not beat, significantly worse (DM z -3.11) |
| rv_gauss | variance/nll | 6.1908 vs 6.2109 (+0.0201): beats, noise (DM z +0.49) | 6.4013 vs 6.4079 (+0.0067): beats, noise (DM z +0.16) | 6.5068 vs 6.5370 (+0.0302): beats, noise (DM z +0.68) |
| rv_gauss | variance/pit_ks | 0.0903 vs 0.0317 (-0.0586): does not beat, significantly worse (boot z -6.91) | 0.0882 vs 0.0352 (-0.0530): does not beat, significantly worse (boot z -5.31) | 0.0804 vs 0.0321 (-0.0483): does not beat, significantly worse (boot z -4.55) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4770 vs 0.4709 (+0.0060): beats, noise (boot z +1.32) | 0.4867 vs 0.4708 (+0.0159): beats (boot z +2.63) | 0.4968 vs 0.4833 (+0.0134): beats (boot z +1.97) |
| har | variance/crps | 69.37 vs 67.62 (-1.75, -2.59%): does not beat, significantly worse (DM z -8.77) | 84.68 vs 82.51 (-2.17, -2.63%): does not beat, significantly worse (DM z -7.58) | 96.47 vs 94.65 (-1.82, -1.92%): does not beat, significantly worse (DM z -5.44) |
| har | variance/nll | 6.1908 vs 6.1640 (-0.0268): does not beat, noise (DM z -0.91) | 6.4013 vs 6.3525 (-0.0488): does not beat, noise (DM z -1.38) | 6.5068 vs 6.4776 (-0.0292): does not beat, noise (DM z -0.79) |
| har | variance/pit_ks | 0.0903 vs 0.0251 (-0.0652): does not beat, significantly worse (boot z -7.98) | 0.0882 vs 0.0237 (-0.0645): does not beat, significantly worse (boot z -6.35) | 0.0804 vs 0.0211 (-0.0593): does not beat, significantly worse (boot z -5.58) |
| har | variance/corr_var_err2_spearman | 0.4770 vs 0.4888 (-0.0118): does not beat, significantly worse (boot z -2.28) | 0.4867 vs 0.4863 (+0.0004): beats, noise (boot z +0.08) | 0.4968 vs 0.4975 (-0.0007): does not beat, noise (boot z -0.10) |

## Backtest (costs included)

- n_trades: 876
- total_return: 0.0287
- sharpe_net: 3.7600
- sharpe_gross: 3.7600
- sortino: 5.2846
- max_drawdown: 0.0366
- hit_rate: 0.6096
- hit_rate_gross: 0.6096
- profit_factor: 1.0602
- avg_hold_bars: 6.7831
- exposure: 0.4001
- turnover: 1779.2512
- fees_paid: 0.0000
- traded_notional: 17792941.0651
- breakeven_cost_bps: 0.3227
- gross_edge_per_trade_bps: 0.3359
- costs_paid: 0.0000
- gross_pnl: 287.1299
- net_pnl: 287.1299

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 27.5950, indicator 106.9419 (clip 20).
Clipped steps over the run: main 1.0000, indicator 2.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 8.4825 / 0.9855 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3965 / 0.8140 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.5496 / 1.0273 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 3.7318 / 1.5780 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 5.8706 / 10.3110 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 5.3595 / 11.2658 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 27.5950 / 106.9419 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 9.7128 / 11.8021 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 11.8682 / 19.1470 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3888.0000 / 4053.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.961 (corr skip/tower=-0.062), h1=0.794 (corr skip/tower=-0.096), h2=0.486 (corr skip/tower=-0.030).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3186, long_above 0.4987, short_below 0.4880, median 0.4939. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.87% | +3.76 | +3.66% | 876 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.08% .. +5.84%) | -0.35% | -0.63 | | |

The random null enters at the strategy's rate (0.0983 per flat bar), holds 7 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 76% of its seeds on net return, 76% on net Sharpe and 76% on gross return.
