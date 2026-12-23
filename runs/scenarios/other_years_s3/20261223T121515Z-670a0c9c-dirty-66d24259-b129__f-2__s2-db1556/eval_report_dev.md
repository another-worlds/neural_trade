# Evaluation report - dev split - run `20261223T121515Z-670a0c9c-dirty-66d24259-b129__f-2__s2-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12017 | 12511 | 12823 |
| n_eff of the scored moves (n scored // bars ahead) | 1201 | 834 | 641 |
| true up-rate | 0.4694 | 0.4666 | 0.4623 |
| calls up (predicted up-rate) | 0.6186 | 0.6211 | 0.5923 |
| accuracy | 0.5106 | 0.5202 | 0.5228 |
| balanced accuracy | 0.5179 | 0.5284 | 0.5299 |
| precision (up) | 0.4839 | 0.4894 | 0.4874 |
| recall / sensitivity (up) | 0.6377 | 0.6514 | 0.6245 |
| specificity (down) | 0.3982 | 0.4054 | 0.4354 |
| F1 (up) | 0.5502 | 0.5589 | 0.5475 |
| MCC | 0.0368 | 0.0584 | 0.0608 |
| AUC | 0.5323 | 0.5320 | 0.5404 |
| AUC unmasked (every bar that moved, no deadband) | 0.5227 | 0.5301 | 0.5354 |
| Brier | 0.2497 | 0.2496 | 0.2495 |
| ECE (positive class) | 0.0377 | 0.0359 | 0.0397 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0306 | 0.0334 | 0.0377 |
| TP / FP / TN / FN | 3597 / 3837 / 2539 / 2044 | 3803 / 3968 / 2705 / 2035 | 3702 / 3893 / 3002 / 2226 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5465 | 0.5467 | 0.5524 |
| Gaussian readout of the raw heads: MCC | 0.0303 | 0.0316 | 0.0392 |
| Gaussian readout of the raw heads: AUC | 0.5089 | 0.5179 | 0.5232 |
| Gaussian readout of the raw heads: Brier | 0.2564 | 0.2566 | 0.2554 |
| Gaussian readout of the raw heads: ECE | 0.0572 | 0.0656 | 0.0659 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 173.54 | 210.71 | 240.22 |
| RMSE ($), raw heads | 179.82 | 214.66 | 243.44 |
| RMSE ($), zero prediction | 173.54 | 210.71 | 240.22 |
| MAE ($), served | 116.58 | 143.34 | 165.18 |
| MAE ($), raw heads | 119.71 | 145.47 | 166.99 |
| MAE ($), zero prediction | 116.58 | 143.34 | 165.18 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0737 | -0.0379 | -0.0270 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0742 | -0.0379 | -0.0268 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0630 | -0.0164 | 0.0147 |
| corr, Spearman, raw heads | 0.0188 | 0.0482 | 0.0520 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -2.73 | 0.05 | 0.65 |
| mean realised ($) | -3.87 | -5.72 | -7.52 |
| share predicted up, raw heads | 0.5488 | 0.5488 | 0.5582 |
| share realised up | 0.4733 | 0.4681 | 0.4659 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 85.07 | 104.95 | 121.04 |
| CRPSS vs constant variance | 0.0165 | 0.0136 | 0.0135 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0168 | 0.0159 | 0.0155 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0048 | 0.0032 | 0.0027 |
| NLL | 6.5480 | 6.7643 | 6.8968 |
| PIT KS | 0.0301 | 0.0340 | 0.0357 |
| var / err^2 Spearman | 0.2505 | 0.2279 | 0.2307 |
| coverage of the 90% interval | 0.9042 | 0.9005 | 0.9019 |
| width of the 90% interval ($) | 528.89 | 645.95 | 754.28 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0221 | [-0.0022, 0.0471] | NOISE |
| h1 | 0.0172 | [-0.0082, 0.0454] | NOISE |
| h2 | 0.0237 | [-0.0028, 0.0526] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7593 | n/a (beta = 0: served delta is 0) | 0.6043 |
| abs(d h1) <= abs(d h2) | 0.6672 | n/a (beta = 0: served delta is 0) | 0.5812 |
| full chain h0 <= h1 <= h2 | 0.4757 | n/a (beta = 0: served delta is 0) | 0.3217 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6359 | 0.6983 | 0.7573 | 0.5105 |
| expected if the two signs were independent | 0.5123 | 0.5123 | 0.5113 | 0.3330 |

- P(up) unanimity (all three horizons call the same side): 0.7935

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0368 vs 0.0393 (-0.0024): does not beat, noise (boot z -0.32) | 0.0584 vs 0.0407 (+0.0177): beats, noise (boot z +1.95) | 0.0608 vs 0.0558 (+0.0049): beats, noise (boot z +0.57) |
| logreg_lags | direction/auc | 0.5323 vs 0.5285 (+0.0038): beats, noise (boot z +1.68) | 0.5320 vs 0.5288 (+0.0032): beats, noise (boot z +0.78) | 0.5404 vs 0.5389 (+0.0015): beats, noise (boot z +0.32) |
| logreg_lags | direction/brier | 0.2497 vs 0.2497 (+0.0000): beats, noise (DM z +0.04) | 0.2496 vs 0.2502 (+0.0006): beats, noise (DM z +0.88) | 0.2495 vs 0.2501 (+0.0007): beats, noise (DM z +0.86) |
| logreg_lags | direction/ece_pos | 0.0377 vs 0.0359 (-0.0018): does not beat, noise (boot z -0.93) | 0.0359 vs 0.0424 (+0.0065): beats, noise (boot z +1.54) | 0.0397 vs 0.0526 (+0.0129): beats (boot z +2.92) |
| logreg_lags | direction/acc | 0.5106 vs 0.5183 (-0.0077): does not beat, noise (DM z -1.71) | 0.5202 vs 0.5148 (+0.0054): beats, noise (DM z +1.11) | 0.5228 vs 0.5170 (+0.0058): beats, noise (DM z +1.29) |
| logreg_lags | direction/bal_acc | 0.5179 vs 0.5196 (-0.0017): does not beat, noise (boot z -0.46) | 0.5284 vs 0.5201 (+0.0083): beats, noise (boot z +1.85) | 0.5299 vs 0.5270 (+0.0029): beats, noise (boot z +0.70) |
| contrarian | direction/mcc | 0.0368 vs 0.0128 (+0.0240): beats, noise (boot z +1.64) | 0.0584 vs 0.0385 (+0.0199): beats, noise (boot z +1.84) | 0.0608 vs 0.0399 (+0.0208): beats, noise (boot z +1.38) |
| contrarian | direction/auc | 0.5323 vs 0.5112 (+0.0211): beats (boot z +2.48) | 0.5320 vs 0.5301 (+0.0020): beats, noise (boot z +0.32) | 0.5404 vs 0.5433 (-0.0029): does not beat, noise (boot z -0.35) |
| contrarian | direction/brier | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +0.94) | 0.2496 vs 0.2501 (+0.0004): beats, noise (DM z +0.81) | 0.2495 vs 0.2500 (+0.0006): beats, noise (DM z +0.81) |
| contrarian | direction/ece_pos | 0.0377 vs 0.0342 (-0.0035): does not beat, noise (boot z -1.68) | 0.0359 vs 0.0437 (+0.0078): beats, noise (boot z +1.84) | 0.0397 vs 0.0528 (+0.0131): beats (boot z +2.98) |
| contrarian | direction/acc | 0.5106 vs 0.5025 (+0.0081): beats, noise (DM z +1.04) | 0.5202 vs 0.5100 (+0.0102): beats, noise (DM z +1.84) | 0.5228 vs 0.5043 (+0.0186): beats (DM z +2.35) |
| contrarian | direction/bal_acc | 0.5179 vs 0.5064 (+0.0116): beats, noise (boot z +1.60) | 0.5284 vs 0.5186 (+0.0098): beats, noise (boot z +1.85) | 0.5299 vs 0.5185 (+0.0114): beats, noise (boot z +1.59) |
| class_prior | direction/mcc | 0.0368 vs 0.0000 (+0.0368): beats (boot z +2.08) | 0.0584 vs 0.0000 (+0.0584): beats (boot z +2.82) | 0.0608 vs 0.0000 (+0.0608): beats (boot z +2.89) |
| class_prior | direction/auc | 0.5323 vs 0.5000 (+0.0323): beats (boot z +2.82) | 0.5320 vs 0.5000 (+0.0320): beats (boot z +2.46) | 0.5404 vs 0.5000 (+0.0404): beats (boot z +2.95) |
| class_prior | direction/brier | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +0.76) | 0.2496 vs 0.2505 (+0.0008): beats (DM z +2.72) | 0.2495 vs 0.2510 (+0.0015): beats (DM z +3.75) |
| class_prior | direction/ece_pos | 0.0377 vs 0.0324 (-0.0053): does not beat, significantly worse (boot z -5.26) | 0.0359 vs 0.0397 (+0.0038): beats, noise (boot z +1.09) | 0.0397 vs 0.0490 (+0.0093): beats (boot z +2.55) |
| class_prior | direction/acc | 0.5106 vs 0.4694 (+0.0412): beats (DM z +3.38) | 0.5202 vs 0.4666 (+0.0536): beats (DM z +3.88) | 0.5228 vs 0.4623 (+0.0605): beats (DM z +3.86) |
| class_prior | direction/bal_acc | 0.5179 vs 0.5000 (+0.0179): beats (boot z +2.08) | 0.5284 vs 0.5000 (+0.0284): beats (boot z +2.82) | 0.5299 vs 0.5000 (+0.0299): beats (boot z +2.88) |
| zero_delta | delta/rmse | 173.54 vs 173.54 (+0.00, +0.00%): does not beat | 210.71 vs 210.71 (+0.00, +0.00%): does not beat | 240.22 vs 240.22 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 116.58 vs 116.58 (+0.00, +0.00%): does not beat | 143.34 vs 143.34 (+0.00, +0.00%): does not beat | 165.18 vs 165.18 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 173.54 vs 173.54 (+0.01, +0.00%): beats, noise (DM z +1.02) | 210.71 vs 210.72 (+0.01, +0.01%): beats, noise (DM z +1.01) | 240.22 vs 240.24 (+0.02, +0.01%): beats, noise (DM z +1.00) |
| mean_delta | delta/mae | 116.58 vs 116.60 (+0.02, +0.02%): beats (DM z +2.72) | 143.34 vs 143.37 (+0.03, +0.02%): beats (DM z +2.70) | 165.18 vs 165.23 (+0.05, +0.03%): beats (DM z +2.61) |
| const_var | variance/crps | 85.07 vs 86.50 (+1.43, +1.65%): beats (DM z +6.37) | 104.95 vs 106.39 (+1.45, +1.36%): beats (DM z +5.30) | 121.04 vs 122.70 (+1.65, +1.35%): beats (DM z +4.99) |
| const_var | variance/nll | 6.5480 vs 6.6546 (+0.1067): beats (DM z +3.95) | 6.7643 vs 6.8522 (+0.0879): beats (DM z +3.07) | 6.8968 vs 6.9862 (+0.0895): beats (DM z +2.89) |
| const_var | variance/pit_ks | 0.0301 vs 0.0322 (+0.0021): beats, noise (boot z +0.50) | 0.0340 vs 0.0346 (+0.0006): beats, noise (boot z +0.16) | 0.0357 vs 0.0379 (+0.0022): beats, noise (boot z +0.87) |
| const_var | variance/corr_var_err2_spearman | 0.2505 vs 0.0000 (+0.2505): beats (boot z +11.63) | 0.2279 vs 0.0000 (+0.2279): beats (boot z +9.62) | 0.2307 vs 0.0000 (+0.2307): beats (boot z +8.24) |
| rv_gauss | variance/crps | 85.07 vs 86.09 (+1.01, +1.17%): beats (DM z +3.62) | 104.95 vs 106.05 (+1.10, +1.04%): beats (DM z +2.68) | 121.04 vs 122.37 (+1.32, +1.08%): beats (DM z +2.49) |
| rv_gauss | variance/nll | 6.5480 vs 6.6237 (+0.0757): beats (DM z +3.64) | 6.7643 vs 6.8232 (+0.0589): beats (DM z +2.50) | 6.8968 vs 6.9698 (+0.0730): beats (DM z +2.51) |
| rv_gauss | variance/pit_ks | 0.0301 vs 0.0280 (-0.0021): does not beat, noise (boot z -0.87) | 0.0340 vs 0.0341 (+0.0001): beats, noise (boot z +0.05) | 0.0357 vs 0.0373 (+0.0017): beats, noise (boot z +0.55) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2505 vs 0.2256 (+0.0249): beats (boot z +2.10) | 0.2279 vs 0.2230 (+0.0048): beats, noise (boot z +0.33) | 0.2307 vs 0.2272 (+0.0035): beats, noise (boot z +0.22) |
| har | variance/crps | 85.07 vs 85.05 (-0.03, -0.03%): does not beat, noise (DM z -0.19) | 104.95 vs 104.70 (-0.25, -0.24%): does not beat, noise (DM z -1.14) | 121.04 vs 120.79 (-0.25, -0.21%): does not beat, noise (DM z -1.00) |
| har | variance/nll | 6.5480 vs 6.5920 (+0.0440): beats, noise (DM z +1.05) | 6.7643 vs 6.7836 (+0.0193): beats, noise (DM z +0.51) | 6.8968 vs 6.8967 (-0.0000): does not beat, noise (DM z -0.00) |
| har | variance/pit_ks | 0.0301 vs 0.0283 (-0.0018): does not beat, noise (boot z -0.55) | 0.0340 vs 0.0330 (-0.0010): does not beat, noise (boot z -0.31) | 0.0357 vs 0.0358 (+0.0001): beats, noise (boot z +0.03) |
| har | variance/corr_var_err2_spearman | 0.2505 vs 0.2480 (+0.0026): beats, noise (boot z +0.22) | 0.2279 vs 0.2456 (-0.0177): does not beat, noise (boot z -1.25) | 0.2307 vs 0.2506 (-0.0199): does not beat, noise (boot z -1.34) |

## Backtest (costs included)

- n_trades: 827
- total_return: 0.0878
- sharpe_net: 5.6501
- sharpe_gross: 5.6501
- sortino: 8.4063
- max_drawdown: 0.0723
- hit_rate: 0.6106
- hit_rate_gross: 0.6106
- profit_factor: 1.0985
- avg_hold_bars: 7.7618
- exposure: 0.4322
- turnover: 1687.7628
- fees_paid: 0.0000
- traded_notional: 16878704.3337
- breakeven_cost_bps: 1.0403
- gross_edge_per_trade_bps: 1.0743
- costs_paid: 0.0000
- gross_pnl: 877.9200
- net_pnl: 877.9200

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 665.0480, indicator 358.5162 (clip 20).
Clipped steps over the run: main 11.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 36.0303 / 24.6778 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 4019.0000 / 4275.0000 / 4396.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.8374 / 1.0845 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4065.0000 / 4226.0000 / 4341.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.0159 / 1.7872 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4083.0000 / 4279.0000 / 4336.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 18.7867 / 6.3932 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4880.0000 / 5090.0000 / 5226.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 70.5949 / 33.6066 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 4042.0000 / 4222.0000 / 4319.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.1936 / 56.5626 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4084.0000 / 4279.0000 / 4343.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 86.4636 / 294.2671 | 5.0000 / 3.0000 | 11.6% / 7.0% | 0.0000 | 4212.0000 / 4422.0000 / 4499.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 20.1542 / 47.5480 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 4094.0000 / 4300.0000 / 4359.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 665.0480 / 358.5162 | 3.0000 / 1.0000 | 7.0% / 2.3% | 0.0000 | 4040.0000 / 4257.0000 / 4380.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.882 (corr skip/tower=0.469), h1=0.867 (corr skip/tower=0.126), h2=0.855 (corr skip/tower=0.183).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2021-10-21T09:39:00 .. 2021-10-31T17:09:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8315, long_above 0.5216, short_below 0.4834, median 0.5031. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +8.78% | +5.65 | +7.23% | 827 |
| buy and hold | -8.79% | -4.10 | +12.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -12.46% .. +11.75%) | -0.21% | -0.07 | | |

The random null enters at the strategy's rate (0.0981 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 87% of its seeds on net return, 82% on net Sharpe and 87% on gross return.
