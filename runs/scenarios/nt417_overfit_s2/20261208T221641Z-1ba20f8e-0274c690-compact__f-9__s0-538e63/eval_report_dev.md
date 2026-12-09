# Evaluation report - dev split - run `20261208T221641Z-1ba20f8e-0274c690-compact__f-9__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.7253 | 0.8278 | 0.8783 |
| accuracy | 0.5349 | 0.5367 | 0.5162 |
| balanced accuracy | 0.5295 | 0.5275 | 0.5086 |
| precision (up) | 0.5322 | 0.5306 | 0.5150 |
| recall / sensitivity (up) | 0.7541 | 0.8546 | 0.8867 |
| specificity (down) | 0.3049 | 0.2005 | 0.1305 |
| F1 (up) | 0.6240 | 0.6547 | 0.6516 |
| MCC | 0.0661 | 0.0729 | 0.0262 |
| AUC | 0.5530 | 0.5584 | 0.5569 |
| AUC unmasked (every bar that moved, no deadband) | 0.5438 | 0.5523 | 0.5515 |
| Brier | 0.2496 | 0.2496 | 0.2496 |
| ECE (positive class) | 0.0313 | 0.0333 | 0.0121 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 4469 / 3928 / 1723 / 1457 | 5325 / 4710 / 1181 / 906 | 5641 / 5312 / 797 / 721 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.8203 | 0.7587 | 0.8453 |
| Gaussian readout of the raw heads: MCC | -0.0388 | 0.0006 | -0.0248 |
| Gaussian readout of the raw heads: AUC | 0.4998 | 0.5201 | 0.5099 |
| Gaussian readout of the raw heads: Brier | 0.2543 | 0.2531 | 0.2648 |
| Gaussian readout of the raw heads: ECE | 0.0684 | 0.0584 | 0.1170 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.61 | 213.39 | 246.28 |
| RMSE ($), raw heads | 177.71 | 217.05 | 258.81 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.85 | 148.95 | 171.67 |
| MAE ($), raw heads | 125.20 | 152.59 | 184.68 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0241 | -0.0346 | -0.1044 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0144 | -0.0268 | -0.0591 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0441 | 0.0574 | 0.0707 |
| corr, Spearman, raw heads | 0.0076 | 0.0361 | 0.0356 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 17.30 | 18.87 | 52.49 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.8313 | 0.7656 | 0.8546 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 90.52 | 110.95 | 127.07 |
| CRPSS vs constant variance | 0.0200 | 0.0135 | 0.0204 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0305 | 0.0304 | 0.0299 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0296 | 0.0292 | 0.0278 |
| NLL | 6.5261 | 6.7434 | 6.8680 |
| PIT KS | 0.0445 | 0.0555 | 0.0511 |
| var / err^2 Spearman | 0.2997 | 0.2715 | 0.2772 |
| coverage of the 90% interval | 0.9129 | 0.9086 | 0.9119 |
| width of the 90% interval ($) | 563.89 | 688.18 | 799.80 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0517 | [0.0260, 0.0783] | WORKS |
| h1 | 0.0606 | [0.0246, 0.1002] | WORKS |
| h2 | 0.0940 | [0.0538, 0.1389] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7047 | n/a (beta = 0: served delta is 0) | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.8767 | n/a (beta = 0: served delta is 0) | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.5944 | n/a (beta = 0: served delta is 0) | 0.2860 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6650 | 0.7626 | 0.8100 | 0.5651 |
| expected if the two signs were independent | 0.6402 | 0.6741 | 0.7653 | 0.5132 |

- P(up) unanimity (all three horizons call the same side): 0.7566

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0661 vs 0.0691 (-0.0030): does not beat, noise (boot z -0.23) | 0.0729 vs 0.0496 (+0.0234): beats, noise (boot z +1.19) | 0.0262 vs 0.0527 (-0.0265): does not beat, noise (boot z -1.17) |
| logreg_lags | direction/auc | 0.5530 vs 0.5537 (-0.0006): does not beat, noise (boot z -0.09) | 0.5584 vs 0.5520 (+0.0064): beats, noise (boot z +0.66) | 0.5569 vs 0.5501 (+0.0068): beats, noise (boot z +0.50) |
| logreg_lags | direction/brier | 0.2496 vs 0.2483 (-0.0013): does not beat, significantly worse (DM z -2.95) | 0.2496 vs 0.2481 (-0.0015): does not beat, significantly worse (DM z -2.44) | 0.2496 vs 0.2480 (-0.0016): does not beat, significantly worse (DM z -2.10) |
| logreg_lags | direction/ece_pos | 0.0313 vs 0.0180 (-0.0133): does not beat, significantly worse (boot z -1.98) | 0.0333 vs 0.0061 (-0.0272): does not beat, significantly worse (boot z -2.09) | 0.0121 vs 0.0084 (-0.0037): does not beat, noise (boot z -0.31) |
| logreg_lags | direction/acc | 0.5349 vs 0.5365 (-0.0016): does not beat, noise (DM z -0.27) | 0.5367 vs 0.5285 (+0.0082): beats, noise (DM z +1.15) | 0.5162 vs 0.5279 (-0.0117): does not beat, noise (DM z -1.25) |
| logreg_lags | direction/bal_acc | 0.5295 vs 0.5332 (-0.0037): does not beat, noise (boot z -0.63) | 0.5275 vs 0.5214 (+0.0061): beats, noise (boot z +0.78) | 0.5086 vs 0.5230 (-0.0144): does not beat, noise (boot z -1.74) |
| contrarian | direction/mcc | 0.0661 vs 0.0672 (-0.0011): does not beat, noise (boot z -0.05) | 0.0729 vs 0.0331 (+0.0398): beats, noise (boot z +1.68) | 0.0262 vs 0.0265 (-0.0003): does not beat, noise (boot z -0.01) |
| contrarian | direction/auc | 0.5530 vs 0.5432 (+0.0098): beats, noise (boot z +0.81) | 0.5584 vs 0.5351 (+0.0234): beats, noise (boot z +1.74) | 0.5569 vs 0.5352 (+0.0217): beats, noise (boot z +1.17) |
| contrarian | direction/brier | 0.2496 vs 0.2491 (-0.0005): does not beat, noise (DM z -1.43) | 0.2496 vs 0.2490 (-0.0006): does not beat, noise (DM z -1.18) | 0.2496 vs 0.2489 (-0.0007): does not beat, noise (DM z -1.20) |
| contrarian | direction/ece_pos | 0.0313 vs 0.0221 (-0.0091): does not beat, noise (boot z -0.94) | 0.0333 vs 0.0030 (-0.0302): does not beat, significantly worse (boot z -2.42) | 0.0121 vs 0.0035 (-0.0087): does not beat, noise (boot z -0.83) |
| contrarian | direction/acc | 0.5349 vs 0.5356 (-0.0008): does not beat, noise (DM z -0.08) | 0.5367 vs 0.5213 (+0.0154): beats, noise (DM z +1.66) | 0.5162 vs 0.5166 (-0.0003): does not beat, noise (DM z -0.03) |
| contrarian | direction/bal_acc | 0.5295 vs 0.5321 (-0.0025): does not beat, noise (boot z -0.25) | 0.5275 vs 0.5144 (+0.0131): beats, noise (boot z +1.39) | 0.5086 vs 0.5114 (-0.0028): does not beat, noise (boot z -0.25) |
| class_prior | direction/mcc | 0.0661 vs 0.0000 (+0.0661): beats (boot z +3.69) | 0.0729 vs 0.0000 (+0.0729): beats (boot z +3.16) | 0.0262 vs 0.0000 (+0.0262): beats, noise (boot z +1.05) |
| class_prior | direction/auc | 0.5530 vs 0.5000 (+0.0530): beats (boot z +4.72) | 0.5584 vs 0.5000 (+0.0584): beats (boot z +4.09) | 0.5569 vs 0.5000 (+0.0569): beats (boot z +3.48) |
| class_prior | direction/brier | 0.2496 vs 0.2499 (+0.0003): beats (DM z +2.89) | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.91) | 0.2496 vs 0.2499 (+0.0003): beats, noise (DM z +1.20) |
| class_prior | direction/ece_pos | 0.0313 vs 0.0064 (-0.0248): does not beat, significantly worse (boot z -2.43) | 0.0333 vs 0.0027 (-0.0306): does not beat, significantly worse (boot z -2.34) | 0.0121 vs 0.0020 (-0.0101): does not beat, noise (boot z -0.97) |
| class_prior | direction/acc | 0.5349 vs 0.5119 (+0.0230): beats (DM z +2.38) | 0.5367 vs 0.5140 (+0.0227): beats (DM z +2.47) | 0.5162 vs 0.5101 (+0.0061): beats, noise (DM z +0.73) |
| class_prior | direction/bal_acc | 0.5295 vs 0.5000 (+0.0295): beats (boot z +3.71) | 0.5275 vs 0.5000 (+0.0275): beats (boot z +3.17) | 0.5086 vs 0.5000 (+0.0086): beats, noise (boot z +1.05) |
| zero_delta | delta/rmse | 175.61 vs 175.61 (+0.00, +0.00%): does not beat | 213.39 vs 213.39 (+0.00, +0.00%): does not beat | 246.28 vs 246.28 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 122.85 vs 122.85 (+0.00, +0.00%): does not beat | 148.95 vs 148.95 (+0.00, +0.00%): does not beat | 171.67 vs 171.67 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 175.61 vs 175.61 (+0.00, +0.00%): beats, noise (DM z +0.09) | 213.39 vs 213.39 (+0.00, +0.00%): beats, noise (DM z +0.10) | 246.28 vs 246.28 (+0.01, +0.00%): beats, noise (DM z +0.11) |
| mean_delta | delta/mae | 122.85 vs 122.87 (+0.02, +0.01%): beats, noise (DM z +1.08) | 148.95 vs 148.97 (+0.03, +0.02%): beats, noise (DM z +1.03) | 171.67 vs 171.71 (+0.04, +0.02%): beats, noise (DM z +0.88) |
| const_var | variance/crps | 90.52 vs 92.37 (+1.85, +2.00%): beats (DM z +5.38) | 110.95 vs 112.47 (+1.52, +1.35%): beats (DM z +2.81) | 127.07 vs 129.71 (+2.65, +2.04%): beats (DM z +4.13) |
| const_var | variance/nll | 6.5261 vs 6.5876 (+0.0615): beats (DM z +3.12) | 6.7434 vs 6.7821 (+0.0386): beats, noise (DM z +1.64) | 6.8680 vs 6.9254 (+0.0574): beats (DM z +2.15) |
| const_var | variance/pit_ks | 0.0445 vs 0.0644 (+0.0199): beats (boot z +2.99) | 0.0555 vs 0.0740 (+0.0184): beats (boot z +2.56) | 0.0511 vs 0.0767 (+0.0257): beats (boot z +3.80) |
| const_var | variance/corr_var_err2_spearman | 0.2997 vs 0.0000 (+0.2997): beats (boot z +11.38) | 0.2715 vs 0.0000 (+0.2715): beats (boot z +9.63) | 0.2772 vs 0.0000 (+0.2772): beats (boot z +8.93) |
| rv_gauss | variance/crps | 90.52 vs 89.63 (-0.89, -0.99%): does not beat, significantly worse (DM z -4.86) | 110.95 vs 109.19 (-1.76, -1.62%): does not beat, significantly worse (DM z -5.77) | 127.07 vs 126.11 (-0.95, -0.76%): does not beat, significantly worse (DM z -2.84) |
| rv_gauss | variance/nll | 6.5261 vs 6.5484 (+0.0223): beats, noise (DM z +1.19) | 6.7434 vs 6.7479 (+0.0045): beats, noise (DM z +0.19) | 6.8680 vs 6.8982 (+0.0302): beats, noise (DM z +1.11) |
| rv_gauss | variance/pit_ks | 0.0445 vs 0.0166 (-0.0279): does not beat, significantly worse (boot z -5.82) | 0.0555 vs 0.0223 (-0.0332): does not beat, significantly worse (boot z -6.79) | 0.0511 vs 0.0214 (-0.0296): does not beat, significantly worse (boot z -4.82) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2997 vs 0.2978 (+0.0019): beats, noise (boot z +0.22) | 0.2715 vs 0.2798 (-0.0083): does not beat, noise (boot z -0.76) | 0.2772 vs 0.2753 (+0.0019): beats, noise (boot z +0.17) |
| har | variance/crps | 90.52 vs 89.55 (-0.97, -1.08%): does not beat, significantly worse (DM z -5.44) | 110.95 vs 109.05 (-1.90, -1.74%): does not beat, significantly worse (DM z -6.36) | 127.07 vs 125.84 (-1.23, -0.97%): does not beat, significantly worse (DM z -3.37) |
| har | variance/nll | 6.5261 vs 6.5174 (-0.0087): does not beat, noise (DM z -0.63) | 6.7434 vs 6.7066 (-0.0368): does not beat, significantly worse (DM z -2.18) | 6.8680 vs 6.8489 (-0.0191): does not beat, noise (DM z -1.11) |
| har | variance/pit_ks | 0.0445 vs 0.0192 (-0.0254): does not beat, significantly worse (boot z -5.71) | 0.0555 vs 0.0285 (-0.0270): does not beat, significantly worse (boot z -6.55) | 0.0511 vs 0.0273 (-0.0238): does not beat, significantly worse (boot z -5.92) |
| har | variance/corr_var_err2_spearman | 0.2997 vs 0.3046 (-0.0048): does not beat, noise (boot z -0.58) | 0.2715 vs 0.2852 (-0.0137): does not beat, noise (boot z -1.24) | 0.2772 vs 0.2776 (-0.0004): does not beat, noise (boot z -0.03) |

## Backtest (costs included)

- n_trades: 496
- total_return: 0.0463
- sharpe_net: 4.2091
- sharpe_gross: 4.2091
- sortino: 5.6579
- max_drawdown: 0.0475
- hit_rate: 0.6210
- hit_rate_gross: 0.6210
- profit_factor: 1.0969
- avg_hold_bars: 7.6593
- exposure: 0.2559
- turnover: 1019.8696
- fees_paid: 0.0000
- traded_notional: 10198563.2922
- breakeven_cost_bps: 0.9085
- gross_edge_per_trade_bps: 0.9509
- costs_paid: 0.0000
- gross_pnl: 463.2840
- net_pnl: 463.2840

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 45.5611, indicator 177.1853 (clip 20).
Clipped steps over the run: main 2.0000, indicator 2.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 9.8166 / 5.1624 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.1773 / 4.8191 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.4216 / 1.7076 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 3.8037 / 2.4127 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 34.7425 / 49.4153 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 5.7342 / 14.2580 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 6.8422 / 9.0315 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 45.5611 / 177.1853 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3331.0000 / 3613.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 9.9575 / 5.3921 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3321.0000 / 3609.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.772 (corr skip/tower=0.196), h1=0.692 (corr skip/tower=0.166), h2=0.604 (corr skip/tower=0.124).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6323, long_above 0.5090, short_below 0.4981, median 0.5016. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.63% | +4.21 | +4.75% | 496 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.88% .. +8.99%) | +0.49% | +0.55 | | |

The random null enters at the strategy's rate (0.0449 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 81% of its seeds on net return, 72% on net Sharpe and 81% on gross return.
