# Evaluation report - dev split - run `20261127T201216Z-e3f02624-5a5e6b97-no_skip__f-5__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12037 | 12397 | 12743 |
| n_eff of the scored moves (n scored // bars ahead) | 1203 | 826 | 637 |
| true up-rate | 0.4614 | 0.4599 | 0.4567 |
| calls up (predicted up-rate) | 0.7586 | 0.7185 | 0.6453 |
| accuracy | 0.4863 | 0.4967 | 0.4865 |
| balanced accuracy | 0.5063 | 0.5143 | 0.4991 |
| precision (up) | 0.4656 | 0.4699 | 0.4560 |
| recall / sensitivity (up) | 0.7654 | 0.7340 | 0.6443 |
| specificity (down) | 0.2473 | 0.2947 | 0.3539 |
| F1 (up) | 0.5790 | 0.5729 | 0.5341 |
| MCC | 0.0147 | 0.0317 | -0.0019 |
| AUC | 0.5014 | 0.5182 | 0.4918 |
| Brier | 0.2506 | 0.2505 | 0.2502 |
| ECE (positive class) | 0.0461 | 0.0490 | 0.0445 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0386 | 0.0401 | 0.0433 |
| TP / FP / TN / FN | 4251 / 4880 / 1603 / 1303 | 4185 / 4722 / 1973 / 1517 | 3750 / 4473 / 2450 / 2070 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7191 | 0.6939 | 0.8540 |
| Gaussian readout of the raw heads: MCC | 0.0245 | 0.0047 | 0.0332 |
| Gaussian readout of the raw heads: AUC | 0.5085 | 0.4934 | 0.5075 |
| Gaussian readout of the raw heads: Brier | 0.2513 | 0.2530 | 0.2549 |
| Gaussian readout of the raw heads: ECE | 0.0502 | 0.0557 | 0.0793 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 176.99 | 215.16 | 247.49 |
| RMSE ($), raw heads | 177.15 | 216.25 | 249.17 |
| RMSE ($), zero prediction | 176.99 | 215.16 | 247.49 |
| MAE ($), served | 126.96 | 154.67 | 178.61 |
| MAE ($), raw heads | 127.32 | 155.54 | 180.24 |
| MAE ($), zero prediction | 126.96 | 154.67 | 178.61 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0019 | -0.0102 | -0.0137 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | 0.0005 | -0.0068 | -0.0022 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0246 | -0.0301 | 0.0137 |
| corr, Spearman, raw heads | 0.0144 | -0.0185 | 0.0078 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 3.88 | 5.53 | 15.42 |
| mean realised ($) | -7.53 | -11.29 | -15.06 |
| share predicted up, raw heads | 0.7150 | 0.6904 | 0.8502 |
| share realised up | 0.4647 | 0.4664 | 0.4646 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 92.61 | 113.51 | 131.61 |
| CRPSS vs constant variance | 0.0151 | 0.0126 | 0.0084 |
| NLL | 6.5993 | 6.8168 | 6.9896 |
| PIT KS | 0.0405 | 0.0415 | 0.0429 |
| var / err^2 Spearman | 0.2321 | 0.2077 | 0.1835 |
| coverage of the 90% interval | 0.9086 | 0.9088 | 0.9057 |
| width of the 90% interval ($) | 567.09 | 698.88 | 798.26 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0182 | [-0.0510, 0.0146] | NOISE |
| h1 | -0.0093 | [-0.0484, 0.0204] | NOISE |
| h2 | -0.0346 | [-0.0756, 0.0033] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8153 | n/a (beta = 0: served delta is 0) | 0.5932 |
| abs(d h1) <= abs(d h2) | 0.8333 | n/a (beta = 0: served delta is 0) | 0.5813 |
| full chain h0 <= h1 <= h2 | 0.6637 | n/a (beta = 0: served delta is 0) | 0.3141 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6655 | 0.7725 | 0.7437 | 0.5043 |
| expected if the two signs were independent | 0.6077 | 0.5789 | 0.6036 | 0.3398 |

- P(up) unanimity (all three horizons call the same side): 0.6498

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0147 vs 0.0446 (-0.0299): does not beat, noise (boot z -1.20) | 0.0317 vs 0.0304 (+0.0013): beats, noise (boot z +0.06) | -0.0019 vs 0.0389 (-0.0408): does not beat, noise (boot z -1.70) |
| logreg_lags | direction/auc | 0.5014 vs 0.5280 (-0.0266): does not beat, significantly worse (boot z -2.13) | 0.5182 vs 0.5316 (-0.0133): does not beat, noise (boot z -1.05) | 0.4918 vs 0.5353 (-0.0435): does not beat, significantly worse (boot z -2.66) |
| logreg_lags | direction/brier | 0.2506 vs 0.2513 (+0.0007): beats, noise (DM z +0.60) | 0.2505 vs 0.2511 (+0.0006): beats, noise (DM z +0.45) | 0.2502 vs 0.2514 (+0.0012): beats, noise (DM z +0.80) |
| logreg_lags | direction/ece_pos | 0.0461 vs 0.0572 (+0.0112): beats (boot z +2.05) | 0.0490 vs 0.0621 (+0.0132): beats (boot z +2.36) | 0.0445 vs 0.0659 (+0.0215): beats (boot z +4.87) |
| logreg_lags | direction/acc | 0.4863 vs 0.5172 (-0.0308): does not beat, significantly worse (DM z -2.59) | 0.4967 vs 0.5084 (-0.0117): does not beat, noise (DM z -0.95) | 0.4865 vs 0.5084 (-0.0219): does not beat, noise (DM z -1.87) |
| logreg_lags | direction/bal_acc | 0.5063 vs 0.5222 (-0.0159): does not beat, noise (boot z -1.38) | 0.5143 vs 0.5150 (-0.0007): does not beat, noise (boot z -0.06) | 0.4991 vs 0.5190 (-0.0198): does not beat, noise (boot z -1.71) |
| class_prior | direction/mcc | 0.0147 vs 0.0000 (+0.0147): beats, noise (boot z +0.67) | 0.0317 vs 0.0000 (+0.0317): beats, noise (boot z +1.32) | -0.0019 vs 0.0000 (-0.0019): does not beat, noise (boot z -0.07) |
| class_prior | direction/auc | 0.5014 vs 0.5000 (+0.0014): beats, noise (boot z +0.11) | 0.5182 vs 0.5000 (+0.0182): beats, noise (boot z +1.17) | 0.4918 vs 0.5000 (-0.0082): does not beat, noise (boot z -0.47) |
| class_prior | direction/brier | 0.2506 vs 0.2501 (-0.0006): does not beat, noise (DM z -1.73) | 0.2505 vs 0.2501 (-0.0005): does not beat, noise (DM z -1.09) | 0.2502 vs 0.2503 (+0.0001): beats, noise (DM z +0.95) |
| class_prior | direction/ece_pos | 0.0461 vs 0.0397 (-0.0064): does not beat, significantly worse (boot z -4.05) | 0.0490 vs 0.0407 (-0.0082): does not beat, significantly worse (boot z -12.04) | 0.0445 vs 0.0461 (+0.0017): beats, noise (boot z +0.66) |
| class_prior | direction/acc | 0.4863 vs 0.4614 (+0.0249): beats (DM z +2.38) | 0.4967 vs 0.4599 (+0.0368): beats (DM z +2.79) | 0.4865 vs 0.4567 (+0.0298): beats, noise (DM z +1.92) |
| class_prior | direction/bal_acc | 0.5063 vs 0.5000 (+0.0063): beats, noise (boot z +0.67) | 0.5143 vs 0.5000 (+0.0143): beats, noise (boot z +1.31) | 0.4991 vs 0.5000 (-0.0009): does not beat, noise (boot z -0.07) |
| zero_delta | delta/rmse | 176.99 vs 176.99 (+0.00, +0.00%): does not beat | 215.16 vs 215.16 (+0.00, +0.00%): does not beat | 247.49 vs 247.49 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 126.96 vs 126.96 (+0.00, +0.00%): does not beat | 154.67 vs 154.67 (+0.00, +0.00%): does not beat | 178.61 vs 178.61 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 176.99 vs 177.03 (+0.04, +0.02%): beats, noise (DM z +1.94) | 215.16 vs 215.24 (+0.08, +0.04%): beats, noise (DM z +1.95) | 247.49 vs 247.61 (+0.12, +0.05%): beats, noise (DM z +1.96) |
| mean_delta | delta/mae | 126.96 vs 127.03 (+0.07, +0.05%): beats (DM z +3.76) | 154.67 vs 154.77 (+0.10, +0.06%): beats (DM z +2.98) | 178.61 vs 178.75 (+0.14, +0.08%): beats (DM z +2.74) |
| const_var | variance/crps | 92.61 vs 94.03 (+1.42, +1.51%): beats (DM z +6.43) | 113.51 vs 114.96 (+1.45, +1.26%): beats (DM z +5.65) | 131.61 vs 132.73 (+1.12, +0.84%): beats (DM z +5.21) |
| const_var | variance/nll | 6.5993 vs 6.6982 (+0.0989): beats (DM z +3.29) | 6.8168 vs 6.8900 (+0.0732): beats (DM z +2.74) | 6.9896 vs 7.0321 (+0.0425): beats, noise (DM z +1.84) |
| const_var | variance/pit_ks | 0.0405 vs 0.0413 (+0.0009): beats, noise (boot z +0.11) | 0.0415 vs 0.0453 (+0.0038): beats, noise (boot z +0.53) | 0.0429 vs 0.0478 (+0.0048): beats (boot z +2.23) |
| const_var | variance/corr_var_err2_spearman | 0.2321 vs 0.0000 (+0.2321): beats (boot z +9.99) | 0.2077 vs 0.0000 (+0.2077): beats (boot z +7.81) | 0.1835 vs 0.0000 (+0.1835): beats (boot z +6.43) |

## Backtest (costs included)

- n_trades: 401
- total_return: -0.0701
- sharpe_net: -6.5377
- sharpe_gross: -6.5377
- sortino: -9.3087
- max_drawdown: 0.1271
- hit_rate: 0.5087
- hit_rate_gross: 0.5087
- profit_factor: 0.8496
- avg_hold_bars: 13.1521
- exposure: 0.3551
- turnover: 746.7476
- fees_paid: 0.0000
- traded_notional: 7466492.9918
- breakeven_cost_bps: -1.8787
- gross_edge_per_trade_bps: -1.7634
- costs_paid: 0.0000
- gross_pnl: -701.3469
- net_pnl: -701.3469

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 183.8847, indicator 211.1906 (clip 20).
Clipped steps over the run: main 18.0000, indicator 31.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 33.5940 / 31.3688 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3455.0000 / 3751.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 6.6362 / 27.1439 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3442.0000 / 3729.0000 / 3868.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.8449 / 11.4724 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3432.0000 / 3742.0000 / 3893.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 27.5588 / 156.8702 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 4118.0000 / 4456.0000 / 4710.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.1851 / 21.2250 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3464.0000 / 3746.0000 / 3919.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.7567 / 39.6301 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3493.0000 / 3745.0000 / 3960.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.0319 / 60.5786 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 3548.0000 / 3804.0000 / 3977.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 32.0596 / 69.5024 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 3419.0000 / 3711.0000 / 3886.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 183.8847 / 211.1906 | 13.0000 / 9.0000 | 30.2% / 20.9% | 0.0000 | 3451.0000 / 3707.0000 / 3867.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-31T21:57:00 .. 2026-06-11T05:27:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.722, long_above 0.5155, short_below 0.4817, median 0.4995. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -7.01% | -6.54 | +12.71% | 401 |
| buy and hold | -15.27% | -8.60 | +20.26% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -12.37% .. +8.94%) | -1.10% | -1.01 | | |

The random null enters at the strategy's rate (0.0419 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 19% of its seeds on net return, 20% on net Sharpe and 19% on gross return.
