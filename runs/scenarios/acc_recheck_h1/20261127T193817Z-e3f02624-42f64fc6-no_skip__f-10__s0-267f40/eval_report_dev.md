# Evaluation report - dev split - run `20261127T193817Z-e3f02624-42f64fc6-no_skip__f-10__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.1824 | 0.0747 | 0.1557 |
| accuracy | 0.4956 | 0.4890 | 0.5048 |
| balanced accuracy | 0.5014 | 0.4990 | 0.5134 |
| precision (up) | 0.5130 | 0.5048 | 0.5556 |
| recall / sensitivity (up) | 0.1837 | 0.0737 | 0.1687 |
| specificity (down) | 0.8191 | 0.9243 | 0.8581 |
| F1 (up) | 0.2705 | 0.1286 | 0.2588 |
| MCC | 0.0036 | -0.0039 | 0.0370 |
| AUC | 0.5165 | 0.5089 | 0.5278 |
| Brier | 0.2502 | 0.2502 | 0.2499 |
| ECE (positive class) | 0.0188 | 0.0202 | 0.0191 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 810 / 769 / 3481 / 3599 | 366 / 359 / 4381 / 4601 | 890 / 712 / 4305 / 4385 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.0944 | 0.0384 | 0.2173 |
| Gaussian readout of the raw heads: MCC | 0.0087 | 0.0152 | 0.0452 |
| Gaussian readout of the raw heads: AUC | 0.5197 | 0.5192 | 0.5313 |
| Gaussian readout of the raw heads: Brier | 0.2510 | 0.2615 | 0.2536 |
| Gaussian readout of the raw heads: ECE | 0.0369 | 0.1023 | 0.0610 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.30 | 154.43 | 178.57 |
| RMSE ($), raw heads | 125.60 | 159.66 | 181.93 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.32 | 101.69 | 118.17 |
| MAE ($), raw heads | 82.60 | 107.09 | 120.95 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0048 | -0.0689 | -0.0379 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | 0.0015 | -0.0128 | -0.0156 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0409 | 0.0097 | 0.0172 |
| corr, Spearman, raw heads | 0.0363 | 0.0348 | 0.0456 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -7.42 | -32.43 | -21.45 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.0968 | 0.0412 | 0.2201 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.26 | 78.61 | 91.06 |
| CRPSS vs constant variance | 0.1336 | 0.1200 | 0.1191 |
| NLL | 6.1844 | 6.4040 | 6.5366 |
| PIT KS | 0.1036 | 0.1114 | 0.1150 |
| var / err^2 Spearman | 0.2357 | 0.2463 | 0.2682 |
| coverage of the 90% interval | 0.8914 | 0.8849 | 0.8774 |
| width of the 90% interval ($) | 345.92 | 419.80 | 477.65 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0202 | [-0.0604, 0.0186] | NOISE |
| h1 | -0.0040 | [-0.0503, 0.0418] | NOISE |
| h2 | 0.0008 | [-0.0440, 0.0426] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.9575 | n/a (beta = 0: served delta is 0) | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.2584 | n/a (beta = 0: served delta is 0) | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.2229 | n/a (beta = 0: served delta is 0) | 0.3277 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8056 | 0.9312 | 0.8929 | 0.7052 |
| expected if the two signs were independent | 0.7877 | 0.8931 | 0.6925 | 0.5656 |

- P(up) unanimity (all three horizons call the same side): 0.7620

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0036 vs 0.0008 (+0.0028): beats, noise (boot z +0.08) | -0.0039 vs 0.0176 (-0.0215): does not beat, noise (boot z -0.72) | 0.0370 vs 0.0411 (-0.0041): does not beat, noise (boot z -0.13) |
| logreg_lags | direction/auc | 0.5165 vs 0.5127 (+0.0037): beats, noise (boot z +0.20) | 0.5089 vs 0.5147 (-0.0058): does not beat, noise (boot z -0.28) | 0.5278 vs 0.5271 (+0.0007): beats, noise (boot z +0.03) |
| logreg_lags | direction/brier | 0.2502 vs 0.2498 (-0.0003): does not beat, noise (DM z -0.63) | 0.2502 vs 0.2498 (-0.0003): does not beat, noise (DM z -0.69) | 0.2499 vs 0.2495 (-0.0004): does not beat, noise (DM z -0.86) |
| logreg_lags | direction/ece_pos | 0.0188 vs 0.0173 (-0.0015): does not beat, noise (boot z -0.15) | 0.0202 vs 0.0174 (-0.0028): does not beat, noise (boot z -0.43) | 0.0191 vs 0.0170 (-0.0021): does not beat, noise (boot z -0.30) |
| logreg_lags | direction/acc | 0.4956 vs 0.4986 (-0.0030): does not beat, noise (DM z -0.19) | 0.4890 vs 0.5060 (-0.0170): does not beat, noise (DM z -1.07) | 0.5048 vs 0.5179 (-0.0131): does not beat, noise (DM z -0.78) |
| logreg_lags | direction/bal_acc | 0.5014 vs 0.5004 (+0.0010): beats, noise (boot z +0.07) | 0.4990 vs 0.5086 (-0.0096): does not beat, noise (boot z -0.77) | 0.5134 vs 0.5202 (-0.0068): does not beat, noise (boot z -0.47) |
| class_prior | direction/mcc | 0.0036 vs 0.0000 (+0.0036): beats, noise (boot z +0.14) | -0.0039 vs 0.0000 (-0.0039): does not beat, noise (boot z -0.18) | 0.0370 vs 0.0000 (+0.0370): beats, noise (boot z +1.49) |
| class_prior | direction/auc | 0.5165 vs 0.5000 (+0.0165): beats, noise (boot z +1.11) | 0.5089 vs 0.5000 (+0.0089): beats, noise (boot z +0.52) | 0.5278 vs 0.5000 (+0.0278): beats, noise (boot z +1.62) |
| class_prior | direction/brier | 0.2502 vs 0.2501 (-0.0001): does not beat, noise (DM z -0.25) | 0.2502 vs 0.2501 (-0.0001): does not beat, noise (DM z -0.32) | 0.2499 vs 0.2501 (+0.0002): beats, noise (DM z +0.82) |
| class_prior | direction/ece_pos | 0.0188 vs 0.0131 (-0.0058): does not beat, noise (boot z -0.92) | 0.0202 vs 0.0150 (-0.0052): does not beat, noise (boot z -1.10) | 0.0191 vs 0.0157 (-0.0035): does not beat, noise (boot z -0.83) |
| class_prior | direction/acc | 0.4956 vs 0.4908 (+0.0047): beats, noise (DM z +0.43) | 0.4890 vs 0.4883 (+0.0007): beats, noise (DM z +0.11) | 0.5048 vs 0.4875 (+0.0173): beats, noise (DM z +1.59) |
| class_prior | direction/bal_acc | 0.5014 vs 0.5000 (+0.0014): beats, noise (boot z +0.14) | 0.4990 vs 0.5000 (-0.0010): does not beat, noise (boot z -0.18) | 0.5134 vs 0.5000 (+0.0134): beats, noise (boot z +1.48) |
| zero_delta | delta/rmse | 125.30 vs 125.30 (+0.00, +0.00%): does not beat | 154.43 vs 154.43 (+0.00, +0.00%): does not beat | 178.57 vs 178.57 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 82.32 vs 82.32 (+0.00, +0.00%): does not beat | 101.69 vs 101.69 (+0.00, +0.00%): does not beat | 118.17 vs 118.17 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 125.30 vs 125.37 (+0.07, +0.05%): beats, noise (DM z +1.33) | 154.43 vs 154.55 (+0.12, +0.08%): beats, noise (DM z +1.36) | 178.57 vs 178.76 (+0.19, +0.11%): beats, noise (DM z +1.38) |
| mean_delta | delta/mae | 82.32 vs 82.39 (+0.07, +0.08%): beats, noise (DM z +1.62) | 101.69 vs 101.77 (+0.08, +0.08%): beats, noise (DM z +1.07) | 118.17 vs 118.30 (+0.13, +0.11%): beats, noise (DM z +1.11) |
| const_var | variance/crps | 63.26 vs 73.01 (+9.75, +13.36%): beats (DM z +29.20) | 78.61 vs 89.33 (+10.72, +12.00%): beats (DM z +23.20) | 91.06 vs 103.37 (+12.31, +11.91%): beats (DM z +19.45) |
| const_var | variance/nll | 6.1844 vs 6.4391 (+0.2547): beats (DM z +12.57) | 6.4040 vs 6.6337 (+0.2297): beats (DM z +11.98) | 6.5366 vs 6.7746 (+0.2380): beats (DM z +12.56) |
| const_var | variance/pit_ks | 0.1036 vs 0.1872 (+0.0836): beats (boot z +18.42) | 0.1114 vs 0.1888 (+0.0773): beats (boot z +15.44) | 0.1150 vs 0.1889 (+0.0739): beats (boot z +16.58) |
| const_var | variance/corr_var_err2_spearman | 0.2357 vs 0.0000 (+0.2357): beats (boot z +8.62) | 0.2463 vs 0.0000 (+0.2463): beats (boot z +8.65) | 0.2682 vs 0.0000 (+0.2682): beats (boot z +8.84) |

## Backtest (costs included)

- n_trades: 349
- total_return: 0.0022
- sharpe_net: 0.5032
- sharpe_gross: 0.5032
- sortino: 0.6965
- max_drawdown: 0.0275
- hit_rate: 0.5186
- hit_rate_gross: 0.5186
- profit_factor: 1.0105
- avg_hold_bars: 13.5960
- exposure: 0.3195
- turnover: 701.8058
- fees_paid: 0.0000
- traded_notional: 7018002.9006
- breakeven_cost_bps: 0.0633
- gross_edge_per_trade_bps: 0.0795
- costs_paid: 0.0000
- gross_pnl: 22.2184
- net_pnl: 22.2184

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 754.2916, indicator 1987.4204 (clip 20).
Clipped steps over the run: main 16.0000, indicator 28.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 33.4144 / 25.1417 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.6228 / 1.4592 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.8816 / 39.5258 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.2933 / 7.4119 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.1358 / 30.0873 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3556.0000 / 3857.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 26.2073 / 80.8707 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3642.0000 / 3841.0000 / 4029.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 19.6683 / 49.2408 | 0.0000 / 5.0000 | 0.0% / 11.6% | 0.0000 | 3744.0000 / 4002.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.9841 / 42.9845 | 1.0000 / 7.0000 | 2.3% / 16.3% | 0.0000 | 3617.0000 / 3836.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 754.2916 / 1987.4204 | 4.0000 / 8.0000 | 9.3% / 18.6% | 0.0000 | 3601.0000 / 3922.0000 / 4037.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 62.4678 / 79.9003 | 9.0000 / 3.0000 | 20.9% / 7.0% | 0.0000 | 3583.0000 / 3851.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4498, long_above 0.5025, short_below 0.4824, median 0.4923. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.22% | +0.50 | +2.75% | 349 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.00% .. +4.57%) | -0.17% | -0.36 | | |

The random null enters at the strategy's rate (0.0345 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 55% of its seeds on net return, 55% on net Sharpe and 55% on gross return.
