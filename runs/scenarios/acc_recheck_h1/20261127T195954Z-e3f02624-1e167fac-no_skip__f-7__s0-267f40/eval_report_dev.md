# Evaluation report - dev split - run `20261127T195954Z-e3f02624-1e167fac-no_skip__f-7__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9904 | 10749 | 11190 |
| n_eff of the scored moves (n scored // bars ahead) | 990 | 716 | 559 |
| true up-rate | 0.4979 | 0.4939 | 0.5013 |
| calls up (predicted up-rate) | 0.3419 | 0.5839 | 0.8023 |
| accuracy | 0.4997 | 0.5236 | 0.5186 |
| balanced accuracy | 0.4990 | 0.5246 | 0.5178 |
| precision (up) | 0.4965 | 0.5150 | 0.5124 |
| recall / sensitivity (up) | 0.3409 | 0.6088 | 0.8201 |
| specificity (down) | 0.6571 | 0.4404 | 0.2156 |
| F1 (up) | 0.4042 | 0.5580 | 0.6307 |
| MCC | -0.0021 | 0.0499 | 0.0448 |
| AUC | 0.5055 | 0.5212 | 0.5211 |
| Brier | 0.2501 | 0.2500 | 0.2498 |
| ECE (positive class) | 0.0146 | 0.0136 | 0.0108 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0021 | 0.0061 | 0.0013 |
| TP / FP / TN / FN | 1681 / 1705 / 3268 / 3250 | 3232 / 3044 / 2396 / 2077 | 4600 / 4378 / 1203 / 1009 |
| Gaussian readout: calls up | 0.2981 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0134 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5145 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2497 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0034 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.2981 | 0.7899 | 0.8265 |
| Gaussian readout of the raw heads: MCC | 0.0134 | 0.0357 | 0.0453 |
| Gaussian readout of the raw heads: AUC | 0.5145 | 0.5292 | 0.5272 |
| Gaussian readout of the raw heads: Brier | 0.2506 | 0.2506 | 0.2513 |
| Gaussian readout of the raw heads: ECE | 0.0323 | 0.0348 | 0.0379 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.25 | 153.33 | 176.76 |
| RMSE ($), raw heads | 125.93 | 153.80 | 177.24 |
| RMSE ($), zero prediction | 125.18 | 153.33 | 176.76 |
| MAE ($), served | 84.47 | 103.93 | 119.52 |
| MAE ($), raw heads | 85.01 | 104.56 | 120.79 |
| MAE ($), zero prediction | 84.51 | 103.93 | 119.52 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0011 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0120 | -0.0062 | -0.0054 |
| EV, served | -0.0005 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0091 | -0.0057 | -0.0039 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0043 | 0.0129 | 0.0346 |
| corr, Spearman, raw heads | 0.0185 | 0.0344 | 0.0422 |
| mean predicted ($), served | -1.20 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -4.36 | 10.14 | 15.33 |
| mean realised ($) | 3.05 | 4.55 | 6.11 |
| share predicted up, raw heads | 0.2837 | 0.7742 | 0.8172 |
| share realised up | 0.4955 | 0.4931 | 0.4966 |
| shrink beta (served = beta x raw, fit on cal) | 0.2751 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 64.78 | 79.72 | 91.15 |
| CRPSS vs constant variance | 0.1305 | 0.1278 | 0.1360 |
| NLL | 6.1846 | 6.3946 | 6.5180 |
| PIT KS | 0.1030 | 0.1028 | 0.0964 |
| var / err^2 Spearman | 0.3157 | 0.3151 | 0.3287 |
| coverage of the 90% interval | 0.8987 | 0.8989 | 0.9006 |
| width of the 90% interval ($) | 363.49 | 450.12 | 521.53 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0123 | [-0.0205, 0.0486] | NOISE |
| h1 | -0.0279 | [-0.0672, 0.0061] | NOISE |
| h2 | -0.0024 | [-0.0423, 0.0365] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.275 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5616 | n/a (beta = 0: served delta is 0) | 0.5952 |
| abs(d h1) <= abs(d h2) | 0.8362 | n/a (beta = 0: served delta is 0) | 0.5662 |
| full chain h0 <= h1 <= h2 | 0.5192 | n/a (beta = 0: served delta is 0) | 0.3056 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7305 | 0.7397 | 0.9126 | 0.4712 |
| expected if the two signs were independent | 0.5887 | 0.5285 | 0.6863 | 0.2532 |

- P(up) unanimity (all three horizons call the same side): 0.4273

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0021 vs 0.0362 (-0.0383): does not beat, noise (boot z -1.48) | 0.0499 vs 0.0215 (+0.0284): beats, noise (boot z +1.38) | 0.0448 vs 0.0162 (+0.0286): beats, noise (boot z +1.04) |
| logreg_lags | direction/auc | 0.5055 vs 0.5296 (-0.0240): does not beat, noise (boot z -1.31) | 0.5212 vs 0.5212 (+0.0000): beats, noise (boot z +0.00) | 0.5211 vs 0.5193 (+0.0018): beats, noise (boot z +0.14) |
| logreg_lags | direction/brier | 0.2501 vs 0.2495 (-0.0006): does not beat, noise (DM z -1.13) | 0.2500 vs 0.2497 (-0.0002): does not beat, noise (DM z -0.34) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.19) |
| logreg_lags | direction/ece_pos | 0.0146 vs 0.0078 (-0.0067): does not beat, noise (boot z -0.63) | 0.0136 vs 0.0064 (-0.0072): does not beat, noise (boot z -0.55) | 0.0108 vs 0.0132 (+0.0025): beats, noise (boot z +0.16) |
| logreg_lags | direction/acc | 0.4997 vs 0.5168 (-0.0171): does not beat, noise (DM z -1.52) | 0.5236 vs 0.5123 (+0.0113): beats, noise (DM z +0.77) | 0.5186 vs 0.5060 (+0.0126): beats, noise (DM z +0.55) |
| logreg_lags | direction/bal_acc | 0.4990 vs 0.5157 (-0.0167): does not beat, noise (boot z -1.41) | 0.5246 vs 0.5090 (+0.0156): beats, noise (boot z +1.65) | 0.5178 vs 0.5067 (+0.0111): beats, noise (boot z +1.00) |
| class_prior | direction/mcc | -0.0021 vs 0.0000 (-0.0021): does not beat, noise (boot z -0.08) | 0.0499 vs 0.0000 (+0.0499): beats (boot z +2.04) | 0.0448 vs 0.0000 (+0.0448): beats, noise (boot z +1.89) |
| class_prior | direction/auc | 0.5055 vs 0.5000 (+0.0055): beats, noise (boot z +0.37) | 0.5212 vs 0.5000 (+0.0212): beats, noise (boot z +1.30) | 0.5211 vs 0.5000 (+0.0211): beats, noise (boot z +1.28) |
| class_prior | direction/brier | 0.2501 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.18) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.02) | 0.2498 vs 0.2501 (+0.0003): beats, noise (DM z +0.37) |
| class_prior | direction/ece_pos | 0.0146 vs 0.0046 (-0.0099): does not beat, noise (boot z -1.03) | 0.0136 vs 0.0019 (-0.0118): does not beat, noise (boot z -1.14) | 0.0108 vs 0.0076 (-0.0031): does not beat, noise (boot z -0.25) |
| class_prior | direction/acc | 0.4997 vs 0.5021 (-0.0024): does not beat, noise (DM z -0.17) | 0.5236 vs 0.5061 (+0.0175): beats, noise (DM z +0.82) | 0.5186 vs 0.4987 (+0.0198): beats, noise (DM z +0.68) |
| class_prior | direction/bal_acc | 0.4990 vs 0.5000 (-0.0010): does not beat, noise (boot z -0.08) | 0.5246 vs 0.5000 (+0.0246): beats (boot z +2.04) | 0.5178 vs 0.5000 (+0.0178): beats, noise (boot z +1.89) |
| zero_delta | delta/rmse | 125.25 vs 125.18 (-0.07, -0.05%): does not beat, noise (DM z -0.81) | 153.33 vs 153.33 (+0.00, +0.00%): does not beat | 176.76 vs 176.76 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 84.47 vs 84.51 (+0.04, +0.05%): beats, noise (DM z +0.59) | 103.93 vs 103.93 (+0.00, +0.00%): does not beat | 119.52 vs 119.52 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 125.25 vs 125.48 (+0.23, +0.19%): beats, noise (DM z +1.73) | 153.33 vs 153.88 (+0.55, +0.36%): beats (DM z +2.07) | 176.76 vs 177.61 (+0.85, +0.48%): beats (DM z +2.06) |
| mean_delta | delta/mae | 84.47 vs 84.69 (+0.21, +0.25%): beats, noise (DM z +1.82) | 103.93 vs 104.18 (+0.25, +0.24%): beats, noise (DM z +1.13) | 119.52 vs 120.03 (+0.51, +0.43%): beats, noise (DM z +1.49) |
| const_var | variance/crps | 64.78 vs 74.51 (+9.72, +13.05%): beats (DM z +24.37) | 79.72 vs 91.41 (+11.69, +12.78%): beats (DM z +20.71) | 91.15 vs 105.50 (+14.35, +13.60%): beats (DM z +18.52) |
| const_var | variance/nll | 6.1846 vs 6.4525 (+0.2679): beats (DM z +17.04) | 6.3946 vs 6.6528 (+0.2582): beats (DM z +15.18) | 6.5180 vs 6.7939 (+0.2760): beats (DM z +12.99) |
| const_var | variance/pit_ks | 0.1030 vs 0.1880 (+0.0850): beats (boot z +15.32) | 0.1028 vs 0.1936 (+0.0908): beats (boot z +13.69) | 0.0964 vs 0.1974 (+0.1010): beats (boot z +13.07) |
| const_var | variance/corr_var_err2_spearman | 0.3157 vs 0.0000 (+0.3157): beats (boot z +12.51) | 0.3151 vs 0.0000 (+0.3151): beats (boot z +11.36) | 0.3287 vs 0.0000 (+0.3287): beats (boot z +11.01) |

## Backtest (costs included)

- n_trades: 488
- total_return: 0.0028
- sharpe_net: 0.5120
- sharpe_gross: 0.5120
- sortino: 0.7022
- max_drawdown: 0.0302
- hit_rate: 0.5574
- hit_rate_gross: 0.5574
- profit_factor: 1.0087
- avg_hold_bars: 12.6004
- exposure: 0.4140
- turnover: 972.9724
- fees_paid: 0.0000
- traded_notional: 9729834.2390
- breakeven_cost_bps: 0.0566
- gross_edge_per_trade_bps: 0.0752
- costs_paid: 0.0000
- gross_pnl: 27.5185
- net_pnl: 27.5185

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 216.3895, indicator 461.4818 (clip 20).
Clipped steps over the run: main 22.0000, indicator 32.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 38.8592 / 154.3690 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3750.0000 / 3982.0000 / 4104.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 10.0263 / 31.2012 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3769.0000 / 3960.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.9527 / 18.0448 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3789.0000 / 3983.0000 / 4088.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.1066 / 15.4659 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4541.0000 / 4801.0000 / 4937.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 52.2209 / 274.7461 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3753.0000 / 3993.0000 / 4144.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 24.2668 / 63.1962 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3754.0000 / 3975.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 216.3895 / 461.4818 | 3.0000 / 2.0000 | 7.0% / 4.7% | 0.0000 | 3929.0000 / 4148.0000 / 4263.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 59.9234 / 209.4097 | 9.0000 / 9.0000 | 20.9% / 20.9% | 0.0000 | 3747.0000 / 3966.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 32.5062 / 107.2459 | 6.0000 / 8.0000 | 14.0% / 18.6% | 0.0000 | 3742.0000 / 4030.0000 / 4077.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-31T00:51:00 .. 2026-04-10T08:21:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4005, long_above 0.5250, short_below 0.4846, median 0.5029. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.28% | +0.51 | +3.02% | 488 |
| buy and hold | +6.89% | +5.91 | +5.00% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.81% .. +8.90%) | +0.84% | +1.07 | | |

The random null enters at the strategy's rate (0.0561 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 52% of its seeds on net return, 52% on net Sharpe and 52% on gross return.
