# Evaluation report - dev split - run `20261201T212736Z-006d0d20-1ec626e3-hygiene__f-6__s0-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8416 | 9439 | 10135 |
| n_eff of the scored moves (n scored // bars ahead) | 841 | 629 | 506 |
| true up-rate | 0.4958 | 0.4925 | 0.4926 |
| calls up (predicted up-rate) | 0.5909 | 0.5683 | 0.4673 |
| accuracy | 0.5269 | 0.5278 | 0.5304 |
| balanced accuracy | 0.5276 | 0.5288 | 0.5300 |
| precision (up) | 0.5192 | 0.5179 | 0.5247 |
| recall / sensitivity (up) | 0.6187 | 0.5975 | 0.4977 |
| specificity (down) | 0.4365 | 0.4601 | 0.5622 |
| F1 (up) | 0.5646 | 0.5549 | 0.5108 |
| MCC | 0.0562 | 0.0582 | 0.0601 |
| AUC | 0.5338 | 0.5290 | 0.5365 |
| Brier | 0.2492 | 0.2495 | 0.2494 |
| ECE (positive class) | 0.0127 | 0.0145 | 0.0200 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0042 | 0.0075 | 0.0074 |
| TP / FP / TN / FN | 2582 / 2391 / 1852 / 1591 | 2778 / 2586 / 2204 / 1871 | 2485 / 2251 / 2891 / 2508 |
| Gaussian readout: calls up | 0.7221 | 0.4352 | 0.4114 |
| Gaussian readout: MCC | -0.0038 | 0.0289 | 0.0063 |
| Gaussian readout: AUC | 0.4962 | 0.5142 | 0.5077 |
| Gaussian readout: Brier | 0.2502 | 0.2500 | 0.2500 |
| Gaussian readout: ECE | 0.0107 | 0.0136 | 0.0067 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 102.27 | 124.11 | 141.52 |
| RMSE ($), raw heads | 102.92 | 124.76 | 143.22 |
| RMSE ($), zero prediction | 102.23 | 124.13 | 141.53 |
| MAE ($), served | 67.06 | 82.28 | 95.11 |
| MAE ($), raw heads | 67.62 | 83.02 | 96.83 |
| MAE ($), zero prediction | 67.02 | 82.29 | 95.11 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0009 | 0.0002 | 0.0001 |
| skill vs zero, raw heads | -0.0136 | -0.0102 | -0.0241 |
| EV, served | -0.0005 | 0.0002 | -0.0000 |
| EV, raw heads | -0.0102 | -0.0109 | -0.0250 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0041 | 0.0182 | 0.0006 |
| corr, Spearman, raw heads | -0.0021 | 0.0248 | 0.0062 |
| mean predicted ($), served | 0.77 | -0.17 | -0.20 |
| mean predicted ($), raw heads | 4.18 | -3.90 | -5.41 |
| mean realised ($) | -2.19 | -3.30 | -4.34 |
| share predicted up, raw heads | 0.7249 | 0.4287 | 0.4033 |
| share realised up | 0.4918 | 0.4926 | 0.4983 |
| shrink beta (served = beta x raw, fit on cal) | 0.1853 | 0.0424 | 0.0363 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 50.36 | 61.69 | 71.83 |
| CRPSS vs constant variance | 0.0965 | 0.0938 | 0.0814 |
| NLL | 5.9151 | 6.1230 | 6.2893 |
| PIT KS | 0.0770 | 0.0758 | 0.0938 |
| var / err^2 Spearman | 0.2802 | 0.2844 | 0.2824 |
| coverage of the 90% interval | 0.8975 | 0.8923 | 0.8896 |
| width of the 90% interval ($) | 302.67 | 367.81 | 418.59 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0030 | [-0.0443, 0.0456] | NOISE |
| h1 | -0.0082 | [-0.0518, 0.0408] | NOISE |
| h2 | 0.0202 | [-0.0240, 0.0636] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.185 / h1 0.042 / h2 0.036) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5820 | 0.2012 | 0.6010 |
| abs(d h1) <= abs(d h2) | 0.7797 | 0.7242 | 0.5814 |
| full chain h0 <= h1 <= h2 | 0.4357 | 0.1500 | 0.3140 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6672 | 0.6793 | 0.7048 | 0.4119 |
| expected if the two signs were independent | 0.5396 | 0.4919 | 0.5112 | 0.2401 |

- P(up) unanimity (all three horizons call the same side): 0.7876

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0562 vs 0.0487 (+0.0074): beats, noise (boot z +0.57) | 0.0582 vs 0.0355 (+0.0227): beats, noise (boot z +1.28) | 0.0601 vs 0.0510 (+0.0090): beats, noise (boot z +1.05) |
| logreg_lags | direction/auc | 0.5338 vs 0.5319 (+0.0019): beats, noise (boot z +0.80) | 0.5290 vs 0.5258 (+0.0032): beats, noise (boot z +0.64) | 0.5365 vs 0.5346 (+0.0019): beats, noise (boot z +0.70) |
| logreg_lags | direction/brier | 0.2492 vs 0.2491 (-0.0001): does not beat, noise (DM z -0.36) | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.01) | 0.2494 vs 0.2492 (-0.0001): does not beat, noise (DM z -0.28) |
| logreg_lags | direction/ece_pos | 0.0127 vs 0.0054 (-0.0073): does not beat, noise (boot z -1.06) | 0.0145 vs 0.0077 (-0.0068): does not beat, noise (boot z -0.67) | 0.0200 vs 0.0084 (-0.0116): does not beat, noise (boot z -1.32) |
| logreg_lags | direction/acc | 0.5269 vs 0.5245 (+0.0024): beats, noise (DM z +0.34) | 0.5278 vs 0.5186 (+0.0092): beats, noise (DM z +0.95) | 0.5304 vs 0.5262 (+0.0042): beats, noise (DM z +0.99) |
| logreg_lags | direction/bal_acc | 0.5276 vs 0.5243 (+0.0033): beats, noise (boot z +0.51) | 0.5288 vs 0.5176 (+0.0112): beats, noise (boot z +1.28) | 0.5300 vs 0.5254 (+0.0046): beats, noise (boot z +1.07) |
| class_prior | direction/mcc | 0.0562 vs 0.0000 (+0.0562): beats (boot z +2.27) | 0.0582 vs 0.0000 (+0.0582): beats (boot z +2.18) | 0.0601 vs 0.0000 (+0.0601): beats (boot z +2.12) |
| class_prior | direction/auc | 0.5338 vs 0.5000 (+0.0338): beats (boot z +2.24) | 0.5290 vs 0.5000 (+0.0290): beats, noise (boot z +1.73) | 0.5365 vs 0.5000 (+0.0365): beats (boot z +2.03) |
| class_prior | direction/brier | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.40) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.89) | 0.2494 vs 0.2500 (+0.0007): beats, noise (DM z +1.40) |
| class_prior | direction/ece_pos | 0.0127 vs 0.0014 (-0.0113): does not beat, noise (boot z -1.49) | 0.0145 vs 0.0054 (-0.0091): does not beat, noise (boot z -1.13) | 0.0200 vs 0.0085 (-0.0115): does not beat, noise (boot z -1.05) |
| class_prior | direction/acc | 0.5269 vs 0.5042 (+0.0227): beats, noise (DM z +1.08) | 0.5278 vs 0.5075 (+0.0203): beats, noise (DM z +0.89) | 0.5304 vs 0.4926 (+0.0378): beats, noise (DM z +1.59) |
| class_prior | direction/bal_acc | 0.5276 vs 0.5000 (+0.0276): beats (boot z +2.27) | 0.5288 vs 0.5000 (+0.0288): beats (boot z +2.18) | 0.5300 vs 0.5000 (+0.0300): beats (boot z +2.12) |
| zero_delta | delta/rmse | 102.27 vs 102.23 (-0.04, -0.04%): does not beat, noise (DM z -0.69) | 124.11 vs 124.13 (+0.01, +0.01%): beats, noise (DM z +0.56) | 141.52 vs 141.53 (+0.00, +0.00%): beats, noise (DM z +0.14) |
| zero_delta | delta/mae | 67.06 vs 67.02 (-0.04, -0.06%): does not beat, noise (DM z -1.16) | 82.28 vs 82.29 (+0.01, +0.01%): beats, noise (DM z +0.74) | 95.11 vs 95.11 (+0.00, +0.00%): beats, noise (DM z +0.01) |
| mean_delta | delta/rmse | 102.27 vs 102.24 (-0.04, -0.03%): does not beat, noise (DM z -0.56) | 124.11 vs 124.15 (+0.03, +0.02%): beats, noise (DM z +0.88) | 141.52 vs 141.55 (+0.03, +0.02%): beats, noise (DM z +0.69) |
| mean_delta | delta/mae | 67.06 vs 67.03 (-0.04, -0.05%): does not beat, noise (DM z -1.04) | 82.28 vs 82.30 (+0.02, +0.02%): beats, noise (DM z +0.92) | 95.11 vs 95.12 (+0.01, +0.01%): beats, noise (DM z +0.19) |
| const_var | variance/crps | 50.36 vs 55.74 (+5.38, +9.65%): beats (DM z +23.24) | 61.69 vs 68.08 (+6.39, +9.38%): beats (DM z +19.28) | 71.83 vs 78.19 (+6.36, +8.14%): beats (DM z +17.57) |
| const_var | variance/nll | 5.9151 vs 6.1318 (+0.2167): beats (DM z +10.94) | 6.1230 vs 6.3275 (+0.2045): beats (DM z +9.47) | 6.2893 vs 6.4611 (+0.1718): beats (DM z +9.78) |
| const_var | variance/pit_ks | 0.0770 vs 0.1567 (+0.0797): beats (boot z +17.55) | 0.0758 vs 0.1561 (+0.0802): beats (boot z +17.29) | 0.0938 vs 0.1556 (+0.0618): beats (boot z +15.24) |
| const_var | variance/corr_var_err2_spearman | 0.2802 vs 0.0000 (+0.2802): beats (boot z +10.80) | 0.2844 vs 0.0000 (+0.2844): beats (boot z +10.12) | 0.2824 vs 0.0000 (+0.2824): beats (boot z +9.37) |

## Backtest (costs included)

- n_trades: 294
- total_return: 0.0458
- sharpe_net: 7.3625
- sharpe_gross: 7.3625
- sortino: 10.4758
- max_drawdown: 0.0204
- hit_rate: 0.5646
- hit_rate_gross: 0.5646
- profit_factor: 1.2121
- avg_hold_bars: 13.3231
- exposure: 0.2638
- turnover: 599.6380
- fees_paid: 0.0000
- traded_notional: 5996546.8930
- breakeven_cost_bps: 1.5284
- gross_edge_per_trade_bps: 1.5466
- costs_paid: 0.0000
- gross_pnl: 458.2567
- net_pnl: 458.2567

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 186.0200, indicator 635.7520 (clip 20).
Clipped steps over the run: main 17.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.2973 / 7.8515 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3545.0000 / 3884.0000 / 4043.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.6016 / 1.4577 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3573.0000 / 3838.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.3219 / 13.9158 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3586.0000 / 3862.0000 / 4043.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 21.3861 / 33.0629 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 4253.0000 / 4592.0000 / 4835.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.1890 / 23.5199 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3560.0000 / 3794.0000 / 3982.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 19.4271 / 38.7987 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3538.0000 / 3829.0000 / 4001.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 186.0200 / 635.7520 | 8.0000 / 2.0000 | 18.6% / 4.7% | 0.0000 | 3715.0000 / 4006.0000 / 4156.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 25.0486 / 25.0686 | 7.0000 / 1.0000 | 16.3% / 2.3% | 0.0000 | 3571.0000 / 3869.0000 / 4017.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.958 (corr skip/tower=0.332), h1=0.914 (corr skip/tower=0.114), h2=0.936 (corr skip/tower=0.321).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-21T14:26:00 .. 2026-05-31T21:56:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5064, long_above 0.5181, short_below 0.4802, median 0.5008. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.58% | +7.36 | +2.04% | 294 |
| buy and hold | -3.96% | -4.43 | +7.03% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.22% .. +3.66%) | -0.23% | -0.48 | | |

The random null enters at the strategy's rate (0.0269 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 97% of its seeds on net return, 92% on net Sharpe and 97% on gross return.
