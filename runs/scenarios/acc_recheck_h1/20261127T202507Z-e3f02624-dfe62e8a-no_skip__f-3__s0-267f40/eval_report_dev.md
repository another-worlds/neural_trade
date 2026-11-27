# Evaluation report - dev split - run `20261127T202507Z-e3f02624-dfe62e8a-no_skip__f-3__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7013 | 7937 | 8590 |
| n_eff of the scored moves (n scored // bars ahead) | 701 | 529 | 429 |
| true up-rate | 0.4939 | 0.4989 | 0.4960 |
| calls up (predicted up-rate) | 0.2929 | 0.2118 | 0.4625 |
| accuracy | 0.5203 | 0.5163 | 0.5164 |
| balanced accuracy | 0.5178 | 0.5157 | 0.5161 |
| precision (up) | 0.5243 | 0.5360 | 0.5135 |
| recall / sensitivity (up) | 0.3109 | 0.2275 | 0.4788 |
| specificity (down) | 0.7247 | 0.8039 | 0.5535 |
| F1 (up) | 0.3904 | 0.3194 | 0.4955 |
| MCC | 0.0391 | 0.0384 | 0.0323 |
| AUC | 0.5180 | 0.5305 | 0.5230 |
| Brier | 0.2498 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0051 | 0.0133 | 0.0025 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0061 | 0.0011 | 0.0040 |
| TP / FP / TN / FN | 1077 / 977 / 2572 / 2387 | 901 / 780 / 3197 / 3059 | 2040 / 1933 / 2396 / 2221 |
| Gaussian readout: calls up | 0.4097 | 0.4633 | 0.5288 |
| Gaussian readout: MCC | 0.0417 | 0.0412 | 0.0252 |
| Gaussian readout: AUC | 0.5231 | 0.5286 | 0.5235 |
| Gaussian readout: Brier | 0.2498 | 0.2498 | 0.2500 |
| Gaussian readout: ECE | 0.0168 | 0.0151 | 0.0112 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 65.25 | 79.33 | 90.93 |
| RMSE ($), raw heads | 66.17 | 81.07 | 93.58 |
| RMSE ($), zero prediction | 65.27 | 79.36 | 90.94 |
| MAE ($), served | 44.35 | 54.16 | 62.57 |
| MAE ($), raw heads | 45.43 | 56.38 | 66.11 |
| MAE ($), zero prediction | 44.35 | 54.18 | 62.58 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0007 | 0.0008 | 0.0003 |
| skill vs zero, raw heads | -0.0278 | -0.0434 | -0.0588 |
| EV, served | 0.0007 | 0.0008 | 0.0003 |
| EV, raw heads | -0.0279 | -0.0429 | -0.0591 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0266 | 0.0312 | 0.0348 |
| corr, Spearman, raw heads | 0.0309 | 0.0352 | 0.0408 |
| mean predicted ($), served | 0.12 | -0.07 | 0.03 |
| mean predicted ($), raw heads | 1.10 | -0.87 | 2.38 |
| mean realised ($) | 0.81 | 1.22 | 1.63 |
| share predicted up, raw heads | 0.4300 | 0.4660 | 0.5482 |
| share realised up | 0.4876 | 0.4843 | 0.4882 |
| shrink beta (served = beta x raw, fit on cal) | 0.1100 | 0.0832 | 0.0140 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 36.23 | 44.15 | 50.24 |
| CRPSS vs constant variance | 0.1461 | 0.1461 | 0.1544 |
| NLL | 5.6638 | 5.8617 | 5.9769 |
| PIT KS | 0.1392 | 0.1422 | 0.1323 |
| var / err^2 Spearman | 0.2219 | 0.2471 | 0.2505 |
| coverage of the 90% interval | 0.8867 | 0.8869 | 0.8833 |
| width of the 90% interval ($) | 200.18 | 249.95 | 290.00 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0027 | [-0.0415, 0.0360] | NOISE |
| h1 | 0.0322 | [-0.0115, 0.0768] | NOISE |
| h2 | 0.0327 | [-0.0067, 0.0722] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.110 / h1 0.083 / h2 0.014) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8370 | 0.7292 | 0.6042 |
| abs(d h1) <= abs(d h2) | 0.7406 | 0.0500 | 0.5874 |
| full chain h0 <= h1 <= h2 | 0.6050 | 0.0088 | 0.3289 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7597 | 0.7235 | 0.8893 | 0.6097 |
| expected if the two signs were independent | 0.5326 | 0.5207 | 0.4967 | 0.3141 |

- P(up) unanimity (all three horizons call the same side): 0.7122

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0391 vs 0.0427 (-0.0036): does not beat, noise (boot z -0.13) | 0.0384 vs 0.0643 (-0.0259): does not beat, noise (boot z -0.82) | 0.0323 vs 0.0604 (-0.0281): does not beat, noise (boot z -0.87) |
| logreg_lags | direction/auc | 0.5180 vs 0.5309 (-0.0129): does not beat, noise (boot z -0.70) | 0.5305 vs 0.5389 (-0.0084): does not beat, noise (boot z -0.47) | 0.5230 vs 0.5381 (-0.0151): does not beat, noise (boot z -0.83) |
| logreg_lags | direction/brier | 0.2498 vs 0.2494 (-0.0004): does not beat, noise (DM z -0.84) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.18) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.13) |
| logreg_lags | direction/ece_pos | 0.0051 vs 0.0078 (+0.0027): beats, noise (boot z +0.37) | 0.0133 vs 0.0174 (+0.0041): beats, noise (boot z +0.74) | 0.0025 vs 0.0148 (+0.0124): beats, noise (boot z +1.09) |
| logreg_lags | direction/acc | 0.5203 vs 0.5180 (+0.0023): beats, noise (DM z +0.18) | 0.5163 vs 0.5156 (+0.0008): beats, noise (DM z +0.06) | 0.5164 vs 0.5186 (-0.0022): does not beat, noise (DM z -0.10) |
| logreg_lags | direction/bal_acc | 0.5178 vs 0.5133 (+0.0045): beats, noise (boot z +0.39) | 0.5157 vs 0.5146 (+0.0011): beats, noise (boot z +0.09) | 0.5161 vs 0.5152 (+0.0009): beats, noise (boot z +0.06) |
| class_prior | direction/mcc | 0.0391 vs 0.0000 (+0.0391): beats, noise (boot z +1.46) | 0.0384 vs 0.0000 (+0.0384): beats, noise (boot z +1.26) | 0.0323 vs 0.0000 (+0.0323): beats, noise (boot z +1.08) |
| class_prior | direction/auc | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.05) | 0.5305 vs 0.5000 (+0.0305): beats, noise (boot z +1.64) | 0.5230 vs 0.5000 (+0.0230): beats, noise (boot z +1.17) |
| class_prior | direction/brier | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.45) | 0.2495 vs 0.2502 (+0.0007): beats, noise (DM z +1.18) | 0.2495 vs 0.2502 (+0.0006): beats, noise (DM z +0.68) |
| class_prior | direction/ece_pos | 0.0051 vs 0.0092 (+0.0041): beats, noise (boot z +0.42) | 0.0133 vs 0.0150 (+0.0017): beats, noise (boot z +0.28) | 0.0025 vs 0.0129 (+0.0104): beats, noise (boot z +0.77) |
| class_prior | direction/acc | 0.5203 vs 0.5061 (+0.0143): beats, noise (DM z +0.95) | 0.5163 vs 0.5011 (+0.0152): beats, noise (DM z +1.11) | 0.5164 vs 0.5040 (+0.0125): beats, noise (DM z +0.54) |
| class_prior | direction/bal_acc | 0.5178 vs 0.5000 (+0.0178): beats, noise (boot z +1.46) | 0.5157 vs 0.5000 (+0.0157): beats, noise (boot z +1.27) | 0.5161 vs 0.5000 (+0.0161): beats, noise (boot z +1.07) |
| zero_delta | delta/rmse | 65.25 vs 65.27 (+0.02, +0.04%): beats, noise (DM z +0.75) | 79.33 vs 79.36 (+0.03, +0.04%): beats, noise (DM z +0.77) | 90.93 vs 90.94 (+0.01, +0.01%): beats, noise (DM z +1.23) |
| zero_delta | delta/mae | 44.35 vs 44.35 (+0.00, +0.01%): beats, noise (DM z +0.18) | 54.16 vs 54.18 (+0.01, +0.02%): beats, noise (DM z +0.35) | 62.57 vs 62.58 (+0.01, +0.01%): beats, noise (DM z +0.91) |
| mean_delta | delta/rmse | 65.25 vs 65.39 (+0.14, +0.21%): beats, noise (DM z +1.76) | 79.33 vs 79.57 (+0.24, +0.30%): beats, noise (DM z +1.82) | 90.93 vs 91.26 (+0.33, +0.36%): beats, noise (DM z +1.69) |
| mean_delta | delta/mae | 44.35 vs 44.41 (+0.06, +0.14%): beats, noise (DM z +0.91) | 54.16 vs 54.25 (+0.08, +0.16%): beats, noise (DM z +0.73) | 62.57 vs 62.73 (+0.15, +0.25%): beats, noise (DM z +0.91) |
| const_var | variance/crps | 36.23 vs 42.43 (+6.20, +14.61%): beats (DM z +31.44) | 44.15 vs 51.70 (+7.55, +14.61%): beats (DM z +28.23) | 50.24 vs 59.42 (+9.17, +15.44%): beats (DM z +23.87) |
| const_var | variance/nll | 5.6638 vs 5.9299 (+0.2661): beats (DM z +25.36) | 5.8617 vs 6.1252 (+0.2635): beats (DM z +24.23) | 5.9769 vs 6.2634 (+0.2864): beats (DM z +20.87) |
| const_var | variance/pit_ks | 0.1392 vs 0.2107 (+0.0715): beats (boot z +10.73) | 0.1422 vs 0.2125 (+0.0703): beats (boot z +10.71) | 0.1323 vs 0.2136 (+0.0813): beats (boot z +8.92) |
| const_var | variance/corr_var_err2_spearman | 0.2219 vs 0.0000 (+0.2219): beats (boot z +8.34) | 0.2471 vs 0.0000 (+0.2471): beats (boot z +8.77) | 0.2505 vs 0.0000 (+0.2505): beats (boot z +8.53) |

## Backtest (costs included)

- n_trades: 501
- total_return: 0.0406
- sharpe_net: 9.7738
- sharpe_gross: 9.7738
- sortino: 13.8665
- max_drawdown: 0.0230
- hit_rate: 0.5569
- hit_rate_gross: 0.5569
- profit_factor: 1.2639
- avg_hold_bars: 10.8703
- exposure: 0.3668
- turnover: 1031.8664
- fees_paid: 0.0000
- traded_notional: 10318498.5069
- breakeven_cost_bps: 0.7869
- gross_edge_per_trade_bps: 0.7991
- costs_paid: 0.0000
- gross_pnl: 405.9946
- net_pnl: 405.9946

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 227.1480, indicator 1001.2023 (clip 20).
Clipped steps over the run: main 33.0000, indicator 51.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 33.9284 / 72.9339 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3443.0000 / 3694.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.8310 / 3.7358 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3504.0000 / 3774.0000 / 3906.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.1405 / 5.5188 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3479.0000 / 3729.0000 / 3899.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.4902 / 29.3359 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4141.0000 / 4442.0000 / 4658.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.0383 / 33.1620 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3445.0000 / 3779.0000 / 3950.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 33.5370 / 23.9938 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3468.0000 / 3743.0000 / 3917.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 27.6999 / 66.3122 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3601.0000 / 3877.0000 / 4055.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 25.0034 / 46.1373 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 3484.0000 / 3757.0000 / 3929.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 227.1480 / 1001.2023 | 6.0000 / 10.0000 | 14.0% / 23.3% | 0.0000 | 3462.0000 / 3727.0000 / 3867.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 40.5391 / 50.8743 | 8.0000 / 14.0000 | 18.6% / 32.6% | 0.0000 | 3444.0000 / 3702.0000 / 3881.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 113.5225 / 265.3985 | 14.0000 / 14.0000 | 32.6% / 32.6% | 0.0000 | 3464.0000 / 3760.0000 / 3952.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-01T19:03:00 .. 2026-08-12T02:33:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4658, long_above 0.5176, short_below 0.4706, median 0.4898. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.06% | +9.77 | +2.30% | 501 |
| buy and hold | +2.01% | +3.06 | +3.30% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.38% .. +3.64%) | -0.10% | -0.25 | | |

The random null enters at the strategy's rate (0.0533 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 96% of its seeds on net return, 95% on net Sharpe and 96% on gross return.
