# Evaluation report - dev split - run `20261201T174847Z-006d0d20-07ea6175-skipfix__f-3__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.3216 | 0.3067 | 0.3193 |
| accuracy | 0.4979 | 0.4974 | 0.5049 |
| balanced accuracy | 0.5063 | 0.5082 | 0.5160 |
| precision (up) | 0.5331 | 0.5415 | 0.5557 |
| recall / sensitivity (up) | 0.3275 | 0.3144 | 0.3343 |
| specificity (down) | 0.6850 | 0.7020 | 0.6977 |
| F1 (up) | 0.4058 | 0.3978 | 0.4175 |
| MCC | 0.0134 | 0.0178 | 0.0343 |
| AUC | 0.4947 | 0.4925 | 0.4954 |
| Brier | 0.2552 | 0.2560 | 0.2557 |
| ECE (positive class) | 0.0513 | 0.0578 | 0.0561 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 1321 / 1157 / 2516 / 2712 | 1442 / 1221 / 2877 / 3144 | 1671 / 1336 / 3084 / 3327 |
| Gaussian readout: calls up | 0.5457 | 0.6520 | 0.5428 |
| Gaussian readout: MCC | -0.0458 | -0.0552 | -0.0162 |
| Gaussian readout: AUC | 0.4683 | 0.4578 | 0.4873 |
| Gaussian readout: Brier | 0.2506 | 0.2503 | 0.2502 |
| Gaussian readout: ECE | 0.0293 | 0.0257 | 0.0310 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.81 | 160.45 | 185.89 |
| RMSE ($), raw heads | 133.58 | 162.16 | 188.57 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.63 | 86.19 | 100.16 |
| MAE ($), raw heads | 71.67 | 88.41 | 102.93 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0028 | -0.0016 | -0.0016 |
| skill vs zero, raw heads | -0.0146 | -0.0232 | -0.0307 |
| EV, served | -0.0034 | -0.0022 | -0.0018 |
| EV, raw heads | -0.0166 | -0.0277 | -0.0326 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0942 | -0.0985 | -0.0798 |
| corr, Spearman, raw heads | -0.0511 | -0.0626 | -0.0356 |
| mean predicted ($), served | 0.56 | 0.60 | 0.15 |
| mean predicted ($), raw heads | 2.24 | 5.27 | 1.62 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.6648 | 0.7507 | 0.6377 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.2525 | 0.1134 | 0.0905 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.08 | 67.16 | 79.31 |
| CRPSS vs constant variance | 0.1197 | 0.1199 | 0.1038 |
| NLL | 5.9988 | 6.1880 | 6.4303 |
| PIT KS | 0.1057 | 0.1092 | 0.1248 |
| var / err^2 Spearman | 0.5147 | 0.4813 | 0.4871 |
| coverage of the 90% interval | 0.8960 | 0.9031 | 0.9013 |
| width of the 90% interval ($) | 330.88 | 415.41 | 485.58 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0440 | [-0.0913, -0.0014] | INVERTED |
| h1 | -0.0452 | [-0.0982, 0.0034] | NOISE |
| h2 | -0.0640 | [-0.1216, -0.0105] | INVERTED |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.253 / h1 0.113 / h2 0.090) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8617 | 0.4249 | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.6078 | 0.4768 | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.4860 | 0.1291 | 0.3343 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6413 | 0.6439 | 0.6822 | 0.5229 |
| expected if the two signs were independent | 0.4905 | 0.4680 | 0.4814 | 0.3434 |

- P(up) unanimity (all three horizons call the same side): 0.8873

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0134 vs 0.0415 (-0.0281): does not beat, noise (boot z -0.93) | 0.0178 vs 0.0396 (-0.0217): does not beat, noise (boot z -0.61) | 0.0343 vs 0.0503 (-0.0159): does not beat, noise (boot z -0.41) |
| logreg_lags | direction/auc | 0.4947 vs 0.5137 (-0.0190): does not beat, noise (boot z -1.55) | 0.4925 vs 0.5180 (-0.0255): does not beat, noise (boot z -1.39) | 0.4954 vs 0.5112 (-0.0158): does not beat, noise (boot z -0.81) |
| logreg_lags | direction/brier | 0.2552 vs 0.2521 (-0.0031): does not beat, significantly worse (DM z -3.18) | 0.2560 vs 0.2524 (-0.0036): does not beat, significantly worse (DM z -2.71) | 0.2557 vs 0.2532 (-0.0025): does not beat, noise (DM z -1.69) |
| logreg_lags | direction/ece_pos | 0.0513 vs 0.0499 (-0.0014): does not beat, noise (boot z -0.21) | 0.0578 vs 0.0571 (-0.0007): does not beat, noise (boot z -0.10) | 0.0561 vs 0.0621 (+0.0060): beats, noise (boot z +1.01) |
| logreg_lags | direction/acc | 0.4979 vs 0.4922 (+0.0057): beats, noise (DM z +0.41) | 0.4974 vs 0.4870 (+0.0104): beats, noise (DM z +0.63) | 0.5049 vs 0.4868 (+0.0181): beats, noise (DM z +0.98) |
| logreg_lags | direction/bal_acc | 0.5063 vs 0.5116 (-0.0053): does not beat, noise (boot z -0.41) | 0.5082 vs 0.5107 (-0.0024): does not beat, noise (boot z -0.17) | 0.5160 vs 0.5131 (+0.0029): beats, noise (boot z +0.18) |
| class_prior | direction/mcc | 0.0134 vs 0.0000 (+0.0134): beats, noise (boot z +0.47) | 0.0178 vs 0.0000 (+0.0178): beats, noise (boot z +0.57) | 0.0343 vs 0.0000 (+0.0343): beats, noise (boot z +0.99) |
| class_prior | direction/auc | 0.4947 vs 0.5000 (-0.0053): does not beat, noise (boot z -0.29) | 0.4925 vs 0.5000 (-0.0075): does not beat, noise (boot z -0.37) | 0.4954 vs 0.5000 (-0.0046): does not beat, noise (boot z -0.20) |
| class_prior | direction/brier | 0.2552 vs 0.2513 (-0.0039): does not beat, significantly worse (DM z -2.65) | 0.2560 vs 0.2515 (-0.0045): does not beat, significantly worse (DM z -2.58) | 0.2557 vs 0.2518 (-0.0039): does not beat, noise (DM z -1.90) |
| class_prior | direction/ece_pos | 0.0513 vs 0.0427 (-0.0086): does not beat, noise (boot z -1.16) | 0.0578 vs 0.0482 (-0.0096): does not beat, noise (boot z -1.38) | 0.0561 vs 0.0523 (-0.0039): does not beat, noise (boot z -0.60) |
| class_prior | direction/acc | 0.4979 vs 0.4766 (+0.0213): beats, noise (DM z +1.42) | 0.4974 vs 0.4719 (+0.0254): beats, noise (DM z +1.49) | 0.5049 vs 0.4693 (+0.0356): beats, noise (DM z +1.83) |
| class_prior | direction/bal_acc | 0.5063 vs 0.5000 (+0.0063): beats, noise (boot z +0.47) | 0.5082 vs 0.5000 (+0.0082): beats, noise (boot z +0.57) | 0.5160 vs 0.5000 (+0.0160): beats, noise (boot z +0.99) |
| zero_delta | delta/rmse | 132.81 vs 132.62 (-0.19, -0.14%): does not beat, significantly worse (DM z -2.39) | 160.45 vs 160.32 (-0.13, -0.08%): does not beat, noise (DM z -1.58) | 185.89 vs 185.74 (-0.15, -0.08%): does not beat, noise (DM z -1.45) |
| zero_delta | delta/mae | 70.63 vs 70.44 (-0.19, -0.27%): does not beat, significantly worse (DM z -4.50) | 86.19 vs 86.07 (-0.11, -0.13%): does not beat, significantly worse (DM z -2.72) | 100.16 vs 100.08 (-0.09, -0.09%): does not beat, noise (DM z -1.66) |
| mean_delta | delta/rmse | 132.81 vs 132.88 (+0.08, +0.06%): beats, noise (DM z +0.91) | 160.45 vs 160.80 (+0.36, +0.22%): beats (DM z +2.91) | 185.89 vs 186.49 (+0.59, +0.32%): beats (DM z +3.42) |
| mean_delta | delta/mae | 70.63 vs 70.68 (+0.05, +0.07%): beats, noise (DM z +0.59) | 86.19 vs 86.42 (+0.24, +0.27%): beats, noise (DM z +1.69) | 100.16 vs 100.60 (+0.43, +0.43%): beats (DM z +2.20) |
| const_var | variance/crps | 55.08 vs 62.57 (+7.49, +11.97%): beats (DM z +28.14) | 67.16 vs 76.32 (+9.15, +11.99%): beats (DM z +23.26) | 79.31 vs 88.50 (+9.19, +10.38%): beats (DM z +19.31) |
| const_var | variance/nll | 5.9988 vs 6.3116 (+0.3127): beats (DM z +13.05) | 6.1880 vs 6.5037 (+0.3157): beats (DM z +11.09) | 6.4303 vs 6.6512 (+0.2209): beats (DM z +7.63) |
| const_var | variance/pit_ks | 0.1057 vs 0.1940 (+0.0883): beats (boot z +15.74) | 0.1092 vs 0.1981 (+0.0889): beats (boot z +14.93) | 0.1248 vs 0.2031 (+0.0783): beats (boot z +16.53) |
| const_var | variance/corr_var_err2_spearman | 0.5147 vs 0.0000 (+0.5147): beats (boot z +19.49) | 0.4813 vs 0.0000 (+0.4813): beats (boot z +17.42) | 0.4871 vs 0.0000 (+0.4871): beats (boot z +17.26) |

## Backtest (costs included)

- n_trades: 569
- total_return: -0.1014
- sharpe_net: -10.5718
- sharpe_gross: -10.5718
- sortino: -14.3665
- max_drawdown: 0.1440
- hit_rate: 0.5167
- hit_rate_gross: 0.5167
- profit_factor: 0.7877
- avg_hold_bars: 11.9244
- exposure: 0.4569
- turnover: 1095.5762
- fees_paid: 0.0000
- traded_notional: 10957324.0343
- breakeven_cost_bps: -1.8517
- gross_edge_per_trade_bps: -1.8515
- costs_paid: 0.0000
- gross_pnl: -1014.4988
- net_pnl: -1014.4988

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 72.4590, indicator 363.6667 (clip 20).
Clipped steps over the run: main 14.0000, indicator 30.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.6923 / 60.9177 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3754.0000 / 3966.0000 / 4150.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.9413 / 2.3770 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3704.0000 / 3953.0000 / 4090.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.7853 / 5.8318 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3730.0000 / 3961.0000 / 4105.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.5019 / 36.6274 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4493.0000 / 4780.0000 / 4958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.9234 / 23.0464 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3671.0000 / 3942.0000 / 4112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 47.8963 / 83.8316 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3718.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 29.3936 / 24.6471 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3847.0000 / 4129.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 40.3500 / 90.8999 | 2.0000 / 7.0000 | 4.7% / 16.3% | 0.0000 | 3651.0000 / 3964.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 57.4844 / 363.6667 | 5.0000 / 7.0000 | 11.6% / 16.3% | 0.0000 | 3725.0000 / 4010.0000 / 4119.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 72.4590 / 250.2417 | 4.0000 / 9.0000 | 9.3% / 20.9% | 0.0000 | 3715.0000 / 3986.0000 / 4147.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.976 (corr skip/tower=0.067), h1=0.881 (corr skip/tower=0.273), h2=0.911 (corr skip/tower=0.029).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3121, long_above 0.5263, short_below 0.4600, median 0.4954. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -10.14% | -10.57 | +14.40% | 569 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.49% .. +9.73%) | +0.25% | +0.23 | | |

The random null enters at the strategy's rate (0.0706 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 1% of its seeds on net return, 3% on net Sharpe and 1% on gross return.
