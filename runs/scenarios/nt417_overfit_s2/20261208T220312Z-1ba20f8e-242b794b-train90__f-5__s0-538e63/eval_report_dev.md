# Evaluation report - dev split - run `20261208T220312Z-1ba20f8e-242b794b-train90__f-5__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.4532 | 0.3778 | 0.3717 |
| accuracy | 0.5161 | 0.5135 | 0.5104 |
| balanced accuracy | 0.5169 | 0.5154 | 0.5125 |
| precision (up) | 0.5268 | 0.5283 | 0.5246 |
| recall / sensitivity (up) | 0.4698 | 0.3930 | 0.3840 |
| specificity (down) | 0.5640 | 0.6379 | 0.6409 |
| F1 (up) | 0.4966 | 0.4507 | 0.4434 |
| MCC | 0.0339 | 0.0318 | 0.0258 |
| AUC | 0.5270 | 0.5294 | 0.5212 |
| AUC unmasked (every bar that moved, no deadband) | 0.5241 | 0.5234 | 0.5239 |
| Brier | 0.2496 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0094 | 0.0112 | 0.0108 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 2283 / 2051 / 2653 / 2577 | 2108 / 1882 / 3315 / 3256 | 2166 / 1963 / 3504 / 3475 |
| Gaussian readout: calls up | 0.1608 | 0.1393 | 0.1441 |
| Gaussian readout: MCC | 0.0264 | 0.0273 | 0.0441 |
| Gaussian readout: AUC | 0.4933 | 0.4935 | 0.5035 |
| Gaussian readout: Brier | 0.2504 | 0.2502 | 0.2500 |
| Gaussian readout: ECE | 0.0184 | 0.0142 | 0.0121 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.94 | 123.97 | 143.03 |
| RMSE ($), raw heads | 102.22 | 124.43 | 144.09 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.25 | 85.04 | 98.45 |
| MAE ($), raw heads | 69.72 | 85.68 | 99.46 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0007 | 0.0006 | 0.0000 |
| skill vs zero, raw heads | -0.0048 | -0.0069 | -0.0148 |
| EV, served | 0.0015 | 0.0011 | 0.0004 |
| EV, raw heads | 0.0009 | 0.0010 | -0.0052 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0441 | 0.0466 | 0.0222 |
| corr, Spearman, raw heads | 0.0207 | 0.0195 | 0.0260 |
| mean predicted ($), served | -1.95 | -1.62 | -1.32 |
| mean predicted ($), raw heads | -6.76 | -9.61 | -12.18 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.1352 | 0.1246 | 0.1349 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.2879 | 0.1687 | 0.1086 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.20 | 64.36 | 74.63 |
| CRPSS vs constant variance | 0.1253 | 0.1180 | 0.1132 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1491 | 0.1461 | 0.1423 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1444 | 0.1411 | 0.1365 |
| NLL | 5.9848 | 6.1915 | 6.3365 |
| PIT KS | 0.1000 | 0.1030 | 0.1024 |
| var / err^2 Spearman | 0.2759 | 0.2519 | 0.2375 |
| coverage of the 90% interval | 0.9054 | 0.9046 | 0.9045 |
| width of the 90% interval ($) | 320.97 | 396.34 | 459.92 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0401 | [-0.0011, 0.0830] | NOISE |
| h1 | 0.0520 | [0.0098, 0.0953] | WORKS |
| h2 | 0.0528 | [0.0107, 0.0968] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.288 / h1 0.169 / h2 0.109) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7433 | 0.2732 | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.7484 | 0.3386 | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.5350 | 0.0690 | 0.3134 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6222 | 0.7045 | 0.7339 | 0.5771 |
| expected if the two signs were independent | 0.5417 | 0.5999 | 0.6022 | 0.4753 |

- P(up) unanimity (all three horizons call the same side): 0.8684

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0339 vs 0.0337 (+0.0002): beats, noise (boot z +0.05) | 0.0318 vs 0.0401 (-0.0083): does not beat, noise (boot z -1.04) | 0.0258 vs 0.0287 (-0.0029): does not beat, noise (boot z -0.34) |
| logreg_lags | direction/auc | 0.5270 vs 0.5279 (-0.0009): does not beat, noise (boot z -1.15) | 0.5294 vs 0.5297 (-0.0002): does not beat, noise (boot z -0.29) | 0.5212 vs 0.5274 (-0.0062): does not beat, significantly worse (boot z -2.15) |
| logreg_lags | direction/brier | 0.2496 vs 0.2496 (+0.0000): beats, noise (DM z +0.00) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.26) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.66) |
| logreg_lags | direction/ece_pos | 0.0094 vs 0.0113 (+0.0019): beats, noise (boot z +0.85) | 0.0112 vs 0.0108 (-0.0004): does not beat, noise (boot z -0.15) | 0.0108 vs 0.0117 (+0.0008): beats, noise (boot z +0.26) |
| logreg_lags | direction/acc | 0.5161 vs 0.5161 (+0.0000): does not beat, noise (DM z +0.00) | 0.5135 vs 0.5193 (-0.0058): does not beat, noise (DM z -1.23) | 0.5104 vs 0.5131 (-0.0026): does not beat, noise (DM z -0.57) |
| logreg_lags | direction/bal_acc | 0.5169 vs 0.5168 (+0.0001): beats, noise (boot z +0.04) | 0.5154 vs 0.5200 (-0.0045): does not beat, noise (boot z -1.17) | 0.5125 vs 0.5142 (-0.0017): does not beat, noise (boot z -0.43) |
| contrarian | direction/mcc | 0.0339 vs 0.0320 (+0.0019): beats, noise (boot z +0.09) | 0.0318 vs 0.0463 (-0.0144): does not beat, noise (boot z -0.73) | 0.0258 vs 0.0365 (-0.0107): does not beat, noise (boot z -0.49) |
| contrarian | direction/auc | 0.5270 vs 0.5218 (+0.0052): beats, noise (boot z +0.47) | 0.5294 vs 0.5273 (+0.0021): beats, noise (boot z +0.22) | 0.5212 vs 0.5216 (-0.0004): does not beat, noise (boot z -0.04) |
| contrarian | direction/brier | 0.2496 vs 0.2497 (+0.0002): beats, noise (DM z +0.58) | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.87) | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +1.04) |
| contrarian | direction/ece_pos | 0.0094 vs 0.0083 (-0.0011): does not beat, noise (boot z -0.19) | 0.0112 vs 0.0124 (+0.0012): beats, noise (boot z +0.17) | 0.0108 vs 0.0081 (-0.0028): does not beat, noise (boot z -0.43) |
| contrarian | direction/acc | 0.5161 vs 0.5160 (+0.0001): beats, noise (DM z +0.01) | 0.5135 vs 0.5231 (-0.0096): does not beat, noise (DM z -0.88) | 0.5104 vs 0.5184 (-0.0079): does not beat, noise (DM z -0.65) |
| contrarian | direction/bal_acc | 0.5169 vs 0.5160 (+0.0009): beats, noise (boot z +0.08) | 0.5154 vs 0.5231 (-0.0077): does not beat, noise (boot z -0.79) | 0.5125 vs 0.5183 (-0.0058): does not beat, noise (boot z -0.55) |
| class_prior | direction/mcc | 0.0339 vs 0.0000 (+0.0339): beats, noise (boot z +1.38) | 0.0318 vs 0.0000 (+0.0318): beats, noise (boot z +1.23) | 0.0258 vs 0.0000 (+0.0258): beats, noise (boot z +0.92) |
| class_prior | direction/auc | 0.5270 vs 0.5000 (+0.0270): beats, noise (boot z +1.87) | 0.5294 vs 0.5000 (+0.0294): beats, noise (boot z +1.93) | 0.5212 vs 0.5000 (+0.0212): beats, noise (boot z +1.31) |
| class_prior | direction/brier | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +1.02) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.19) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.18) |
| class_prior | direction/ece_pos | 0.0094 vs 0.0080 (-0.0014): does not beat, noise (boot z -0.22) | 0.0112 vs 0.0078 (-0.0034): does not beat, noise (boot z -0.56) | 0.0108 vs 0.0073 (-0.0036): does not beat, noise (boot z -0.57) |
| class_prior | direction/acc | 0.5161 vs 0.5082 (+0.0079): beats, noise (DM z +0.42) | 0.5135 vs 0.5079 (+0.0056): beats, noise (DM z +0.24) | 0.5104 vs 0.5078 (+0.0026): beats, noise (DM z +0.10) |
| class_prior | direction/bal_acc | 0.5169 vs 0.5000 (+0.0169): beats, noise (boot z +1.39) | 0.5154 vs 0.5000 (+0.0154): beats, noise (boot z +1.23) | 0.5125 vs 0.5000 (+0.0125): beats, noise (boot z +0.93) |
| zero_delta | delta/rmse | 101.94 vs 101.98 (+0.04, +0.04%): beats, noise (DM z +0.48) | 123.97 vs 124.00 (+0.04, +0.03%): beats, noise (DM z +0.53) | 143.03 vs 143.03 (+0.00, +0.00%): beats, noise (DM z +0.01) |
| zero_delta | delta/mae | 69.25 vs 69.23 (-0.02, -0.03%): does not beat, noise (DM z -0.35) | 85.04 vs 85.06 (+0.03, +0.03%): beats, noise (DM z +0.49) | 98.45 vs 98.48 (+0.03, +0.03%): beats, noise (DM z +0.59) |
| mean_delta | delta/rmse | 101.94 vs 101.98 (+0.04, +0.04%): beats, noise (DM z +0.59) | 123.97 vs 124.02 (+0.05, +0.04%): beats, noise (DM z +0.79) | 143.03 vs 143.05 (+0.02, +0.01%): beats, noise (DM z +0.30) |
| mean_delta | delta/mae | 69.25 vs 69.23 (-0.01, -0.02%): does not beat, noise (DM z -0.27) | 85.04 vs 85.07 (+0.04, +0.04%): beats, noise (DM z +0.82) | 98.45 vs 98.50 (+0.04, +0.05%): beats, noise (DM z +1.18) |
| const_var | variance/crps | 52.20 vs 59.68 (+7.48, +12.53%): beats (DM z +26.67) | 64.36 vs 72.98 (+8.61, +11.80%): beats (DM z +22.29) | 74.63 vs 84.15 (+9.53, +11.32%): beats (DM z +18.64) |
| const_var | variance/nll | 5.9848 vs 6.2296 (+0.2448): beats (DM z +10.48) | 6.1915 vs 6.4275 (+0.2360): beats (DM z +11.09) | 6.3365 vs 6.5671 (+0.2306): beats (DM z +11.17) |
| const_var | variance/pit_ks | 0.1000 vs 0.1709 (+0.0709): beats (boot z +10.06) | 0.1030 vs 0.1720 (+0.0690): beats (boot z +12.01) | 0.1024 vs 0.1697 (+0.0673): beats (boot z +11.55) |
| const_var | variance/corr_var_err2_spearman | 0.2759 vs 0.0000 (+0.2759): beats (boot z +11.15) | 0.2519 vs 0.0000 (+0.2519): beats (boot z +8.95) | 0.2375 vs 0.0000 (+0.2375): beats (boot z +7.83) |
| rv_gauss | variance/crps | 52.20 vs 51.07 (-1.14, -2.23%): does not beat, significantly worse (DM z -7.79) | 64.36 vs 62.68 (-1.68, -2.68%): does not beat, significantly worse (DM z -7.41) | 74.63 vs 72.66 (-1.96, -2.70%): does not beat, significantly worse (DM z -6.61) |
| rv_gauss | variance/nll | 5.9848 vs 6.0338 (+0.0490): beats, noise (DM z +1.52) | 6.1915 vs 6.2339 (+0.0424): beats, noise (DM z +1.10) | 6.3365 vs 6.3744 (+0.0379): beats, noise (DM z +0.92) |
| rv_gauss | variance/pit_ks | 0.1000 vs 0.0252 (-0.0748): does not beat, significantly worse (boot z -15.96) | 0.1030 vs 0.0221 (-0.0808): does not beat, significantly worse (boot z -13.05) | 0.1024 vs 0.0214 (-0.0810): does not beat, significantly worse (boot z -10.38) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2759 vs 0.2695 (+0.0064): beats, noise (boot z +0.83) | 0.2519 vs 0.2433 (+0.0086): beats, noise (boot z +1.03) | 0.2375 vs 0.2302 (+0.0074): beats, noise (boot z +0.80) |
| har | variance/crps | 52.20 vs 50.79 (-1.42, -2.79%): does not beat, significantly worse (DM z -10.95) | 64.36 vs 62.32 (-2.05, -3.28%): does not beat, significantly worse (DM z -10.51) | 74.63 vs 72.18 (-2.45, -3.39%): does not beat, significantly worse (DM z -9.23) |
| har | variance/nll | 5.9848 vs 5.9838 (-0.0010): does not beat, noise (DM z -0.04) | 6.1915 vs 6.1718 (-0.0197): does not beat, noise (DM z -0.66) | 6.3365 vs 6.3089 (-0.0276): does not beat, noise (DM z -0.87) |
| har | variance/pit_ks | 0.1000 vs 0.0316 (-0.0684): does not beat, significantly worse (boot z -17.32) | 0.1030 vs 0.0295 (-0.0734): does not beat, significantly worse (boot z -16.43) | 0.1024 vs 0.0289 (-0.0735): does not beat, significantly worse (boot z -14.21) |
| har | variance/corr_var_err2_spearman | 0.2759 vs 0.2932 (-0.0173): does not beat, significantly worse (boot z -2.54) | 0.2519 vs 0.2687 (-0.0168): does not beat, significantly worse (boot z -2.09) | 0.2375 vs 0.2569 (-0.0194): does not beat, significantly worse (boot z -2.33) |

## Backtest (costs included)

- n_trades: 236
- total_return: 0.0329
- sharpe_net: 4.5653
- sharpe_gross: 4.5653
- sortino: 6.4084
- max_drawdown: 0.0261
- hit_rate: 0.5636
- hit_rate_gross: 0.5636
- profit_factor: 1.1414
- avg_hold_bars: 12.8983
- exposure: 0.2050
- turnover: 474.3936
- fees_paid: 0.0000
- traded_notional: 4744231.5495
- breakeven_cost_bps: 1.3885
- gross_edge_per_trade_bps: 1.4132
- costs_paid: 0.0000
- gross_pnl: 329.3589
- net_pnl: 329.3589

## Training health

7 epoch(s). Pre-clip gradient norm maximum over the run: main 279.7493, indicator 1889.7783 (clip 20).
Clipped steps over the run: main 16.0000, indicator 44.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.0393 / 11.5626 | 1.0000 / 0.0000 | 0.8% / 0.0% | 0.0000 | 9595.0000 / 10194.0000 / 10644.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1281 / 5.2237 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 10418.0000 / 11031.0000 / 11528.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 14.2054 / 38.8014 | 0.0000 / 1.0000 | 0.0% / 0.8% | 0.0000 | 9970.0000 / 10702.0000 / 11196.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 37.8777 / 184.9713 | 1.0000 / 2.0000 | 0.8% / 1.6% | 0.0000 | 9584.0000 / 10302.0000 / 10650.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 168.7588 / 848.2596 | 6.0000 / 13.0000 | 4.7% / 10.2% | 0.0000 | 10379.0000 / 10946.0000 / 11499.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 49.3523 / 129.2385 | 3.0000 / 15.0000 | 2.4% / 11.8% | 0.0000 | 10344.0000 / 11006.0000 / 11474.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 279.7493 / 1889.7783 | 5.0000 / 13.0000 | 3.9% / 10.2% | 0.0000 | 9506.0000 / 10171.0000 / 10543.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.998 (corr skip/tower=-0.008), h1=0.988 (corr skip/tower=0.120), h2=0.978 (corr skip/tower=0.124).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5843, long_above 0.5233, short_below 0.4804, median 0.4985. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.29% | +4.57 | +2.61% | 236 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.99% .. +4.03%) | -0.16% | -0.31 | | |

The random null enters at the strategy's rate (0.0200 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 87% of its seeds on net return, 78% on net Sharpe and 87% on gross return.
