# Evaluation report - dev split - run `20261208T213736Z-1ba20f8e-495ce553-train90__f-6__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.3386 | 0.3644 | 0.2841 |
| accuracy | 0.5256 | 0.5296 | 0.5372 |
| balanced accuracy | 0.5232 | 0.5287 | 0.5345 |
| precision (up) | 0.5267 | 0.5360 | 0.5547 |
| recall / sensitivity (up) | 0.3621 | 0.3933 | 0.3190 |
| specificity (down) | 0.6843 | 0.6641 | 0.7500 |
| F1 (up) | 0.4292 | 0.4537 | 0.4051 |
| MCC | 0.0490 | 0.0596 | 0.0766 |
| AUC | 0.5274 | 0.5278 | 0.5319 |
| AUC unmasked (every bar that moved, no deadband) | 0.5222 | 0.5234 | 0.5277 |
| Brier | 0.2492 | 0.2491 | 0.2493 |
| ECE (positive class) | 0.0082 | 0.0116 | 0.0225 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1578 / 1418 / 3073 / 2780 | 1929 / 1670 / 3302 / 2976 | 1664 / 1336 / 4009 / 3552 |
| Gaussian readout: calls up | 0.4595 | 0.6039 | 0.6239 |
| Gaussian readout: MCC | 0.0302 | 0.0276 | 0.0323 |
| Gaussian readout: AUC | 0.5206 | 0.5258 | 0.5271 |
| Gaussian readout: Brier | 0.2499 | 0.2496 | 0.2494 |
| Gaussian readout: ECE | 0.0085 | 0.0104 | 0.0126 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.58 | 125.38 | 142.25 |
| RMSE ($), raw heads | 104.78 | 125.78 | 143.36 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.77 | 88.37 | 101.51 |
| MAE ($), raw heads | 72.93 | 88.63 | 102.28 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0006 | 0.0019 | 0.0022 |
| skill vs zero, raw heads | -0.0031 | -0.0046 | -0.0136 |
| EV, served | 0.0007 | 0.0026 | 0.0032 |
| EV, raw heads | -0.0031 | -0.0013 | -0.0076 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0269 | 0.0551 | 0.0592 |
| corr, Spearman, raw heads | 0.0356 | 0.0488 | 0.0475 |
| mean predicted ($), served | 0.06 | 1.26 | 1.84 |
| mean predicted ($), raw heads | 0.17 | 4.42 | 7.08 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.4810 | 0.6299 | 0.6392 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.3809 | 0.2841 | 0.2599 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.49 | 64.94 | 74.51 |
| CRPSS vs constant variance | 0.1386 | 0.1360 | 0.1329 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1416 | 0.1408 | 0.1390 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1374 | 0.1354 | 0.1325 |
| NLL | 5.9741 | 6.1748 | 6.3039 |
| PIT KS | 0.0458 | 0.0532 | 0.0652 |
| var / err^2 Spearman | 0.2850 | 0.2663 | 0.2583 |
| coverage of the 90% interval | 0.8983 | 0.9007 | 0.9054 |
| width of the 90% interval ($) | 325.94 | 400.44 | 463.07 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0181 | [-0.0257, 0.0636] | NOISE |
| h1 | 0.0118 | [-0.0339, 0.0602] | NOISE |
| h2 | -0.0080 | [-0.0572, 0.0385] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.381 / h1 0.284 / h2 0.260) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8156 | 0.6960 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.7227 | 0.6845 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.5724 | 0.4516 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6467 | 0.5674 | 0.5378 | 0.4266 |
| expected if the two signs were independent | 0.5075 | 0.4567 | 0.4331 | 0.3109 |

- P(up) unanimity (all three horizons call the same side): 0.8822

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0490 vs 0.0229 (+0.0261): beats (boot z +2.46) | 0.0596 vs 0.0548 (+0.0048): beats, noise (boot z +0.42) | 0.0766 vs 0.0605 (+0.0160): beats, noise (boot z +1.21) |
| logreg_lags | direction/auc | 0.5274 vs 0.5187 (+0.0086): beats, noise (boot z +1.86) | 0.5278 vs 0.5243 (+0.0035): beats, noise (boot z +0.64) | 0.5319 vs 0.5226 (+0.0093): beats, noise (boot z +1.19) |
| logreg_lags | direction/brier | 0.2492 vs 0.2494 (+0.0002): beats, noise (DM z +1.04) | 0.2491 vs 0.2493 (+0.0002): beats, noise (DM z +0.93) | 0.2493 vs 0.2495 (+0.0002): beats, noise (DM z +1.21) |
| logreg_lags | direction/ece_pos | 0.0082 vs 0.0035 (-0.0048): does not beat, noise (boot z -0.85) | 0.0116 vs 0.0126 (+0.0010): beats, noise (boot z +0.21) | 0.0225 vs 0.0151 (-0.0074): does not beat, noise (boot z -1.24) |
| logreg_lags | direction/acc | 0.5256 vs 0.5132 (+0.0124): beats (DM z +2.57) | 0.5296 vs 0.5272 (+0.0024): beats, noise (DM z +0.44) | 0.5372 vs 0.5303 (+0.0068): beats, noise (DM z +1.07) |
| logreg_lags | direction/bal_acc | 0.5232 vs 0.5109 (+0.0123): beats (boot z +2.46) | 0.5287 vs 0.5262 (+0.0025): beats, noise (boot z +0.45) | 0.5345 vs 0.5281 (+0.0065): beats, noise (boot z +1.08) |
| contrarian | direction/mcc | 0.0490 vs 0.0387 (+0.0103): beats, noise (boot z +0.43) | 0.0596 vs 0.0536 (+0.0061): beats, noise (boot z +0.25) | 0.0766 vs 0.0332 (+0.0433): beats, noise (boot z +1.59) |
| contrarian | direction/auc | 0.5274 vs 0.5289 (-0.0015): does not beat, noise (boot z -0.11) | 0.5278 vs 0.5290 (-0.0012): does not beat, noise (boot z -0.09) | 0.5319 vs 0.5191 (+0.0129): beats, noise (boot z +0.91) |
| contrarian | direction/brier | 0.2492 vs 0.2493 (+0.0001): beats, noise (DM z +0.26) | 0.2491 vs 0.2492 (+0.0001): beats, noise (DM z +0.20) | 0.2493 vs 0.2496 (+0.0003): beats, noise (DM z +0.77) |
| contrarian | direction/ece_pos | 0.0082 vs 0.0121 (+0.0039): beats, noise (boot z +0.49) | 0.0116 vs 0.0161 (+0.0044): beats, noise (boot z +0.52) | 0.0225 vs 0.0065 (-0.0160): does not beat, noise (boot z -1.54) |
| contrarian | direction/acc | 0.5256 vs 0.5206 (+0.0050): beats, noise (DM z +0.45) | 0.5296 vs 0.5270 (+0.0026): beats, noise (DM z +0.22) | 0.5372 vs 0.5173 (+0.0199): beats, noise (DM z +1.45) |
| contrarian | direction/bal_acc | 0.5232 vs 0.5186 (+0.0045): beats, noise (boot z +0.40) | 0.5287 vs 0.5265 (+0.0022): beats, noise (boot z +0.19) | 0.5345 vs 0.5165 (+0.0181): beats, noise (boot z +1.42) |
| class_prior | direction/mcc | 0.0490 vs 0.0000 (+0.0490): beats, noise (boot z +1.96) | 0.0596 vs 0.0000 (+0.0596): beats (boot z +2.11) | 0.0766 vs 0.0000 (+0.0766): beats (boot z +2.53) |
| class_prior | direction/auc | 0.5274 vs 0.5000 (+0.0274): beats, noise (boot z +1.77) | 0.5278 vs 0.5000 (+0.0278): beats, noise (boot z +1.59) | 0.5319 vs 0.5000 (+0.0319): beats, noise (boot z +1.69) |
| class_prior | direction/brier | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.30) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.27) | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +1.26) |
| class_prior | direction/ece_pos | 0.0082 vs 0.0049 (-0.0033): does not beat, noise (boot z -0.50) | 0.0116 vs 0.0013 (-0.0103): does not beat, noise (boot z -1.17) | 0.0225 vs 0.0045 (-0.0180): does not beat, noise (boot z -1.50) |
| class_prior | direction/acc | 0.5256 vs 0.5075 (+0.0181): beats, noise (DM z +1.26) | 0.5296 vs 0.5034 (+0.0262): beats, noise (DM z +1.58) | 0.5372 vs 0.5061 (+0.0311): beats (DM z +1.97) |
| class_prior | direction/bal_acc | 0.5232 vs 0.5000 (+0.0232): beats (boot z +1.98) | 0.5287 vs 0.5000 (+0.0287): beats (boot z +2.12) | 0.5345 vs 0.5000 (+0.0345): beats (boot z +2.56) |
| zero_delta | delta/rmse | 104.58 vs 104.62 (+0.03, +0.03%): beats, noise (DM z +0.28) | 125.38 vs 125.50 (+0.12, +0.10%): beats, noise (DM z +0.74) | 142.25 vs 142.40 (+0.15, +0.11%): beats, noise (DM z +0.68) |
| zero_delta | delta/mae | 72.77 vs 72.82 (+0.05, +0.07%): beats, noise (DM z +0.69) | 88.37 vs 88.53 (+0.15, +0.17%): beats, noise (DM z +1.53) | 101.51 vs 101.73 (+0.23, +0.22%): beats, noise (DM z +1.47) |
| mean_delta | delta/rmse | 104.58 vs 104.59 (+0.01, +0.01%): beats, noise (DM z +0.06) | 125.38 vs 125.45 (+0.07, +0.06%): beats, noise (DM z +0.38) | 142.25 vs 142.32 (+0.08, +0.05%): beats, noise (DM z +0.28) |
| mean_delta | delta/mae | 72.77 vs 72.83 (+0.06, +0.08%): beats, noise (DM z +0.77) | 88.37 vs 88.54 (+0.16, +0.18%): beats, noise (DM z +1.27) | 101.51 vs 101.78 (+0.27, +0.27%): beats, noise (DM z +1.38) |
| const_var | variance/crps | 53.49 vs 62.09 (+8.61, +13.86%): beats (DM z +23.96) | 64.94 vs 75.17 (+10.22, +13.60%): beats (DM z +19.27) | 74.51 vs 85.92 (+11.42, +13.29%): beats (DM z +17.30) |
| const_var | variance/nll | 5.9741 vs 6.2609 (+0.2868): beats (DM z +13.49) | 6.1748 vs 6.4537 (+0.2789): beats (DM z +11.75) | 6.3039 vs 6.5881 (+0.2841): beats (DM z +12.83) |
| const_var | variance/pit_ks | 0.0458 vs 0.1663 (+0.1206): beats (boot z +18.03) | 0.0532 vs 0.1664 (+0.1133): beats (boot z +12.25) | 0.0652 vs 0.1660 (+0.1008): beats (boot z +11.18) |
| const_var | variance/corr_var_err2_spearman | 0.2850 vs 0.0000 (+0.2850): beats (boot z +11.44) | 0.2663 vs 0.0000 (+0.2663): beats (boot z +9.42) | 0.2583 vs 0.0000 (+0.2583): beats (boot z +8.49) |
| rv_gauss | variance/crps | 53.49 vs 53.56 (+0.07, +0.13%): beats, noise (DM z +0.64) | 64.94 vs 64.99 (+0.05, +0.07%): beats, noise (DM z +0.29) | 74.51 vs 74.54 (+0.03, +0.04%): beats, noise (DM z +0.13) |
| rv_gauss | variance/nll | 5.9741 vs 6.0292 (+0.0552): beats (DM z +3.68) | 6.1748 vs 6.2250 (+0.0502): beats (DM z +2.82) | 6.3039 vs 6.3620 (+0.0580): beats (DM z +2.50) |
| rv_gauss | variance/pit_ks | 0.0458 vs 0.0283 (-0.0175): does not beat, significantly worse (boot z -2.39) | 0.0532 vs 0.0281 (-0.0250): does not beat, significantly worse (boot z -2.82) | 0.0652 vs 0.0272 (-0.0379): does not beat, significantly worse (boot z -3.58) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2850 vs 0.2814 (+0.0035): beats, noise (boot z +0.44) | 0.2663 vs 0.2695 (-0.0032): does not beat, noise (boot z -0.33) | 0.2583 vs 0.2566 (+0.0017): beats, noise (boot z +0.14) |
| har | variance/crps | 53.49 vs 53.30 (-0.19, -0.36%): does not beat, significantly worse (DM z -1.98) | 64.94 vs 64.58 (-0.36, -0.56%): does not beat, significantly worse (DM z -2.57) | 74.51 vs 73.98 (-0.52, -0.71%): does not beat, significantly worse (DM z -2.68) |
| har | variance/nll | 5.9741 vs 5.9896 (+0.0155): beats, noise (DM z +1.52) | 6.1748 vs 6.1769 (+0.0021): beats, noise (DM z +0.19) | 6.3039 vs 6.3060 (+0.0020): beats, noise (DM z +0.16) |
| har | variance/pit_ks | 0.0458 vs 0.0229 (-0.0229): does not beat, significantly worse (boot z -3.96) | 0.0532 vs 0.0220 (-0.0311): does not beat, significantly worse (boot z -5.06) | 0.0652 vs 0.0213 (-0.0439): does not beat, significantly worse (boot z -5.33) |
| har | variance/corr_var_err2_spearman | 0.2850 vs 0.3020 (-0.0170): does not beat, significantly worse (boot z -2.00) | 0.2663 vs 0.2984 (-0.0320): does not beat, significantly worse (boot z -2.86) | 0.2583 vs 0.2894 (-0.0311): does not beat, significantly worse (boot z -2.19) |

## Backtest (costs included)

- n_trades: 340
- total_return: 0.0404
- sharpe_net: 6.4179
- sharpe_gross: 6.4179
- sortino: 9.1358
- max_drawdown: 0.0262
- hit_rate: 0.5471
- hit_rate_gross: 0.5471
- profit_factor: 1.1697
- avg_hold_bars: 13.1294
- exposure: 0.3007
- turnover: 689.2253
- fees_paid: 0.0000
- traded_notional: 6892498.1192
- breakeven_cost_bps: 1.1727
- gross_edge_per_trade_bps: 1.1847
- costs_paid: 0.0000
- gross_pnl: 404.1550
- net_pnl: 404.1550

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 71.7081, indicator 235.1257 (clip 20).
Clipped steps over the run: main 12.0000, indicator 38.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.6296 / 7.0312 | 1.0000 / 0.0000 | 0.8% / 0.0% | 0.0000 | 9281.0000 / 9994.0000 / 10410.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 15.4118 / 35.0518 | 0.0000 / 1.0000 | 0.0% / 0.8% | 0.0000 | 10159.0000 / 10880.0000 / 11307.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 71.7081 / 232.9727 | 1.0000 / 1.0000 | 0.8% / 0.8% | 0.0000 | 9708.0000 / 10447.0000 / 10929.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 39.4542 / 45.0323 | 1.0000 / 3.0000 | 0.8% / 2.4% | 0.0000 | 9409.0000 / 10061.0000 / 10471.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 71.5575 / 235.1257 | 4.0000 / 7.0000 | 3.1% / 5.5% | 0.0000 | 10018.0000 / 10786.0000 / 11245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 37.5701 / 212.4176 | 2.0000 / 7.0000 | 1.6% / 5.5% | 0.0000 | 10074.0000 / 10793.0000 / 11233.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 23.7434 / 95.8165 | 1.0000 / 6.0000 | 0.8% / 4.7% | 0.0000 | 9351.0000 / 9974.0000 / 10393.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 41.5055 / 80.3122 | 2.0000 / 13.0000 | 1.6% / 10.2% | 0.0000 | 10039.0000 / 10814.0000 / 11222.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.758 (corr skip/tower=0.571), h1=0.666 (corr skip/tower=0.587), h2=0.542 (corr skip/tower=0.603).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2747, long_above 0.5192, short_below 0.4722, median 0.4891. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.04% | +6.42 | +2.62% | 340 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.45% .. +3.84%) | -0.27% | -0.52 | | |

The random null enters at the strategy's rate (0.0327 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 96% of its seeds on net return, 86% on net Sharpe and 96% on gross return.
