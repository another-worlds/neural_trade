# Evaluation report - dev split - run `20261127T212506Z-e3f02624-8157d8fb-chan_norm__f-3__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7013 | 7937 | 8590 |
| n_eff of the scored moves (n scored // bars ahead) | 701 | 529 | 429 |
| true up-rate | 0.4939 | 0.4989 | 0.4960 |
| calls up (predicted up-rate) | 0.3707 | 0.5162 | 0.4974 |
| accuracy | 0.4969 | 0.5471 | 0.5066 |
| balanced accuracy | 0.4954 | 0.5471 | 0.5066 |
| precision (up) | 0.4877 | 0.5445 | 0.5027 |
| recall / sensitivity (up) | 0.3661 | 0.5634 | 0.5041 |
| specificity (down) | 0.6247 | 0.5308 | 0.5091 |
| F1 (up) | 0.4182 | 0.5538 | 0.5034 |
| MCC | -0.0096 | 0.0942 | 0.0132 |
| AUC | 0.4918 | 0.5619 | 0.5080 |
| Brier | 0.2501 | 0.2486 | 0.2500 |
| ECE (positive class) | 0.0059 | 0.0347 | 0.0058 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0061 | 0.0011 | 0.0040 |
| TP / FP / TN / FN | 1268 / 1332 / 2217 / 2196 | 2231 / 1866 / 2111 / 1729 | 2148 / 2125 / 2204 / 2113 |
| Gaussian readout: calls up | 0.5334 | 0.6776 | 0.4367 |
| Gaussian readout: MCC | 0.0098 | 0.0398 | 0.0222 |
| Gaussian readout: AUC | 0.5124 | 0.5242 | 0.5195 |
| Gaussian readout: Brier | 0.2498 | 0.2496 | 0.2499 |
| Gaussian readout: ECE | 0.0070 | 0.0089 | 0.0101 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 65.29 | 79.36 | 90.94 |
| RMSE ($), raw heads | 66.42 | 81.20 | 93.44 |
| RMSE ($), zero prediction | 65.27 | 79.36 | 90.94 |
| MAE ($), served | 44.37 | 54.19 | 62.58 |
| MAE ($), raw heads | 45.57 | 56.42 | 64.87 |
| MAE ($), zero prediction | 44.35 | 54.18 | 62.58 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0006 | 0.0002 | 0.0001 |
| skill vs zero, raw heads | -0.0353 | -0.0467 | -0.0556 |
| EV, served | -0.0007 | 0.0000 | 0.0002 |
| EV, raw heads | -0.0354 | -0.0425 | -0.0528 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0005 | 0.0127 | 0.0195 |
| corr, Spearman, raw heads | 0.0137 | 0.0250 | 0.0223 |
| mean predicted ($), served | 0.22 | 0.71 | -0.06 |
| mean predicted ($), raw heads | 1.53 | 6.51 | -3.45 |
| mean realised ($) | 0.81 | 1.22 | 1.63 |
| share predicted up, raw heads | 0.6039 | 0.7294 | 0.4617 |
| share realised up | 0.4876 | 0.4843 | 0.4882 |
| shrink beta (served = beta x raw, fit on cal) | 0.1424 | 0.1087 | 0.0183 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 34.93 | 41.38 | 47.95 |
| CRPSS vs constant variance | 0.1767 | 0.1997 | 0.1929 |
| NLL | 5.6027 | 5.7350 | 5.8886 |
| PIT KS | 0.1166 | 0.0951 | 0.0996 |
| var / err^2 Spearman | 0.2391 | 0.3281 | 0.3084 |
| coverage of the 90% interval | 0.8869 | 0.8872 | 0.8834 |
| width of the 90% interval ($) | 200.54 | 250.20 | 289.94 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0187 | [-0.0571, 0.0238] | NOISE |
| h1 | 0.0555 | [0.0153, 0.0921] | WORKS |
| h2 | 0.0022 | [-0.0397, 0.0394] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.142 / h1 0.109 / h2 0.018) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7006 | 0.5754 | 0.6042 |
| abs(d h1) <= abs(d h2) | 0.5159 | 0.0834 | 0.5874 |
| full chain h0 <= h1 <= h2 | 0.2813 | 0.0088 | 0.3289 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5754 | 0.6499 | 0.6802 | 0.2995 |
| expected if the two signs were independent | 0.4633 | 0.5222 | 0.5022 | 0.1627 |

- P(up) unanimity (all three horizons call the same side): 0.4406

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0096 vs 0.0427 (-0.0523): does not beat, noise (boot z -1.48) | 0.0942 vs 0.0643 (+0.0299): beats, noise (boot z +0.88) | 0.0132 vs 0.0604 (-0.0472): does not beat, noise (boot z -1.20) |
| logreg_lags | direction/auc | 0.4918 vs 0.5309 (-0.0391): does not beat, noise (boot z -1.58) | 0.5619 vs 0.5389 (+0.0230): beats, noise (boot z +1.43) | 0.5080 vs 0.5381 (-0.0301): does not beat, noise (boot z -1.23) |
| logreg_lags | direction/brier | 0.2501 vs 0.2494 (-0.0007): does not beat, noise (DM z -1.27) | 0.2486 vs 0.2494 (+0.0009): beats, noise (DM z +1.19) | 0.2500 vs 0.2494 (-0.0006): does not beat, noise (DM z -0.67) |
| logreg_lags | direction/ece_pos | 0.0059 vs 0.0078 (+0.0019): beats, noise (boot z +0.20) | 0.0347 vs 0.0174 (-0.0173): does not beat, noise (boot z -1.04) | 0.0058 vs 0.0148 (+0.0091): beats, noise (boot z +0.72) |
| logreg_lags | direction/acc | 0.4969 vs 0.5180 (-0.0211): does not beat, noise (DM z -1.21) | 0.5471 vs 0.5156 (+0.0315): beats, noise (DM z +1.43) | 0.5066 vs 0.5186 (-0.0120): does not beat, noise (DM z -0.51) |
| logreg_lags | direction/bal_acc | 0.4954 vs 0.5133 (-0.0179): does not beat, noise (boot z -1.22) | 0.5471 vs 0.5146 (+0.0325): beats (boot z +2.20) | 0.5066 vs 0.5152 (-0.0086): does not beat, noise (boot z -0.51) |
| class_prior | direction/mcc | -0.0096 vs 0.0000 (-0.0096): does not beat, noise (boot z -0.37) | 0.0942 vs 0.0000 (+0.0942): beats (boot z +3.30) | 0.0132 vs 0.0000 (+0.0132): beats, noise (boot z +0.44) |
| class_prior | direction/auc | 0.4918 vs 0.5000 (-0.0082): does not beat, noise (boot z -0.48) | 0.5619 vs 0.5000 (+0.0619): beats (boot z +3.46) | 0.5080 vs 0.5000 (+0.0080): beats, noise (boot z +0.41) |
| class_prior | direction/brier | 0.2501 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.03) | 0.2486 vs 0.2502 (+0.0017): beats (DM z +2.32) | 0.2500 vs 0.2502 (+0.0001): beats, noise (DM z +0.16) |
| class_prior | direction/ece_pos | 0.0059 vs 0.0092 (+0.0033): beats, noise (boot z +0.28) | 0.0347 vs 0.0150 (-0.0197): does not beat, noise (boot z -1.12) | 0.0058 vs 0.0129 (+0.0071): beats, noise (boot z +0.48) |
| class_prior | direction/acc | 0.4969 vs 0.5061 (-0.0091): does not beat, noise (DM z -0.54) | 0.5471 vs 0.5011 (+0.0460): beats (DM z +1.99) | 0.5066 vs 0.5040 (+0.0027): beats, noise (DM z +0.11) |
| class_prior | direction/bal_acc | 0.4954 vs 0.5000 (-0.0046): does not beat, noise (boot z -0.37) | 0.5471 vs 0.5000 (+0.0471): beats (boot z +3.30) | 0.5066 vs 0.5000 (+0.0066): beats, noise (boot z +0.44) |
| zero_delta | delta/rmse | 65.29 vs 65.27 (-0.02, -0.03%): does not beat, noise (DM z -0.47) | 79.36 vs 79.36 (+0.01, +0.01%): beats, noise (DM z +0.14) | 90.94 vs 90.94 (+0.01, +0.01%): beats, noise (DM z +0.38) |
| zero_delta | delta/mae | 44.37 vs 44.35 (-0.02, -0.04%): does not beat, noise (DM z -0.50) | 54.19 vs 54.18 (-0.02, -0.04%): does not beat, noise (DM z -0.43) | 62.58 vs 62.58 (+0.00, +0.01%): beats, noise (DM z +0.34) |
| mean_delta | delta/rmse | 65.29 vs 65.39 (+0.09, +0.14%): beats, noise (DM z +1.21) | 79.36 vs 79.57 (+0.22, +0.27%): beats, noise (DM z +1.48) | 90.94 vs 91.26 (+0.33, +0.36%): beats, noise (DM z +1.70) |
| mean_delta | delta/mae | 44.37 vs 44.41 (+0.04, +0.10%): beats, noise (DM z +0.58) | 54.19 vs 54.25 (+0.05, +0.10%): beats, noise (DM z +0.39) | 62.58 vs 62.73 (+0.15, +0.24%): beats, noise (DM z +0.90) |
| const_var | variance/crps | 34.93 vs 42.43 (+7.50, +17.67%): beats (DM z +36.36) | 41.38 vs 51.70 (+10.33, +19.97%): beats (DM z +27.29) | 47.95 vs 59.42 (+11.46, +19.29%): beats (DM z +24.36) |
| const_var | variance/nll | 5.6027 vs 5.9299 (+0.3272): beats (DM z +25.63) | 5.7350 vs 6.1252 (+0.3902): beats (DM z +17.71) | 5.8886 vs 6.2634 (+0.3747): beats (DM z +17.84) |
| const_var | variance/pit_ks | 0.1166 vs 0.2107 (+0.0941): beats (boot z +13.93) | 0.0951 vs 0.2125 (+0.1173): beats (boot z +12.52) | 0.0996 vs 0.2136 (+0.1141): beats (boot z +12.44) |
| const_var | variance/corr_var_err2_spearman | 0.2391 vs 0.0000 (+0.2391): beats (boot z +9.06) | 0.3281 vs 0.0000 (+0.3281): beats (boot z +12.45) | 0.3084 vs 0.0000 (+0.3084): beats (boot z +11.01) |

## Backtest (costs included)

- n_trades: 464
- total_return: 0.0074
- sharpe_net: 1.7558
- sharpe_gross: 1.7558
- sortino: 2.4624
- max_drawdown: 0.0283
- hit_rate: 0.5388
- hit_rate_gross: 0.5388
- profit_factor: 1.0384
- avg_hold_bars: 12.4353
- exposure: 0.3886
- turnover: 925.4959
- fees_paid: 0.0000
- traded_notional: 9254867.3299
- breakeven_cost_bps: 0.1598
- gross_edge_per_trade_bps: 0.1661
- costs_paid: 0.0000
- gross_pnl: 73.9435
- net_pnl: 73.9435

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 61.1010, indicator 73.7296 (clip 20).
Clipped steps over the run: main 6.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 35.1359 / 7.5967 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3443.0000 / 3694.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.9443 / 8.1931 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3504.0000 / 3774.0000 / 3906.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.5493 / 3.3794 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3479.0000 / 3729.0000 / 3899.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.0590 / 17.1494 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4141.0000 / 4442.0000 / 4658.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.9811 / 42.3285 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3445.0000 / 3779.0000 / 3950.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 24.2353 / 23.0524 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3468.0000 / 3743.0000 / 3917.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 12.9533 / 53.3100 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3601.0000 / 3877.0000 / 4055.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 61.1010 / 40.9885 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 3484.0000 / 3757.0000 / 3929.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 25.4723 / 73.7296 | 3.0000 / 1.0000 | 7.0% / 2.3% | 0.0000 | 3462.0000 / 3727.0000 / 3867.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.089 (corr skip/tower=-0.877), h1=0.455 (corr skip/tower=-0.095), h2=0.176 (corr skip/tower=-0.726).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-01T19:03:00 .. 2026-08-12T02:33:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3198, long_above 0.5092, short_below 0.4895, median 0.5000. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.74% | +1.76 | +2.83% | 464 |
| buy and hold | +2.01% | +3.06 | +3.30% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.40% .. +3.24%) | -0.01% | -0.04 | | |

The random null enters at the strategy's rate (0.0511 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 57% of its seeds on net return, 56% on net Sharpe and 57% on gross return.
