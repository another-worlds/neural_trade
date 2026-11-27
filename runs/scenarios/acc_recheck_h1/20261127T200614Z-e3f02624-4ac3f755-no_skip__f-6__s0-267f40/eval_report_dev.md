# Evaluation report - dev split - run `20261127T200614Z-e3f02624-4ac3f755-no_skip__f-6__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8505 | 9569 | 10243 |
| n_eff of the scored moves (n scored // bars ahead) | 850 | 637 | 512 |
| true up-rate | 0.5153 | 0.5144 | 0.5139 |
| calls up (predicted up-rate) | 0.3568 | 0.5192 | 0.7347 |
| accuracy | 0.4951 | 0.4938 | 0.5017 |
| balanced accuracy | 0.4995 | 0.4932 | 0.4952 |
| precision (up) | 0.5147 | 0.5079 | 0.5106 |
| recall / sensitivity (up) | 0.3564 | 0.5126 | 0.7301 |
| specificity (down) | 0.6426 | 0.4739 | 0.2603 |
| F1 (up) | 0.4211 | 0.5102 | 0.6009 |
| MCC | -0.0010 | -0.0136 | -0.0109 |
| AUC | 0.4941 | 0.4882 | 0.5027 |
| Brier | 0.2504 | 0.2513 | 0.2502 |
| ECE (positive class) | 0.0199 | 0.0308 | 0.0202 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0144 | 0.0139 |
| TP / FP / TN / FN | 1562 / 1473 / 2649 / 2821 | 2523 / 2445 / 2202 / 2399 | 3843 / 3683 / 1296 / 1421 |
| Gaussian readout: calls up | 0.5262 | 0.6906 | 0.6715 |
| Gaussian readout: MCC | -0.0043 | -0.0199 | -0.0140 |
| Gaussian readout: AUC | 0.4961 | 0.4856 | 0.4933 |
| Gaussian readout: Brier | 0.2502 | 0.2504 | 0.2501 |
| Gaussian readout: ECE | 0.0134 | 0.0161 | 0.0105 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 108.38 | 131.38 | 151.63 |
| RMSE ($), raw heads | 109.26 | 132.42 | 153.15 |
| RMSE ($), zero prediction | 108.31 | 131.35 | 151.65 |
| MAE ($), served | 72.39 | 88.27 | 101.82 |
| MAE ($), raw heads | 73.55 | 89.68 | 104.07 |
| MAE ($), zero prediction | 72.26 | 88.11 | 101.70 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0012 | -0.0004 | 0.0003 |
| skill vs zero, raw heads | -0.0176 | -0.0163 | -0.0198 |
| EV, served | -0.0016 | -0.0012 | -0.0003 |
| EV, raw heads | -0.0184 | -0.0169 | -0.0212 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0023 | 0.0032 | 0.0062 |
| corr, Spearman, raw heads | -0.0095 | -0.0114 | -0.0069 |
| mean predicted ($), served | 0.89 | 2.19 | 1.35 |
| mean predicted ($), raw heads | 3.09 | 7.56 | 8.11 |
| mean realised ($) | 3.02 | 4.50 | 5.99 |
| share predicted up, raw heads | 0.5132 | 0.6694 | 0.6604 |
| share realised up | 0.5035 | 0.5076 | 0.5087 |
| shrink beta (served = beta x raw, fit on cal) | 0.2869 | 0.2893 | 0.1665 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 56.69 | 69.48 | 79.47 |
| CRPSS vs constant variance | 0.0715 | 0.0664 | 0.0731 |
| NLL | 6.0894 | 6.3033 | 6.4364 |
| PIT KS | 0.1231 | 0.1270 | 0.1273 |
| var / err^2 Spearman | 0.2094 | 0.2402 | 0.2763 |
| coverage of the 90% interval | 0.8967 | 0.9053 | 0.9087 |
| width of the 90% interval ($) | 313.13 | 392.47 | 455.20 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0074 | [-0.0502, 0.0330] | NOISE |
| h1 | -0.0181 | [-0.0524, 0.0201] | NOISE |
| h2 | 0.0197 | [-0.0197, 0.0594] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.287 / h1 0.289 / h2 0.167) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6317 | 0.6364 | 0.5946 |
| abs(d h1) <= abs(d h2) | 0.7489 | 0.3299 | 0.5786 |
| full chain h0 <= h1 <= h2 | 0.4281 | 0.1033 | 0.3087 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7035 | 0.7646 | 0.8706 | 0.5078 |
| expected if the two signs were independent | 0.4951 | 0.4948 | 0.5741 | 0.2485 |

- P(up) unanimity (all three horizons call the same side): 0.5394

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0010 vs 0.0076 (-0.0086): does not beat, noise (boot z -0.33) | -0.0136 vs 0.0065 (-0.0200): does not beat, noise (boot z -0.72) | -0.0109 vs 0.0105 (-0.0214): does not beat, noise (boot z -0.64) |
| logreg_lags | direction/auc | 0.4941 vs 0.5037 (-0.0096): does not beat, noise (boot z -0.62) | 0.4882 vs 0.5056 (-0.0173): does not beat, noise (boot z -1.07) | 0.5027 vs 0.4938 (+0.0089): beats, noise (boot z +0.49) |
| logreg_lags | direction/brier | 0.2504 vs 0.2505 (+0.0002): beats, noise (DM z +0.30) | 0.2513 vs 0.2506 (-0.0008): does not beat, noise (DM z -0.83) | 0.2502 vs 0.2510 (+0.0009): beats, noise (DM z +0.59) |
| logreg_lags | direction/ece_pos | 0.0199 vs 0.0307 (+0.0108): beats, noise (boot z +1.41) | 0.0308 vs 0.0311 (+0.0003): beats, noise (boot z +0.02) | 0.0202 vs 0.0333 (+0.0131): beats, noise (boot z +0.57) |
| logreg_lags | direction/acc | 0.4951 vs 0.4930 (+0.0021): beats, noise (DM z +0.18) | 0.4938 vs 0.4933 (+0.0005): beats, noise (DM z +0.03) | 0.5017 vs 0.4941 (+0.0076): beats, noise (DM z +0.30) |
| logreg_lags | direction/bal_acc | 0.4995 vs 0.5029 (-0.0034): does not beat, noise (boot z -0.30) | 0.4932 vs 0.5025 (-0.0093): does not beat, noise (boot z -0.76) | 0.4952 vs 0.5038 (-0.0086): does not beat, noise (boot z -0.65) |
| class_prior | direction/mcc | -0.0010 vs 0.0000 (-0.0010): does not beat, noise (boot z -0.04) | -0.0136 vs 0.0000 (-0.0136): does not beat, noise (boot z -0.54) | -0.0109 vs 0.0000 (-0.0109): does not beat, noise (boot z -0.41) |
| class_prior | direction/auc | 0.4941 vs 0.5000 (-0.0059): does not beat, noise (boot z -0.41) | 0.4882 vs 0.5000 (-0.0118): does not beat, noise (boot z -0.75) | 0.5027 vs 0.5000 (+0.0027): beats, noise (boot z +0.16) |
| class_prior | direction/brier | 0.2504 vs 0.2500 (-0.0004): does not beat, noise (DM z -1.10) | 0.2513 vs 0.2500 (-0.0013): does not beat, noise (DM z -1.53) | 0.2502 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.16) |
| class_prior | direction/ece_pos | 0.0199 vs 0.0160 (-0.0040): does not beat, noise (boot z -0.65) | 0.0308 vs 0.0148 (-0.0159): does not beat, noise (boot z -1.10) | 0.0202 vs 0.0152 (-0.0051): does not beat, noise (boot z -0.29) |
| class_prior | direction/acc | 0.4951 vs 0.4847 (+0.0105): beats, noise (DM z +0.69) | 0.4938 vs 0.4856 (+0.0082): beats, noise (DM z +0.38) | 0.5017 vs 0.4861 (+0.0156): beats, noise (DM z +0.53) |
| class_prior | direction/bal_acc | 0.4995 vs 0.5000 (-0.0005): does not beat, noise (boot z -0.04) | 0.4932 vs 0.5000 (-0.0068): does not beat, noise (boot z -0.54) | 0.4952 vs 0.5000 (-0.0048): does not beat, noise (boot z -0.41) |
| zero_delta | delta/rmse | 108.38 vs 108.31 (-0.07, -0.06%): does not beat, noise (DM z -0.77) | 131.38 vs 131.35 (-0.02, -0.02%): does not beat, noise (DM z -0.14) | 151.63 vs 151.65 (+0.02, +0.01%): beats, noise (DM z +0.18) |
| zero_delta | delta/mae | 72.39 vs 72.26 (-0.13, -0.18%): does not beat, noise (DM z -1.74) | 88.27 vs 88.11 (-0.16, -0.18%): does not beat, noise (DM z -1.30) | 101.82 vs 101.70 (-0.12, -0.12%): does not beat, noise (DM z -1.20) |
| mean_delta | delta/rmse | 108.38 vs 108.29 (-0.09, -0.08%): does not beat, noise (DM z -1.02) | 131.38 vs 131.32 (-0.06, -0.04%): does not beat, noise (DM z -0.37) | 151.63 vs 151.60 (-0.03, -0.02%): does not beat, noise (DM z -0.26) |
| mean_delta | delta/mae | 72.39 vs 72.25 (-0.13, -0.18%): does not beat, noise (DM z -1.82) | 88.27 vs 88.10 (-0.17, -0.19%): does not beat, noise (DM z -1.50) | 101.82 vs 101.68 (-0.14, -0.13%): does not beat, noise (DM z -1.49) |
| const_var | variance/crps | 56.69 vs 61.06 (+4.36, +7.15%): beats (DM z +23.34) | 69.48 vs 74.42 (+4.94, +6.64%): beats (DM z +21.56) | 79.47 vs 85.74 (+6.27, +7.31%): beats (DM z +21.06) |
| const_var | variance/nll | 6.0894 vs 6.2348 (+0.1454): beats (DM z +14.70) | 6.3033 vs 6.4328 (+0.1295): beats (DM z +12.52) | 6.4364 vs 6.5739 (+0.1375): beats (DM z +9.28) |
| const_var | variance/pit_ks | 0.1231 vs 0.1607 (+0.0375): beats (boot z +11.39) | 0.1270 vs 0.1645 (+0.0375): beats (boot z +16.43) | 0.1273 vs 0.1673 (+0.0400): beats (boot z +16.93) |
| const_var | variance/corr_var_err2_spearman | 0.2094 vs 0.0000 (+0.2094): beats (boot z +8.07) | 0.2402 vs 0.0000 (+0.2402): beats (boot z +8.79) | 0.2763 vs 0.0000 (+0.2763): beats (boot z +9.55) |

## Backtest (costs included)

- n_trades: 511
- total_return: 0.0141
- sharpe_net: 2.6399
- sharpe_gross: 2.6399
- sortino: 3.7690
- max_drawdown: 0.0214
- hit_rate: 0.5205
- hit_rate_gross: 0.5205
- profit_factor: 1.0559
- avg_hold_bars: 12.0509
- exposure: 0.4147
- turnover: 1036.2900
- fees_paid: 0.0000
- traded_notional: 10362805.4417
- breakeven_cost_bps: 0.2713
- gross_edge_per_trade_bps: 0.2839
- costs_paid: 0.0000
- gross_pnl: 140.5787
- net_pnl: 140.5787

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 57.1873, indicator 120.6433 (clip 20).
Clipped steps over the run: main 36.0000, indicator 42.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 57.1873 / 79.1924 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3836.0000 / 4080.0000 / 4216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.3465 / 8.2694 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3802.0000 / 4098.0000 / 4211.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.2698 / 18.7925 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3856.0000 / 4101.0000 / 4257.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 18.6762 / 31.7691 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 4595.0000 / 4952.0000 / 5112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 39.9926 / 85.2868 | 4.0000 / 4.0000 | 9.3% / 9.3% | 0.0000 | 3773.0000 / 4068.0000 / 4238.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 37.7870 / 67.6222 | 4.0000 / 6.0000 | 9.3% / 14.0% | 0.0000 | 3889.0000 / 4102.0000 / 4224.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 50.1387 / 115.5883 | 4.0000 / 6.0000 | 9.3% / 14.0% | 0.0000 | 3979.0000 / 4199.0000 / 4377.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 31.9975 / 120.6433 | 10.0000 / 10.0000 | 23.3% / 23.3% | 0.0000 | 3868.0000 / 4113.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 48.0825 / 74.5699 | 13.0000 / 11.0000 | 30.2% / 25.6% | 0.0000 | 3789.0000 / 4086.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-30T23:24:00 .. 2026-05-11T06:54:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6859, long_above 0.5274, short_below 0.4783, median 0.5023. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.41% | +2.64 | +2.14% | 511 |
| buy and hold | +5.91% | +6.71 | +4.32% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.18% .. +3.94%) | -0.30% | -0.51 | | |

The random null enters at the strategy's rate (0.0588 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 73% of its seeds on net return, 73% on net Sharpe and 73% on gross return.
