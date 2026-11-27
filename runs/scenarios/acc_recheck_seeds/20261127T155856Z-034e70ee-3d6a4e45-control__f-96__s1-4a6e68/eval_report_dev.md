# Evaluation report - dev split - run `20261127T155856Z-034e70ee-3d6a4e45-control__f-96__s1-4a6e68`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10701 | 11457 | 11840 |
| n_eff of the scored moves (n scored // bars ahead) | 1070 | 763 | 592 |
| true up-rate | 0.5381 | 0.5412 | 0.5428 |
| calls up (predicted up-rate) | 0.4747 | 0.6022 | 0.5317 |
| accuracy | 0.4870 | 0.5096 | 0.5182 |
| balanced accuracy | 0.4888 | 0.5012 | 0.5156 |
| precision (up) | 0.5264 | 0.5421 | 0.5574 |
| recall / sensitivity (up) | 0.4644 | 0.6032 | 0.5460 |
| specificity (down) | 0.5133 | 0.3991 | 0.4853 |
| F1 (up) | 0.4934 | 0.5710 | 0.5516 |
| MCC | -0.0223 | 0.0024 | 0.0312 |
| AUC | 0.4895 | 0.5072 | 0.5207 |
| Brier | 0.2500 | 0.2512 | 0.2497 |
| ECE (positive class) | 0.0384 | 0.0458 | 0.0415 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0381 | 0.0412 | 0.0428 |
| TP / FP / TN / FN | 2674 / 2406 / 2537 / 3084 | 3740 / 3159 / 2098 / 2460 | 3509 / 2786 / 2627 / 2918 |
| Gaussian readout: calls up | 0.7238 | 0.5932 | 0.5865 |
| Gaussian readout: MCC | 0.0434 | 0.0547 | 0.0584 |
| Gaussian readout: AUC | 0.5517 | 0.5468 | 0.5344 |
| Gaussian readout: Brier | 0.2477 | 0.2481 | 0.2489 |
| Gaussian readout: ECE | 0.0244 | 0.0345 | 0.0379 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 53.76 | 65.64 | 76.26 |
| RMSE ($), raw heads | 53.90 | 65.81 | 76.54 |
| RMSE ($), zero prediction | 53.79 | 65.65 | 76.27 |
| MAE ($), served | 31.82 | 39.46 | 45.84 |
| MAE ($), raw heads | 31.81 | 39.50 | 45.97 |
| MAE ($), zero prediction | 31.90 | 39.54 | 45.92 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0009 | 0.0005 | 0.0004 |
| skill vs zero, raw heads | -0.0040 | -0.0049 | -0.0070 |
| EV, served | 0.0000 | 0.0001 | -0.0003 |
| EV, raw heads | -0.0064 | -0.0063 | -0.0099 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0116 | 0.0138 | 0.0035 |
| corr, Spearman, raw heads | 0.0609 | 0.0661 | 0.0423 |
| mean predicted ($), served | 0.57 | 0.20 | 0.37 |
| mean predicted ($), raw heads | 2.38 | 0.89 | 1.92 |
| mean realised ($) | 2.61 | 3.92 | 5.24 |
| share predicted up, raw heads | 0.7206 | 0.5860 | 0.5790 |
| share realised up | 0.5262 | 0.5317 | 0.5289 |
| shrink beta (served = beta x raw, fit on cal) | 0.2409 | 0.2214 | 0.1926 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 24.33 | 30.59 | 35.54 |
| CRPSS vs constant variance | 0.0190 | 0.0066 | 0.0071 |
| NLL | 5.7555 | 6.2684 | 6.3739 |
| PIT KS | 0.0665 | 0.0942 | 0.0912 |
| var / err^2 Spearman | 0.2432 | 0.2035 | 0.2209 |
| coverage of the 90% interval | 0.9309 | 0.9335 | 0.9337 |
| width of the 90% interval ($) | 171.73 | 218.05 | 259.66 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0116 | [-0.0445, 0.0219] | NOISE |
| h1 | 0.0161 | [-0.0114, 0.0454] | NOISE |
| h2 | 0.0209 | [-0.0081, 0.0507] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.241 / h1 0.221 / h2 0.193) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5748 | 0.5245 | 0.6136 |
| abs(d h1) <= abs(d h2) | 0.6969 | 0.6002 | 0.5890 |
| full chain h0 <= h1 <= h2 | 0.3938 | 0.2914 | 0.3253 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4798 | 0.5654 | 0.4996 | 0.1626 |
| expected if the two signs were independent | 0.4981 | 0.5198 | 0.5047 | 0.1620 |

- P(up) unanimity (all three horizons call the same side): 0.3339

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0223 vs 0.0451 (-0.0675): does not beat, significantly worse (boot z -2.21) | 0.0024 vs 0.0522 (-0.0499): does not beat, noise (boot z -1.58) | 0.0312 vs 0.0519 (-0.0206): does not beat, noise (boot z -0.70) |
| logreg_lags | direction/auc | 0.4895 vs 0.5317 (-0.0423): does not beat, significantly worse (boot z -2.06) | 0.5072 vs 0.5327 (-0.0255): does not beat, noise (boot z -1.18) | 0.5207 vs 0.5366 (-0.0159): does not beat, noise (boot z -0.99) |
| logreg_lags | direction/brier | 0.2500 vs 0.2535 (+0.0035): beats, noise (DM z +1.64) | 0.2512 vs 0.2535 (+0.0023): beats, noise (DM z +0.73) | 0.2497 vs 0.2522 (+0.0025): beats, noise (DM z +1.13) |
| logreg_lags | direction/ece_pos | 0.0384 vs 0.0381 (-0.0003): does not beat, noise (boot z -0.04) | 0.0458 vs 0.0453 (-0.0005): does not beat, noise (boot z -0.07) | 0.0415 vs 0.0445 (+0.0030): beats, noise (boot z +0.32) |
| logreg_lags | direction/acc | 0.4870 vs 0.5300 (-0.0431): does not beat, significantly worse (DM z -2.84) | 0.5096 vs 0.5360 (-0.0264): does not beat, noise (DM z -1.69) | 0.5182 vs 0.5375 (-0.0193): does not beat, noise (DM z -1.26) |
| logreg_lags | direction/bal_acc | 0.4888 vs 0.5221 (-0.0333): does not beat, significantly worse (boot z -2.21) | 0.5012 vs 0.5253 (-0.0241): does not beat, noise (boot z -1.57) | 0.5156 vs 0.5248 (-0.0092): does not beat, noise (boot z -0.64) |
| class_prior | direction/mcc | -0.0223 vs 0.0000 (-0.0223): does not beat, noise (boot z -1.05) | 0.0024 vs 0.0000 (+0.0024): beats, noise (boot z +0.13) | 0.0312 vs 0.0000 (+0.0312): beats, noise (boot z +1.51) |
| class_prior | direction/auc | 0.4895 vs 0.5000 (-0.0105): does not beat, noise (boot z -0.78) | 0.5072 vs 0.5000 (+0.0072): beats, noise (boot z +0.58) | 0.5207 vs 0.5000 (+0.0207): beats, noise (boot z +1.56) |
| class_prior | direction/brier | 0.2500 vs 0.2494 (-0.0006): does not beat, significantly worse (DM z -2.67) | 0.2512 vs 0.2491 (-0.0021): does not beat, noise (DM z -1.57) | 0.2497 vs 0.2489 (-0.0008): does not beat, noise (DM z -1.13) |
| class_prior | direction/ece_pos | 0.0384 vs 0.0286 (-0.0098): does not beat, significantly worse (boot z -4.92) | 0.0458 vs 0.0280 (-0.0177): does not beat, significantly worse (boot z -3.96) | 0.0415 vs 0.0278 (-0.0138): does not beat, significantly worse (boot z -4.88) |
| class_prior | direction/acc | 0.4870 vs 0.5381 (-0.0511): does not beat, significantly worse (DM z -3.18) | 0.5096 vs 0.5412 (-0.0316): does not beat, significantly worse (DM z -2.09) | 0.5182 vs 0.5428 (-0.0246): does not beat, noise (DM z -1.34) |
| class_prior | direction/bal_acc | 0.4888 vs 0.5000 (-0.0112): does not beat, noise (boot z -1.05) | 0.5012 vs 0.5000 (+0.0012): beats, noise (boot z +0.13) | 0.5156 vs 0.5000 (+0.0156): beats, noise (boot z +1.51) |
| zero_delta | delta/rmse | 53.76 vs 53.79 (+0.03, +0.05%): beats, noise (DM z +0.81) | 65.64 vs 65.65 (+0.02, +0.02%): beats, noise (DM z +0.52) | 76.26 vs 76.27 (+0.01, +0.02%): beats, noise (DM z +0.34) |
| zero_delta | delta/mae | 31.82 vs 31.90 (+0.08, +0.24%): beats (DM z +3.42) | 39.46 vs 39.54 (+0.08, +0.20%): beats (DM z +2.94) | 45.84 vs 45.92 (+0.08, +0.17%): beats (DM z +2.34) |
| mean_delta | delta/rmse | 53.76 vs 53.75 (-0.01, -0.02%): does not beat, noise (DM z -0.32) | 65.64 vs 65.59 (-0.05, -0.07%): does not beat, noise (DM z -1.08) | 76.26 vs 76.18 (-0.08, -0.11%): does not beat, noise (DM z -1.62) |
| mean_delta | delta/mae | 31.82 vs 31.86 (+0.03, +0.10%): beats, noise (DM z +1.51) | 39.46 vs 39.46 (+0.00, +0.01%): beats, noise (DM z +0.10) | 45.84 vs 45.83 (-0.01, -0.02%): does not beat, noise (DM z -0.21) |
| const_var | variance/crps | 24.33 vs 24.80 (+0.47, +1.90%): beats (DM z +5.27) | 30.59 vs 30.79 (+0.20, +0.66%): beats, noise (DM z +1.58) | 35.54 vs 35.80 (+0.25, +0.71%): beats (DM z +2.47) |
| const_var | variance/nll | 5.7555 vs 6.4212 (+0.6657): beats (DM z +2.96) | 6.2684 vs 6.5631 (+0.2947): beats, noise (DM z +1.32) | 6.3739 vs 6.6903 (+0.3163): beats, noise (DM z +1.73) |
| const_var | variance/pit_ks | 0.0665 vs 0.0754 (+0.0089): beats, noise (boot z +1.84) | 0.0942 vs 0.0767 (-0.0176): does not beat, significantly worse (boot z -3.11) | 0.0912 vs 0.0747 (-0.0165): does not beat, significantly worse (boot z -3.42) |
| const_var | variance/corr_var_err2_spearman | 0.2432 vs 0.0000 (+0.2432): beats (boot z +9.76) | 0.2035 vs 0.0000 (+0.2035): beats (boot z +7.44) | 0.2209 vs 0.0000 (+0.2209): beats (boot z +8.07) |

## Backtest (costs included)

- n_trades: 1318
- total_return: -0.0372
- sharpe_net: -2.6752
- sharpe_gross: -2.6752
- sortino: -3.8520
- max_drawdown: 0.0946
- hit_rate: 0.4954
- hit_rate_gross: 0.4954
- profit_factor: 0.9574
- avg_hold_bars: 6.8642
- exposure: 0.6093
- turnover: 2630.9279
- fees_paid: 0.0000
- traded_notional: 26310319.3822
- breakeven_cost_bps: -0.2830
- gross_edge_per_trade_bps: -0.2699
- costs_paid: 0.0000
- gross_pnl: -372.3142
- net_pnl: -372.3142

## Training health

13 epoch(s). Pre-clip gradient norm maximum over the run: main 40.3349, indicator 149.0053 (clip 20).
Clipped steps over the run: main 6.0000, indicator 17.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.3349 / 149.0053 | 2.0000 / 2.0000 | 14.3% / 14.3% | 0.0000 | 1135.0000 / 1316.0000 / 1408.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3302 / 4.3835 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1166.0000 / 1305.0000 / 1371.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.0911 / 3.3229 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1726.0000 / 1941.0000 / 2114.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 2.5635 / 1.1020 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1146.0000 / 1322.0000 / 1415.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 4.5850 / 29.8334 | 0.0000 / 1.0000 | 0.0% / 7.1% | 0.0000 | 1166.0000 / 1315.0000 / 1383.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 7.2050 / 4.3570 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1162.0000 / 1306.0000 / 1386.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 6.2473 / 4.3526 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1138.0000 / 1286.0000 / 1352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.7677 / 19.1399 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1704.0000 / 1941.0000 / 2059.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 12.2993 / 10.8228 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1162.0000 / 1303.0000 / 1385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 18.7440 / 84.1917 | 0.0000 / 2.0000 | 0.0% / 14.3% | 0.0000 | 1129.0000 / 1291.0000 / 1387.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 13.3893 / 27.7283 | 0.0000 / 6.0000 | 0.0% / 42.9% | 0.0000 | 1135.0000 / 1291.0000 / 1396.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 15.6708 / 69.5657 | 0.0000 / 1.0000 | 0.0% / 7.1% | 0.0000 | 1171.0000 / 1263.0000 / 1382.0000 | 0.0000 / 0.0000 / 0.0000 |
| 12 | 28.2754 / 56.6888 | 4.0000 / 5.0000 | 28.6% / 35.7% | 0.0000 | 1703.0000 / 1915.0000 / 2064.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.903 (corr skip/tower=-0.530), h1=0.842 (corr skip/tower=-0.634), h2=0.975 (corr skip/tower=-0.479).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -96 (TimeSeriesSplit fold 5, 96 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-01-13T02:42:00 .. 2023-01-23T10:12:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4592, long_above 0.5054, short_below 0.4937, median 0.4995. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -3.72% | -2.68 | +9.46% | 1318 |
| buy and hold | +20.64% | +11.65 | +5.41% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -11.96% .. +11.00%) | -0.01% | +0.00 | | |

The random null enters at the strategy's rate (0.2271 per flat bar), holds 7 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 33% of its seeds on net return, 33% on net Sharpe and 33% on gross return.
