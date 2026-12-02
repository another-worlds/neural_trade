# Evaluation report - dev split - run `20261201T233121Z-006d0d20-0d2776c4-hyg_noVC__f-3__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.1688 | 0.2913 | 0.1118 |
| accuracy | 0.4892 | 0.4984 | 0.4926 |
| balanced accuracy | 0.5047 | 0.5101 | 0.5165 |
| precision (up) | 0.5373 | 0.5455 | 0.6040 |
| recall / sensitivity (up) | 0.1733 | 0.3009 | 0.1273 |
| specificity (down) | 0.8361 | 0.7194 | 0.9057 |
| F1 (up) | 0.2621 | 0.3879 | 0.2102 |
| MCC | 0.0126 | 0.0223 | 0.0521 |
| AUC | 0.5005 | 0.4969 | 0.5019 |
| Brier | 0.2542 | 0.2567 | 0.2544 |
| ECE (positive class) | 0.0541 | 0.0615 | 0.0594 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 699 / 602 / 3071 / 3334 | 1380 / 1150 / 2948 / 3206 | 636 / 417 / 4003 / 4362 |
| Gaussian readout: calls up | 0.4473 | 0.2334 | 0.3727 |
| Gaussian readout: MCC | -0.0272 | 0.0281 | 0.0226 |
| Gaussian readout: AUC | 0.4853 | 0.5117 | 0.5037 |
| Gaussian readout: Brier | 0.2504 | 0.2505 | 0.2503 |
| Gaussian readout: ECE | 0.0277 | 0.0369 | 0.0341 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.73 | 160.72 | 185.85 |
| RMSE ($), raw heads | 133.21 | 162.23 | 187.14 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.59 | 86.24 | 100.20 |
| MAE ($), raw heads | 71.19 | 87.25 | 101.67 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0017 | -0.0051 | -0.0012 |
| skill vs zero, raw heads | -0.0089 | -0.0240 | -0.0152 |
| EV, served | -0.0017 | -0.0027 | -0.0002 |
| EV, raw heads | -0.0088 | -0.0145 | -0.0092 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0196 | -0.0380 | 0.0050 |
| corr, Spearman, raw heads | -0.0299 | -0.0010 | 0.0034 |
| mean predicted ($), served | -0.05 | -2.19 | -0.97 |
| mean predicted ($), raw heads | -0.16 | -7.36 | -5.20 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.5287 | 0.2921 | 0.4197 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.3371 | 0.2971 | 0.1870 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 54.34 | 66.23 | 77.98 |
| CRPSS vs constant variance | 0.1315 | 0.1322 | 0.1189 |
| NLL | 5.9128 | 6.0962 | 6.3191 |
| PIT KS | 0.1068 | 0.1162 | 0.1278 |
| var / err^2 Spearman | 0.5029 | 0.5104 | 0.5232 |
| coverage of the 90% interval | 0.8958 | 0.9023 | 0.9013 |
| width of the 90% interval ($) | 331.20 | 415.78 | 486.62 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0065 | [-0.0402, 0.0506] | NOISE |
| h1 | -0.0297 | [-0.0805, 0.0175] | NOISE |
| h2 | -0.0106 | [-0.0675, 0.0501] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.337 / h1 0.297 / h2 0.187) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6578 | 0.6196 | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.6272 | 0.4113 | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.3426 | 0.1463 | 0.3343 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5416 | 0.6369 | 0.5992 | 0.3358 |
| expected if the two signs were independent | 0.4859 | 0.5443 | 0.5602 | 0.2525 |

- P(up) unanimity (all three horizons call the same side): 0.6777

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0126 vs 0.0415 (-0.0289): does not beat, noise (boot z -1.44) | 0.0223 vs 0.0396 (-0.0173): does not beat, noise (boot z -0.55) | 0.0521 vs 0.0503 (+0.0019): beats, noise (boot z +0.12) |
| logreg_lags | direction/auc | 0.5005 vs 0.5137 (-0.0132): does not beat, noise (boot z -1.42) | 0.4969 vs 0.5180 (-0.0211): does not beat, noise (boot z -1.28) | 0.5019 vs 0.5112 (-0.0094): does not beat, noise (boot z -0.72) |
| logreg_lags | direction/brier | 0.2542 vs 0.2521 (-0.0021): does not beat, significantly worse (DM z -3.17) | 0.2567 vs 0.2524 (-0.0043): does not beat, significantly worse (DM z -3.09) | 0.2544 vs 0.2532 (-0.0012): does not beat, noise (DM z -1.55) |
| logreg_lags | direction/ece_pos | 0.0541 vs 0.0499 (-0.0042): does not beat, noise (boot z -1.26) | 0.0615 vs 0.0571 (-0.0043): does not beat, noise (boot z -0.79) | 0.0594 vs 0.0621 (+0.0027): beats, noise (boot z +1.48) |
| logreg_lags | direction/acc | 0.4892 vs 0.4922 (-0.0030): does not beat, noise (DM z -0.41) | 0.4984 vs 0.4870 (+0.0114): beats, noise (DM z +0.80) | 0.4926 vs 0.4868 (+0.0057): beats, noise (DM z +1.10) |
| logreg_lags | direction/bal_acc | 0.5047 vs 0.5116 (-0.0069): does not beat, noise (boot z -0.99) | 0.5101 vs 0.5107 (-0.0005): does not beat, noise (boot z -0.04) | 0.5165 vs 0.5131 (+0.0034): beats, noise (boot z +0.68) |
| class_prior | direction/mcc | 0.0126 vs 0.0000 (+0.0126): beats, noise (boot z +0.59) | 0.0223 vs 0.0000 (+0.0223): beats, noise (boot z +0.79) | 0.0521 vs 0.0000 (+0.0521): beats, noise (boot z +1.92) |
| class_prior | direction/auc | 0.5005 vs 0.5000 (+0.0005): beats, noise (boot z +0.03) | 0.4969 vs 0.5000 (-0.0031): does not beat, noise (boot z -0.16) | 0.5019 vs 0.5000 (+0.0019): beats, noise (boot z +0.09) |
| class_prior | direction/brier | 0.2542 vs 0.2513 (-0.0030): does not beat, significantly worse (DM z -2.37) | 0.2567 vs 0.2515 (-0.0052): does not beat, significantly worse (DM z -2.73) | 0.2544 vs 0.2518 (-0.0026): does not beat, noise (DM z -1.71) |
| class_prior | direction/ece_pos | 0.0541 vs 0.0427 (-0.0114): does not beat, significantly worse (boot z -2.69) | 0.0615 vs 0.0482 (-0.0133): does not beat, significantly worse (boot z -2.27) | 0.0594 vs 0.0523 (-0.0071): does not beat, significantly worse (boot z -2.33) |
| class_prior | direction/acc | 0.4892 vs 0.4766 (+0.0126): beats, noise (DM z +1.36) | 0.4984 vs 0.4719 (+0.0265): beats, noise (DM z +1.73) | 0.4926 vs 0.4693 (+0.0233): beats (DM z +2.52) |
| class_prior | direction/bal_acc | 0.5047 vs 0.5000 (+0.0047): beats, noise (boot z +0.59) | 0.5101 vs 0.5000 (+0.0101): beats, noise (boot z +0.79) | 0.5165 vs 0.5000 (+0.0165): beats, noise (boot z +1.88) |
| zero_delta | delta/rmse | 132.73 vs 132.62 (-0.11, -0.09%): does not beat, noise (DM z -0.78) | 160.72 vs 160.32 (-0.41, -0.25%): does not beat, significantly worse (DM z -1.99) | 185.85 vs 185.74 (-0.11, -0.06%): does not beat, noise (DM z -0.72) |
| zero_delta | delta/mae | 70.59 vs 70.44 (-0.15, -0.21%): does not beat, significantly worse (DM z -2.18) | 86.24 vs 86.07 (-0.17, -0.20%): does not beat, noise (DM z -1.56) | 100.20 vs 100.08 (-0.12, -0.12%): does not beat, noise (DM z -1.25) |
| mean_delta | delta/rmse | 132.73 vs 132.88 (+0.15, +0.11%): beats, noise (DM z +0.91) | 160.72 vs 160.80 (+0.08, +0.05%): beats, noise (DM z +0.61) | 185.85 vs 186.49 (+0.64, +0.34%): beats (DM z +3.04) |
| mean_delta | delta/mae | 70.59 vs 70.68 (+0.10, +0.14%): beats, noise (DM z +1.02) | 86.24 vs 86.42 (+0.18, +0.21%): beats, noise (DM z +1.60) | 100.20 vs 100.60 (+0.40, +0.40%): beats (DM z +2.24) |
| const_var | variance/crps | 54.34 vs 62.57 (+8.23, +13.15%): beats (DM z +30.78) | 66.23 vs 76.32 (+10.09, +13.22%): beats (DM z +25.08) | 77.98 vs 88.50 (+10.52, +11.89%): beats (DM z +22.43) |
| const_var | variance/nll | 5.9128 vs 6.3116 (+0.3987): beats (DM z +15.97) | 6.0962 vs 6.5037 (+0.4075): beats (DM z +13.69) | 6.3191 vs 6.6512 (+0.3321): beats (DM z +12.93) |
| const_var | variance/pit_ks | 0.1068 vs 0.1940 (+0.0872): beats (boot z +15.19) | 0.1162 vs 0.1981 (+0.0819): beats (boot z +12.78) | 0.1278 vs 0.2031 (+0.0753): beats (boot z +14.31) |
| const_var | variance/corr_var_err2_spearman | 0.5029 vs 0.0000 (+0.5029): beats (boot z +17.80) | 0.5104 vs 0.0000 (+0.5104): beats (boot z +18.82) | 0.5232 vs 0.0000 (+0.5232): beats (boot z +19.21) |

## Backtest (costs included)

- n_trades: 642
- total_return: -0.0897
- sharpe_net: -9.2800
- sharpe_gross: -9.2800
- sortino: -12.6279
- max_drawdown: 0.1434
- hit_rate: 0.5623
- hit_rate_gross: 0.5623
- profit_factor: 0.8173
- avg_hold_bars: 10.7788
- exposure: 0.4660
- turnover: 1227.1538
- fees_paid: 0.0000
- traded_notional: 12273220.9544
- breakeven_cost_bps: -1.4616
- gross_edge_per_trade_bps: -1.4374
- costs_paid: 0.0000
- gross_pnl: -896.9261
- net_pnl: -896.9261

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 30.0308, indicator 80.0041 (clip 20).
Clipped steps over the run: main 2.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.0308 / 6.1996 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3754.0000 / 3966.0000 / 4150.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5574 / 6.3916 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3704.0000 / 3953.0000 / 4090.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.5723 / 5.3196 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3730.0000 / 3961.0000 / 4105.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 26.3430 / 80.0041 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 4493.0000 / 4780.0000 / 4958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.9254 / 15.1737 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3671.0000 / 3942.0000 / 4112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.3268 / 57.3728 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3718.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 15.9053 / 37.4218 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3847.0000 / 4129.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 16.8161 / 21.7187 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3651.0000 / 3964.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.976 (corr skip/tower=0.183), h1=0.829 (corr skip/tower=0.269), h2=0.978 (corr skip/tower=-0.106).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3002, long_above 0.5083, short_below 0.4580, median 0.4893. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -8.97% | -9.28 | +14.34% | 642 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.44% .. +7.13%) | +0.22% | +0.22 | | |

The random null enters at the strategy's rate (0.0809 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 4% of its seeds on net return, 6% on net Sharpe and 4% on gross return.
