# Evaluation report - dev split - run `20261201T233544Z-006d0d20-986f1ead-hyg_noTIN__f-3__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.3196 | 0.3490 | 0.3300 |
| accuracy | 0.4882 | 0.4950 | 0.4965 |
| balanced accuracy | 0.4966 | 0.5035 | 0.5070 |
| precision (up) | 0.5181 | 0.5332 | 0.5412 |
| recall / sensitivity (up) | 0.3164 | 0.3524 | 0.3365 |
| specificity (down) | 0.6768 | 0.6547 | 0.6774 |
| F1 (up) | 0.3929 | 0.4243 | 0.4150 |
| MCC | -0.0073 | 0.0074 | 0.0148 |
| AUC | 0.4869 | 0.4894 | 0.4961 |
| Brier | 0.2553 | 0.2569 | 0.2554 |
| ECE (positive class) | 0.0524 | 0.0579 | 0.0548 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 1276 / 1187 / 2486 / 2757 | 1616 / 1415 / 2683 / 2970 | 1682 / 1426 / 2994 / 3316 |
| Gaussian readout: calls up | 0.2312 | 0.3417 | 0.2803 |
| Gaussian readout: MCC | 0.0119 | 0.0239 | 0.0431 |
| Gaussian readout: AUC | 0.5041 | 0.5010 | 0.5205 |
| Gaussian readout: Brier | 0.2506 | 0.2503 | 0.2501 |
| Gaussian readout: ECE | 0.0312 | 0.0332 | 0.0376 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 133.08 | 160.88 | 186.16 |
| RMSE ($), raw heads | 134.91 | 165.14 | 191.92 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.66 | 86.31 | 100.21 |
| MAE ($), raw heads | 71.88 | 89.34 | 104.92 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0070 | -0.0071 | -0.0045 |
| skill vs zero, raw heads | -0.0349 | -0.0611 | -0.0676 |
| EV, served | -0.0058 | -0.0061 | -0.0032 |
| EV, raw heads | -0.0302 | -0.0551 | -0.0565 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0729 | -0.0805 | -0.0441 |
| corr, Spearman, raw heads | -0.0277 | -0.0206 | -0.0112 |
| mean predicted ($), served | -1.13 | -0.98 | -1.28 |
| mean predicted ($), raw heads | -3.99 | -5.20 | -9.08 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.3089 | 0.4231 | 0.3435 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.2831 | 0.1890 | 0.1407 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.31 | 65.29 | 76.10 |
| CRPSS vs constant variance | 0.1480 | 0.1445 | 0.1401 |
| NLL | 5.8320 | 6.0680 | 6.2537 |
| PIT KS | 0.0888 | 0.0901 | 0.1043 |
| var / err^2 Spearman | 0.5857 | 0.5715 | 0.5870 |
| coverage of the 90% interval | 0.8958 | 0.9026 | 0.9012 |
| width of the 90% interval ($) | 331.15 | 416.04 | 487.51 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0424 | [-0.0962, 0.0075] | NOISE |
| h1 | -0.0493 | [-0.1023, 0.0003] | NOISE |
| h2 | -0.0071 | [-0.0626, 0.0443] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.283 / h1 0.189 / h2 0.141) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8243 | 0.6226 | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.8272 | 0.6324 | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.6643 | 0.3084 | 0.3343 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7086 | 0.7685 | 0.7837 | 0.6377 |
| expected if the two signs were independent | 0.5084 | 0.5033 | 0.5190 | 0.3920 |

- P(up) unanimity (all three horizons call the same side): 0.8949

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0073 vs 0.0415 (-0.0488): does not beat, noise (boot z -1.57) | 0.0074 vs 0.0396 (-0.0322): does not beat, noise (boot z -0.89) | 0.0148 vs 0.0503 (-0.0355): does not beat, noise (boot z -0.88) |
| logreg_lags | direction/auc | 0.4869 vs 0.5137 (-0.0268): does not beat, noise (boot z -1.90) | 0.4894 vs 0.5180 (-0.0285): does not beat, noise (boot z -1.45) | 0.4961 vs 0.5112 (-0.0151): does not beat, noise (boot z -0.69) |
| logreg_lags | direction/brier | 0.2553 vs 0.2521 (-0.0032): does not beat, significantly worse (DM z -3.06) | 0.2569 vs 0.2524 (-0.0045): does not beat, significantly worse (DM z -2.87) | 0.2554 vs 0.2532 (-0.0021): does not beat, noise (DM z -1.32) |
| logreg_lags | direction/ece_pos | 0.0524 vs 0.0499 (-0.0025): does not beat, noise (boot z -0.22) | 0.0579 vs 0.0571 (-0.0008): does not beat, noise (boot z -0.08) | 0.0548 vs 0.0621 (+0.0073): beats, noise (boot z +0.82) |
| logreg_lags | direction/acc | 0.4882 vs 0.4922 (-0.0040): does not beat, noise (DM z -0.27) | 0.4950 vs 0.4870 (+0.0081): beats, noise (DM z +0.45) | 0.4965 vs 0.4868 (+0.0097): beats, noise (DM z +0.50) |
| logreg_lags | direction/bal_acc | 0.4966 vs 0.5116 (-0.0150): does not beat, noise (boot z -1.13) | 0.5035 vs 0.5107 (-0.0071): does not beat, noise (boot z -0.47) | 0.5070 vs 0.5131 (-0.0061): does not beat, noise (boot z -0.38) |
| class_prior | direction/mcc | -0.0073 vs 0.0000 (-0.0073): does not beat, noise (boot z -0.26) | 0.0074 vs 0.0000 (+0.0074): beats, noise (boot z +0.24) | 0.0148 vs 0.0000 (+0.0148): beats, noise (boot z +0.44) |
| class_prior | direction/auc | 0.4869 vs 0.5000 (-0.0131): does not beat, noise (boot z -0.73) | 0.4894 vs 0.5000 (-0.0106): does not beat, noise (boot z -0.53) | 0.4961 vs 0.5000 (-0.0039): does not beat, noise (boot z -0.17) |
| class_prior | direction/brier | 0.2553 vs 0.2513 (-0.0041): does not beat, significantly worse (DM z -2.88) | 0.2569 vs 0.2515 (-0.0054): does not beat, significantly worse (DM z -2.96) | 0.2554 vs 0.2518 (-0.0036): does not beat, noise (DM z -1.84) |
| class_prior | direction/ece_pos | 0.0524 vs 0.0427 (-0.0097): does not beat, noise (boot z -0.85) | 0.0579 vs 0.0482 (-0.0097): does not beat, noise (boot z -1.02) | 0.0548 vs 0.0523 (-0.0025): does not beat, noise (boot z -0.28) |
| class_prior | direction/acc | 0.4882 vs 0.4766 (+0.0115): beats, noise (DM z +0.76) | 0.4950 vs 0.4719 (+0.0231): beats, noise (DM z +1.26) | 0.4965 vs 0.4693 (+0.0272): beats, noise (DM z +1.40) |
| class_prior | direction/bal_acc | 0.4966 vs 0.5000 (-0.0034): does not beat, noise (boot z -0.26) | 0.5035 vs 0.5000 (+0.0035): beats, noise (boot z +0.24) | 0.5070 vs 0.5000 (+0.0070): beats, noise (boot z +0.44) |
| zero_delta | delta/rmse | 133.08 vs 132.62 (-0.46, -0.35%): does not beat, significantly worse (DM z -2.92) | 160.88 vs 160.32 (-0.57, -0.35%): does not beat, significantly worse (DM z -2.67) | 186.16 vs 185.74 (-0.42, -0.23%): does not beat, noise (DM z -1.78) |
| zero_delta | delta/mae | 70.66 vs 70.44 (-0.22, -0.31%): does not beat, significantly worse (DM z -2.92) | 86.31 vs 86.07 (-0.24, -0.28%): does not beat, significantly worse (DM z -2.45) | 100.21 vs 100.08 (-0.13, -0.13%): does not beat, noise (DM z -1.13) |
| mean_delta | delta/rmse | 133.08 vs 132.88 (-0.20, -0.15%): does not beat, noise (DM z -1.58) | 160.88 vs 160.80 (-0.08, -0.05%): does not beat, noise (DM z -0.51) | 186.16 vs 186.49 (+0.33, +0.17%): beats, noise (DM z +1.69) |
| mean_delta | delta/mae | 70.66 vs 70.68 (+0.03, +0.04%): beats, noise (DM z +0.31) | 86.31 vs 86.42 (+0.11, +0.13%): beats, noise (DM z +0.80) | 100.21 vs 100.60 (+0.39, +0.38%): beats (DM z +2.08) |
| const_var | variance/crps | 53.31 vs 62.57 (+9.26, +14.80%): beats (DM z +27.89) | 65.29 vs 76.32 (+11.03, +14.45%): beats (DM z +22.95) | 76.10 vs 88.50 (+12.40, +14.01%): beats (DM z +20.45) |
| const_var | variance/nll | 5.8320 vs 6.3116 (+0.4796): beats (DM z +16.20) | 6.0680 vs 6.5037 (+0.4357): beats (DM z +12.50) | 6.2537 vs 6.6512 (+0.3975): beats (DM z +12.35) |
| const_var | variance/pit_ks | 0.0888 vs 0.1940 (+0.1052): beats (boot z +15.01) | 0.0901 vs 0.1981 (+0.1080): beats (boot z +16.70) | 0.1043 vs 0.2031 (+0.0988): beats (boot z +16.63) |
| const_var | variance/corr_var_err2_spearman | 0.5857 vs 0.0000 (+0.5857): beats (boot z +24.79) | 0.5715 vs 0.0000 (+0.5715): beats (boot z +23.12) | 0.5870 vs 0.0000 (+0.5870): beats (boot z +24.52) |

## Backtest (costs included)

- n_trades: 547
- total_return: -0.1296
- sharpe_net: -13.8056
- sharpe_gross: -13.8056
- sortino: -18.4299
- max_drawdown: 0.1755
- hit_rate: 0.5229
- hit_rate_gross: 0.5229
- profit_factor: 0.7265
- avg_hold_bars: 12.1389
- exposure: 0.4472
- turnover: 1037.5501
- fees_paid: 0.0000
- traded_notional: 10376923.9236
- breakeven_cost_bps: -2.4976
- gross_edge_per_trade_bps: -2.5088
- costs_paid: 0.0000
- gross_pnl: -1295.8476
- net_pnl: -1295.8476

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 280.6863, indicator 197.1733 (clip 20).
Clipped steps over the run: main 29.0000, indicator 40.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.7030 / 8.1759 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3754.0000 / 3966.0000 / 4150.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1243 / 2.1050 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3704.0000 / 3953.0000 / 4090.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.2357 / 5.5323 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3730.0000 / 3961.0000 / 4105.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.8045 / 10.5964 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4493.0000 / 4780.0000 / 4958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.1360 / 20.9994 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3671.0000 / 3942.0000 / 4112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.6054 / 36.8738 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3718.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 24.5868 / 44.1680 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3847.0000 / 4129.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 14.6227 / 33.7372 | 0.0000 / 6.0000 | 0.0% / 14.0% | 0.0000 | 3651.0000 / 3964.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 34.7486 / 179.6363 | 3.0000 / 6.0000 | 7.0% / 14.0% | 0.0000 | 3725.0000 / 4010.0000 / 4119.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 280.6863 / 197.1733 | 5.0000 / 6.0000 | 11.6% / 14.0% | 0.0000 | 3715.0000 / 3986.0000 / 4147.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 38.1149 / 109.9899 | 4.0000 / 7.0000 | 9.3% / 16.3% | 0.0000 | 3671.0000 / 3927.0000 / 4063.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 104.9644 / 180.7183 | 15.0000 / 10.0000 | 34.9% / 23.3% | 0.0000 | 3725.0000 / 4012.0000 / 4138.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.814 (corr skip/tower=-0.015), h1=0.695 (corr skip/tower=0.167), h2=0.610 (corr skip/tower=0.108).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2899, long_above 0.5407, short_below 0.4570, median 0.4942. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -12.96% | -13.81 | +17.55% | 547 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.86% .. +9.84%) | +0.41% | +0.46 | | |

The random null enters at the strategy's rate (0.0666 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 0% of its seeds on net return, 0% on net Sharpe and 0% on gross return.
