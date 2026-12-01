# Evaluation report - dev split - run `20261201T213237Z-006d0d20-9c3fbf4e-hygiene__f-6__s1-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8416 | 9439 | 10135 |
| n_eff of the scored moves (n scored // bars ahead) | 841 | 629 | 506 |
| true up-rate | 0.4958 | 0.4925 | 0.4926 |
| calls up (predicted up-rate) | 0.3666 | 0.3812 | 0.3501 |
| accuracy | 0.5147 | 0.5179 | 0.5166 |
| balanced accuracy | 0.5136 | 0.5161 | 0.5144 |
| precision (up) | 0.5144 | 0.5136 | 0.5132 |
| recall / sensitivity (up) | 0.3803 | 0.3975 | 0.3647 |
| specificity (down) | 0.6469 | 0.6347 | 0.6641 |
| F1 (up) | 0.4373 | 0.4482 | 0.4264 |
| MCC | 0.0283 | 0.0331 | 0.0302 |
| AUC | 0.5287 | 0.5244 | 0.5298 |
| Brier | 0.2493 | 0.2496 | 0.2495 |
| ECE (positive class) | 0.0015 | 0.0051 | 0.0056 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0042 | 0.0075 | 0.0074 |
| TP / FP / TN / FN | 1587 / 1498 / 2745 / 2586 | 1848 / 1750 / 3040 / 2801 | 1821 / 1727 / 3415 / 3172 |
| Gaussian readout: calls up | 0.2868 | 0.4524 | 0.3788 |
| Gaussian readout: MCC | 0.0037 | 0.0425 | 0.0235 |
| Gaussian readout: AUC | 0.4944 | 0.5215 | 0.5189 |
| Gaussian readout: Brier | 0.2502 | 0.2498 | 0.2499 |
| Gaussian readout: ECE | 0.0041 | 0.0134 | 0.0107 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 102.26 | 124.16 | 141.52 |
| RMSE ($), raw heads | 103.43 | 125.87 | 145.94 |
| RMSE ($), zero prediction | 102.23 | 124.13 | 141.53 |
| MAE ($), served | 67.04 | 82.29 | 95.11 |
| MAE ($), raw heads | 68.13 | 83.73 | 98.80 |
| MAE ($), zero prediction | 67.02 | 82.29 | 95.11 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0007 | -0.0005 | 0.0000 |
| skill vs zero, raw heads | -0.0237 | -0.0282 | -0.0634 |
| EV, served | -0.0009 | -0.0005 | -0.0001 |
| EV, raw heads | -0.0226 | -0.0282 | -0.0637 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0253 | -0.0009 | -0.0029 |
| corr, Spearman, raw heads | -0.0027 | 0.0169 | 0.0176 |
| mean predicted ($), served | -0.68 | 0.01 | -0.20 |
| mean predicted ($), raw heads | -6.20 | 0.08 | -8.16 |
| mean realised ($) | -2.19 | -3.30 | -4.34 |
| share predicted up, raw heads | 0.2553 | 0.4316 | 0.3509 |
| share realised up | 0.4918 | 0.4926 | 0.4983 |
| shrink beta (served = beta x raw, fit on cal) | 0.1100 | 0.1230 | 0.0247 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 49.89 | 61.30 | 70.59 |
| CRPSS vs constant variance | 0.1050 | 0.0995 | 0.0972 |
| NLL | 5.9002 | 6.1136 | 6.2657 |
| PIT KS | 0.0542 | 0.0606 | 0.0616 |
| var / err^2 Spearman | 0.3016 | 0.2913 | 0.2895 |
| coverage of the 90% interval | 0.8964 | 0.8922 | 0.8894 |
| width of the 90% interval ($) | 301.83 | 367.34 | 418.47 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0462 | [0.0078, 0.0865] | WORKS |
| h1 | 0.0252 | [-0.0204, 0.0714] | NOISE |
| h2 | 0.0525 | [0.0017, 0.1022] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.110 / h1 0.123 / h2 0.025) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5695 | 0.6122 | 0.6010 |
| abs(d h1) <= abs(d h2) | 0.7736 | 0.1079 | 0.5814 |
| full chain h0 <= h1 <= h2 | 0.3994 | 0.0116 | 0.3140 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7431 | 0.7980 | 0.8441 | 0.6044 |
| expected if the two signs were independent | 0.5817 | 0.5210 | 0.5550 | 0.3721 |

- P(up) unanimity (all three horizons call the same side): 0.8669

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0283 vs 0.0487 (-0.0204): does not beat, noise (boot z -1.49) | 0.0331 vs 0.0355 (-0.0024): does not beat, noise (boot z -0.14) | 0.0302 vs 0.0510 (-0.0208): does not beat, noise (boot z -1.29) |
| logreg_lags | direction/auc | 0.5287 vs 0.5319 (-0.0032): does not beat, noise (boot z -1.41) | 0.5244 vs 0.5258 (-0.0014): does not beat, noise (boot z -0.20) | 0.5298 vs 0.5346 (-0.0047): does not beat, noise (boot z -0.80) |
| logreg_lags | direction/brier | 0.2493 vs 0.2491 (-0.0002): does not beat, noise (DM z -0.58) | 0.2496 vs 0.2495 (-0.0001): does not beat, noise (DM z -0.22) | 0.2495 vs 0.2492 (-0.0003): does not beat, noise (DM z -0.51) |
| logreg_lags | direction/ece_pos | 0.0015 vs 0.0054 (+0.0039): beats, noise (boot z +0.78) | 0.0051 vs 0.0077 (+0.0026): beats, noise (boot z +0.40) | 0.0056 vs 0.0084 (+0.0029): beats, noise (boot z +0.54) |
| logreg_lags | direction/acc | 0.5147 vs 0.5245 (-0.0097): does not beat, noise (DM z -1.32) | 0.5179 vs 0.5186 (-0.0007): does not beat, noise (DM z -0.09) | 0.5166 vs 0.5262 (-0.0096): does not beat, noise (DM z -1.14) |
| logreg_lags | direction/bal_acc | 0.5136 vs 0.5243 (-0.0107): does not beat, noise (boot z -1.58) | 0.5161 vs 0.5176 (-0.0015): does not beat, noise (boot z -0.18) | 0.5144 vs 0.5254 (-0.0109): does not beat, noise (boot z -1.39) |
| class_prior | direction/mcc | 0.0283 vs 0.0000 (+0.0283): beats, noise (boot z +1.14) | 0.0331 vs 0.0000 (+0.0331): beats, noise (boot z +1.29) | 0.0302 vs 0.0000 (+0.0302): beats, noise (boot z +1.06) |
| class_prior | direction/auc | 0.5287 vs 0.5000 (+0.0287): beats, noise (boot z +1.96) | 0.5244 vs 0.5000 (+0.0244): beats, noise (boot z +1.52) | 0.5298 vs 0.5000 (+0.0298): beats, noise (boot z +1.72) |
| class_prior | direction/brier | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +1.40) | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.83) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.10) |
| class_prior | direction/ece_pos | 0.0015 vs 0.0014 (-0.0001): does not beat, noise (boot z -0.02) | 0.0051 vs 0.0054 (+0.0003): beats, noise (boot z +0.05) | 0.0056 vs 0.0085 (+0.0029): beats, noise (boot z +0.39) |
| class_prior | direction/acc | 0.5147 vs 0.5042 (+0.0106): beats, noise (DM z +0.66) | 0.5179 vs 0.5075 (+0.0104): beats, noise (DM z +0.58) | 0.5166 vs 0.4926 (+0.0240): beats, noise (DM z +0.88) |
| class_prior | direction/bal_acc | 0.5136 vs 0.5000 (+0.0136): beats, noise (boot z +1.14) | 0.5161 vs 0.5000 (+0.0161): beats, noise (boot z +1.29) | 0.5144 vs 0.5000 (+0.0144): beats, noise (boot z +1.06) |
| zero_delta | delta/rmse | 102.26 vs 102.23 (-0.03, -0.03%): does not beat, noise (DM z -0.81) | 124.16 vs 124.13 (-0.03, -0.02%): does not beat, noise (DM z -0.34) | 141.52 vs 141.53 (+0.00, +0.00%): beats, noise (DM z +0.02) |
| zero_delta | delta/mae | 67.04 vs 67.02 (-0.02, -0.02%): does not beat, noise (DM z -0.52) | 82.29 vs 82.29 (-0.00, -0.00%): does not beat, noise (DM z -0.00) | 95.11 vs 95.11 (+0.00, +0.00%): beats, noise (DM z +0.20) |
| mean_delta | delta/rmse | 102.26 vs 102.24 (-0.03, -0.02%): does not beat, noise (DM z -0.55) | 124.16 vs 124.15 (-0.01, -0.01%): does not beat, noise (DM z -0.14) | 141.52 vs 141.55 (+0.03, +0.02%): beats, noise (DM z +0.56) |
| mean_delta | delta/mae | 67.04 vs 67.03 (-0.01, -0.01%): does not beat, noise (DM z -0.25) | 82.29 vs 82.30 (+0.01, +0.01%): beats, noise (DM z +0.18) | 95.11 vs 95.12 (+0.01, +0.01%): beats, noise (DM z +0.30) |
| const_var | variance/crps | 49.89 vs 55.74 (+5.85, +10.50%): beats (DM z +23.72) | 61.30 vs 68.08 (+6.77, +9.95%): beats (DM z +18.28) | 70.59 vs 78.19 (+7.60, +9.72%): beats (DM z +15.56) |
| const_var | variance/nll | 5.9002 vs 6.1318 (+0.2317): beats (DM z +10.04) | 6.1136 vs 6.3275 (+0.2139): beats (DM z +7.94) | 6.2657 vs 6.4611 (+0.1953): beats (DM z +6.09) |
| const_var | variance/pit_ks | 0.0542 vs 0.1567 (+0.1025): beats (boot z +16.94) | 0.0606 vs 0.1561 (+0.0955): beats (boot z +17.40) | 0.0616 vs 0.1556 (+0.0940): beats (boot z +17.15) |
| const_var | variance/corr_var_err2_spearman | 0.3016 vs 0.0000 (+0.3016): beats (boot z +11.80) | 0.2913 vs 0.0000 (+0.2913): beats (boot z +10.29) | 0.2895 vs 0.0000 (+0.2895): beats (boot z +9.48) |

## Backtest (costs included)

- n_trades: 301
- total_return: 0.0495
- sharpe_net: 7.7805
- sharpe_gross: 7.7805
- sortino: 10.9609
- max_drawdown: 0.0196
- hit_rate: 0.5615
- hit_rate_gross: 0.5615
- profit_factor: 1.2141
- avg_hold_bars: 13.0498
- exposure: 0.2646
- turnover: 614.4530
- fees_paid: 0.0000
- traded_notional: 6144827.7215
- breakeven_cost_bps: 1.6106
- gross_edge_per_trade_bps: 1.6290
- costs_paid: 0.0000
- gross_pnl: 494.8530
- net_pnl: 494.8530

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 43.1331, indicator 408.7628 (clip 20).
Clipped steps over the run: main 6.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 13.8441 / 23.5441 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3593.0000 / 3875.0000 / 4028.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0294 / 0.7412 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3551.0000 / 3862.0000 / 4001.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.7963 / 5.5185 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3513.0000 / 3803.0000 / 4050.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.2941 / 3.1653 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4310.0000 / 4611.0000 / 4842.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.0893 / 21.6433 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3577.0000 / 3856.0000 / 4059.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.0155 / 62.3576 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3556.0000 / 3814.0000 / 4006.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 43.1331 / 111.6636 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3734.0000 / 3985.0000 / 4209.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 38.7026 / 408.7628 | 3.0000 / 6.0000 | 7.0% / 14.0% | 0.0000 | 3566.0000 / 3843.0000 / 4044.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 25.8733 / 35.8097 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3590.0000 / 3850.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.933 (corr skip/tower=0.179), h1=0.673 (corr skip/tower=0.499), h2=0.684 (corr skip/tower=0.452).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-21T14:26:00 .. 2026-05-31T21:56:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4012, long_above 0.5134, short_below 0.4787, median 0.4949. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.95% | +7.78 | +1.96% | 301 |
| buy and hold | -3.96% | -4.43 | +7.03% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.32% .. +4.20%) | -0.22% | -0.47 | | |

The random null enters at the strategy's rate (0.0276 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 96% of its seeds on net return, 92% on net Sharpe and 96% on gross return.
