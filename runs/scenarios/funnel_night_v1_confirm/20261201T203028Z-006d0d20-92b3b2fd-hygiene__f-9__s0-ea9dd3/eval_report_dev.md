# Evaluation report - dev split - run `20261201T203028Z-006d0d20-92b3b2fd-hygiene__f-9__s0-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10777 | 11541 | 11943 |
| n_eff of the scored moves (n scored // bars ahead) | 1077 | 769 | 597 |
| true up-rate | 0.4981 | 0.5011 | 0.5020 |
| calls up (predicted up-rate) | 0.7051 | 0.7176 | 0.6431 |
| accuracy | 0.5222 | 0.5275 | 0.5306 |
| balanced accuracy | 0.5230 | 0.5270 | 0.5300 |
| precision (up) | 0.5144 | 0.5199 | 0.5253 |
| recall / sensitivity (up) | 0.7282 | 0.7446 | 0.6731 |
| specificity (down) | 0.3178 | 0.3095 | 0.3870 |
| F1 (up) | 0.6029 | 0.6123 | 0.5901 |
| MCC | 0.0504 | 0.0601 | 0.0627 |
| AUC | 0.5427 | 0.5464 | 0.5419 |
| Brier | 0.2491 | 0.2489 | 0.2488 |
| ECE (positive class) | 0.0090 | 0.0105 | 0.0110 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0019 | 0.0011 | 0.0020 |
| TP / FP / TN / FN | 3909 / 3690 / 1719 / 1459 | 4306 / 3976 / 1782 / 1477 | 4035 / 3646 / 2302 / 1960 |
| Gaussian readout: calls up | 0.3095 | 0.3543 | 0.3087 |
| Gaussian readout: MCC | 0.0393 | 0.0594 | 0.0570 |
| Gaussian readout: AUC | 0.5303 | 0.5361 | 0.5302 |
| Gaussian readout: Brier | 0.2496 | 0.2496 | 0.2496 |
| Gaussian readout: ECE | 0.0118 | 0.0224 | 0.0122 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.36 | 177.05 | 203.65 |
| RMSE ($), raw heads | 146.09 | 179.51 | 207.28 |
| RMSE ($), zero prediction | 145.45 | 177.09 | 203.56 |
| MAE ($), served | 98.15 | 119.78 | 137.81 |
| MAE ($), raw heads | 98.61 | 121.46 | 140.42 |
| MAE ($), zero prediction | 98.27 | 119.90 | 137.99 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0011 | 0.0005 | -0.0009 |
| skill vs zero, raw heads | -0.0089 | -0.0275 | -0.0369 |
| EV, served | 0.0011 | 0.0004 | -0.0011 |
| EV, raw heads | -0.0071 | -0.0248 | -0.0320 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0373 | 0.0192 | 0.0088 |
| corr, Spearman, raw heads | 0.0442 | 0.0450 | 0.0419 |
| mean predicted ($), served | -1.12 | -0.99 | -3.95 |
| mean predicted ($), raw heads | -7.64 | -11.58 | -17.43 |
| mean realised ($) | -1.38 | -2.11 | -2.81 |
| share predicted up, raw heads | 0.2938 | 0.3363 | 0.2990 |
| share realised up | 0.5010 | 0.5003 | 0.5092 |
| shrink beta (served = beta x raw, fit on cal) | 0.1463 | 0.0855 | 0.2268 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 73.15 | 88.91 | 102.49 |
| CRPSS vs constant variance | 0.0332 | 0.0343 | 0.0346 |
| NLL | 6.2974 | 6.5326 | 6.6950 |
| PIT KS | 0.0708 | 0.0586 | 0.0614 |
| var / err^2 Spearman | 0.3583 | 0.3392 | 0.3304 |
| coverage of the 90% interval | 0.9098 | 0.9104 | 0.9056 |
| width of the 90% interval ($) | 459.08 | 565.73 | 654.24 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0384 | [0.0057, 0.0712] | WORKS |
| h1 | 0.0355 | [-0.0054, 0.0806] | NOISE |
| h2 | 0.0328 | [-0.0067, 0.0797] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.146 / h1 0.085 / h2 0.227) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7855 | 0.4610 | 0.5938 |
| abs(d h1) <= abs(d h2) | 0.6933 | 0.9226 | 0.5682 |
| full chain h0 <= h1 <= h2 | 0.5122 | 0.4097 | 0.3015 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5202 | 0.5450 | 0.6137 | 0.4082 |
| expected if the two signs were independent | 0.4061 | 0.4226 | 0.4380 | 0.2777 |

- P(up) unanimity (all three horizons call the same side): 0.8562

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0504 vs 0.0500 (+0.0004): beats, noise (boot z +0.05) | 0.0601 vs 0.0579 (+0.0022): beats, noise (boot z +0.25) | 0.0627 vs 0.0419 (+0.0208): beats, noise (boot z +1.75) |
| logreg_lags | direction/auc | 0.5427 vs 0.5361 (+0.0066): beats, noise (boot z +1.65) | 0.5464 vs 0.5365 (+0.0099): beats, noise (boot z +1.82) | 0.5419 vs 0.5335 (+0.0084): beats, noise (boot z +1.32) |
| logreg_lags | direction/brier | 0.2491 vs 0.2491 (+0.0000): beats, noise (DM z +0.01) | 0.2489 vs 0.2492 (+0.0003): beats, noise (DM z +0.65) | 0.2488 vs 0.2493 (+0.0005): beats, noise (DM z +0.88) |
| logreg_lags | direction/ece_pos | 0.0090 vs 0.0101 (+0.0011): beats, noise (boot z +0.17) | 0.0105 vs 0.0122 (+0.0017): beats, noise (boot z +0.23) | 0.0110 vs 0.0123 (+0.0012): beats, noise (boot z +0.11) |
| logreg_lags | direction/acc | 0.5222 vs 0.5234 (-0.0012): does not beat, noise (DM z -0.30) | 0.5275 vs 0.5270 (+0.0005): beats, noise (DM z +0.13) | 0.5306 vs 0.5201 (+0.0105): beats, noise (DM z +1.77) |
| logreg_lags | direction/bal_acc | 0.5230 vs 0.5240 (-0.0010): does not beat, noise (boot z -0.27) | 0.5270 vs 0.5266 (+0.0005): beats, noise (boot z +0.12) | 0.5300 vs 0.5194 (+0.0106): beats, noise (boot z +1.88) |
| class_prior | direction/mcc | 0.0504 vs 0.0000 (+0.0504): beats (boot z +2.50) | 0.0601 vs 0.0000 (+0.0601): beats (boot z +2.36) | 0.0627 vs 0.0000 (+0.0627): beats (boot z +2.28) |
| class_prior | direction/auc | 0.5427 vs 0.5000 (+0.0427): beats (boot z +3.28) | 0.5464 vs 0.5000 (+0.0464): beats (boot z +2.84) | 0.5419 vs 0.5000 (+0.0419): beats (boot z +2.40) |
| class_prior | direction/brier | 0.2491 vs 0.2501 (+0.0010): beats (DM z +2.82) | 0.2489 vs 0.2502 (+0.0013): beats (DM z +2.26) | 0.2488 vs 0.2502 (+0.0013): beats, noise (DM z +1.77) |
| class_prior | direction/ece_pos | 0.0090 vs 0.0107 (+0.0018): beats, noise (boot z +0.22) | 0.0105 vs 0.0127 (+0.0022): beats, noise (boot z +0.21) | 0.0110 vs 0.0126 (+0.0016): beats, noise (boot z +0.13) |
| class_prior | direction/acc | 0.5222 vs 0.4981 (+0.0241): beats (DM z +2.11) | 0.5275 vs 0.5011 (+0.0264): beats, noise (DM z +1.94) | 0.5306 vs 0.5020 (+0.0286): beats, noise (DM z +1.72) |
| class_prior | direction/bal_acc | 0.5230 vs 0.5000 (+0.0230): beats (boot z +2.51) | 0.5270 vs 0.5000 (+0.0270): beats (boot z +2.37) | 0.5300 vs 0.5000 (+0.0300): beats (boot z +2.28) |
| zero_delta | delta/rmse | 145.36 vs 145.45 (+0.08, +0.06%): beats, noise (DM z +1.07) | 177.05 vs 177.09 (+0.04, +0.02%): beats, noise (DM z +0.50) | 203.65 vs 203.56 (-0.09, -0.05%): does not beat, noise (DM z -0.28) |
| zero_delta | delta/mae | 98.15 vs 98.27 (+0.12, +0.12%): beats (DM z +2.24) | 119.78 vs 119.90 (+0.12, +0.10%): beats (DM z +2.20) | 137.81 vs 137.99 (+0.18, +0.13%): beats, noise (DM z +0.82) |
| mean_delta | delta/rmse | 145.36 vs 145.46 (+0.09, +0.06%): beats, noise (DM z +1.08) | 177.05 vs 177.11 (+0.06, +0.03%): beats, noise (DM z +0.61) | 203.65 vs 203.59 (-0.06, -0.03%): does not beat, noise (DM z -0.17) |
| mean_delta | delta/mae | 98.15 vs 98.27 (+0.12, +0.12%): beats (DM z +1.97) | 119.78 vs 119.91 (+0.13, +0.11%): beats, noise (DM z +1.75) | 137.81 vs 137.97 (+0.16, +0.12%): beats, noise (DM z +0.66) |
| const_var | variance/crps | 73.15 vs 75.66 (+2.51, +3.32%): beats (DM z +7.95) | 88.91 vs 92.07 (+3.16, +3.43%): beats (DM z +7.02) | 102.49 vs 106.16 (+3.68, +3.46%): beats (DM z +5.93) |
| const_var | variance/nll | 6.2974 vs 6.4033 (+0.1060): beats (DM z +5.53) | 6.5326 vs 6.6017 (+0.0690): beats, noise (DM z +1.77) | 6.6950 vs 6.7425 (+0.0475): beats, noise (DM z +0.96) |
| const_var | variance/pit_ks | 0.0708 vs 0.0921 (+0.0213): beats (boot z +2.93) | 0.0586 vs 0.0974 (+0.0388): beats (boot z +4.78) | 0.0614 vs 0.0982 (+0.0369): beats (boot z +3.43) |
| const_var | variance/corr_var_err2_spearman | 0.3583 vs 0.0000 (+0.3583): beats (boot z +14.58) | 0.3392 vs 0.0000 (+0.3392): beats (boot z +13.35) | 0.3304 vs 0.0000 (+0.3304): beats (boot z +12.51) |

## Backtest (costs included)

- n_trades: 281
- total_return: 0.0297
- sharpe_net: 3.1045
- sharpe_gross: 3.1045
- sortino: 4.1837
- max_drawdown: 0.0804
- hit_rate: 0.5836
- hit_rate_gross: 0.5836
- profit_factor: 1.0830
- avg_hold_bars: 12.2064
- exposure: 0.2310
- turnover: 571.4822
- fees_paid: 0.0000
- traded_notional: 5714714.0032
- breakeven_cost_bps: 1.0379
- gross_edge_per_trade_bps: 1.0995
- costs_paid: 0.0000
- gross_pnl: 296.5785
- net_pnl: 296.5785

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 254.3903, indicator 449.5252 (clip 20).
Clipped steps over the run: main 7.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3888 / 9.6961 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3113.0000 / 3419.0000 / 3605.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.8573 / 1.5452 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3130.0000 / 3413.0000 / 3629.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.0810 / 5.2697 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3072.0000 / 3374.0000 / 3564.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.1762 / 29.0622 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3751.0000 / 4079.0000 / 4273.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.8466 / 30.3747 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3098.0000 / 3449.0000 / 3600.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 231.9905 / 449.5252 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3057.0000 / 3440.0000 / 3650.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 254.3903 / 195.1322 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3200.0000 / 3586.0000 / 3800.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 18.1910 / 79.6811 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3104.0000 / 3391.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 33.0464 / 77.9123 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3109.0000 / 3416.0000 / 3616.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.866 (corr skip/tower=0.425), h1=0.791 (corr skip/tower=0.563), h2=0.654 (corr skip/tower=0.527).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-17T18:47:00 .. 2026-02-28T02:17:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.341, long_above 0.5344, short_below 0.4738, median 0.5058. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.97% | +3.10 | +8.04% | 281 |
| buy and hold | -2.97% | -1.73 | +8.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.29% .. +5.70%) | -0.74% | -1.00 | | |

The random null enters at the strategy's rate (0.0246 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 79% of its seeds on net return, 73% on net Sharpe and 79% on gross return.
