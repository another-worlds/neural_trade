# Evaluation report - dev split - run `20261127T195304Z-e3f02624-6ee519d9-no_skip__f-8__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11552 | 12297 | 12730 |
| n_eff of the scored moves (n scored // bars ahead) | 1155 | 819 | 636 |
| true up-rate | 0.4973 | 0.4911 | 0.4885 |
| calls up (predicted up-rate) | 0.6725 | 0.5248 | 0.4907 |
| accuracy | 0.5062 | 0.5393 | 0.5324 |
| balanced accuracy | 0.5072 | 0.5398 | 0.5322 |
| precision (up) | 0.5026 | 0.5290 | 0.5212 |
| recall / sensitivity (up) | 0.6797 | 0.5653 | 0.5236 |
| specificity (down) | 0.3346 | 0.5142 | 0.5407 |
| F1 (up) | 0.5779 | 0.5465 | 0.5224 |
| MCC | 0.0153 | 0.0796 | 0.0643 |
| AUC | 0.5119 | 0.5578 | 0.5459 |
| Brier | 0.2500 | 0.2479 | 0.2487 |
| ECE (positive class) | 0.0040 | 0.0155 | 0.0123 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0027 | 0.0089 | 0.0115 |
| TP / FP / TN / FN | 3905 / 3864 / 1943 / 1840 | 3414 / 3040 / 3218 / 2625 | 3256 / 2991 / 3521 / 2962 |
| Gaussian readout: calls up | 0.4439 | 0.5205 | 0.5867 |
| Gaussian readout: MCC | 0.0804 | 0.0799 | 0.0644 |
| Gaussian readout: AUC | 0.5574 | 0.5598 | 0.5551 |
| Gaussian readout: Brier | 0.2497 | 0.2498 | 0.2498 |
| Gaussian readout: ECE | 0.0373 | 0.0383 | 0.0278 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 184.58 | 227.31 | 261.06 |
| RMSE ($), raw heads | 184.53 | 227.98 | 261.80 |
| RMSE ($), zero prediction | 184.65 | 227.35 | 261.14 |
| MAE ($), served | 127.32 | 158.44 | 183.09 |
| MAE ($), raw heads | 127.02 | 158.53 | 183.64 |
| MAE ($), zero prediction | 127.43 | 158.51 | 183.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0008 | 0.0004 | 0.0006 |
| skill vs zero, raw heads | 0.0014 | -0.0055 | -0.0051 |
| EV, served | 0.0008 | 0.0003 | 0.0005 |
| EV, raw heads | 0.0013 | -0.0060 | -0.0055 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0528 | 0.0524 | 0.0550 |
| corr, Spearman, raw heads | 0.0743 | 0.0791 | 0.0800 |
| mean predicted ($), served | 0.03 | 0.11 | 0.35 |
| mean predicted ($), raw heads | 0.29 | 4.62 | 10.56 |
| mean realised ($) | 3.45 | 5.16 | 6.84 |
| share predicted up, raw heads | 0.4380 | 0.5171 | 0.5857 |
| share realised up | 0.4965 | 0.4920 | 0.4878 |
| shrink beta (served = beta x raw, fit on cal) | 0.0881 | 0.0229 | 0.0333 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 96.59 | 119.27 | 136.86 |
| CRPSS vs constant variance | -0.0052 | -0.0027 | -0.0003 |
| NLL | 6.6121 | 6.8307 | 6.9718 |
| PIT KS | 0.0766 | 0.0705 | 0.0623 |
| var / err^2 Spearman | 0.2169 | 0.2137 | 0.2033 |
| coverage of the 90% interval | 0.8879 | 0.8886 | 0.8903 |
| width of the 90% interval ($) | 542.81 | 675.71 | 786.15 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0184 | [-0.0519, 0.0106] | NOISE |
| h1 | 0.0466 | [0.0165, 0.0801] | WORKS |
| h2 | 0.0530 | [0.0158, 0.0899] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.088 / h1 0.023 / h2 0.033) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8338 | 0.1811 | 0.5997 |
| abs(d h1) <= abs(d h2) | 0.6979 | 0.8597 | 0.5743 |
| full chain h0 <= h1 <= h2 | 0.5812 | 0.1617 | 0.3095 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5282 | 0.8577 | 0.8486 | 0.4376 |
| expected if the two signs were independent | 0.4781 | 0.5009 | 0.4988 | 0.2235 |

- P(up) unanimity (all three horizons call the same side): 0.5161

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0153 vs 0.0282 (-0.0130): does not beat, noise (boot z -0.56) | 0.0796 vs 0.0353 (+0.0444): beats, noise (boot z +1.96) | 0.0643 vs 0.0433 (+0.0210): beats, noise (boot z +0.78) |
| logreg_lags | direction/auc | 0.5119 vs 0.5321 (-0.0202): does not beat, noise (boot z -1.36) | 0.5578 vs 0.5466 (+0.0112): beats, noise (boot z +0.88) | 0.5459 vs 0.5469 (-0.0010): does not beat, noise (boot z -0.07) |
| logreg_lags | direction/brier | 0.2500 vs 0.2514 (+0.0015): beats, noise (DM z +0.94) | 0.2479 vs 0.2513 (+0.0033): beats, noise (DM z +1.82) | 0.2487 vs 0.2520 (+0.0033): beats, noise (DM z +1.44) |
| logreg_lags | direction/ece_pos | 0.0040 vs 0.0370 (+0.0329): beats (boot z +3.10) | 0.0155 vs 0.0428 (+0.0273): beats (boot z +2.21) | 0.0123 vs 0.0529 (+0.0406): beats (boot z +3.32) |
| logreg_lags | direction/acc | 0.5062 vs 0.5127 (-0.0065): does not beat, noise (DM z -0.59) | 0.5393 vs 0.5131 (+0.0263): beats (DM z +2.21) | 0.5324 vs 0.5145 (+0.0178): beats, noise (DM z +1.16) |
| logreg_lags | direction/bal_acc | 0.5072 vs 0.5135 (-0.0063): does not beat, noise (boot z -0.58) | 0.5398 vs 0.5164 (+0.0234): beats (boot z +2.14) | 0.5322 vs 0.5195 (+0.0126): beats, noise (boot z +0.98) |
| class_prior | direction/mcc | 0.0153 vs 0.0000 (+0.0153): beats, noise (boot z +0.71) | 0.0796 vs 0.0000 (+0.0796): beats (boot z +3.50) | 0.0643 vs 0.0000 (+0.0643): beats (boot z +2.68) |
| class_prior | direction/auc | 0.5119 vs 0.5000 (+0.0119): beats, noise (boot z +0.87) | 0.5578 vs 0.5000 (+0.0578): beats (boot z +3.99) | 0.5459 vs 0.5000 (+0.0459): beats (boot z +2.91) |
| class_prior | direction/brier | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.85) | 0.2479 vs 0.2506 (+0.0027): beats (DM z +3.32) | 0.2487 vs 0.2508 (+0.0021): beats (DM z +2.15) |
| class_prior | direction/ece_pos | 0.0040 vs 0.0132 (+0.0092): beats, noise (boot z +1.07) | 0.0155 vs 0.0260 (+0.0104): beats, noise (boot z +1.00) | 0.0123 vs 0.0302 (+0.0179): beats, noise (boot z +1.45) |
| class_prior | direction/acc | 0.5062 vs 0.4973 (+0.0089): beats, noise (DM z +0.75) | 0.5393 vs 0.4911 (+0.0482): beats (DM z +2.73) | 0.5324 vs 0.4885 (+0.0439): beats (DM z +2.17) |
| class_prior | direction/bal_acc | 0.5072 vs 0.5000 (+0.0072): beats, noise (boot z +0.71) | 0.5398 vs 0.5000 (+0.0398): beats (boot z +3.50) | 0.5322 vs 0.5000 (+0.0322): beats (boot z +2.68) |
| zero_delta | delta/rmse | 184.58 vs 184.65 (+0.07, +0.04%): beats (DM z +2.43) | 227.31 vs 227.35 (+0.04, +0.02%): beats (DM z +2.22) | 261.06 vs 261.14 (+0.08, +0.03%): beats (DM z +2.15) |
| zero_delta | delta/mae | 127.32 vs 127.43 (+0.11, +0.09%): beats (DM z +4.41) | 158.44 vs 158.51 (+0.07, +0.04%): beats (DM z +3.99) | 183.09 vs 183.19 (+0.10, +0.05%): beats (DM z +3.08) |
| mean_delta | delta/rmse | 184.58 vs 184.63 (+0.05, +0.03%): beats, noise (DM z +0.77) | 227.31 vs 227.30 (-0.01, -0.00%): does not beat, noise (DM z -0.09) | 261.06 vs 261.06 (+0.00, +0.00%): beats, noise (DM z +0.01) |
| mean_delta | delta/mae | 127.32 vs 127.46 (+0.14, +0.11%): beats (DM z +2.94) | 158.44 vs 158.58 (+0.14, +0.09%): beats, noise (DM z +1.86) | 183.09 vs 183.33 (+0.24, +0.13%): beats (DM z +2.22) |
| const_var | variance/crps | 96.59 vs 96.09 (-0.50, -0.52%): does not beat, noise (DM z -1.26) | 119.27 vs 118.96 (-0.32, -0.27%): does not beat, noise (DM z -0.57) | 136.86 vs 136.82 (-0.04, -0.03%): does not beat, noise (DM z -0.07) |
| const_var | variance/nll | 6.6121 vs 6.7308 (+0.1187): beats (DM z +3.91) | 6.8307 vs 6.9427 (+0.1120): beats (DM z +3.12) | 6.9718 vs 7.0764 (+0.1046): beats (DM z +2.79) |
| const_var | variance/pit_ks | 0.0766 vs 0.0327 (-0.0439): does not beat, significantly worse (boot z -5.44) | 0.0705 vs 0.0368 (-0.0337): does not beat, significantly worse (boot z -3.16) | 0.0623 vs 0.0354 (-0.0269): does not beat, significantly worse (boot z -2.62) |
| const_var | variance/corr_var_err2_spearman | 0.2169 vs 0.0000 (+0.2169): beats (boot z +8.41) | 0.2137 vs 0.0000 (+0.2137): beats (boot z +7.71) | 0.2033 vs 0.0000 (+0.2033): beats (boot z +6.75) |

## Backtest (costs included)

- n_trades: 440
- total_return: -0.0011
- sharpe_net: 0.0422
- sharpe_gross: 0.0422
- sortino: 0.0587
- max_drawdown: 0.0610
- hit_rate: 0.5614
- hit_rate_gross: 0.5614
- profit_factor: 0.9973
- avg_hold_bars: 12.7318
- exposure: 0.3773
- turnover: 881.7768
- fees_paid: 0.0000
- traded_notional: 8817779.8440
- breakeven_cost_bps: -0.0247
- gross_edge_per_trade_bps: 0.0059
- costs_paid: 0.0000
- gross_pnl: -10.9031
- net_pnl: -10.9031

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 4360.4087, indicator 11951.7363 (clip 20).
Clipped steps over the run: main 51.0000, indicator 67.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 34.9767 / 22.7682 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3009.0000 / 3311.0000 / 3542.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.8720 / 23.0095 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2981.0000 / 3327.0000 / 3512.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.7041 / 21.3152 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2943.0000 / 3361.0000 / 3538.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 79.4590 / 332.3756 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3607.0000 / 4005.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 19.0449 / 75.2572 | 0.0000 / 5.0000 | 0.0% / 11.6% | 0.0000 | 2977.0000 / 3320.0000 / 3567.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 84.1852 / 3056.3704 | 1.0000 / 7.0000 | 2.3% / 16.3% | 0.0000 | 3039.0000 / 3338.0000 / 3528.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 36.4933 / 757.3729 | 6.0000 / 10.0000 | 14.0% / 23.3% | 0.0000 | 3077.0000 / 3459.0000 / 3652.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 114.4682 / 154.5541 | 8.0000 / 11.0000 | 18.6% / 25.6% | 0.0000 | 3014.0000 / 3357.0000 / 3581.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 4360.4087 / 11951.7363 | 14.0000 / 13.0000 | 32.6% / 30.2% | 0.0000 | 2999.0000 / 3317.0000 / 3516.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 165.5494 / 362.9433 | 20.0000 / 15.0000 | 46.5% / 34.9% | 0.0000 | 2999.0000 / 3349.0000 / 3559.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-28T02:18:00 .. 2026-03-10T09:48:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.593, long_above 0.5192, short_below 0.4780, median 0.4976. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.11% | +0.04 | +6.10% | 440 |
| buy and hold | +7.70% | +4.57 | +11.31% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.19% .. +12.86%) | +0.77% | +0.67 | | |

The random null enters at the strategy's rate (0.0476 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 49% of its seeds on net return, 49% on net Sharpe and 49% on gross return.
