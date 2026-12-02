# Evaluation report - dev split - run `20261201T230424Z-006d0d20-50dedc3a-hyg_noVC__f-5__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.7977 | 0.6935 | 0.6661 |
| accuracy | 0.5202 | 0.5190 | 0.5110 |
| balanced accuracy | 0.5153 | 0.5159 | 0.5084 |
| precision (up) | 0.5178 | 0.5194 | 0.5141 |
| recall / sensitivity (up) | 0.8128 | 0.7092 | 0.6743 |
| specificity (down) | 0.2179 | 0.3227 | 0.3424 |
| F1 (up) | 0.6326 | 0.5996 | 0.5834 |
| MCC | 0.0382 | 0.0345 | 0.0178 |
| AUC | 0.5245 | 0.5231 | 0.5181 |
| Brier | 0.2498 | 0.2498 | 0.2497 |
| ECE (positive class) | 0.0160 | 0.0136 | 0.0049 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 3950 / 3679 / 1025 / 910 | 3804 / 3520 / 1677 / 1560 | 3804 / 3595 / 1872 / 1837 |
| Gaussian readout: calls up | 0.7977 | 0.7817 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0147 | 0.0031 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5061 | 0.4992 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | 0.2500 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0102 | 0.0076 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7977 | 0.7817 | 0.7458 |
| Gaussian readout of the raw heads: MCC | 0.0147 | 0.0031 | 0.0187 |
| Gaussian readout of the raw heads: AUC | 0.5061 | 0.4992 | 0.4948 |
| Gaussian readout of the raw heads: Brier | 0.2521 | 0.2549 | 0.2579 |
| Gaussian readout of the raw heads: ECE | 0.0339 | 0.0517 | 0.0566 |

beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.98 | 124.01 | 143.03 |
| RMSE ($), raw heads | 102.67 | 125.40 | 146.00 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.23 | 85.07 | 98.48 |
| MAE ($), raw heads | 69.88 | 86.77 | 101.65 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0000 | -0.0000 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0136 | -0.0226 | -0.0419 |
| EV, served | -0.0000 | -0.0000 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0103 | -0.0170 | -0.0352 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0052 | -0.0120 | -0.0235 |
| corr, Spearman, raw heads | -0.0000 | -0.0112 | -0.0129 |
| mean predicted ($), served | 0.09 | 0.09 | 0.00 |
| mean predicted ($), raw heads | 6.94 | 10.91 | 13.93 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.8119 | 0.7902 | 0.7480 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.0129 | 0.0083 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.81 | 63.68 | 73.84 |
| CRPSS vs constant variance | 0.0428 | 0.0396 | 0.0366 |
| NLL | 5.9853 | 6.1808 | 6.3276 |
| PIT KS | 0.0781 | 0.0763 | 0.0774 |
| var / err^2 Spearman | 0.2502 | 0.2261 | 0.2089 |
| coverage of the 90% interval | 0.9061 | 0.9059 | 0.9049 |
| width of the 90% interval ($) | 321.51 | 397.16 | 460.24 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0305 | [-0.0145, 0.0758] | NOISE |
| h1 | 0.0290 | [-0.0100, 0.0688] | NOISE |
| h2 | 0.0301 | [-0.0142, 0.0724] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.013 / h1 0.008 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7964 | 0.5656 | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.7681 | n/a (beta = 0: served delta is 0) | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.5996 | n/a (beta = 0: served delta is 0) | 0.3134 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8024 | 0.7096 | 0.7233 | 0.6054 |
| expected if the two signs were independent | 0.6902 | 0.6138 | 0.5810 | 0.4822 |

- P(up) unanimity (all three horizons call the same side): 0.8344

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0382 vs 0.0412 (-0.0031): does not beat, noise (boot z -0.24) | 0.0345 vs 0.0409 (-0.0064): does not beat, noise (boot z -0.90) | 0.0178 vs 0.0257 (-0.0080): does not beat, noise (boot z -0.62) |
| logreg_lags | direction/auc | 0.5245 vs 0.5243 (+0.0002): beats, noise (boot z +0.05) | 0.5231 vs 0.5249 (-0.0018): does not beat, noise (boot z -0.65) | 0.5181 vs 0.5219 (-0.0038): does not beat, noise (boot z -0.82) |
| logreg_lags | direction/brier | 0.2498 vs 0.2499 (+0.0001): beats, noise (DM z +0.15) | 0.2498 vs 0.2498 (+0.0000): beats, noise (DM z +0.06) | 0.2497 vs 0.2497 (+0.0000): beats, noise (DM z +0.02) |
| logreg_lags | direction/ece_pos | 0.0160 vs 0.0063 (-0.0097): does not beat, noise (boot z -1.02) | 0.0136 vs 0.0070 (-0.0066): does not beat, noise (boot z -0.72) | 0.0049 vs 0.0098 (+0.0048): beats, noise (boot z +0.47) |
| logreg_lags | direction/acc | 0.5202 vs 0.5222 (-0.0020): does not beat, noise (DM z -0.29) | 0.5190 vs 0.5219 (-0.0029): does not beat, noise (DM z -0.89) | 0.5110 vs 0.5149 (-0.0040): does not beat, noise (DM z -0.65) |
| logreg_lags | direction/bal_acc | 0.5153 vs 0.5190 (-0.0037): does not beat, noise (boot z -0.63) | 0.5159 vs 0.5188 (-0.0029): does not beat, noise (boot z -0.89) | 0.5084 vs 0.5118 (-0.0034): does not beat, noise (boot z -0.56) |
| class_prior | direction/mcc | 0.0382 vs 0.0000 (+0.0382): beats, noise (boot z +1.74) | 0.0345 vs 0.0000 (+0.0345): beats, noise (boot z +1.45) | 0.0178 vs 0.0000 (+0.0178): beats, noise (boot z +0.70) |
| class_prior | direction/auc | 0.5245 vs 0.5000 (+0.0245): beats, noise (boot z +1.71) | 0.5231 vs 0.5000 (+0.0231): beats, noise (boot z +1.50) | 0.5181 vs 0.5000 (+0.0181): beats, noise (boot z +1.10) |
| class_prior | direction/brier | 0.2498 vs 0.2499 (+0.0001): beats, noise (DM z +0.49) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.49) | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.54) |
| class_prior | direction/ece_pos | 0.0160 vs 0.0031 (-0.0129): does not beat, noise (boot z -1.09) | 0.0136 vs 0.0036 (-0.0101): does not beat, noise (boot z -0.87) | 0.0049 vs 0.0059 (+0.0010): beats, noise (boot z +0.09) |
| class_prior | direction/acc | 0.5202 vs 0.5082 (+0.0120): beats, noise (DM z +1.13) | 0.5190 vs 0.5079 (+0.0111): beats, noise (DM z +0.76) | 0.5110 vs 0.5078 (+0.0032): beats, noise (DM z +0.19) |
| class_prior | direction/bal_acc | 0.5153 vs 0.5000 (+0.0153): beats, noise (boot z +1.75) | 0.5159 vs 0.5000 (+0.0159): beats, noise (boot z +1.45) | 0.5084 vs 0.5000 (+0.0084): beats, noise (boot z +0.70) |
| zero_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): beats, noise (DM z +0.03) | 124.01 vs 124.00 (-0.00, -0.00%): does not beat, noise (DM z -0.12) | 143.03 vs 143.03 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 69.23 vs 69.23 (+0.00, +0.00%): beats, noise (DM z +0.08) | 85.07 vs 85.06 (-0.00, -0.00%): does not beat, noise (DM z -0.58) | 98.48 vs 98.48 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): beats, noise (DM z +0.05) | 124.01 vs 124.01 (+0.00, +0.00%): beats, noise (DM z +0.04) | 143.03 vs 143.04 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| mean_delta | delta/mae | 69.23 vs 69.24 (+0.01, +0.02%): beats, noise (DM z +0.34) | 85.07 vs 85.09 (+0.02, +0.03%): beats, noise (DM z +0.28) | 98.48 vs 98.52 (+0.04, +0.04%): beats, noise (DM z +0.29) |
| const_var | variance/crps | 51.81 vs 54.13 (+2.32, +4.28%): beats (DM z +16.13) | 63.68 vs 66.30 (+2.63, +3.96%): beats (DM z +12.03) | 73.84 vs 76.64 (+2.81, +3.66%): beats (DM z +11.14) |
| const_var | variance/nll | 5.9853 vs 6.0733 (+0.0879): beats (DM z +6.21) | 6.1808 vs 6.2715 (+0.0907): beats (DM z +6.24) | 6.3276 vs 6.4138 (+0.0862): beats (DM z +6.74) |
| const_var | variance/pit_ks | 0.0781 vs 0.1130 (+0.0349): beats (boot z +4.09) | 0.0763 vs 0.1103 (+0.0341): beats (boot z +4.41) | 0.0774 vs 0.1107 (+0.0333): beats (boot z +3.47) |
| const_var | variance/corr_var_err2_spearman | 0.2502 vs 0.0000 (+0.2502): beats (boot z +10.41) | 0.2261 vs 0.0000 (+0.2261): beats (boot z +8.05) | 0.2089 vs 0.0000 (+0.2089): beats (boot z +6.92) |

## Backtest (costs included)

- n_trades: 241
- total_return: 0.0139
- sharpe_net: 2.0606
- sharpe_gross: 2.0606
- sortino: 2.8957
- max_drawdown: 0.0223
- hit_rate: 0.5477
- hit_rate_gross: 0.5477
- profit_factor: 1.0616
- avg_hold_bars: 12.2365
- exposure: 0.1986
- turnover: 484.1908
- fees_paid: 0.0000
- traded_notional: 4841873.9063
- breakeven_cost_bps: 0.5740
- gross_edge_per_trade_bps: 0.6062
- costs_paid: 0.0000
- gross_pnl: 138.9584
- net_pnl: 138.9584

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.8499, indicator 92.6519 (clip 20).
Clipped steps over the run: main 3.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8499 / 5.6784 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.8272 / 7.7418 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.2398 / 7.0087 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 19.2268 / 73.3513 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.3490 / 15.9514 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.5726 / 92.6519 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 21.5379 / 58.8431 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.7981 / 39.6042 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3381.0000 / 3692.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.894 (corr skip/tower=0.193), h1=0.961 (corr skip/tower=0.107), h2=0.949 (corr skip/tower=-0.015).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8743, long_above 0.5127, short_below 0.4956, median 0.5031. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.39% | +2.06 | +2.23% | 241 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.09% .. +4.05%) | -0.30% | -0.57 | | |

The random null enters at the strategy's rate (0.0203 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 66% of its seeds on net return, 65% on net Sharpe and 66% on gross return.
