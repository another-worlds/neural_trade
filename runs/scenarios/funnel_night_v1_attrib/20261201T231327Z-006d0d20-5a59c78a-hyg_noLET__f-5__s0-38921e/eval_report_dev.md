# Evaluation report - dev split - run `20261201T231327Z-006d0d20-5a59c78a-hyg_noLET__f-5__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.7940 | 0.6974 | 0.6611 |
| accuracy | 0.5167 | 0.5189 | 0.5108 |
| balanced accuracy | 0.5119 | 0.5158 | 0.5083 |
| precision (up) | 0.5157 | 0.5192 | 0.5141 |
| recall / sensitivity (up) | 0.8058 | 0.7129 | 0.6692 |
| specificity (down) | 0.2181 | 0.3186 | 0.3474 |
| F1 (up) | 0.6289 | 0.6008 | 0.5815 |
| MCC | 0.0295 | 0.0343 | 0.0175 |
| AUC | 0.5228 | 0.5232 | 0.5182 |
| Brier | 0.2499 | 0.2498 | 0.2497 |
| ECE (positive class) | 0.0132 | 0.0141 | 0.0053 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 3916 / 3678 / 1026 / 944 | 3824 / 3541 / 1656 / 1540 | 3775 / 3568 / 1899 / 1866 |
| Gaussian readout: calls up | 0.8851 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0010 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5091 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0068 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.8851 | 0.8503 | 0.7899 |
| Gaussian readout of the raw heads: MCC | -0.0010 | -0.0080 | 0.0076 |
| Gaussian readout of the raw heads: AUC | 0.5091 | 0.5135 | 0.5015 |
| Gaussian readout of the raw heads: Brier | 0.2518 | 0.2516 | 0.2545 |
| Gaussian readout of the raw heads: ECE | 0.0384 | 0.0424 | 0.0486 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.98 | 124.00 | 143.03 |
| RMSE ($), raw heads | 102.71 | 124.67 | 144.92 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.23 | 85.06 | 98.48 |
| MAE ($), raw heads | 70.01 | 86.01 | 100.87 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0144 | -0.0108 | -0.0265 |
| EV, served | -0.0001 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0085 | -0.0051 | -0.0186 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0117 | 0.0121 | -0.0068 |
| corr, Spearman, raw heads | 0.0004 | 0.0061 | -0.0031 |
| mean predicted ($), served | 0.30 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 8.92 | 11.04 | 14.92 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.8941 | 0.8540 | 0.7917 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.0331 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.08 | 64.24 | 74.27 |
| CRPSS vs constant variance | 0.0379 | 0.0311 | 0.0309 |
| NLL | 5.9839 | 6.1903 | 6.3326 |
| PIT KS | 0.0879 | 0.0921 | 0.0880 |
| var / err^2 Spearman | 0.2734 | 0.2377 | 0.2222 |
| coverage of the 90% interval | 0.9059 | 0.9059 | 0.9049 |
| width of the 90% interval ($) | 321.27 | 397.26 | 460.24 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0352 | [-0.0073, 0.0824] | NOISE |
| h1 | 0.0255 | [-0.0153, 0.0658] | NOISE |
| h2 | 0.0355 | [-0.0138, 0.0794] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.033 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7499 | n/a (beta = 0: served delta is 0) | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.7660 | n/a (beta = 0: served delta is 0) | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.5592 | n/a (beta = 0: served delta is 0) | 0.3134 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7639 | 0.6769 | 0.6530 | 0.5605 |
| expected if the two signs were independent | 0.7329 | 0.6407 | 0.5919 | 0.5129 |

- P(up) unanimity (all three horizons call the same side): 0.8400

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0295 vs 0.0412 (-0.0117): does not beat, noise (boot z -1.07) | 0.0343 vs 0.0409 (-0.0066): does not beat, noise (boot z -1.12) | 0.0175 vs 0.0257 (-0.0082): does not beat, noise (boot z -0.72) |
| logreg_lags | direction/auc | 0.5228 vs 0.5243 (-0.0014): does not beat, noise (boot z -0.47) | 0.5232 vs 0.5249 (-0.0017): does not beat, noise (boot z -0.78) | 0.5182 vs 0.5219 (-0.0037): does not beat, noise (boot z -1.03) |
| logreg_lags | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.10) | 0.2498 vs 0.2498 (+0.0000): beats, noise (DM z +0.04) | 0.2497 vs 0.2497 (+0.0000): beats, noise (DM z +0.01) |
| logreg_lags | direction/ece_pos | 0.0132 vs 0.0063 (-0.0069): does not beat, noise (boot z -0.82) | 0.0141 vs 0.0070 (-0.0070): does not beat, noise (boot z -0.75) | 0.0053 vs 0.0098 (+0.0045): beats, noise (boot z +0.42) |
| logreg_lags | direction/acc | 0.5167 vs 0.5222 (-0.0054): does not beat, noise (DM z -0.91) | 0.5189 vs 0.5219 (-0.0030): does not beat, noise (DM z -1.12) | 0.5108 vs 0.5149 (-0.0041): does not beat, noise (DM z -0.77) |
| logreg_lags | direction/bal_acc | 0.5119 vs 0.5190 (-0.0071): does not beat, noise (boot z -1.40) | 0.5158 vs 0.5188 (-0.0031): does not beat, noise (boot z -1.13) | 0.5083 vs 0.5118 (-0.0035): does not beat, noise (boot z -0.65) |
| class_prior | direction/mcc | 0.0295 vs 0.0000 (+0.0295): beats, noise (boot z +1.36) | 0.0343 vs 0.0000 (+0.0343): beats, noise (boot z +1.44) | 0.0175 vs 0.0000 (+0.0175): beats, noise (boot z +0.70) |
| class_prior | direction/auc | 0.5228 vs 0.5000 (+0.0228): beats, noise (boot z +1.60) | 0.5232 vs 0.5000 (+0.0232): beats, noise (boot z +1.51) | 0.5182 vs 0.5000 (+0.0182): beats, noise (boot z +1.10) |
| class_prior | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.33) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.46) | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.52) |
| class_prior | direction/ece_pos | 0.0132 vs 0.0031 (-0.0101): does not beat, noise (boot z -0.93) | 0.0141 vs 0.0036 (-0.0105): does not beat, noise (boot z -0.89) | 0.0053 vs 0.0059 (+0.0006): beats, noise (boot z +0.06) |
| class_prior | direction/acc | 0.5167 vs 0.5082 (+0.0086): beats, noise (DM z +0.80) | 0.5189 vs 0.5079 (+0.0110): beats, noise (DM z +0.76) | 0.5108 vs 0.5078 (+0.0030): beats, noise (DM z +0.18) |
| class_prior | direction/bal_acc | 0.5119 vs 0.5000 (+0.0119): beats, noise (boot z +1.37) | 0.5158 vs 0.5000 (+0.0158): beats, noise (boot z +1.44) | 0.5083 vs 0.5000 (+0.0083): beats, noise (boot z +0.70) |
| zero_delta | delta/rmse | 101.98 vs 101.98 (-0.00, -0.00%): does not beat, noise (DM z -0.11) | 124.00 vs 124.00 (+0.00, +0.00%): does not beat | 143.03 vs 143.03 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 69.23 vs 69.23 (-0.00, -0.00%): does not beat, noise (DM z -0.23) | 85.06 vs 85.06 (+0.00, +0.00%): does not beat | 98.48 vs 98.48 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): beats, noise (DM z +0.03) | 124.00 vs 124.01 (+0.00, +0.00%): beats, noise (DM z +0.05) | 143.03 vs 143.04 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| mean_delta | delta/mae | 69.23 vs 69.24 (+0.01, +0.02%): beats, noise (DM z +0.32) | 85.06 vs 85.09 (+0.02, +0.03%): beats, noise (DM z +0.29) | 98.48 vs 98.52 (+0.04, +0.04%): beats, noise (DM z +0.29) |
| const_var | variance/crps | 52.08 vs 54.13 (+2.05, +3.79%): beats (DM z +13.64) | 64.24 vs 66.30 (+2.06, +3.11%): beats (DM z +9.88) | 74.27 vs 76.64 (+2.37, +3.09%): beats (DM z +9.57) |
| const_var | variance/nll | 5.9839 vs 6.0733 (+0.0893): beats (DM z +6.94) | 6.1903 vs 6.2715 (+0.0812): beats (DM z +6.69) | 6.3326 vs 6.4138 (+0.0812): beats (DM z +6.83) |
| const_var | variance/pit_ks | 0.0879 vs 0.1130 (+0.0251): beats (boot z +3.17) | 0.0921 vs 0.1103 (+0.0182): beats (boot z +2.47) | 0.0880 vs 0.1107 (+0.0227): beats (boot z +2.41) |
| const_var | variance/corr_var_err2_spearman | 0.2734 vs 0.0000 (+0.2734): beats (boot z +11.15) | 0.2377 vs 0.0000 (+0.2377): beats (boot z +8.32) | 0.2222 vs 0.0000 (+0.2222): beats (boot z +7.31) |

## Backtest (costs included)

- n_trades: 249
- total_return: -0.0085
- sharpe_net: -1.0827
- sharpe_gross: -1.0827
- sortino: -1.4774
- max_drawdown: 0.0326
- hit_rate: 0.5341
- hit_rate_gross: 0.5341
- profit_factor: 0.9644
- avg_hold_bars: 12.4257
- exposure: 0.2084
- turnover: 497.4004
- fees_paid: 0.0000
- traded_notional: 4974194.4174
- breakeven_cost_bps: -0.3412
- gross_edge_per_trade_bps: -0.3106
- costs_paid: 0.0000
- gross_pnl: -84.8560
- net_pnl: -84.8560

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 214.9415, indicator 252.4618 (clip 20).
Clipped steps over the run: main 12.0000, indicator 24.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.8424 / 4.3110 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.4375 / 22.0335 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.8759 / 20.7590 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.4643 / 42.6889 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 73.7695 / 69.5124 | 2.0000 / 7.0000 | 4.7% / 16.3% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 24.0738 / 33.9809 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 214.9415 / 252.4618 | 4.0000 / 6.0000 | 9.3% / 14.0% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 31.9186 / 153.7372 | 4.0000 / 5.0000 | 9.3% / 11.6% | 0.0000 | 3381.0000 / 3692.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.956 (corr skip/tower=0.101), h1=0.985 (corr skip/tower=0.028), h2=0.980 (corr skip/tower=-0.033).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9679, long_above 0.5113, short_below 0.4964, median 0.5028. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.85% | -1.08 | +3.26% | 249 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.82% .. +4.01%) | -0.21% | -0.37 | | |

The random null enters at the strategy's rate (0.0212 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 46% of its seeds on net return, 47% on net Sharpe and 46% on gross return.
