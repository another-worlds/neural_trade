# Evaluation report - dev split - run `20261201T182155Z-006d0d20-b19716fd-hygiene__f-5__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.7662 | 0.6586 | 0.6152 |
| accuracy | 0.5167 | 0.5142 | 0.5098 |
| balanced accuracy | 0.5124 | 0.5117 | 0.5080 |
| precision (up) | 0.5162 | 0.5168 | 0.5143 |
| recall / sensitivity (up) | 0.7784 | 0.6700 | 0.6231 |
| specificity (down) | 0.2464 | 0.3533 | 0.3929 |
| F1 (up) | 0.6208 | 0.5835 | 0.5635 |
| MCC | 0.0293 | 0.0246 | 0.0165 |
| AUC | 0.5209 | 0.5217 | 0.5158 |
| Brier | 0.2499 | 0.2498 | 0.2498 |
| ECE (positive class) | 0.0132 | 0.0091 | 0.0056 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 3783 / 3545 / 1159 / 1077 | 3594 / 3361 / 1836 / 1770 | 3515 / 3319 / 2148 / 2126 |
| Gaussian readout: calls up | 0.7390 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0022 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4958 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0081 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7390 | 0.7629 | 0.6674 |
| Gaussian readout of the raw heads: MCC | -0.0022 | -0.0041 | 0.0026 |
| Gaussian readout of the raw heads: AUC | 0.4958 | 0.5057 | 0.4934 |
| Gaussian readout of the raw heads: Brier | 0.2525 | 0.2534 | 0.2566 |
| Gaussian readout of the raw heads: ECE | 0.0358 | 0.0480 | 0.0547 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.98 | 124.00 | 143.03 |
| RMSE ($), raw heads | 102.80 | 125.17 | 145.63 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.23 | 85.06 | 98.48 |
| MAE ($), raw heads | 70.02 | 86.46 | 101.33 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0162 | -0.0189 | -0.0366 |
| EV, served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0141 | -0.0142 | -0.0341 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0199 | -0.0021 | -0.0210 |
| corr, Spearman, raw heads | -0.0143 | -0.0014 | -0.0121 |
| mean predicted ($), served | 0.02 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 5.78 | 10.21 | 9.56 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.7478 | 0.7714 | 0.6709 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.0037 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.21 | 64.32 | 74.30 |
| CRPSS vs constant variance | 0.0354 | 0.0300 | 0.0306 |
| NLL | 5.9869 | 6.1926 | 6.3330 |
| PIT KS | 0.0920 | 0.0935 | 0.0883 |
| var / err^2 Spearman | 0.2740 | 0.2362 | 0.2186 |
| coverage of the 90% interval | 0.9062 | 0.9059 | 0.9049 |
| width of the 90% interval ($) | 321.58 | 397.26 | 460.24 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0330 | [-0.0119, 0.0792] | NOISE |
| h1 | 0.0317 | [-0.0076, 0.0724] | NOISE |
| h2 | 0.0295 | [-0.0165, 0.0698] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.004 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8326 | n/a (beta = 0: served delta is 0) | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.7193 | n/a (beta = 0: served delta is 0) | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.5728 | n/a (beta = 0: served delta is 0) | 0.3134 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7211 | 0.6807 | 0.6801 | 0.5386 |
| expected if the two signs were independent | 0.6312 | 0.5861 | 0.5379 | 0.4279 |

- P(up) unanimity (all three horizons call the same side): 0.8254

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0293 vs 0.0412 (-0.0120): does not beat, noise (boot z -1.11) | 0.0246 vs 0.0409 (-0.0163): does not beat, noise (boot z -1.93) | 0.0165 vs 0.0257 (-0.0093): does not beat, noise (boot z -0.63) |
| logreg_lags | direction/auc | 0.5209 vs 0.5243 (-0.0034): does not beat, noise (boot z -0.87) | 0.5217 vs 0.5249 (-0.0032): does not beat, noise (boot z -1.17) | 0.5158 vs 0.5219 (-0.0061): does not beat, noise (boot z -1.24) |
| logreg_lags | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.09) | 0.2498 vs 0.2498 (+0.0000): beats, noise (DM z +0.04) | 0.2498 vs 0.2497 (-0.0000): does not beat, noise (DM z -0.00) |
| logreg_lags | direction/ece_pos | 0.0132 vs 0.0063 (-0.0069): does not beat, noise (boot z -0.82) | 0.0091 vs 0.0070 (-0.0020): does not beat, noise (boot z -0.24) | 0.0056 vs 0.0098 (+0.0042): beats, noise (boot z +0.40) |
| logreg_lags | direction/acc | 0.5167 vs 0.5222 (-0.0054): does not beat, noise (DM z -1.02) | 0.5142 vs 0.5219 (-0.0078): does not beat, noise (DM z -1.92) | 0.5098 vs 0.5149 (-0.0051): does not beat, noise (DM z -0.67) |
| logreg_lags | direction/bal_acc | 0.5124 vs 0.5190 (-0.0066): does not beat, noise (boot z -1.36) | 0.5117 vs 0.5188 (-0.0072): does not beat, noise (boot z -1.82) | 0.5080 vs 0.5118 (-0.0037): does not beat, noise (boot z -0.53) |
| class_prior | direction/mcc | 0.0293 vs 0.0000 (+0.0293): beats, noise (boot z +1.33) | 0.0246 vs 0.0000 (+0.0246): beats, noise (boot z +1.02) | 0.0165 vs 0.0000 (+0.0165): beats, noise (boot z +0.63) |
| class_prior | direction/auc | 0.5209 vs 0.5000 (+0.0209): beats, noise (boot z +1.44) | 0.5217 vs 0.5000 (+0.0217): beats, noise (boot z +1.40) | 0.5158 vs 0.5000 (+0.0158): beats, noise (boot z +0.94) |
| class_prior | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.32) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.44) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.48) |
| class_prior | direction/ece_pos | 0.0132 vs 0.0031 (-0.0101): does not beat, noise (boot z -0.93) | 0.0091 vs 0.0036 (-0.0055): does not beat, noise (boot z -0.52) | 0.0056 vs 0.0059 (+0.0003): beats, noise (boot z +0.03) |
| class_prior | direction/acc | 0.5167 vs 0.5082 (+0.0086): beats, noise (DM z +0.74) | 0.5142 vs 0.5079 (+0.0062): beats, noise (DM z +0.40) | 0.5098 vs 0.5078 (+0.0020): beats, noise (DM z +0.11) |
| class_prior | direction/bal_acc | 0.5124 vs 0.5000 (+0.0124): beats, noise (boot z +1.33) | 0.5117 vs 0.5000 (+0.0117): beats, noise (boot z +1.02) | 0.5080 vs 0.5000 (+0.0080): beats, noise (boot z +0.63) |
| zero_delta | delta/rmse | 101.98 vs 101.98 (-0.00, -0.00%): does not beat, noise (DM z -0.50) | 124.00 vs 124.00 (+0.00, +0.00%): does not beat | 143.03 vs 143.03 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 69.23 vs 69.23 (-0.00, -0.00%): does not beat, noise (DM z -0.75) | 85.06 vs 85.06 (+0.00, +0.00%): does not beat | 98.48 vs 98.48 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): beats, noise (DM z +0.04) | 124.00 vs 124.01 (+0.00, +0.00%): beats, noise (DM z +0.05) | 143.03 vs 143.04 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| mean_delta | delta/mae | 69.23 vs 69.24 (+0.01, +0.02%): beats, noise (DM z +0.31) | 85.06 vs 85.09 (+0.02, +0.03%): beats, noise (DM z +0.29) | 98.48 vs 98.52 (+0.04, +0.04%): beats, noise (DM z +0.29) |
| const_var | variance/crps | 52.21 vs 54.13 (+1.92, +3.54%): beats (DM z +13.06) | 64.32 vs 66.30 (+1.99, +3.00%): beats (DM z +9.78) | 74.30 vs 76.64 (+2.34, +3.06%): beats (DM z +9.65) |
| const_var | variance/nll | 5.9869 vs 6.0733 (+0.0863): beats (DM z +7.32) | 6.1926 vs 6.2715 (+0.0789): beats (DM z +6.67) | 6.3330 vs 6.4138 (+0.0807): beats (DM z +7.05) |
| const_var | variance/pit_ks | 0.0920 vs 0.1130 (+0.0209): beats (boot z +2.56) | 0.0935 vs 0.1103 (+0.0168): beats (boot z +2.28) | 0.0883 vs 0.1107 (+0.0224): beats (boot z +2.39) |
| const_var | variance/corr_var_err2_spearman | 0.2740 vs 0.0000 (+0.2740): beats (boot z +11.23) | 0.2362 vs 0.0000 (+0.2362): beats (boot z +8.29) | 0.2186 vs 0.0000 (+0.2186): beats (boot z +7.20) |

## Backtest (costs included)

- n_trades: 256
- total_return: 0.0176
- sharpe_net: 2.6237
- sharpe_gross: 2.6237
- sortino: 3.6482
- max_drawdown: 0.0224
- hit_rate: 0.5352
- hit_rate_gross: 0.5352
- profit_factor: 1.0800
- avg_hold_bars: 12.5820
- exposure: 0.2170
- turnover: 516.2494
- fees_paid: 0.0000
- traded_notional: 5162784.9814
- breakeven_cost_bps: 0.6829
- gross_edge_per_trade_bps: 0.7112
- costs_paid: 0.0000
- gross_pnl: 176.2880
- net_pnl: 176.2880

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 52.8621, indicator 191.9503 (clip 20).
Clipped steps over the run: main 5.0000, indicator 22.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8547 / 9.4442 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1980 / 6.4403 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 11.2702 / 44.1828 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.8237 / 34.7485 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 32.5733 / 55.8493 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 33.8062 / 139.4410 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 16.4485 / 40.8742 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 52.8621 / 191.9503 | 2.0000 / 9.0000 | 4.7% / 20.9% | 0.0000 | 3381.0000 / 3692.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.910 (corr skip/tower=0.232), h1=0.961 (corr skip/tower=0.196), h2=0.933 (corr skip/tower=0.105).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9796, long_above 0.5124, short_below 0.4957, median 0.5027. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.76% | +2.62 | +2.24% | 256 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.65% .. +4.46%) | -0.12% | -0.20 | | |

The random null enters at the strategy's rate (0.0220 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 73% of its seeds on net return, 65% on net Sharpe and 73% on gross return.
