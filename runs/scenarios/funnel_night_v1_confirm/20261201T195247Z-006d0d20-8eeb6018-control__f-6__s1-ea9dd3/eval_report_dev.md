# Evaluation report - dev split - run `20261201T195247Z-006d0d20-8eeb6018-control__f-6__s1-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8416 | 9439 | 10135 |
| n_eff of the scored moves (n scored // bars ahead) | 841 | 629 | 506 |
| true up-rate | 0.4958 | 0.4925 | 0.4926 |
| calls up (predicted up-rate) | 0.6692 | 0.3764 | 0.5932 |
| accuracy | 0.4987 | 0.5122 | 0.5198 |
| balanced accuracy | 0.5001 | 0.5104 | 0.5212 |
| precision (up) | 0.4959 | 0.5063 | 0.5105 |
| recall / sensitivity (up) | 0.6693 | 0.3870 | 0.6147 |
| specificity (down) | 0.3309 | 0.6338 | 0.4277 |
| F1 (up) | 0.5697 | 0.4387 | 0.5577 |
| MCC | 0.0002 | 0.0214 | 0.0431 |
| AUC | 0.4861 | 0.5140 | 0.5304 |
| Brier | 0.2500 | 0.2500 | 0.2492 |
| ECE (positive class) | 0.0042 | 0.0121 | 0.0100 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0042 | 0.0075 | 0.0074 |
| TP / FP / TN / FN | 2793 / 2839 / 1404 / 1380 | 1799 / 1754 / 3036 / 2850 | 3069 / 2943 / 2199 / 1924 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.1636 | 0.3695 | 0.3929 |
| Gaussian readout of the raw heads: MCC | 0.0053 | -0.0412 | -0.0447 |
| Gaussian readout of the raw heads: AUC | 0.5103 | 0.4872 | 0.4848 |
| Gaussian readout of the raw heads: Brier | 0.2506 | 0.2511 | 0.2522 |
| Gaussian readout of the raw heads: ECE | 0.0236 | 0.0381 | 0.0491 |


**No usable direction signal on h0, h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 102.23 | 124.13 | 141.53 |
| RMSE ($), raw heads | 102.45 | 124.48 | 142.80 |
| RMSE ($), zero prediction | 102.23 | 124.13 | 141.53 |
| MAE ($), served | 67.02 | 82.29 | 95.11 |
| MAE ($), raw heads | 67.30 | 82.85 | 96.38 |
| MAE ($), zero prediction | 67.02 | 82.29 | 95.11 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0042 | -0.0056 | -0.0181 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0032 | -0.0063 | -0.0190 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0175 | 0.0231 | 0.0079 |
| corr, Spearman, raw heads | 0.0090 | -0.0110 | -0.0273 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -6.04 | -3.36 | -3.56 |
| mean realised ($) | -2.19 | -3.30 | -4.34 |
| share predicted up, raw heads | 0.1410 | 0.3639 | 0.3924 |
| share realised up | 0.4918 | 0.4926 | 0.4983 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.07 | 63.39 | 72.62 |
| CRPSS vs constant variance | 0.0659 | 0.0689 | 0.0713 |
| NLL | 5.9889 | 6.1787 | 6.3144 |
| PIT KS | 0.1143 | 0.1088 | 0.1076 |
| var / err^2 Spearman | 0.2446 | 0.2423 | 0.2398 |
| coverage of the 90% interval | 0.8972 | 0.8921 | 0.8893 |
| width of the 90% interval ($) | 302.50 | 367.90 | 418.76 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0332 | [-0.0673, -0.0029] | INVERTED |
| h1 | 0.0160 | [-0.0204, 0.0481] | NOISE |
| h2 | 0.0266 | [-0.0064, 0.0552] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.3821 | n/a (beta = 0: served delta is 0) | 0.6010 |
| abs(d h1) <= abs(d h2) | 0.6740 | n/a (beta = 0: served delta is 0) | 0.5814 |
| full chain h0 <= h1 <= h2 | 0.2586 | n/a (beta = 0: served delta is 0) | 0.3140 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4021 | 0.6496 | 0.4775 | 0.1454 |
| expected if the two signs were independent | 0.3599 | 0.5419 | 0.4795 | 0.1021 |

- P(up) unanimity (all three horizons call the same side): 0.2957

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0002 vs 0.0487 (-0.0485): does not beat, noise (boot z -1.50) | 0.0214 vs 0.0355 (-0.0141): does not beat, noise (boot z -0.55) | 0.0431 vs 0.0510 (-0.0080): does not beat, noise (boot z -0.26) |
| logreg_lags | direction/auc | 0.4861 vs 0.5319 (-0.0458): does not beat, significantly worse (boot z -2.40) | 0.5140 vs 0.5258 (-0.0118): does not beat, noise (boot z -0.71) | 0.5304 vs 0.5346 (-0.0041): does not beat, noise (boot z -0.23) |
| logreg_lags | direction/brier | 0.2500 vs 0.2491 (-0.0009): does not beat, noise (DM z -1.12) | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -0.60) | 0.2492 vs 0.2492 (+0.0000): beats, noise (DM z +0.02) |
| logreg_lags | direction/ece_pos | 0.0042 vs 0.0054 (+0.0012): beats, noise (boot z +0.19) | 0.0121 vs 0.0077 (-0.0045): does not beat, noise (boot z -0.50) | 0.0100 vs 0.0084 (-0.0016): does not beat, noise (boot z -0.22) |
| logreg_lags | direction/acc | 0.4987 vs 0.5245 (-0.0258): does not beat, noise (DM z -1.55) | 0.5122 vs 0.5186 (-0.0064): does not beat, noise (DM z -0.54) | 0.5198 vs 0.5262 (-0.0064): does not beat, noise (DM z -0.39) |
| logreg_lags | direction/bal_acc | 0.5001 vs 0.5243 (-0.0242): does not beat, noise (boot z -1.54) | 0.5104 vs 0.5176 (-0.0072): does not beat, noise (boot z -0.58) | 0.5212 vs 0.5254 (-0.0042): does not beat, noise (boot z -0.28) |
| class_prior | direction/mcc | 0.0002 vs 0.0000 (+0.0002): beats, noise (boot z +0.01) | 0.0214 vs 0.0000 (+0.0214): beats, noise (boot z +0.90) | 0.0431 vs 0.0000 (+0.0431): beats (boot z +2.08) |
| class_prior | direction/auc | 0.4861 vs 0.5000 (-0.0139): does not beat, noise (boot z -1.00) | 0.5140 vs 0.5000 (+0.0140): beats, noise (boot z +0.97) | 0.5304 vs 0.5000 (+0.0304): beats (boot z +2.36) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.23) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.36) | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.91) |
| class_prior | direction/ece_pos | 0.0042 vs 0.0014 (-0.0028): does not beat, noise (boot z -0.56) | 0.0121 vs 0.0054 (-0.0067): does not beat, noise (boot z -0.95) | 0.0100 vs 0.0085 (-0.0016): does not beat, noise (boot z -0.32) |
| class_prior | direction/acc | 0.4987 vs 0.5042 (-0.0055): does not beat, noise (DM z -0.26) | 0.5122 vs 0.5075 (+0.0048): beats, noise (DM z +0.29) | 0.5198 vs 0.4926 (+0.0271): beats, noise (DM z +1.60) |
| class_prior | direction/bal_acc | 0.5001 vs 0.5000 (+0.0001): beats, noise (boot z +0.01) | 0.5104 vs 0.5000 (+0.0104): beats, noise (boot z +0.90) | 0.5212 vs 0.5000 (+0.0212): beats (boot z +2.08) |
| zero_delta | delta/rmse | 102.23 vs 102.23 (+0.00, +0.00%): does not beat | 124.13 vs 124.13 (+0.00, +0.00%): does not beat | 141.53 vs 141.53 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 67.02 vs 67.02 (+0.00, +0.00%): does not beat | 82.29 vs 82.29 (+0.00, +0.00%): does not beat | 95.11 vs 95.11 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 102.23 vs 102.24 (+0.01, +0.01%): beats, noise (DM z +1.00) | 124.13 vs 124.15 (+0.02, +0.01%): beats, noise (DM z +1.02) | 141.53 vs 141.55 (+0.03, +0.02%): beats, noise (DM z +1.01) |
| mean_delta | delta/mae | 67.02 vs 67.03 (+0.01, +0.01%): beats, noise (DM z +0.99) | 82.29 vs 82.30 (+0.01, +0.01%): beats, noise (DM z +0.72) | 95.11 vs 95.12 (+0.01, +0.01%): beats, noise (DM z +0.28) |
| const_var | variance/crps | 52.07 vs 55.74 (+3.68, +6.59%): beats (DM z +22.03) | 63.39 vs 68.08 (+4.69, +6.89%): beats (DM z +17.19) | 72.62 vs 78.19 (+5.57, +7.13%): beats (DM z +15.91) |
| const_var | variance/nll | 5.9889 vs 6.1318 (+0.1429): beats (DM z +11.52) | 6.1787 vs 6.3275 (+0.1488): beats (DM z +8.92) | 6.3144 vs 6.4611 (+0.1467): beats (DM z +8.47) |
| const_var | variance/pit_ks | 0.1143 vs 0.1567 (+0.0424): beats (boot z +16.82) | 0.1088 vs 0.1561 (+0.0473): beats (boot z +13.75) | 0.1076 vs 0.1556 (+0.0480): beats (boot z +11.62) |
| const_var | variance/corr_var_err2_spearman | 0.2446 vs 0.0000 (+0.2446): beats (boot z +9.54) | 0.2423 vs 0.0000 (+0.2423): beats (boot z +8.95) | 0.2398 vs 0.0000 (+0.2398): beats (boot z +8.11) |

## Backtest (costs included)

- n_trades: 660
- total_return: -0.0088
- sharpe_net: -1.2461
- sharpe_gross: -1.2461
- sortino: -1.6906
- max_drawdown: 0.0372
- hit_rate: 0.6242
- hit_rate_gross: 0.6242
- profit_factor: 0.9750
- avg_hold_bars: 8.1848
- exposure: 0.3637
- turnover: 1324.3953
- fees_paid: 0.0000
- traded_notional: 13243780.7069
- breakeven_cost_bps: -0.1336
- gross_edge_per_trade_bps: -0.1230
- costs_paid: 0.0000
- gross_pnl: -88.4937
- net_pnl: -88.4937

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 55.6681, indicator 255.9374 (clip 20).
Clipped steps over the run: main 6.0000, indicator 21.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 36.0151 / 8.4305 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3593.0000 / 3875.0000 / 4028.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 36.3777 / 39.4385 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3551.0000 / 3862.0000 / 4001.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.6827 / 13.8047 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3513.0000 / 3803.0000 / 4050.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.3574 / 35.8489 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4310.0000 / 4611.0000 / 4842.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.2082 / 8.3456 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3577.0000 / 3856.0000 / 4059.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 12.4840 / 13.9177 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3556.0000 / 3814.0000 / 4006.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 18.7230 / 34.4190 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3734.0000 / 3985.0000 / 4209.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 55.6681 / 255.9374 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3566.0000 / 3843.0000 / 4044.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 35.9646 / 90.2737 | 1.0000 / 7.0000 | 2.3% / 16.3% | 0.0000 | 3590.0000 / 3850.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 22.8362 / 66.6640 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3535.0000 / 3834.0000 / 4034.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.103 (corr skip/tower=-0.875), h1=0.176 (corr skip/tower=-0.858), h2=1.110 (corr skip/tower=-0.655).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-21T14:26:00 .. 2026-05-31T21:56:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6027, long_above 0.5205, short_below 0.4813, median 0.5026. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.88% | -1.25 | +3.72% | 660 |
| buy and hold | -3.96% | -4.43 | +7.03% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.19% .. +5.48%) | +0.23% | +0.46 | | |

The random null enters at the strategy's rate (0.0698 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 41% of its seeds on net return, 41% on net Sharpe and 41% on gross return.
