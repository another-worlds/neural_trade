# Evaluation report - dev split - run `20261201T164442Z-006d0d20-6596b3bb-control__f-5__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.5302 | 0.7014 | 0.5650 |
| accuracy | 0.5095 | 0.5160 | 0.5042 |
| balanced accuracy | 0.5090 | 0.5128 | 0.5032 |
| precision (up) | 0.5167 | 0.5170 | 0.5107 |
| recall / sensitivity (up) | 0.5391 | 0.7140 | 0.5682 |
| specificity (down) | 0.4790 | 0.3115 | 0.4383 |
| F1 (up) | 0.5276 | 0.5997 | 0.5379 |
| MCC | 0.0181 | 0.0279 | 0.0065 |
| AUC | 0.5118 | 0.5155 | 0.5026 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0094 | 0.0152 | 0.0078 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 2620 / 2451 / 2253 / 2240 | 3830 / 3578 / 1619 / 1534 | 3205 / 3071 / 2396 / 2436 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.7807 | 0.8543 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | -0.0031 | -0.0048 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5153 | 0.5118 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2499 | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0061 | 0.0074 |
| Gaussian readout of the raw heads: calls up | 0.9428 | 0.7807 | 0.8543 |
| Gaussian readout of the raw heads: MCC | 0.0081 | -0.0031 | -0.0048 |
| Gaussian readout of the raw heads: AUC | 0.4859 | 0.5153 | 0.5118 |
| Gaussian readout of the raw heads: Brier | 0.2525 | 0.2508 | 0.2528 |
| Gaussian readout of the raw heads: ECE | 0.0370 | 0.0368 | 0.0529 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.98 | 124.00 | 143.03 |
| RMSE ($), raw heads | 102.75 | 125.09 | 145.20 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.23 | 85.04 | 98.48 |
| MAE ($), raw heads | 69.94 | 85.72 | 100.41 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0001 | 0.0000 |
| skill vs zero, raw heads | -0.0152 | -0.0176 | -0.0306 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0000 | 0.0000 |
| EV, raw heads | -0.0080 | -0.0142 | -0.0193 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0206 | 0.0061 | 0.0032 |
| corr, Spearman, raw heads | -0.0246 | 0.0099 | 0.0041 |
| mean predicted ($), served | 0.00 | 0.55 | 0.13 |
| mean predicted ($), raw heads | 9.70 | 8.94 | 17.38 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.9401 | 0.7735 | 0.8501 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0618 | 0.0077 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.22 | 64.20 | 74.21 |
| CRPSS vs constant variance | 0.0352 | 0.0318 | 0.0317 |
| NLL | 6.0020 | 6.2042 | 6.3379 |
| PIT KS | 0.0850 | 0.0835 | 0.0839 |
| var / err^2 Spearman | 0.2286 | 0.2099 | 0.2053 |
| coverage of the 90% interval | 0.9060 | 0.9061 | 0.9049 |
| width of the 90% interval ($) | 321.44 | 397.70 | 460.13 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0042 | [-0.0278, 0.0362] | NOISE |
| h1 | 0.0140 | [-0.0168, 0.0453] | NOISE |
| h2 | -0.0034 | [-0.0350, 0.0285] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.062 / h2 0.008) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4560 | n/a (beta = 0: served delta is 0) | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.7893 | 0.0701 | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.3198 | n/a (beta = 0: served delta is 0) | 0.3134 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5610 | 0.7406 | 0.6198 | 0.3427 |
| expected if the two signs were independent | 0.5186 | 0.6115 | 0.5409 | 0.2600 |

- P(up) unanimity (all three horizons call the same side): 0.4814

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0181 vs 0.0412 (-0.0232): does not beat, noise (boot z -0.95) | 0.0279 vs 0.0409 (-0.0130): does not beat, noise (boot z -0.64) | 0.0065 vs 0.0257 (-0.0193): does not beat, noise (boot z -0.86) |
| logreg_lags | direction/auc | 0.5118 vs 0.5243 (-0.0125): does not beat, noise (boot z -0.86) | 0.5155 vs 0.5249 (-0.0094): does not beat, noise (boot z -0.85) | 0.5026 vs 0.5219 (-0.0193): does not beat, noise (boot z -1.51) |
| logreg_lags | direction/brier | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.08) | 0.2500 vs 0.2498 (-0.0001): does not beat, noise (DM z -0.14) | 0.2500 vs 0.2497 (-0.0002): does not beat, noise (DM z -0.23) |
| logreg_lags | direction/ece_pos | 0.0094 vs 0.0063 (-0.0030): does not beat, noise (boot z -0.34) | 0.0152 vs 0.0070 (-0.0082): does not beat, noise (boot z -0.78) | 0.0078 vs 0.0098 (+0.0019): beats, noise (boot z +0.16) |
| logreg_lags | direction/acc | 0.5095 vs 0.5222 (-0.0127): does not beat, noise (DM z -1.02) | 0.5160 vs 0.5219 (-0.0060): does not beat, noise (DM z -0.59) | 0.5042 vs 0.5149 (-0.0107): does not beat, noise (DM z -0.90) |
| logreg_lags | direction/bal_acc | 0.5090 vs 0.5190 (-0.0100): does not beat, noise (boot z -0.86) | 0.5128 vs 0.5188 (-0.0061): does not beat, noise (boot z -0.65) | 0.5032 vs 0.5118 (-0.0085): does not beat, noise (boot z -0.81) |
| class_prior | direction/mcc | 0.0181 vs 0.0000 (+0.0181): beats, noise (boot z +0.87) | 0.0279 vs 0.0000 (+0.0279): beats, noise (boot z +1.39) | 0.0065 vs 0.0000 (+0.0065): beats, noise (boot z +0.30) |
| class_prior | direction/auc | 0.5118 vs 0.5000 (+0.0118): beats, noise (boot z +0.91) | 0.5155 vs 0.5000 (+0.0155): beats, noise (boot z +1.10) | 0.5026 vs 0.5000 (+0.0026): beats, noise (boot z +0.18) |
| class_prior | direction/brier | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.17) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.04) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.05) |
| class_prior | direction/ece_pos | 0.0094 vs 0.0031 (-0.0062): does not beat, noise (boot z -0.66) | 0.0152 vs 0.0036 (-0.0117): does not beat, noise (boot z -1.02) | 0.0078 vs 0.0059 (-0.0019): does not beat, noise (boot z -0.16) |
| class_prior | direction/acc | 0.5095 vs 0.5082 (+0.0014): beats, noise (DM z +0.08) | 0.5160 vs 0.5079 (+0.0080): beats, noise (DM z +0.62) | 0.5042 vs 0.5078 (-0.0036): does not beat, noise (DM z -0.20) |
| class_prior | direction/bal_acc | 0.5090 vs 0.5000 (+0.0090): beats, noise (boot z +0.87) | 0.5128 vs 0.5000 (+0.0128): beats, noise (boot z +1.39) | 0.5032 vs 0.5000 (+0.0032): beats, noise (boot z +0.30) |
| zero_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): does not beat | 124.00 vs 124.00 (+0.01, +0.01%): beats, noise (DM z +0.17) | 143.03 vs 143.03 (+0.00, +0.00%): beats, noise (DM z +0.28) |
| zero_delta | delta/mae | 69.23 vs 69.23 (+0.00, +0.00%): does not beat | 85.04 vs 85.06 (+0.03, +0.03%): beats, noise (DM z +1.23) | 98.48 vs 98.48 (+0.00, +0.00%): beats, noise (DM z +0.82) |
| mean_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): beats, noise (DM z +0.05) | 124.00 vs 124.01 (+0.01, +0.01%): beats, noise (DM z +0.16) | 143.03 vs 143.04 (+0.01, +0.01%): beats, noise (DM z +0.07) |
| mean_delta | delta/mae | 69.23 vs 69.24 (+0.01, +0.02%): beats, noise (DM z +0.32) | 85.04 vs 85.09 (+0.05, +0.06%): beats, noise (DM z +0.71) | 98.48 vs 98.52 (+0.04, +0.04%): beats, noise (DM z +0.33) |
| const_var | variance/crps | 52.22 vs 54.13 (+1.91, +3.52%): beats (DM z +10.42) | 64.20 vs 66.30 (+2.11, +3.18%): beats (DM z +7.85) | 74.21 vs 76.64 (+2.43, +3.17%): beats (DM z +7.29) |
| const_var | variance/nll | 6.0020 vs 6.0733 (+0.0713): beats (DM z +3.97) | 6.2042 vs 6.2715 (+0.0673): beats (DM z +3.21) | 6.3379 vs 6.4138 (+0.0758): beats (DM z +3.90) |
| const_var | variance/pit_ks | 0.0850 vs 0.1130 (+0.0280): beats (boot z +3.15) | 0.0835 vs 0.1103 (+0.0268): beats (boot z +3.12) | 0.0839 vs 0.1107 (+0.0268): beats (boot z +2.79) |
| const_var | variance/corr_var_err2_spearman | 0.2286 vs 0.0000 (+0.2286): beats (boot z +9.47) | 0.2099 vs 0.0000 (+0.2099): beats (boot z +7.83) | 0.2053 vs 0.0000 (+0.2053): beats (boot z +7.15) |

## Backtest (costs included)

- n_trades: 490
- total_return: 0.0662
- sharpe_net: 9.5482
- sharpe_gross: 9.5482
- sortino: 14.3880
- max_drawdown: 0.0345
- hit_rate: 0.5490
- hit_rate_gross: 0.5490
- profit_factor: 1.2324
- avg_hold_bars: 8.5735
- exposure: 0.2829
- turnover: 1003.7672
- fees_paid: 0.0000
- traded_notional: 10037707.6408
- breakeven_cost_bps: 1.3190
- gross_edge_per_trade_bps: 1.3245
- costs_paid: 0.0000
- gross_pnl: 661.9660
- net_pnl: 661.9660

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 175.5850, indicator 464.1992 (clip 20).
Clipped steps over the run: main 36.0000, indicator 35.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 41.1281 / 15.4181 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.5031 / 5.4007 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 23.1185 / 280.5838 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.7486 / 122.3146 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 23.0083 / 66.5521 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 43.3823 / 32.8294 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 54.2757 / 73.5460 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 86.8501 / 192.9280 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3381.0000 / 3692.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 25.7358 / 25.0557 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3316.0000 / 3644.0000 / 3792.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 175.5850 / 263.3345 | 17.0000 / 7.0000 | 39.5% / 16.3% | 0.0000 | 3301.0000 / 3662.0000 / 3868.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 116.6312 / 464.1992 | 10.0000 / 13.0000 | 23.3% / 30.2% | 0.0000 | 3369.0000 / 3606.0000 / 3792.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=-0.106 (corr skip/tower=-0.928), h1=0.323 (corr skip/tower=-0.057), h2=0.399 (corr skip/tower=-0.652).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9492, long_above 0.5020, short_below 0.4995, median 0.5004. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +6.62% | +9.55 | +3.45% | 490 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.08% .. +5.10%) | +0.03% | +0.07 | | |

The random null enters at the strategy's rate (0.0460 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 97% on net Sharpe and 98% on gross return.
