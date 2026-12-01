# Evaluation report - dev split - run `20261201T193958Z-006d0d20-a64e9b61-control__f-7__s2-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9069 | 10113 | 10763 |
| n_eff of the scored moves (n scored // bars ahead) | 906 | 674 | 538 |
| true up-rate | 0.5144 | 0.5153 | 0.5136 |
| calls up (predicted up-rate) | 0.5475 | 0.3393 | 0.5386 |
| accuracy | 0.5283 | 0.4945 | 0.5216 |
| balanced accuracy | 0.5269 | 0.4994 | 0.5206 |
| precision (up) | 0.5390 | 0.5144 | 0.5327 |
| recall / sensitivity (up) | 0.5736 | 0.3387 | 0.5586 |
| specificity (down) | 0.4802 | 0.6601 | 0.4825 |
| F1 (up) | 0.5558 | 0.4085 | 0.5453 |
| MCC | 0.0541 | -0.0012 | 0.0412 |
| AUC | 0.5330 | 0.5131 | 0.5328 |
| Brier | 0.2496 | 0.2500 | 0.2498 |
| ECE (positive class) | 0.0228 | 0.0157 | 0.0192 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0144 | 0.0153 | 0.0136 |
| TP / FP / TN / FN | 2676 / 2289 / 2115 / 1989 | 1765 / 1666 / 3236 / 3446 | 3088 / 2709 / 2526 / 2440 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.3324 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0183 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5066 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2500 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0154 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.2203 | 0.3324 | 0.3458 |
| Gaussian readout of the raw heads: MCC | 0.0220 | 0.0183 | 0.0009 |
| Gaussian readout of the raw heads: AUC | 0.5192 | 0.5066 | 0.5039 |
| Gaussian readout of the raw heads: Brier | 0.2514 | 0.2514 | 0.2525 |
| Gaussian readout of the raw heads: ECE | 0.0420 | 0.0301 | 0.0454 |

beta = 0 for h0, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 115.76 | 142.07 | 162.99 |
| RMSE ($), raw heads | 116.12 | 142.27 | 163.81 |
| RMSE ($), zero prediction | 115.76 | 142.07 | 162.99 |
| MAE ($), served | 77.81 | 96.49 | 111.55 |
| MAE ($), raw heads | 78.61 | 97.20 | 112.98 |
| MAE ($), zero prediction | 77.81 | 96.49 | 111.55 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0000 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0061 | -0.0028 | -0.0102 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0000 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0021 | -0.0015 | -0.0086 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0302 | 0.0361 | 0.0228 |
| corr, Spearman, raw heads | 0.0251 | 0.0154 | 0.0078 |
| mean predicted ($), served | 0.00 | -0.03 | 0.00 |
| mean predicted ($), raw heads | -6.91 | -4.36 | -5.48 |
| mean realised ($) | 0.47 | 0.73 | 1.03 |
| share predicted up, raw heads | 0.2093 | 0.3134 | 0.3326 |
| share realised up | 0.5131 | 0.5086 | 0.5132 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0066 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.67 | 75.24 | 86.05 |
| CRPSS vs constant variance | 0.0639 | 0.0568 | 0.0625 |
| NLL | 6.1490 | 6.3683 | 6.4924 |
| PIT KS | 0.1095 | 0.1139 | 0.1013 |
| var / err^2 Spearman | 0.2303 | 0.2157 | 0.2072 |
| coverage of the 90% interval | 0.8929 | 0.8898 | 0.8882 |
| width of the 90% interval ($) | 345.90 | 428.19 | 494.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0230 | [-0.0094, 0.0554] | NOISE |
| h1 | 0.0204 | [-0.0135, 0.0537] | NOISE |
| h2 | 0.0403 | [0.0113, 0.0671] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.007 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5369 | n/a (beta = 0: served delta is 0) | 0.6004 |
| abs(d h1) <= abs(d h2) | 0.7343 | n/a (beta = 0: served delta is 0) | 0.5755 |
| full chain h0 <= h1 <= h2 | 0.3606 | n/a (beta = 0: served delta is 0) | 0.3114 |

beta = 0 for h0, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4781 | 0.7368 | 0.5000 | 0.1755 |
| expected if the two signs were independent | 0.4601 | 0.5707 | 0.4816 | 0.1215 |

- P(up) unanimity (all three horizons call the same side): 0.2295

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0541 vs 0.0594 (-0.0053): does not beat, noise (boot z -0.17) | -0.0012 vs 0.0448 (-0.0460): does not beat, significantly worse (boot z -2.14) | 0.0412 vs 0.0618 (-0.0206): does not beat, noise (boot z -0.72) |
| logreg_lags | direction/auc | 0.5330 vs 0.5461 (-0.0131): does not beat, noise (boot z -0.77) | 0.5131 vs 0.5450 (-0.0319): does not beat, significantly worse (boot z -2.43) | 0.5328 vs 0.5451 (-0.0123): does not beat, noise (boot z -0.64) |
| logreg_lags | direction/brier | 0.2496 vs 0.2491 (-0.0005): does not beat, noise (DM z -0.94) | 0.2500 vs 0.2492 (-0.0008): does not beat, noise (DM z -1.14) | 0.2498 vs 0.2493 (-0.0005): does not beat, noise (DM z -0.62) |
| logreg_lags | direction/ece_pos | 0.0228 vs 0.0228 (-0.0000): does not beat, noise (boot z -0.00) | 0.0157 vs 0.0262 (+0.0106): beats, noise (boot z +1.94) | 0.0192 vs 0.0289 (+0.0097): beats, noise (boot z +0.89) |
| logreg_lags | direction/acc | 0.5283 vs 0.5197 (+0.0086): beats, noise (DM z +0.56) | 0.4945 vs 0.5114 (-0.0169): does not beat, noise (DM z -1.73) | 0.5216 vs 0.5163 (+0.0053): beats, noise (DM z +0.30) |
| logreg_lags | direction/bal_acc | 0.5269 vs 0.5264 (+0.0006): beats, noise (boot z +0.04) | 0.4994 vs 0.5193 (-0.0198): does not beat, significantly worse (boot z -2.08) | 0.5206 vs 0.5246 (-0.0040): does not beat, noise (boot z -0.32) |
| class_prior | direction/mcc | 0.0541 vs 0.0000 (+0.0541): beats (boot z +2.50) | -0.0012 vs 0.0000 (-0.0012): does not beat, noise (boot z -0.06) | 0.0412 vs 0.0000 (+0.0412): beats (boot z +2.05) |
| class_prior | direction/auc | 0.5330 vs 0.5000 (+0.0330): beats (boot z +2.42) | 0.5131 vs 0.5000 (+0.0131): beats, noise (boot z +0.94) | 0.5328 vs 0.5000 (+0.0328): beats (boot z +2.51) |
| class_prior | direction/brier | 0.2496 vs 0.2499 (+0.0003): beats, noise (DM z +1.68) | 0.2500 vs 0.2499 (-0.0000): does not beat, noise (DM z -0.29) | 0.2498 vs 0.2500 (+0.0002): beats (DM z +2.53) |
| class_prior | direction/ece_pos | 0.0228 vs 0.0117 (-0.0111): does not beat, noise (boot z -1.10) | 0.0157 vs 0.0127 (-0.0030): does not beat, noise (boot z -0.70) | 0.0192 vs 0.0133 (-0.0059): does not beat, noise (boot z -0.65) |
| class_prior | direction/acc | 0.5283 vs 0.5144 (+0.0139): beats, noise (DM z +0.89) | 0.4945 vs 0.5153 (-0.0208): does not beat, noise (DM z -0.90) | 0.5216 vs 0.5136 (+0.0080): beats, noise (DM z +0.42) |
| class_prior | direction/bal_acc | 0.5269 vs 0.5000 (+0.0269): beats (boot z +2.50) | 0.4994 vs 0.5000 (-0.0006): does not beat, noise (boot z -0.06) | 0.5206 vs 0.5000 (+0.0206): beats (boot z +2.05) |
| zero_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): does not beat | 142.07 vs 142.07 (+0.00, +0.00%): beats, noise (DM z +1.19) | 162.99 vs 162.99 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): does not beat | 96.49 vs 96.49 (+0.00, +0.00%): beats, noise (DM z +0.06) | 111.55 vs 111.55 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): beats, noise (DM z +0.18) | 142.07 vs 142.07 (+0.00, +0.00%): beats, noise (DM z +0.94) | 162.99 vs 162.99 (+0.00, +0.00%): beats, noise (DM z +0.21) |
| mean_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): beats, noise (DM z +1.42) | 96.49 vs 96.49 (+0.00, +0.00%): beats, noise (DM z +0.86) | 111.55 vs 111.56 (+0.00, +0.00%): beats, noise (DM z +1.07) |
| const_var | variance/crps | 60.67 vs 64.81 (+4.14, +6.39%): beats (DM z +18.99) | 75.24 vs 79.77 (+4.53, +5.68%): beats (DM z +16.79) | 86.05 vs 91.79 (+5.73, +6.25%): beats (DM z +12.48) |
| const_var | variance/nll | 6.1490 vs 6.2818 (+0.1327): beats (DM z +13.49) | 6.3683 vs 6.4835 (+0.1151): beats (DM z +12.74) | 6.4924 vs 6.6214 (+0.1289): beats (DM z +8.88) |
| const_var | variance/pit_ks | 0.1095 vs 0.1504 (+0.0410): beats (boot z +12.78) | 0.1139 vs 0.1487 (+0.0347): beats (boot z +13.39) | 0.1013 vs 0.1489 (+0.0475): beats (boot z +11.14) |
| const_var | variance/corr_var_err2_spearman | 0.2303 vs 0.0000 (+0.2303): beats (boot z +10.36) | 0.2157 vs 0.0000 (+0.2157): beats (boot z +8.83) | 0.2072 vs 0.0000 (+0.2072): beats (boot z +7.86) |

## Backtest (costs included)

- n_trades: 449
- total_return: 0.0358
- sharpe_net: 5.4521
- sharpe_gross: 5.4521
- sortino: 7.7387
- max_drawdown: 0.0335
- hit_rate: 0.5546
- hit_rate_gross: 0.5546
- profit_factor: 1.1328
- avg_hold_bars: 10.0757
- exposure: 0.3046
- turnover: 899.6578
- fees_paid: 0.0000
- traded_notional: 8996299.1931
- breakeven_cost_bps: 0.7956
- gross_edge_per_trade_bps: 0.8018
- costs_paid: 0.0000
- gross_pnl: 357.8537
- net_pnl: 357.8537

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 304.6007, indicator 317.5479 (clip 20).
Clipped steps over the run: main 26.0000, indicator 40.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 49.1900 / 27.6571 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3878.0000 / 4151.0000 / 4264.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 9.1743 / 8.5188 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3850.0000 / 4089.0000 / 4252.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 29.5948 / 55.7754 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3860.0000 / 4181.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.8974 / 27.8959 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4707.0000 / 4953.0000 / 5095.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.4707 / 25.5000 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3888.0000 / 4110.0000 / 4233.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.9121 / 45.5339 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3929.0000 / 4145.0000 / 4299.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 109.5327 / 312.7807 | 3.0000 / 11.0000 | 7.0% / 25.6% | 0.0000 | 4073.0000 / 4288.0000 / 4433.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 30.2953 / 77.9358 | 4.0000 / 5.0000 | 9.3% / 11.6% | 0.0000 | 3933.0000 / 4179.0000 / 4306.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 304.6007 / 317.5479 | 17.0000 / 15.0000 | 39.5% / 34.9% | 0.0000 | 3891.0000 / 4144.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.031 (corr skip/tower=-0.770), h1=1.237 (corr skip/tower=-0.795), h2=0.790 (corr skip/tower=-0.422).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-20T15:53:00 .. 2026-04-30T23:23:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6004, long_above 0.5039, short_below 0.4956, median 0.5001. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.58% | +5.45 | +3.35% | 449 |
| buy and hold | +0.99% | +1.18 | +5.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.14% .. +5.09%) | -0.43% | -0.77 | | |

The random null enters at the strategy's rate (0.0435 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 87% of its seeds on net return, 82% on net Sharpe and 87% on gross return.
