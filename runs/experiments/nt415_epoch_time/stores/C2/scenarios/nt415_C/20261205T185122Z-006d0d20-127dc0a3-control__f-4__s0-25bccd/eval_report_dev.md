# Evaluation report - dev split - run `20261205T185122Z-006d0d20-127dc0a3-control__f-4__s0-25bccd`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5361 | 0.5909 | 0.4750 |
| accuracy | 0.5210 | 0.5223 | 0.5186 |
| balanced accuracy | 0.5215 | 0.5221 | 0.5186 |
| precision (up) | 0.5126 | 0.5196 | 0.5209 |
| recall / sensitivity (up) | 0.5579 | 0.6129 | 0.4936 |
| specificity (down) | 0.4851 | 0.4313 | 0.5436 |
| F1 (up) | 0.5343 | 0.5624 | 0.5069 |
| MCC | 0.0431 | 0.0450 | 0.0373 |
| AUC | 0.5288 | 0.5348 | 0.5277 |
| Brier | 0.2495 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0108 | 0.0137 | 0.0086 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2437 / 2317 / 2183 / 1931 | 3004 / 2777 / 2106 / 1897 | 2558 / 2353 / 2803 / 2624 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2021 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | -0.0058 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5057 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0054 |
| Gaussian readout of the raw heads: calls up | 0.0751 | 0.2015 | 0.2021 |
| Gaussian readout of the raw heads: MCC | 0.0368 | 0.0391 | -0.0058 |
| Gaussian readout of the raw heads: AUC | 0.5298 | 0.5312 | 0.5057 |
| Gaussian readout of the raw heads: Brier | 0.2506 | 0.2504 | 0.2549 |
| Gaussian readout of the raw heads: ECE | 0.0362 | 0.0320 | 0.0612 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.47 | 123.54 |
| RMSE ($), raw heads | 88.20 | 107.82 | 125.10 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.72 |
| MAE ($), raw heads | 60.93 | 74.47 | 87.17 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0001 |
| skill vs zero, raw heads | -0.0061 | -0.0066 | -0.0255 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0001 |
| EV, raw heads | 0.0036 | -0.0004 | -0.0149 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0602 | 0.0426 | 0.0093 |
| corr, Spearman, raw heads | 0.0462 | 0.0544 | 0.0112 |
| mean predicted ($), served | 0.00 | 0.00 | -0.41 |
| mean predicted ($), raw heads | -7.51 | -6.86 | -10.52 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.0729 | 0.2172 | 0.2064 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0387 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.98 | 55.27 | 63.85 |
| CRPSS vs constant variance | 0.0504 | 0.0453 | 0.0422 |
| NLL | 5.7905 | 6.0005 | 6.1526 |
| PIT KS | 0.0657 | 0.0666 | 0.0695 |
| var / err^2 Spearman | 0.3466 | 0.3221 | 0.3274 |
| coverage of the 90% interval | 0.8930 | 0.8931 | 0.8954 |
| width of the 90% interval ($) | 264.29 | 329.73 | 381.71 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0178 | [-0.0128, 0.0459] | NOISE |
| h1 | 0.0351 | [0.0052, 0.0645] | WORKS |
| h2 | 0.0224 | [-0.0135, 0.0567] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.039) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5103 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.8208 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.4020 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4885 | 0.5355 | 0.6205 | 0.3530 |
| expected if the two signs were independent | 0.4477 | 0.4341 | 0.5004 | 0.2759 |

- P(up) unanimity (all three horizons call the same side): 0.7869

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0431 vs 0.0405 (+0.0027): beats, noise (boot z +0.42) | 0.0450 vs 0.0507 (-0.0057): does not beat, noise (boot z -0.65) | 0.0373 vs 0.0409 (-0.0036): does not beat, noise (boot z -0.38) |
| logreg_lags | direction/auc | 0.5288 vs 0.5252 (+0.0036): beats, noise (boot z +1.76) | 0.5348 vs 0.5308 (+0.0040): beats, noise (boot z +1.38) | 0.5277 vs 0.5261 (+0.0016): beats, noise (boot z +0.34) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.03) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.48) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.25) |
| logreg_lags | direction/ece_pos | 0.0108 vs 0.0108 (-0.0001): does not beat, noise (boot z -0.01) | 0.0137 vs 0.0098 (-0.0040): does not beat, noise (boot z -0.79) | 0.0086 vs 0.0047 (-0.0039): does not beat, noise (boot z -0.91) |
| logreg_lags | direction/acc | 0.5210 vs 0.5201 (+0.0009): beats, noise (DM z +0.27) | 0.5223 vs 0.5253 (-0.0031): does not beat, noise (DM z -0.62) | 0.5186 vs 0.5204 (-0.0018): does not beat, noise (DM z -0.35) |
| logreg_lags | direction/bal_acc | 0.5215 vs 0.5202 (+0.0013): beats, noise (boot z +0.40) | 0.5221 vs 0.5253 (-0.0032): does not beat, noise (boot z -0.73) | 0.5186 vs 0.5204 (-0.0018): does not beat, noise (boot z -0.38) |
| class_prior | direction/mcc | 0.0431 vs 0.0000 (+0.0431): beats, noise (boot z +1.94) | 0.0450 vs 0.0000 (+0.0450): beats (boot z +1.98) | 0.0373 vs 0.0000 (+0.0373): beats, noise (boot z +1.53) |
| class_prior | direction/auc | 0.5288 vs 0.5000 (+0.0288): beats (boot z +2.09) | 0.5348 vs 0.5000 (+0.0348): beats (boot z +2.42) | 0.5277 vs 0.5000 (+0.0277): beats, noise (boot z +1.79) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.59) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.81) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.37) |
| class_prior | direction/ece_pos | 0.0108 vs 0.0078 (-0.0030): does not beat, noise (boot z -0.38) | 0.0137 vs 0.0001 (-0.0136): does not beat, noise (boot z -1.48) | 0.0086 vs 0.0019 (-0.0067): does not beat, noise (boot z -0.93) |
| class_prior | direction/acc | 0.5210 vs 0.4926 (+0.0284): beats, noise (DM z +1.69) | 0.5223 vs 0.5009 (+0.0214): beats, noise (DM z +1.25) | 0.5186 vs 0.4987 (+0.0198): beats, noise (DM z +0.95) |
| class_prior | direction/bal_acc | 0.5215 vs 0.5000 (+0.0215): beats, noise (boot z +1.94) | 0.5221 vs 0.5000 (+0.0221): beats (boot z +1.98) | 0.5186 vs 0.5000 (+0.0186): beats, noise (boot z +1.53) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.54 vs 123.54 (-0.00, -0.00%): does not beat, noise (DM z -0.18) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.72 vs 85.71 (-0.01, -0.01%): does not beat, noise (DM z -0.33) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.54 vs 123.58 (+0.04, +0.03%): beats, noise (DM z +0.83) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.72 vs 85.74 (+0.02, +0.02%): beats, noise (DM z +0.49) |
| const_var | variance/crps | 44.98 vs 47.37 (+2.39, +5.04%): beats (DM z +14.62) | 55.27 vs 57.89 (+2.63, +4.53%): beats (DM z +12.46) | 63.85 vs 66.66 (+2.81, +4.22%): beats (DM z +11.40) |
| const_var | variance/nll | 5.7905 vs 5.9261 (+0.1355): beats (DM z +10.63) | 6.0005 vs 6.1233 (+0.1228): beats (DM z +9.04) | 6.1526 vs 6.2611 (+0.1085): beats (DM z +7.92) |
| const_var | variance/pit_ks | 0.0657 vs 0.1063 (+0.0406): beats (boot z +8.31) | 0.0666 vs 0.1055 (+0.0390): beats (boot z +9.18) | 0.0695 vs 0.1009 (+0.0314): beats (boot z +8.29) |
| const_var | variance/corr_var_err2_spearman | 0.3466 vs 0.0000 (+0.3466): beats (boot z +13.24) | 0.3221 vs 0.0000 (+0.3221): beats (boot z +11.53) | 0.3274 vs 0.0000 (+0.3274): beats (boot z +10.91) |

## Backtest (costs included)

- n_trades: 432
- total_return: 0.0175
- sharpe_net: 2.8887
- sharpe_gross: 2.8887
- sortino: 3.9253
- max_drawdown: 0.0459
- hit_rate: 0.6389
- hit_rate_gross: 0.6389
- profit_factor: 1.0610
- avg_hold_bars: 9.6343
- exposure: 0.2803
- turnover: 870.4530
- fees_paid: 0.0000
- traded_notional: 8704508.7252
- breakeven_cost_bps: 0.4014
- gross_edge_per_trade_bps: 0.4166
- costs_paid: 0.0000
- gross_pnl: 174.6837
- net_pnl: 174.6837

## Training health

6 epoch(s). Pre-clip gradient norm maximum over the run: main 31.3229, indicator 29.9575 (clip 20).
Clipped steps over the run: main 3.0000, indicator 2.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3229 / 7.8947 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.2755 / 13.1768 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.6646 / 2.2624 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.3699 / 13.2494 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 31.0448 / 29.9575 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.0923 / 25.6429 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.975 (corr skip/tower=0.224), h1=0.992 (corr skip/tower=0.118), h2=0.967 (corr skip/tower=0.004).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.877, long_above 0.5150, short_below 0.4832, median 0.5001. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.75% | +2.89 | +4.59% | 432 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.24% .. +4.33%) | -0.10% | -0.15 | | |

The random null enters at the strategy's rate (0.0404 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 77% of its seeds on net return, 72% on net Sharpe and 77% on gross return.
