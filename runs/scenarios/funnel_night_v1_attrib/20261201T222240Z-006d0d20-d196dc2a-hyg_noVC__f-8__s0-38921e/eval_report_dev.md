# Evaluation report - dev split - run `20261201T222240Z-006d0d20-d196dc2a-hyg_noVC__f-8__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.4179 | 0.4897 | 0.4209 |
| accuracy | 0.5118 | 0.5153 | 0.5172 |
| balanced accuracy | 0.5117 | 0.5154 | 0.5176 |
| precision (up) | 0.5134 | 0.5198 | 0.5231 |
| recall / sensitivity (up) | 0.4297 | 0.5050 | 0.4384 |
| specificity (down) | 0.5938 | 0.5258 | 0.5968 |
| F1 (up) | 0.4678 | 0.5123 | 0.4770 |
| MCC | 0.0238 | 0.0308 | 0.0356 |
| AUC | 0.5176 | 0.5293 | 0.5276 |
| Brier | 0.2497 | 0.2492 | 0.2491 |
| ECE (positive class) | 0.0094 | 0.0076 | 0.0072 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2370 / 2246 / 3283 / 3146 | 2975 / 2748 / 3047 / 2916 | 2700 / 2462 / 3644 / 3459 |
| Gaussian readout: calls up | 0.4072 | 0.3544 | 0.3949 |
| Gaussian readout: MCC | 0.0360 | 0.0512 | 0.0477 |
| Gaussian readout: AUC | 0.5187 | 0.5277 | 0.5289 |
| Gaussian readout: Brier | 0.2499 | 0.2496 | 0.2495 |
| Gaussian readout: ECE | 0.0047 | 0.0102 | 0.0072 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.32 | 188.85 | 216.76 |
| RMSE ($), raw heads | 156.51 | 192.20 | 221.77 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.76 | 132.28 | 152.97 |
| MAE ($), raw heads | 109.72 | 134.88 | 156.45 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0002 | 0.0002 | 0.0000 |
| skill vs zero, raw heads | -0.0152 | -0.0356 | -0.0468 |
| EV, served | 0.0002 | 0.0002 | -0.0000 |
| EV, raw heads | -0.0152 | -0.0354 | -0.0467 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0215 | 0.0193 | 0.0201 |
| corr, Spearman, raw heads | 0.0295 | 0.0345 | 0.0299 |
| mean predicted ($), served | 0.05 | -0.76 | -0.75 |
| mean predicted ($), raw heads | 0.22 | -4.62 | -4.37 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.3938 | 0.3407 | 0.3841 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.2501 | 0.1638 | 0.1709 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.21 | 98.07 | 112.58 |
| CRPSS vs constant variance | 0.0141 | 0.0099 | 0.0110 |
| NLL | 6.3980 | 6.6092 | 6.7496 |
| PIT KS | 0.0459 | 0.0487 | 0.0470 |
| var / err^2 Spearman | 0.2889 | 0.2619 | 0.2544 |
| coverage of the 90% interval | 0.9011 | 0.9031 | 0.9058 |
| width of the 90% interval ($) | 472.79 | 585.67 | 684.18 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0145 | [-0.0138, 0.0470] | NOISE |
| h1 | 0.0424 | [0.0063, 0.0831] | WORKS |
| h2 | 0.0253 | [-0.0117, 0.0623] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.250 / h1 0.164 / h2 0.171) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8589 | 0.7072 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.7278 | 0.7610 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.6158 | 0.5357 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6621 | 0.7628 | 0.7387 | 0.5408 |
| expected if the two signs were independent | 0.5207 | 0.5083 | 0.5200 | 0.3409 |

- P(up) unanimity (all three horizons call the same side): 0.8263

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0238 vs 0.0272 (-0.0034): does not beat, noise (boot z -0.40) | 0.0308 vs 0.0519 (-0.0211): does not beat, noise (boot z -1.36) | 0.0356 vs 0.0380 (-0.0024): does not beat, noise (boot z -0.17) |
| logreg_lags | direction/auc | 0.5176 vs 0.5190 (-0.0014): does not beat, noise (boot z -0.76) | 0.5293 vs 0.5338 (-0.0045): does not beat, noise (boot z -0.69) | 0.5276 vs 0.5302 (-0.0026): does not beat, noise (boot z -0.79) |
| logreg_lags | direction/brier | 0.2497 vs 0.2503 (+0.0006): beats, noise (DM z +1.32) | 0.2492 vs 0.2496 (+0.0004): beats, noise (DM z +0.61) | 0.2491 vs 0.2501 (+0.0010): beats, noise (DM z +0.98) |
| logreg_lags | direction/ece_pos | 0.0094 vs 0.0205 (+0.0112): beats, noise (boot z +1.70) | 0.0076 vs 0.0132 (+0.0056): beats, noise (boot z +0.90) | 0.0072 vs 0.0240 (+0.0168): beats, noise (boot z +1.45) |
| logreg_lags | direction/acc | 0.5118 vs 0.5135 (-0.0017): does not beat, noise (DM z -0.34) | 0.5153 vs 0.5263 (-0.0110): does not beat, noise (DM z -1.32) | 0.5172 vs 0.5190 (-0.0018): does not beat, noise (DM z -0.18) |
| logreg_lags | direction/bal_acc | 0.5117 vs 0.5136 (-0.0019): does not beat, noise (boot z -0.43) | 0.5154 vs 0.5257 (-0.0103): does not beat, noise (boot z -1.34) | 0.5176 vs 0.5186 (-0.0010): does not beat, noise (boot z -0.14) |
| class_prior | direction/mcc | 0.0238 vs 0.0000 (+0.0238): beats, noise (boot z +1.24) | 0.0308 vs 0.0000 (+0.0308): beats, noise (boot z +1.29) | 0.0356 vs 0.0000 (+0.0356): beats, noise (boot z +1.41) |
| class_prior | direction/auc | 0.5176 vs 0.5000 (+0.0176): beats, noise (boot z +1.57) | 0.5293 vs 0.5000 (+0.0293): beats (boot z +2.00) | 0.5276 vs 0.5000 (+0.0276): beats, noise (boot z +1.72) |
| class_prior | direction/brier | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.61) | 0.2492 vs 0.2500 (+0.0007): beats, noise (DM z +0.95) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.10) |
| class_prior | direction/ece_pos | 0.0094 vs 0.0015 (-0.0079): does not beat, noise (boot z -1.19) | 0.0076 vs 0.0014 (-0.0062): does not beat, noise (boot z -0.92) | 0.0072 vs 0.0022 (-0.0049): does not beat, noise (boot z -0.65) |
| class_prior | direction/acc | 0.5118 vs 0.4994 (+0.0124): beats, noise (DM z +0.72) | 0.5153 vs 0.5041 (+0.0112): beats, noise (DM z +0.58) | 0.5172 vs 0.5022 (+0.0151): beats, noise (DM z +0.66) |
| class_prior | direction/bal_acc | 0.5117 vs 0.5000 (+0.0117): beats, noise (boot z +1.24) | 0.5154 vs 0.5000 (+0.0154): beats, noise (boot z +1.29) | 0.5176 vs 0.5000 (+0.0176): beats, noise (boot z +1.41) |
| zero_delta | delta/rmse | 155.32 vs 155.33 (+0.02, +0.01%): beats, noise (DM z +0.12) | 188.85 vs 188.86 (+0.02, +0.01%): beats, noise (DM z +0.09) | 216.76 vs 216.76 (+0.00, +0.00%): beats, noise (DM z +0.01) |
| zero_delta | delta/mae | 108.76 vs 108.76 (+0.01, +0.01%): beats, noise (DM z +0.07) | 132.28 vs 132.39 (+0.11, +0.09%): beats, noise (DM z +0.77) | 152.97 vs 153.19 (+0.22, +0.14%): beats, noise (DM z +0.98) |
| mean_delta | delta/rmse | 155.32 vs 155.33 (+0.02, +0.01%): beats, noise (DM z +0.12) | 188.85 vs 188.86 (+0.02, +0.01%): beats, noise (DM z +0.09) | 216.76 vs 216.76 (+0.00, +0.00%): beats, noise (DM z +0.01) |
| mean_delta | delta/mae | 108.76 vs 108.76 (+0.01, +0.01%): beats, noise (DM z +0.07) | 132.28 vs 132.39 (+0.11, +0.09%): beats, noise (DM z +0.77) | 152.97 vs 153.19 (+0.22, +0.14%): beats, noise (DM z +0.97) |
| const_var | variance/crps | 80.21 vs 81.35 (+1.15, +1.41%): beats (DM z +4.87) | 98.07 vs 99.04 (+0.98, +0.99%): beats (DM z +2.96) | 112.58 vs 113.83 (+1.25, +1.10%): beats (DM z +2.72) |
| const_var | variance/nll | 6.3980 vs 6.4797 (+0.0817): beats (DM z +4.54) | 6.6092 vs 6.6737 (+0.0646): beats (DM z +3.06) | 6.7496 vs 6.8097 (+0.0600): beats (DM z +2.20) |
| const_var | variance/pit_ks | 0.0459 vs 0.0395 (-0.0064): does not beat, noise (boot z -1.48) | 0.0487 vs 0.0423 (-0.0064): does not beat, noise (boot z -1.56) | 0.0470 vs 0.0396 (-0.0074): does not beat, noise (boot z -1.37) |
| const_var | variance/corr_var_err2_spearman | 0.2889 vs 0.0000 (+0.2889): beats (boot z +11.17) | 0.2619 vs 0.0000 (+0.2619): beats (boot z +9.50) | 0.2544 vs 0.0000 (+0.2544): beats (boot z +8.89) |

## Backtest (costs included)

- n_trades: 436
- total_return: 0.0142
- sharpe_net: 1.5817
- sharpe_gross: 1.5817
- sortino: 2.2044
- max_drawdown: 0.0307
- hit_rate: 0.5826
- hit_rate_gross: 0.5826
- profit_factor: 1.0334
- avg_hold_bars: 12.2798
- exposure: 0.3605
- turnover: 876.3512
- fees_paid: 0.0000
- traded_notional: 8763358.7082
- breakeven_cost_bps: 0.3233
- gross_edge_per_trade_bps: 0.3576
- costs_paid: 0.0000
- gross_pnl: 141.6732
- net_pnl: 141.6732

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 44.9492, indicator 118.0175 (clip 20).
Clipped steps over the run: main 9.0000, indicator 20.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 44.9492 / 85.0248 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6230 / 8.1777 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.9817 / 4.7622 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.0763 / 11.1963 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 17.0120 / 18.8323 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 24.6158 / 118.0175 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 28.6339 / 109.3156 | 3.0000 / 9.0000 | 7.0% / 20.9% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 43.2878 / 105.1640 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.968 (corr skip/tower=0.213), h1=0.768 (corr skip/tower=0.186), h2=0.885 (corr skip/tower=0.369).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.256, long_above 0.5360, short_below 0.4732, median 0.4967. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.42% | +1.58 | +3.07% | 436 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.40% .. +8.42%) | +0.03% | +0.06 | | |

The random null enters at the strategy's rate (0.0459 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 62% of its seeds on net return, 60% on net Sharpe and 62% on gross return.
