# Evaluation report - dev split - run `20261201T223145Z-006d0d20-2ce316c2-hyg_noLET__f-8__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.3898 | 0.4131 | 0.3845 |
| accuracy | 0.5097 | 0.5158 | 0.5133 |
| balanced accuracy | 0.5096 | 0.5165 | 0.5138 |
| precision (up) | 0.5117 | 0.5241 | 0.5201 |
| recall / sensitivity (up) | 0.3994 | 0.4295 | 0.3983 |
| specificity (down) | 0.6198 | 0.6036 | 0.6294 |
| F1 (up) | 0.4486 | 0.4721 | 0.4511 |
| MCC | 0.0197 | 0.0336 | 0.0284 |
| AUC | 0.5171 | 0.5274 | 0.5268 |
| Brier | 0.2496 | 0.2493 | 0.2491 |
| ECE (positive class) | 0.0098 | 0.0076 | 0.0100 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2203 / 2102 / 3427 / 3313 | 2530 / 2297 / 3498 / 3361 | 2453 / 2263 / 3843 / 3706 |
| Gaussian readout: calls up | 0.4377 | 0.3426 | 0.4665 |
| Gaussian readout: MCC | 0.0372 | 0.0381 | 0.0564 |
| Gaussian readout: AUC | 0.5139 | 0.5205 | 0.5255 |
| Gaussian readout: Brier | 0.2502 | 0.2499 | 0.2497 |
| Gaussian readout: ECE | 0.0089 | 0.0056 | 0.0154 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.49 | 188.92 | 216.74 |
| RMSE ($), raw heads | 159.48 | 194.72 | 222.60 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.88 | 132.39 | 152.99 |
| MAE ($), raw heads | 111.34 | 136.73 | 156.66 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0020 | -0.0006 | 0.0002 |
| skill vs zero, raw heads | -0.0541 | -0.0630 | -0.0545 |
| EV, served | -0.0019 | -0.0006 | 0.0004 |
| EV, raw heads | -0.0523 | -0.0630 | -0.0528 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0045 | 0.0081 | 0.0235 |
| corr, Spearman, raw heads | 0.0145 | 0.0271 | 0.0371 |
| mean predicted ($), served | 1.01 | -0.04 | 1.09 |
| mean predicted ($), raw heads | 5.81 | -0.33 | 7.35 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.4316 | 0.3343 | 0.4615 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.1736 | 0.1336 | 0.1480 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.06 | 97.79 | 112.08 |
| CRPSS vs constant variance | 0.0159 | 0.0126 | 0.0153 |
| NLL | 6.3835 | 6.5922 | 6.7318 |
| PIT KS | 0.0496 | 0.0477 | 0.0429 |
| var / err^2 Spearman | 0.3094 | 0.2739 | 0.2704 |
| coverage of the 90% interval | 0.9012 | 0.9031 | 0.9054 |
| width of the 90% interval ($) | 473.85 | 586.74 | 685.46 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0251 | [-0.0069, 0.0562] | NOISE |
| h1 | 0.0401 | [0.0042, 0.0796] | WORKS |
| h2 | 0.0398 | [0.0045, 0.0769] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.174 / h1 0.134 / h2 0.148) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8371 | 0.7418 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.6216 | 0.7002 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.4838 | 0.4820 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6286 | 0.7434 | 0.7012 | 0.5205 |
| expected if the two signs were independent | 0.5166 | 0.5315 | 0.5093 | 0.3567 |

- P(up) unanimity (all three horizons call the same side): 0.8566

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0197 vs 0.0272 (-0.0075): does not beat, noise (boot z -0.72) | 0.0336 vs 0.0519 (-0.0183): does not beat, noise (boot z -1.43) | 0.0284 vs 0.0380 (-0.0096): does not beat, noise (boot z -0.61) |
| logreg_lags | direction/auc | 0.5171 vs 0.5190 (-0.0019): does not beat, noise (boot z -0.76) | 0.5274 vs 0.5338 (-0.0065): does not beat, noise (boot z -1.56) | 0.5268 vs 0.5302 (-0.0034): does not beat, noise (boot z -0.85) |
| logreg_lags | direction/brier | 0.2496 vs 0.2503 (+0.0006): beats, noise (DM z +1.18) | 0.2493 vs 0.2496 (+0.0004): beats, noise (DM z +0.52) | 0.2491 vs 0.2501 (+0.0010): beats, noise (DM z +0.92) |
| logreg_lags | direction/ece_pos | 0.0098 vs 0.0205 (+0.0108): beats, noise (boot z +1.45) | 0.0076 vs 0.0132 (+0.0056): beats, noise (boot z +0.62) | 0.0100 vs 0.0240 (+0.0139): beats, noise (boot z +1.11) |
| logreg_lags | direction/acc | 0.5097 vs 0.5135 (-0.0038): does not beat, noise (DM z -0.63) | 0.5158 vs 0.5263 (-0.0104): does not beat, noise (DM z -1.26) | 0.5133 vs 0.5190 (-0.0057): does not beat, noise (DM z -0.51) |
| logreg_lags | direction/bal_acc | 0.5096 vs 0.5136 (-0.0040): does not beat, noise (boot z -0.77) | 0.5165 vs 0.5257 (-0.0092): does not beat, noise (boot z -1.45) | 0.5138 vs 0.5186 (-0.0047): does not beat, noise (boot z -0.62) |
| class_prior | direction/mcc | 0.0197 vs 0.0000 (+0.0197): beats, noise (boot z +1.04) | 0.0336 vs 0.0000 (+0.0336): beats, noise (boot z +1.44) | 0.0284 vs 0.0000 (+0.0284): beats, noise (boot z +1.12) |
| class_prior | direction/auc | 0.5171 vs 0.5000 (+0.0171): beats, noise (boot z +1.55) | 0.5274 vs 0.5000 (+0.0274): beats, noise (boot z +1.90) | 0.5268 vs 0.5000 (+0.0268): beats, noise (boot z +1.70) |
| class_prior | direction/brier | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.70) | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +0.93) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.22) |
| class_prior | direction/ece_pos | 0.0098 vs 0.0015 (-0.0083): does not beat, noise (boot z -1.18) | 0.0076 vs 0.0014 (-0.0062): does not beat, noise (boot z -0.98) | 0.0100 vs 0.0022 (-0.0078): does not beat, noise (boot z -0.89) |
| class_prior | direction/acc | 0.5097 vs 0.4994 (+0.0103): beats, noise (DM z +0.58) | 0.5158 vs 0.5041 (+0.0117): beats, noise (DM z +0.57) | 0.5133 vs 0.5022 (+0.0112): beats, noise (DM z +0.47) |
| class_prior | direction/bal_acc | 0.5096 vs 0.5000 (+0.0096): beats, noise (boot z +1.04) | 0.5165 vs 0.5000 (+0.0165): beats, noise (boot z +1.44) | 0.5138 vs 0.5000 (+0.0138): beats, noise (boot z +1.12) |
| zero_delta | delta/rmse | 155.49 vs 155.33 (-0.15, -0.10%): does not beat, noise (DM z -0.95) | 188.92 vs 188.86 (-0.06, -0.03%): does not beat, noise (DM z -0.31) | 216.74 vs 216.76 (+0.03, +0.01%): beats, noise (DM z +0.09) |
| zero_delta | delta/mae | 108.88 vs 108.76 (-0.11, -0.11%): does not beat, noise (DM z -0.97) | 132.39 vs 132.39 (+0.00, +0.00%): beats, noise (DM z +0.01) | 152.99 vs 153.19 (+0.19, +0.13%): beats, noise (DM z +0.93) |
| mean_delta | delta/rmse | 155.49 vs 155.33 (-0.15, -0.10%): does not beat, noise (DM z -0.95) | 188.92 vs 188.86 (-0.06, -0.03%): does not beat, noise (DM z -0.31) | 216.74 vs 216.76 (+0.03, +0.01%): beats, noise (DM z +0.09) |
| mean_delta | delta/mae | 108.88 vs 108.76 (-0.11, -0.11%): does not beat, noise (DM z -0.97) | 132.39 vs 132.39 (+0.00, +0.00%): beats, noise (DM z +0.01) | 152.99 vs 153.19 (+0.19, +0.13%): beats, noise (DM z +0.93) |
| const_var | variance/crps | 80.06 vs 81.35 (+1.29, +1.59%): beats (DM z +4.87) | 97.79 vs 99.04 (+1.25, +1.26%): beats (DM z +3.80) | 112.08 vs 113.83 (+1.74, +1.53%): beats (DM z +4.62) |
| const_var | variance/nll | 6.3835 vs 6.4797 (+0.0963): beats (DM z +5.05) | 6.5922 vs 6.6737 (+0.0816): beats (DM z +4.05) | 6.7318 vs 6.8097 (+0.0779): beats (DM z +3.61) |
| const_var | variance/pit_ks | 0.0496 vs 0.0395 (-0.0101): does not beat, noise (boot z -1.74) | 0.0477 vs 0.0423 (-0.0054): does not beat, noise (boot z -1.25) | 0.0429 vs 0.0396 (-0.0033): does not beat, noise (boot z -0.54) |
| const_var | variance/corr_var_err2_spearman | 0.3094 vs 0.0000 (+0.3094): beats (boot z +11.70) | 0.2739 vs 0.0000 (+0.2739): beats (boot z +9.81) | 0.2704 vs 0.0000 (+0.2704): beats (boot z +9.25) |

## Backtest (costs included)

- n_trades: 393
- total_return: 0.0008
- sharpe_net: 0.2534
- sharpe_gross: 0.2534
- sortino: 0.3542
- max_drawdown: 0.0403
- hit_rate: 0.5522
- hit_rate_gross: 0.5522
- profit_factor: 1.0019
- avg_hold_bars: 12.5140
- exposure: 0.3312
- turnover: 778.6302
- fees_paid: 0.0000
- traded_notional: 7785863.4777
- breakeven_cost_bps: 0.0198
- gross_edge_per_trade_bps: 0.0578
- costs_paid: 0.0000
- gross_pnl: 7.7058
- net_pnl: 7.7058

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 94.2679, indicator 466.8488 (clip 20).
Clipped steps over the run: main 3.0000, indicator 22.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8752 / 9.1303 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5196 / 5.4675 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 11.1485 / 13.9570 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.6305 / 21.0203 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 17.7621 / 59.6831 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.6320 / 86.8188 | 0.0000 / 5.0000 | 0.0% / 11.6% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 73.5395 / 145.3029 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 94.2679 / 466.8488 | 1.0000 / 9.0000 | 2.3% / 20.9% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.957 (corr skip/tower=0.270), h1=0.773 (corr skip/tower=0.483), h2=0.919 (corr skip/tower=0.313).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.287, long_above 0.5310, short_below 0.4715, median 0.4952. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.08% | +0.25 | +4.03% | 393 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.38% .. +6.45%) | -0.21% | -0.20 | | |

The random null enters at the strategy's rate (0.0396 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 51% of its seeds on net return, 51% on net Sharpe and 51% on gross return.
