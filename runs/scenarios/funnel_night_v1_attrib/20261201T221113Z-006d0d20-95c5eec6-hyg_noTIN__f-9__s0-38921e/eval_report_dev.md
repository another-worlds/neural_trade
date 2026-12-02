# Evaluation report - dev split - run `20261201T221113Z-006d0d20-95c5eec6-hyg_noTIN__f-9__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.5371 | 0.6191 | 0.6189 |
| accuracy | 0.5401 | 0.5262 | 0.5264 |
| balanced accuracy | 0.5393 | 0.5228 | 0.5240 |
| precision (up) | 0.5484 | 0.5324 | 0.5295 |
| recall / sensitivity (up) | 0.5754 | 0.6413 | 0.6424 |
| specificity (down) | 0.5031 | 0.4043 | 0.4056 |
| F1 (up) | 0.5616 | 0.5818 | 0.5805 |
| MCC | 0.0787 | 0.0470 | 0.0494 |
| AUC | 0.5535 | 0.5464 | 0.5415 |
| Brier | 0.2491 | 0.2489 | 0.2488 |
| ECE (positive class) | 0.0321 | 0.0153 | 0.0132 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 3410 / 2808 / 2843 / 2516 | 3996 / 3509 / 2382 / 2235 | 4087 / 3631 / 2478 / 2275 |
| Gaussian readout: calls up | 0.8498 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0033 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4910 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0041 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.8498 | 0.8854 | 0.9056 |
| Gaussian readout of the raw heads: MCC | -0.0033 | -0.0047 | 0.0129 |
| Gaussian readout of the raw heads: AUC | 0.4910 | 0.5072 | 0.5087 |
| Gaussian readout of the raw heads: Brier | 0.2518 | 0.2504 | 0.2510 |
| Gaussian readout of the raw heads: ECE | 0.0338 | 0.0258 | 0.0285 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.62 | 213.39 | 246.28 |
| RMSE ($), raw heads | 176.16 | 213.93 | 246.81 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.82 | 148.95 | 171.67 |
| MAE ($), raw heads | 123.29 | 148.90 | 171.84 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0001 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0063 | -0.0051 | -0.0044 |
| EV, served | 0.0001 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0026 | -0.0009 | 0.0018 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0098 | 0.0173 | 0.0443 |
| corr, Spearman, raw heads | 0.0053 | 0.0428 | 0.0620 |
| mean predicted ($), served | 2.33 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 10.68 | 13.90 | 19.37 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.8636 | 0.8832 | 0.8981 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.2177 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 90.77 | 110.86 | 127.90 |
| CRPSS vs constant variance | 0.0173 | 0.0143 | 0.0140 |
| NLL | 6.5292 | 6.7297 | 6.8812 |
| PIT KS | 0.0581 | 0.0593 | 0.0502 |
| var / err^2 Spearman | 0.2839 | 0.2620 | 0.2490 |
| coverage of the 90% interval | 0.9125 | 0.9086 | 0.9119 |
| width of the 90% interval ($) | 563.44 | 688.18 | 799.80 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0423 | [0.0170, 0.0670] | WORKS |
| h1 | 0.0660 | [0.0380, 0.0982] | WORKS |
| h2 | 0.0527 | [0.0213, 0.0872] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.218 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5008 | n/a (beta = 0: served delta is 0) | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.7928 | n/a (beta = 0: served delta is 0) | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.4072 | n/a (beta = 0: served delta is 0) | 0.2860 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5190 | 0.6940 | 0.6796 | 0.4291 |
| expected if the two signs were independent | 0.5159 | 0.5851 | 0.5886 | 0.3779 |

- P(up) unanimity (all three horizons call the same side): 0.8336

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0787 vs 0.0691 (+0.0096): beats, noise (boot z +1.42) | 0.0470 vs 0.0496 (-0.0026): does not beat, noise (boot z -0.21) | 0.0494 vs 0.0527 (-0.0033): does not beat, noise (boot z -0.30) |
| logreg_lags | direction/auc | 0.5535 vs 0.5537 (-0.0002): does not beat, noise (boot z -0.12) | 0.5464 vs 0.5520 (-0.0056): does not beat, noise (boot z -1.74) | 0.5415 vs 0.5501 (-0.0086): does not beat, significantly worse (boot z -2.17) |
| logreg_lags | direction/brier | 0.2491 vs 0.2483 (-0.0008): does not beat, significantly worse (DM z -2.48) | 0.2489 vs 0.2481 (-0.0008): does not beat, noise (DM z -1.93) | 0.2488 vs 0.2480 (-0.0008): does not beat, noise (DM z -1.56) |
| logreg_lags | direction/ece_pos | 0.0321 vs 0.0180 (-0.0141): does not beat, significantly worse (boot z -2.83) | 0.0153 vs 0.0061 (-0.0092): does not beat, noise (boot z -1.09) | 0.0132 vs 0.0084 (-0.0048): does not beat, noise (boot z -0.47) |
| logreg_lags | direction/acc | 0.5401 vs 0.5365 (+0.0036): beats, noise (DM z +0.84) | 0.5262 vs 0.5285 (-0.0023): does not beat, noise (DM z -0.34) | 0.5264 vs 0.5279 (-0.0015): does not beat, noise (DM z -0.22) |
| logreg_lags | direction/bal_acc | 0.5393 vs 0.5332 (+0.0061): beats, noise (boot z +1.76) | 0.5228 vs 0.5214 (+0.0014): beats, noise (boot z +0.24) | 0.5240 vs 0.5230 (+0.0010): beats, noise (boot z +0.19) |
| class_prior | direction/mcc | 0.0787 vs 0.0000 (+0.0787): beats (boot z +4.71) | 0.0470 vs 0.0000 (+0.0470): beats (boot z +2.18) | 0.0494 vs 0.0000 (+0.0494): beats (boot z +2.11) |
| class_prior | direction/auc | 0.5535 vs 0.5000 (+0.0535): beats (boot z +5.08) | 0.5464 vs 0.5000 (+0.0464): beats (boot z +3.44) | 0.5415 vs 0.5000 (+0.0415): beats (boot z +2.82) |
| class_prior | direction/brier | 0.2491 vs 0.2499 (+0.0008): beats (DM z +3.67) | 0.2489 vs 0.2498 (+0.0009): beats (DM z +2.47) | 0.2488 vs 0.2499 (+0.0011): beats (DM z +2.49) |
| class_prior | direction/ece_pos | 0.0321 vs 0.0064 (-0.0257): does not beat, significantly worse (boot z -2.43) | 0.0153 vs 0.0027 (-0.0126): does not beat, noise (boot z -1.36) | 0.0132 vs 0.0020 (-0.0112): does not beat, noise (boot z -1.12) |
| class_prior | direction/acc | 0.5401 vs 0.5119 (+0.0282): beats (DM z +2.08) | 0.5262 vs 0.5140 (+0.0121): beats, noise (DM z +0.81) | 0.5264 vs 0.5101 (+0.0163): beats, noise (DM z +1.00) |
| class_prior | direction/bal_acc | 0.5393 vs 0.5000 (+0.0393): beats (boot z +4.71) | 0.5228 vs 0.5000 (+0.0228): beats (boot z +2.18) | 0.5240 vs 0.5000 (+0.0240): beats (boot z +2.11) |
| zero_delta | delta/rmse | 175.62 vs 175.61 (-0.01, -0.00%): does not beat, noise (DM z -0.11) | 213.39 vs 213.39 (+0.00, +0.00%): does not beat | 246.28 vs 246.28 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 122.82 vs 122.85 (+0.03, +0.03%): beats, noise (DM z +0.57) | 148.95 vs 148.95 (+0.00, +0.00%): does not beat | 171.67 vs 171.67 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 175.62 vs 175.61 (-0.01, -0.00%): does not beat, noise (DM z -0.08) | 213.39 vs 213.39 (+0.00, +0.00%): beats, noise (DM z +0.10) | 246.28 vs 246.28 (+0.01, +0.00%): beats, noise (DM z +0.11) |
| mean_delta | delta/mae | 122.82 vs 122.87 (+0.05, +0.04%): beats, noise (DM z +0.70) | 148.95 vs 148.97 (+0.03, +0.02%): beats, noise (DM z +1.03) | 171.67 vs 171.71 (+0.04, +0.02%): beats, noise (DM z +0.88) |
| const_var | variance/crps | 90.77 vs 92.37 (+1.59, +1.73%): beats (DM z +4.81) | 110.86 vs 112.47 (+1.61, +1.43%): beats (DM z +3.28) | 127.90 vs 129.71 (+1.81, +1.40%): beats (DM z +2.54) |
| const_var | variance/nll | 6.5292 vs 6.5876 (+0.0584): beats (DM z +2.99) | 6.7297 vs 6.7821 (+0.0524): beats (DM z +2.46) | 6.8812 vs 6.9254 (+0.0443): beats, noise (DM z +1.67) |
| const_var | variance/pit_ks | 0.0581 vs 0.0644 (+0.0063): beats, noise (boot z +0.68) | 0.0593 vs 0.0740 (+0.0146): beats, noise (boot z +1.91) | 0.0502 vs 0.0767 (+0.0265): beats (boot z +3.17) |
| const_var | variance/corr_var_err2_spearman | 0.2839 vs 0.0000 (+0.2839): beats (boot z +10.41) | 0.2620 vs 0.0000 (+0.2620): beats (boot z +8.73) | 0.2490 vs 0.0000 (+0.2490): beats (boot z +7.68) |

## Backtest (costs included)

- n_trades: 515
- total_return: 0.0244
- sharpe_net: 2.2394
- sharpe_gross: 2.2394
- sortino: 3.0471
- max_drawdown: 0.0574
- hit_rate: 0.6388
- hit_rate_gross: 0.6388
- profit_factor: 1.0426
- avg_hold_bars: 8.6447
- exposure: 0.2998
- turnover: 1072.2212
- fees_paid: 0.0000
- traded_notional: 10721396.8285
- breakeven_cost_bps: 0.4552
- gross_edge_per_trade_bps: 0.5126
- costs_paid: 0.0000
- gross_pnl: 244.0255
- net_pnl: 244.0255

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 123.8551, indicator 2187.9463 (clip 20).
Clipped steps over the run: main 13.0000, indicator 22.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.1854 / 11.9729 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 7.1443 / 4.0668 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.9749 / 25.6959 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.1362 / 22.4451 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.1482 / 18.2994 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 10.3597 / 14.4647 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 123.8551 / 300.1517 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 26.5248 / 131.8138 | 3.0000 / 6.0000 | 7.0% / 14.0% | 0.0000 | 3331.0000 / 3613.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 84.5764 / 2187.9463 | 7.0000 / 10.0000 | 16.3% / 23.3% | 0.0000 | 3321.0000 / 3609.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.985 (corr skip/tower=0.154), h1=1.019 (corr skip/tower=-0.307), h2=1.002 (corr skip/tower=-0.232).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.676, long_above 0.5213, short_below 0.4872, median 0.5007. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.44% | +2.24 | +5.74% | 515 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.25% .. +9.46%) | +0.53% | +0.57 | | |

The random null enters at the strategy's rate (0.0495 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 66% of its seeds on net return, 60% on net Sharpe and 66% on gross return.
