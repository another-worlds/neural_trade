# Evaluation report - dev split - run `20261201T221754Z-006d0d20-bbacd18e-hyg_noLET__f-9__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.6218 | 0.6963 | 0.6457 |
| accuracy | 0.5413 | 0.5342 | 0.5336 |
| balanced accuracy | 0.5385 | 0.5287 | 0.5307 |
| precision (up) | 0.5428 | 0.5346 | 0.5339 |
| recall / sensitivity (up) | 0.6593 | 0.7241 | 0.6757 |
| specificity (down) | 0.4176 | 0.3332 | 0.3857 |
| F1 (up) | 0.5954 | 0.6151 | 0.5965 |
| MCC | 0.0793 | 0.0623 | 0.0642 |
| AUC | 0.5596 | 0.5594 | 0.5584 |
| Brier | 0.2491 | 0.2488 | 0.2483 |
| ECE (positive class) | 0.0338 | 0.0252 | 0.0204 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 3907 / 3291 / 2360 / 2019 | 4512 / 3928 / 1963 / 1719 | 4299 / 3753 / 2356 / 2063 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.6760 | 0.7671 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0438 | 0.0455 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5401 | 0.5377 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2494 | 0.2496 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0191 | 0.0196 |
| Gaussian readout of the raw heads: calls up | 0.7205 | 0.6760 | 0.7671 |
| Gaussian readout of the raw heads: MCC | 0.0233 | 0.0438 | 0.0455 |
| Gaussian readout of the raw heads: AUC | 0.5177 | 0.5401 | 0.5377 |
| Gaussian readout of the raw heads: Brier | 0.2518 | 0.2497 | 0.2522 |
| Gaussian readout of the raw heads: ECE | 0.0374 | 0.0357 | 0.0544 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.61 | 213.07 | 246.01 |
| RMSE ($), raw heads | 177.00 | 214.49 | 248.38 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.85 | 148.68 | 171.43 |
| MAE ($), raw heads | 123.73 | 149.95 | 174.18 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0030 | 0.0022 |
| skill vs zero, raw heads | -0.0159 | -0.0103 | -0.0172 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0030 | 0.0022 |
| EV, raw heads | -0.0116 | -0.0091 | -0.0087 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0269 | 0.0815 | 0.0874 |
| corr, Spearman, raw heads | 0.0347 | 0.0731 | 0.0656 |
| mean predicted ($), served | 0.00 | 0.79 | 1.44 |
| mean predicted ($), raw heads | 11.51 | 7.67 | 22.72 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.7245 | 0.6756 | 0.7649 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.1027 | 0.0632 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 90.20 | 109.78 | 126.83 |
| CRPSS vs constant variance | 0.0235 | 0.0239 | 0.0222 |
| NLL | 6.5059 | 6.7052 | 6.8528 |
| PIT KS | 0.0436 | 0.0491 | 0.0476 |
| var / err^2 Spearman | 0.2983 | 0.2845 | 0.2769 |
| coverage of the 90% interval | 0.9129 | 0.9096 | 0.9123 |
| width of the 90% interval ($) | 563.89 | 689.46 | 800.27 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0580 | [0.0330, 0.0856] | WORKS |
| h1 | 0.0868 | [0.0566, 0.1224] | WORKS |
| h2 | 0.0717 | [0.0392, 0.1075] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.103 / h2 0.063) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7286 | n/a (beta = 0: served delta is 0) | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.7868 | 0.4719 | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.5391 | n/a (beta = 0: served delta is 0) | 0.2860 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6655 | 0.7869 | 0.7620 | 0.5666 |
| expected if the two signs were independent | 0.5503 | 0.5665 | 0.5742 | 0.4010 |

- P(up) unanimity (all three horizons call the same side): 0.8315

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0793 vs 0.0691 (+0.0102): beats, noise (boot z +1.22) | 0.0623 vs 0.0496 (+0.0128): beats, noise (boot z +0.80) | 0.0642 vs 0.0527 (+0.0115): beats, noise (boot z +0.78) |
| logreg_lags | direction/auc | 0.5596 vs 0.5537 (+0.0060): beats, noise (boot z +1.46) | 0.5594 vs 0.5520 (+0.0074): beats, noise (boot z +0.79) | 0.5584 vs 0.5501 (+0.0082): beats, noise (boot z +0.84) |
| logreg_lags | direction/brier | 0.2491 vs 0.2483 (-0.0008): does not beat, significantly worse (DM z -2.19) | 0.2488 vs 0.2481 (-0.0007): does not beat, noise (DM z -1.28) | 0.2483 vs 0.2480 (-0.0003): does not beat, noise (DM z -0.51) |
| logreg_lags | direction/ece_pos | 0.0338 vs 0.0180 (-0.0158): does not beat, significantly worse (boot z -2.83) | 0.0252 vs 0.0061 (-0.0191): does not beat, noise (boot z -1.74) | 0.0204 vs 0.0084 (-0.0120): does not beat, noise (boot z -0.97) |
| logreg_lags | direction/acc | 0.5413 vs 0.5365 (+0.0048): beats, noise (DM z +1.26) | 0.5342 vs 0.5285 (+0.0057): beats, noise (DM z +0.80) | 0.5336 vs 0.5279 (+0.0057): beats, noise (DM z +0.73) |
| logreg_lags | direction/bal_acc | 0.5385 vs 0.5332 (+0.0053): beats, noise (boot z +1.29) | 0.5287 vs 0.5214 (+0.0072): beats, noise (boot z +1.00) | 0.5307 vs 0.5230 (+0.0077): beats, noise (boot z +1.08) |
| class_prior | direction/mcc | 0.0793 vs 0.0000 (+0.0793): beats (boot z +4.51) | 0.0623 vs 0.0000 (+0.0623): beats (boot z +2.77) | 0.0642 vs 0.0000 (+0.0642): beats (boot z +2.58) |
| class_prior | direction/auc | 0.5596 vs 0.5000 (+0.0596): beats (boot z +5.50) | 0.5594 vs 0.5000 (+0.0594): beats (boot z +4.12) | 0.5584 vs 0.5000 (+0.0584): beats (boot z +3.72) |
| class_prior | direction/brier | 0.2491 vs 0.2499 (+0.0008): beats (DM z +4.57) | 0.2488 vs 0.2498 (+0.0011): beats (DM z +3.21) | 0.2483 vs 0.2499 (+0.0016): beats (DM z +3.41) |
| class_prior | direction/ece_pos | 0.0338 vs 0.0064 (-0.0273): does not beat, significantly worse (boot z -2.56) | 0.0252 vs 0.0027 (-0.0224): does not beat, noise (boot z -1.87) | 0.0204 vs 0.0020 (-0.0185): does not beat, noise (boot z -1.48) |
| class_prior | direction/acc | 0.5413 vs 0.5119 (+0.0295): beats (DM z +2.45) | 0.5342 vs 0.5140 (+0.0201): beats, noise (DM z +1.55) | 0.5336 vs 0.5101 (+0.0235): beats, noise (DM z +1.50) |
| class_prior | direction/bal_acc | 0.5385 vs 0.5000 (+0.0385): beats (boot z +4.52) | 0.5287 vs 0.5000 (+0.0287): beats (boot z +2.78) | 0.5307 vs 0.5000 (+0.0307): beats (boot z +2.59) |
| zero_delta | delta/rmse | 175.61 vs 175.61 (+0.00, +0.00%): does not beat | 213.07 vs 213.39 (+0.32, +0.15%): beats (DM z +2.17) | 246.01 vs 246.28 (+0.27, +0.11%): beats (DM z +1.97) |
| zero_delta | delta/mae | 122.85 vs 122.85 (+0.00, +0.00%): does not beat | 148.68 vs 148.95 (+0.26, +0.18%): beats (DM z +2.90) | 171.43 vs 171.67 (+0.24, +0.14%): beats (DM z +2.81) |
| mean_delta | delta/rmse | 175.61 vs 175.61 (+0.00, +0.00%): beats, noise (DM z +0.09) | 213.07 vs 213.39 (+0.32, +0.15%): beats (DM z +2.15) | 246.01 vs 246.28 (+0.27, +0.11%): beats, noise (DM z +1.73) |
| mean_delta | delta/mae | 122.85 vs 122.87 (+0.02, +0.01%): beats, noise (DM z +1.08) | 148.68 vs 148.97 (+0.29, +0.19%): beats (DM z +2.88) | 171.43 vs 171.71 (+0.28, +0.16%): beats (DM z +2.47) |
| const_var | variance/crps | 90.20 vs 92.37 (+2.17, +2.35%): beats (DM z +6.91) | 109.78 vs 112.47 (+2.69, +2.39%): beats (DM z +5.31) | 126.83 vs 129.71 (+2.88, +2.22%): beats (DM z +4.08) |
| const_var | variance/nll | 6.5059 vs 6.5876 (+0.0817): beats (DM z +4.53) | 6.7052 vs 6.7821 (+0.0769): beats (DM z +3.65) | 6.8528 vs 6.9254 (+0.0727): beats (DM z +2.99) |
| const_var | variance/pit_ks | 0.0436 vs 0.0644 (+0.0208): beats (boot z +3.60) | 0.0491 vs 0.0740 (+0.0249): beats (boot z +3.17) | 0.0476 vs 0.0767 (+0.0292): beats (boot z +3.90) |
| const_var | variance/corr_var_err2_spearman | 0.2983 vs 0.0000 (+0.2983): beats (boot z +11.47) | 0.2845 vs 0.0000 (+0.2845): beats (boot z +10.40) | 0.2769 vs 0.0000 (+0.2769): beats (boot z +9.18) |

## Backtest (costs included)

- n_trades: 496
- total_return: 0.0782
- sharpe_net: 6.6285
- sharpe_gross: 6.6285
- sortino: 9.0986
- max_drawdown: 0.0514
- hit_rate: 0.6290
- hit_rate_gross: 0.6290
- profit_factor: 1.1471
- avg_hold_bars: 9.0948
- exposure: 0.3038
- turnover: 1062.9449
- fees_paid: 0.0000
- traded_notional: 10628575.0168
- breakeven_cost_bps: 1.4722
- gross_edge_per_trade_bps: 1.5606
- costs_paid: 0.0000
- gross_pnl: 782.3787
- net_pnl: 782.3787

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 31.8309, indicator 123.5900 (clip 20).
Clipped steps over the run: main 2.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8309 / 5.5555 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5118 / 6.3719 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.5622 / 23.4372 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.5258 / 17.3979 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.3397 / 12.9629 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.6848 / 37.7316 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 26.4637 / 123.5900 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 13.4907 / 60.5042 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3331.0000 / 3613.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 17.8316 / 22.8954 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3321.0000 / 3609.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.869 (corr skip/tower=0.069), h1=0.557 (corr skip/tower=0.131), h2=0.598 (corr skip/tower=-0.006).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6554, long_above 0.5203, short_below 0.4912, median 0.5026. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +7.82% | +6.63 | +5.14% | 496 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.24% .. +9.00%) | +0.47% | +0.50 | | |

The random null enters at the strategy's rate (0.0480 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 92% of its seeds on net return, 87% on net Sharpe and 92% on gross return.
