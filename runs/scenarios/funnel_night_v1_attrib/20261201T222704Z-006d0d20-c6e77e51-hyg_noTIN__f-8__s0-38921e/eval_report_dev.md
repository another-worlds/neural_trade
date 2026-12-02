# Evaluation report - dev split - run `20261201T222704Z-006d0d20-c6e77e51-hyg_noTIN__f-8__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.4584 | 0.3470 | 0.3493 |
| accuracy | 0.5029 | 0.5105 | 0.5140 |
| balanced accuracy | 0.5028 | 0.5118 | 0.5146 |
| precision (up) | 0.5025 | 0.5211 | 0.5231 |
| recall / sensitivity (up) | 0.4612 | 0.3587 | 0.3639 |
| specificity (down) | 0.5444 | 0.6649 | 0.6654 |
| F1 (up) | 0.4810 | 0.4249 | 0.4292 |
| MCC | 0.0056 | 0.0248 | 0.0307 |
| AUC | 0.5135 | 0.5239 | 0.5242 |
| Brier | 0.2499 | 0.2497 | 0.2495 |
| ECE (positive class) | 0.0201 | 0.0167 | 0.0109 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2544 / 2519 / 3010 / 2972 | 2113 / 1942 / 3853 / 3778 | 2241 / 2043 / 4063 / 3918 |
| Gaussian readout: calls up | 0.2006 | 0.2601 | 0.2557 |
| Gaussian readout: MCC | -0.0252 | -0.0014 | 0.0277 |
| Gaussian readout: AUC | 0.4936 | 0.5174 | 0.5279 |
| Gaussian readout: Brier | 0.2506 | 0.2501 | 0.2497 |
| Gaussian readout: ECE | 0.0226 | 0.0205 | 0.0148 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.64 | 189.10 | 216.89 |
| RMSE ($), raw heads | 156.57 | 191.36 | 220.72 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 109.00 | 132.49 | 153.17 |
| MAE ($), raw heads | 109.71 | 134.19 | 156.17 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0040 | -0.0025 | -0.0012 |
| skill vs zero, raw heads | -0.0159 | -0.0266 | -0.0369 |
| EV, served | -0.0040 | -0.0025 | -0.0012 |
| EV, raw heads | -0.0151 | -0.0246 | -0.0328 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0389 | -0.0087 | 0.0051 |
| corr, Spearman, raw heads | -0.0215 | 0.0218 | 0.0469 |
| mean predicted ($), served | -2.14 | -2.82 | -3.45 |
| mean predicted ($), raw heads | -5.48 | -10.04 | -15.87 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.1922 | 0.2480 | 0.2454 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.3906 | 0.2804 | 0.2172 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.12 | 97.53 | 112.29 |
| CRPSS vs constant variance | 0.0151 | 0.0153 | 0.0135 |
| NLL | 6.4017 | 6.6302 | 6.7759 |
| PIT KS | 0.0498 | 0.0323 | 0.0261 |
| var / err^2 Spearman | 0.3017 | 0.2642 | 0.2522 |
| coverage of the 90% interval | 0.9018 | 0.9032 | 0.9073 |
| width of the 90% interval ($) | 473.43 | 585.81 | 685.59 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0278 | [-0.0021, 0.0656] | NOISE |
| h1 | 0.0430 | [0.0081, 0.0800] | WORKS |
| h2 | 0.0370 | [0.0033, 0.0778] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.391 / h1 0.280 / h2 0.217) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8782 | 0.8076 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.8401 | 0.6735 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.7453 | 0.5390 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6676 | 0.8088 | 0.8222 | 0.5985 |
| expected if the two signs were independent | 0.5384 | 0.5830 | 0.5823 | 0.4139 |

- P(up) unanimity (all three horizons call the same side): 0.8278

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0056 vs 0.0272 (-0.0216): does not beat, significantly worse (boot z -2.34) | 0.0248 vs 0.0519 (-0.0272): does not beat, noise (boot z -1.50) | 0.0307 vs 0.0380 (-0.0073): does not beat, noise (boot z -0.33) |
| logreg_lags | direction/auc | 0.5135 vs 0.5190 (-0.0056): does not beat, noise (boot z -1.62) | 0.5239 vs 0.5338 (-0.0099): does not beat, significantly worse (boot z -2.03) | 0.5242 vs 0.5302 (-0.0060): does not beat, noise (boot z -0.86) |
| logreg_lags | direction/brier | 0.2499 vs 0.2503 (+0.0004): beats, noise (DM z +0.94) | 0.2497 vs 0.2496 (-0.0001): does not beat, noise (DM z -0.13) | 0.2495 vs 0.2501 (+0.0005): beats, noise (DM z +0.52) |
| logreg_lags | direction/ece_pos | 0.0201 vs 0.0205 (+0.0005): beats, noise (boot z +0.09) | 0.0167 vs 0.0132 (-0.0036): does not beat, noise (boot z -0.31) | 0.0109 vs 0.0240 (+0.0130): beats, noise (boot z +1.02) |
| logreg_lags | direction/acc | 0.5029 vs 0.5135 (-0.0107): does not beat, significantly worse (DM z -2.07) | 0.5105 vs 0.5263 (-0.0157): does not beat, noise (DM z -1.40) | 0.5140 vs 0.5190 (-0.0051): does not beat, noise (DM z -0.36) |
| logreg_lags | direction/bal_acc | 0.5028 vs 0.5136 (-0.0108): does not beat, significantly worse (boot z -2.35) | 0.5118 vs 0.5257 (-0.0140): does not beat, noise (boot z -1.59) | 0.5146 vs 0.5186 (-0.0039): does not beat, noise (boot z -0.37) |
| class_prior | direction/mcc | 0.0056 vs 0.0000 (+0.0056): beats, noise (boot z +0.29) | 0.0248 vs 0.0000 (+0.0248): beats, noise (boot z +1.02) | 0.0307 vs 0.0000 (+0.0307): beats, noise (boot z +1.12) |
| class_prior | direction/auc | 0.5135 vs 0.5000 (+0.0135): beats, noise (boot z +1.18) | 0.5239 vs 0.5000 (+0.0239): beats, noise (boot z +1.67) | 0.5242 vs 0.5000 (+0.0242): beats, noise (boot z +1.47) |
| class_prior | direction/brier | 0.2499 vs 0.2500 (+0.0001): beats, noise (DM z +0.17) | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.27) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.50) |
| class_prior | direction/ece_pos | 0.0201 vs 0.0015 (-0.0186): does not beat, significantly worse (boot z -1.97) | 0.0167 vs 0.0014 (-0.0153): does not beat, noise (boot z -1.62) | 0.0109 vs 0.0022 (-0.0087): does not beat, noise (boot z -0.92) |
| class_prior | direction/acc | 0.5029 vs 0.4994 (+0.0034): beats, noise (DM z +0.21) | 0.5105 vs 0.5041 (+0.0064): beats, noise (DM z +0.29) | 0.5140 vs 0.5022 (+0.0118): beats, noise (DM z +0.47) |
| class_prior | direction/bal_acc | 0.5028 vs 0.5000 (+0.0028): beats, noise (boot z +0.29) | 0.5118 vs 0.5000 (+0.0118): beats, noise (boot z +1.02) | 0.5146 vs 0.5000 (+0.0146): beats, noise (boot z +1.13) |
| zero_delta | delta/rmse | 155.64 vs 155.33 (-0.31, -0.20%): does not beat, significantly worse (DM z -2.05) | 189.10 vs 188.86 (-0.23, -0.12%): does not beat, noise (DM z -0.96) | 216.89 vs 216.76 (-0.13, -0.06%): does not beat, noise (DM z -0.46) |
| zero_delta | delta/mae | 109.00 vs 108.76 (-0.24, -0.22%): does not beat, significantly worse (DM z -2.41) | 132.49 vs 132.39 (-0.10, -0.07%): does not beat, noise (DM z -0.54) | 153.17 vs 153.19 (+0.01, +0.01%): beats, noise (DM z +0.06) |
| mean_delta | delta/rmse | 155.64 vs 155.33 (-0.31, -0.20%): does not beat, significantly worse (DM z -2.04) | 189.10 vs 188.86 (-0.23, -0.12%): does not beat, noise (DM z -0.96) | 216.89 vs 216.76 (-0.13, -0.06%): does not beat, noise (DM z -0.46) |
| mean_delta | delta/mae | 109.00 vs 108.76 (-0.24, -0.22%): does not beat, significantly worse (DM z -2.41) | 132.49 vs 132.39 (-0.10, -0.07%): does not beat, noise (DM z -0.54) | 153.17 vs 153.19 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| const_var | variance/crps | 80.12 vs 81.35 (+1.23, +1.51%): beats (DM z +5.13) | 97.53 vs 99.04 (+1.51, +1.53%): beats (DM z +4.29) | 112.29 vs 113.83 (+1.53, +1.35%): beats (DM z +3.50) |
| const_var | variance/nll | 6.4017 vs 6.4797 (+0.0780): beats (DM z +4.07) | 6.6302 vs 6.6737 (+0.0435): beats, noise (DM z +1.54) | 6.7759 vs 6.8097 (+0.0338): beats, noise (DM z +1.08) |
| const_var | variance/pit_ks | 0.0498 vs 0.0395 (-0.0103): does not beat, significantly worse (boot z -2.14) | 0.0323 vs 0.0423 (+0.0100): beats, noise (boot z +1.55) | 0.0261 vs 0.0396 (+0.0134): beats (boot z +1.97) |
| const_var | variance/corr_var_err2_spearman | 0.3017 vs 0.0000 (+0.3017): beats (boot z +11.12) | 0.2642 vs 0.0000 (+0.2642): beats (boot z +9.14) | 0.2522 vs 0.0000 (+0.2522): beats (boot z +8.49) |

## Backtest (costs included)

- n_trades: 428
- total_return: -0.0454
- sharpe_net: -4.4352
- sharpe_gross: -4.4352
- sortino: -6.1080
- max_drawdown: 0.0663
- hit_rate: 0.5444
- hit_rate_gross: 0.5444
- profit_factor: 0.8940
- avg_hold_bars: 12.0841
- exposure: 0.3483
- turnover: 824.7600
- fees_paid: 0.0000
- traded_notional: 8247624.2315
- breakeven_cost_bps: -1.0999
- gross_edge_per_trade_bps: -1.0511
- costs_paid: 0.0000
- gross_pnl: -453.5751
- net_pnl: -453.5751

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 183.6464, indicator 205.3708 (clip 20).
Clipped steps over the run: main 22.0000, indicator 34.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.8622 / 36.1476 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.3565 / 7.0609 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.8675 / 8.3230 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 46.0352 / 78.1052 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 19.7108 / 19.9597 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 21.9763 / 32.7008 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 183.6464 / 205.3708 | 5.0000 / 10.0000 | 11.6% / 23.3% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 111.1354 / 82.9134 | 5.0000 / 7.0000 | 11.6% / 16.3% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 46.1658 / 139.3780 | 9.0000 / 10.0000 | 20.9% / 23.3% | 0.0000 | 3000.0000 / 3343.0000 / 3575.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.854 (corr skip/tower=0.254), h1=0.658 (corr skip/tower=0.334), h2=0.546 (corr skip/tower=0.374).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.012, long_above 0.5413, short_below 0.4706, median 0.4937. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -4.54% | -4.44 | +6.63% | 428 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.11% .. +7.71%) | +0.06% | +0.09 | | |

The random null enters at the strategy's rate (0.0442 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 21% of its seeds on net return, 22% on net Sharpe and 21% on gross return.
