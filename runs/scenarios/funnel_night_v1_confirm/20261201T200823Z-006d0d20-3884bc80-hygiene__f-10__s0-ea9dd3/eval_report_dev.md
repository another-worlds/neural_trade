# Evaluation report - dev split - run `20261201T200823Z-006d0d20-3884bc80-hygiene__f-10__s0-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8764 | 9725 | 10263 |
| n_eff of the scored moves (n scored // bars ahead) | 876 | 648 | 513 |
| true up-rate | 0.4932 | 0.4929 | 0.4967 |
| calls up (predicted up-rate) | 0.3058 | 0.3872 | 0.3490 |
| accuracy | 0.5258 | 0.5263 | 0.5212 |
| balanced accuracy | 0.5231 | 0.5247 | 0.5202 |
| precision (up) | 0.5310 | 0.5247 | 0.5257 |
| recall / sensitivity (up) | 0.3292 | 0.4123 | 0.3694 |
| specificity (down) | 0.7170 | 0.6371 | 0.6711 |
| F1 (up) | 0.4065 | 0.4617 | 0.4339 |
| MCC | 0.0502 | 0.0506 | 0.0424 |
| AUC | 0.5413 | 0.5474 | 0.5451 |
| Brier | 0.2492 | 0.2490 | 0.2488 |
| ECE (positive class) | 0.0106 | 0.0121 | 0.0026 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0068 | 0.0071 | 0.0033 |
| TP / FP / TN / FN | 1423 / 1257 / 3185 / 2899 | 1976 / 1790 / 3142 / 2817 | 1883 / 1699 / 3466 / 3215 |
| Gaussian readout: calls up | 0.4760 | 0.4337 | 0.4776 |
| Gaussian readout: MCC | 0.0469 | 0.0345 | 0.0277 |
| Gaussian readout: AUC | 0.5366 | 0.5374 | 0.5279 |
| Gaussian readout: Brier | 0.2493 | 0.2487 | 0.2494 |
| Gaussian readout: ECE | 0.0114 | 0.0043 | 0.0152 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.18 | 178.27 | 208.77 |
| RMSE ($), raw heads | 146.94 | 181.35 | 215.35 |
| RMSE ($), zero prediction | 145.26 | 178.52 | 208.51 |
| MAE ($), served | 92.44 | 114.06 | 131.78 |
| MAE ($), raw heads | 93.73 | 117.96 | 138.51 |
| MAE ($), zero prediction | 92.57 | 114.19 | 131.70 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0011 | 0.0028 | -0.0024 |
| skill vs zero, raw heads | -0.0233 | -0.0320 | -0.0667 |
| EV, served | 0.0012 | 0.0025 | -0.0023 |
| EV, raw heads | -0.0227 | -0.0331 | -0.0663 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0345 | 0.0503 | 0.0199 |
| corr, Spearman, raw heads | 0.0510 | 0.0489 | 0.0433 |
| mean predicted ($), served | 0.25 | -0.85 | 0.29 |
| mean predicted ($), raw heads | 1.33 | -3.65 | 1.13 |
| mean realised ($) | -4.15 | -6.23 | -8.31 |
| share predicted up, raw heads | 0.4393 | 0.3985 | 0.4452 |
| share realised up | 0.4918 | 0.4938 | 0.5012 |
| shrink beta (served = beta x raw, fit on cal) | 0.1858 | 0.2326 | 0.2594 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.06 | 84.92 | 98.93 |
| CRPSS vs constant variance | 0.1316 | 0.1317 | 0.1284 |
| NLL | 6.2009 | 6.4015 | 6.5528 |
| PIT KS | 0.0785 | 0.0733 | 0.0860 |
| var / err^2 Spearman | 0.4581 | 0.4537 | 0.4403 |
| coverage of the 90% interval | 0.9014 | 0.9026 | 0.9029 |
| width of the 90% interval ($) | 422.28 | 518.79 | 598.62 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0387 | [0.0080, 0.0712] | WORKS |
| h1 | 0.0653 | [0.0298, 0.0989] | WORKS |
| h2 | 0.0612 | [0.0146, 0.1023] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.186 / h1 0.233 / h2 0.259) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8261 | 0.8702 | 0.5993 |
| abs(d h1) <= abs(d h2) | 0.7525 | 0.8061 | 0.5729 |
| full chain h0 <= h1 <= h2 | 0.6080 | 0.6938 | 0.3116 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7306 | 0.8112 | 0.8268 | 0.6240 |
| expected if the two signs were independent | 0.5311 | 0.5317 | 0.5215 | 0.3667 |

- P(up) unanimity (all three horizons call the same side): 0.8209

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0502 vs 0.0269 (+0.0233): beats, noise (boot z +1.25) | 0.0506 vs 0.0330 (+0.0176): beats, noise (boot z +0.89) | 0.0424 vs 0.0472 (-0.0048): does not beat, noise (boot z -0.19) |
| logreg_lags | direction/auc | 0.5413 vs 0.5109 (+0.0303): beats (boot z +2.64) | 0.5474 vs 0.5167 (+0.0307): beats (boot z +2.33) | 0.5451 vs 0.5366 (+0.0086): beats, noise (boot z +0.51) |
| logreg_lags | direction/brier | 0.2492 vs 0.2499 (+0.0007): beats, noise (DM z +1.83) | 0.2490 vs 0.2499 (+0.0009): beats (DM z +2.08) | 0.2488 vs 0.2496 (+0.0008): beats, noise (DM z +1.36) |
| logreg_lags | direction/ece_pos | 0.0106 vs 0.0054 (-0.0052): does not beat, noise (boot z -0.86) | 0.0121 vs 0.0102 (-0.0019): does not beat, noise (boot z -0.30) | 0.0026 vs 0.0146 (+0.0120): beats, noise (boot z +1.33) |
| logreg_lags | direction/acc | 0.5258 vs 0.5149 (+0.0108): beats, noise (DM z +1.26) | 0.5263 vs 0.5177 (+0.0085): beats, noise (DM z +0.77) | 0.5212 vs 0.5226 (-0.0014): does not beat, noise (DM z -0.12) |
| logreg_lags | direction/bal_acc | 0.5231 vs 0.5111 (+0.0121): beats, noise (boot z +1.42) | 0.5247 vs 0.5139 (+0.0108): beats, noise (boot z +1.14) | 0.5202 vs 0.5211 (-0.0009): does not beat, noise (boot z -0.08) |
| class_prior | direction/mcc | 0.0502 vs 0.0000 (+0.0502): beats (boot z +2.39) | 0.0506 vs 0.0000 (+0.0506): beats (boot z +2.03) | 0.0424 vs 0.0000 (+0.0424): beats, noise (boot z +1.50) |
| class_prior | direction/auc | 0.5413 vs 0.5000 (+0.0413): beats (boot z +3.29) | 0.5474 vs 0.5000 (+0.0474): beats (boot z +3.05) | 0.5451 vs 0.5000 (+0.0451): beats (boot z +2.49) |
| class_prior | direction/brier | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.77) | 0.2490 vs 0.2500 (+0.0010): beats, noise (DM z +1.79) | 0.2488 vs 0.2500 (+0.0012): beats, noise (DM z +1.71) |
| class_prior | direction/ece_pos | 0.0106 vs 0.0004 (-0.0102): does not beat, noise (boot z -1.41) | 0.0121 vs 0.0015 (-0.0106): does not beat, noise (boot z -1.33) | 0.0026 vs 0.0002 (-0.0024): does not beat, noise (boot z -0.36) |
| class_prior | direction/acc | 0.5258 vs 0.5068 (+0.0189): beats, noise (DM z +1.48) | 0.5263 vs 0.5071 (+0.0191): beats, noise (DM z +1.11) | 0.5212 vs 0.5033 (+0.0179): beats, noise (DM z +1.03) |
| class_prior | direction/bal_acc | 0.5231 vs 0.5000 (+0.0231): beats (boot z +2.40) | 0.5247 vs 0.5000 (+0.0247): beats (boot z +2.03) | 0.5202 vs 0.5000 (+0.0202): beats, noise (boot z +1.50) |
| zero_delta | delta/rmse | 145.18 vs 145.26 (+0.08, +0.05%): beats, noise (DM z +0.49) | 178.27 vs 178.52 (+0.25, +0.14%): beats, noise (DM z +0.79) | 208.77 vs 208.51 (-0.26, -0.12%): does not beat, noise (DM z -0.37) |
| zero_delta | delta/mae | 92.44 vs 92.57 (+0.13, +0.14%): beats, noise (DM z +1.45) | 114.06 vs 114.19 (+0.13, +0.11%): beats, noise (DM z +0.62) | 131.78 vs 131.70 (-0.08, -0.06%): does not beat, noise (DM z -0.21) |
| mean_delta | delta/rmse | 145.18 vs 145.21 (+0.03, +0.02%): beats, noise (DM z +0.14) | 178.27 vs 178.42 (+0.15, +0.09%): beats, noise (DM z +0.42) | 208.77 vs 208.37 (-0.40, -0.19%): does not beat, noise (DM z -0.50) |
| mean_delta | delta/mae | 92.44 vs 92.59 (+0.16, +0.17%): beats, noise (DM z +1.44) | 114.06 vs 114.24 (+0.18, +0.15%): beats, noise (DM z +0.81) | 131.78 vs 131.85 (+0.07, +0.05%): beats, noise (DM z +0.18) |
| const_var | variance/crps | 69.06 vs 79.52 (+10.46, +13.16%): beats (DM z +24.86) | 84.92 vs 97.80 (+12.88, +13.17%): beats (DM z +20.15) | 98.93 vs 113.51 (+14.58, +12.84%): beats (DM z +16.79) |
| const_var | variance/nll | 6.2009 vs 6.4984 (+0.2975): beats (DM z +13.83) | 6.4015 vs 6.7001 (+0.2987): beats (DM z +10.80) | 6.5528 vs 6.8498 (+0.2969): beats (DM z +10.42) |
| const_var | variance/pit_ks | 0.0785 vs 0.1629 (+0.0844): beats (boot z +13.23) | 0.0733 vs 0.1616 (+0.0883): beats (boot z +13.75) | 0.0860 vs 0.1644 (+0.0784): beats (boot z +8.57) |
| const_var | variance/corr_var_err2_spearman | 0.4581 vs 0.0000 (+0.4581): beats (boot z +20.57) | 0.4537 vs 0.0000 (+0.4537): beats (boot z +19.01) | 0.4403 vs 0.0000 (+0.4403): beats (boot z +18.14) |

## Backtest (costs included)

- n_trades: 559
- total_return: 0.0532
- sharpe_net: 6.5059
- sharpe_gross: 6.5059
- sortino: 9.0913
- max_drawdown: 0.0470
- hit_rate: 0.6064
- hit_rate_gross: 0.6064
- profit_factor: 1.1398
- avg_hold_bars: 9.3775
- exposure: 0.3530
- turnover: 1163.6822
- fees_paid: 0.0000
- traded_notional: 11636327.0850
- breakeven_cost_bps: 0.9144
- gross_edge_per_trade_bps: 0.9464
- costs_paid: 0.0000
- gross_pnl: 532.0056
- net_pnl: 532.0056

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 183.7361, indicator 584.5903 (clip 20).
Clipped steps over the run: main 18.0000, indicator 24.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.2803 / 12.9565 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3842.0000 / 4076.0000 / 4183.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.5629 / 4.3735 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3860.0000 / 4077.0000 / 4216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.2412 / 9.5939 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3810.0000 / 4021.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.7505 / 35.8932 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4602.0000 / 4884.0000 / 5077.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 46.8578 / 78.6812 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3869.0000 / 4102.0000 / 4208.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 33.4723 / 107.9465 | 6.0000 / 3.0000 | 14.0% / 7.0% | 0.0000 | 3867.0000 / 4091.0000 / 4211.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.3070 / 34.1893 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3947.0000 / 4253.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 183.7361 / 299.8534 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3795.0000 / 4079.0000 / 4226.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 102.0162 / 584.5903 | 7.0000 / 9.0000 | 16.3% / 20.9% | 0.0000 | 3849.0000 / 4076.0000 / 4218.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.488 (corr skip/tower=0.019), h1=0.371 (corr skip/tower=-0.104), h2=0.345 (corr skip/tower=-0.010).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-17T20:14:00 .. 2026-01-28T03:44:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3055, long_above 0.5160, short_below 0.4717, median 0.4912. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.32% | +6.51 | +4.70% | 559 |
| buy and hold | -6.52% | -5.89 | +9.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.97% .. +6.44%) | +0.63% | +0.96 | | |

The random null enters at the strategy's rate (0.0582 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 92% of its seeds on net return, 87% on net Sharpe and 92% on gross return.
