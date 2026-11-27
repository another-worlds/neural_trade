# Evaluation report - dev split - run `20261127T223844Z-e3f02624-dcc85c99-var_context__f-2__s0-125511`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8946 | 9920 | 10549 |
| n_eff of the scored moves (n scored // bars ahead) | 894 | 661 | 527 |
| true up-rate | 0.4964 | 0.5032 | 0.5045 |
| calls up (predicted up-rate) | 0.7684 | 0.5834 | 0.6548 |
| accuracy | 0.4964 | 0.5195 | 0.5070 |
| balanced accuracy | 0.4983 | 0.5189 | 0.5056 |
| precision (up) | 0.4953 | 0.5194 | 0.5088 |
| recall / sensitivity (up) | 0.7667 | 0.6022 | 0.6603 |
| specificity (down) | 0.2300 | 0.4357 | 0.3509 |
| F1 (up) | 0.6019 | 0.5578 | 0.5747 |
| MCC | -0.0039 | 0.0384 | 0.0117 |
| AUC | 0.5000 | 0.5352 | 0.5168 |
| Brier | 0.2500 | 0.2491 | 0.2496 |
| ECE (positive class) | 0.0038 | 0.0051 | 0.0073 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0036 | 0.0032 | 0.0045 |
| TP / FP / TN / FN | 3405 / 3469 / 1036 / 1036 | 3006 / 2781 / 2147 / 1986 | 3514 / 3393 / 1834 / 1808 |
| Gaussian readout: calls up | 0.5886 | 0.4122 | 0.3607 |
| Gaussian readout: MCC | 0.0326 | 0.0263 | 0.0448 |
| Gaussian readout: AUC | 0.5190 | 0.5049 | 0.5197 |
| Gaussian readout: Brier | 0.2497 | 0.2501 | 0.2499 |
| Gaussian readout: ECE | 0.0072 | 0.0035 | 0.0143 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 121.11 | 147.53 | 170.48 |
| RMSE ($), raw heads | 121.35 | 148.18 | 172.27 |
| RMSE ($), zero prediction | 121.20 | 147.57 | 170.49 |
| MAE ($), served | 78.40 | 95.82 | 110.30 |
| MAE ($), raw heads | 78.60 | 96.24 | 111.45 |
| MAE ($), zero prediction | 78.43 | 95.85 | 110.32 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0015 | 0.0005 | 0.0001 |
| skill vs zero, raw heads | -0.0026 | -0.0083 | -0.0210 |
| EV, served | 0.0016 | 0.0005 | 0.0001 |
| EV, raw heads | -0.0024 | -0.0082 | -0.0210 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0396 | 0.0234 | 0.0141 |
| corr, Spearman, raw heads | 0.0266 | 0.0114 | 0.0322 |
| mean predicted ($), served | 0.71 | 0.35 | -0.09 |
| mean predicted ($), raw heads | 1.69 | 1.30 | -0.63 |
| mean realised ($) | -0.16 | -0.18 | -0.19 |
| share predicted up, raw heads | 0.5856 | 0.3772 | 0.3374 |
| share realised up | 0.4953 | 0.4997 | 0.4996 |
| shrink beta (served = beta x raw, fit on cal) | 0.4207 | 0.2662 | 0.1391 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 57.70 | 70.73 | 81.42 |
| CRPSS vs constant variance | 0.0371 | 0.0337 | 0.0327 |
| NLL | 6.1077 | 6.3164 | 6.4661 |
| PIT KS | 0.0233 | 0.0211 | 0.0199 |
| var / err^2 Spearman | 0.3495 | 0.3368 | 0.3270 |
| coverage of the 90% interval | 0.9133 | 0.9095 | 0.9113 |
| width of the 90% interval ($) | 364.56 | 443.36 | 517.39 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0102 | [-0.0388, 0.0229] | NOISE |
| h1 | 0.0428 | [0.0159, 0.0758] | WORKS |
| h2 | 0.0178 | [-0.0075, 0.0472] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.421 / h1 0.266 / h2 0.139) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7355 | 0.5684 | 0.6003 |
| abs(d h1) <= abs(d h2) | 0.7267 | 0.3249 | 0.5806 |
| full chain h0 <= h1 <= h2 | 0.5121 | 0.1273 | 0.3178 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5919 | 0.5925 | 0.5349 | 0.2023 |
| expected if the two signs were independent | 0.5487 | 0.4772 | 0.4518 | 0.1519 |

- P(up) unanimity (all three horizons call the same side): 0.4797

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0039 vs 0.0456 (-0.0495): does not beat, noise (boot z -1.56) | 0.0384 vs 0.0441 (-0.0058): does not beat, noise (boot z -0.23) | 0.0117 vs 0.0532 (-0.0415): does not beat, noise (boot z -1.44) |
| logreg_lags | direction/auc | 0.5000 vs 0.5289 (-0.0288): does not beat, noise (boot z -1.51) | 0.5352 vs 0.5338 (+0.0014): beats, noise (boot z +0.09) | 0.5168 vs 0.5344 (-0.0176): does not beat, noise (boot z -1.01) |
| logreg_lags | direction/brier | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -0.99) | 0.2491 vs 0.2493 (+0.0002): beats, noise (DM z +0.29) | 0.2496 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.20) |
| logreg_lags | direction/ece_pos | 0.0038 vs 0.0068 (+0.0030): beats, noise (boot z +0.43) | 0.0051 vs 0.0100 (+0.0049): beats, noise (boot z +0.53) | 0.0073 vs 0.0117 (+0.0045): beats, noise (boot z +0.44) |
| logreg_lags | direction/acc | 0.4964 vs 0.5225 (-0.0260): does not beat, noise (DM z -1.42) | 0.5195 vs 0.5201 (-0.0006): does not beat, noise (DM z -0.04) | 0.5070 vs 0.5240 (-0.0171): does not beat, noise (DM z -0.98) |
| logreg_lags | direction/bal_acc | 0.4983 vs 0.5211 (-0.0228): does not beat, noise (boot z -1.62) | 0.5189 vs 0.5210 (-0.0021): does not beat, noise (boot z -0.18) | 0.5056 vs 0.5254 (-0.0198): does not beat, noise (boot z -1.45) |
| class_prior | direction/mcc | -0.0039 vs 0.0000 (-0.0039): does not beat, noise (boot z -0.19) | 0.0384 vs 0.0000 (+0.0384): beats, noise (boot z +1.71) | 0.0117 vs 0.0000 (+0.0117): beats, noise (boot z +0.63) |
| class_prior | direction/auc | 0.5000 vs 0.5000 (+0.0000): beats, noise (boot z +0.00) | 0.5352 vs 0.5000 (+0.0352): beats (boot z +2.54) | 0.5168 vs 0.5000 (+0.0168): beats, noise (boot z +1.38) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.06) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.67) | 0.2496 vs 0.2501 (+0.0004): beats, noise (DM z +0.81) |
| class_prior | direction/ece_pos | 0.0038 vs 0.0024 (-0.0014): does not beat, noise (boot z -0.22) | 0.0051 vs 0.0075 (+0.0024): beats, noise (boot z +0.26) | 0.0073 vs 0.0086 (+0.0014): beats, noise (boot z +0.15) |
| class_prior | direction/acc | 0.4964 vs 0.5036 (-0.0072): does not beat, noise (DM z -0.32) | 0.5195 vs 0.4968 (+0.0227): beats, noise (DM z +1.06) | 0.5070 vs 0.4955 (+0.0115): beats, noise (DM z +0.47) |
| class_prior | direction/bal_acc | 0.4983 vs 0.5000 (-0.0017): does not beat, noise (boot z -0.19) | 0.5189 vs 0.5000 (+0.0189): beats, noise (boot z +1.71) | 0.5056 vs 0.5000 (+0.0056): beats, noise (boot z +0.63) |
| zero_delta | delta/rmse | 121.11 vs 121.20 (+0.09, +0.08%): beats, noise (DM z +0.58) | 147.53 vs 147.57 (+0.04, +0.02%): beats, noise (DM z +0.25) | 170.48 vs 170.49 (+0.01, +0.01%): beats, noise (DM z +0.10) |
| zero_delta | delta/mae | 78.40 vs 78.43 (+0.04, +0.05%): beats, noise (DM z +0.39) | 95.82 vs 95.85 (+0.03, +0.03%): beats, noise (DM z +0.32) | 110.30 vs 110.32 (+0.02, +0.02%): beats, noise (DM z +0.26) |
| mean_delta | delta/rmse | 121.11 vs 121.20 (+0.09, +0.08%): beats, noise (DM z +0.60) | 147.53 vs 147.57 (+0.04, +0.03%): beats, noise (DM z +0.28) | 170.48 vs 170.50 (+0.02, +0.01%): beats, noise (DM z +0.14) |
| mean_delta | delta/mae | 78.40 vs 78.44 (+0.04, +0.06%): beats, noise (DM z +0.48) | 95.82 vs 95.85 (+0.03, +0.03%): beats, noise (DM z +0.36) | 110.30 vs 110.33 (+0.03, +0.02%): beats, noise (DM z +0.31) |
| const_var | variance/crps | 57.70 vs 59.92 (+2.22, +3.71%): beats (DM z +9.73) | 70.73 vs 73.20 (+2.47, +3.37%): beats (DM z +8.34) | 81.42 vs 84.18 (+2.75, +3.27%): beats (DM z +7.53) |
| const_var | variance/nll | 6.1077 vs 6.2286 (+0.1209): beats (DM z +3.28) | 6.3164 vs 6.4227 (+0.1063): beats (DM z +2.71) | 6.4661 vs 6.5670 (+0.1009): beats (DM z +2.24) |
| const_var | variance/pit_ks | 0.0233 vs 0.0694 (+0.0462): beats (boot z +6.67) | 0.0211 vs 0.0696 (+0.0485): beats (boot z +7.73) | 0.0199 vs 0.0689 (+0.0490): beats (boot z +7.04) |
| const_var | variance/corr_var_err2_spearman | 0.3495 vs 0.0000 (+0.3495): beats (boot z +13.04) | 0.3368 vs 0.0000 (+0.3368): beats (boot z +11.60) | 0.3270 vs 0.0000 (+0.3270): beats (boot z +11.14) |

## Backtest (costs included)

- n_trades: 576
- total_return: 0.0117
- sharpe_net: 1.7478
- sharpe_gross: 1.7478
- sortino: 2.4535
- max_drawdown: 0.0315
- hit_rate: 0.5278
- hit_rate_gross: 0.5278
- profit_factor: 1.0331
- avg_hold_bars: 8.9080
- exposure: 0.3455
- turnover: 1157.3829
- fees_paid: 0.0000
- traded_notional: 11574376.2542
- breakeven_cost_bps: 0.2025
- gross_edge_per_trade_bps: 0.2172
- costs_paid: 0.0000
- gross_pnl: 117.1770
- net_pnl: 117.1770

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 54.3249, indicator 176.7542 (clip 20).
Clipped steps over the run: main 13.0000, indicator 29.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 37.4179 / 19.5841 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3403.0000 / 3652.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.7485 / 4.4861 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3372.0000 / 3677.0000 / 3889.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 28.9956 / 10.3972 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3380.0000 / 3679.0000 / 3854.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.0593 / 11.7349 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3997.0000 / 4332.0000 / 4588.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.2927 / 45.0691 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3332.0000 / 3678.0000 / 3800.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 21.8811 / 91.6605 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3386.0000 / 3637.0000 / 3880.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.0649 / 23.9110 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3519.0000 / 3768.0000 / 4022.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 22.4349 / 63.7570 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3332.0000 / 3640.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 26.5862 / 35.0388 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3330.0000 / 3650.0000 / 3839.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 18.2826 / 86.2285 | 0.0000 / 10.0000 | 0.0% / 23.3% | 0.0000 | 3377.0000 / 3709.0000 / 3825.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 54.3249 / 176.7542 | 8.0000 / 7.0000 | 18.6% / 16.3% | 0.0000 | 3386.0000 / 3749.0000 / 3864.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.196 (corr skip/tower=-0.912), h1=0.232 (corr skip/tower=-0.188), h2=0.374 (corr skip/tower=-0.649).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-01T17:36:00 .. 2026-09-12T01:06:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.568, long_above 0.5229, short_below 0.4886, median 0.5033. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.17% | +1.75 | +3.15% | 576 |
| buy and hold | -0.45% | -0.27 | +6.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.24% .. +4.83%) | -0.44% | -0.70 | | |

The random null enters at the strategy's rate (0.0593 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 69% of its seeds on net return, 68% on net Sharpe and 69% on gross return.
