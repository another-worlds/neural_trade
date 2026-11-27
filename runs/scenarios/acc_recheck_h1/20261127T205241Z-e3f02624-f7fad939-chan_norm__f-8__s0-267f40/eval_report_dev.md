# Evaluation report - dev split - run `20261127T205241Z-e3f02624-f7fad939-chan_norm__f-8__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11552 | 12297 | 12730 |
| n_eff of the scored moves (n scored // bars ahead) | 1155 | 819 | 636 |
| true up-rate | 0.4973 | 0.4911 | 0.4885 |
| calls up (predicted up-rate) | 0.4430 | 0.6595 | 0.4484 |
| accuracy | 0.5285 | 0.5045 | 0.5262 |
| balanced accuracy | 0.5282 | 0.5074 | 0.5250 |
| precision (up) | 0.5291 | 0.4967 | 0.5163 |
| recall / sensitivity (up) | 0.4714 | 0.6670 | 0.4739 |
| specificity (down) | 0.5850 | 0.3477 | 0.5760 |
| F1 (up) | 0.4986 | 0.5694 | 0.4942 |
| MCC | 0.0567 | 0.0155 | 0.0502 |
| AUC | 0.5336 | 0.5232 | 0.5246 |
| Brier | 0.2497 | 0.2499 | 0.2495 |
| ECE (positive class) | 0.0246 | 0.0159 | 0.0110 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0027 | 0.0089 | 0.0115 |
| TP / FP / TN / FN | 2708 / 2410 / 3397 / 3037 | 4028 / 4082 / 2176 / 2011 | 2947 / 2761 / 3751 / 3271 |
| Gaussian readout: calls up | 0.5141 | 0.4869 | 0.4436 |
| Gaussian readout: MCC | 0.0532 | 0.0465 | 0.0543 |
| Gaussian readout: AUC | 0.5391 | 0.5318 | 0.5348 |
| Gaussian readout: Brier | 0.2499 | 0.2497 | 0.2494 |
| Gaussian readout: ECE | 0.0251 | 0.0194 | 0.0201 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 184.62 | 227.32 | 261.07 |
| RMSE ($), raw heads | 186.38 | 231.57 | 269.95 |
| RMSE ($), zero prediction | 184.65 | 227.35 | 261.14 |
| MAE ($), served | 127.39 | 158.42 | 183.00 |
| MAE ($), raw heads | 129.08 | 161.53 | 190.39 |
| MAE ($), zero prediction | 127.43 | 158.51 | 183.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0003 | 0.0003 | 0.0005 |
| skill vs zero, raw heads | -0.0188 | -0.0374 | -0.0687 |
| EV, served | 0.0003 | 0.0003 | 0.0005 |
| EV, raw heads | -0.0190 | -0.0375 | -0.0688 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0396 | 0.0189 | 0.0223 |
| corr, Spearman, raw heads | 0.0500 | 0.0391 | 0.0352 |
| mean predicted ($), served | 0.13 | 0.03 | 0.03 |
| mean predicted ($), raw heads | 5.80 | 0.53 | 0.32 |
| mean realised ($) | 3.45 | 5.16 | 6.84 |
| share predicted up, raw heads | 0.5031 | 0.4864 | 0.4439 |
| share realised up | 0.4965 | 0.4920 | 0.4878 |
| shrink beta (served = beta x raw, fit on cal) | 0.0229 | 0.0489 | 0.0807 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 95.12 | 118.23 | 135.83 |
| CRPSS vs constant variance | 0.0101 | 0.0061 | 0.0073 |
| NLL | 6.5932 | 6.8513 | 6.9783 |
| PIT KS | 0.0538 | 0.0496 | 0.0486 |
| var / err^2 Spearman | 0.2663 | 0.2063 | 0.2326 |
| coverage of the 90% interval | 0.8875 | 0.8892 | 0.8896 |
| width of the 90% interval ($) | 542.56 | 676.27 | 786.42 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0319 | [0.0029, 0.0636] | WORKS |
| h1 | 0.0280 | [-0.0059, 0.0620] | NOISE |
| h2 | 0.0087 | [-0.0206, 0.0368] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.023 / h1 0.049 / h2 0.081) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7266 | 0.8970 | 0.5997 |
| abs(d h1) <= abs(d h2) | 0.7655 | 0.8912 | 0.5743 |
| full chain h0 <= h1 <= h2 | 0.5505 | 0.7954 | 0.3095 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6418 | 0.6738 | 0.7519 | 0.3675 |
| expected if the two signs were independent | 0.4996 | 0.4957 | 0.5061 | 0.1822 |

- P(up) unanimity (all three horizons call the same side): 0.4299

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0567 vs 0.0282 (+0.0285): beats, noise (boot z +1.05) | 0.0155 vs 0.0353 (-0.0197): does not beat, noise (boot z -1.30) | 0.0502 vs 0.0433 (+0.0069): beats, noise (boot z +0.27) |
| logreg_lags | direction/auc | 0.5336 vs 0.5321 (+0.0014): beats, noise (boot z +0.09) | 0.5232 vs 0.5466 (-0.0234): does not beat, significantly worse (boot z -2.71) | 0.5246 vs 0.5469 (-0.0223): does not beat, noise (boot z -1.57) |
| logreg_lags | direction/brier | 0.2497 vs 0.2514 (+0.0017): beats, noise (DM z +1.05) | 0.2499 vs 0.2513 (+0.0014): beats, noise (DM z +0.79) | 0.2495 vs 0.2520 (+0.0024): beats, noise (DM z +1.10) |
| logreg_lags | direction/ece_pos | 0.0246 vs 0.0370 (+0.0123): beats, noise (boot z +1.01) | 0.0159 vs 0.0428 (+0.0270): beats (boot z +3.58) | 0.0110 vs 0.0529 (+0.0418): beats (boot z +3.97) |
| logreg_lags | direction/acc | 0.5285 vs 0.5127 (+0.0158): beats, noise (DM z +1.12) | 0.5045 vs 0.5131 (-0.0085): does not beat, noise (DM z -1.17) | 0.5262 vs 0.5145 (+0.0116): beats, noise (DM z +0.77) |
| logreg_lags | direction/bal_acc | 0.5282 vs 0.5135 (+0.0147): beats, noise (boot z +1.10) | 0.5074 vs 0.5164 (-0.0090): does not beat, noise (boot z -1.26) | 0.5250 vs 0.5195 (+0.0054): beats, noise (boot z +0.45) |
| class_prior | direction/mcc | 0.0567 vs 0.0000 (+0.0567): beats (boot z +2.74) | 0.0155 vs 0.0000 (+0.0155): beats, noise (boot z +0.70) | 0.0502 vs 0.0000 (+0.0502): beats (boot z +2.23) |
| class_prior | direction/auc | 0.5336 vs 0.5000 (+0.0336): beats (boot z +2.51) | 0.5232 vs 0.5000 (+0.0232): beats, noise (boot z +1.56) | 0.5246 vs 0.5000 (+0.0246): beats, noise (boot z +1.66) |
| class_prior | direction/brier | 0.2497 vs 0.2502 (+0.0005): beats, noise (DM z +1.63) | 0.2499 vs 0.2506 (+0.0007): beats, noise (DM z +1.39) | 0.2495 vs 0.2508 (+0.0012): beats, noise (DM z +1.42) |
| class_prior | direction/ece_pos | 0.0246 vs 0.0132 (-0.0114): does not beat, noise (boot z -0.96) | 0.0159 vs 0.0260 (+0.0101): beats, noise (boot z +1.61) | 0.0110 vs 0.0302 (+0.0191): beats, noise (boot z +1.86) |
| class_prior | direction/acc | 0.5285 vs 0.4973 (+0.0312): beats, noise (DM z +1.85) | 0.5045 vs 0.4911 (+0.0134): beats, noise (DM z +1.01) | 0.5262 vs 0.4885 (+0.0377): beats, noise (DM z +1.86) |
| class_prior | direction/bal_acc | 0.5282 vs 0.5000 (+0.0282): beats (boot z +2.74) | 0.5074 vs 0.5000 (+0.0074): beats, noise (boot z +0.70) | 0.5250 vs 0.5000 (+0.0250): beats (boot z +2.23) |
| zero_delta | delta/rmse | 184.62 vs 184.65 (+0.03, +0.02%): beats, noise (DM z +1.82) | 227.32 vs 227.35 (+0.03, +0.01%): beats, noise (DM z +0.50) | 261.07 vs 261.14 (+0.07, +0.03%): beats, noise (DM z +0.38) |
| zero_delta | delta/mae | 127.39 vs 127.43 (+0.04, +0.03%): beats (DM z +2.76) | 158.42 vs 158.51 (+0.09, +0.06%): beats, noise (DM z +1.73) | 183.00 vs 183.19 (+0.19, +0.10%): beats, noise (DM z +1.36) |
| mean_delta | delta/rmse | 184.62 vs 184.63 (+0.00, +0.00%): beats, noise (DM z +0.10) | 227.32 vs 227.30 (-0.02, -0.01%): does not beat, noise (DM z -0.13) | 261.07 vs 261.06 (-0.01, -0.00%): does not beat, noise (DM z -0.04) |
| mean_delta | delta/mae | 127.39 vs 127.46 (+0.06, +0.05%): beats, noise (DM z +1.61) | 158.42 vs 158.58 (+0.16, +0.10%): beats, noise (DM z +1.78) | 183.00 vs 183.33 (+0.33, +0.18%): beats, noise (DM z +1.83) |
| const_var | variance/crps | 95.12 vs 96.09 (+0.97, +1.01%): beats (DM z +2.60) | 118.23 vs 118.96 (+0.73, +0.61%): beats, noise (DM z +1.85) | 135.83 vs 136.82 (+1.00, +0.73%): beats, noise (DM z +1.63) |
| const_var | variance/nll | 6.5932 vs 6.7308 (+0.1376): beats (DM z +4.51) | 6.8513 vs 6.9427 (+0.0914): beats (DM z +3.33) | 6.9783 vs 7.0764 (+0.0981): beats (DM z +2.30) |
| const_var | variance/pit_ks | 0.0538 vs 0.0327 (-0.0210): does not beat, significantly worse (boot z -3.16) | 0.0496 vs 0.0368 (-0.0128): does not beat, noise (boot z -1.08) | 0.0486 vs 0.0354 (-0.0132): does not beat, noise (boot z -1.27) |
| const_var | variance/corr_var_err2_spearman | 0.2663 vs 0.0000 (+0.2663): beats (boot z +10.29) | 0.2063 vs 0.0000 (+0.2063): beats (boot z +7.45) | 0.2326 vs 0.0000 (+0.2326): beats (boot z +7.80) |

## Backtest (costs included)

- n_trades: 604
- total_return: 0.0376
- sharpe_net: 3.3856
- sharpe_gross: 3.3856
- sortino: 4.8016
- max_drawdown: 0.0601
- hit_rate: 0.5182
- hit_rate_gross: 0.5182
- profit_factor: 1.0643
- avg_hold_bars: 9.9983
- exposure: 0.4067
- turnover: 1243.9192
- fees_paid: 0.0000
- traded_notional: 12440839.8082
- breakeven_cost_bps: 0.6050
- gross_edge_per_trade_bps: 0.6449
- costs_paid: 0.0000
- gross_pnl: 376.3143
- net_pnl: 376.3143

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 171.0465, indicator 341.8261 (clip 20).
Clipped steps over the run: main 4.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 34.3448 / 5.9305 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3009.0000 / 3311.0000 / 3542.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.4954 / 2.9610 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2981.0000 / 3327.0000 / 3512.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.2052 / 3.7997 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2943.0000 / 3361.0000 / 3538.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.3983 / 13.2593 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3607.0000 / 4005.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.9358 / 22.6896 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2977.0000 / 3320.0000 / 3567.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 171.0465 / 149.7624 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3039.0000 / 3338.0000 / 3528.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 19.4521 / 77.3000 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3077.0000 / 3459.0000 / 3652.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.8187 / 37.4597 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3014.0000 / 3357.0000 / 3581.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 59.9092 / 341.8261 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 2999.0000 / 3317.0000 / 3516.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.226 (corr skip/tower=-0.852), h1=0.817 (corr skip/tower=-0.156), h2=0.569 (corr skip/tower=-0.633).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-28T02:18:00 .. 2026-03-10T09:48:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.186, long_above 0.5128, short_below 0.4896, median 0.5005. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.76% | +3.39 | +6.01% | 604 |
| buy and hold | +7.70% | +4.57 | +11.31% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.18% .. +12.11%) | +0.62% | +0.55 | | |

The random null enters at the strategy's rate (0.0686 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 73% of its seeds on net return, 73% on net Sharpe and 73% on gross return.
