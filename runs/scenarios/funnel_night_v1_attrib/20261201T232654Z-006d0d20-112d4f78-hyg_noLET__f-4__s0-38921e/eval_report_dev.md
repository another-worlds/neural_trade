# Evaluation report - dev split - run `20261201T232654Z-006d0d20-112d4f78-hyg_noLET__f-4__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5453 | 0.5974 | 0.4701 |
| accuracy | 0.5219 | 0.5209 | 0.5175 |
| balanced accuracy | 0.5226 | 0.5207 | 0.5176 |
| precision (up) | 0.5132 | 0.5182 | 0.5200 |
| recall / sensitivity (up) | 0.5682 | 0.6180 | 0.4876 |
| specificity (down) | 0.4769 | 0.4233 | 0.5475 |
| F1 (up) | 0.5393 | 0.5637 | 0.5033 |
| MCC | 0.0453 | 0.0421 | 0.0352 |
| AUC | 0.5290 | 0.5322 | 0.5258 |
| Brier | 0.2495 | 0.2494 | 0.2495 |
| ECE (positive class) | 0.0113 | 0.0107 | 0.0072 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2482 / 2354 / 2146 / 1886 | 3029 / 2816 / 2067 / 1872 | 2527 / 2333 / 2823 / 2655 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.2428 | 0.2268 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0304 | -0.0071 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5269 | 0.5022 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2498 | 0.2502 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0062 | 0.0131 |
| Gaussian readout of the raw heads: calls up | 0.1131 | 0.2428 | 0.2268 |
| Gaussian readout of the raw heads: MCC | 0.0527 | 0.0304 | -0.0071 |
| Gaussian readout of the raw heads: AUC | 0.5310 | 0.5269 | 0.5022 |
| Gaussian readout of the raw heads: Brier | 0.2499 | 0.2506 | 0.2542 |
| Gaussian readout of the raw heads: ECE | 0.0285 | 0.0299 | 0.0557 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.41 | 123.59 |
| RMSE ($), raw heads | 87.99 | 107.62 | 124.78 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.27 | 85.78 |
| MAE ($), raw heads | 60.80 | 74.58 | 86.93 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0011 | -0.0009 |
| skill vs zero, raw heads | -0.0013 | -0.0029 | -0.0202 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0015 | -0.0003 |
| EV, raw heads | 0.0051 | 0.0024 | -0.0130 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0716 | 0.0592 | 0.0047 |
| corr, Spearman, raw heads | 0.0471 | 0.0408 | 0.0075 |
| mean predicted ($), served | 0.00 | -0.93 | -1.50 |
| mean predicted ($), raw heads | -5.89 | -6.19 | -8.33 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.1080 | 0.2640 | 0.2350 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.1506 | 0.1800 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.90 | 55.14 | 63.77 |
| CRPSS vs constant variance | 0.0522 | 0.0475 | 0.0434 |
| NLL | 5.7843 | 5.9946 | 6.1471 |
| PIT KS | 0.0617 | 0.0643 | 0.0699 |
| var / err^2 Spearman | 0.3490 | 0.3209 | 0.3283 |
| coverage of the 90% interval | 0.8930 | 0.8934 | 0.8964 |
| width of the 90% interval ($) | 264.29 | 329.40 | 382.47 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0173 | [-0.0124, 0.0460] | NOISE |
| h1 | 0.0308 | [0.0007, 0.0616] | WORKS |
| h2 | 0.0191 | [-0.0163, 0.0531] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.151 / h2 0.180) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6263 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7358 | 0.8016 | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.4241 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4406 | 0.4726 | 0.5608 | 0.2911 |
| expected if the two signs were independent | 0.4431 | 0.4420 | 0.5038 | 0.2662 |

- P(up) unanimity (all three horizons call the same side): 0.7801

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0453 vs 0.0405 (+0.0048): beats, noise (boot z +0.63) | 0.0421 vs 0.0507 (-0.0085): does not beat, noise (boot z -0.84) | 0.0352 vs 0.0409 (-0.0057): does not beat, noise (boot z -0.55) |
| logreg_lags | direction/auc | 0.5290 vs 0.5252 (+0.0038): beats, noise (boot z +1.32) | 0.5322 vs 0.5308 (+0.0014): beats, noise (boot z +0.28) | 0.5258 vs 0.5261 (-0.0003): does not beat, noise (boot z -0.06) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.10) | 0.2494 vs 0.2493 (-0.0001): does not beat, noise (DM z -0.31) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.32) |
| logreg_lags | direction/ece_pos | 0.0113 vs 0.0108 (-0.0005): does not beat, noise (boot z -0.08) | 0.0107 vs 0.0098 (-0.0009): does not beat, noise (boot z -0.23) | 0.0072 vs 0.0047 (-0.0025): does not beat, noise (boot z -0.66) |
| logreg_lags | direction/acc | 0.5219 vs 0.5201 (+0.0018): beats, noise (DM z +0.43) | 0.5209 vs 0.5253 (-0.0045): does not beat, noise (DM z -0.79) | 0.5175 vs 0.5204 (-0.0029): does not beat, noise (DM z -0.51) |
| logreg_lags | direction/bal_acc | 0.5226 vs 0.5202 (+0.0023): beats, noise (boot z +0.61) | 0.5207 vs 0.5253 (-0.0046): does not beat, noise (boot z -0.92) | 0.5176 vs 0.5204 (-0.0029): does not beat, noise (boot z -0.55) |
| class_prior | direction/mcc | 0.0453 vs 0.0000 (+0.0453): beats (boot z +2.00) | 0.0421 vs 0.0000 (+0.0421): beats, noise (boot z +1.88) | 0.0352 vs 0.0000 (+0.0352): beats, noise (boot z +1.48) |
| class_prior | direction/auc | 0.5290 vs 0.5000 (+0.0290): beats (boot z +2.13) | 0.5322 vs 0.5000 (+0.0322): beats (boot z +2.26) | 0.5258 vs 0.5000 (+0.0258): beats, noise (boot z +1.71) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.62) | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +1.74) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.27) |
| class_prior | direction/ece_pos | 0.0113 vs 0.0078 (-0.0035): does not beat, noise (boot z -0.43) | 0.0107 vs 0.0001 (-0.0106): does not beat, noise (boot z -1.35) | 0.0072 vs 0.0019 (-0.0053): does not beat, noise (boot z -0.80) |
| class_prior | direction/acc | 0.5219 vs 0.4926 (+0.0293): beats, noise (DM z +1.76) | 0.5209 vs 0.5009 (+0.0199): beats, noise (DM z +1.18) | 0.5175 vs 0.4987 (+0.0188): beats, noise (DM z +0.92) |
| class_prior | direction/bal_acc | 0.5226 vs 0.5000 (+0.0226): beats (boot z +2.00) | 0.5207 vs 0.5000 (+0.0207): beats, noise (boot z +1.88) | 0.5176 vs 0.5000 (+0.0176): beats, noise (boot z +1.48) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.41 vs 107.47 (+0.06, +0.05%): beats, noise (DM z +1.11) | 123.59 vs 123.54 (-0.05, -0.04%): does not beat, noise (DM z -0.54) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.27 vs 74.31 (+0.03, +0.04%): beats, noise (DM z +0.79) | 85.78 vs 85.71 (-0.07, -0.08%): does not beat, noise (DM z -0.86) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.41 vs 107.49 (+0.08, +0.08%): beats, noise (DM z +1.96) | 123.59 vs 123.58 (-0.01, -0.01%): does not beat, noise (DM z -0.17) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.27 vs 74.31 (+0.03, +0.05%): beats, noise (DM z +1.04) | 85.78 vs 85.74 (-0.04, -0.05%): does not beat, noise (DM z -0.70) |
| const_var | variance/crps | 44.90 vs 47.37 (+2.47, +5.22%): beats (DM z +14.28) | 55.14 vs 57.89 (+2.75, +4.75%): beats (DM z +12.27) | 63.77 vs 66.66 (+2.89, +4.34%): beats (DM z +10.64) |
| const_var | variance/nll | 5.7843 vs 5.9261 (+0.1417): beats (DM z +10.14) | 5.9946 vs 6.1233 (+0.1287): beats (DM z +8.66) | 6.1471 vs 6.2611 (+0.1140): beats (DM z +7.34) |
| const_var | variance/pit_ks | 0.0617 vs 0.1063 (+0.0446): beats (boot z +8.55) | 0.0643 vs 0.1055 (+0.0412): beats (boot z +9.00) | 0.0699 vs 0.1009 (+0.0310): beats (boot z +6.57) |
| const_var | variance/corr_var_err2_spearman | 0.3490 vs 0.0000 (+0.3490): beats (boot z +13.58) | 0.3209 vs 0.0000 (+0.3209): beats (boot z +11.48) | 0.3283 vs 0.0000 (+0.3283): beats (boot z +10.95) |

## Backtest (costs included)

- n_trades: 445
- total_return: 0.0573
- sharpe_net: 9.1018
- sharpe_gross: 9.1018
- sortino: 12.5605
- max_drawdown: 0.0232
- hit_rate: 0.6719
- hit_rate_gross: 0.6719
- profit_factor: 1.2104
- avg_hold_bars: 9.3146
- exposure: 0.2791
- turnover: 911.9073
- fees_paid: 0.0000
- traded_notional: 9119103.3631
- breakeven_cost_bps: 1.2568
- gross_edge_per_trade_bps: 1.2668
- costs_paid: 0.0000
- gross_pnl: 573.0514
- net_pnl: 573.0514

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 52.7591, indicator 372.4528 (clip 20).
Clipped steps over the run: main 10.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.2657 / 4.3452 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.9437 / 7.5767 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.7103 / 3.6246 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.0030 / 7.6759 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.8077 / 12.6142 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.3854 / 61.8468 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 34.6854 / 31.2631 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 52.7591 / 372.4528 | 7.0000 / 5.0000 | 16.3% / 11.6% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.985 (corr skip/tower=0.027), h1=0.953 (corr skip/tower=-0.035), h2=0.968 (corr skip/tower=-0.118).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8626, long_above 0.5170, short_below 0.4825, median 0.5004. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.73% | +9.10 | +2.32% | 445 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.84% .. +4.84%) | -0.04% | -0.05 | | |

The random null enters at the strategy's rate (0.0416 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 99% of its seeds on net return, 92% on net Sharpe and 99% on gross return.
