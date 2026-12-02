# Evaluation report - dev split - run `20261201T224533Z-006d0d20-79c8c492-hyg_noLET__f-7__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9950 | 10794 | 11303 |
| n_eff of the scored moves (n scored // bars ahead) | 995 | 719 | 565 |
| true up-rate | 0.5172 | 0.5207 | 0.5198 |
| calls up (predicted up-rate) | 0.4237 | 0.4365 | 0.3526 |
| accuracy | 0.5244 | 0.5292 | 0.5293 |
| balanced accuracy | 0.5271 | 0.5319 | 0.5352 |
| precision (up) | 0.5491 | 0.5571 | 0.5696 |
| recall / sensitivity (up) | 0.4499 | 0.4671 | 0.3864 |
| specificity (down) | 0.6043 | 0.5966 | 0.6840 |
| F1 (up) | 0.4946 | 0.5081 | 0.4604 |
| MCC | 0.0548 | 0.0642 | 0.0736 |
| AUC | 0.5328 | 0.5382 | 0.5425 |
| Brier | 0.2497 | 0.2495 | 0.2492 |
| ECE (positive class) | 0.0232 | 0.0255 | 0.0291 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0172 | 0.0207 | 0.0198 |
| TP / FP / TN / FN | 2315 / 1901 / 2903 / 2831 | 2625 / 2087 / 3087 / 2995 | 2270 / 1715 / 3713 / 3605 |
| Gaussian readout: calls up | 0.4552 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0127 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4973 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0172 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4552 | 0.4238 | 0.4372 |
| Gaussian readout of the raw heads: MCC | -0.0127 | -0.0475 | -0.0342 |
| Gaussian readout of the raw heads: AUC | 0.4973 | 0.4775 | 0.4776 |
| Gaussian readout of the raw heads: Brier | 0.2530 | 0.2567 | 0.2583 |
| Gaussian readout of the raw heads: ECE | 0.0507 | 0.0780 | 0.0792 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 124.93 | 153.35 | 177.09 |
| RMSE ($), raw heads | 125.20 | 154.83 | 179.28 |
| RMSE ($), zero prediction | 124.94 | 153.35 | 177.09 |
| MAE ($), served | 85.93 | 105.70 | 122.06 |
| MAE ($), raw heads | 86.60 | 107.31 | 124.49 |
| MAE ($), zero prediction | 85.93 | 105.70 | 122.06 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0002 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0042 | -0.0194 | -0.0249 |
| EV, served | 0.0002 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0037 | -0.0187 | -0.0242 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0333 | -0.0128 | -0.0085 |
| corr, Spearman, raw heads | -0.0056 | -0.0361 | -0.0267 |
| mean predicted ($), served | -0.03 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -1.16 | -1.59 | -1.86 |
| mean realised ($) | 2.68 | 3.99 | 5.24 |
| share predicted up, raw heads | 0.4564 | 0.4120 | 0.4278 |
| share realised up | 0.5113 | 0.5193 | 0.5196 |
| shrink beta (served = beta x raw, fit on cal) | 0.0267 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.10 | 77.65 | 89.87 |
| CRPSS vs constant variance | 0.1540 | 0.1503 | 0.1470 |
| NLL | 6.1785 | 6.4080 | 6.5430 |
| PIT KS | 0.0425 | 0.0388 | 0.0493 |
| var / err^2 Spearman | 0.3095 | 0.2970 | 0.3026 |
| coverage of the 90% interval | 0.9053 | 0.9049 | 0.9040 |
| width of the 90% interval ($) | 393.00 | 486.19 | 562.36 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0190 | [-0.0135, 0.0584] | NOISE |
| h1 | 0.0261 | [-0.0112, 0.0681] | NOISE |
| h2 | 0.0285 | [-0.0049, 0.0601] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.027 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6717 | n/a (beta = 0: served delta is 0) | 0.5972 |
| abs(d h1) <= abs(d h2) | 0.6820 | n/a (beta = 0: served delta is 0) | 0.5736 |
| full chain h0 <= h1 <= h2 | 0.4079 | n/a (beta = 0: served delta is 0) | 0.3075 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4800 | 0.5489 | 0.5394 | 0.2982 |
| expected if the two signs were independent | 0.5083 | 0.5120 | 0.5227 | 0.2883 |

- P(up) unanimity (all three horizons call the same side): 0.8120

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0548 vs 0.0527 (+0.0021): beats, noise (boot z +0.16) | 0.0642 vs 0.0799 (-0.0157): does not beat, noise (boot z -1.07) | 0.0736 vs 0.0776 (-0.0040): does not beat, noise (boot z -0.31) |
| logreg_lags | direction/auc | 0.5328 vs 0.5297 (+0.0031): beats, noise (boot z +0.84) | 0.5382 vs 0.5412 (-0.0030): does not beat, noise (boot z -1.18) | 0.5425 vs 0.5441 (-0.0016): does not beat, noise (boot z -0.54) |
| logreg_lags | direction/brier | 0.2497 vs 0.2498 (+0.0001): beats, noise (DM z +0.24) | 0.2495 vs 0.2496 (+0.0001): beats, noise (DM z +0.32) | 0.2492 vs 0.2495 (+0.0002): beats, noise (DM z +0.69) |
| logreg_lags | direction/ece_pos | 0.0232 vs 0.0246 (+0.0014): beats, noise (boot z +0.33) | 0.0255 vs 0.0294 (+0.0039): beats, noise (boot z +0.85) | 0.0291 vs 0.0312 (+0.0021): beats, noise (boot z +0.61) |
| logreg_lags | direction/acc | 0.5244 vs 0.5148 (+0.0096): beats, noise (DM z +1.25) | 0.5292 vs 0.5245 (+0.0047): beats, noise (DM z +0.52) | 0.5293 vs 0.5198 (+0.0096): beats, noise (DM z +1.19) |
| logreg_lags | direction/bal_acc | 0.5271 vs 0.5231 (+0.0040): beats, noise (boot z +0.63) | 0.5319 vs 0.5347 (-0.0029): does not beat, noise (boot z -0.40) | 0.5352 vs 0.5314 (+0.0038): beats, noise (boot z +0.60) |
| class_prior | direction/mcc | 0.0548 vs 0.0000 (+0.0548): beats (boot z +2.39) | 0.0642 vs 0.0000 (+0.0642): beats (boot z +2.80) | 0.0736 vs 0.0000 (+0.0736): beats (boot z +3.29) |
| class_prior | direction/auc | 0.5328 vs 0.5000 (+0.0328): beats (boot z +2.37) | 0.5382 vs 0.5000 (+0.0382): beats (boot z +2.54) | 0.5425 vs 0.5000 (+0.0425): beats (boot z +2.90) |
| class_prior | direction/brier | 0.2497 vs 0.2502 (+0.0005): beats, noise (DM z +0.61) | 0.2495 vs 0.2503 (+0.0008): beats, noise (DM z +0.95) | 0.2492 vs 0.2503 (+0.0010): beats, noise (DM z +1.42) |
| class_prior | direction/ece_pos | 0.0232 vs 0.0225 (-0.0008): does not beat, noise (boot z -0.16) | 0.0255 vs 0.0268 (+0.0013): beats, noise (boot z +0.22) | 0.0291 vs 0.0260 (-0.0030): does not beat, noise (boot z -0.50) |
| class_prior | direction/acc | 0.5244 vs 0.4828 (+0.0416): beats (DM z +2.71) | 0.5292 vs 0.4793 (+0.0498): beats (DM z +2.96) | 0.5293 vs 0.4802 (+0.0491): beats (DM z +3.25) |
| class_prior | direction/bal_acc | 0.5271 vs 0.5000 (+0.0271): beats (boot z +2.39) | 0.5319 vs 0.5000 (+0.0319): beats (boot z +2.80) | 0.5352 vs 0.5000 (+0.0352): beats (boot z +3.28) |
| zero_delta | delta/rmse | 124.93 vs 124.94 (+0.01, +0.01%): beats, noise (DM z +1.24) | 153.35 vs 153.35 (+0.00, +0.00%): does not beat | 177.09 vs 177.09 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 85.93 vs 85.93 (-0.00, -0.00%): does not beat, noise (DM z -0.46) | 105.70 vs 105.70 (+0.00, +0.00%): does not beat | 122.06 vs 122.06 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 124.93 vs 125.18 (+0.25, +0.20%): beats, noise (DM z +1.92) | 153.35 vs 153.79 (+0.44, +0.29%): beats, noise (DM z +1.84) | 177.09 vs 177.76 (+0.67, +0.38%): beats, noise (DM z +1.84) |
| mean_delta | delta/mae | 85.93 vs 86.21 (+0.28, +0.32%): beats (DM z +2.53) | 105.70 vs 106.28 (+0.58, +0.54%): beats (DM z +2.93) | 122.06 vs 122.89 (+0.84, +0.68%): beats (DM z +2.84) |
| const_var | variance/crps | 63.10 vs 74.59 (+11.49, +15.40%): beats (DM z +25.99) | 77.65 vs 91.38 (+13.73, +15.03%): beats (DM z +20.87) | 89.87 vs 105.35 (+15.48, +14.70%): beats (DM z +18.68) |
| const_var | variance/nll | 6.1785 vs 6.4531 (+0.2746): beats (DM z +5.70) | 6.4080 vs 6.6533 (+0.2454): beats (DM z +3.59) | 6.5430 vs 6.7937 (+0.2507): beats (DM z +3.99) |
| const_var | variance/pit_ks | 0.0425 vs 0.1888 (+0.1464): beats (boot z +21.05) | 0.0388 vs 0.1882 (+0.1494): beats (boot z +17.12) | 0.0493 vs 0.1886 (+0.1394): beats (boot z +15.55) |
| const_var | variance/corr_var_err2_spearman | 0.3095 vs 0.0000 (+0.3095): beats (boot z +12.69) | 0.2970 vs 0.0000 (+0.2970): beats (boot z +11.09) | 0.3026 vs 0.0000 (+0.3026): beats (boot z +10.56) |

## Backtest (costs included)

- n_trades: 462
- total_return: 0.0938
- sharpe_net: 10.7835
- sharpe_gross: 10.7835
- sortino: 14.9189
- max_drawdown: 0.0368
- hit_rate: 0.6364
- hit_rate_gross: 0.6364
- profit_factor: 1.2404
- avg_hold_bars: 10.6883
- exposure: 0.3325
- turnover: 974.5224
- fees_paid: 0.0000
- traded_notional: 9745728.2005
- breakeven_cost_bps: 1.9249
- gross_edge_per_trade_bps: 1.9667
- costs_paid: 0.0000
- gross_pnl: 937.9613
- net_pnl: 937.9613

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 32.0462, indicator 93.4190 (clip 20).
Clipped steps over the run: main 3.0000, indicator 5.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.0462 / 10.8426 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3978.0000 / 4192.0000 / 4309.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3040 / 1.9363 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3943.0000 / 4166.0000 / 4276.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.5561 / 8.4413 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3971.0000 / 4181.0000 / 4290.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.2178 / 9.3447 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4805.0000 / 4994.0000 / 5165.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 21.5639 / 59.8140 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3967.0000 / 4197.0000 / 4299.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 12.4091 / 18.3678 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4017.0000 / 4209.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.3904 / 10.6995 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4179.0000 / 4356.0000 / 4462.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 12.2797 / 40.7854 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3953.0000 / 4154.0000 / 4285.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 20.0493 / 93.4190 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3978.0000 / 4169.0000 / 4314.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.942 (corr skip/tower=0.134), h1=0.899 (corr skip/tower=0.081), h2=0.894 (corr skip/tower=-0.007).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2689, long_above 0.5343, short_below 0.4614, median 0.4944. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +9.38% | +10.78 | +3.68% | 462 |
| buy and hold | +5.54% | +4.90 | +5.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.80% .. +6.04%) | +0.27% | +0.42 | | |

The random null enters at the strategy's rate (0.0466 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 98% on net Sharpe and 100% on gross return.
