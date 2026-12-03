# Evaluation report - dev split - run `20261203T213630Z-1211d6bd-89aca59e-noprobe__f-10__s0-2e40da`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5901 | 0.6950 | 0.6732 |
| accuracy | 0.5202 | 0.5287 | 0.5346 |
| balanced accuracy | 0.5185 | 0.5241 | 0.5303 |
| precision (up) | 0.5249 | 0.5291 | 0.5350 |
| recall / sensitivity (up) | 0.6083 | 0.7185 | 0.7027 |
| specificity (down) | 0.4287 | 0.3297 | 0.3578 |
| F1 (up) | 0.5635 | 0.6094 | 0.6075 |
| MCC | 0.0376 | 0.0524 | 0.0645 |
| AUC | 0.5209 | 0.5287 | 0.5404 |
| AUC unmasked (every bar that moved, no deadband) | 0.5193 | 0.5202 | 0.5292 |
| Brier | 0.2496 | 0.2495 | 0.2492 |
| ECE (positive class) | 0.0106 | 0.0180 | 0.0228 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2682 / 2428 / 1822 / 1727 | 3569 / 3177 / 1563 / 1398 | 3707 / 3222 / 1795 / 1568 |
| Gaussian readout: calls up | 0.7925 | 0.7271 | 0.7474 |
| Gaussian readout: MCC | 0.0308 | 0.0349 | 0.0392 |
| Gaussian readout: AUC | 0.5253 | 0.5267 | 0.5208 |
| Gaussian readout: Brier | 0.2499 | 0.2495 | 0.2498 |
| Gaussian readout: ECE | 0.0163 | 0.0116 | 0.0177 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.29 | 154.34 | 178.54 |
| RMSE ($), raw heads | 126.64 | 155.30 | 182.39 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.30 | 101.65 | 118.15 |
| MAE ($), raw heads | 84.54 | 103.18 | 123.29 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0002 | 0.0011 | 0.0004 |
| skill vs zero, raw heads | -0.0215 | -0.0113 | -0.0432 |
| EV, served | 0.0001 | 0.0006 | -0.0001 |
| EV, raw heads | -0.0133 | -0.0105 | -0.0341 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0229 | 0.0253 | 0.0002 |
| corr, Spearman, raw heads | 0.0251 | 0.0225 | 0.0147 |
| mean predicted ($), served | 0.29 | 1.60 | 1.52 |
| mean predicted ($), raw heads | 14.65 | 10.53 | 23.90 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.8373 | 0.7645 | 0.7763 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0196 | 0.1522 | 0.0635 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.27 | 76.48 | 89.70 |
| CRPSS vs constant variance | 0.1471 | 0.1438 | 0.1322 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1466 | 6.3408 | 6.5145 |
| PIT KS | 0.0981 | 0.0870 | 0.1032 |
| var / err^2 Spearman | 0.3501 | 0.3351 | 0.3359 |
| coverage of the 90% interval | 0.8922 | 0.8852 | 0.8787 |
| width of the 90% interval ($) | 346.18 | 418.50 | 477.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0059 | [-0.0290, 0.0398] | NOISE |
| h1 | -0.0097 | [-0.0505, 0.0228] | NOISE |
| h2 | 0.0059 | [-0.0412, 0.0442] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.020 / h1 0.152 / h2 0.063) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.3492 | 0.9708 | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.8070 | 0.3346 | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.2538 | 0.3085 | 0.3277 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6647 | 0.7540 | 0.7688 | 0.5786 |
| expected if the two signs were independent | 0.5854 | 0.6184 | 0.6083 | 0.4553 |

- P(up) unanimity (all three horizons call the same side): 0.8170

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0376 vs 0.0008 (+0.0369): beats (boot z +2.32) | 0.0524 vs 0.0176 (+0.0348): beats, noise (boot z +1.48) | 0.0645 vs 0.0411 (+0.0234): beats, noise (boot z +0.89) |
| logreg_lags | direction/auc | 0.5209 vs 0.5127 (+0.0082): beats, noise (boot z +1.83) | 0.5287 vs 0.5147 (+0.0140): beats (boot z +2.05) | 0.5404 vs 0.5271 (+0.0133): beats, noise (boot z +1.44) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.97) | 0.2495 vs 0.2498 (+0.0004): beats, noise (DM z +1.11) | 0.2492 vs 0.2495 (+0.0003): beats, noise (DM z +1.02) |
| logreg_lags | direction/ece_pos | 0.0106 vs 0.0173 (+0.0068): beats, noise (boot z +0.60) | 0.0180 vs 0.0174 (-0.0007): does not beat, noise (boot z -0.06) | 0.0228 vs 0.0170 (-0.0058): does not beat, noise (boot z -0.56) |
| logreg_lags | direction/acc | 0.5202 vs 0.4986 (+0.0216): beats (DM z +2.29) | 0.5287 vs 0.5060 (+0.0227): beats, noise (DM z +1.54) | 0.5346 vs 0.5179 (+0.0167): beats, noise (DM z +1.09) |
| logreg_lags | direction/bal_acc | 0.5185 vs 0.5004 (+0.0181): beats (boot z +2.33) | 0.5241 vs 0.5086 (+0.0155): beats, noise (boot z +1.40) | 0.5303 vs 0.5202 (+0.0101): beats, noise (boot z +0.81) |
| contrarian | direction/mcc | 0.0376 vs 0.0009 (+0.0367): beats, noise (boot z +1.76) | 0.0524 vs 0.0099 (+0.0425): beats, noise (boot z +1.61) | 0.0645 vs 0.0239 (+0.0407): beats, noise (boot z +1.39) |
| contrarian | direction/auc | 0.5209 vs 0.5048 (+0.0161): beats, noise (boot z +1.87) | 0.5287 vs 0.5139 (+0.0148): beats, noise (boot z +1.65) | 0.5404 vs 0.5316 (+0.0088): beats, noise (boot z +0.82) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.43) | 0.2495 vs 0.2499 (+0.0004): beats, noise (DM z +1.32) | 0.2492 vs 0.2494 (+0.0002): beats, noise (DM z +0.59) |
| contrarian | direction/ece_pos | 0.0106 vs 0.0150 (+0.0044): beats, noise (boot z +0.42) | 0.0180 vs 0.0169 (-0.0012): does not beat, noise (boot z -0.11) | 0.0228 vs 0.0167 (-0.0062): does not beat, noise (boot z -0.53) |
| contrarian | direction/acc | 0.5202 vs 0.4976 (+0.0225): beats, noise (DM z +1.83) | 0.5287 vs 0.5015 (+0.0272): beats, noise (DM z +1.66) | 0.5346 vs 0.5075 (+0.0271): beats, noise (DM z +1.48) |
| contrarian | direction/bal_acc | 0.5185 vs 0.5004 (+0.0181): beats, noise (boot z +1.79) | 0.5241 vs 0.5048 (+0.0194): beats, noise (boot z +1.57) | 0.5303 vs 0.5114 (+0.0189): beats, noise (boot z +1.38) |
| class_prior | direction/mcc | 0.0376 vs 0.0000 (+0.0376): beats, noise (boot z +1.64) | 0.0524 vs 0.0000 (+0.0524): beats (boot z +2.20) | 0.0645 vs 0.0000 (+0.0645): beats (boot z +2.33) |
| class_prior | direction/auc | 0.5209 vs 0.5000 (+0.0209): beats, noise (boot z +1.47) | 0.5287 vs 0.5000 (+0.0287): beats, noise (boot z +1.89) | 0.5404 vs 0.5000 (+0.0404): beats (boot z +2.38) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.42) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.50) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +1.84) |
| class_prior | direction/ece_pos | 0.0106 vs 0.0131 (+0.0025): beats, noise (boot z +0.32) | 0.0180 vs 0.0150 (-0.0031): does not beat, noise (boot z -0.32) | 0.0228 vs 0.0157 (-0.0071): does not beat, noise (boot z -0.61) |
| class_prior | direction/acc | 0.5202 vs 0.4908 (+0.0293): beats, noise (DM z +1.44) | 0.5287 vs 0.4883 (+0.0404): beats, noise (DM z +1.57) | 0.5346 vs 0.4875 (+0.0471): beats, noise (DM z +1.71) |
| class_prior | direction/bal_acc | 0.5185 vs 0.5000 (+0.0185): beats, noise (boot z +1.64) | 0.5241 vs 0.5000 (+0.0241): beats (boot z +2.21) | 0.5303 vs 0.5000 (+0.0303): beats (boot z +2.33) |
| zero_delta | delta/rmse | 125.29 vs 125.30 (+0.01, +0.01%): beats, noise (DM z +1.55) | 154.34 vs 154.43 (+0.08, +0.05%): beats, noise (DM z +0.95) | 178.54 vs 178.57 (+0.03, +0.02%): beats, noise (DM z +0.45) |
| zero_delta | delta/mae | 82.30 vs 82.32 (+0.02, +0.02%): beats, noise (DM z +1.83) | 101.65 vs 101.69 (+0.04, +0.04%): beats, noise (DM z +0.50) | 118.15 vs 118.17 (+0.02, +0.02%): beats, noise (DM z +0.31) |
| mean_delta | delta/rmse | 125.29 vs 125.37 (+0.08, +0.06%): beats, noise (DM z +1.52) | 154.34 vs 154.55 (+0.21, +0.13%): beats, noise (DM z +1.48) | 178.54 vs 178.76 (+0.22, +0.12%): beats, noise (DM z +1.26) |
| mean_delta | delta/mae | 82.30 vs 82.39 (+0.09, +0.10%): beats, noise (DM z +1.74) | 101.65 vs 101.77 (+0.12, +0.12%): beats, noise (DM z +0.89) | 118.15 vs 118.30 (+0.15, +0.13%): beats, noise (DM z +0.90) |
| const_var | variance/crps | 62.27 vs 73.01 (+10.74, +14.71%): beats (DM z +32.55) | 76.48 vs 89.33 (+12.85, +14.38%): beats (DM z +23.56) | 89.70 vs 103.37 (+13.67, +13.22%): beats (DM z +21.85) |
| const_var | variance/nll | 6.1466 vs 6.4391 (+0.2925): beats (DM z +15.91) | 6.3408 vs 6.6337 (+0.2929): beats (DM z +12.52) | 6.5145 vs 6.7746 (+0.2601): beats (DM z +12.75) |
| const_var | variance/pit_ks | 0.0981 vs 0.1872 (+0.0891): beats (boot z +22.34) | 0.0870 vs 0.1888 (+0.1018): beats (boot z +15.12) | 0.1032 vs 0.1889 (+0.0857): beats (boot z +17.65) |
| const_var | variance/corr_var_err2_spearman | 0.3501 vs 0.0000 (+0.3501): beats (boot z +13.00) | 0.3351 vs 0.0000 (+0.3351): beats (boot z +11.44) | 0.3359 vs 0.0000 (+0.3359): beats (boot z +11.05) |
| rv_gauss | variance/crps | 62.27 vs 60.31 (-1.96, -3.25%): does not beat, significantly worse (DM z -8.91) | 76.48 vs 74.73 (-1.75, -2.34%): does not beat, significantly worse (DM z -5.40) | 89.70 vs 87.11 (-2.59, -2.97%): does not beat, significantly worse (DM z -5.80) |
| rv_gauss | variance/nll | 6.1466 vs 6.1853 (+0.0388): beats, noise (DM z +0.97) | 6.3408 vs 6.4271 (+0.0863): beats, noise (DM z +1.87) | 6.5145 vs 6.5912 (+0.0767): beats, noise (DM z +1.45) |
| rv_gauss | variance/pit_ks | 0.0981 vs 0.0285 (-0.0696): does not beat, significantly worse (boot z -8.33) | 0.0870 vs 0.0362 (-0.0508): does not beat, significantly worse (boot z -4.88) | 0.1032 vs 0.0405 (-0.0627): does not beat, significantly worse (boot z -5.54) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3501 vs 0.3612 (-0.0110): does not beat, noise (boot z -1.38) | 0.3351 vs 0.3506 (-0.0155): does not beat, noise (boot z -1.63) | 0.3359 vs 0.3413 (-0.0054): does not beat, noise (boot z -0.57) |
| har | variance/crps | 62.27 vs 60.06 (-2.21, -3.69%): does not beat, significantly worse (DM z -10.14) | 76.48 vs 74.29 (-2.19, -2.94%): does not beat, significantly worse (DM z -6.90) | 89.70 vs 86.52 (-3.18, -3.67%): does not beat, significantly worse (DM z -7.67) |
| har | variance/nll | 6.1466 vs 6.1874 (+0.0408): beats, noise (DM z +0.78) | 6.3408 vs 6.3925 (+0.0517): beats, noise (DM z +1.01) | 6.5145 vs 6.5343 (+0.0199): beats, noise (DM z +0.38) |
| har | variance/pit_ks | 0.0981 vs 0.0277 (-0.0704): does not beat, significantly worse (boot z -8.36) | 0.0870 vs 0.0310 (-0.0559): does not beat, significantly worse (boot z -5.44) | 0.1032 vs 0.0331 (-0.0701): does not beat, significantly worse (boot z -6.30) |
| har | variance/corr_var_err2_spearman | 0.3501 vs 0.3674 (-0.0173): does not beat, significantly worse (boot z -2.53) | 0.3351 vs 0.3568 (-0.0217): does not beat, significantly worse (boot z -2.37) | 0.3359 vs 0.3464 (-0.0105): does not beat, noise (boot z -1.09) |

## Backtest (costs included)

- n_trades: 405
- total_return: 0.0034
- sharpe_net: 0.6513
- sharpe_gross: 0.6513
- sortino: 0.9000
- max_drawdown: 0.0321
- hit_rate: 0.6049
- hit_rate_gross: 0.6049
- profit_factor: 1.0127
- avg_hold_bars: 10.3926
- exposure: 0.2834
- turnover: 820.1949
- fees_paid: 0.0000
- traded_notional: 8202023.0289
- breakeven_cost_bps: 0.0837
- gross_edge_per_trade_bps: 0.1021
- costs_paid: 0.0000
- gross_pnl: 34.3055
- net_pnl: 34.3055

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 129.7429, indicator 707.5762 (clip 20).
Clipped steps over the run: main 8.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9597 / 3.8700 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.9088 / 1.7511 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.3550 / 1.6356 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.1379 / 8.2595 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 24.4540 / 154.8496 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3556.0000 / 3857.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 9.4973 / 15.8486 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3642.0000 / 3841.0000 / 4029.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 41.4495 / 137.0783 | 5.0000 / 5.0000 | 11.6% / 11.6% | 0.0000 | 3744.0000 / 4002.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 129.7429 / 707.5762 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3617.0000 / 3836.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.981 (corr skip/tower=0.393), h1=0.958 (corr skip/tower=0.263), h2=0.947 (corr skip/tower=0.367).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4697, long_above 0.5160, short_below 0.4827, median 0.5035. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.34% | +0.65 | +3.21% | 405 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.58% .. +4.18%) | +0.05% | +0.08 | | |

The random null enters at the strategy's rate (0.0381 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 50% of its seeds on net return, 50% on net Sharpe and 50% on gross return.
