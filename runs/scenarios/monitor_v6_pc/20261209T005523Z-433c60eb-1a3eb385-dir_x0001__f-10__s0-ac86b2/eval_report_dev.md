# Evaluation report - dev split - run `20261209T005523Z-433c60eb-1a3eb385-dir_x0001__f-10__s0-ac86b2`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5760 | 0.6832 | 0.6665 |
| accuracy | 0.5188 | 0.5289 | 0.5370 |
| balanced accuracy | 0.5174 | 0.5246 | 0.5329 |
| precision (up) | 0.5243 | 0.5297 | 0.5372 |
| recall / sensitivity (up) | 0.5931 | 0.7073 | 0.6986 |
| specificity (down) | 0.4416 | 0.3420 | 0.3672 |
| F1 (up) | 0.5566 | 0.6057 | 0.6073 |
| MCC | 0.0352 | 0.0529 | 0.0697 |
| AUC | 0.5208 | 0.5287 | 0.5412 |
| AUC unmasked (every bar that moved, no deadband) | 0.5191 | 0.5203 | 0.5299 |
| Brier | 0.2496 | 0.2495 | 0.2492 |
| ECE (positive class) | 0.0093 | 0.0183 | 0.0254 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2615 / 2373 / 1877 / 1794 | 3513 / 3119 / 1621 / 1454 | 3685 / 3175 / 1842 / 1590 |
| Gaussian readout: calls up | 0.7869 | 0.7258 | 0.7544 |
| Gaussian readout: MCC | 0.0352 | 0.0347 | 0.0342 |
| Gaussian readout: AUC | 0.5260 | 0.5269 | 0.5212 |
| Gaussian readout: Brier | 0.2498 | 0.2495 | 0.2497 |
| Gaussian readout: ECE | 0.0158 | 0.0102 | 0.0150 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.26 | 154.34 | 178.53 |
| RMSE ($), raw heads | 126.50 | 155.37 | 182.02 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.28 | 101.66 | 118.15 |
| MAE ($), raw heads | 84.43 | 103.31 | 122.93 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0006 | 0.0011 | 0.0005 |
| skill vs zero, raw heads | -0.0192 | -0.0123 | -0.0389 |
| EV, served | 0.0004 | 0.0006 | -0.0000 |
| EV, raw heads | -0.0118 | -0.0114 | -0.0297 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0296 | 0.0236 | 0.0044 |
| corr, Spearman, raw heads | 0.0243 | 0.0202 | 0.0162 |
| mean predicted ($), served | 0.72 | 1.86 | 1.71 |
| mean predicted ($), raw heads | 14.15 | 10.86 | 24.01 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.8337 | 0.7627 | 0.7828 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0509 | 0.1714 | 0.0712 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.26 | 76.49 | 89.78 |
| CRPSS vs constant variance | 0.1472 | 0.1437 | 0.1315 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1469 | 6.3417 | 6.5168 |
| PIT KS | 0.0973 | 0.0868 | 0.1041 |
| var / err^2 Spearman | 0.3501 | 0.3338 | 0.3358 |
| coverage of the 90% interval | 0.8920 | 0.8843 | 0.8785 |
| width of the 90% interval ($) | 346.37 | 418.34 | 477.97 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0066 | [-0.0279, 0.0409] | NOISE |
| h1 | -0.0099 | [-0.0503, 0.0217] | NOISE |
| h2 | 0.0026 | [-0.0425, 0.0420] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.051 / h1 0.171 / h2 0.071) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.3881 | 0.9307 | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.8189 | 0.3070 | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.2905 | 0.2519 | 0.3277 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6521 | 0.7486 | 0.7624 | 0.5710 |
| expected if the two signs were independent | 0.5744 | 0.6118 | 0.6076 | 0.4495 |

- P(up) unanimity (all three horizons call the same side): 0.8135

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0352 vs 0.0008 (+0.0344): beats (boot z +2.27) | 0.0529 vs 0.0176 (+0.0353): beats, noise (boot z +1.52) | 0.0697 vs 0.0411 (+0.0286): beats, noise (boot z +1.10) |
| logreg_lags | direction/auc | 0.5208 vs 0.5127 (+0.0080): beats, noise (boot z +1.83) | 0.5287 vs 0.5147 (+0.0140): beats (boot z +2.09) | 0.5412 vs 0.5271 (+0.0142): beats, noise (boot z +1.54) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.95) | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +1.13) | 0.2492 vs 0.2495 (+0.0003): beats, noise (DM z +1.06) |
| logreg_lags | direction/ece_pos | 0.0093 vs 0.0173 (+0.0081): beats, noise (boot z +0.75) | 0.0183 vs 0.0174 (-0.0009): does not beat, noise (boot z -0.09) | 0.0254 vs 0.0170 (-0.0084): does not beat, noise (boot z -0.76) |
| logreg_lags | direction/acc | 0.5188 vs 0.4986 (+0.0202): beats (DM z +2.24) | 0.5289 vs 0.5060 (+0.0229): beats, noise (DM z +1.59) | 0.5370 vs 0.5179 (+0.0191): beats, noise (DM z +1.26) |
| logreg_lags | direction/bal_acc | 0.5174 vs 0.5004 (+0.0170): beats (boot z +2.29) | 0.5246 vs 0.5086 (+0.0160): beats, noise (boot z +1.46) | 0.5329 vs 0.5202 (+0.0127): beats, noise (boot z +1.03) |
| contrarian | direction/mcc | 0.0352 vs 0.0009 (+0.0343): beats, noise (boot z +1.67) | 0.0529 vs 0.0099 (+0.0430): beats, noise (boot z +1.65) | 0.0697 vs 0.0239 (+0.0458): beats, noise (boot z +1.58) |
| contrarian | direction/auc | 0.5208 vs 0.5048 (+0.0160): beats, noise (boot z +1.88) | 0.5287 vs 0.5139 (+0.0148): beats, noise (boot z +1.70) | 0.5412 vs 0.5316 (+0.0097): beats, noise (boot z +0.91) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.46) | 0.2495 vs 0.2499 (+0.0004): beats, noise (DM z +1.34) | 0.2492 vs 0.2494 (+0.0002): beats, noise (DM z +0.61) |
| contrarian | direction/ece_pos | 0.0093 vs 0.0150 (+0.0057): beats, noise (boot z +0.57) | 0.0183 vs 0.0169 (-0.0014): does not beat, noise (boot z -0.13) | 0.0254 vs 0.0167 (-0.0087): does not beat, noise (boot z -0.72) |
| contrarian | direction/acc | 0.5188 vs 0.4976 (+0.0211): beats, noise (DM z +1.77) | 0.5289 vs 0.5015 (+0.0274): beats, noise (DM z +1.71) | 0.5370 vs 0.5075 (+0.0295): beats, noise (DM z +1.63) |
| contrarian | direction/bal_acc | 0.5174 vs 0.5004 (+0.0169): beats, noise (boot z +1.71) | 0.5246 vs 0.5048 (+0.0199): beats, noise (boot z +1.61) | 0.5329 vs 0.5114 (+0.0215): beats, noise (boot z +1.57) |
| class_prior | direction/mcc | 0.0352 vs 0.0000 (+0.0352): beats, noise (boot z +1.51) | 0.0529 vs 0.0000 (+0.0529): beats (boot z +2.21) | 0.0697 vs 0.0000 (+0.0697): beats (boot z +2.52) |
| class_prior | direction/auc | 0.5208 vs 0.5000 (+0.0208): beats, noise (boot z +1.45) | 0.5287 vs 0.5000 (+0.0287): beats, noise (boot z +1.89) | 0.5412 vs 0.5000 (+0.0412): beats (boot z +2.43) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.40) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.49) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +1.87) |
| class_prior | direction/ece_pos | 0.0093 vs 0.0131 (+0.0038): beats, noise (boot z +0.52) | 0.0183 vs 0.0150 (-0.0033): does not beat, noise (boot z -0.35) | 0.0254 vs 0.0157 (-0.0097): does not beat, noise (boot z -0.78) |
| class_prior | direction/acc | 0.5188 vs 0.4908 (+0.0279): beats, noise (DM z +1.40) | 0.5289 vs 0.4883 (+0.0406): beats, noise (DM z +1.60) | 0.5370 vs 0.4875 (+0.0496): beats, noise (DM z +1.81) |
| class_prior | direction/bal_acc | 0.5174 vs 0.5000 (+0.0174): beats, noise (boot z +1.51) | 0.5246 vs 0.5000 (+0.0246): beats (boot z +2.22) | 0.5329 vs 0.5000 (+0.0329): beats (boot z +2.53) |
| zero_delta | delta/rmse | 125.26 vs 125.30 (+0.04, +0.03%): beats, noise (DM z +1.62) | 154.34 vs 154.43 (+0.08, +0.06%): beats, noise (DM z +0.85) | 178.53 vs 178.57 (+0.04, +0.02%): beats, noise (DM z +0.58) |
| zero_delta | delta/mae | 82.28 vs 82.32 (+0.04, +0.05%): beats, noise (DM z +1.69) | 101.66 vs 101.69 (+0.03, +0.03%): beats, noise (DM z +0.36) | 118.15 vs 118.17 (+0.03, +0.02%): beats, noise (DM z +0.36) |
| mean_delta | delta/rmse | 125.26 vs 125.37 (+0.11, +0.08%): beats, noise (DM z +1.78) | 154.34 vs 154.55 (+0.21, +0.13%): beats, noise (DM z +1.40) | 178.53 vs 178.76 (+0.23, +0.13%): beats, noise (DM z +1.28) |
| mean_delta | delta/mae | 82.28 vs 82.39 (+0.11, +0.13%): beats, noise (DM z +1.79) | 101.66 vs 101.77 (+0.11, +0.11%): beats, noise (DM z +0.79) | 118.15 vs 118.30 (+0.16, +0.13%): beats, noise (DM z +0.90) |
| const_var | variance/crps | 62.26 vs 73.01 (+10.75, +14.72%): beats (DM z +32.57) | 76.49 vs 89.33 (+12.83, +14.37%): beats (DM z +23.51) | 89.78 vs 103.37 (+13.59, +13.15%): beats (DM z +21.99) |
| const_var | variance/nll | 6.1469 vs 6.4391 (+0.2922): beats (DM z +15.82) | 6.3417 vs 6.6337 (+0.2920): beats (DM z +12.51) | 6.5168 vs 6.7746 (+0.2577): beats (DM z +12.83) |
| const_var | variance/pit_ks | 0.0973 vs 0.1872 (+0.0899): beats (boot z +20.13) | 0.0868 vs 0.1888 (+0.1020): beats (boot z +14.39) | 0.1041 vs 0.1889 (+0.0848): beats (boot z +17.29) |
| const_var | variance/corr_var_err2_spearman | 0.3501 vs 0.0000 (+0.3501): beats (boot z +13.01) | 0.3338 vs 0.0000 (+0.3338): beats (boot z +11.38) | 0.3358 vs 0.0000 (+0.3358): beats (boot z +11.03) |
| rv_gauss | variance/crps | 62.26 vs 60.31 (-1.95, -3.23%): does not beat, significantly worse (DM z -8.82) | 76.49 vs 74.73 (-1.76, -2.36%): does not beat, significantly worse (DM z -5.42) | 89.78 vs 87.11 (-2.67, -3.06%): does not beat, significantly worse (DM z -5.89) |
| rv_gauss | variance/nll | 6.1469 vs 6.1853 (+0.0385): beats, noise (DM z +0.97) | 6.3417 vs 6.4271 (+0.0854): beats, noise (DM z +1.85) | 6.5168 vs 6.5912 (+0.0743): beats, noise (DM z +1.40) |
| rv_gauss | variance/pit_ks | 0.0973 vs 0.0285 (-0.0688): does not beat, significantly worse (boot z -7.93) | 0.0868 vs 0.0362 (-0.0506): does not beat, significantly worse (boot z -4.76) | 0.1041 vs 0.0405 (-0.0636): does not beat, significantly worse (boot z -5.60) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3501 vs 0.3612 (-0.0111): does not beat, noise (boot z -1.36) | 0.3338 vs 0.3506 (-0.0168): does not beat, noise (boot z -1.69) | 0.3358 vs 0.3413 (-0.0054): does not beat, noise (boot z -0.58) |
| har | variance/crps | 62.26 vs 60.06 (-2.20, -3.67%): does not beat, significantly worse (DM z -10.04) | 76.49 vs 74.29 (-2.20, -2.96%): does not beat, significantly worse (DM z -6.89) | 89.78 vs 86.52 (-3.26, -3.76%): does not beat, significantly worse (DM z -7.72) |
| har | variance/nll | 6.1469 vs 6.1874 (+0.0405): beats, noise (DM z +0.78) | 6.3417 vs 6.3925 (+0.0508): beats, noise (DM z +0.99) | 6.5168 vs 6.5343 (+0.0175): beats, noise (DM z +0.33) |
| har | variance/pit_ks | 0.0973 vs 0.0277 (-0.0696): does not beat, significantly worse (boot z -7.96) | 0.0868 vs 0.0310 (-0.0557): does not beat, significantly worse (boot z -5.30) | 0.1041 vs 0.0331 (-0.0711): does not beat, significantly worse (boot z -6.36) |
| har | variance/corr_var_err2_spearman | 0.3501 vs 0.3674 (-0.0173): does not beat, significantly worse (boot z -2.48) | 0.3338 vs 0.3568 (-0.0231): does not beat, significantly worse (boot z -2.41) | 0.3358 vs 0.3464 (-0.0106): does not beat, noise (boot z -1.09) |

## Backtest (costs included)

- n_trades: 407
- total_return: 0.0001
- sharpe_net: 0.1337
- sharpe_gross: 0.1337
- sortino: 0.1838
- max_drawdown: 0.0311
- hit_rate: 0.6069
- hit_rate_gross: 0.6069
- profit_factor: 1.0005
- avg_hold_bars: 10.3317
- exposure: 0.2831
- turnover: 820.7126
- fees_paid: 0.0000
- traded_notional: 8207265.9260
- breakeven_cost_bps: 0.0032
- gross_edge_per_trade_bps: 0.0214
- costs_paid: 0.0000
- gross_pnl: 1.2957
- net_pnl: 1.2957

## Training health

4 epoch(s). Pre-clip gradient norm maximum over the run: main 30.9595, indicator 75.7592 (clip 20).
Clipped steps over the run: main 1.0000, indicator 1.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9595 / 11.1783 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.8431 / 0.5293 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.0403 / 2.5493 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 18.6731 / 75.7592 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 1 | value_share_low | soft | 0.0005 | < 0.0100 | a core loss term contributes almost nothing to the weighted loss | contrib_* in metrics.jsonl; the term's weight; its raw value |
| 2 | value_share_low | soft | 0.0005 | < 0.0100 | a core loss term contributes almost nothing to the weighted loss | contrib_* in metrics.jsonl; the term's weight; its raw value |
| 3 | value_share_low | soft | 0.0005 | < 0.0100 | a core loss term contributes almost nothing to the weighted loss | contrib_* in metrics.jsonl; the term's weight; its raw value |
| 4 | grad_share_low | soft | 0.0001 | < 0.0100 | a loss term carries almost none of the gradient: a dead path or a tiny weight | probe_grad_share_* per group; the term's weight; whether its output is constant |
| 4 | value_share_low | soft | 0.0005 | < 0.0100 | a core loss term contributes almost nothing to the weighted loss | contrib_* in metrics.jsonl; the term's weight; its raw value |

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.982 (corr skip/tower=0.403), h1=0.960 (corr skip/tower=0.239), h2=0.948 (corr skip/tower=0.386).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4717, long_above 0.5158, short_below 0.4825, median 0.5032. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.01% | +0.13 | +3.11% | 407 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.51% .. +4.20%) | +0.01% | -0.00 | | |

The random null enters at the strategy's rate (0.0382 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 49% of its seeds on net return, 49% on net Sharpe and 49% on gross return.
