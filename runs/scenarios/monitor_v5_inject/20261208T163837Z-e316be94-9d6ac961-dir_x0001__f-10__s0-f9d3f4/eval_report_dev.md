# Evaluation report - dev split - run `20261208T163837Z-e316be94-9d6ac961-dir_x0001__f-10__s0-f9d3f4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5762 | 0.6880 | 0.6586 |
| accuracy | 0.5177 | 0.5281 | 0.5362 |
| balanced accuracy | 0.5163 | 0.5237 | 0.5323 |
| precision (up) | 0.5234 | 0.5289 | 0.5370 |
| recall / sensitivity (up) | 0.5922 | 0.7111 | 0.6900 |
| specificity (down) | 0.4405 | 0.3363 | 0.3745 |
| F1 (up) | 0.5557 | 0.6066 | 0.6040 |
| MCC | 0.0330 | 0.0511 | 0.0681 |
| AUC | 0.5207 | 0.5285 | 0.5403 |
| AUC unmasked (every bar that moved, no deadband) | 0.5190 | 0.5200 | 0.5289 |
| Brier | 0.2496 | 0.2495 | 0.2492 |
| ECE (positive class) | 0.0091 | 0.0174 | 0.0247 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2611 / 2378 / 1872 / 1798 | 3532 / 3146 / 1594 / 1435 | 3640 / 3138 / 1879 / 1635 |
| Gaussian readout: calls up | 0.7880 | 0.7416 | 0.7353 |
| Gaussian readout: MCC | 0.0333 | 0.0369 | 0.0406 |
| Gaussian readout: AUC | 0.5266 | 0.5290 | 0.5185 |
| Gaussian readout: Brier | 0.2498 | 0.2494 | 0.2498 |
| Gaussian readout: ECE | 0.0150 | 0.0096 | 0.0176 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.27 | 154.36 | 178.55 |
| RMSE ($), raw heads | 126.53 | 155.64 | 182.36 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.28 | 101.67 | 118.16 |
| MAE ($), raw heads | 84.42 | 103.55 | 123.07 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0006 | 0.0008 | 0.0002 |
| skill vs zero, raw heads | -0.0198 | -0.0158 | -0.0428 |
| EV, served | 0.0003 | 0.0002 | -0.0003 |
| EV, raw heads | -0.0120 | -0.0138 | -0.0348 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0259 | 0.0163 | -0.0043 |
| corr, Spearman, raw heads | 0.0259 | 0.0237 | 0.0123 |
| mean predicted ($), served | 0.74 | 2.31 | 1.65 |
| mean predicted ($), raw heads | 14.36 | 12.57 | 22.92 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.8344 | 0.7781 | 0.7651 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0515 | 0.1841 | 0.0720 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.29 | 76.52 | 89.80 |
| CRPSS vs constant variance | 0.1469 | 0.1434 | 0.1313 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1484 | 6.3436 | 6.5182 |
| PIT KS | 0.0976 | 0.0861 | 0.1041 |
| var / err^2 Spearman | 0.3502 | 0.3340 | 0.3356 |
| coverage of the 90% interval | 0.8920 | 0.8849 | 0.8787 |
| width of the 90% interval ($) | 346.38 | 417.85 | 477.98 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0108 | [-0.0241, 0.0447] | NOISE |
| h1 | -0.0085 | [-0.0490, 0.0233] | NOISE |
| h2 | 0.0043 | [-0.0434, 0.0438] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.052 / h1 0.184 / h2 0.072) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4853 | 0.9523 | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.8051 | 0.2186 | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.3761 | 0.1816 | 0.3277 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6536 | 0.7574 | 0.7632 | 0.5785 |
| expected if the two signs were independent | 0.5745 | 0.6207 | 0.5965 | 0.4524 |

- P(up) unanimity (all three horizons call the same side): 0.8112

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0330 vs 0.0008 (+0.0323): beats (boot z +2.14) | 0.0511 vs 0.0176 (+0.0335): beats, noise (boot z +1.43) | 0.0681 vs 0.0411 (+0.0270): beats, noise (boot z +1.04) |
| logreg_lags | direction/auc | 0.5207 vs 0.5127 (+0.0080): beats, noise (boot z +1.82) | 0.5285 vs 0.5147 (+0.0138): beats (boot z +2.03) | 0.5403 vs 0.5271 (+0.0132): beats, noise (boot z +1.44) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.95) | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +1.11) | 0.2492 vs 0.2495 (+0.0003): beats, noise (DM z +1.02) |
| logreg_lags | direction/ece_pos | 0.0091 vs 0.0173 (+0.0083): beats, noise (boot z +0.79) | 0.0174 vs 0.0174 (-0.0001): does not beat, noise (boot z -0.01) | 0.0247 vs 0.0170 (-0.0077): does not beat, noise (boot z -0.70) |
| logreg_lags | direction/acc | 0.5177 vs 0.4986 (+0.0192): beats (DM z +2.13) | 0.5281 vs 0.5060 (+0.0220): beats, noise (DM z +1.52) | 0.5362 vs 0.5179 (+0.0184): beats, noise (DM z +1.23) |
| logreg_lags | direction/bal_acc | 0.5163 vs 0.5004 (+0.0160): beats (boot z +2.15) | 0.5237 vs 0.5086 (+0.0151): beats, noise (boot z +1.36) | 0.5323 vs 0.5202 (+0.0121): beats, noise (boot z +0.98) |
| contrarian | direction/mcc | 0.0330 vs 0.0009 (+0.0321): beats, noise (boot z +1.58) | 0.0511 vs 0.0099 (+0.0412): beats, noise (boot z +1.57) | 0.0681 vs 0.0239 (+0.0442): beats, noise (boot z +1.54) |
| contrarian | direction/auc | 0.5207 vs 0.5048 (+0.0159): beats, noise (boot z +1.88) | 0.5285 vs 0.5139 (+0.0145): beats, noise (boot z +1.66) | 0.5403 vs 0.5316 (+0.0088): beats, noise (boot z +0.83) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.46) | 0.2495 vs 0.2499 (+0.0004): beats, noise (DM z +1.33) | 0.2492 vs 0.2494 (+0.0002): beats, noise (DM z +0.57) |
| contrarian | direction/ece_pos | 0.0091 vs 0.0150 (+0.0059): beats, noise (boot z +0.61) | 0.0174 vs 0.0169 (-0.0006): does not beat, noise (boot z -0.05) | 0.0247 vs 0.0167 (-0.0081): does not beat, noise (boot z -0.66) |
| contrarian | direction/acc | 0.5177 vs 0.4976 (+0.0201): beats, noise (DM z +1.68) | 0.5281 vs 0.5015 (+0.0266): beats, noise (DM z +1.64) | 0.5362 vs 0.5075 (+0.0288): beats, noise (DM z +1.61) |
| contrarian | direction/bal_acc | 0.5163 vs 0.5004 (+0.0159): beats, noise (boot z +1.61) | 0.5237 vs 0.5048 (+0.0189): beats, noise (boot z +1.53) | 0.5323 vs 0.5114 (+0.0209): beats, noise (boot z +1.54) |
| class_prior | direction/mcc | 0.0330 vs 0.0000 (+0.0330): beats, noise (boot z +1.43) | 0.0511 vs 0.0000 (+0.0511): beats (boot z +2.13) | 0.0681 vs 0.0000 (+0.0681): beats (boot z +2.43) |
| class_prior | direction/auc | 0.5207 vs 0.5000 (+0.0207): beats, noise (boot z +1.45) | 0.5285 vs 0.5000 (+0.0285): beats, noise (boot z +1.87) | 0.5403 vs 0.5000 (+0.0403): beats (boot z +2.38) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.39) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.48) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +1.85) |
| class_prior | direction/ece_pos | 0.0091 vs 0.0131 (+0.0040): beats, noise (boot z +0.56) | 0.0174 vs 0.0150 (-0.0025): does not beat, noise (boot z -0.26) | 0.0247 vs 0.0157 (-0.0090): does not beat, noise (boot z -0.73) |
| class_prior | direction/acc | 0.5177 vs 0.4908 (+0.0269): beats, noise (DM z +1.34) | 0.5281 vs 0.4883 (+0.0398): beats, noise (DM z +1.56) | 0.5362 vs 0.4875 (+0.0488): beats, noise (DM z +1.80) |
| class_prior | direction/bal_acc | 0.5163 vs 0.5000 (+0.0163): beats, noise (boot z +1.43) | 0.5237 vs 0.5000 (+0.0237): beats (boot z +2.14) | 0.5323 vs 0.5000 (+0.0323): beats (boot z +2.44) |
| zero_delta | delta/rmse | 125.27 vs 125.30 (+0.04, +0.03%): beats, noise (DM z +1.51) | 154.36 vs 154.43 (+0.06, +0.04%): beats, noise (DM z +0.57) | 178.55 vs 178.57 (+0.02, +0.01%): beats, noise (DM z +0.27) |
| zero_delta | delta/mae | 82.28 vs 82.32 (+0.04, +0.05%): beats, noise (DM z +1.65) | 101.67 vs 101.69 (+0.02, +0.02%): beats, noise (DM z +0.22) | 118.16 vs 118.17 (+0.01, +0.01%): beats, noise (DM z +0.20) |
| mean_delta | delta/rmse | 125.27 vs 125.37 (+0.10, +0.08%): beats, noise (DM z +1.71) | 154.36 vs 154.55 (+0.19, +0.12%): beats, noise (DM z +1.15) | 178.55 vs 178.76 (+0.21, +0.12%): beats, noise (DM z +1.16) |
| mean_delta | delta/mae | 82.28 vs 82.39 (+0.11, +0.13%): beats, noise (DM z +1.77) | 101.67 vs 101.77 (+0.10, +0.10%): beats, noise (DM z +0.66) | 118.16 vs 118.30 (+0.15, +0.12%): beats, noise (DM z +0.84) |
| const_var | variance/crps | 62.29 vs 73.01 (+10.72, +14.69%): beats (DM z +32.40) | 76.52 vs 89.33 (+12.81, +14.34%): beats (DM z +23.38) | 89.80 vs 103.37 (+13.57, +13.13%): beats (DM z +21.85) |
| const_var | variance/nll | 6.1484 vs 6.4391 (+0.2907): beats (DM z +15.68) | 6.3436 vs 6.6337 (+0.2902): beats (DM z +12.36) | 6.5182 vs 6.7746 (+0.2563): beats (DM z +12.48) |
| const_var | variance/pit_ks | 0.0976 vs 0.1872 (+0.0896): beats (boot z +20.28) | 0.0861 vs 0.1888 (+0.1027): beats (boot z +13.59) | 0.1041 vs 0.1889 (+0.0847): beats (boot z +17.56) |
| const_var | variance/corr_var_err2_spearman | 0.3502 vs 0.0000 (+0.3502): beats (boot z +13.05) | 0.3340 vs 0.0000 (+0.3340): beats (boot z +11.39) | 0.3356 vs 0.0000 (+0.3356): beats (boot z +11.07) |
| rv_gauss | variance/crps | 62.29 vs 60.31 (-1.98, -3.27%): does not beat, significantly worse (DM z -8.97) | 76.52 vs 74.73 (-1.79, -2.40%): does not beat, significantly worse (DM z -5.56) | 89.80 vs 87.11 (-2.68, -3.08%): does not beat, significantly worse (DM z -6.01) |
| rv_gauss | variance/nll | 6.1484 vs 6.1853 (+0.0369): beats, noise (DM z +0.94) | 6.3436 vs 6.4271 (+0.0836): beats, noise (DM z +1.83) | 6.5182 vs 6.5912 (+0.0730): beats, noise (DM z +1.39) |
| rv_gauss | variance/pit_ks | 0.0976 vs 0.0285 (-0.0691): does not beat, significantly worse (boot z -8.03) | 0.0861 vs 0.0362 (-0.0499): does not beat, significantly worse (boot z -4.60) | 0.1041 vs 0.0405 (-0.0636): does not beat, significantly worse (boot z -5.60) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3502 vs 0.3612 (-0.0109): does not beat, noise (boot z -1.36) | 0.3340 vs 0.3506 (-0.0166): does not beat, noise (boot z -1.71) | 0.3356 vs 0.3413 (-0.0057): does not beat, noise (boot z -0.63) |
| har | variance/crps | 62.29 vs 60.06 (-2.23, -3.71%): does not beat, significantly worse (DM z -10.19) | 76.52 vs 74.29 (-2.23, -3.00%): does not beat, significantly worse (DM z -7.03) | 89.80 vs 86.52 (-3.27, -3.78%): does not beat, significantly worse (DM z -7.83) |
| har | variance/nll | 6.1484 vs 6.1874 (+0.0390): beats, noise (DM z +0.75) | 6.3436 vs 6.3925 (+0.0490): beats, noise (DM z +0.96) | 6.5182 vs 6.5343 (+0.0161): beats, noise (DM z +0.31) |
| har | variance/pit_ks | 0.0976 vs 0.0277 (-0.0699): does not beat, significantly worse (boot z -8.06) | 0.0861 vs 0.0310 (-0.0551): does not beat, significantly worse (boot z -5.11) | 0.1041 vs 0.0331 (-0.0711): does not beat, significantly worse (boot z -6.37) |
| har | variance/corr_var_err2_spearman | 0.3502 vs 0.3674 (-0.0172): does not beat, significantly worse (boot z -2.48) | 0.3340 vs 0.3568 (-0.0228): does not beat, significantly worse (boot z -2.41) | 0.3356 vs 0.3464 (-0.0108): does not beat, noise (boot z -1.16) |

## Backtest (costs included)

- n_trades: 400
- total_return: 0.0031
- sharpe_net: 0.6000
- sharpe_gross: 0.6000
- sortino: 0.8286
- max_drawdown: 0.0327
- hit_rate: 0.6075
- hit_rate_gross: 0.6075
- profit_factor: 1.0113
- avg_hold_bars: 10.3300
- exposure: 0.2782
- turnover: 809.0252
- fees_paid: 0.0000
- traded_notional: 8090320.6046
- breakeven_cost_bps: 0.0769
- gross_edge_per_trade_bps: 0.0961
- costs_paid: 0.0000
- gross_pnl: 31.1259
- net_pnl: 31.1259

## Training health

3 epoch(s). Pre-clip gradient norm maximum over the run: main 30.9595, indicator 14.7873 (clip 20).
Clipped steps over the run: main 1.0000, indicator 0.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9595 / 14.7873 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.6526 / 0.9981 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.9579 / 9.9934 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 1 | value_share_low | soft | 0.0005 | < 0.0100 | a core loss term contributes almost nothing to the weighted loss | contrib_* in metrics.jsonl; the term's weight; its raw value |
| 2 | grad_share_low | soft | 0.0000 | < 0.0001 | a loss term carries almost none of the gradient: a dead path or a tiny weight | probe_grad_share_* per group; the term's weight; whether its output is constant |
| 2 | value_share_low | soft | 0.0005 | < 0.0100 | a core loss term contributes almost nothing to the weighted loss | contrib_* in metrics.jsonl; the term's weight; its raw value |
| 3 | grad_share_low | soft | 0.0000 | < 0.0001 | a loss term carries almost none of the gradient: a dead path or a tiny weight | probe_grad_share_* per group; the term's weight; whether its output is constant |
| 3 | value_share_low | soft | 0.0005 | < 0.0100 | a core loss term contributes almost nothing to the weighted loss | contrib_* in metrics.jsonl; the term's weight; its raw value |

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.982 (corr skip/tower=0.371), h1=0.959 (corr skip/tower=0.239), h2=0.945 (corr skip/tower=0.391).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4747, long_above 0.5157, short_below 0.4824, median 0.5032. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.31% | +0.60 | +3.27% | 400 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.70% .. +3.92%) | +0.04% | +0.06 | | |

The random null enters at the strategy's rate (0.0373 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 51% of its seeds on net return, 49% on net Sharpe and 51% on gross return.
