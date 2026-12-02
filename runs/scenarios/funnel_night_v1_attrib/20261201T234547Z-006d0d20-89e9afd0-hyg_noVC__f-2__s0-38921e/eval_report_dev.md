# Evaluation report - dev split - run `20261201T234547Z-006d0d20-89e9afd0-hyg_noVC__f-2__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4253 | 0.3723 | 0.4045 |
| accuracy | 0.5177 | 0.5018 | 0.4973 |
| balanced accuracy | 0.5189 | 0.5057 | 0.5002 |
| precision (up) | 0.5305 | 0.5229 | 0.5154 |
| recall / sensitivity (up) | 0.4439 | 0.3778 | 0.4047 |
| specificity (down) | 0.5939 | 0.6336 | 0.5956 |
| F1 (up) | 0.4834 | 0.4386 | 0.4534 |
| MCC | 0.0383 | 0.0117 | 0.0004 |
| AUC | 0.5249 | 0.5099 | 0.5099 |
| Brier | 0.2501 | 0.2514 | 0.2509 |
| ECE (positive class) | 0.0162 | 0.0256 | 0.0237 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 2015 / 1783 / 2608 / 2524 | 1910 / 1743 / 3014 / 3146 | 2145 / 2017 / 2971 / 3155 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.3058 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0398 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5212 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0161 |
| Gaussian readout of the raw heads: calls up | 0.4380 | 0.3649 | 0.3058 |
| Gaussian readout of the raw heads: MCC | 0.0222 | 0.0072 | 0.0398 |
| Gaussian readout of the raw heads: AUC | 0.5189 | 0.5021 | 0.5212 |
| Gaussian readout of the raw heads: Brier | 0.2510 | 0.2562 | 0.2536 |
| Gaussian readout of the raw heads: ECE | 0.0312 | 0.0576 | 0.0498 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.21 | 156.48 | 181.58 |
| RMSE ($), raw heads | 128.80 | 158.15 | 183.10 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.60 | 114.17 |
| MAE ($), raw heads | 81.86 | 99.70 | 114.89 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0001 |
| skill vs zero, raw heads | -0.0092 | -0.0214 | -0.0169 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0001 |
| EV, raw heads | -0.0087 | -0.0166 | -0.0084 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0125 | -0.0152 | 0.0098 |
| corr, Spearman, raw heads | 0.0195 | -0.0058 | 0.0164 |
| mean predicted ($), served | 0.00 | 0.00 | -0.26 |
| mean predicted ($), raw heads | -0.64 | -5.25 | -8.65 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.4464 | 0.4151 | 0.3318 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0297 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.60 | 73.34 | 85.07 |
| CRPSS vs constant variance | 0.0297 | 0.0292 | 0.0289 |
| NLL | 6.1582 | 6.3548 | 6.5371 |
| PIT KS | 0.0231 | 0.0384 | 0.0411 |
| var / err^2 Spearman | 0.3969 | 0.3885 | 0.3896 |
| coverage of the 90% interval | 0.8970 | 0.8995 | 0.8970 |
| width of the 90% interval ($) | 358.84 | 439.25 | 508.71 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0145 | [-0.0226, 0.0492] | NOISE |
| h1 | 0.0145 | [-0.0262, 0.0577] | NOISE |
| h2 | 0.0190 | [-0.0181, 0.0599] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.030) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7211 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.6273 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.3946 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5517 | 0.7226 | 0.6810 | 0.4164 |
| expected if the two signs were independent | 0.4999 | 0.5103 | 0.5123 | 0.2850 |

- P(up) unanimity (all three horizons call the same side): 0.8125

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0383 vs 0.0716 (-0.0333): does not beat, significantly worse (boot z -2.54) | 0.0117 vs 0.0301 (-0.0183): does not beat, noise (boot z -1.19) | 0.0004 vs 0.0353 (-0.0349): does not beat, significantly worse (boot z -2.64) |
| logreg_lags | direction/auc | 0.5249 vs 0.5394 (-0.0145): does not beat, significantly worse (boot z -2.52) | 0.5099 vs 0.5258 (-0.0159): does not beat, significantly worse (boot z -2.14) | 0.5099 vs 0.5259 (-0.0160): does not beat, significantly worse (boot z -2.06) |
| logreg_lags | direction/brier | 0.2501 vs 0.2496 (-0.0005): does not beat, noise (DM z -1.85) | 0.2514 vs 0.2506 (-0.0008): does not beat, noise (DM z -1.96) | 0.2509 vs 0.2503 (-0.0006): does not beat, noise (DM z -1.58) |
| logreg_lags | direction/ece_pos | 0.0162 vs 0.0195 (+0.0032): beats, noise (boot z +0.37) | 0.0256 vs 0.0182 (-0.0074): does not beat, noise (boot z -1.01) | 0.0237 vs 0.0182 (-0.0054): does not beat, noise (boot z -0.60) |
| logreg_lags | direction/acc | 0.5177 vs 0.5352 (-0.0175): does not beat, significantly worse (DM z -2.79) | 0.5018 vs 0.5161 (-0.0143): does not beat, noise (DM z -1.59) | 0.4973 vs 0.5183 (-0.0210): does not beat, significantly worse (DM z -2.60) |
| logreg_lags | direction/bal_acc | 0.5189 vs 0.5357 (-0.0168): does not beat, significantly worse (boot z -2.57) | 0.5057 vs 0.5150 (-0.0093): does not beat, noise (boot z -1.23) | 0.5002 vs 0.5176 (-0.0175): does not beat, significantly worse (boot z -2.68) |
| class_prior | direction/mcc | 0.0383 vs 0.0000 (+0.0383): beats, noise (boot z +1.60) | 0.0117 vs 0.0000 (+0.0117): beats, noise (boot z +0.42) | 0.0004 vs 0.0000 (+0.0004): beats, noise (boot z +0.01) |
| class_prior | direction/auc | 0.5249 vs 0.5000 (+0.0249): beats, noise (boot z +1.57) | 0.5099 vs 0.5000 (+0.0099): beats, noise (boot z +0.52) | 0.5099 vs 0.5000 (+0.0099): beats, noise (boot z +0.50) |
| class_prior | direction/brier | 0.2501 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.08) | 0.2514 vs 0.2500 (-0.0014): does not beat, noise (DM z -1.25) | 0.2509 vs 0.2500 (-0.0009): does not beat, noise (DM z -0.86) |
| class_prior | direction/ece_pos | 0.0162 vs 0.0100 (-0.0062): does not beat, noise (boot z -1.19) | 0.0256 vs 0.0146 (-0.0110): does not beat, noise (boot z -1.41) | 0.0237 vs 0.0152 (-0.0085): does not beat, noise (boot z -0.96) |
| class_prior | direction/acc | 0.5177 vs 0.4917 (+0.0260): beats, noise (DM z +1.64) | 0.5018 vs 0.5152 (-0.0135): does not beat, noise (DM z -0.57) | 0.4973 vs 0.4848 (+0.0124): beats, noise (DM z +0.64) |
| class_prior | direction/bal_acc | 0.5189 vs 0.5000 (+0.0189): beats, noise (boot z +1.60) | 0.5057 vs 0.5000 (+0.0057): beats, noise (boot z +0.42) | 0.5002 vs 0.5000 (+0.0002): beats, noise (boot z +0.01) |
| zero_delta | delta/rmse | 128.21 vs 128.21 (+0.00, +0.00%): does not beat | 156.48 vs 156.48 (+0.00, +0.00%): does not beat | 181.58 vs 181.57 (-0.01, -0.01%): does not beat, noise (DM z -0.55) |
| zero_delta | delta/mae | 81.64 vs 81.64 (+0.00, +0.00%): does not beat | 98.60 vs 98.60 (+0.00, +0.00%): does not beat | 114.17 vs 114.19 (+0.02, +0.01%): beats, noise (DM z +0.98) |
| mean_delta | delta/rmse | 128.21 vs 128.19 (-0.02, -0.02%): does not beat, noise (DM z -1.83) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.84) | 181.58 vs 181.51 (-0.08, -0.04%): does not beat, noise (DM z -1.45) |
| mean_delta | delta/mae | 81.64 vs 81.63 (-0.01, -0.01%): does not beat, noise (DM z -0.49) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 114.17 vs 114.18 (+0.01, +0.01%): beats, noise (DM z +0.25) |
| const_var | variance/crps | 60.60 vs 62.45 (+1.85, +2.97%): beats (DM z +12.90) | 73.34 vs 75.54 (+2.20, +2.92%): beats (DM z +9.84) | 85.07 vs 87.60 (+2.54, +2.89%): beats (DM z +8.11) |
| const_var | variance/nll | 6.1582 vs 6.4307 (+0.2725): beats (DM z +5.49) | 6.3548 vs 6.6279 (+0.2731): beats (DM z +4.64) | 6.5371 vs 6.7843 (+0.2472): beats (DM z +4.01) |
| const_var | variance/pit_ks | 0.0231 vs 0.0348 (+0.0118): beats (boot z +3.06) | 0.0384 vs 0.0428 (+0.0044): beats, noise (boot z +0.79) | 0.0411 vs 0.0450 (+0.0039): beats, noise (boot z +0.73) |
| const_var | variance/corr_var_err2_spearman | 0.3969 vs 0.0000 (+0.3969): beats (boot z +14.47) | 0.3885 vs 0.0000 (+0.3885): beats (boot z +13.21) | 0.3896 vs 0.0000 (+0.3896): beats (boot z +12.58) |

## Backtest (costs included)

- n_trades: 587
- total_return: -0.0446
- sharpe_net: -5.6455
- sharpe_gross: -5.6455
- sortino: -7.6678
- max_drawdown: 0.0721
- hit_rate: 0.5468
- hit_rate_gross: 0.5468
- profit_factor: 0.8961
- avg_hold_bars: 10.5094
- exposure: 0.4155
- turnover: 1148.6089
- fees_paid: 0.0000
- traded_notional: 11486267.0312
- breakeven_cost_bps: -0.7773
- gross_edge_per_trade_bps: -0.7592
- costs_paid: 0.0000
- gross_pnl: -446.4173
- net_pnl: -446.4173

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 161.9676, indicator 527.8713 (clip 20).
Clipped steps over the run: main 9.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8648 / 3.7528 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1212 / 8.6319 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.1932 / 5.2627 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 34.9090 / 115.6797 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.4080 / 24.2428 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 161.9676 / 527.8713 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 56.1600 / 163.0246 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 20.2277 / 26.3281 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.915 (corr skip/tower=0.620), h1=0.808 (corr skip/tower=0.615), h2=0.920 (corr skip/tower=0.504).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.188, long_above 0.5208, short_below 0.4653, median 0.4964. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -4.46% | -5.65 | +7.21% | 587 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.96% .. +7.28%) | -0.43% | -0.65 | | |

The random null enters at the strategy's rate (0.0676 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 15% of its seeds on net return, 19% on net Sharpe and 15% on gross return.
