# Evaluation report - dev split - run `20261201T225958Z-006d0d20-eca50427-hyg_noLET__f-6__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.2568 | 0.2288 | 0.1895 |
| accuracy | 0.5251 | 0.5236 | 0.5208 |
| balanced accuracy | 0.5215 | 0.5218 | 0.5170 |
| precision (up) | 0.5343 | 0.5442 | 0.5387 |
| recall / sensitivity (up) | 0.2786 | 0.2508 | 0.2067 |
| specificity (down) | 0.7644 | 0.7928 | 0.8273 |
| F1 (up) | 0.3662 | 0.3433 | 0.2987 |
| MCC | 0.0492 | 0.0519 | 0.0434 |
| AUC | 0.5175 | 0.5179 | 0.5150 |
| Brier | 0.2495 | 0.2497 | 0.2498 |
| ECE (positive class) | 0.0131 | 0.0129 | 0.0123 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1214 / 1058 / 3433 / 3144 | 1230 / 1030 / 3942 / 3675 | 1078 / 923 / 4422 / 4138 |
| Gaussian readout: calls up | 0.6059 | 0.6231 | 0.5197 |
| Gaussian readout: MCC | 0.0108 | -0.0163 | 0.0489 |
| Gaussian readout: AUC | 0.5113 | 0.4953 | 0.5373 |
| Gaussian readout: Brier | 0.2501 | 0.2503 | 0.2495 |
| Gaussian readout: ECE | 0.0129 | 0.0209 | 0.0126 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.70 | 125.66 | 142.45 |
| RMSE ($), raw heads | 105.28 | 126.63 | 144.34 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.83 | 88.54 | 101.62 |
| MAE ($), raw heads | 73.22 | 89.15 | 102.70 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0016 | -0.0026 | -0.0007 |
| skill vs zero, raw heads | -0.0128 | -0.0181 | -0.0275 |
| EV, served | -0.0011 | -0.0017 | -0.0001 |
| EV, raw heads | -0.0107 | -0.0144 | -0.0249 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0072 | -0.0033 | 0.0205 |
| corr, Spearman, raw heads | 0.0168 | 0.0028 | 0.0550 |
| mean predicted ($), served | 1.04 | 1.58 | 0.95 |
| mean predicted ($), raw heads | 2.85 | 4.82 | 3.85 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.6200 | 0.6251 | 0.5041 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.3640 | 0.3286 | 0.2459 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 54.58 | 66.08 | 76.86 |
| CRPSS vs constant variance | 0.0982 | 0.0983 | 0.0815 |
| NLL | 6.0144 | 6.2006 | 6.3767 |
| PIT KS | 0.0872 | 0.0903 | 0.1086 |
| var / err^2 Spearman | 0.2830 | 0.2793 | 0.2729 |
| coverage of the 90% interval | 0.8976 | 0.8996 | 0.9055 |
| width of the 90% interval ($) | 325.42 | 400.23 | 462.46 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0025 | [-0.0543, 0.0442] | NOISE |
| h1 | -0.0053 | [-0.0612, 0.0460] | NOISE |
| h2 | -0.0108 | [-0.0631, 0.0495] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.364 / h1 0.329 / h2 0.246) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7123 | 0.6614 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.7135 | 0.6088 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.4729 | 0.3538 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4437 | 0.4784 | 0.6150 | 0.3235 |
| expected if the two signs were independent | 0.4310 | 0.4250 | 0.4972 | 0.2639 |

- P(up) unanimity (all three horizons call the same side): 0.9305

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0492 vs 0.0439 (+0.0053): beats, noise (boot z +0.64) | 0.0519 vs 0.0607 (-0.0088): does not beat, noise (boot z -1.58) | 0.0434 vs 0.0425 (+0.0008): beats, noise (boot z +0.19) |
| logreg_lags | direction/auc | 0.5175 vs 0.5174 (+0.0001): beats, noise (boot z +0.04) | 0.5179 vs 0.5211 (-0.0031): does not beat, noise (boot z -1.04) | 0.5150 vs 0.5162 (-0.0011): does not beat, noise (boot z -0.29) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.35) | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +0.52) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.73) |
| logreg_lags | direction/ece_pos | 0.0131 vs 0.0087 (-0.0043): does not beat, noise (boot z -0.36) | 0.0129 vs 0.0184 (+0.0055): beats, noise (boot z +0.48) | 0.0123 vs 0.0215 (+0.0092): beats, noise (boot z +0.58) |
| logreg_lags | direction/acc | 0.5251 vs 0.5223 (+0.0028): beats, noise (DM z +0.82) | 0.5236 vs 0.5269 (-0.0032): does not beat, noise (DM z -1.46) | 0.5208 vs 0.5205 (+0.0003): beats, noise (DM z +0.15) |
| logreg_lags | direction/bal_acc | 0.5215 vs 0.5180 (+0.0035): beats, noise (boot z +0.98) | 0.5218 vs 0.5250 (-0.0031): does not beat, noise (boot z -1.40) | 0.5170 vs 0.5167 (+0.0003): beats, noise (boot z +0.15) |
| class_prior | direction/mcc | 0.0492 vs 0.0000 (+0.0492): beats (boot z +2.02) | 0.0519 vs 0.0000 (+0.0519): beats, noise (boot z +1.87) | 0.0434 vs 0.0000 (+0.0434): beats, noise (boot z +1.45) |
| class_prior | direction/auc | 0.5175 vs 0.5000 (+0.0175): beats, noise (boot z +1.16) | 0.5179 vs 0.5000 (+0.0179): beats, noise (boot z +1.03) | 0.5150 vs 0.5000 (+0.0150): beats, noise (boot z +0.78) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +1.22) | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.90) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.68) |
| class_prior | direction/ece_pos | 0.0131 vs 0.0035 (-0.0096): does not beat, noise (boot z -1.26) | 0.0129 vs 0.0002 (-0.0127): does not beat, noise (boot z -1.55) | 0.0123 vs 0.0021 (-0.0102): does not beat, noise (boot z -1.28) |
| class_prior | direction/acc | 0.5251 vs 0.5075 (+0.0176): beats, noise (DM z +1.38) | 0.5236 vs 0.5034 (+0.0202): beats, noise (DM z +1.50) | 0.5208 vs 0.5061 (+0.0147): beats, noise (DM z +1.11) |
| class_prior | direction/bal_acc | 0.5215 vs 0.5000 (+0.0215): beats (boot z +2.05) | 0.5218 vs 0.5000 (+0.0218): beats, noise (boot z +1.91) | 0.5170 vs 0.5000 (+0.0170): beats, noise (boot z +1.48) |
| zero_delta | delta/rmse | 104.70 vs 104.62 (-0.09, -0.08%): does not beat, noise (DM z -0.61) | 125.66 vs 125.50 (-0.16, -0.13%): does not beat, noise (DM z -0.88) | 142.45 vs 142.40 (-0.05, -0.03%): does not beat, noise (DM z -0.18) |
| zero_delta | delta/mae | 72.83 vs 72.82 (-0.01, -0.01%): does not beat, noise (DM z -0.12) | 88.54 vs 88.53 (-0.02, -0.02%): does not beat, noise (DM z -0.14) | 101.62 vs 101.73 (+0.11, +0.11%): beats, noise (DM z +0.76) |
| mean_delta | delta/rmse | 104.70 vs 104.64 (-0.06, -0.06%): does not beat, noise (DM z -0.46) | 125.66 vs 125.54 (-0.12, -0.10%): does not beat, noise (DM z -0.68) | 142.45 vs 142.47 (+0.02, +0.01%): beats, noise (DM z +0.08) |
| mean_delta | delta/mae | 72.83 vs 72.83 (-0.00, -0.00%): does not beat, noise (DM z -0.04) | 88.54 vs 88.54 (-0.00, -0.00%): does not beat, noise (DM z -0.01) | 101.62 vs 101.75 (+0.13, +0.12%): beats, noise (DM z +0.84) |
| const_var | variance/crps | 54.58 vs 60.52 (+5.94, +9.82%): beats (DM z +26.27) | 66.08 vs 73.28 (+7.20, +9.83%): beats (DM z +21.33) | 76.86 vs 83.67 (+6.82, +8.15%): beats (DM z +19.48) |
| const_var | variance/nll | 6.0144 vs 6.2182 (+0.2038): beats (DM z +17.63) | 6.2006 vs 6.4110 (+0.2104): beats (DM z +17.23) | 6.3767 vs 6.5428 (+0.1661): beats (DM z +17.53) |
| const_var | variance/pit_ks | 0.0872 vs 0.1580 (+0.0708): beats (boot z +22.45) | 0.0903 vs 0.1594 (+0.0691): beats (boot z +17.34) | 0.1086 vs 0.1590 (+0.0505): beats (boot z +19.05) |
| const_var | variance/corr_var_err2_spearman | 0.2830 vs 0.0000 (+0.2830): beats (boot z +11.22) | 0.2793 vs 0.0000 (+0.2793): beats (boot z +10.19) | 0.2729 vs 0.0000 (+0.2729): beats (boot z +8.97) |

## Backtest (costs included)

- n_trades: 286
- total_return: 0.0208
- sharpe_net: 3.4937
- sharpe_gross: 3.4937
- sortino: 4.9454
- max_drawdown: 0.0302
- hit_rate: 0.5420
- hit_rate_gross: 0.5420
- profit_factor: 1.1008
- avg_hold_bars: 13.9895
- exposure: 0.2695
- turnover: 580.8460
- fees_paid: 0.0000
- traded_notional: 5808540.9676
- breakeven_cost_bps: 0.7177
- gross_edge_per_trade_bps: 0.7436
- costs_paid: 0.0000
- gross_pnl: 208.4371
- net_pnl: 208.4371

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 65.0607, indicator 108.3152 (clip 20).
Clipped steps over the run: main 10.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 65.0607 / 70.3302 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.0845 / 3.9261 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.0397 / 62.7243 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.2822 / 13.2228 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.2602 / 11.2986 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.8485 / 71.6643 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 26.3662 / 30.8729 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 31.1643 / 108.3152 | 7.0000 / 3.0000 | 16.3% / 7.0% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.962 (corr skip/tower=0.644), h1=0.964 (corr skip/tower=0.531), h2=0.929 (corr skip/tower=0.598).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4947, long_above 0.5066, short_below 0.4804, median 0.4901. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.08% | +3.49 | +3.02% | 286 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.41% .. +4.34%) | -0.25% | -0.52 | | |

The random null enters at the strategy's rate (0.0264 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 83% of its seeds on net return, 78% on net Sharpe and 83% on gross return.
