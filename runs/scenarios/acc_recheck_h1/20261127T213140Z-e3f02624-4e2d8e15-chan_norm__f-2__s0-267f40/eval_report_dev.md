# Evaluation report - dev split - run `20261127T213140Z-e3f02624-4e2d8e15-chan_norm__f-2__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8946 | 9920 | 10549 |
| n_eff of the scored moves (n scored // bars ahead) | 894 | 661 | 527 |
| true up-rate | 0.4964 | 0.5032 | 0.5045 |
| calls up (predicted up-rate) | 0.5929 | 0.4331 | 0.5247 |
| accuracy | 0.4864 | 0.5327 | 0.5117 |
| balanced accuracy | 0.4870 | 0.5331 | 0.5115 |
| precision (up) | 0.4855 | 0.5414 | 0.5154 |
| recall / sensitivity (up) | 0.5798 | 0.4659 | 0.5361 |
| specificity (down) | 0.3942 | 0.6002 | 0.4869 |
| F1 (up) | 0.5285 | 0.5009 | 0.5256 |
| MCC | -0.0264 | 0.0668 | 0.0230 |
| AUC | 0.4916 | 0.5404 | 0.5205 |
| Brier | 0.2500 | 0.2493 | 0.2497 |
| ECE (positive class) | 0.0138 | 0.0201 | 0.0041 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0036 | 0.0032 | 0.0045 |
| TP / FP / TN / FN | 2575 / 2729 / 1776 / 1866 | 2326 / 1970 / 2958 / 2666 | 2853 / 2682 / 2545 / 2469 |
| Gaussian readout: calls up | 0.5421 | 0.4802 | 0.4575 |
| Gaussian readout: MCC | 0.0392 | 0.0047 | 0.0108 |
| Gaussian readout: AUC | 0.5141 | 0.5031 | 0.5003 |
| Gaussian readout: Brier | 0.2501 | 0.2512 | 0.2510 |
| Gaussian readout: ECE | 0.0088 | 0.0243 | 0.0195 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 121.08 | 147.54 | 170.41 |
| RMSE ($), raw heads | 121.67 | 148.84 | 173.67 |
| RMSE ($), zero prediction | 121.20 | 147.57 | 170.49 |
| MAE ($), served | 78.43 | 96.06 | 110.53 |
| MAE ($), raw heads | 79.23 | 97.81 | 114.32 |
| MAE ($), zero prediction | 78.43 | 95.85 | 110.32 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0019 | 0.0004 | 0.0010 |
| skill vs zero, raw heads | -0.0078 | -0.0173 | -0.0376 |
| EV, served | 0.0019 | 0.0004 | 0.0010 |
| EV, raw heads | -0.0072 | -0.0173 | -0.0376 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0444 | 0.0310 | 0.0370 |
| corr, Spearman, raw heads | 0.0258 | 0.0072 | 0.0036 |
| mean predicted ($), served | 0.76 | 0.00 | -0.17 |
| mean predicted ($), raw heads | 2.90 | 0.00 | -0.69 |
| mean realised ($) | -0.16 | -0.18 | -0.19 |
| share predicted up, raw heads | 0.5722 | 0.5039 | 0.4627 |
| share realised up | 0.4953 | 0.4997 | 0.4996 |
| shrink beta (served = beta x raw, fit on cal) | 0.2614 | 0.3251 | 0.2434 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 57.61 | 70.64 | 81.51 |
| CRPSS vs constant variance | 0.0386 | 0.0351 | 0.0317 |
| NLL | 6.0647 | 6.2664 | 6.4128 |
| PIT KS | 0.0300 | 0.0232 | 0.0237 |
| var / err^2 Spearman | 0.3506 | 0.3549 | 0.3332 |
| coverage of the 90% interval | 0.9130 | 0.9073 | 0.9096 |
| width of the 90% interval ($) | 365.59 | 443.51 | 514.20 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0155 | [-0.0197, 0.0454] | NOISE |
| h1 | 0.0236 | [-0.0073, 0.0527] | NOISE |
| h2 | 0.0314 | [-0.0010, 0.0612] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.261 / h1 0.325 / h2 0.243) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6665 | 0.7393 | 0.6003 |
| abs(d h1) <= abs(d h2) | 0.7045 | 0.5556 | 0.5806 |
| full chain h0 <= h1 <= h2 | 0.4342 | 0.3540 | 0.3178 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6802 | 0.6952 | 0.6960 | 0.3758 |
| expected if the two signs were independent | 0.5157 | 0.4997 | 0.4970 | 0.1896 |

- P(up) unanimity (all three horizons call the same side): 0.4811

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0264 vs 0.0456 (-0.0720): does not beat, significantly worse (boot z -2.26) | 0.0668 vs 0.0441 (+0.0227): beats, noise (boot z +0.76) | 0.0230 vs 0.0532 (-0.0302): does not beat, noise (boot z -0.82) |
| logreg_lags | direction/auc | 0.4916 vs 0.5289 (-0.0372): does not beat, noise (boot z -1.83) | 0.5404 vs 0.5338 (+0.0066): beats, noise (boot z +0.35) | 0.5205 vs 0.5344 (-0.0139): does not beat, noise (boot z -0.62) |
| logreg_lags | direction/brier | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -1.00) | 0.2493 vs 0.2493 (+0.0000): beats, noise (DM z +0.04) | 0.2497 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.28) |
| logreg_lags | direction/ece_pos | 0.0138 vs 0.0068 (-0.0070): does not beat, noise (boot z -0.78) | 0.0201 vs 0.0100 (-0.0102): does not beat, noise (boot z -0.93) | 0.0041 vs 0.0117 (+0.0076): beats, noise (boot z +0.88) |
| logreg_lags | direction/acc | 0.4864 vs 0.5225 (-0.0361): does not beat, significantly worse (DM z -2.19) | 0.5327 vs 0.5201 (+0.0126): beats, noise (DM z +0.86) | 0.5117 vs 0.5240 (-0.0123): does not beat, noise (DM z -0.69) |
| logreg_lags | direction/bal_acc | 0.4870 vs 0.5211 (-0.0341): does not beat, significantly worse (boot z -2.25) | 0.5331 vs 0.5210 (+0.0121): beats, noise (boot z +0.83) | 0.5115 vs 0.5254 (-0.0139): does not beat, noise (boot z -0.78) |
| class_prior | direction/mcc | -0.0264 vs 0.0000 (-0.0264): does not beat, noise (boot z -1.25) | 0.0668 vs 0.0000 (+0.0668): beats (boot z +2.92) | 0.0230 vs 0.0000 (+0.0230): beats, noise (boot z +0.97) |
| class_prior | direction/auc | 0.4916 vs 0.5000 (-0.0084): does not beat, noise (boot z -0.62) | 0.5404 vs 0.5000 (+0.0404): beats (boot z +2.87) | 0.5205 vs 0.5000 (+0.0205): beats, noise (boot z +1.39) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.08) | 0.2493 vs 0.2500 (+0.0008): beats, noise (DM z +1.59) | 0.2497 vs 0.2501 (+0.0003): beats, noise (DM z +0.80) |
| class_prior | direction/ece_pos | 0.0138 vs 0.0024 (-0.0114): does not beat, noise (boot z -1.26) | 0.0201 vs 0.0075 (-0.0126): does not beat, noise (boot z -1.10) | 0.0041 vs 0.0086 (+0.0045): beats, noise (boot z +0.67) |
| class_prior | direction/acc | 0.4864 vs 0.5036 (-0.0172): does not beat, noise (DM z -0.92) | 0.5327 vs 0.4968 (+0.0359): beats (DM z +2.09) | 0.5117 vs 0.4955 (+0.0162): beats, noise (DM z +0.76) |
| class_prior | direction/bal_acc | 0.4870 vs 0.5000 (-0.0130): does not beat, noise (boot z -1.25) | 0.5331 vs 0.5000 (+0.0331): beats (boot z +2.92) | 0.5115 vs 0.5000 (+0.0115): beats, noise (boot z +0.97) |
| zero_delta | delta/rmse | 121.08 vs 121.20 (+0.11, +0.09%): beats, noise (DM z +0.72) | 147.54 vs 147.57 (+0.03, +0.02%): beats, noise (DM z +0.12) | 170.41 vs 170.49 (+0.08, +0.05%): beats, noise (DM z +0.20) |
| zero_delta | delta/mae | 78.43 vs 78.43 (-0.00, -0.00%): does not beat, noise (DM z -0.01) | 96.06 vs 95.85 (-0.21, -0.22%): does not beat, noise (DM z -1.20) | 110.53 vs 110.32 (-0.22, -0.20%): does not beat, noise (DM z -0.97) |
| mean_delta | delta/rmse | 121.08 vs 121.20 (+0.11, +0.09%): beats, noise (DM z +0.75) | 147.54 vs 147.57 (+0.04, +0.02%): beats, noise (DM z +0.13) | 170.41 vs 170.50 (+0.09, +0.05%): beats, noise (DM z +0.21) |
| mean_delta | delta/mae | 78.43 vs 78.44 (+0.01, +0.01%): beats, noise (DM z +0.09) | 96.06 vs 95.85 (-0.20, -0.21%): does not beat, noise (DM z -1.16) | 110.53 vs 110.33 (-0.21, -0.19%): does not beat, noise (DM z -0.93) |
| const_var | variance/crps | 57.61 vs 59.92 (+2.31, +3.86%): beats (DM z +9.71) | 70.64 vs 73.20 (+2.57, +3.51%): beats (DM z +8.37) | 81.51 vs 84.18 (+2.67, +3.17%): beats (DM z +6.23) |
| const_var | variance/nll | 6.0647 vs 6.2286 (+0.1639): beats (DM z +4.93) | 6.2664 vs 6.4227 (+0.1563): beats (DM z +4.71) | 6.4128 vs 6.5670 (+0.1542): beats (DM z +3.67) |
| const_var | variance/pit_ks | 0.0300 vs 0.0694 (+0.0394): beats (boot z +6.72) | 0.0232 vs 0.0696 (+0.0464): beats (boot z +7.20) | 0.0237 vs 0.0689 (+0.0453): beats (boot z +6.27) |
| const_var | variance/corr_var_err2_spearman | 0.3506 vs 0.0000 (+0.3506): beats (boot z +14.11) | 0.3549 vs 0.0000 (+0.3549): beats (boot z +13.21) | 0.3332 vs 0.0000 (+0.3332): beats (boot z +12.13) |

## Backtest (costs included)

- n_trades: 501
- total_return: 0.0698
- sharpe_net: 9.4138
- sharpe_gross: 9.4138
- sortino: 14.3388
- max_drawdown: 0.0210
- hit_rate: 0.5309
- hit_rate_gross: 0.5309
- profit_factor: 1.2128
- avg_hold_bars: 10.0339
- exposure: 0.3385
- turnover: 1040.5757
- fees_paid: 0.0000
- traded_notional: 10405721.4893
- breakeven_cost_bps: 1.3420
- gross_edge_per_trade_bps: 1.3674
- costs_paid: 0.0000
- gross_pnl: 698.2465
- net_pnl: 698.2465

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 34.4627, indicator 239.0735 (clip 20).
Clipped steps over the run: main 1.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 34.4627 / 11.7775 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3403.0000 / 3652.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6350 / 7.1610 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3372.0000 / 3677.0000 / 3889.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.8199 / 2.7152 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3380.0000 / 3679.0000 / 3854.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.5620 / 41.9789 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3997.0000 / 4332.0000 / 4588.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.9694 / 9.2491 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3332.0000 / 3678.0000 / 3800.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.3150 / 19.9264 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3386.0000 / 3637.0000 / 3880.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 16.3332 / 23.9543 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3519.0000 / 3768.0000 / 4022.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 14.5652 / 47.2452 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3332.0000 / 3640.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 15.8405 / 239.0735 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3330.0000 / 3650.0000 / 3839.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 15.5761 / 25.5918 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3377.0000 / 3709.0000 / 3825.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.690 (corr skip/tower=-0.935), h1=0.280 (corr skip/tower=-0.010), h2=0.057 (corr skip/tower=-0.732).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-01T17:36:00 .. 2026-09-12T01:06:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5939, long_above 0.5216, short_below 0.4821, median 0.5008. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +6.98% | +9.41 | +2.10% | 501 |
| buy and hold | -0.45% | -0.27 | +6.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.83% .. +4.77%) | -0.61% | -1.01 | | |

The random null enters at the strategy's rate (0.0510 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 97% on net Sharpe and 98% on gross return.
