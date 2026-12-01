# Evaluation report - dev split - run `20261201T200103Z-006d0d20-fd922f5f-control__f-6__s2-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8416 | 9439 | 10135 |
| n_eff of the scored moves (n scored // bars ahead) | 841 | 629 | 506 |
| true up-rate | 0.4958 | 0.4925 | 0.4926 |
| calls up (predicted up-rate) | 0.8063 | 0.5742 | 0.5509 |
| accuracy | 0.5075 | 0.5204 | 0.5138 |
| balanced accuracy | 0.5100 | 0.5215 | 0.5145 |
| precision (up) | 0.5021 | 0.5113 | 0.5058 |
| recall / sensitivity (up) | 0.8164 | 0.5960 | 0.5656 |
| specificity (down) | 0.2036 | 0.4470 | 0.4634 |
| F1 (up) | 0.6218 | 0.5504 | 0.5340 |
| MCC | 0.0254 | 0.0435 | 0.0292 |
| AUC | 0.5062 | 0.5239 | 0.5130 |
| Brier | 0.2503 | 0.2498 | 0.2498 |
| ECE (positive class) | 0.0158 | 0.0147 | 0.0079 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0042 | 0.0075 | 0.0074 |
| TP / FP / TN / FN | 3407 / 3379 / 864 / 766 | 2771 / 2649 / 2141 / 1878 | 2824 / 2759 / 2383 / 2169 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.5494 | 0.5463 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0229 | 0.0568 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5040 | 0.5348 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2500 | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0098 | 0.0274 |
| Gaussian readout of the raw heads: calls up | 0.3756 | 0.5494 | 0.5463 |
| Gaussian readout of the raw heads: MCC | 0.0391 | 0.0229 | 0.0568 |
| Gaussian readout of the raw heads: AUC | 0.5178 | 0.5040 | 0.5348 |
| Gaussian readout of the raw heads: Brier | 0.2513 | 0.2523 | 0.2507 |
| Gaussian readout of the raw heads: ECE | 0.0168 | 0.0264 | 0.0241 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 102.23 | 124.13 | 141.52 |
| RMSE ($), raw heads | 102.47 | 124.97 | 142.62 |
| RMSE ($), zero prediction | 102.23 | 124.13 | 141.53 |
| MAE ($), served | 67.02 | 82.29 | 95.11 |
| MAE ($), raw heads | 67.37 | 83.08 | 95.96 |
| MAE ($), zero prediction | 67.02 | 82.29 | 95.11 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0000 | 0.0000 |
| skill vs zero, raw heads | -0.0048 | -0.0136 | -0.0155 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0000 | 0.0000 |
| EV, raw heads | -0.0052 | -0.0135 | -0.0146 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0110 | -0.0059 | 0.0225 |
| corr, Spearman, raw heads | 0.0175 | 0.0048 | 0.0443 |
| mean predicted ($), served | 0.00 | 0.01 | 0.01 |
| mean predicted ($), raw heads | -2.32 | 0.31 | 1.83 |
| mean realised ($) | -2.19 | -3.30 | -4.34 |
| share predicted up, raw heads | 0.3642 | 0.5595 | 0.5419 |
| share realised up | 0.4918 | 0.4926 | 0.4983 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0224 | 0.0034 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 50.02 | 61.88 | 71.15 |
| CRPSS vs constant variance | 0.1026 | 0.0910 | 0.0900 |
| NLL | 5.9340 | 6.1428 | 6.2893 |
| PIT KS | 0.0519 | 0.0757 | 0.0687 |
| var / err^2 Spearman | 0.2542 | 0.2567 | 0.2368 |
| coverage of the 90% interval | 0.8972 | 0.8921 | 0.8892 |
| width of the 90% interval ($) | 302.50 | 367.70 | 418.72 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0184 | [-0.0577, 0.0165] | NOISE |
| h1 | 0.0038 | [-0.0291, 0.0385] | NOISE |
| h2 | -0.0065 | [-0.0433, 0.0297] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.022 / h2 0.003) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6416 | n/a (beta = 0: served delta is 0) | 0.6010 |
| abs(d h1) <= abs(d h2) | 0.7078 | 0.0871 | 0.5814 |
| full chain h0 <= h1 <= h2 | 0.4268 | n/a (beta = 0: served delta is 0) | 0.3140 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4417 | 0.5806 | 0.6227 | 0.1761 |
| expected if the two signs were independent | 0.4110 | 0.5061 | 0.5051 | 0.1048 |

- P(up) unanimity (all three horizons call the same side): 0.3224

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0254 vs 0.0487 (-0.0233): does not beat, noise (boot z -0.75) | 0.0435 vs 0.0355 (+0.0080): beats, noise (boot z +0.35) | 0.0292 vs 0.0510 (-0.0219): does not beat, noise (boot z -0.65) |
| logreg_lags | direction/auc | 0.5062 vs 0.5319 (-0.0257): does not beat, noise (boot z -1.57) | 0.5239 vs 0.5258 (-0.0019): does not beat, noise (boot z -0.17) | 0.5130 vs 0.5346 (-0.0216): does not beat, noise (boot z -1.16) |
| logreg_lags | direction/brier | 0.2503 vs 0.2491 (-0.0012): does not beat, noise (DM z -1.52) | 0.2498 vs 0.2495 (-0.0004): does not beat, noise (DM z -0.49) | 0.2498 vs 0.2492 (-0.0006): does not beat, noise (DM z -0.69) |
| logreg_lags | direction/ece_pos | 0.0158 vs 0.0054 (-0.0104): does not beat, noise (boot z -1.10) | 0.0147 vs 0.0077 (-0.0070): does not beat, noise (boot z -0.69) | 0.0079 vs 0.0084 (+0.0005): beats, noise (boot z +0.07) |
| logreg_lags | direction/acc | 0.5075 vs 0.5245 (-0.0170): does not beat, noise (DM z -1.02) | 0.5204 vs 0.5186 (+0.0018): beats, noise (DM z +0.15) | 0.5138 vs 0.5262 (-0.0124): does not beat, noise (DM z -0.71) |
| logreg_lags | direction/bal_acc | 0.5100 vs 0.5243 (-0.0143): does not beat, noise (boot z -1.01) | 0.5215 vs 0.5176 (+0.0039): beats, noise (boot z +0.35) | 0.5145 vs 0.5254 (-0.0108): does not beat, noise (boot z -0.65) |
| class_prior | direction/mcc | 0.0254 vs 0.0000 (+0.0254): beats, noise (boot z +1.04) | 0.0435 vs 0.0000 (+0.0435): beats, noise (boot z +1.89) | 0.0292 vs 0.0000 (+0.0292): beats, noise (boot z +1.21) |
| class_prior | direction/auc | 0.5062 vs 0.5000 (+0.0062): beats, noise (boot z +0.41) | 0.5239 vs 0.5000 (+0.0239): beats, noise (boot z +1.62) | 0.5130 vs 0.5000 (+0.0130): beats, noise (boot z +0.83) |
| class_prior | direction/brier | 0.2503 vs 0.2500 (-0.0003): does not beat, noise (DM z -0.55) | 0.2498 vs 0.2500 (+0.0001): beats, noise (DM z +0.59) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.65) |
| class_prior | direction/ece_pos | 0.0158 vs 0.0014 (-0.0145): does not beat, noise (boot z -1.42) | 0.0147 vs 0.0054 (-0.0093): does not beat, noise (boot z -1.16) | 0.0079 vs 0.0085 (+0.0006): beats, noise (boot z +0.10) |
| class_prior | direction/acc | 0.5075 vs 0.5042 (+0.0033): beats, noise (DM z +0.14) | 0.5204 vs 0.5075 (+0.0129): beats, noise (DM z +0.59) | 0.5138 vs 0.4926 (+0.0211): beats, noise (DM z +1.10) |
| class_prior | direction/bal_acc | 0.5100 vs 0.5000 (+0.0100): beats, noise (boot z +1.04) | 0.5215 vs 0.5000 (+0.0215): beats, noise (boot z +1.89) | 0.5145 vs 0.5000 (+0.0145): beats, noise (boot z +1.21) |
| zero_delta | delta/rmse | 102.23 vs 102.23 (+0.00, +0.00%): does not beat | 124.13 vs 124.13 (-0.00, -0.00%): does not beat, noise (DM z -0.24) | 141.52 vs 141.53 (+0.00, +0.00%): beats, noise (DM z +0.59) |
| zero_delta | delta/mae | 67.02 vs 67.02 (+0.00, +0.00%): does not beat | 82.29 vs 82.29 (-0.00, -0.00%): does not beat, noise (DM z -0.60) | 95.11 vs 95.11 (+0.00, +0.00%): beats, noise (DM z +1.06) |
| mean_delta | delta/rmse | 102.23 vs 102.24 (+0.01, +0.01%): beats, noise (DM z +1.00) | 124.13 vs 124.15 (+0.01, +0.01%): beats, noise (DM z +0.72) | 141.52 vs 141.55 (+0.03, +0.02%): beats, noise (DM z +1.07) |
| mean_delta | delta/mae | 67.02 vs 67.03 (+0.01, +0.01%): beats, noise (DM z +0.99) | 82.29 vs 82.30 (+0.01, +0.01%): beats, noise (DM z +0.43) | 95.11 vs 95.12 (+0.01, +0.01%): beats, noise (DM z +0.36) |
| const_var | variance/crps | 50.02 vs 55.74 (+5.72, +10.26%): beats (DM z +22.10) | 61.88 vs 68.08 (+6.20, +9.10%): beats (DM z +19.00) | 71.15 vs 78.19 (+7.04, +9.00%): beats (DM z +15.16) |
| const_var | variance/nll | 5.9340 vs 6.1318 (+0.1978): beats (DM z +6.69) | 6.1428 vs 6.3275 (+0.1847): beats (DM z +7.61) | 6.2893 vs 6.4611 (+0.1717): beats (DM z +5.66) |
| const_var | variance/pit_ks | 0.0519 vs 0.1567 (+0.1048): beats (boot z +21.47) | 0.0757 vs 0.1561 (+0.0803): beats (boot z +19.67) | 0.0687 vs 0.1556 (+0.0869): beats (boot z +16.28) |
| const_var | variance/corr_var_err2_spearman | 0.2542 vs 0.0000 (+0.2542): beats (boot z +9.91) | 0.2567 vs 0.0000 (+0.2567): beats (boot z +8.97) | 0.2368 vs 0.0000 (+0.2368): beats (boot z +7.71) |

## Backtest (costs included)

- n_trades: 449
- total_return: 0.0572
- sharpe_net: 9.5585
- sharpe_gross: 9.5585
- sortino: 13.9486
- max_drawdown: 0.0296
- hit_rate: 0.5323
- hit_rate_gross: 0.5323
- profit_factor: 1.2363
- avg_hold_bars: 9.4276
- exposure: 0.2851
- turnover: 918.1368
- fees_paid: 0.0000
- traded_notional: 9181135.4162
- breakeven_cost_bps: 1.2462
- gross_edge_per_trade_bps: 1.2532
- costs_paid: 0.0000
- gross_pnl: 572.0587
- net_pnl: 572.0587

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 1308.5095, indicator 810.3266 (clip 20).
Clipped steps over the run: main 45.0000, indicator 39.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 44.4226 / 21.0819 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3586.0000 / 3847.0000 / 4033.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 11.2588 / 6.6862 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3576.0000 / 3840.0000 / 4020.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.6786 / 16.5859 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3548.0000 / 3823.0000 / 4004.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.8997 / 6.8597 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4281.0000 / 4609.0000 / 4859.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 61.5652 / 109.6640 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3606.0000 / 3842.0000 / 4032.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.5431 / 15.3592 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3581.0000 / 3850.0000 / 4042.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 19.4925 / 17.7070 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3685.0000 / 3969.0000 / 4166.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 41.3083 / 123.5956 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3560.0000 / 3833.0000 / 3980.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 41.2927 / 164.5599 | 7.0000 / 10.0000 | 16.3% / 23.3% | 0.0000 | 3642.0000 / 3825.0000 / 4027.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 358.9290 / 726.5513 | 14.0000 / 11.0000 | 32.6% / 25.6% | 0.0000 | 3568.0000 / 3837.0000 / 4057.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 1308.5095 / 810.3266 | 20.0000 / 9.0000 | 46.5% / 20.9% | 0.0000 | 3576.0000 / 3864.0000 / 4012.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.596 (corr skip/tower=-0.742), h1=1.157 (corr skip/tower=-0.790), h2=0.852 (corr skip/tower=-0.424).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-21T14:26:00 .. 2026-05-31T21:56:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4065, long_above 0.5162, short_below 0.4931, median 0.5053. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.72% | +9.56 | +2.96% | 449 |
| buy and hold | -3.96% | -4.43 | +7.03% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.05% .. +4.48%) | +0.04% | +0.06 | | |

The random null enters at the strategy's rate (0.0423 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 99% of its seeds on net return, 94% on net Sharpe and 99% on gross return.
