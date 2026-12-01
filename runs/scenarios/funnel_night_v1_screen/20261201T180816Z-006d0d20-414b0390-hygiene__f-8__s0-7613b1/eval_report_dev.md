# Evaluation report - dev split - run `20261201T180816Z-006d0d20-414b0390-hygiene__f-8__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.3926 | 0.3844 | 0.3702 |
| accuracy | 0.5116 | 0.5212 | 0.5154 |
| balanced accuracy | 0.5115 | 0.5222 | 0.5159 |
| precision (up) | 0.5141 | 0.5329 | 0.5237 |
| recall / sensitivity (up) | 0.4041 | 0.4064 | 0.3861 |
| specificity (down) | 0.6189 | 0.6380 | 0.6458 |
| F1 (up) | 0.4525 | 0.4611 | 0.4445 |
| MCC | 0.0236 | 0.0456 | 0.0330 |
| AUC | 0.5170 | 0.5318 | 0.5298 |
| Brier | 0.2497 | 0.2492 | 0.2491 |
| ECE (positive class) | 0.0089 | 0.0097 | 0.0089 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2229 / 2107 / 3422 / 3287 | 2394 / 2098 / 3697 / 3497 | 2378 / 2163 / 3943 / 3781 |
| Gaussian readout: calls up | 0.4357 | 0.3639 | 0.4806 |
| Gaussian readout: MCC | 0.0292 | 0.0543 | 0.0618 |
| Gaussian readout: AUC | 0.5172 | 0.5269 | 0.5341 |
| Gaussian readout: Brier | 0.2500 | 0.2497 | 0.2494 |
| Gaussian readout: ECE | 0.0049 | 0.0121 | 0.0181 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.43 | 188.91 | 216.70 |
| RMSE ($), raw heads | 158.51 | 193.18 | 222.03 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.79 | 132.33 | 152.90 |
| MAE ($), raw heads | 110.76 | 135.74 | 156.40 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0013 | -0.0005 | 0.0006 |
| skill vs zero, raw heads | -0.0413 | -0.0462 | -0.0492 |
| EV, served | -0.0012 | -0.0005 | 0.0007 |
| EV, raw heads | -0.0403 | -0.0461 | -0.0480 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0016 | 0.0106 | 0.0275 |
| corr, Spearman, raw heads | 0.0174 | 0.0338 | 0.0474 |
| mean predicted ($), served | 0.71 | -0.59 | 0.84 |
| mean predicted ($), raw heads | 4.27 | -3.76 | 5.97 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.4282 | 0.3549 | 0.4728 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.1667 | 0.1573 | 0.1403 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.23 | 98.02 | 112.26 |
| CRPSS vs constant variance | 0.0138 | 0.0104 | 0.0137 |
| NLL | 6.3910 | 6.5967 | 6.7352 |
| PIT KS | 0.0541 | 0.0508 | 0.0457 |
| var / err^2 Spearman | 0.3045 | 0.2664 | 0.2604 |
| coverage of the 90% interval | 0.9014 | 0.9040 | 0.9063 |
| width of the 90% interval ($) | 473.63 | 586.91 | 684.84 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0201 | [-0.0108, 0.0514] | NOISE |
| h1 | 0.0313 | [-0.0037, 0.0705] | NOISE |
| h2 | 0.0325 | [-0.0049, 0.0681] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.167 / h1 0.157 / h2 0.140) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8353 | 0.8124 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.6488 | 0.5528 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.5078 | 0.3983 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6702 | 0.7465 | 0.7465 | 0.5724 |
| expected if the two signs were independent | 0.5173 | 0.5361 | 0.5075 | 0.3727 |

- P(up) unanimity (all three horizons call the same side): 0.8642

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0236 vs 0.0272 (-0.0036): does not beat, noise (boot z -0.35) | 0.0456 vs 0.0519 (-0.0063): does not beat, noise (boot z -0.47) | 0.0330 vs 0.0380 (-0.0051): does not beat, noise (boot z -0.30) |
| logreg_lags | direction/auc | 0.5170 vs 0.5190 (-0.0020): does not beat, noise (boot z -0.81) | 0.5318 vs 0.5338 (-0.0020): does not beat, noise (boot z -0.63) | 0.5298 vs 0.5302 (-0.0005): does not beat, noise (boot z -0.11) |
| logreg_lags | direction/brier | 0.2497 vs 0.2503 (+0.0006): beats, noise (DM z +1.17) | 0.2492 vs 0.2496 (+0.0004): beats, noise (DM z +0.58) | 0.2491 vs 0.2501 (+0.0010): beats, noise (DM z +0.92) |
| logreg_lags | direction/ece_pos | 0.0089 vs 0.0205 (+0.0116): beats, noise (boot z +1.51) | 0.0097 vs 0.0132 (+0.0035): beats, noise (boot z +0.31) | 0.0089 vs 0.0240 (+0.0151): beats, noise (boot z +1.13) |
| logreg_lags | direction/acc | 0.5116 vs 0.5135 (-0.0019): does not beat, noise (DM z -0.32) | 0.5212 vs 0.5263 (-0.0050): does not beat, noise (DM z -0.56) | 0.5154 vs 0.5190 (-0.0037): does not beat, noise (DM z -0.31) |
| logreg_lags | direction/bal_acc | 0.5115 vs 0.5136 (-0.0021): does not beat, noise (boot z -0.41) | 0.5222 vs 0.5257 (-0.0036): does not beat, noise (boot z -0.54) | 0.5159 vs 0.5186 (-0.0026): does not beat, noise (boot z -0.33) |
| class_prior | direction/mcc | 0.0236 vs 0.0000 (+0.0236): beats, noise (boot z +1.23) | 0.0456 vs 0.0000 (+0.0456): beats, noise (boot z +1.89) | 0.0330 vs 0.0000 (+0.0330): beats, noise (boot z +1.30) |
| class_prior | direction/auc | 0.5170 vs 0.5000 (+0.0170): beats, noise (boot z +1.54) | 0.5318 vs 0.5000 (+0.0318): beats (boot z +2.20) | 0.5298 vs 0.5000 (+0.0298): beats, noise (boot z +1.87) |
| class_prior | direction/brier | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.62) | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +0.99) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.17) |
| class_prior | direction/ece_pos | 0.0089 vs 0.0015 (-0.0075): does not beat, noise (boot z -1.10) | 0.0097 vs 0.0014 (-0.0083): does not beat, noise (boot z -1.20) | 0.0089 vs 0.0022 (-0.0066): does not beat, noise (boot z -0.74) |
| class_prior | direction/acc | 0.5116 vs 0.4994 (+0.0122): beats, noise (DM z +0.69) | 0.5212 vs 0.5041 (+0.0171): beats, noise (DM z +0.80) | 0.5154 vs 0.5022 (+0.0132): beats, noise (DM z +0.55) |
| class_prior | direction/bal_acc | 0.5115 vs 0.5000 (+0.0115): beats, noise (boot z +1.24) | 0.5222 vs 0.5000 (+0.0222): beats, noise (boot z +1.89) | 0.5159 vs 0.5000 (+0.0159): beats, noise (boot z +1.30) |
| zero_delta | delta/rmse | 155.43 vs 155.33 (-0.10, -0.06%): does not beat, noise (DM z -0.70) | 188.91 vs 188.86 (-0.04, -0.02%): does not beat, noise (DM z -0.23) | 216.70 vs 216.76 (+0.07, +0.03%): beats, noise (DM z +0.26) |
| zero_delta | delta/mae | 108.79 vs 108.76 (-0.03, -0.02%): does not beat, noise (DM z -0.25) | 132.33 vs 132.39 (+0.06, +0.04%): beats, noise (DM z +0.38) | 152.90 vs 153.19 (+0.28, +0.19%): beats, noise (DM z +1.48) |
| mean_delta | delta/rmse | 155.43 vs 155.33 (-0.10, -0.06%): does not beat, noise (DM z -0.70) | 188.91 vs 188.86 (-0.04, -0.02%): does not beat, noise (DM z -0.23) | 216.70 vs 216.76 (+0.07, +0.03%): beats, noise (DM z +0.27) |
| mean_delta | delta/mae | 108.79 vs 108.76 (-0.03, -0.02%): does not beat, noise (DM z -0.25) | 132.33 vs 132.39 (+0.06, +0.04%): beats, noise (DM z +0.38) | 152.90 vs 153.19 (+0.28, +0.18%): beats, noise (DM z +1.48) |
| const_var | variance/crps | 80.23 vs 81.35 (+1.13, +1.38%): beats (DM z +4.11) | 98.02 vs 99.04 (+1.03, +1.04%): beats (DM z +3.05) | 112.26 vs 113.83 (+1.56, +1.37%): beats (DM z +4.16) |
| const_var | variance/nll | 6.3910 vs 6.4797 (+0.0888): beats (DM z +4.56) | 6.5967 vs 6.6737 (+0.0771): beats (DM z +3.74) | 6.7352 vs 6.8097 (+0.0745): beats (DM z +3.44) |
| const_var | variance/pit_ks | 0.0541 vs 0.0395 (-0.0146): does not beat, significantly worse (boot z -2.52) | 0.0508 vs 0.0423 (-0.0085): does not beat, significantly worse (boot z -2.14) | 0.0457 vs 0.0396 (-0.0061): does not beat, noise (boot z -1.06) |
| const_var | variance/corr_var_err2_spearman | 0.3045 vs 0.0000 (+0.3045): beats (boot z +11.40) | 0.2664 vs 0.0000 (+0.2664): beats (boot z +9.47) | 0.2604 vs 0.0000 (+0.2604): beats (boot z +8.76) |

## Backtest (costs included)

- n_trades: 398
- total_return: 0.0276
- sharpe_net: 2.9011
- sharpe_gross: 2.9011
- sortino: 4.0632
- max_drawdown: 0.0353
- hit_rate: 0.5729
- hit_rate_gross: 0.5729
- profit_factor: 1.0697
- avg_hold_bars: 12.5854
- exposure: 0.3373
- turnover: 802.6377
- fees_paid: 0.0000
- traded_notional: 8025716.7756
- breakeven_cost_bps: 0.6869
- gross_edge_per_trade_bps: 0.7208
- costs_paid: 0.0000
- gross_pnl: 275.6419
- net_pnl: 275.6419

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 56.3915, indicator 435.8751 (clip 20).
Clipped steps over the run: main 11.0000, indicator 18.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9061 / 9.2882 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3373 / 6.2314 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.3716 / 8.0839 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 14.0956 / 12.3188 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 20.5610 / 21.6891 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 55.3760 / 293.7877 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 36.7868 / 435.8751 | 4.0000 / 8.0000 | 9.3% / 18.6% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 56.3915 / 139.5959 | 4.0000 / 5.0000 | 9.3% / 11.6% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.980 (corr skip/tower=0.048), h1=0.893 (corr skip/tower=0.382), h2=0.893 (corr skip/tower=0.369).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.357, long_above 0.5297, short_below 0.4681, median 0.4942. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.76% | +2.90 | +3.53% | 398 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.05% .. +6.67%) | -0.33% | -0.34 | | |

The random null enters at the strategy's rate (0.0404 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 76% of its seeds on net return, 71% on net Sharpe and 76% on gross return.
