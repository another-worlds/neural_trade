# Evaluation report - dev split - run `20261209T023322Z-433c60eb-f7e1410f-probe__f-9__s0-025442`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12127 | 12601 | 12779 |
| n_eff of the scored moves (n scored // bars ahead) | 1212 | 840 | 638 |
| true up-rate | 0.4758 | 0.4699 | 0.4732 |
| calls up (predicted up-rate) | 0.3671 | 0.4695 | 0.4262 |
| accuracy | 0.5173 | 0.5114 | 0.5215 |
| balanced accuracy | 0.5109 | 0.5096 | 0.5176 |
| precision (up) | 0.4906 | 0.4801 | 0.4938 |
| recall / sensitivity (up) | 0.3785 | 0.4796 | 0.4447 |
| specificity (down) | 0.6432 | 0.5395 | 0.5905 |
| F1 (up) | 0.4273 | 0.4799 | 0.4679 |
| MCC | 0.0225 | 0.0192 | 0.0355 |
| AUC | 0.5117 | 0.5173 | 0.5251 |
| AUC unmasked (every bar that moved, no deadband) | 0.5124 | 0.5164 | 0.5215 |
| Brier | 0.2499 | 0.2500 | 0.2494 |
| ECE (positive class) | 0.0206 | 0.0312 | 0.0274 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0242 | 0.0301 | 0.0268 |
| TP / FP / TN / FN | 2184 / 2268 / 4089 / 3586 | 2840 / 3076 / 3604 / 3081 | 2689 / 2757 / 3975 / 3358 |
| Gaussian readout: calls up | 0.6039 | 0.4393 | 0.5270 |
| Gaussian readout: MCC | -0.0165 | -0.0132 | -0.0035 |
| Gaussian readout: AUC | 0.4865 | 0.4911 | 0.4944 |
| Gaussian readout: Brier | 0.2502 | 0.2508 | 0.2503 |
| Gaussian readout: ECE | 0.0253 | 0.0252 | 0.0255 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 285.76 | 349.07 | 399.06 |
| RMSE ($), raw heads | 289.95 | 356.10 | 410.90 |
| RMSE ($), zero prediction | 285.65 | 348.29 | 398.81 |
| MAE ($), served | 195.01 | 239.15 | 271.76 |
| MAE ($), raw heads | 198.58 | 244.25 | 280.81 |
| MAE ($), zero prediction | 194.91 | 238.44 | 271.41 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0008 | -0.0045 | -0.0013 |
| skill vs zero, raw heads | -0.0304 | -0.0454 | -0.0615 |
| EV, served | -0.0006 | -0.0060 | -0.0023 |
| EV, raw heads | -0.0281 | -0.0491 | -0.0663 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0233 | -0.0236 | -0.0081 |
| corr, Spearman, raw heads | -0.0371 | -0.0314 | -0.0197 |
| mean predicted ($), served | 0.42 | -4.58 | -3.00 |
| mean predicted ($), raw heads | 5.57 | -15.96 | -18.33 |
| mean realised ($) | -14.25 | -21.38 | -28.51 |
| share predicted up, raw heads | 0.6167 | 0.4390 | 0.5344 |
| share realised up | 0.4786 | 0.4760 | 0.4775 |
| shrink beta (served = beta x raw, fit on cal) | 0.0746 | 0.2867 | 0.1635 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 142.81 | 174.23 | 198.68 |
| CRPSS vs constant variance | 0.0369 | 0.0389 | 0.0400 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0450 | 0.0425 | 0.0389 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0386 | 0.0364 | 0.0336 |
| NLL | 6.9444 | 7.1238 | 7.2581 |
| PIT KS | 0.0284 | 0.0284 | 0.0412 |
| var / err^2 Spearman | 0.4255 | 0.4436 | 0.4312 |
| coverage of the 90% interval | 0.8924 | 0.8921 | 0.8862 |
| width of the 90% interval ($) | 846.35 | 1032.21 | 1180.19 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0119 | [-0.0102, 0.0315] | NOISE |
| h1 | 0.0242 | [-0.0022, 0.0586] | NOISE |
| h2 | 0.0170 | [-0.0137, 0.0507] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.075 / h1 0.287 / h2 0.163) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6529 | 0.9248 | 0.5971 |
| abs(d h1) <= abs(d h2) | 0.7441 | 0.3605 | 0.5618 |
| full chain h0 <= h1 <= h2 | 0.4495 | 0.2924 | 0.3019 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4839 | 0.6293 | 0.5810 | 0.3206 |
| expected if the two signs were independent | 0.4642 | 0.5060 | 0.4941 | 0.2602 |

- P(up) unanimity (all three horizons call the same side): 0.7210

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0225 vs 0.0109 (+0.0116): beats, noise (boot z +1.40) | 0.0192 vs 0.0253 (-0.0061): does not beat, noise (boot z -0.34) | 0.0355 vs 0.0397 (-0.0043): does not beat, noise (boot z -0.25) |
| logreg_lags | direction/auc | 0.5117 vs 0.5098 (+0.0019): beats, noise (boot z +0.36) | 0.5173 vs 0.5194 (-0.0021): does not beat, noise (boot z -0.20) | 0.5251 vs 0.5262 (-0.0011): does not beat, noise (boot z -0.09) |
| logreg_lags | direction/brier | 0.2499 vs 0.2507 (+0.0007): beats (DM z +2.09) | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +1.01) | 0.2494 vs 0.2504 (+0.0010): beats, noise (DM z +1.30) |
| logreg_lags | direction/ece_pos | 0.0206 vs 0.0273 (+0.0067): beats (boot z +2.57) | 0.0312 vs 0.0390 (+0.0078): beats (boot z +2.71) | 0.0274 vs 0.0401 (+0.0126): beats (boot z +3.88) |
| logreg_lags | direction/acc | 0.5173 vs 0.5080 (+0.0092): beats (DM z +2.06) | 0.5114 vs 0.5115 (-0.0001): does not beat, noise (DM z -0.01) | 0.5215 vs 0.5173 (+0.0042): beats, noise (DM z +0.48) |
| logreg_lags | direction/bal_acc | 0.5109 vs 0.5054 (+0.0054): beats, noise (boot z +1.32) | 0.5096 vs 0.5126 (-0.0031): does not beat, noise (boot z -0.35) | 0.5176 vs 0.5198 (-0.0022): does not beat, noise (boot z -0.26) |
| contrarian | direction/mcc | 0.0225 vs 0.0133 (+0.0093): beats, noise (boot z +0.42) | 0.0192 vs 0.0696 (-0.0505): does not beat, significantly worse (boot z -1.98) | 0.0355 vs 0.0597 (-0.0242): does not beat, noise (boot z -0.87) |
| contrarian | direction/auc | 0.5117 vs 0.5257 (-0.0140): does not beat, noise (boot z -1.02) | 0.5173 vs 0.5475 (-0.0302): does not beat, noise (boot z -1.85) | 0.5251 vs 0.5367 (-0.0116): does not beat, noise (boot z -0.65) |
| contrarian | direction/brier | 0.2499 vs 0.2496 (-0.0003): does not beat, noise (DM z -1.04) | 0.2500 vs 0.2493 (-0.0008): does not beat, noise (DM z -1.23) | 0.2494 vs 0.2496 (+0.0002): beats, noise (DM z +0.29) |
| contrarian | direction/ece_pos | 0.0206 vs 0.0187 (-0.0020): does not beat, noise (boot z -0.95) | 0.0312 vs 0.0353 (+0.0040): beats, noise (boot z +0.42) | 0.0274 vs 0.0282 (+0.0008): beats, noise (boot z +0.09) |
| contrarian | direction/acc | 0.5173 vs 0.5250 (-0.0078): does not beat, noise (DM z -0.74) | 0.5114 vs 0.5432 (-0.0318): does not beat, significantly worse (DM z -2.60) | 0.5215 vs 0.5360 (-0.0145): does not beat, noise (DM z -1.04) |
| contrarian | direction/bal_acc | 0.5109 vs 0.5022 (+0.0087): beats, noise (boot z +1.28) | 0.5096 vs 0.5326 (-0.0230): does not beat, noise (boot z -1.87) | 0.5176 vs 0.5288 (-0.0112): does not beat, noise (boot z -0.83) |
| class_prior | direction/mcc | 0.0225 vs 0.0000 (+0.0225): beats, noise (boot z +1.78) | 0.0192 vs 0.0000 (+0.0192): beats, noise (boot z +1.02) | 0.0355 vs 0.0000 (+0.0355): beats, noise (boot z +1.91) |
| class_prior | direction/auc | 0.5117 vs 0.5000 (+0.0117): beats, noise (boot z +1.46) | 0.5173 vs 0.5000 (+0.0173): beats, noise (boot z +1.44) | 0.5251 vs 0.5000 (+0.0251): beats (boot z +2.00) |
| class_prior | direction/brier | 0.2499 vs 0.2497 (-0.0002): does not beat, noise (DM z -0.69) | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.37) | 0.2494 vs 0.2499 (+0.0005): beats, noise (DM z +0.73) |
| class_prior | direction/ece_pos | 0.0206 vs 0.0179 (-0.0027): does not beat, significantly worse (boot z -2.19) | 0.0312 vs 0.0266 (-0.0047): does not beat, noise (boot z -1.53) | 0.0274 vs 0.0242 (-0.0032): does not beat, noise (boot z -1.14) |
| class_prior | direction/acc | 0.5173 vs 0.5242 (-0.0069): does not beat, noise (DM z -0.65) | 0.5114 vs 0.5301 (-0.0187): does not beat, noise (DM z -1.19) | 0.5215 vs 0.5268 (-0.0053): does not beat, noise (DM z -0.33) |
| class_prior | direction/bal_acc | 0.5109 vs 0.5000 (+0.0109): beats, noise (boot z +1.78) | 0.5096 vs 0.5000 (+0.0096): beats, noise (boot z +1.02) | 0.5176 vs 0.5000 (+0.0176): beats, noise (boot z +1.91) |
| zero_delta | delta/rmse | 285.76 vs 285.65 (-0.11, -0.04%): does not beat, noise (DM z -1.22) | 349.07 vs 348.29 (-0.78, -0.22%): does not beat, noise (DM z -0.93) | 399.06 vs 398.81 (-0.26, -0.06%): does not beat, noise (DM z -0.31) |
| zero_delta | delta/mae | 195.01 vs 194.91 (-0.10, -0.05%): does not beat, noise (DM z -1.66) | 239.15 vs 238.44 (-0.71, -0.30%): does not beat, noise (DM z -1.50) | 271.76 vs 271.41 (-0.35, -0.13%): does not beat, noise (DM z -0.77) |
| mean_delta | delta/rmse | 285.76 vs 285.55 (-0.20, -0.07%): does not beat, significantly worse (DM z -2.22) | 349.07 vs 348.12 (-0.95, -0.27%): does not beat, noise (DM z -1.19) | 399.06 vs 398.54 (-0.53, -0.13%): does not beat, noise (DM z -0.68) |
| mean_delta | delta/mae | 195.01 vs 194.84 (-0.17, -0.09%): does not beat, significantly worse (DM z -2.35) | 239.15 vs 238.31 (-0.84, -0.35%): does not beat, noise (DM z -1.83) | 271.76 vs 271.26 (-0.50, -0.19%): does not beat, noise (DM z -1.13) |
| const_var | variance/crps | 142.81 vs 148.28 (+5.47, +3.69%): beats (DM z +12.65) | 174.23 vs 181.27 (+7.05, +3.89%): beats (DM z +8.00) | 198.68 vs 206.96 (+8.27, +4.00%): beats (DM z +6.87) |
| const_var | variance/nll | 6.9444 vs 7.2674 (+0.3230): beats (DM z +9.31) | 7.1238 vs 7.4558 (+0.3320): beats (DM z +6.71) | 7.2581 vs 7.5738 (+0.3157): beats (DM z +5.32) |
| const_var | variance/pit_ks | 0.0284 vs 0.0504 (+0.0220): beats (boot z +3.12) | 0.0284 vs 0.0508 (+0.0224): beats (boot z +3.21) | 0.0412 vs 0.0507 (+0.0095): beats, noise (boot z +0.93) |
| const_var | variance/corr_var_err2_spearman | 0.4255 vs 0.0000 (+0.4255): beats (boot z +18.91) | 0.4436 vs 0.0000 (+0.4436): beats (boot z +19.43) | 0.4312 vs 0.0000 (+0.4312): beats (boot z +16.95) |
| rv_gauss | variance/crps | 142.81 vs 142.56 (-0.26, -0.18%): does not beat, noise (DM z -0.57) | 174.23 vs 174.67 (+0.44, +0.25%): beats, noise (DM z +0.67) | 198.68 vs 200.01 (+1.33, +0.66%): beats, noise (DM z +1.71) |
| rv_gauss | variance/nll | 6.9444 vs 6.9673 (+0.0229): beats, noise (DM z +1.11) | 7.1238 vs 7.1852 (+0.0614): beats (DM z +2.77) | 7.2581 vs 7.3438 (+0.0858): beats (DM z +3.01) |
| rv_gauss | variance/pit_ks | 0.0284 vs 0.0365 (+0.0081): beats, noise (boot z +1.69) | 0.0284 vs 0.0407 (+0.0124): beats (boot z +2.42) | 0.0412 vs 0.0422 (+0.0010): beats, noise (boot z +0.11) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4255 vs 0.4325 (-0.0070): does not beat, noise (boot z -0.82) | 0.4436 vs 0.4212 (+0.0224): beats (boot z +2.76) | 0.4312 vs 0.4077 (+0.0235): beats (boot z +2.72) |
| har | variance/crps | 142.81 vs 141.62 (-1.20, -0.84%): does not beat, significantly worse (DM z -2.77) | 174.23 vs 173.56 (-0.66, -0.38%): does not beat, noise (DM z -1.20) | 198.68 vs 198.90 (+0.22, +0.11%): beats, noise (DM z +0.34) |
| har | variance/nll | 6.9444 vs 6.9169 (-0.0275): does not beat, noise (DM z -1.47) | 7.1238 vs 7.1429 (+0.0191): beats, noise (DM z +0.90) | 7.2581 vs 7.3001 (+0.0420): beats, noise (DM z +1.54) |
| har | variance/pit_ks | 0.0284 vs 0.0254 (-0.0030): does not beat, noise (boot z -1.07) | 0.0284 vs 0.0353 (+0.0069): beats, noise (boot z +1.60) | 0.0412 vs 0.0419 (+0.0007): beats, noise (boot z +0.08) |
| har | variance/corr_var_err2_spearman | 0.4255 vs 0.4451 (-0.0196): does not beat, significantly worse (boot z -2.27) | 0.4436 vs 0.4348 (+0.0088): beats, noise (boot z +0.94) | 0.4312 vs 0.4220 (+0.0092): beats, noise (boot z +0.92) |

## Backtest (costs included)

- n_trades: 982
- total_return: -0.1070
- sharpe_net: -5.2028
- sharpe_gross: -5.2028
- sortino: -7.3694
- max_drawdown: 0.1515
- hit_rate: 0.5560
- hit_rate_gross: 0.5560
- profit_factor: 0.9238
- avg_hold_bars: 7.3819
- exposure: 0.4882
- turnover: 1909.0713
- fees_paid: 0.0000
- traded_notional: 19089961.0313
- breakeven_cost_bps: -1.1209
- gross_edge_per_trade_bps: -1.0710
- costs_paid: 0.0000
- gross_pnl: -1069.8526
- net_pnl: -1069.8526

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 39.8495, indicator 138.2517 (clip 20).
Clipped steps over the run: main 5.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8954 / 3.3410 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3690.0000 / 3923.0000 / 4059.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.5908 / 2.1127 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3667.0000 / 3910.0000 / 4056.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.5885 / 3.5434 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3666.0000 / 3885.0000 / 4058.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.7867 / 44.7598 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4427.0000 / 4752.0000 / 4897.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.4849 / 18.9202 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3636.0000 / 3931.0000 / 4109.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 39.8495 / 65.9718 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3688.0000 / 3972.0000 / 4081.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 23.7845 / 89.9448 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 3781.0000 / 4052.0000 / 4261.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 25.0039 / 138.2517 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3676.0000 / 3870.0000 / 4049.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.011 (corr skip/tower=-0.283), h1=0.914 (corr skip/tower=-0.150), h2=1.045 (corr skip/tower=-0.461).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-28T03:45:00 .. 2026-02-07T11:15:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3006, long_above 0.5061, short_below 0.4625, median 0.4842. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -10.70% | -5.20 | +15.15% | 982 |
| buy and hold | -23.70% | -10.12 | +33.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -16.73% .. +18.20%) | -0.38% | -0.23 | | |

The random null enters at the strategy's rate (0.1292 per flat bar), holds 7 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 18% of its seeds on net return, 24% on net Sharpe and 18% on gross return.
