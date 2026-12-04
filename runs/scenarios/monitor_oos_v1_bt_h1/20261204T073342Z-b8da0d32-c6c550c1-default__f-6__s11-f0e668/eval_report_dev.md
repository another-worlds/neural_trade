# Evaluation report - dev split - run `20261204T073342Z-b8da0d32-c6c550c1-default__f-6__s11-f0e668`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8785 | 9751 | 10467 |
| n_eff of the scored moves (n scored // bars ahead) | 878 | 650 | 523 |
| true up-rate | 0.4921 | 0.4918 | 0.4859 |
| calls up (predicted up-rate) | 0.1986 | 0.1858 | 0.1648 |
| accuracy | 0.5180 | 0.5246 | 0.5224 |
| balanced accuracy | 0.5133 | 0.5194 | 0.5130 |
| precision (up) | 0.5255 | 0.5442 | 0.5252 |
| recall / sensitivity (up) | 0.2121 | 0.2056 | 0.1781 |
| specificity (down) | 0.8144 | 0.8333 | 0.8478 |
| F1 (up) | 0.3022 | 0.2984 | 0.2660 |
| MCC | 0.0333 | 0.0500 | 0.0349 |
| AUC | 0.5078 | 0.5077 | 0.4998 |
| AUC unmasked (every bar that moved, no deadband) | 0.5059 | 0.5002 | 0.4941 |
| Brier | 0.2497 | 0.2497 | 0.2498 |
| ECE (positive class) | 0.0089 | 0.0161 | 0.0149 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0079 | 0.0082 | 0.0141 |
| TP / FP / TN / FN | 917 / 828 / 3634 / 3406 | 986 / 826 / 4129 / 3810 | 906 / 819 / 4562 / 4180 |
| Gaussian readout: calls up | 0.4773 | 0.6038 | 0.4724 |
| Gaussian readout: MCC | -0.0052 | 0.0214 | 0.0273 |
| Gaussian readout: AUC | 0.5003 | 0.5188 | 0.5166 |
| Gaussian readout: Brier | 0.2499 | 0.2499 | 0.2500 |
| Gaussian readout: ECE | 0.0178 | 0.0092 | 0.0100 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 105.63 | 127.93 | 146.46 |
| RMSE ($), raw heads | 105.92 | 128.73 | 148.04 |
| RMSE ($), zero prediction | 105.57 | 127.81 | 146.28 |
| MAE ($), served | 73.91 | 90.01 | 103.86 |
| MAE ($), raw heads | 74.13 | 90.62 | 105.19 |
| MAE ($), zero prediction | 73.92 | 90.03 | 103.82 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0010 | -0.0019 | -0.0026 |
| skill vs zero, raw heads | -0.0065 | -0.0145 | -0.0242 |
| EV, served | -0.0014 | -0.0018 | -0.0030 |
| EV, raw heads | -0.0070 | -0.0140 | -0.0251 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0001 | 0.0039 | -0.0013 |
| corr, Spearman, raw heads | -0.0024 | 0.0215 | 0.0203 |
| mean predicted ($), served | -0.89 | 0.38 | -0.97 |
| mean predicted ($), raw heads | -2.02 | 1.02 | -2.88 |
| mean realised ($) | -2.35 | -3.55 | -4.78 |
| share predicted up, raw heads | 0.4380 | 0.5602 | 0.4396 |
| share realised up | 0.4961 | 0.4951 | 0.4946 |
| shrink beta (served = beta x raw, fit on cal) | 0.4392 | 0.3766 | 0.3382 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 54.34 | 67.11 | 77.09 |
| CRPSS vs constant variance | 0.1205 | 0.1078 | 0.1069 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1307 | 0.1303 | 0.1293 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1281 | 0.1279 | 0.1268 |
| NLL | 5.9681 | 6.2011 | 6.3388 |
| PIT KS | 0.0568 | 0.0880 | 0.0862 |
| var / err^2 Spearman | 0.3189 | 0.3203 | 0.3236 |
| coverage of the 90% interval | 0.8984 | 0.9036 | 0.9075 |
| width of the 90% interval ($) | 320.90 | 398.55 | 459.76 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0063 | [-0.0535, 0.0432] | NOISE |
| h1 | -0.0127 | [-0.0657, 0.0451] | NOISE |
| h2 | -0.0066 | [-0.0564, 0.0515] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.439 / h1 0.377 / h2 0.338) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7326 | 0.6902 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.6927 | 0.6517 | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.4689 | 0.4023 | 0.3135 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6686 | 0.5855 | 0.6881 | 0.4080 |
| expected if the two signs were independent | 0.5421 | 0.4586 | 0.5435 | 0.2823 |

- P(up) unanimity (all three horizons call the same side): 0.9523

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0333 vs 0.0392 (-0.0060): does not beat, noise (boot z -0.70) | 0.0500 vs 0.0559 (-0.0059): does not beat, noise (boot z -0.67) | 0.0349 vs 0.0437 (-0.0088): does not beat, noise (boot z -0.84) |
| logreg_lags | direction/auc | 0.5078 vs 0.5057 (+0.0021): beats, noise (boot z +0.36) | 0.5077 vs 0.5075 (+0.0002): beats, noise (boot z +0.02) | 0.4998 vs 0.4939 (+0.0059): beats, noise (boot z +0.70) |
| logreg_lags | direction/brier | 0.2497 vs 0.2498 (+0.0001): beats, noise (DM z +0.19) | 0.2497 vs 0.2498 (+0.0001): beats, noise (DM z +0.17) | 0.2498 vs 0.2501 (+0.0003): beats, noise (DM z +0.35) |
| logreg_lags | direction/ece_pos | 0.0089 vs 0.0114 (+0.0024): beats, noise (boot z +0.20) | 0.0161 vs 0.0136 (-0.0024): does not beat, noise (boot z -0.16) | 0.0149 vs 0.0117 (-0.0032): does not beat, noise (boot z -0.18) |
| logreg_lags | direction/acc | 0.5180 vs 0.5200 (-0.0019): does not beat, noise (DM z -0.62) | 0.5246 vs 0.5260 (-0.0014): does not beat, noise (DM z -0.42) | 0.5224 vs 0.5252 (-0.0028): does not beat, noise (DM z -0.70) |
| logreg_lags | direction/bal_acc | 0.5133 vs 0.5148 (-0.0015): does not beat, noise (boot z -0.44) | 0.5194 vs 0.5204 (-0.0010): does not beat, noise (boot z -0.29) | 0.5130 vs 0.5148 (-0.0019): does not beat, noise (boot z -0.47) |
| contrarian | direction/mcc | 0.0333 vs 0.0369 (-0.0036): does not beat, noise (boot z -0.14) | 0.0500 vs 0.0544 (-0.0044): does not beat, noise (boot z -0.15) | 0.0349 vs 0.0342 (+0.0008): beats, noise (boot z +0.02) |
| contrarian | direction/auc | 0.5078 vs 0.5202 (-0.0124): does not beat, noise (boot z -0.84) | 0.5077 vs 0.5262 (-0.0185): does not beat, noise (boot z -1.13) | 0.4998 vs 0.5207 (-0.0209): does not beat, noise (boot z -1.08) |
| contrarian | direction/brier | 0.2497 vs 0.2496 (-0.0002): does not beat, noise (DM z -0.56) | 0.2497 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.56) | 0.2498 vs 0.2496 (-0.0002): does not beat, noise (DM z -0.52) |
| contrarian | direction/ece_pos | 0.0089 vs 0.0116 (+0.0026): beats, noise (boot z +0.33) | 0.0161 vs 0.0183 (+0.0022): beats, noise (boot z +0.22) | 0.0149 vs 0.0106 (-0.0043): does not beat, noise (boot z -0.52) |
| contrarian | direction/acc | 0.5180 vs 0.5199 (-0.0018): does not beat, noise (DM z -0.14) | 0.5246 vs 0.5284 (-0.0038): does not beat, noise (DM z -0.27) | 0.5224 vs 0.5204 (+0.0020): beats, noise (DM z +0.13) |
| contrarian | direction/bal_acc | 0.5133 vs 0.5178 (-0.0046): does not beat, noise (boot z -0.40) | 0.5194 vs 0.5265 (-0.0070): does not beat, noise (boot z -0.55) | 0.5130 vs 0.5164 (-0.0034): does not beat, noise (boot z -0.25) |
| class_prior | direction/mcc | 0.0333 vs 0.0000 (+0.0333): beats, noise (boot z +1.26) | 0.0500 vs 0.0000 (+0.0500): beats, noise (boot z +1.73) | 0.0349 vs 0.0000 (+0.0349): beats, noise (boot z +1.18) |
| class_prior | direction/auc | 0.5078 vs 0.5000 (+0.0078): beats, noise (boot z +0.52) | 0.5077 vs 0.5000 (+0.0077): beats, noise (boot z +0.46) | 0.4998 vs 0.5000 (-0.0002): does not beat, noise (boot z -0.01) |
| class_prior | direction/brier | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.95) | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.98) | 0.2498 vs 0.2499 (+0.0001): beats, noise (DM z +0.54) |
| class_prior | direction/ece_pos | 0.0089 vs 0.0049 (-0.0040): does not beat, noise (boot z -0.57) | 0.0161 vs 0.0048 (-0.0113): does not beat, noise (boot z -1.25) | 0.0149 vs 0.0096 (-0.0053): does not beat, noise (boot z -0.70) |
| class_prior | direction/acc | 0.5180 vs 0.5079 (+0.0101): beats, noise (DM z +0.87) | 0.5246 vs 0.5082 (+0.0164): beats, noise (DM z +1.31) | 0.5224 vs 0.5141 (+0.0083): beats, noise (DM z +0.67) |
| class_prior | direction/bal_acc | 0.5133 vs 0.5000 (+0.0133): beats, noise (boot z +1.27) | 0.5194 vs 0.5000 (+0.0194): beats, noise (boot z +1.74) | 0.5130 vs 0.5000 (+0.0130): beats, noise (boot z +1.19) |
| zero_delta | delta/rmse | 105.63 vs 105.57 (-0.06, -0.05%): does not beat, noise (DM z -0.48) | 127.93 vs 127.81 (-0.12, -0.10%): does not beat, noise (DM z -0.64) | 146.46 vs 146.28 (-0.19, -0.13%): does not beat, noise (DM z -0.72) |
| zero_delta | delta/mae | 73.91 vs 73.92 (+0.00, +0.00%): beats, noise (DM z +0.04) | 90.01 vs 90.03 (+0.01, +0.02%): beats, noise (DM z +0.11) | 103.86 vs 103.82 (-0.03, -0.03%): does not beat, noise (DM z -0.19) |
| mean_delta | delta/rmse | 105.63 vs 105.61 (-0.02, -0.02%): does not beat, noise (DM z -0.17) | 127.93 vs 127.88 (-0.06, -0.05%): does not beat, noise (DM z -0.31) | 146.46 vs 146.38 (-0.09, -0.06%): does not beat, noise (DM z -0.32) |
| mean_delta | delta/mae | 73.91 vs 73.94 (+0.02, +0.03%): beats, noise (DM z +0.26) | 90.01 vs 90.06 (+0.05, +0.05%): beats, noise (DM z +0.38) | 103.86 vs 103.88 (+0.02, +0.02%): beats, noise (DM z +0.09) |
| const_var | variance/crps | 54.34 vs 61.79 (+7.45, +12.05%): beats (DM z +24.28) | 67.11 vs 75.22 (+8.11, +10.78%): beats (DM z +21.49) | 77.09 vs 86.32 (+9.23, +10.69%): beats (DM z +18.52) |
| const_var | variance/nll | 5.9681 vs 6.2423 (+0.2742): beats (DM z +18.16) | 6.2011 vs 6.4396 (+0.2385): beats (DM z +19.38) | 6.3388 vs 6.5768 (+0.2381): beats (DM z +17.44) |
| const_var | variance/pit_ks | 0.0568 vs 0.1637 (+0.1069): beats (boot z +16.73) | 0.0880 vs 0.1641 (+0.0762): beats (boot z +17.67) | 0.0862 vs 0.1628 (+0.0766): beats (boot z +15.38) |
| const_var | variance/corr_var_err2_spearman | 0.3189 vs 0.0000 (+0.3189): beats (boot z +13.13) | 0.3203 vs 0.0000 (+0.3203): beats (boot z +12.33) | 0.3236 vs 0.0000 (+0.3236): beats (boot z +11.69) |
| rv_gauss | variance/crps | 54.34 vs 53.88 (-0.47, -0.86%): does not beat, significantly worse (DM z -3.23) | 67.11 vs 65.60 (-1.51, -2.30%): does not beat, significantly worse (DM z -6.20) | 77.09 vs 75.38 (-1.71, -2.27%): does not beat, significantly worse (DM z -5.14) |
| rv_gauss | variance/nll | 5.9681 vs 5.9938 (+0.0257): beats, noise (DM z +1.56) | 6.2011 vs 6.1850 (-0.0161): does not beat, noise (DM z -0.75) | 6.3388 vs 6.3189 (-0.0199): does not beat, noise (DM z -0.76) |
| rv_gauss | variance/pit_ks | 0.0568 vs 0.0281 (-0.0287): does not beat, significantly worse (boot z -3.35) | 0.0880 vs 0.0273 (-0.0607): does not beat, significantly worse (boot z -6.35) | 0.0862 vs 0.0260 (-0.0602): does not beat, significantly worse (boot z -5.41) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3189 vs 0.3419 (-0.0230): does not beat, significantly worse (boot z -2.34) | 0.3203 vs 0.3370 (-0.0166): does not beat, significantly worse (boot z -2.08) | 0.3236 vs 0.3366 (-0.0130): does not beat, noise (boot z -1.04) |
| har | variance/crps | 54.34 vs 53.72 (-0.62, -1.16%): does not beat, significantly worse (DM z -4.65) | 67.11 vs 65.42 (-1.69, -2.59%): does not beat, significantly worse (DM z -7.60) | 77.09 vs 75.16 (-1.93, -2.57%): does not beat, significantly worse (DM z -6.53) |
| har | variance/nll | 5.9681 vs 5.9720 (+0.0039): beats, noise (DM z +0.27) | 6.2011 vs 6.1612 (-0.0398): does not beat, significantly worse (DM z -2.29) | 6.3388 vs 6.2917 (-0.0471): does not beat, significantly worse (DM z -2.43) |
| har | variance/pit_ks | 0.0568 vs 0.0227 (-0.0341): does not beat, significantly worse (boot z -4.32) | 0.0880 vs 0.0197 (-0.0683): does not beat, significantly worse (boot z -9.06) | 0.0862 vs 0.0177 (-0.0686): does not beat, significantly worse (boot z -8.03) |
| har | variance/corr_var_err2_spearman | 0.3189 vs 0.3518 (-0.0330): does not beat, significantly worse (boot z -3.02) | 0.3203 vs 0.3451 (-0.0247): does not beat, significantly worse (boot z -2.69) | 0.3236 vs 0.3482 (-0.0246): does not beat, noise (boot z -1.75) |

## Backtest (costs included)

- n_trades: 302
- total_return: 0.0145
- sharpe_net: 2.7912
- sharpe_gross: 2.7912
- sortino: 3.9064
- max_drawdown: 0.0208
- hit_rate: 0.5265
- hit_rate_gross: 0.5265
- profit_factor: 1.0753
- avg_hold_bars: 14.4503
- exposure: 0.2939
- turnover: 608.1282
- fees_paid: 0.0000
- traded_notional: 6081541.9015
- breakeven_cost_bps: 0.4762
- gross_edge_per_trade_bps: 0.4936
- costs_paid: 0.0000
- gross_pnl: 144.7930
- net_pnl: 144.7930

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 47.6091, indicator 408.5147 (clip 20).
Clipped steps over the run: main 7.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 38.8250 / 260.1462 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3868.0000 / 4088.0000 / 4266.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1435 / 1.0674 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3872.0000 / 4131.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.2490 / 2.7173 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3898.0000 / 4107.0000 / 4215.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.7449 / 8.8849 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4622.0000 / 4917.0000 / 5077.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 27.7497 / 98.9559 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3846.0000 / 4085.0000 / 4319.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 24.7089 / 51.4819 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3834.0000 / 4057.0000 / 4263.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 47.6091 / 408.5147 | 4.0000 / 4.0000 | 9.3% / 9.3% | 0.0000 | 4024.0000 / 4257.0000 / 4434.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.6113 / 285.0728 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3879.0000 / 4088.0000 / 4279.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.867 (corr skip/tower=0.632), h1=0.863 (corr skip/tower=0.657), h2=0.767 (corr skip/tower=0.677).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-06T03:10:00 .. 2026-05-16T10:40:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4943, long_above 0.5031, short_below 0.4843, median 0.4921. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.45% | +2.79 | +2.08% | 302 |
| buy and hold | -4.33% | -5.13 | +6.24% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.85% .. +3.89%) | -0.35% | -0.77 | | |

The random null enters at the strategy's rate (0.0288 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 74% of its seeds on net return, 69% on net Sharpe and 74% on gross return.
