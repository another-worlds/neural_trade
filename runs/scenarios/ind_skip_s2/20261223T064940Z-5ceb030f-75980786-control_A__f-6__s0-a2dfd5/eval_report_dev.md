# Evaluation report - dev split - run `20261223T064940Z-5ceb030f-75980786-control_A__f-6__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.2469 | 0.2288 | 0.2038 |
| accuracy | 0.5237 | 0.5249 | 0.5205 |
| balanced accuracy | 0.5199 | 0.5230 | 0.5169 |
| precision (up) | 0.5327 | 0.5469 | 0.5353 |
| recall / sensitivity (up) | 0.2671 | 0.2520 | 0.2209 |
| specificity (down) | 0.7727 | 0.7940 | 0.8129 |
| F1 (up) | 0.3558 | 0.3450 | 0.3127 |
| MCC | 0.0461 | 0.0548 | 0.0419 |
| AUC | 0.5168 | 0.5165 | 0.5130 |
| AUC unmasked (every bar that moved, no deadband) | 0.5120 | 0.5138 | 0.5113 |
| Brier | 0.2495 | 0.2497 | 0.2498 |
| ECE (positive class) | 0.0119 | 0.0140 | 0.0108 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1164 / 1021 / 3470 / 3194 | 1236 / 1024 / 3948 / 3669 | 1152 / 1000 / 4345 / 4064 |
| Gaussian readout: calls up | 0.7560 | 0.6758 | 0.4878 |
| Gaussian readout: MCC | 0.0122 | -0.0090 | 0.0013 |
| Gaussian readout: AUC | 0.5032 | 0.4958 | 0.5109 |
| Gaussian readout: Brier | 0.2508 | 0.2505 | 0.2500 |
| Gaussian readout: ECE | 0.0220 | 0.0196 | 0.0138 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.85 | 125.71 | 142.54 |
| RMSE ($), raw heads | 106.22 | 128.18 | 145.96 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.96 | 88.62 | 101.75 |
| MAE ($), raw heads | 74.19 | 90.72 | 104.46 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0044 | -0.0034 | -0.0019 |
| skill vs zero, raw heads | -0.0309 | -0.0432 | -0.0506 |
| EV, served | -0.0019 | -0.0018 | -0.0017 |
| EV, raw heads | -0.0188 | -0.0309 | -0.0492 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0091 | 0.0005 | 0.0087 |
| corr, Spearman, raw heads | 0.0091 | 0.0013 | 0.0153 |
| mean predicted ($), served | 3.35 | 2.57 | 0.53 |
| mean predicted ($), raw heads | 9.24 | 10.73 | 2.44 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.7773 | 0.6920 | 0.4794 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.3625 | 0.2400 | 0.2182 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.19 | 67.09 | 76.85 |
| CRPSS vs constant variance | 0.0881 | 0.0845 | 0.0816 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 6.0360 | 6.2357 | 6.3747 |
| PIT KS | 0.1053 | 0.1081 | 0.1055 |
| var / err^2 Spearman | 0.2814 | 0.2811 | 0.2596 |
| coverage of the 90% interval | 0.8979 | 0.9003 | 0.9057 |
| width of the 90% interval ($) | 325.26 | 401.30 | 461.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0011 | [-0.0486, 0.0471] | NOISE |
| h1 | -0.0123 | [-0.0684, 0.0388] | NOISE |
| h2 | -0.0189 | [-0.0731, 0.0387] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.363 / h1 0.240 / h2 0.218) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7381 | 0.4940 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.6441 | 0.5908 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.4447 | 0.2874 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3382 | 0.4261 | 0.6161 | 0.2745 |
| expected if the two signs were independent | 0.3356 | 0.3848 | 0.5131 | 0.2259 |

- P(up) unanimity (all three horizons call the same side): 0.9469

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0461 vs 0.0439 (+0.0022): beats, noise (boot z +0.31) | 0.0548 vs 0.0607 (-0.0059): does not beat, noise (boot z -1.00) | 0.0419 vs 0.0425 (-0.0006): does not beat, noise (boot z -0.10) |
| logreg_lags | direction/auc | 0.5168 vs 0.5174 (-0.0006): does not beat, noise (boot z -0.23) | 0.5165 vs 0.5211 (-0.0046): does not beat, noise (boot z -1.33) | 0.5130 vs 0.5162 (-0.0032): does not beat, noise (boot z -0.75) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.29) | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +0.51) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.76) |
| logreg_lags | direction/ece_pos | 0.0119 vs 0.0087 (-0.0032): does not beat, noise (boot z -0.27) | 0.0140 vs 0.0184 (+0.0044): beats, noise (boot z +0.37) | 0.0108 vs 0.0215 (+0.0108): beats, noise (boot z +0.71) |
| logreg_lags | direction/acc | 0.5237 vs 0.5223 (+0.0014): beats, noise (DM z +0.45) | 0.5249 vs 0.5269 (-0.0020): does not beat, noise (DM z -0.85) | 0.5205 vs 0.5205 (+0.0000): does not beat, noise (DM z +0.00) |
| logreg_lags | direction/bal_acc | 0.5199 vs 0.5180 (+0.0018): beats, noise (boot z +0.63) | 0.5230 vs 0.5250 (-0.0019): does not beat, noise (boot z -0.81) | 0.5169 vs 0.5167 (+0.0001): beats, noise (boot z +0.06) |
| contrarian | direction/mcc | 0.0461 vs 0.0393 (+0.0068): beats, noise (boot z +0.27) | 0.0548 vs 0.0507 (+0.0041): beats, noise (boot z +0.14) | 0.0419 vs 0.0357 (+0.0062): beats, noise (boot z +0.21) |
| contrarian | direction/auc | 0.5168 vs 0.5289 (-0.0121): does not beat, noise (boot z -0.83) | 0.5165 vs 0.5290 (-0.0126): does not beat, noise (boot z -0.84) | 0.5130 vs 0.5191 (-0.0061): does not beat, noise (boot z -0.40) |
| contrarian | direction/brier | 0.2495 vs 0.2491 (-0.0004): does not beat, noise (DM z -1.19) | 0.2497 vs 0.2491 (-0.0006): does not beat, noise (DM z -1.42) | 0.2498 vs 0.2495 (-0.0003): does not beat, noise (DM z -0.60) |
| contrarian | direction/ece_pos | 0.0119 vs 0.0101 (-0.0018): does not beat, noise (boot z -0.23) | 0.0140 vs 0.0128 (-0.0012): does not beat, noise (boot z -0.13) | 0.0108 vs 0.0056 (-0.0052): does not beat, noise (boot z -0.68) |
| contrarian | direction/acc | 0.5237 vs 0.5210 (+0.0027): beats, noise (DM z +0.22) | 0.5249 vs 0.5256 (-0.0007): does not beat, noise (DM z -0.05) | 0.5205 vs 0.5187 (+0.0018): beats, noise (DM z +0.12) |
| contrarian | direction/bal_acc | 0.5199 vs 0.5189 (+0.0010): beats, noise (boot z +0.09) | 0.5230 vs 0.5250 (-0.0020): does not beat, noise (boot z -0.15) | 0.5169 vs 0.5175 (-0.0006): does not beat, noise (boot z -0.05) |
| class_prior | direction/mcc | 0.0461 vs 0.0000 (+0.0461): beats, noise (boot z +1.91) | 0.0548 vs 0.0000 (+0.0548): beats (boot z +1.97) | 0.0419 vs 0.0000 (+0.0419): beats, noise (boot z +1.40) |
| class_prior | direction/auc | 0.5168 vs 0.5000 (+0.0168): beats, noise (boot z +1.11) | 0.5165 vs 0.5000 (+0.0165): beats, noise (boot z +0.96) | 0.5130 vs 0.5000 (+0.0130): beats, noise (boot z +0.68) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +1.20) | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.87) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.54) |
| class_prior | direction/ece_pos | 0.0119 vs 0.0035 (-0.0085): does not beat, noise (boot z -1.19) | 0.0140 vs 0.0002 (-0.0138): does not beat, noise (boot z -1.60) | 0.0108 vs 0.0021 (-0.0087): does not beat, noise (boot z -1.13) |
| class_prior | direction/acc | 0.5237 vs 0.5075 (+0.0162): beats, noise (DM z +1.29) | 0.5249 vs 0.5034 (+0.0215): beats, noise (DM z +1.59) | 0.5205 vs 0.5061 (+0.0144): beats, noise (DM z +1.05) |
| class_prior | direction/bal_acc | 0.5199 vs 0.5000 (+0.0199): beats, noise (boot z +1.94) | 0.5230 vs 0.5000 (+0.0230): beats (boot z +2.02) | 0.5169 vs 0.5000 (+0.0169): beats, noise (boot z +1.42) |
| zero_delta | delta/rmse | 104.85 vs 104.62 (-0.23, -0.22%): does not beat, noise (DM z -0.98) | 125.71 vs 125.50 (-0.21, -0.17%): does not beat, noise (DM z -1.05) | 142.54 vs 142.40 (-0.14, -0.10%): does not beat, noise (DM z -0.52) |
| zero_delta | delta/mae | 72.96 vs 72.82 (-0.14, -0.19%): does not beat, noise (DM z -1.12) | 88.62 vs 88.53 (-0.10, -0.11%): does not beat, noise (DM z -0.76) | 101.75 vs 101.73 (-0.02, -0.02%): does not beat, noise (DM z -0.11) |
| mean_delta | delta/rmse | 104.85 vs 104.64 (-0.21, -0.20%): does not beat, noise (DM z -0.91) | 125.71 vs 125.54 (-0.17, -0.14%): does not beat, noise (DM z -0.88) | 142.54 vs 142.47 (-0.07, -0.05%): does not beat, noise (DM z -0.27) |
| mean_delta | delta/mae | 72.96 vs 72.83 (-0.13, -0.18%): does not beat, noise (DM z -1.14) | 88.62 vs 88.54 (-0.08, -0.09%): does not beat, noise (DM z -0.71) | 101.75 vs 101.75 (-0.01, -0.01%): does not beat, noise (DM z -0.04) |
| const_var | variance/crps | 55.19 vs 60.52 (+5.33, +8.81%): beats (DM z +25.26) | 67.09 vs 73.28 (+6.19, +8.45%): beats (DM z +21.85) | 76.85 vs 83.67 (+6.83, +8.16%): beats (DM z +18.74) |
| const_var | variance/nll | 6.0360 vs 6.2182 (+0.1822): beats (DM z +19.09) | 6.2357 vs 6.4110 (+0.1753): beats (DM z +18.99) | 6.3747 vs 6.5428 (+0.1681): beats (DM z +17.20) |
| const_var | variance/pit_ks | 0.1053 vs 0.1580 (+0.0526): beats (boot z +15.58) | 0.1081 vs 0.1594 (+0.0513): beats (boot z +14.32) | 0.1055 vs 0.1590 (+0.0535): beats (boot z +20.47) |
| const_var | variance/corr_var_err2_spearman | 0.2814 vs 0.0000 (+0.2814): beats (boot z +11.31) | 0.2811 vs 0.0000 (+0.2811): beats (boot z +10.41) | 0.2596 vs 0.0000 (+0.2596): beats (boot z +8.45) |
| rv_gauss | variance/crps | 55.19 vs 53.56 (-1.63, -3.05%): does not beat, significantly worse (DM z -8.21) | 67.09 vs 64.99 (-2.10, -3.23%): does not beat, significantly worse (DM z -7.05) | 76.85 vs 74.54 (-2.31, -3.10%): does not beat, significantly worse (DM z -5.87) |
| rv_gauss | variance/nll | 6.0360 vs 6.0292 (-0.0068): does not beat, noise (DM z -0.29) | 6.2357 vs 6.2250 (-0.0106): does not beat, noise (DM z -0.39) | 6.3747 vs 6.3620 (-0.0128): does not beat, noise (DM z -0.41) |
| rv_gauss | variance/pit_ks | 0.1053 vs 0.0283 (-0.0771): does not beat, significantly worse (boot z -8.91) | 0.1081 vs 0.0281 (-0.0800): does not beat, significantly worse (boot z -8.60) | 0.1055 vs 0.0272 (-0.0782): does not beat, significantly worse (boot z -7.33) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2814 vs 0.2814 (-0.0000): does not beat, noise (boot z -0.00) | 0.2811 vs 0.2695 (+0.0116): beats, noise (boot z +1.08) | 0.2596 vs 0.2566 (+0.0031): beats, noise (boot z +0.28) |
| har | variance/crps | 55.19 vs 53.30 (-1.89, -3.55%): does not beat, significantly worse (DM z -10.61) | 67.09 vs 64.58 (-2.51, -3.88%): does not beat, significantly worse (DM z -9.58) | 76.85 vs 73.98 (-2.87, -3.87%): does not beat, significantly worse (DM z -8.49) |
| har | variance/nll | 6.0360 vs 5.9896 (-0.0464): does not beat, significantly worse (DM z -2.54) | 6.2357 vs 6.1769 (-0.0587): does not beat, significantly worse (DM z -2.96) | 6.3747 vs 6.3060 (-0.0687): does not beat, significantly worse (DM z -3.28) |
| har | variance/pit_ks | 0.1053 vs 0.0229 (-0.0824): does not beat, significantly worse (boot z -10.48) | 0.1081 vs 0.0220 (-0.0861): does not beat, significantly worse (boot z -12.59) | 0.1055 vs 0.0213 (-0.0842): does not beat, significantly worse (boot z -10.60) |
| har | variance/corr_var_err2_spearman | 0.2814 vs 0.3020 (-0.0206): does not beat, significantly worse (boot z -2.44) | 0.2811 vs 0.2984 (-0.0173): does not beat, noise (boot z -1.72) | 0.2596 vs 0.2894 (-0.0298): does not beat, significantly worse (boot z -2.56) |

## Backtest (costs included)

- n_trades: 283
- total_return: 0.0158
- sharpe_net: 2.7054
- sharpe_gross: 2.7054
- sortino: 3.8268
- max_drawdown: 0.0342
- hit_rate: 0.5230
- hit_rate_gross: 0.5230
- profit_factor: 1.0766
- avg_hold_bars: 13.9293
- exposure: 0.2655
- turnover: 573.2929
- fees_paid: 0.0000
- traded_notional: 5733090.7974
- breakeven_cost_bps: 0.5515
- gross_edge_per_trade_bps: 0.5766
- costs_paid: 0.0000
- gross_pnl: 158.1033
- net_pnl: 158.1033

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.6709, indicator 85.3608 (clip 20).
Clipped steps over the run: main 4.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.6709 / 11.8598 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.8943 / 2.3383 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.8275 / 7.3053 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.4738 / 44.6498 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.9584 / 38.1863 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.4809 / 20.1770 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.9996 / 85.3608 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.0011 / 58.4180 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.940 (corr skip/tower=0.582), h1=0.928 (corr skip/tower=0.538), h2=0.897 (corr skip/tower=0.534).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5448, long_above 0.5064, short_below 0.4802, median 0.4900. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.58% | +2.71 | +3.42% | 283 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.78% .. +4.25%) | -0.28% | -0.61 | | |

The random null enters at the strategy's rate (0.0259 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 78% of its seeds on net return, 74% on net Sharpe and 78% on gross return.
