# Evaluation report - dev split - run `20261223T004536Z-3c2079da-dirty-322f6576-ind_skip_A__f-6__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.4041 | 0.3815 | 0.3556 |
| accuracy | 0.5258 | 0.5342 | 0.5358 |
| balanced accuracy | 0.5244 | 0.5334 | 0.5341 |
| precision (up) | 0.5227 | 0.5403 | 0.5418 |
| recall / sensitivity (up) | 0.4289 | 0.4151 | 0.3901 |
| specificity (down) | 0.6199 | 0.6516 | 0.6780 |
| F1 (up) | 0.4711 | 0.4695 | 0.4536 |
| MCC | 0.0497 | 0.0687 | 0.0712 |
| AUC | 0.5326 | 0.5348 | 0.5288 |
| AUC unmasked (every bar that moved, no deadband) | 0.5288 | 0.5293 | 0.5262 |
| Brier | 0.2494 | 0.2493 | 0.2495 |
| ECE (positive class) | 0.0068 | 0.0155 | 0.0168 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1869 / 1707 / 2784 / 2489 | 2036 / 1732 / 3240 / 2869 | 2035 / 1721 / 3624 / 3181 |
| Gaussian readout: calls up | 0.7427 | 0.6689 | 0.4819 |
| Gaussian readout: MCC | 0.0105 | -0.0129 | 0.0029 |
| Gaussian readout: AUC | 0.5031 | 0.4953 | 0.5095 |
| Gaussian readout: Brier | 0.2507 | 0.2505 | 0.2500 |
| Gaussian readout: ECE | 0.0212 | 0.0217 | 0.0127 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.82 | 125.73 | 142.56 |
| RMSE ($), raw heads | 106.16 | 128.17 | 146.12 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.93 | 88.63 | 101.77 |
| MAE ($), raw heads | 74.08 | 90.68 | 104.56 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0039 | -0.0037 | -0.0022 |
| skill vs zero, raw heads | -0.0298 | -0.0431 | -0.0529 |
| EV, served | -0.0015 | -0.0020 | -0.0020 |
| EV, raw heads | -0.0184 | -0.0310 | -0.0519 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0129 | -0.0009 | 0.0047 |
| corr, Spearman, raw heads | 0.0071 | 0.0011 | 0.0136 |
| mean predicted ($), served | 3.21 | 2.64 | 0.39 |
| mean predicted ($), raw heads | 8.90 | 10.60 | 1.81 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.7635 | 0.6843 | 0.4707 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.3605 | 0.2494 | 0.2130 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.21 | 67.14 | 76.88 |
| CRPSS vs constant variance | 0.0878 | 0.0839 | 0.0812 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 6.0365 | 6.2367 | 6.3753 |
| PIT KS | 0.1055 | 0.1088 | 0.1058 |
| var / err^2 Spearman | 0.2821 | 0.2806 | 0.2588 |
| coverage of the 90% interval | 0.8976 | 0.9005 | 0.9058 |
| width of the 90% interval ($) | 325.45 | 401.35 | 462.43 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0347 | [-0.0060, 0.0713] | NOISE |
| h1 | 0.0216 | [-0.0209, 0.0666] | NOISE |
| h2 | 0.0052 | [-0.0437, 0.0541] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.360 / h1 0.249 / h2 0.213) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7457 | 0.5393 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.6538 | 0.5698 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.4518 | 0.2899 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5210 | 0.5354 | 0.6637 | 0.3773 |
| expected if the two signs were independent | 0.4416 | 0.4529 | 0.5092 | 0.2616 |

- P(up) unanimity (all three horizons call the same side): 0.8721

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0497 vs 0.0439 (+0.0058): beats, noise (boot z +0.22) | 0.0687 vs 0.0607 (+0.0080): beats, noise (boot z +0.28) | 0.0712 vs 0.0425 (+0.0287): beats, noise (boot z +1.03) |
| logreg_lags | direction/auc | 0.5326 vs 0.5174 (+0.0152): beats, noise (boot z +1.41) | 0.5348 vs 0.5211 (+0.0137): beats, noise (boot z +1.23) | 0.5288 vs 0.5162 (+0.0127): beats, noise (boot z +1.18) |
| logreg_lags | direction/brier | 0.2494 vs 0.2497 (+0.0003): beats, noise (DM z +0.49) | 0.2493 vs 0.2501 (+0.0008): beats, noise (DM z +0.94) | 0.2495 vs 0.2506 (+0.0010): beats, noise (DM z +1.08) |
| logreg_lags | direction/ece_pos | 0.0068 vs 0.0087 (+0.0019): beats, noise (boot z +0.18) | 0.0155 vs 0.0184 (+0.0030): beats, noise (boot z +0.22) | 0.0168 vs 0.0215 (+0.0048): beats, noise (boot z +0.27) |
| logreg_lags | direction/acc | 0.5258 vs 0.5223 (+0.0035): beats, noise (DM z +0.29) | 0.5342 vs 0.5269 (+0.0073): beats, noise (DM z +0.57) | 0.5358 vs 0.5205 (+0.0153): beats, noise (DM z +1.19) |
| logreg_lags | direction/bal_acc | 0.5244 vs 0.5180 (+0.0064): beats, noise (boot z +0.55) | 0.5334 vs 0.5250 (+0.0084): beats, noise (boot z +0.65) | 0.5341 vs 0.5167 (+0.0173): beats, noise (boot z +1.38) |
| contrarian | direction/mcc | 0.0497 vs 0.0393 (+0.0104): beats, noise (boot z +0.42) | 0.0687 vs 0.0507 (+0.0180): beats, noise (boot z +0.65) | 0.0712 vs 0.0357 (+0.0355): beats, noise (boot z +1.50) |
| contrarian | direction/auc | 0.5326 vs 0.5289 (+0.0037): beats, noise (boot z +0.24) | 0.5348 vs 0.5290 (+0.0057): beats, noise (boot z +0.36) | 0.5288 vs 0.5191 (+0.0098): beats, noise (boot z +0.74) |
| contrarian | direction/brier | 0.2494 vs 0.2491 (-0.0002): does not beat, noise (DM z -0.38) | 0.2493 vs 0.2491 (-0.0002): does not beat, noise (DM z -0.35) | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.00) |
| contrarian | direction/ece_pos | 0.0068 vs 0.0101 (+0.0033): beats, noise (boot z +0.44) | 0.0155 vs 0.0128 (-0.0026): does not beat, noise (boot z -0.29) | 0.0168 vs 0.0056 (-0.0111): does not beat, noise (boot z -1.26) |
| contrarian | direction/acc | 0.5258 vs 0.5210 (+0.0049): beats, noise (DM z +0.44) | 0.5342 vs 0.5256 (+0.0086): beats, noise (DM z +0.70) | 0.5358 vs 0.5187 (+0.0171): beats, noise (DM z +1.50) |
| contrarian | direction/bal_acc | 0.5244 vs 0.5189 (+0.0055): beats, noise (boot z +0.46) | 0.5334 vs 0.5250 (+0.0084): beats, noise (boot z +0.62) | 0.5341 vs 0.5175 (+0.0165): beats, noise (boot z +1.45) |
| class_prior | direction/mcc | 0.0497 vs 0.0000 (+0.0497): beats (boot z +2.00) | 0.0687 vs 0.0000 (+0.0687): beats (boot z +2.36) | 0.0712 vs 0.0000 (+0.0712): beats (boot z +2.27) |
| class_prior | direction/auc | 0.5326 vs 0.5000 (+0.0326): beats (boot z +2.01) | 0.5348 vs 0.5000 (+0.0348): beats, noise (boot z +1.85) | 0.5288 vs 0.5000 (+0.0288): beats, noise (boot z +1.43) |
| class_prior | direction/brier | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +0.77) | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +0.79) | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +0.51) |
| class_prior | direction/ece_pos | 0.0068 vs 0.0035 (-0.0034): does not beat, noise (boot z -0.49) | 0.0155 vs 0.0002 (-0.0153): does not beat, noise (boot z -1.54) | 0.0168 vs 0.0021 (-0.0146): does not beat, noise (boot z -1.31) |
| class_prior | direction/acc | 0.5258 vs 0.5075 (+0.0183): beats, noise (DM z +1.15) | 0.5342 vs 0.5034 (+0.0308): beats, noise (DM z +1.77) | 0.5358 vs 0.5061 (+0.0297): beats, noise (DM z +1.64) |
| class_prior | direction/bal_acc | 0.5244 vs 0.5000 (+0.0244): beats (boot z +2.00) | 0.5334 vs 0.5000 (+0.0334): beats (boot z +2.36) | 0.5341 vs 0.5000 (+0.0341): beats (boot z +2.28) |
| zero_delta | delta/rmse | 104.82 vs 104.62 (-0.21, -0.20%): does not beat, noise (DM z -0.82) | 125.73 vs 125.50 (-0.23, -0.18%): does not beat, noise (DM z -1.10) | 142.56 vs 142.40 (-0.16, -0.11%): does not beat, noise (DM z -0.58) |
| zero_delta | delta/mae | 72.93 vs 72.82 (-0.11, -0.15%): does not beat, noise (DM z -0.89) | 88.63 vs 88.53 (-0.11, -0.12%): does not beat, noise (DM z -0.81) | 101.77 vs 101.73 (-0.04, -0.04%): does not beat, noise (DM z -0.24) |
| mean_delta | delta/rmse | 104.82 vs 104.64 (-0.18, -0.17%): does not beat, noise (DM z -0.75) | 125.73 vs 125.54 (-0.19, -0.15%): does not beat, noise (DM z -0.95) | 142.56 vs 142.47 (-0.09, -0.06%): does not beat, noise (DM z -0.34) |
| mean_delta | delta/mae | 72.93 vs 72.83 (-0.10, -0.14%): does not beat, noise (DM z -0.89) | 88.63 vs 88.54 (-0.09, -0.11%): does not beat, noise (DM z -0.77) | 101.77 vs 101.75 (-0.03, -0.03%): does not beat, noise (DM z -0.17) |
| const_var | variance/crps | 55.21 vs 60.52 (+5.31, +8.78%): beats (DM z +25.38) | 67.14 vs 73.28 (+6.15, +8.39%): beats (DM z +21.74) | 76.88 vs 83.67 (+6.79, +8.12%): beats (DM z +18.71) |
| const_var | variance/nll | 6.0365 vs 6.2182 (+0.1818): beats (DM z +19.50) | 6.2367 vs 6.4110 (+0.1743): beats (DM z +19.12) | 6.3753 vs 6.5428 (+0.1676): beats (DM z +17.33) |
| const_var | variance/pit_ks | 0.1055 vs 0.1580 (+0.0525): beats (boot z +15.56) | 0.1088 vs 0.1594 (+0.0506): beats (boot z +14.08) | 0.1058 vs 0.1590 (+0.0533): beats (boot z +20.72) |
| const_var | variance/corr_var_err2_spearman | 0.2821 vs 0.0000 (+0.2821): beats (boot z +11.40) | 0.2806 vs 0.0000 (+0.2806): beats (boot z +10.38) | 0.2588 vs 0.0000 (+0.2588): beats (boot z +8.41) |
| rv_gauss | variance/crps | 55.21 vs 53.56 (-1.65, -3.08%): does not beat, significantly worse (DM z -8.21) | 67.14 vs 64.99 (-2.15, -3.30%): does not beat, significantly worse (DM z -7.14) | 76.88 vs 74.54 (-2.35, -3.15%): does not beat, significantly worse (DM z -5.93) |
| rv_gauss | variance/nll | 6.0365 vs 6.0292 (-0.0072): does not beat, noise (DM z -0.30) | 6.2367 vs 6.2250 (-0.0117): does not beat, noise (DM z -0.43) | 6.3753 vs 6.3620 (-0.0133): does not beat, noise (DM z -0.43) |
| rv_gauss | variance/pit_ks | 0.1055 vs 0.0283 (-0.0772): does not beat, significantly worse (boot z -8.94) | 0.1088 vs 0.0281 (-0.0807): does not beat, significantly worse (boot z -8.71) | 0.1058 vs 0.0272 (-0.0785): does not beat, significantly worse (boot z -7.37) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2821 vs 0.2814 (+0.0007): beats, noise (boot z +0.07) | 0.2806 vs 0.2695 (+0.0111): beats, noise (boot z +1.04) | 0.2588 vs 0.2566 (+0.0022): beats, noise (boot z +0.21) |
| har | variance/crps | 55.21 vs 53.30 (-1.91, -3.59%): does not beat, significantly worse (DM z -10.59) | 67.14 vs 64.58 (-2.55, -3.96%): does not beat, significantly worse (DM z -9.67) | 76.88 vs 73.98 (-2.90, -3.92%): does not beat, significantly worse (DM z -8.56) |
| har | variance/nll | 6.0365 vs 5.9896 (-0.0469): does not beat, significantly worse (DM z -2.54) | 6.2367 vs 6.1769 (-0.0598): does not beat, significantly worse (DM z -2.99) | 6.3753 vs 6.3060 (-0.0693): does not beat, significantly worse (DM z -3.29) |
| har | variance/pit_ks | 0.1055 vs 0.0229 (-0.0826): does not beat, significantly worse (boot z -10.52) | 0.1088 vs 0.0220 (-0.0868): does not beat, significantly worse (boot z -12.69) | 0.1058 vs 0.0213 (-0.0845): does not beat, significantly worse (boot z -10.69) |
| har | variance/corr_var_err2_spearman | 0.2821 vs 0.3020 (-0.0199): does not beat, significantly worse (boot z -2.36) | 0.2806 vs 0.2984 (-0.0177): does not beat, noise (boot z -1.74) | 0.2588 vs 0.2894 (-0.0306): does not beat, significantly worse (boot z -2.66) |

## Backtest (costs included)

- n_trades: 327
- total_return: 0.0463
- sharpe_net: 8.0739
- sharpe_gross: 8.0739
- sortino: 11.5570
- max_drawdown: 0.0189
- hit_rate: 0.5657
- hit_rate_gross: 0.5657
- profit_factor: 1.2260
- avg_hold_bars: 13.3517
- exposure: 0.2940
- turnover: 672.7254
- fees_paid: 0.0000
- traded_notional: 6727600.0473
- breakeven_cost_bps: 1.3761
- gross_edge_per_trade_bps: 1.4009
- costs_paid: 0.0000
- gross_pnl: 462.8909
- net_pnl: 462.8909

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 118.9095, indicator 128.4516 (clip 20).
Clipped steps over the run: main 7.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.6640 / 12.6502 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.8818 / 2.0880 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.5118 / 23.6398 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.8121 / 45.6302 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 34.8721 / 97.2834 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 12.5878 / 30.9817 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 17.1135 / 81.8775 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 118.9095 / 128.4516 | 5.0000 / 6.0000 | 11.6% / 14.0% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.974 (corr skip/tower=0.358), h1=0.964 (corr skip/tower=0.325), h2=0.944 (corr skip/tower=0.381).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5479, long_above 0.5264, short_below 0.4599, median 0.4932. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.63% | +8.07 | +1.89% | 327 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.45% .. +3.99%) | -0.22% | -0.44 | | |

The random null enters at the strategy's rate (0.0312 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 93% on net Sharpe and 98% on gross return.
