# Evaluation report - dev split - run `20261208T205326Z-1ba20f8e-0b95e10d-train90__f-4__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.4061 | 0.5931 | 0.3879 |
| accuracy | 0.5231 | 0.5147 | 0.5117 |
| balanced accuracy | 0.5217 | 0.5145 | 0.5120 |
| precision (up) | 0.5193 | 0.5132 | 0.5167 |
| recall / sensitivity (up) | 0.4281 | 0.6076 | 0.3998 |
| specificity (down) | 0.6153 | 0.4215 | 0.6241 |
| F1 (up) | 0.4693 | 0.5564 | 0.4508 |
| MCC | 0.0442 | 0.0296 | 0.0246 |
| AUC | 0.5274 | 0.5298 | 0.5217 |
| AUC unmasked (every bar that moved, no deadband) | 0.5240 | 0.5308 | 0.5249 |
| Brier | 0.2494 | 0.2494 | 0.2496 |
| ECE (positive class) | 0.0102 | 0.0054 | 0.0040 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 1870 / 1731 / 2769 / 2498 | 2978 / 2825 / 2058 / 1923 | 2072 / 1938 / 3218 / 3110 |
| Gaussian readout: calls up | 0.6333 | 0.6565 | 0.7000 |
| Gaussian readout: MCC | -0.0169 | 0.0067 | -0.0205 |
| Gaussian readout: AUC | 0.5028 | 0.5112 | 0.4951 |
| Gaussian readout: Brier | 0.2499 | 0.2499 | 0.2500 |
| Gaussian readout: ECE | 0.0129 | 0.0013 | 0.0139 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.93 | 107.47 | 123.55 |
| RMSE ($), raw heads | 88.44 | 108.47 | 125.61 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.63 | 74.29 | 85.71 |
| MAE ($), raw heads | 61.14 | 75.09 | 87.82 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0001 | 0.0000 | -0.0003 |
| skill vs zero, raw heads | -0.0116 | -0.0186 | -0.0338 |
| EV, served | 0.0001 | -0.0001 | -0.0005 |
| EV, raw heads | -0.0114 | -0.0182 | -0.0313 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0092 | 0.0011 | -0.0145 |
| corr, Spearman, raw heads | 0.0024 | 0.0073 | -0.0181 |
| mean predicted ($), served | 0.16 | 0.38 | 0.67 |
| mean predicted ($), raw heads | 2.98 | 4.66 | 9.15 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.6466 | 0.6624 | 0.7110 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0536 | 0.0805 | 0.0729 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.86 | 55.36 | 63.95 |
| CRPSS vs constant variance | 0.1029 | 0.0951 | 0.0915 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1146 | 0.1108 | 0.1084 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1084 | 0.1037 | 0.1005 |
| NLL | 5.7717 | 5.9870 | 6.1369 |
| PIT KS | 0.0538 | 0.0577 | 0.0652 |
| var / err^2 Spearman | 0.3495 | 0.3224 | 0.3308 |
| coverage of the 90% interval | 0.8923 | 0.8944 | 0.8957 |
| width of the 90% interval ($) | 264.16 | 330.22 | 381.55 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0085 | [-0.0368, 0.0487] | NOISE |
| h1 | 0.0627 | [0.0170, 0.1038] | WORKS |
| h2 | 0.0224 | [-0.0214, 0.0724] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.054 / h1 0.081 / h2 0.073) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7158 | 0.8473 | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7960 | 0.7577 | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.5530 | 0.6255 | 0.3090 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6231 | 0.7006 | 0.5639 | 0.4327 |
| expected if the two signs were independent | 0.4652 | 0.5375 | 0.4441 | 0.2805 |

- P(up) unanimity (all three horizons call the same side): 0.6880

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0442 vs 0.0368 (+0.0074): beats, noise (boot z +0.54) | 0.0296 vs 0.0262 (+0.0034): beats, noise (boot z +0.16) | 0.0246 vs 0.0289 (-0.0043): does not beat, noise (boot z -0.30) |
| logreg_lags | direction/auc | 0.5274 vs 0.5249 (+0.0025): beats, noise (boot z +0.54) | 0.5298 vs 0.5256 (+0.0042): beats, noise (boot z +0.45) | 0.5217 vs 0.5247 (-0.0030): does not beat, noise (boot z -0.48) |
| logreg_lags | direction/brier | 0.2494 vs 0.2493 (-0.0001): does not beat, noise (DM z -0.36) | 0.2494 vs 0.2492 (-0.0002): does not beat, noise (DM z -0.46) | 0.2496 vs 0.2494 (-0.0002): does not beat, noise (DM z -0.69) |
| logreg_lags | direction/ece_pos | 0.0102 vs 0.0069 (-0.0033): does not beat, noise (boot z -0.50) | 0.0054 vs 0.0056 (+0.0002): beats, noise (boot z +0.02) | 0.0040 vs 0.0050 (+0.0010): beats, noise (boot z +0.22) |
| logreg_lags | direction/acc | 0.5231 vs 0.5188 (+0.0043): beats, noise (DM z +0.63) | 0.5147 vs 0.5130 (+0.0017): beats, noise (DM z +0.15) | 0.5117 vs 0.5142 (-0.0025): does not beat, noise (DM z -0.36) |
| logreg_lags | direction/bal_acc | 0.5217 vs 0.5184 (+0.0033): beats, noise (boot z +0.49) | 0.5145 vs 0.5131 (+0.0015): beats, noise (boot z +0.14) | 0.5120 vs 0.5144 (-0.0024): does not beat, noise (boot z -0.34) |
| contrarian | direction/mcc | 0.0442 vs 0.0462 (-0.0019): does not beat, noise (boot z -0.07) | 0.0296 vs 0.0416 (-0.0120): does not beat, noise (boot z -0.49) | 0.0246 vs 0.0465 (-0.0219): does not beat, noise (boot z -0.96) |
| contrarian | direction/auc | 0.5274 vs 0.5223 (+0.0051): beats, noise (boot z +0.41) | 0.5298 vs 0.5263 (+0.0035): beats, noise (boot z +0.29) | 0.5217 vs 0.5240 (-0.0024): does not beat, noise (boot z -0.23) |
| contrarian | direction/brier | 0.2494 vs 0.2497 (+0.0003): beats, noise (DM z +0.95) | 0.2494 vs 0.2494 (+0.0000): beats, noise (DM z +0.12) | 0.2496 vs 0.2495 (-0.0001): does not beat, noise (DM z -0.16) |
| contrarian | direction/ece_pos | 0.0102 vs 0.0096 (-0.0006): does not beat, noise (boot z -0.07) | 0.0054 vs 0.0071 (+0.0017): beats, noise (boot z +0.25) | 0.0040 vs 0.0089 (+0.0049): beats, noise (boot z +0.52) |
| contrarian | direction/acc | 0.5231 vs 0.5217 (+0.0015): beats, noise (DM z +0.11) | 0.5147 vs 0.5207 (-0.0060): does not beat, noise (DM z -0.52) | 0.5117 vs 0.5232 (-0.0115): does not beat, noise (DM z -0.87) |
| contrarian | direction/bal_acc | 0.5217 vs 0.5228 (-0.0011): does not beat, noise (boot z -0.08) | 0.5145 vs 0.5206 (-0.0061): does not beat, noise (boot z -0.51) | 0.5120 vs 0.5230 (-0.0111): does not beat, noise (boot z -0.99) |
| class_prior | direction/mcc | 0.0442 vs 0.0000 (+0.0442): beats, noise (boot z +1.64) | 0.0296 vs 0.0000 (+0.0296): beats, noise (boot z +1.10) | 0.0246 vs 0.0000 (+0.0246): beats, noise (boot z +0.78) |
| class_prior | direction/auc | 0.5274 vs 0.5000 (+0.0274): beats, noise (boot z +1.67) | 0.5298 vs 0.5000 (+0.0298): beats, noise (boot z +1.85) | 0.5217 vs 0.5000 (+0.0217): beats, noise (boot z +1.13) |
| class_prior | direction/brier | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +1.47) | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +1.75) | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.71) |
| class_prior | direction/ece_pos | 0.0102 vs 0.0094 (-0.0007): does not beat, noise (boot z -0.09) | 0.0054 vs 0.0010 (-0.0043): does not beat, noise (boot z -0.56) | 0.0040 vs 0.0010 (-0.0030): does not beat, noise (boot z -0.39) |
| class_prior | direction/acc | 0.5231 vs 0.4926 (+0.0306): beats, noise (DM z +1.49) | 0.5147 vs 0.5009 (+0.0138): beats, noise (DM z +0.76) | 0.5117 vs 0.5013 (+0.0104): beats, noise (DM z +0.39) |
| class_prior | direction/bal_acc | 0.5217 vs 0.5000 (+0.0217): beats, noise (boot z +1.64) | 0.5145 vs 0.5000 (+0.0145): beats, noise (boot z +1.10) | 0.5120 vs 0.5000 (+0.0120): beats, noise (boot z +0.78) |
| zero_delta | delta/rmse | 87.93 vs 87.94 (+0.01, +0.01%): beats, noise (DM z +0.37) | 107.47 vs 107.47 (+0.00, +0.00%): beats, noise (DM z +0.02) | 123.55 vs 123.54 (-0.02, -0.01%): does not beat, noise (DM z -0.40) |
| zero_delta | delta/mae | 60.63 vs 60.64 (+0.01, +0.01%): beats, noise (DM z +0.53) | 74.29 vs 74.31 (+0.02, +0.02%): beats, noise (DM z +0.59) | 85.71 vs 85.71 (-0.00, -0.00%): does not beat, noise (DM z -0.01) |
| mean_delta | delta/rmse | 87.93 vs 87.93 (-0.00, -0.00%): does not beat, noise (DM z -0.06) | 107.47 vs 107.46 (-0.01, -0.01%): does not beat, noise (DM z -0.28) | 123.55 vs 123.52 (-0.04, -0.03%): does not beat, noise (DM z -0.74) |
| mean_delta | delta/mae | 60.63 vs 60.64 (+0.01, +0.02%): beats, noise (DM z +0.95) | 74.29 vs 74.32 (+0.03, +0.04%): beats, noise (DM z +1.05) | 85.71 vs 85.71 (+0.00, +0.00%): beats, noise (DM z +0.05) |
| const_var | variance/crps | 44.86 vs 50.01 (+5.15, +10.29%): beats (DM z +19.58) | 55.36 vs 61.18 (+5.82, +9.51%): beats (DM z +14.69) | 63.95 vs 70.40 (+6.44, +9.15%): beats (DM z +13.19) |
| const_var | variance/nll | 5.7717 vs 6.0174 (+0.2457): beats (DM z +13.22) | 5.9870 vs 6.2167 (+0.2297): beats (DM z +10.30) | 6.1369 vs 6.3546 (+0.2177): beats (DM z +9.31) |
| const_var | variance/pit_ks | 0.0538 vs 0.1461 (+0.0923): beats (boot z +13.83) | 0.0577 vs 0.1477 (+0.0901): beats (boot z +12.37) | 0.0652 vs 0.1453 (+0.0801): beats (boot z +10.93) |
| const_var | variance/corr_var_err2_spearman | 0.3495 vs 0.0000 (+0.3495): beats (boot z +13.47) | 0.3224 vs 0.0000 (+0.3224): beats (boot z +11.50) | 0.3308 vs 0.0000 (+0.3308): beats (boot z +10.90) |
| rv_gauss | variance/crps | 44.86 vs 44.59 (-0.27, -0.61%): does not beat, significantly worse (DM z -2.36) | 55.36 vs 54.83 (-0.53, -0.97%): does not beat, significantly worse (DM z -2.96) | 63.95 vs 63.32 (-0.63, -1.00%): does not beat, significantly worse (DM z -2.68) |
| rv_gauss | variance/nll | 5.7717 vs 5.8784 (+0.1067): beats (DM z +2.76) | 5.9870 vs 6.0907 (+0.1037): beats (DM z +2.32) | 6.1369 vs 6.2328 (+0.0960): beats (DM z +2.04) |
| rv_gauss | variance/pit_ks | 0.0538 vs 0.0261 (-0.0277): does not beat, significantly worse (boot z -3.32) | 0.0577 vs 0.0267 (-0.0309): does not beat, significantly worse (boot z -3.47) | 0.0652 vs 0.0246 (-0.0406): does not beat, significantly worse (boot z -4.49) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3495 vs 0.3373 (+0.0122): beats, noise (boot z +1.72) | 0.3224 vs 0.3188 (+0.0037): beats, noise (boot z +0.45) | 0.3308 vs 0.3207 (+0.0101): beats, noise (boot z +1.04) |
| har | variance/crps | 44.86 vs 44.28 (-0.58, -1.32%): does not beat, significantly worse (DM z -5.57) | 55.36 vs 54.40 (-0.96, -1.77%): does not beat, significantly worse (DM z -5.78) | 63.95 vs 62.77 (-1.19, -1.89%): does not beat, significantly worse (DM z -5.85) |
| har | variance/nll | 5.7717 vs 5.7795 (+0.0078): beats, noise (DM z +0.56) | 5.9870 vs 5.9815 (-0.0056): does not beat, noise (DM z -0.41) | 6.1369 vs 6.1226 (-0.0143): does not beat, noise (DM z -0.94) |
| har | variance/pit_ks | 0.0538 vs 0.0172 (-0.0366): does not beat, significantly worse (boot z -7.71) | 0.0577 vs 0.0166 (-0.0410): does not beat, significantly worse (boot z -8.51) | 0.0652 vs 0.0214 (-0.0438): does not beat, significantly worse (boot z -10.05) |
| har | variance/corr_var_err2_spearman | 0.3495 vs 0.3574 (-0.0078): does not beat, noise (boot z -1.03) | 0.3224 vs 0.3401 (-0.0176): does not beat, significantly worse (boot z -2.06) | 0.3308 vs 0.3431 (-0.0123): does not beat, noise (boot z -1.31) |

## Backtest (costs included)

- n_trades: 258
- total_return: 0.0154
- sharpe_net: 2.6762
- sharpe_gross: 2.6762
- sortino: 3.5966
- max_drawdown: 0.0244
- hit_rate: 0.5853
- hit_rate_gross: 0.5853
- profit_factor: 1.0760
- avg_hold_bars: 13.3876
- exposure: 0.2326
- turnover: 522.0034
- fees_paid: 0.0000
- traded_notional: 5220136.4013
- breakeven_cost_bps: 0.5885
- gross_edge_per_trade_bps: 0.6127
- costs_paid: 0.0000
- gross_pnl: 153.5981
- net_pnl: 153.5981

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 102.3307, indicator 730.7560 (clip 20).
Clipped steps over the run: main 11.0000, indicator 46.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8133 / 19.9937 | 1.0000 / 0.0000 | 0.8% / 0.0% | 0.0000 | 8743.0000 / 9468.0000 / 10075.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.2951 / 8.2503 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 9480.0000 / 10205.0000 / 10804.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.9365 / 18.7505 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 9165.0000 / 9991.0000 / 10503.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.8891 / 33.0937 | 0.0000 / 2.0000 | 0.0% / 1.6% | 0.0000 | 8641.0000 / 9483.0000 / 9989.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 42.6723 / 125.4017 | 3.0000 / 13.0000 | 2.4% / 10.2% | 0.0000 | 9264.0000 / 10205.0000 / 10753.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 19.6865 / 47.3089 | 0.0000 / 7.0000 | 0.0% / 5.5% | 0.0000 | 9398.0000 / 10167.0000 / 10788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 102.3307 / 245.3141 | 3.0000 / 18.0000 | 2.4% / 14.2% | 0.0000 | 8668.0000 / 9393.0000 / 10007.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 95.2112 / 730.7560 | 4.0000 / 6.0000 | 3.1% / 4.7% | 0.0000 | 9360.0000 / 10139.0000 / 10817.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.733 (corr skip/tower=0.311), h1=0.756 (corr skip/tower=0.209), h2=0.726 (corr skip/tower=0.207).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6025, long_above 0.5213, short_below 0.4799, median 0.4987. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.54% | +2.68 | +2.44% | 258 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.31% .. +4.12%) | -0.48% | -1.11 | | |

The random null enters at the strategy's rate (0.0226 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 78% of its seeds on net return, 75% on net Sharpe and 78% on gross return.
