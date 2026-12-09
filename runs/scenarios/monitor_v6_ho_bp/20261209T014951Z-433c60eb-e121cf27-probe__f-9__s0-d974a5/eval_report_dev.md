# Evaluation report - dev split - run `20261209T014951Z-433c60eb-e121cf27-probe__f-9__s0-d974a5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10777 | 11541 | 11943 |
| n_eff of the scored moves (n scored // bars ahead) | 1077 | 769 | 597 |
| true up-rate | 0.4981 | 0.5011 | 0.5020 |
| calls up (predicted up-rate) | 0.7338 | 0.7823 | 0.7932 |
| accuracy | 0.5197 | 0.5182 | 0.5150 |
| balanced accuracy | 0.5206 | 0.5175 | 0.5139 |
| precision (up) | 0.5121 | 0.5123 | 0.5107 |
| recall / sensitivity (up) | 0.7545 | 0.7998 | 0.8070 |
| specificity (down) | 0.2867 | 0.2353 | 0.2207 |
| F1 (up) | 0.6101 | 0.6245 | 0.6255 |
| MCC | 0.0466 | 0.0425 | 0.0343 |
| AUC | 0.5381 | 0.5388 | 0.5362 |
| AUC unmasked (every bar that moved, no deadband) | 0.5341 | 0.5365 | 0.5340 |
| Brier | 0.2493 | 0.2493 | 0.2493 |
| ECE (positive class) | 0.0086 | 0.0103 | 0.0101 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0019 | 0.0011 | 0.0020 |
| TP / FP / TN / FN | 4050 / 3858 / 1551 / 1318 | 4625 / 4403 / 1355 / 1158 | 4838 / 4635 / 1313 / 1157 |
| Gaussian readout: calls up | 0.5739 | 0.6662 | 0.6940 |
| Gaussian readout: MCC | 0.0444 | 0.0353 | 0.0502 |
| Gaussian readout: AUC | 0.5314 | 0.5284 | 0.5300 |
| Gaussian readout: Brier | 0.2498 | 0.2498 | 0.2497 |
| Gaussian readout: ECE | 0.0188 | 0.0135 | 0.0177 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.40 | 177.10 | 203.65 |
| RMSE ($), raw heads | 145.52 | 178.27 | 205.85 |
| RMSE ($), zero prediction | 145.45 | 177.09 | 203.56 |
| MAE ($), served | 98.22 | 119.85 | 137.88 |
| MAE ($), raw heads | 98.15 | 120.15 | 138.48 |
| MAE ($), zero prediction | 98.27 | 119.90 | 137.99 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0006 | -0.0001 | -0.0009 |
| skill vs zero, raw heads | -0.0010 | -0.0133 | -0.0226 |
| EV, served | 0.0006 | -0.0000 | -0.0007 |
| EV, raw heads | 0.0001 | -0.0107 | -0.0181 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0469 | 0.0019 | -0.0163 |
| corr, Spearman, raw heads | 0.0501 | 0.0342 | 0.0372 |
| mean predicted ($), served | 0.30 | 0.58 | 1.38 |
| mean predicted ($), raw heads | 3.68 | 7.20 | 11.27 |
| mean realised ($) | -1.38 | -2.11 | -2.81 |
| share predicted up, raw heads | 0.5595 | 0.6571 | 0.6791 |
| share realised up | 0.5010 | 0.5003 | 0.5092 |
| shrink beta (served = beta x raw, fit on cal) | 0.0804 | 0.0799 | 0.1228 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 72.23 | 88.32 | 101.71 |
| CRPSS vs constant variance | 0.0453 | 0.0408 | 0.0420 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0495 | 0.0460 | 0.0445 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0439 | 0.0401 | 0.0380 |
| NLL | 6.2787 | 6.5035 | 6.6683 |
| PIT KS | 0.0509 | 0.0554 | 0.0514 |
| var / err^2 Spearman | 0.3668 | 0.3478 | 0.3375 |
| coverage of the 90% interval | 0.9100 | 0.9105 | 0.9055 |
| width of the 90% interval ($) | 459.66 | 565.60 | 653.66 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0356 | [0.0024, 0.0683] | WORKS |
| h1 | 0.0422 | [-0.0023, 0.0845] | NOISE |
| h2 | 0.0447 | [0.0020, 0.0918] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.080 / h1 0.080 / h2 0.123) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7220 | 0.7204 | 0.5938 |
| abs(d h1) <= abs(d h2) | 0.6785 | 0.8034 | 0.5682 |
| full chain h0 <= h1 <= h2 | 0.4658 | 0.5634 | 0.3015 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6378 | 0.6750 | 0.7317 | 0.4847 |
| expected if the two signs were independent | 0.5305 | 0.5940 | 0.6091 | 0.3834 |

- P(up) unanimity (all three horizons call the same side): 0.8991

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0466 vs 0.0500 (-0.0034): does not beat, noise (boot z -0.45) | 0.0425 vs 0.0579 (-0.0154): does not beat, noise (boot z -1.35) | 0.0343 vs 0.0419 (-0.0076): does not beat, noise (boot z -0.70) |
| logreg_lags | direction/auc | 0.5381 vs 0.5361 (+0.0020): beats, noise (boot z +0.81) | 0.5388 vs 0.5365 (+0.0023): beats, noise (boot z +0.55) | 0.5362 vs 0.5335 (+0.0026): beats, noise (boot z +1.02) |
| logreg_lags | direction/brier | 0.2493 vs 0.2491 (-0.0002): does not beat, noise (DM z -0.39) | 0.2493 vs 0.2492 (-0.0001): does not beat, noise (DM z -0.18) | 0.2493 vs 0.2493 (+0.0001): beats, noise (DM z +0.11) |
| logreg_lags | direction/ece_pos | 0.0086 vs 0.0101 (+0.0014): beats, noise (boot z +0.26) | 0.0103 vs 0.0122 (+0.0019): beats, noise (boot z +0.48) | 0.0101 vs 0.0123 (+0.0022): beats, noise (boot z +0.35) |
| logreg_lags | direction/acc | 0.5197 vs 0.5234 (-0.0037): does not beat, noise (DM z -0.85) | 0.5182 vs 0.5270 (-0.0088): does not beat, noise (DM z -1.71) | 0.5150 vs 0.5201 (-0.0051): does not beat, noise (DM z -0.87) |
| logreg_lags | direction/bal_acc | 0.5206 vs 0.5240 (-0.0034): does not beat, noise (boot z -0.94) | 0.5175 vs 0.5266 (-0.0090): does not beat, noise (boot z -1.77) | 0.5139 vs 0.5194 (-0.0055): does not beat, noise (boot z -1.09) |
| contrarian | direction/mcc | 0.0466 vs 0.0299 (+0.0167): beats, noise (boot z +0.87) | 0.0425 vs 0.0222 (+0.0203): beats, noise (boot z +0.98) | 0.0343 vs 0.0443 (-0.0101): does not beat, noise (boot z -0.52) |
| contrarian | direction/auc | 0.5381 vs 0.5276 (+0.0106): beats, noise (boot z +0.93) | 0.5388 vs 0.5331 (+0.0057): beats, noise (boot z +0.54) | 0.5362 vs 0.5318 (+0.0044): beats, noise (boot z +0.49) |
| contrarian | direction/brier | 0.2493 vs 0.2497 (+0.0004): beats, noise (DM z +1.18) | 0.2493 vs 0.2494 (+0.0001): beats, noise (DM z +0.33) | 0.2493 vs 0.2491 (-0.0001): does not beat, noise (DM z -0.23) |
| contrarian | direction/ece_pos | 0.0086 vs 0.0120 (+0.0034): beats, noise (boot z +0.49) | 0.0103 vs 0.0155 (+0.0052): beats, noise (boot z +0.62) | 0.0101 vs 0.0156 (+0.0055): beats, noise (boot z +0.94) |
| contrarian | direction/acc | 0.5197 vs 0.5121 (+0.0076): beats, noise (DM z +0.89) | 0.5182 vs 0.5098 (+0.0083): beats, noise (DM z +1.03) | 0.5150 vs 0.5206 (-0.0055): does not beat, noise (DM z -0.70) |
| contrarian | direction/bal_acc | 0.5206 vs 0.5130 (+0.0076): beats, noise (boot z +0.89) | 0.5175 vs 0.5092 (+0.0083): beats, noise (boot z +0.98) | 0.5139 vs 0.5196 (-0.0058): does not beat, noise (boot z -0.71) |
| class_prior | direction/mcc | 0.0466 vs 0.0000 (+0.0466): beats (boot z +2.41) | 0.0425 vs 0.0000 (+0.0425): beats, noise (boot z +1.70) | 0.0343 vs 0.0000 (+0.0343): beats, noise (boot z +1.34) |
| class_prior | direction/auc | 0.5381 vs 0.5000 (+0.0381): beats (boot z +3.02) | 0.5388 vs 0.5000 (+0.0388): beats (boot z +2.43) | 0.5362 vs 0.5000 (+0.0362): beats (boot z +2.10) |
| class_prior | direction/brier | 0.2493 vs 0.2501 (+0.0008): beats (DM z +2.49) | 0.2493 vs 0.2502 (+0.0009): beats, noise (DM z +1.95) | 0.2493 vs 0.2502 (+0.0009): beats, noise (DM z +1.71) |
| class_prior | direction/ece_pos | 0.0086 vs 0.0107 (+0.0021): beats, noise (boot z +0.29) | 0.0103 vs 0.0127 (+0.0024): beats, noise (boot z +0.34) | 0.0101 vs 0.0126 (+0.0025): beats, noise (boot z +0.40) |
| class_prior | direction/acc | 0.5197 vs 0.4981 (+0.0216): beats (DM z +2.04) | 0.5182 vs 0.5011 (+0.0171): beats, noise (DM z +1.48) | 0.5150 vs 0.5020 (+0.0131): beats, noise (DM z +1.14) |
| class_prior | direction/bal_acc | 0.5206 vs 0.5000 (+0.0206): beats (boot z +2.42) | 0.5175 vs 0.5000 (+0.0175): beats, noise (boot z +1.71) | 0.5139 vs 0.5000 (+0.0139): beats, noise (boot z +1.35) |
| zero_delta | delta/rmse | 145.40 vs 145.45 (+0.04, +0.03%): beats, noise (DM z +1.44) | 177.10 vs 177.09 (-0.01, -0.01%): does not beat, noise (DM z -0.21) | 203.65 vs 203.56 (-0.09, -0.05%): does not beat, noise (DM z -0.69) |
| zero_delta | delta/mae | 98.22 vs 98.27 (+0.06, +0.06%): beats (DM z +2.75) | 119.85 vs 119.90 (+0.06, +0.05%): beats, noise (DM z +1.63) | 137.88 vs 137.99 (+0.11, +0.08%): beats, noise (DM z +1.32) |
| mean_delta | delta/rmse | 145.40 vs 145.46 (+0.05, +0.04%): beats, noise (DM z +1.82) | 177.10 vs 177.11 (+0.01, +0.00%): beats, noise (DM z +0.15) | 203.65 vs 203.59 (-0.06, -0.03%): does not beat, noise (DM z -0.52) |
| mean_delta | delta/mae | 98.22 vs 98.27 (+0.06, +0.06%): beats (DM z +2.63) | 119.85 vs 119.91 (+0.06, +0.05%): beats, noise (DM z +1.75) | 137.88 vs 137.97 (+0.09, +0.07%): beats, noise (DM z +1.23) |
| const_var | variance/crps | 72.23 vs 75.66 (+3.43, +4.53%): beats (DM z +12.25) | 88.32 vs 92.07 (+3.75, +4.08%): beats (DM z +9.28) | 101.71 vs 106.16 (+4.45, +4.20%): beats (DM z +8.11) |
| const_var | variance/nll | 6.2787 vs 6.4033 (+0.1246): beats (DM z +6.18) | 6.5035 vs 6.6017 (+0.0982): beats (DM z +3.27) | 6.6683 vs 6.7425 (+0.0742): beats, noise (DM z +1.72) |
| const_var | variance/pit_ks | 0.0509 vs 0.0921 (+0.0412): beats (boot z +6.88) | 0.0554 vs 0.0974 (+0.0420): beats (boot z +6.63) | 0.0514 vs 0.0982 (+0.0469): beats (boot z +7.25) |
| const_var | variance/corr_var_err2_spearman | 0.3668 vs 0.0000 (+0.3668): beats (boot z +15.45) | 0.3478 vs 0.0000 (+0.3478): beats (boot z +14.21) | 0.3375 vs 0.0000 (+0.3375): beats (boot z +13.12) |
| rv_gauss | variance/crps | 72.23 vs 72.34 (+0.11, +0.15%): beats, noise (DM z +0.72) | 88.32 vs 88.38 (+0.07, +0.07%): beats, noise (DM z +0.29) | 101.71 vs 102.13 (+0.42, +0.41%): beats, noise (DM z +1.48) |
| rv_gauss | variance/nll | 6.2787 vs 6.3593 (+0.0806): beats (DM z +2.87) | 6.5035 vs 6.6013 (+0.0979): beats (DM z +2.20) | 6.6683 vs 6.7809 (+0.1126): beats (DM z +2.03) |
| rv_gauss | variance/pit_ks | 0.0509 vs 0.0202 (-0.0307): does not beat, significantly worse (boot z -7.63) | 0.0554 vs 0.0189 (-0.0366): does not beat, significantly worse (boot z -6.18) | 0.0514 vs 0.0205 (-0.0309): does not beat, significantly worse (boot z -4.09) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3668 vs 0.3428 (+0.0241): beats (boot z +3.04) | 0.3478 vs 0.3201 (+0.0277): beats (boot z +2.75) | 0.3375 vs 0.3006 (+0.0369): beats (boot z +3.39) |
| har | variance/crps | 72.23 vs 71.92 (-0.32, -0.44%): does not beat, significantly worse (DM z -2.51) | 88.32 vs 87.84 (-0.48, -0.54%): does not beat, significantly worse (DM z -2.70) | 101.71 vs 101.44 (-0.27, -0.26%): does not beat, noise (DM z -1.15) |
| har | variance/nll | 6.2787 vs 6.2999 (+0.0212): beats, noise (DM z +1.15) | 6.5035 vs 6.5269 (+0.0234): beats, noise (DM z +0.70) | 6.6683 vs 6.6951 (+0.0268): beats, noise (DM z +0.60) |
| har | variance/pit_ks | 0.0509 vs 0.0292 (-0.0217): does not beat, significantly worse (boot z -7.35) | 0.0554 vs 0.0309 (-0.0246): does not beat, significantly worse (boot z -5.91) | 0.0514 vs 0.0320 (-0.0194): does not beat, significantly worse (boot z -4.33) |
| har | variance/corr_var_err2_spearman | 0.3668 vs 0.3593 (+0.0075): beats, noise (boot z +1.03) | 0.3478 vs 0.3402 (+0.0075): beats, noise (boot z +0.78) | 0.3375 vs 0.3245 (+0.0130): beats, noise (boot z +1.21) |

## Backtest (costs included)

- n_trades: 322
- total_return: 0.0521
- sharpe_net: 5.0958
- sharpe_gross: 5.0958
- sortino: 6.9122
- max_drawdown: 0.0715
- hit_rate: 0.5901
- hit_rate_gross: 0.5901
- profit_factor: 1.1258
- avg_hold_bars: 11.4193
- exposure: 0.2476
- turnover: 660.1197
- fees_paid: 0.0000
- traded_notional: 6601401.0499
- breakeven_cost_bps: 1.5790
- gross_edge_per_trade_bps: 1.6393
- costs_paid: 0.0000
- gross_pnl: 521.1769
- net_pnl: 521.1769

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 32.0069, indicator 86.6891 (clip 20).
Clipped steps over the run: main 7.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3888 / 7.2576 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3113.0000 / 3419.0000 / 3605.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.8762 / 1.3763 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3130.0000 / 3413.0000 / 3629.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.1327 / 16.9050 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3072.0000 / 3374.0000 / 3564.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.3905 / 10.6494 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3751.0000 / 4079.0000 / 4273.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.4433 / 14.7005 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3098.0000 / 3449.0000 / 3600.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 32.0069 / 63.2144 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3057.0000 / 3440.0000 / 3650.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.9225 / 86.6891 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3200.0000 / 3586.0000 / 3800.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 28.0848 / 86.1910 | 4.0000 / 2.0000 | 9.3% / 4.7% | 0.0000 | 3104.0000 / 3391.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.959 (corr skip/tower=0.425), h1=0.925 (corr skip/tower=0.617), h2=0.913 (corr skip/tower=0.466).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-17T18:47:00 .. 2026-02-28T02:17:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.069, long_above 0.5307, short_below 0.4816, median 0.5081. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.21% | +5.10 | +7.15% | 322 |
| buy and hold | -2.97% | -1.73 | +8.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.81% .. +5.78%) | -0.67% | -0.91 | | |

The random null enters at the strategy's rate (0.0288 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 93% of its seeds on net return, 84% on net Sharpe and 93% on gross return.
