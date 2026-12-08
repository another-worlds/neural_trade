# Evaluation report - dev split - run `20261208T171133Z-e316be94-88cba541-probe__f-10__s11-dfcfc2`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8722 | 9764 | 10416 |
| n_eff of the scored moves (n scored // bars ahead) | 872 | 650 | 520 |
| true up-rate | 0.5070 | 0.5086 | 0.5081 |
| calls up (predicted up-rate) | 0.5386 | 0.5698 | 0.5027 |
| accuracy | 0.5084 | 0.5055 | 0.5036 |
| balanced accuracy | 0.5078 | 0.5043 | 0.5036 |
| precision (up) | 0.5143 | 0.5124 | 0.5117 |
| recall / sensitivity (up) | 0.5464 | 0.5741 | 0.5062 |
| specificity (down) | 0.4693 | 0.4346 | 0.5010 |
| F1 (up) | 0.5298 | 0.5415 | 0.5089 |
| MCC | 0.0157 | 0.0087 | 0.0072 |
| AUC | 0.5065 | 0.5005 | 0.5093 |
| AUC unmasked (every bar that moved, no deadband) | 0.5101 | 0.5051 | 0.5143 |
| Brier | 0.2502 | 0.2507 | 0.2503 |
| ECE (positive class) | 0.0103 | 0.0161 | 0.0184 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0070 | 0.0086 | 0.0081 |
| TP / FP / TN / FN | 2416 / 2282 / 2018 / 2006 | 2851 / 2713 / 2085 / 2115 | 2679 / 2557 / 2567 / 2613 |
| Gaussian readout: calls up | 0.6125 | 0.7779 | 0.6866 |
| Gaussian readout: MCC | 0.0144 | 0.0420 | 0.0668 |
| Gaussian readout: AUC | 0.5065 | 0.5182 | 0.5324 |
| Gaussian readout: Brier | 0.2502 | 0.2496 | 0.2493 |
| Gaussian readout: ECE | 0.0069 | 0.0053 | 0.0194 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 135.47 | 165.79 | 192.06 |
| RMSE ($), raw heads | 135.99 | 166.30 | 193.00 |
| RMSE ($), zero prediction | 135.42 | 165.94 | 192.26 |
| MAE ($), served | 89.07 | 109.73 | 127.67 |
| MAE ($), raw heads | 89.88 | 110.85 | 128.83 |
| MAE ($), zero prediction | 89.01 | 109.73 | 127.90 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0007 | 0.0018 | 0.0021 |
| skill vs zero, raw heads | -0.0084 | -0.0043 | -0.0077 |
| EV, served | -0.0009 | 0.0016 | 0.0017 |
| EV, raw heads | -0.0079 | -0.0018 | -0.0070 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0021 | 0.0397 | 0.0419 |
| corr, Spearman, raw heads | -0.0066 | 0.0215 | 0.0508 |
| mean predicted ($), served | 2.04 | 4.35 | 2.69 |
| mean predicted ($), raw heads | 5.62 | 11.79 | 10.54 |
| mean realised ($) | 2.02 | 2.99 | 3.99 |
| share predicted up, raw heads | 0.6725 | 0.8129 | 0.7012 |
| share realised up | 0.5069 | 0.5083 | 0.5069 |
| shrink beta (served = beta x raw, fit on cal) | 0.3623 | 0.3691 | 0.2553 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 66.46 | 82.58 | 95.05 |
| CRPSS vs constant variance | 0.1467 | 0.1312 | 0.1376 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1689 | 0.1610 | 0.1581 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1659 | 0.1578 | 0.1544 |
| NLL | 6.1666 | 6.4056 | 6.5186 |
| PIT KS | 0.0896 | 0.1063 | 0.0899 |
| var / err^2 Spearman | 0.4260 | 0.4303 | 0.4391 |
| coverage of the 90% interval | 0.8844 | 0.8836 | 0.8867 |
| width of the 90% interval ($) | 371.38 | 448.82 | 519.87 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0109 | [-0.0436, 0.0278] | NOISE |
| h1 | -0.0222 | [-0.0553, 0.0242] | NOISE |
| h2 | 0.0333 | [-0.0105, 0.0837] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.362 / h1 0.369 / h2 0.255) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7217 | 0.7305 | 0.6089 |
| abs(d h1) <= abs(d h2) | 0.6356 | 0.4499 | 0.5888 |
| full chain h0 <= h1 <= h2 | 0.4132 | 0.2630 | 0.3286 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7204 | 0.7347 | 0.7187 | 0.5148 |
| expected if the two signs were independent | 0.5386 | 0.5800 | 0.5223 | 0.3328 |

- P(up) unanimity (all three horizons call the same side): 0.8542

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0157 vs 0.0153 (+0.0004): beats, noise (boot z +0.03) | 0.0087 vs 0.0020 (+0.0068): beats, noise (boot z +0.31) | 0.0072 vs 0.0027 (+0.0045): beats, noise (boot z +0.21) |
| logreg_lags | direction/auc | 0.5065 vs 0.5110 (-0.0045): does not beat, noise (boot z -0.79) | 0.5005 vs 0.5056 (-0.0051): does not beat, noise (boot z -0.72) | 0.5093 vs 0.5104 (-0.0010): does not beat, noise (boot z -0.15) |
| logreg_lags | direction/brier | 0.2502 vs 0.2501 (-0.0001): does not beat, noise (DM z -0.22) | 0.2507 vs 0.2504 (-0.0003): does not beat, noise (DM z -0.55) | 0.2503 vs 0.2501 (-0.0002): does not beat, noise (DM z -0.40) |
| logreg_lags | direction/ece_pos | 0.0103 vs 0.0165 (+0.0062): beats, noise (boot z +0.86) | 0.0161 vs 0.0189 (+0.0028): beats, noise (boot z +0.30) | 0.0184 vs 0.0169 (-0.0015): does not beat, noise (boot z -0.18) |
| logreg_lags | direction/acc | 0.5084 vs 0.5049 (+0.0034): beats, noise (DM z +0.35) | 0.5055 vs 0.4974 (+0.0081): beats, noise (DM z +0.59) | 0.5036 vs 0.4979 (+0.0058): beats, noise (DM z +0.45) |
| logreg_lags | direction/bal_acc | 0.5078 vs 0.5072 (+0.0006): beats, noise (boot z +0.07) | 0.5043 vs 0.5009 (+0.0034): beats, noise (boot z +0.32) | 0.5036 vs 0.5012 (+0.0024): beats, noise (boot z +0.23) |
| contrarian | direction/mcc | 0.0157 vs -0.0153 (+0.0311): beats, noise (boot z +1.10) | 0.0087 vs -0.0039 (+0.0127): beats, noise (boot z +0.40) | 0.0072 vs 0.0332 (-0.0260): does not beat, noise (boot z -0.71) |
| contrarian | direction/auc | 0.5065 vs 0.5057 (+0.0008): beats, noise (boot z +0.06) | 0.5005 vs 0.5250 (-0.0245): does not beat, noise (boot z -1.76) | 0.5093 vs 0.5464 (-0.0371): does not beat, significantly worse (boot z -2.28) |
| contrarian | direction/brier | 0.2502 vs 0.2503 (+0.0001): beats, noise (DM z +0.21) | 0.2507 vs 0.2501 (-0.0006): does not beat, noise (DM z -0.86) | 0.2503 vs 0.2495 (-0.0008): does not beat, noise (DM z -0.98) |
| contrarian | direction/ece_pos | 0.0103 vs 0.0263 (+0.0160): beats, noise (boot z +1.43) | 0.0161 vs 0.0259 (+0.0098): beats, noise (boot z +0.73) | 0.0184 vs 0.0223 (+0.0039): beats, noise (boot z +0.33) |
| contrarian | direction/acc | 0.5084 vs 0.4898 (+0.0186): beats, noise (DM z +1.07) | 0.5055 vs 0.4919 (+0.0136): beats, noise (DM z +0.66) | 0.5036 vs 0.5025 (+0.0012): beats, noise (DM z +0.05) |
| contrarian | direction/bal_acc | 0.5078 vs 0.4954 (+0.0125): beats, noise (boot z +1.03) | 0.5043 vs 0.4988 (+0.0055): beats, noise (boot z +0.40) | 0.5036 vs 0.5092 (-0.0056): does not beat, noise (boot z -0.37) |
| class_prior | direction/mcc | 0.0157 vs 0.0000 (+0.0157): beats, noise (boot z +0.66) | 0.0087 vs 0.0000 (+0.0087): beats, noise (boot z +0.33) | 0.0072 vs 0.0000 (+0.0072): beats, noise (boot z +0.25) |
| class_prior | direction/auc | 0.5065 vs 0.5000 (+0.0065): beats, noise (boot z +0.45) | 0.5005 vs 0.5000 (+0.0005): beats, noise (boot z +0.03) | 0.5093 vs 0.5000 (+0.0093): beats, noise (boot z +0.51) |
| class_prior | direction/brier | 0.2502 vs 0.2504 (+0.0001): beats, noise (DM z +0.23) | 0.2507 vs 0.2504 (-0.0003): does not beat, noise (DM z -0.31) | 0.2503 vs 0.2504 (+0.0001): beats, noise (DM z +0.11) |
| class_prior | direction/ece_pos | 0.0103 vs 0.0200 (+0.0097): beats, noise (boot z +0.88) | 0.0161 vs 0.0222 (+0.0061): beats, noise (boot z +0.45) | 0.0184 vs 0.0208 (+0.0024): beats, noise (boot z +0.20) |
| class_prior | direction/acc | 0.5084 vs 0.4930 (+0.0154): beats, noise (DM z +0.80) | 0.5055 vs 0.4914 (+0.0141): beats, noise (DM z +0.63) | 0.5036 vs 0.4919 (+0.0117): beats, noise (DM z +0.52) |
| class_prior | direction/bal_acc | 0.5078 vs 0.5000 (+0.0078): beats, noise (boot z +0.66) | 0.5043 vs 0.5000 (+0.0043): beats, noise (boot z +0.33) | 0.5036 vs 0.5000 (+0.0036): beats, noise (boot z +0.25) |
| zero_delta | delta/rmse | 135.47 vs 135.42 (-0.05, -0.04%): does not beat, noise (DM z -0.49) | 165.79 vs 165.94 (+0.15, +0.09%): beats, noise (DM z +0.72) | 192.06 vs 192.26 (+0.20, +0.10%): beats, noise (DM z +1.03) |
| zero_delta | delta/mae | 89.07 vs 89.01 (-0.06, -0.07%): does not beat, noise (DM z -0.63) | 109.73 vs 109.73 (-0.01, -0.01%): does not beat, noise (DM z -0.04) | 127.67 vs 127.90 (+0.22, +0.18%): beats, noise (DM z +1.32) |
| mean_delta | delta/rmse | 135.47 vs 135.62 (+0.15, +0.11%): beats, noise (DM z +0.95) | 165.79 vs 166.32 (+0.52, +0.32%): beats, noise (DM z +1.35) | 192.06 vs 192.83 (+0.77, +0.40%): beats, noise (DM z +1.65) |
| mean_delta | delta/mae | 89.07 vs 89.27 (+0.20, +0.22%): beats, noise (DM z +1.10) | 109.73 vs 110.16 (+0.42, +0.38%): beats, noise (DM z +1.24) | 127.67 vs 128.51 (+0.83, +0.65%): beats (DM z +1.99) |
| const_var | variance/crps | 66.46 vs 77.89 (+11.43, +14.67%): beats (DM z +25.78) | 82.58 vs 95.05 (+12.47, +13.12%): beats (DM z +21.79) | 95.05 vs 110.22 (+15.17, +13.76%): beats (DM z +18.15) |
| const_var | variance/nll | 6.1666 vs 6.4926 (+0.3259): beats (DM z +14.88) | 6.4056 vs 6.6849 (+0.2794): beats (DM z +15.33) | 6.5186 vs 6.8276 (+0.3090): beats (DM z +13.45) |
| const_var | variance/pit_ks | 0.0896 vs 0.1769 (+0.0873): beats (boot z +8.57) | 0.1063 vs 0.1816 (+0.0752): beats (boot z +5.73) | 0.0899 vs 0.1842 (+0.0943): beats (boot z +6.99) |
| const_var | variance/corr_var_err2_spearman | 0.4260 vs 0.0000 (+0.4260): beats (boot z +17.28) | 0.4303 vs 0.0000 (+0.4303): beats (boot z +16.27) | 0.4391 vs 0.0000 (+0.4391): beats (boot z +16.13) |
| rv_gauss | variance/crps | 66.46 vs 64.96 (-1.50, -2.30%): does not beat, significantly worse (DM z -7.29) | 82.58 vs 80.05 (-2.53, -3.16%): does not beat, significantly worse (DM z -7.41) | 95.05 vs 93.20 (-1.85, -1.98%): does not beat, significantly worse (DM z -4.44) |
| rv_gauss | variance/nll | 6.1666 vs 6.2000 (+0.0334): beats, noise (DM z +1.01) | 6.4056 vs 6.4130 (+0.0074): beats, noise (DM z +0.19) | 6.5186 vs 6.5606 (+0.0420): beats, noise (DM z +1.07) |
| rv_gauss | variance/pit_ks | 0.0896 vs 0.0302 (-0.0594): does not beat, significantly worse (boot z -6.61) | 0.1063 vs 0.0311 (-0.0753): does not beat, significantly worse (boot z -6.30) | 0.0899 vs 0.0315 (-0.0584): does not beat, significantly worse (boot z -4.60) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4260 vs 0.4373 (-0.0113): does not beat, noise (boot z -1.67) | 0.4303 vs 0.4324 (-0.0022): does not beat, noise (boot z -0.29) | 0.4391 vs 0.4403 (-0.0013): does not beat, noise (boot z -0.14) |
| har | variance/crps | 66.46 vs 64.73 (-1.73, -2.67%): does not beat, significantly worse (DM z -8.42) | 82.58 vs 79.75 (-2.83, -3.54%): does not beat, significantly worse (DM z -8.59) | 95.05 vs 92.80 (-2.25, -2.43%): does not beat, significantly worse (DM z -5.63) |
| har | variance/nll | 6.1666 vs 6.2137 (+0.0471): beats, noise (DM z +1.03) | 6.4056 vs 6.3909 (-0.0147): does not beat, noise (DM z -0.33) | 6.5186 vs 6.5158 (-0.0028): does not beat, noise (DM z -0.08) |
| har | variance/pit_ks | 0.0896 vs 0.0263 (-0.0633): does not beat, significantly worse (boot z -6.98) | 0.1063 vs 0.0250 (-0.0813): does not beat, significantly worse (boot z -6.82) | 0.0899 vs 0.0237 (-0.0662): does not beat, significantly worse (boot z -5.23) |
| har | variance/corr_var_err2_spearman | 0.4260 vs 0.4461 (-0.0200): does not beat, significantly worse (boot z -2.60) | 0.4303 vs 0.4420 (-0.0117): does not beat, noise (boot z -1.52) | 0.4391 vs 0.4482 (-0.0091): does not beat, noise (boot z -1.02) |

## Backtest (costs included)

- n_trades: 460
- total_return: -0.0406
- sharpe_net: -5.7474
- sharpe_gross: -5.7474
- sortino: -7.8341
- max_drawdown: 0.0472
- hit_rate: 0.5348
- hit_rate_gross: 0.5348
- profit_factor: 0.8786
- avg_hold_bars: 11.9696
- exposure: 0.3708
- turnover: 909.3400
- fees_paid: 0.0000
- traded_notional: 9093596.8758
- breakeven_cost_bps: -0.8926
- gross_edge_per_trade_bps: -0.8804
- costs_paid: 0.0000
- gross_pnl: -405.8630
- net_pnl: -405.8630

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 23.1356, indicator 113.2448 (clip 20).
Clipped steps over the run: main 1.0000, indicator 2.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 19.4467 / 5.2975 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3734.0000 / 3951.0000 / 4095.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3703 / 2.4228 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3738.0000 / 3962.0000 / 4101.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.3643 / 1.0381 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3679.0000 / 3939.0000 / 4131.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.8511 / 6.6335 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4462.0000 / 4728.0000 / 4913.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 5.0441 / 4.5579 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3735.0000 / 3944.0000 / 4114.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 23.1356 / 108.5648 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3669.0000 / 3941.0000 / 4071.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 11.2148 / 16.2229 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3812.0000 / 4077.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.7491 / 113.2448 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3679.0000 / 3970.0000 / 4144.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.961 (corr skip/tower=0.399), h1=0.924 (corr skip/tower=0.439), h2=0.943 (corr skip/tower=0.375).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-02T08:58:00 .. 2026-01-12T16:28:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3794, long_above 0.5283, short_below 0.4721, median 0.5054. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -4.06% | -5.75 | +4.72% | 460 |
| buy and hold | +3.26% | +3.52 | +5.66% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.91% .. +5.68%) | +0.17% | +0.33 | | |

The random null enters at the strategy's rate (0.0492 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 11% of its seeds on net return, 13% on net Sharpe and 11% on gross return.
