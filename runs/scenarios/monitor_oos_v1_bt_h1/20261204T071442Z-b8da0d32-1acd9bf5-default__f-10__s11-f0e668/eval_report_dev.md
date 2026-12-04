# Evaluation report - dev split - run `20261204T071442Z-b8da0d32-1acd9bf5-default__f-10__s11-f0e668`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8722 | 9764 | 10416 |
| n_eff of the scored moves (n scored // bars ahead) | 872 | 650 | 520 |
| true up-rate | 0.5070 | 0.5086 | 0.5081 |
| calls up (predicted up-rate) | 0.5408 | 0.5581 | 0.5029 |
| accuracy | 0.5083 | 0.5060 | 0.5054 |
| balanced accuracy | 0.5077 | 0.5050 | 0.5053 |
| precision (up) | 0.5141 | 0.5131 | 0.5134 |
| recall / sensitivity (up) | 0.5484 | 0.5630 | 0.5081 |
| specificity (down) | 0.4670 | 0.4471 | 0.5025 |
| F1 (up) | 0.5307 | 0.5369 | 0.5107 |
| MCC | 0.0154 | 0.0102 | 0.0107 |
| AUC | 0.5071 | 0.5021 | 0.5105 |
| AUC unmasked (every bar that moved, no deadband) | 0.5107 | 0.5064 | 0.5153 |
| Brier | 0.2502 | 0.2506 | 0.2502 |
| ECE (positive class) | 0.0106 | 0.0149 | 0.0163 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0070 | 0.0086 | 0.0081 |
| TP / FP / TN / FN | 2425 / 2292 / 2008 / 1997 | 2796 / 2653 / 2145 / 2170 | 2689 / 2549 / 2575 / 2603 |
| Gaussian readout: calls up | 0.5535 | 0.6920 | 0.6517 |
| Gaussian readout: MCC | -0.0004 | 0.0636 | 0.0719 |
| Gaussian readout: AUC | 0.5079 | 0.5324 | 0.5374 |
| Gaussian readout: Brier | 0.2502 | 0.2492 | 0.2491 |
| Gaussian readout: ECE | 0.0174 | 0.0185 | 0.0243 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 135.45 | 165.59 | 191.95 |
| RMSE ($), raw heads | 135.79 | 165.59 | 192.38 |
| RMSE ($), zero prediction | 135.42 | 165.94 | 192.26 |
| MAE ($), served | 89.07 | 109.55 | 127.61 |
| MAE ($), raw heads | 89.57 | 109.90 | 128.04 |
| MAE ($), zero prediction | 89.01 | 109.73 | 127.90 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0005 | 0.0042 | 0.0032 |
| skill vs zero, raw heads | -0.0054 | 0.0042 | -0.0013 |
| EV, served | -0.0007 | 0.0039 | 0.0029 |
| EV, raw heads | -0.0055 | 0.0043 | -0.0016 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0123 | 0.0702 | 0.0602 |
| corr, Spearman, raw heads | -0.0051 | 0.0480 | 0.0641 |
| mean predicted ($), served | 1.77 | 2.58 | 1.39 |
| mean predicted ($), raw heads | 3.74 | 6.40 | 5.45 |
| mean realised ($) | 2.02 | 2.99 | 3.99 |
| share predicted up, raw heads | 0.6192 | 0.7199 | 0.6612 |
| share realised up | 0.5069 | 0.5083 | 0.5069 |
| shrink beta (served = beta x raw, fit on cal) | 0.4722 | 0.4027 | 0.2543 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 66.48 | 82.64 | 95.01 |
| CRPSS vs constant variance | 0.1465 | 0.1306 | 0.1380 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1689 | 0.1610 | 0.1581 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1659 | 0.1578 | 0.1544 |
| NLL | 6.1663 | 6.4084 | 6.5191 |
| PIT KS | 0.0895 | 0.1052 | 0.0887 |
| var / err^2 Spearman | 0.4288 | 0.4321 | 0.4408 |
| coverage of the 90% interval | 0.8841 | 0.8831 | 0.8873 |
| width of the 90% interval ($) | 371.85 | 448.23 | 520.81 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0087 | [-0.0407, 0.0290] | NOISE |
| h1 | -0.0152 | [-0.0502, 0.0299] | NOISE |
| h2 | 0.0304 | [-0.0131, 0.0801] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.472 / h1 0.403 / h2 0.254) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6329 | 0.5707 | 0.6089 |
| abs(d h1) <= abs(d h2) | 0.6546 | 0.4607 | 0.5888 |
| full chain h0 <= h1 <= h2 | 0.3590 | 0.1921 | 0.3286 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7453 | 0.7165 | 0.7154 | 0.4978 |
| expected if the two signs were independent | 0.5272 | 0.5507 | 0.5179 | 0.3064 |

- P(up) unanimity (all three horizons call the same side): 0.8589

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0154 vs 0.0153 (+0.0002): beats, noise (boot z +0.01) | 0.0102 vs 0.0020 (+0.0082): beats, noise (boot z +0.38) | 0.0107 vs 0.0027 (+0.0080): beats, noise (boot z +0.38) |
| logreg_lags | direction/auc | 0.5071 vs 0.5110 (-0.0039): does not beat, noise (boot z -0.67) | 0.5021 vs 0.5056 (-0.0035): does not beat, noise (boot z -0.50) | 0.5105 vs 0.5104 (+0.0002): beats, noise (boot z +0.02) |
| logreg_lags | direction/brier | 0.2502 vs 0.2501 (-0.0000): does not beat, noise (DM z -0.11) | 0.2506 vs 0.2504 (-0.0002): does not beat, noise (DM z -0.41) | 0.2502 vs 0.2501 (-0.0001): does not beat, noise (DM z -0.28) |
| logreg_lags | direction/ece_pos | 0.0106 vs 0.0165 (+0.0060): beats, noise (boot z +0.82) | 0.0149 vs 0.0189 (+0.0040): beats, noise (boot z +0.45) | 0.0163 vs 0.0169 (+0.0006): beats, noise (boot z +0.08) |
| logreg_lags | direction/acc | 0.5083 vs 0.5049 (+0.0033): beats, noise (DM z +0.33) | 0.5060 vs 0.4974 (+0.0086): beats, noise (DM z +0.65) | 0.5054 vs 0.4979 (+0.0075): beats, noise (DM z +0.59) |
| logreg_lags | direction/bal_acc | 0.5077 vs 0.5072 (+0.0005): beats, noise (boot z +0.06) | 0.5050 vs 0.5009 (+0.0041): beats, noise (boot z +0.39) | 0.5053 vs 0.5012 (+0.0041): beats, noise (boot z +0.39) |
| contrarian | direction/mcc | 0.0154 vs -0.0153 (+0.0308): beats, noise (boot z +1.08) | 0.0102 vs -0.0039 (+0.0141): beats, noise (boot z +0.44) | 0.0107 vs 0.0332 (-0.0226): does not beat, noise (boot z -0.62) |
| contrarian | direction/auc | 0.5071 vs 0.5057 (+0.0014): beats, noise (boot z +0.11) | 0.5021 vs 0.5250 (-0.0229): does not beat, noise (boot z -1.65) | 0.5105 vs 0.5464 (-0.0359): does not beat, significantly worse (boot z -2.20) |
| contrarian | direction/brier | 0.2502 vs 0.2503 (+0.0002): beats, noise (DM z +0.27) | 0.2506 vs 0.2501 (-0.0006): does not beat, noise (DM z -0.79) | 0.2502 vs 0.2495 (-0.0007): does not beat, noise (DM z -0.91) |
| contrarian | direction/ece_pos | 0.0106 vs 0.0263 (+0.0157): beats, noise (boot z +1.40) | 0.0149 vs 0.0259 (+0.0110): beats, noise (boot z +0.85) | 0.0163 vs 0.0223 (+0.0061): beats, noise (boot z +0.54) |
| contrarian | direction/acc | 0.5083 vs 0.4898 (+0.0185): beats, noise (DM z +1.06) | 0.5060 vs 0.4919 (+0.0141): beats, noise (DM z +0.69) | 0.5054 vs 0.5025 (+0.0029): beats, noise (DM z +0.13) |
| contrarian | direction/bal_acc | 0.5077 vs 0.4954 (+0.0123): beats, noise (boot z +1.01) | 0.5050 vs 0.4988 (+0.0062): beats, noise (boot z +0.45) | 0.5053 vs 0.5092 (-0.0039): does not beat, noise (boot z -0.25) |
| class_prior | direction/mcc | 0.0154 vs 0.0000 (+0.0154): beats, noise (boot z +0.65) | 0.0102 vs 0.0000 (+0.0102): beats, noise (boot z +0.38) | 0.0107 vs 0.0000 (+0.0107): beats, noise (boot z +0.37) |
| class_prior | direction/auc | 0.5071 vs 0.5000 (+0.0071): beats, noise (boot z +0.49) | 0.5021 vs 0.5000 (+0.0021): beats, noise (boot z +0.12) | 0.5105 vs 0.5000 (+0.0105): beats, noise (boot z +0.58) |
| class_prior | direction/brier | 0.2502 vs 0.2504 (+0.0002): beats, noise (DM z +0.28) | 0.2506 vs 0.2504 (-0.0002): does not beat, noise (DM z -0.23) | 0.2502 vs 0.2504 (+0.0002): beats, noise (DM z +0.19) |
| class_prior | direction/ece_pos | 0.0106 vs 0.0200 (+0.0094): beats, noise (boot z +0.86) | 0.0149 vs 0.0222 (+0.0073): beats, noise (boot z +0.57) | 0.0163 vs 0.0208 (+0.0045): beats, noise (boot z +0.39) |
| class_prior | direction/acc | 0.5083 vs 0.4930 (+0.0152): beats, noise (DM z +0.80) | 0.5060 vs 0.4914 (+0.0146): beats, noise (DM z +0.66) | 0.5054 vs 0.4919 (+0.0134): beats, noise (DM z +0.59) |
| class_prior | direction/bal_acc | 0.5077 vs 0.5000 (+0.0077): beats, noise (boot z +0.65) | 0.5050 vs 0.5000 (+0.0050): beats, noise (boot z +0.38) | 0.5053 vs 0.5000 (+0.0053): beats, noise (boot z +0.37) |
| zero_delta | delta/rmse | 135.45 vs 135.42 (-0.03, -0.02%): does not beat, noise (DM z -0.23) | 165.59 vs 165.94 (+0.35, +0.21%): beats, noise (DM z +1.58) | 191.95 vs 192.26 (+0.30, +0.16%): beats, noise (DM z +1.56) |
| zero_delta | delta/mae | 89.07 vs 89.01 (-0.06, -0.06%): does not beat, noise (DM z -0.49) | 109.55 vs 109.73 (+0.18, +0.17%): beats, noise (DM z +1.23) | 127.61 vs 127.90 (+0.29, +0.23%): beats, noise (DM z +1.92) |
| mean_delta | delta/rmse | 135.45 vs 135.62 (+0.17, +0.13%): beats, noise (DM z +0.97) | 165.59 vs 166.32 (+0.72, +0.43%): beats, noise (DM z +1.92) | 191.95 vs 192.83 (+0.87, +0.45%): beats (DM z +1.96) |
| mean_delta | delta/mae | 89.07 vs 89.27 (+0.20, +0.23%): beats, noise (DM z +1.08) | 109.55 vs 110.16 (+0.61, +0.55%): beats (DM z +2.02) | 127.61 vs 128.51 (+0.90, +0.70%): beats (DM z +2.35) |
| const_var | variance/crps | 66.48 vs 77.89 (+11.41, +14.65%): beats (DM z +25.65) | 82.64 vs 95.05 (+12.41, +13.06%): beats (DM z +22.22) | 95.01 vs 110.22 (+15.21, +13.80%): beats (DM z +18.43) |
| const_var | variance/nll | 6.1663 vs 6.4926 (+0.3263): beats (DM z +15.36) | 6.4084 vs 6.6849 (+0.2766): beats (DM z +15.87) | 6.5191 vs 6.8276 (+0.3085): beats (DM z +13.53) |
| const_var | variance/pit_ks | 0.0895 vs 0.1769 (+0.0874): beats (boot z +8.73) | 0.1052 vs 0.1816 (+0.0763): beats (boot z +6.21) | 0.0887 vs 0.1842 (+0.0955): beats (boot z +7.84) |
| const_var | variance/corr_var_err2_spearman | 0.4288 vs 0.0000 (+0.4288): beats (boot z +17.43) | 0.4321 vs 0.0000 (+0.4321): beats (boot z +16.46) | 0.4408 vs 0.0000 (+0.4408): beats (boot z +16.33) |
| rv_gauss | variance/crps | 66.48 vs 64.96 (-1.52, -2.34%): does not beat, significantly worse (DM z -7.20) | 82.64 vs 80.05 (-2.59, -3.23%): does not beat, significantly worse (DM z -7.29) | 95.01 vs 93.20 (-1.81, -1.94%): does not beat, significantly worse (DM z -4.28) |
| rv_gauss | variance/nll | 6.1663 vs 6.2000 (+0.0338): beats, noise (DM z +1.00) | 6.4084 vs 6.4130 (+0.0046): beats, noise (DM z +0.12) | 6.5191 vs 6.5606 (+0.0415): beats, noise (DM z +1.05) |
| rv_gauss | variance/pit_ks | 0.0895 vs 0.0302 (-0.0593): does not beat, significantly worse (boot z -6.69) | 0.1052 vs 0.0311 (-0.0742): does not beat, significantly worse (boot z -6.55) | 0.0887 vs 0.0315 (-0.0572): does not beat, significantly worse (boot z -4.70) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4288 vs 0.4373 (-0.0085): does not beat, noise (boot z -1.30) | 0.4321 vs 0.4324 (-0.0003): does not beat, noise (boot z -0.04) | 0.4408 vs 0.4403 (+0.0004): beats, noise (boot z +0.05) |
| har | variance/crps | 66.48 vs 64.73 (-1.75, -2.70%): does not beat, significantly worse (DM z -8.28) | 82.64 vs 79.75 (-2.89, -3.62%): does not beat, significantly worse (DM z -8.42) | 95.01 vs 92.80 (-2.21, -2.39%): does not beat, significantly worse (DM z -5.47) |
| har | variance/nll | 6.1663 vs 6.2137 (+0.0474): beats, noise (DM z +1.02) | 6.4084 vs 6.3909 (-0.0175): does not beat, noise (DM z -0.38) | 6.5191 vs 6.5158 (-0.0033): does not beat, noise (DM z -0.09) |
| har | variance/pit_ks | 0.0895 vs 0.0263 (-0.0632): does not beat, significantly worse (boot z -7.08) | 0.1052 vs 0.0250 (-0.0802): does not beat, significantly worse (boot z -7.13) | 0.0887 vs 0.0237 (-0.0650): does not beat, significantly worse (boot z -5.43) |
| har | variance/corr_var_err2_spearman | 0.4288 vs 0.4461 (-0.0173): does not beat, significantly worse (boot z -2.30) | 0.4321 vs 0.4420 (-0.0099): does not beat, noise (boot z -1.30) | 0.4408 vs 0.4482 (-0.0074): does not beat, noise (boot z -0.83) |

## Backtest (costs included)

- n_trades: 458
- total_return: -0.0309
- sharpe_net: -4.3499
- sharpe_gross: -4.3499
- sortino: -5.9988
- max_drawdown: 0.0409
- hit_rate: 0.5284
- hit_rate_gross: 0.5284
- profit_factor: 0.9052
- avg_hold_bars: 11.9913
- exposure: 0.3699
- turnover: 909.2494
- fees_paid: 0.0000
- traded_notional: 9092665.9113
- breakeven_cost_bps: -0.6802
- gross_edge_per_trade_bps: -0.6660
- costs_paid: 0.0000
- gross_pnl: -309.2334
- net_pnl: -309.2334

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 48.7520, indicator 89.1365 (clip 20).
Clipped steps over the run: main 2.0000, indicator 2.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 19.4467 / 7.0589 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3734.0000 / 3951.0000 / 4095.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.2929 / 17.9712 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3738.0000 / 3962.0000 / 4101.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.6288 / 4.7796 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3679.0000 / 3939.0000 / 4131.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.2107 / 5.0493 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4462.0000 / 4728.0000 / 4913.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.0647 / 13.7979 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3735.0000 / 3944.0000 / 4114.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 27.6339 / 14.1657 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3669.0000 / 3941.0000 / 4071.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 15.8735 / 39.6724 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3812.0000 / 4077.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 48.7520 / 89.1365 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3679.0000 / 3970.0000 / 4144.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.954 (corr skip/tower=0.422), h1=0.929 (corr skip/tower=0.448), h2=0.939 (corr skip/tower=0.387).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-02T08:58:00 .. 2026-01-12T16:28:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3824, long_above 0.5276, short_below 0.4719, median 0.5051. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -3.09% | -4.35 | +4.09% | 458 |
| buy and hold | +3.26% | +3.52 | +5.66% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.71% .. +5.78%) | +0.14% | +0.28 | | |

The random null enters at the strategy's rate (0.0489 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 15% of its seeds on net return, 22% on net Sharpe and 15% on gross return.
