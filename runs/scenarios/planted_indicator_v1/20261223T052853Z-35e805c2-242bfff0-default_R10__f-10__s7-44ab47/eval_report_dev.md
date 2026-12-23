# Evaluation report - dev split - run `20261223T052853Z-35e805c2-242bfff0-default_R10__f-10__s7-44ab47`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8847 | 9843 | 10463 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 656 | 523 |
| true up-rate | 0.5309 | 0.5360 | 0.5410 |
| calls up (predicted up-rate) | 0.7603 | 0.8301 | 0.8353 |
| accuracy | 0.5362 | 0.5383 | 0.5297 |
| balanced accuracy | 0.5202 | 0.5145 | 0.5022 |
| precision (up) | 0.5442 | 0.5447 | 0.5423 |
| recall / sensitivity (up) | 0.7792 | 0.8436 | 0.8373 |
| specificity (down) | 0.2612 | 0.1855 | 0.1670 |
| F1 (up) | 0.6408 | 0.6620 | 0.6583 |
| MCC | 0.0473 | 0.0386 | 0.0058 |
| AUC | 0.5351 | 0.5368 | 0.5302 |
| AUC unmasked (every bar that moved, no deadband) | 0.5231 | 0.5206 | 0.5203 |
| Brier | 0.2488 | 0.2494 | 0.2495 |
| ECE (positive class) | 0.0243 | 0.0330 | 0.0375 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0309 | 0.0360 | 0.0410 |
| TP / FP / TN / FN | 3660 / 3066 / 1084 / 1037 | 4451 / 3720 / 847 / 825 | 4740 / 4000 / 802 / 921 |
| Gaussian readout: calls up | 0.4170 | 0.6643 | 0.6948 |
| Gaussian readout: MCC | 0.0429 | 0.0802 | 0.0490 |
| Gaussian readout: AUC | 0.5275 | 0.5478 | 0.5285 |
| Gaussian readout: Brier | 0.2498 | 0.2489 | 0.2497 |
| Gaussian readout: ECE | 0.0353 | 0.0402 | 0.0393 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 133.07 | 165.51 | 193.92 |
| RMSE ($), raw heads | 133.19 | 165.26 | 194.59 |
| RMSE ($), zero prediction | 133.13 | 165.80 | 194.01 |
| MAE ($), served | 86.31 | 108.10 | 127.36 |
| MAE ($), raw heads | 86.63 | 107.89 | 128.12 |
| MAE ($), zero prediction | 86.29 | 108.40 | 127.46 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0008 | 0.0034 | 0.0009 |
| skill vs zero, raw heads | -0.0010 | 0.0064 | -0.0060 |
| EV, served | 0.0013 | 0.0030 | 0.0007 |
| EV, raw heads | 0.0012 | 0.0051 | -0.0069 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0423 | 0.0790 | 0.0499 |
| corr, Spearman, raw heads | 0.0461 | 0.0714 | 0.0496 |
| mean predicted ($), served | -1.09 | 1.21 | 0.64 |
| mean predicted ($), raw heads | -3.43 | 6.24 | 13.15 |
| mean realised ($) | 4.00 | 5.99 | 7.96 |
| share predicted up, raw heads | 0.3693 | 0.6963 | 0.7230 |
| share realised up | 0.5240 | 0.5241 | 0.5340 |
| shrink beta (served = beta x raw, fit on cal) | 0.3189 | 0.1943 | 0.0483 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 64.29 | 80.00 | 94.62 |
| CRPSS vs constant variance | 0.1439 | 0.1440 | 0.1348 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1660 | 0.1596 | 0.1535 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1601 | 0.1522 | 0.1462 |
| NLL | 6.1454 | 6.3760 | 6.5356 |
| PIT KS | 0.0977 | 0.0830 | 0.0951 |
| var / err^2 Spearman | 0.4444 | 0.4354 | 0.4259 |
| coverage of the 90% interval | 0.9006 | 0.8942 | 0.8926 |
| width of the 90% interval ($) | 388.27 | 482.91 | 570.91 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0364 | [-0.0049, 0.0846] | NOISE |
| h1 | 0.0728 | [0.0117, 0.1313] | WORKS |
| h2 | 0.0835 | [0.0182, 0.1422] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.319 / h1 0.194 / h2 0.048) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7763 | 0.6468 | 0.6216 |
| abs(d h1) <= abs(d h2) | 0.7247 | 0.1376 | 0.6011 |
| full chain h0 <= h1 <= h2 | 0.5293 | 0.0212 | 0.3486 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4643 | 0.7878 | 0.7993 | 0.3349 |
| expected if the two signs were independent | 0.4192 | 0.6431 | 0.6625 | 0.2519 |

- P(up) unanimity (all three horizons call the same side): 0.8999

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0473 vs 0.0690 (-0.0217): does not beat, noise (boot z -1.16) | 0.0386 vs 0.0814 (-0.0428): does not beat, significantly worse (boot z -1.98) | 0.0058 vs 0.0778 (-0.0720): does not beat, significantly worse (boot z -2.95) |
| logreg_lags | direction/auc | 0.5351 vs 0.5445 (-0.0094): does not beat, noise (boot z -1.07) | 0.5368 vs 0.5469 (-0.0101): does not beat, noise (boot z -0.88) | 0.5302 vs 0.5397 (-0.0095): does not beat, noise (boot z -0.75) |
| logreg_lags | direction/brier | 0.2488 vs 0.2486 (-0.0002): does not beat, noise (DM z -0.66) | 0.2494 vs 0.2480 (-0.0014): does not beat, significantly worse (DM z -2.21) | 0.2495 vs 0.2480 (-0.0015): does not beat, noise (DM z -1.96) |
| logreg_lags | direction/ece_pos | 0.0243 vs 0.0300 (+0.0057): beats, noise (boot z +1.05) | 0.0330 vs 0.0324 (-0.0005): does not beat, noise (boot z -0.07) | 0.0375 vs 0.0333 (-0.0042): does not beat, noise (boot z -0.50) |
| logreg_lags | direction/acc | 0.5362 vs 0.5407 (-0.0045): does not beat, noise (DM z -0.51) | 0.5383 vs 0.5522 (-0.0139): does not beat, noise (DM z -1.50) | 0.5297 vs 0.5536 (-0.0239): does not beat, significantly worse (DM z -2.36) |
| logreg_lags | direction/bal_acc | 0.5202 vs 0.5336 (-0.0134): does not beat, noise (boot z -1.53) | 0.5145 vs 0.5368 (-0.0223): does not beat, significantly worse (boot z -2.34) | 0.5022 vs 0.5344 (-0.0323): does not beat, significantly worse (boot z -3.10) |
| contrarian | direction/mcc | 0.0473 vs 0.0392 (+0.0081): beats, noise (boot z +0.28) | 0.0386 vs 0.0597 (-0.0210): does not beat, noise (boot z -0.61) | 0.0058 vs 0.0489 (-0.0431): does not beat, noise (boot z -1.19) |
| contrarian | direction/auc | 0.5351 vs 0.5316 (+0.0035): beats, noise (boot z +0.24) | 0.5368 vs 0.5349 (+0.0019): beats, noise (boot z +0.10) | 0.5302 vs 0.5390 (-0.0088): does not beat, noise (boot z -0.44) |
| contrarian | direction/brier | 0.2488 vs 0.2497 (+0.0009): beats (DM z +2.07) | 0.2494 vs 0.2498 (+0.0004): beats, noise (DM z +1.15) | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.00) |
| contrarian | direction/ece_pos | 0.0243 vs 0.0347 (+0.0103): beats, noise (boot z +1.44) | 0.0330 vs 0.0377 (+0.0047): beats, noise (boot z +0.55) | 0.0375 vs 0.0419 (+0.0044): beats, noise (boot z +0.83) |
| contrarian | direction/acc | 0.5362 vs 0.5083 (+0.0279): beats, noise (DM z +1.56) | 0.5383 vs 0.5220 (+0.0163): beats, noise (DM z +0.77) | 0.5297 vs 0.5219 (+0.0077): beats, noise (DM z +0.37) |
| contrarian | direction/bal_acc | 0.5202 vs 0.5185 (+0.0017): beats, noise (boot z +0.13) | 0.5145 vs 0.5293 (-0.0148): does not beat, noise (boot z -1.00) | 0.5022 vs 0.5245 (-0.0223): does not beat, noise (boot z -1.43) |
| class_prior | direction/mcc | 0.0473 vs 0.0000 (+0.0473): beats, noise (boot z +1.70) | 0.0386 vs 0.0000 (+0.0386): beats, noise (boot z +1.21) | 0.0058 vs 0.0000 (+0.0058): beats, noise (boot z +0.17) |
| class_prior | direction/auc | 0.5351 vs 0.5000 (+0.0351): beats (boot z +2.07) | 0.5368 vs 0.5000 (+0.0368): beats, noise (boot z +1.92) | 0.5302 vs 0.5000 (+0.0302): beats, noise (boot z +1.42) |
| class_prior | direction/brier | 0.2488 vs 0.2503 (+0.0015): beats (DM z +2.88) | 0.2494 vs 0.2502 (+0.0008): beats (DM z +2.89) | 0.2495 vs 0.2501 (+0.0007): beats (DM z +2.61) |
| class_prior | direction/ece_pos | 0.0243 vs 0.0349 (+0.0105): beats, noise (boot z +1.30) | 0.0330 vs 0.0383 (+0.0053): beats, noise (boot z +0.67) | 0.0375 vs 0.0427 (+0.0052): beats, noise (boot z +1.09) |
| class_prior | direction/acc | 0.5362 vs 0.4691 (+0.0671): beats (DM z +2.72) | 0.5383 vs 0.4640 (+0.0743): beats (DM z +2.43) | 0.5297 vs 0.4590 (+0.0707): beats (DM z +2.05) |
| class_prior | direction/bal_acc | 0.5202 vs 0.5000 (+0.0202): beats, noise (boot z +1.69) | 0.5145 vs 0.5000 (+0.0145): beats, noise (boot z +1.20) | 0.5022 vs 0.5000 (+0.0022): beats, noise (boot z +0.17) |
| zero_delta | delta/rmse | 133.07 vs 133.13 (+0.05, +0.04%): beats, noise (DM z +0.60) | 165.51 vs 165.80 (+0.29, +0.17%): beats, noise (DM z +1.85) | 193.92 vs 194.01 (+0.09, +0.05%): beats, noise (DM z +1.27) |
| zero_delta | delta/mae | 86.31 vs 86.29 (-0.02, -0.02%): does not beat, noise (DM z -0.34) | 108.10 vs 108.40 (+0.30, +0.27%): beats (DM z +3.20) | 127.36 vs 127.46 (+0.10, +0.08%): beats (DM z +2.46) |
| mean_delta | delta/rmse | 133.07 vs 133.26 (+0.18, +0.14%): beats (DM z +2.07) | 165.51 vs 166.03 (+0.52, +0.31%): beats (DM z +2.37) | 193.92 vs 194.36 (+0.44, +0.23%): beats, noise (DM z +1.77) |
| mean_delta | delta/mae | 86.31 vs 86.50 (+0.19, +0.22%): beats (DM z +2.75) | 108.10 vs 108.71 (+0.61, +0.56%): beats (DM z +3.52) | 127.36 vs 128.01 (+0.65, +0.51%): beats (DM z +3.16) |
| const_var | variance/crps | 64.29 vs 75.09 (+10.81, +14.39%): beats (DM z +26.99) | 80.00 vs 93.46 (+13.46, +14.40%): beats (DM z +21.54) | 94.62 vs 109.37 (+14.74, +13.48%): beats (DM z +18.58) |
| const_var | variance/nll | 6.1454 vs 6.4595 (+0.3140): beats (DM z +10.41) | 6.3760 vs 6.6729 (+0.2969): beats (DM z +5.85) | 6.5356 vs 6.8241 (+0.2885): beats (DM z +7.14) |
| const_var | variance/pit_ks | 0.0977 vs 0.1813 (+0.0835): beats (boot z +17.66) | 0.0830 vs 0.1823 (+0.0993): beats (boot z +17.55) | 0.0951 vs 0.1822 (+0.0871): beats (boot z +17.04) |
| const_var | variance/corr_var_err2_spearman | 0.4444 vs 0.0000 (+0.4444): beats (boot z +18.82) | 0.4354 vs 0.0000 (+0.4354): beats (boot z +16.84) | 0.4259 vs 0.0000 (+0.4259): beats (boot z +15.05) |
| rv_gauss | variance/crps | 64.29 vs 63.07 (-1.21, -1.92%): does not beat, significantly worse (DM z -6.27) | 80.00 vs 79.23 (-0.77, -0.97%): does not beat, significantly worse (DM z -2.62) | 94.62 vs 93.38 (-1.24, -1.33%): does not beat, significantly worse (DM z -3.11) |
| rv_gauss | variance/nll | 6.1454 vs 6.1682 (+0.0228): beats, noise (DM z +0.49) | 6.3760 vs 6.4049 (+0.0289): beats, noise (DM z +0.80) | 6.5356 vs 6.5708 (+0.0352): beats, noise (DM z +0.74) |
| rv_gauss | variance/pit_ks | 0.0977 vs 0.0286 (-0.0691): does not beat, significantly worse (boot z -9.64) | 0.0830 vs 0.0341 (-0.0489): does not beat, significantly worse (boot z -6.68) | 0.0951 vs 0.0394 (-0.0557): does not beat, significantly worse (boot z -6.30) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4444 vs 0.4471 (-0.0027): does not beat, noise (boot z -0.43) | 0.4354 vs 0.4399 (-0.0046): does not beat, noise (boot z -0.61) | 0.4259 vs 0.4322 (-0.0063): does not beat, noise (boot z -0.67) |
| har | variance/crps | 64.29 vs 62.63 (-1.66, -2.65%): does not beat, significantly worse (DM z -9.43) | 80.00 vs 78.55 (-1.45, -1.85%): does not beat, significantly worse (DM z -6.04) | 94.62 vs 92.58 (-2.04, -2.21%): does not beat, significantly worse (DM z -6.60) |
| har | variance/nll | 6.1454 vs 6.0934 (-0.0520): does not beat, significantly worse (DM z -2.34) | 6.3760 vs 6.3197 (-0.0563): does not beat, significantly worse (DM z -3.24) | 6.5356 vs 6.4883 (-0.0472): does not beat, noise (DM z -1.53) |
| har | variance/pit_ks | 0.0977 vs 0.0305 (-0.0673): does not beat, significantly worse (boot z -9.97) | 0.0830 vs 0.0362 (-0.0468): does not beat, significantly worse (boot z -7.54) | 0.0951 vs 0.0433 (-0.0518): does not beat, significantly worse (boot z -6.94) |
| har | variance/corr_var_err2_spearman | 0.4444 vs 0.4658 (-0.0214): does not beat, significantly worse (boot z -3.54) | 0.4354 vs 0.4632 (-0.0278): does not beat, significantly worse (boot z -3.81) | 0.4259 vs 0.4542 (-0.0284): does not beat, significantly worse (boot z -3.24) |

## Backtest (costs included)

- n_trades: 415
- total_return: 0.0299
- sharpe_net: 4.4267
- sharpe_gross: 4.4267
- sortino: 6.3724
- max_drawdown: 0.0352
- hit_rate: 0.4988
- hit_rate_gross: 0.4988
- profit_factor: 1.1039
- avg_hold_bars: 12.6361
- exposure: 0.3532
- turnover: 844.9861
- fees_paid: 0.0000
- traded_notional: 8450128.0609
- breakeven_cost_bps: 0.7074
- gross_edge_per_trade_bps: 0.7328
- costs_paid: 0.0000
- gross_pnl: 298.8735
- net_pnl: 298.8735

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 117.2028, indicator 437.4944 (clip 20).
Clipped steps over the run: main 4.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 26.9692 / 14.9451 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3894.0000 / 4175.0000 / 4349.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.2320 / 2.2664 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3921.0000 / 4199.0000 / 4316.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.4553 / 2.7555 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3952.0000 / 4179.0000 / 4308.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.9789 / 14.0238 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4752.0000 / 4988.0000 / 5121.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 117.2028 / 437.4944 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3910.0000 / 4133.0000 / 4255.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.0287 / 32.2566 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3945.0000 / 4196.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 17.5871 / 21.2098 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4099.0000 / 4292.0000 / 4448.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.2088 / 26.1114 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3935.0000 / 4173.0000 / 4274.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.913 (corr skip/tower=0.480), h1=0.925 (corr skip/tower=0.492), h2=0.935 (corr skip/tower=0.609).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2936, long_above 0.5151, short_below 0.4956, median 0.5083. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.99% | +4.43 | +3.52% | 415 |
| buy and hold | +7.48% | +7.42 | +6.22% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.83% .. +6.98%) | -0.48% | -0.82 | | |

The random null enters at the strategy's rate (0.0432 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 82% of its seeds on net return, 80% on net Sharpe and 82% on gross return.
