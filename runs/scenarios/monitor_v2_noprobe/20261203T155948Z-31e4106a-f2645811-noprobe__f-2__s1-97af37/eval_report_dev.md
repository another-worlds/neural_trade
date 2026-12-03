# Evaluation report - dev split - run `20261203T155948Z-31e4106a-f2645811-noprobe__f-2__s1-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8946 | 9920 | 10549 |
| n_eff of the scored moves (n scored // bars ahead) | 894 | 661 | 527 |
| true up-rate | 0.4964 | 0.5032 | 0.5045 |
| calls up (predicted up-rate) | 0.3732 | 0.6316 | 0.6216 |
| accuracy | 0.5310 | 0.5255 | 0.5345 |
| balanced accuracy | 0.5301 | 0.5247 | 0.5334 |
| precision (up) | 0.5367 | 0.5227 | 0.5313 |
| recall / sensitivity (up) | 0.4035 | 0.6560 | 0.6546 |
| specificity (down) | 0.6566 | 0.3933 | 0.4121 |
| F1 (up) | 0.4607 | 0.5819 | 0.5866 |
| MCC | 0.0621 | 0.0511 | 0.0688 |
| AUC | 0.5345 | 0.5385 | 0.5454 |
| AUC unmasked (every bar that moved, no deadband) | 0.5266 | 0.5260 | 0.5360 |
| Brier | 0.2493 | 0.2493 | 0.2491 |
| ECE (positive class) | 0.0154 | 0.0113 | 0.0166 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0036 | 0.0032 | 0.0045 |
| TP / FP / TN / FN | 1792 / 1547 / 2958 / 2649 | 3275 / 2990 / 1938 / 1717 | 3484 / 3073 / 2154 / 1838 |
| Gaussian readout: calls up | 0.4480 | 0.4231 | 0.5291 |
| Gaussian readout: MCC | 0.0051 | 0.0192 | 0.0573 |
| Gaussian readout: AUC | 0.4987 | 0.5182 | 0.5312 |
| Gaussian readout: Brier | 0.2502 | 0.2500 | 0.2493 |
| Gaussian readout: ECE | 0.0123 | 0.0171 | 0.0052 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 121.20 | 147.51 | 170.25 |
| RMSE ($), raw heads | 121.77 | 148.83 | 171.52 |
| RMSE ($), zero prediction | 121.20 | 147.57 | 170.49 |
| MAE ($), served | 78.47 | 95.87 | 110.23 |
| MAE ($), raw heads | 79.08 | 97.10 | 111.73 |
| MAE ($), zero prediction | 78.43 | 95.85 | 110.32 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0000 | 0.0008 | 0.0028 |
| skill vs zero, raw heads | -0.0095 | -0.0172 | -0.0121 |
| EV, served | -0.0000 | 0.0008 | 0.0029 |
| EV, raw heads | -0.0095 | -0.0171 | -0.0118 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0146 | 0.0386 | 0.0534 |
| corr, Spearman, raw heads | -0.0012 | 0.0217 | 0.0498 |
| mean predicted ($), served | -0.18 | -0.23 | 0.90 |
| mean predicted ($), raw heads | -0.68 | -0.62 | 2.98 |
| mean realised ($) | -0.16 | -0.18 | -0.19 |
| share predicted up, raw heads | 0.4579 | 0.4235 | 0.5347 |
| share realised up | 0.4953 | 0.4997 | 0.4996 |
| shrink beta (served = beta x raw, fit on cal) | 0.2660 | 0.3723 | 0.3033 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 57.72 | 70.67 | 81.40 |
| CRPSS vs constant variance | 0.0367 | 0.0346 | 0.0330 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0405 | 0.0394 | 0.0364 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0362 | 0.0346 | 0.0306 |
| NLL | 6.0841 | 6.2748 | 6.4385 |
| PIT KS | 0.0260 | 0.0293 | 0.0278 |
| var / err^2 Spearman | 0.3566 | 0.3478 | 0.3346 |
| coverage of the 90% interval | 0.9120 | 0.9078 | 0.9095 |
| width of the 90% interval ($) | 364.47 | 443.50 | 513.78 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0083 | [-0.0224, 0.0388] | NOISE |
| h1 | 0.0281 | [-0.0046, 0.0694] | NOISE |
| h2 | 0.0264 | [-0.0051, 0.0680] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.266 / h1 0.372 / h2 0.303) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7331 | 0.8253 | 0.6003 |
| abs(d h1) <= abs(d h2) | 0.6929 | 0.5701 | 0.5806 |
| full chain h0 <= h1 <= h2 | 0.4864 | 0.4355 | 0.3178 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5871 | 0.6108 | 0.6946 | 0.3519 |
| expected if the two signs were independent | 0.5131 | 0.4741 | 0.5097 | 0.2402 |

- P(up) unanimity (all three horizons call the same side): 0.6058

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0621 vs 0.0456 (+0.0166): beats, noise (boot z +1.70) | 0.0511 vs 0.0441 (+0.0070): beats, noise (boot z +0.31) | 0.0688 vs 0.0532 (+0.0156): beats, noise (boot z +0.63) |
| logreg_lags | direction/auc | 0.5345 vs 0.5289 (+0.0056): beats, noise (boot z +1.05) | 0.5385 vs 0.5338 (+0.0046): beats, noise (boot z +0.54) | 0.5454 vs 0.5344 (+0.0111): beats, noise (boot z +1.20) |
| logreg_lags | direction/brier | 0.2493 vs 0.2495 (+0.0002): beats, noise (DM z +0.68) | 0.2493 vs 0.2493 (+0.0000): beats, noise (DM z +0.04) | 0.2491 vs 0.2495 (+0.0004): beats, noise (DM z +0.77) |
| logreg_lags | direction/ece_pos | 0.0154 vs 0.0068 (-0.0086): does not beat, noise (boot z -1.37) | 0.0113 vs 0.0100 (-0.0013): does not beat, noise (boot z -0.16) | 0.0166 vs 0.0117 (-0.0049): does not beat, noise (boot z -0.46) |
| logreg_lags | direction/acc | 0.5310 vs 0.5225 (+0.0085): beats, noise (DM z +1.74) | 0.5255 vs 0.5201 (+0.0054): beats, noise (DM z +0.38) | 0.5345 vs 0.5240 (+0.0104): beats, noise (DM z +0.67) |
| logreg_lags | direction/bal_acc | 0.5301 vs 0.5211 (+0.0089): beats, noise (boot z +1.90) | 0.5247 vs 0.5210 (+0.0036): beats, noise (boot z +0.34) | 0.5334 vs 0.5254 (+0.0080): beats, noise (boot z +0.67) |
| contrarian | direction/mcc | 0.0621 vs 0.0111 (+0.0511): beats (boot z +2.51) | 0.0511 vs 0.0271 (+0.0240): beats, noise (boot z +0.80) | 0.0688 vs 0.0355 (+0.0333): beats, noise (boot z +1.05) |
| contrarian | direction/auc | 0.5345 vs 0.5252 (+0.0092): beats, noise (boot z +0.64) | 0.5385 vs 0.5244 (+0.0140): beats, noise (boot z +0.90) | 0.5454 vs 0.5222 (+0.0233): beats, noise (boot z +1.42) |
| contrarian | direction/brier | 0.2493 vs 0.2496 (+0.0003): beats, noise (DM z +0.64) | 0.2493 vs 0.2498 (+0.0005): beats, noise (DM z +1.00) | 0.2491 vs 0.2499 (+0.0008): beats, noise (DM z +1.10) |
| contrarian | direction/ece_pos | 0.0154 vs 0.0031 (-0.0123): does not beat, noise (boot z -1.27) | 0.0113 vs 0.0078 (-0.0035): does not beat, noise (boot z -0.38) | 0.0166 vs 0.0093 (-0.0074): does not beat, noise (boot z -0.62) |
| contrarian | direction/acc | 0.5310 vs 0.5066 (+0.0244): beats (DM z +2.30) | 0.5255 vs 0.5112 (+0.0143): beats, noise (DM z +0.81) | 0.5345 vs 0.5153 (+0.0191): beats, noise (DM z +1.04) |
| contrarian | direction/bal_acc | 0.5301 vs 0.5047 (+0.0253): beats (boot z +2.74) | 0.5247 vs 0.5125 (+0.0122): beats, noise (boot z +0.86) | 0.5334 vs 0.5168 (+0.0166): beats, noise (boot z +1.09) |
| class_prior | direction/mcc | 0.0621 vs 0.0000 (+0.0621): beats (boot z +3.01) | 0.0511 vs 0.0000 (+0.0511): beats (boot z +2.03) | 0.0688 vs 0.0000 (+0.0688): beats (boot z +2.46) |
| class_prior | direction/auc | 0.5345 vs 0.5000 (+0.0345): beats (boot z +2.57) | 0.5385 vs 0.5000 (+0.0385): beats (boot z +2.47) | 0.5454 vs 0.5000 (+0.0454): beats (boot z +2.68) |
| class_prior | direction/brier | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +1.23) | 0.2493 vs 0.2500 (+0.0008): beats, noise (DM z +1.30) | 0.2491 vs 0.2501 (+0.0010): beats, noise (DM z +1.09) |
| class_prior | direction/ece_pos | 0.0154 vs 0.0024 (-0.0131): does not beat, noise (boot z -1.35) | 0.0113 vs 0.0075 (-0.0038): does not beat, noise (boot z -0.40) | 0.0166 vs 0.0086 (-0.0080): does not beat, noise (boot z -0.66) |
| class_prior | direction/acc | 0.5310 vs 0.5036 (+0.0274): beats, noise (DM z +1.91) | 0.5255 vs 0.4968 (+0.0287): beats, noise (DM z +1.23) | 0.5345 vs 0.4955 (+0.0390): beats, noise (DM z +1.52) |
| class_prior | direction/bal_acc | 0.5301 vs 0.5000 (+0.0301): beats (boot z +3.02) | 0.5247 vs 0.5000 (+0.0247): beats (boot z +2.03) | 0.5334 vs 0.5000 (+0.0334): beats (boot z +2.46) |
| zero_delta | delta/rmse | 121.20 vs 121.20 (-0.00, -0.00%): does not beat, noise (DM z -0.01) | 147.51 vs 147.57 (+0.06, +0.04%): beats, noise (DM z +0.14) | 170.25 vs 170.49 (+0.24, +0.14%): beats, noise (DM z +0.62) |
| zero_delta | delta/mae | 78.47 vs 78.43 (-0.03, -0.04%): does not beat, noise (DM z -0.50) | 95.87 vs 95.85 (-0.03, -0.03%): does not beat, noise (DM z -0.13) | 110.23 vs 110.32 (+0.09, +0.08%): beats, noise (DM z +0.41) |
| mean_delta | delta/rmse | 121.20 vs 121.20 (+0.00, +0.00%): beats, noise (DM z +0.01) | 147.51 vs 147.57 (+0.06, +0.04%): beats, noise (DM z +0.15) | 170.25 vs 170.50 (+0.25, +0.14%): beats, noise (DM z +0.66) |
| mean_delta | delta/mae | 78.47 vs 78.44 (-0.03, -0.03%): does not beat, noise (DM z -0.38) | 95.87 vs 95.85 (-0.02, -0.02%): does not beat, noise (DM z -0.10) | 110.23 vs 110.33 (+0.10, +0.09%): beats, noise (DM z +0.44) |
| const_var | variance/crps | 57.72 vs 59.92 (+2.20, +3.67%): beats (DM z +9.87) | 70.67 vs 73.20 (+2.53, +3.46%): beats (DM z +8.05) | 81.40 vs 84.18 (+2.78, +3.30%): beats (DM z +6.74) |
| const_var | variance/nll | 6.0841 vs 6.2286 (+0.1445): beats (DM z +4.14) | 6.2748 vs 6.4227 (+0.1479): beats (DM z +4.27) | 6.4385 vs 6.5670 (+0.1285): beats (DM z +2.73) |
| const_var | variance/pit_ks | 0.0260 vs 0.0694 (+0.0434): beats (boot z +8.65) | 0.0293 vs 0.0696 (+0.0403): beats (boot z +6.83) | 0.0278 vs 0.0689 (+0.0411): beats (boot z +6.72) |
| const_var | variance/corr_var_err2_spearman | 0.3566 vs 0.0000 (+0.3566): beats (boot z +13.27) | 0.3478 vs 0.0000 (+0.3478): beats (boot z +12.69) | 0.3346 vs 0.0000 (+0.3346): beats (boot z +11.33) |
| rv_gauss | variance/crps | 57.72 vs 57.76 (+0.03, +0.06%): beats, noise (DM z +0.21) | 70.67 vs 70.67 (-0.00, -0.00%): does not beat, noise (DM z -0.01) | 81.40 vs 81.60 (+0.21, +0.25%): beats, noise (DM z +0.68) |
| rv_gauss | variance/nll | 6.0841 vs 6.1004 (+0.0163): beats, noise (DM z +1.20) | 6.2748 vs 6.2968 (+0.0219): beats, noise (DM z +1.20) | 6.4385 vs 6.4499 (+0.0114): beats, noise (DM z +0.62) |
| rv_gauss | variance/pit_ks | 0.0260 vs 0.0208 (-0.0052): does not beat, noise (boot z -0.77) | 0.0293 vs 0.0222 (-0.0071): does not beat, noise (boot z -0.87) | 0.0278 vs 0.0225 (-0.0053): does not beat, noise (boot z -0.65) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3566 vs 0.3541 (+0.0024): beats, noise (boot z +0.24) | 0.3478 vs 0.3572 (-0.0094): does not beat, noise (boot z -0.84) | 0.3346 vs 0.3386 (-0.0040): does not beat, noise (boot z -0.31) |
| har | variance/crps | 57.72 vs 57.49 (-0.23, -0.40%): does not beat, noise (DM z -1.55) | 70.67 vs 70.32 (-0.35, -0.50%): does not beat, noise (DM z -1.51) | 81.40 vs 81.12 (-0.28, -0.35%): does not beat, noise (DM z -1.12) |
| har | variance/nll | 6.0841 vs 6.0792 (-0.0049): does not beat, noise (DM z -0.19) | 6.2748 vs 6.2565 (-0.0183): does not beat, noise (DM z -0.80) | 6.4385 vs 6.3922 (-0.0463): does not beat, noise (DM z -1.26) |
| har | variance/pit_ks | 0.0260 vs 0.0270 (+0.0010): beats, noise (boot z +0.12) | 0.0293 vs 0.0243 (-0.0050): does not beat, noise (boot z -0.60) | 0.0278 vs 0.0199 (-0.0079): does not beat, noise (boot z -1.05) |
| har | variance/corr_var_err2_spearman | 0.3566 vs 0.3658 (-0.0092): does not beat, noise (boot z -1.12) | 0.3478 vs 0.3673 (-0.0195): does not beat, noise (boot z -1.85) | 0.3346 vs 0.3497 (-0.0151): does not beat, noise (boot z -1.34) |

## Backtest (costs included)

- n_trades: 583
- total_return: 0.0116
- sharpe_net: 1.6485
- sharpe_gross: 1.6485
- sortino: 2.2875
- max_drawdown: 0.0415
- hit_rate: 0.5986
- hit_rate_gross: 0.5986
- profit_factor: 1.0307
- avg_hold_bars: 8.7101
- exposure: 0.3419
- turnover: 1174.1978
- fees_paid: 0.0000
- traded_notional: 11742189.5557
- breakeven_cost_bps: 0.1983
- gross_edge_per_trade_bps: 0.2151
- costs_paid: 0.0000
- gross_pnl: 116.4246
- net_pnl: 116.4246

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 160.3545, indicator 655.8743 (clip 20).
Clipped steps over the run: main 4.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 14.3261 / 25.9094 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3282.0000 / 3675.0000 / 3835.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.6902 / 0.9323 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3381.0000 / 3690.0000 / 3821.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.8889 / 4.4197 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3354.0000 / 3666.0000 / 3866.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.7194 / 6.3191 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4008.0000 / 4423.0000 / 4592.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 17.8557 / 126.1789 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3366.0000 / 3646.0000 / 3819.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 160.3545 / 655.8743 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3366.0000 / 3637.0000 / 3817.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 16.7435 / 11.6577 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3501.0000 / 3773.0000 / 3974.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 26.9204 / 155.4501 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3366.0000 / 3629.0000 / 3791.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 22.2626 / 215.8786 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3362.0000 / 3661.0000 / 3819.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.906 (corr skip/tower=-0.122), h1=0.723 (corr skip/tower=0.245), h2=0.824 (corr skip/tower=-0.083).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-01T17:36:00 .. 2026-09-12T01:06:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5889, long_above 0.5215, short_below 0.4791, median 0.5036. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.16% | +1.65 | +4.15% | 583 |
| buy and hold | -0.45% | -0.27 | +6.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.21% .. +4.68%) | -0.43% | -0.67 | | |

The random null enters at the strategy's rate (0.0597 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 69% of its seeds on net return, 69% on net Sharpe and 69% on gross return.
