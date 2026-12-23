# Evaluation report - dev split - run `20261223T083939Z-40e895cc-dirty-239f1965-control_B__f-8__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10177 | 11016 | 11567 |
| n_eff of the scored moves (n scored // bars ahead) | 1017 | 734 | 578 |
| true up-rate | 0.4884 | 0.4898 | 0.4923 |
| calls up (predicted up-rate) | 0.2147 | 0.2487 | 0.2920 |
| accuracy | 0.5402 | 0.5394 | 0.5409 |
| balanced accuracy | 0.5336 | 0.5343 | 0.5377 |
| precision (up) | 0.5666 | 0.5588 | 0.5568 |
| recall / sensitivity (up) | 0.2491 | 0.2837 | 0.3303 |
| specificity (down) | 0.8181 | 0.7849 | 0.7451 |
| F1 (up) | 0.3461 | 0.3764 | 0.4147 |
| MCC | 0.0818 | 0.0793 | 0.0830 |
| AUC | 0.5617 | 0.5582 | 0.5626 |
| AUC unmasked (every bar that moved, no deadband) | 0.5473 | 0.5475 | 0.5547 |
| Brier | 0.2479 | 0.2479 | 0.2476 |
| ECE (positive class) | 0.0185 | 0.0173 | 0.0159 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0116 | 0.0102 | 0.0077 |
| TP / FP / TN / FN | 1238 / 947 / 4260 / 3732 | 1531 / 1209 / 4411 / 3865 | 1881 / 1497 / 4376 / 3813 |
| Gaussian readout: calls up | 0.5263 | 0.4602 | 0.5064 |
| Gaussian readout: MCC | 0.0726 | 0.1026 | 0.0985 |
| Gaussian readout: AUC | 0.5495 | 0.5656 | 0.5743 |
| Gaussian readout: Brier | 0.2494 | 0.2492 | 0.2496 |
| Gaussian readout: ECE | 0.0287 | 0.0453 | 0.0467 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 146.78 | 178.53 | 203.23 |
| RMSE ($), raw heads | 146.98 | 179.69 | 204.43 |
| RMSE ($), zero prediction | 146.86 | 178.61 | 203.27 |
| MAE ($), served | 90.96 | 111.60 | 128.92 |
| MAE ($), raw heads | 90.94 | 111.71 | 128.85 |
| MAE ($), zero prediction | 91.11 | 111.83 | 129.04 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0011 | 0.0009 | 0.0005 |
| skill vs zero, raw heads | -0.0016 | -0.0121 | -0.0114 |
| EV, served | 0.0011 | 0.0010 | 0.0005 |
| EV, raw heads | -0.0014 | -0.0113 | -0.0109 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0439 | 0.0355 | 0.0446 |
| corr, Spearman, raw heads | 0.0723 | 0.0887 | 0.1002 |
| mean predicted ($), served | 0.16 | 0.39 | 0.07 |
| mean predicted ($), raw heads | 1.03 | 3.19 | 2.02 |
| mean realised ($) | -1.74 | -2.55 | -3.36 |
| share predicted up, raw heads | 0.5268 | 0.4431 | 0.5073 |
| share realised up | 0.4942 | 0.4905 | 0.4920 |
| shrink beta (served = beta x raw, fit on cal) | 0.1562 | 0.1222 | 0.0363 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 68.83 | 85.38 | 97.48 |
| CRPSS vs constant variance | 0.1060 | 0.0935 | 0.0987 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1221 | 0.1170 | 0.1136 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1150 | 0.1093 | 0.1054 |
| NLL | 6.3584 | 6.5819 | 6.7746 |
| PIT KS | 0.0822 | 0.0818 | 0.0694 |
| var / err^2 Spearman | 0.3301 | 0.3098 | 0.3010 |
| coverage of the 90% interval | 0.8991 | 0.8975 | 0.8972 |
| width of the 90% interval ($) | 399.09 | 493.29 | 571.51 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0469 | [0.0115, 0.0865] | WORKS |
| h1 | 0.0475 | [0.0165, 0.0832] | WORKS |
| h2 | 0.0515 | [0.0155, 0.0889] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.156 / h1 0.122 / h2 0.036) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7188 | 0.6177 | 0.5916 |
| abs(d h1) <= abs(d h2) | 0.6431 | 0.1534 | 0.5686 |
| full chain h0 <= h1 <= h2 | 0.4115 | 0.0263 | 0.3030 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5639 | 0.7192 | 0.6967 | 0.4538 |
| expected if the two signs were independent | 0.4832 | 0.5312 | 0.4966 | 0.3043 |

- P(up) unanimity (all three horizons call the same side): 0.8702

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0818 vs 0.0858 (-0.0039): does not beat, noise (boot z -0.42) | 0.0793 vs 0.0813 (-0.0019): does not beat, noise (boot z -0.24) | 0.0830 vs 0.0696 (+0.0133): beats, noise (boot z +1.12) |
| logreg_lags | direction/auc | 0.5617 vs 0.5660 (-0.0043): does not beat, noise (boot z -0.73) | 0.5582 vs 0.5574 (+0.0009): beats, noise (boot z +0.16) | 0.5626 vs 0.5612 (+0.0014): beats, noise (boot z +0.21) |
| logreg_lags | direction/brier | 0.2479 vs 0.2481 (+0.0002): beats, noise (DM z +0.99) | 0.2479 vs 0.2481 (+0.0001): beats, noise (DM z +0.75) | 0.2476 vs 0.2483 (+0.0006): beats, noise (DM z +1.63) |
| logreg_lags | direction/ece_pos | 0.0185 vs 0.0234 (+0.0049): beats, noise (boot z +1.13) | 0.0173 vs 0.0198 (+0.0024): beats, noise (boot z +0.74) | 0.0159 vs 0.0159 (-0.0001): does not beat, noise (boot z -0.01) |
| logreg_lags | direction/acc | 0.5402 vs 0.5401 (+0.0001): beats, noise (DM z +0.03) | 0.5394 vs 0.5389 (+0.0005): beats, noise (DM z +0.12) | 0.5409 vs 0.5330 (+0.0080): beats, noise (DM z +1.34) |
| logreg_lags | direction/bal_acc | 0.5336 vs 0.5326 (+0.0010): beats, noise (boot z +0.27) | 0.5343 vs 0.5330 (+0.0013): beats, noise (boot z +0.36) | 0.5377 vs 0.5286 (+0.0092): beats, noise (boot z +1.63) |
| contrarian | direction/mcc | 0.0818 vs 0.0565 (+0.0253): beats, noise (boot z +1.56) | 0.0793 vs 0.0644 (+0.0150): beats, noise (boot z +1.14) | 0.0830 vs 0.0685 (+0.0144): beats, noise (boot z +0.85) |
| contrarian | direction/auc | 0.5617 vs 0.5454 (+0.0163): beats, noise (boot z +1.56) | 0.5582 vs 0.5580 (+0.0002): beats, noise (boot z +0.02) | 0.5626 vs 0.5676 (-0.0050): does not beat, noise (boot z -0.43) |
| contrarian | direction/brier | 0.2479 vs 0.2489 (+0.0010): beats (DM z +2.84) | 0.2479 vs 0.2483 (+0.0003): beats, noise (DM z +1.05) | 0.2476 vs 0.2483 (+0.0007): beats, noise (DM z +1.26) |
| contrarian | direction/ece_pos | 0.0185 vs 0.0145 (-0.0039): does not beat, noise (boot z -0.68) | 0.0173 vs 0.0145 (-0.0028): does not beat, noise (boot z -0.57) | 0.0159 vs 0.0195 (+0.0036): beats, noise (boot z +0.50) |
| contrarian | direction/acc | 0.5402 vs 0.5285 (+0.0117): beats, noise (DM z +1.76) | 0.5394 vs 0.5322 (+0.0072): beats, noise (DM z +1.28) | 0.5409 vs 0.5330 (+0.0080): beats, noise (DM z +1.08) |
| contrarian | direction/bal_acc | 0.5336 vs 0.5206 (+0.0130): beats (boot z +2.02) | 0.5343 vs 0.5264 (+0.0079): beats, noise (boot z +1.40) | 0.5377 vs 0.5288 (+0.0089): beats, noise (boot z +1.18) |
| class_prior | direction/mcc | 0.0818 vs 0.0000 (+0.0818): beats (boot z +3.90) | 0.0793 vs 0.0000 (+0.0793): beats (boot z +3.54) | 0.0830 vs 0.0000 (+0.0830): beats (boot z +3.18) |
| class_prior | direction/auc | 0.5617 vs 0.5000 (+0.0617): beats (boot z +4.89) | 0.5582 vs 0.5000 (+0.0582): beats (boot z +4.43) | 0.5626 vs 0.5000 (+0.0626): beats (boot z +4.06) |
| class_prior | direction/brier | 0.2479 vs 0.2499 (+0.0020): beats (DM z +3.94) | 0.2479 vs 0.2499 (+0.0020): beats (DM z +3.42) | 0.2476 vs 0.2499 (+0.0023): beats (DM z +3.14) |
| class_prior | direction/ece_pos | 0.0185 vs 0.0013 (-0.0172): does not beat, significantly worse (boot z -2.09) | 0.0173 vs 0.0006 (-0.0167): does not beat, noise (boot z -1.87) | 0.0159 vs 0.0003 (-0.0156): does not beat, noise (boot z -1.70) |
| class_prior | direction/acc | 0.5402 vs 0.5116 (+0.0286): beats (DM z +2.77) | 0.5394 vs 0.5102 (+0.0292): beats (DM z +2.50) | 0.5409 vs 0.5077 (+0.0332): beats (DM z +2.29) |
| class_prior | direction/bal_acc | 0.5336 vs 0.5000 (+0.0336): beats (boot z +3.96) | 0.5343 vs 0.5000 (+0.0343): beats (boot z +3.55) | 0.5377 vs 0.5000 (+0.0377): beats (boot z +3.21) |
| zero_delta | delta/rmse | 146.78 vs 146.86 (+0.08, +0.06%): beats, noise (DM z +1.84) | 178.53 vs 178.61 (+0.08, +0.04%): beats, noise (DM z +0.88) | 203.23 vs 203.27 (+0.05, +0.02%): beats, noise (DM z +1.47) |
| zero_delta | delta/mae | 90.96 vs 91.11 (+0.15, +0.16%): beats (DM z +3.72) | 111.60 vs 111.83 (+0.23, +0.21%): beats (DM z +3.35) | 128.92 vs 129.04 (+0.11, +0.09%): beats (DM z +4.17) |
| mean_delta | delta/rmse | 146.78 vs 146.88 (+0.10, +0.07%): beats, noise (DM z +0.85) | 178.53 vs 178.66 (+0.12, +0.07%): beats, noise (DM z +0.50) | 203.23 vs 203.34 (+0.12, +0.06%): beats, noise (DM z +0.37) |
| mean_delta | delta/mae | 90.96 vs 91.16 (+0.21, +0.23%): beats (DM z +2.00) | 111.60 vs 111.89 (+0.29, +0.26%): beats, noise (DM z +1.55) | 128.92 vs 129.17 (+0.24, +0.19%): beats, noise (DM z +0.95) |
| const_var | variance/crps | 68.83 vs 76.99 (+8.16, +10.60%): beats (DM z +19.05) | 85.38 vs 94.18 (+8.80, +9.35%): beats (DM z +13.26) | 97.48 vs 108.15 (+10.68, +9.87%): beats (DM z +12.26) |
| const_var | variance/nll | 6.3584 vs 6.4903 (+0.1319): beats, noise (DM z +1.74) | 6.5819 vs 6.6867 (+0.1047): beats, noise (DM z +1.48) | 6.7746 vs 6.8194 (+0.0448): beats, noise (DM z +0.39) |
| const_var | variance/pit_ks | 0.0822 vs 0.1575 (+0.0754): beats (boot z +8.39) | 0.0818 vs 0.1581 (+0.0762): beats (boot z +7.18) | 0.0694 vs 0.1590 (+0.0896): beats (boot z +7.21) |
| const_var | variance/corr_var_err2_spearman | 0.3301 vs 0.0000 (+0.3301): beats (boot z +13.50) | 0.3098 vs 0.0000 (+0.3098): beats (boot z +11.95) | 0.3010 vs 0.0000 (+0.3010): beats (boot z +10.94) |
| rv_gauss | variance/crps | 68.83 vs 68.14 (-0.69, -1.02%): does not beat, significantly worse (DM z -3.29) | 85.38 vs 83.89 (-1.50, -1.78%): does not beat, significantly worse (DM z -4.51) | 97.48 vs 96.75 (-0.73, -0.75%): does not beat, significantly worse (DM z -2.07) |
| rv_gauss | variance/nll | 6.3584 vs 6.4915 (+0.1331): beats (DM z +2.56) | 6.5819 vs 6.7392 (+0.1573): beats (DM z +2.09) | 6.7746 vs 6.9117 (+0.1371): beats, noise (DM z +1.53) |
| rv_gauss | variance/pit_ks | 0.0822 vs 0.0217 (-0.0605): does not beat, significantly worse (boot z -10.20) | 0.0818 vs 0.0247 (-0.0572): does not beat, significantly worse (boot z -8.54) | 0.0694 vs 0.0252 (-0.0442): does not beat, significantly worse (boot z -5.32) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3301 vs 0.3175 (+0.0126): beats, noise (boot z +1.76) | 0.3098 vs 0.3058 (+0.0040): beats, noise (boot z +0.47) | 0.3010 vs 0.2937 (+0.0072): beats, noise (boot z +0.72) |
| har | variance/crps | 68.83 vs 67.59 (-1.25, -1.84%): does not beat, significantly worse (DM z -6.28) | 85.38 vs 83.16 (-2.22, -2.67%): does not beat, significantly worse (DM z -6.88) | 97.48 vs 95.87 (-1.61, -1.68%): does not beat, significantly worse (DM z -4.85) |
| har | variance/nll | 6.3584 vs 6.4443 (+0.0859): beats, noise (DM z +1.52) | 6.5819 vs 6.6880 (+0.1061): beats, noise (DM z +1.33) | 6.7746 vs 6.8485 (+0.0739): beats, noise (DM z +0.85) |
| har | variance/pit_ks | 0.0822 vs 0.0300 (-0.0522): does not beat, significantly worse (boot z -13.15) | 0.0818 vs 0.0284 (-0.0534): does not beat, significantly worse (boot z -11.12) | 0.0694 vs 0.0321 (-0.0373): does not beat, significantly worse (boot z -7.48) |
| har | variance/corr_var_err2_spearman | 0.3301 vs 0.3328 (-0.0027): does not beat, noise (boot z -0.38) | 0.3098 vs 0.3171 (-0.0073): does not beat, noise (boot z -0.84) | 0.3010 vs 0.3062 (-0.0052): does not beat, noise (boot z -0.52) |

## Backtest (costs included)

- n_trades: 345
- total_return: 0.0130
- sharpe_net: 1.6308
- sharpe_gross: 1.6308
- sortino: 2.1769
- max_drawdown: 0.0336
- hit_rate: 0.5478
- hit_rate_gross: 0.5478
- profit_factor: 1.0392
- avg_hold_bars: 13.1217
- exposure: 0.3049
- turnover: 689.2225
- fees_paid: 0.0000
- traded_notional: 6892197.4573
- breakeven_cost_bps: 0.3766
- gross_edge_per_trade_bps: 0.4102
- costs_paid: 0.0000
- gross_pnl: 129.7644
- net_pnl: 129.7644

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 30.8095, indicator 27.1526 (clip 20).
Clipped steps over the run: main 2.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8095 / 4.2265 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3398.0000 / 3649.0000 / 3879.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.8331 / 20.7667 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3382.0000 / 3632.0000 / 3821.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.8035 / 8.3976 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3359.0000 / 3696.0000 / 3819.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.0794 / 5.9425 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4043.0000 / 4389.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.7542 / 14.5783 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3382.0000 / 3620.0000 / 3803.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.4589 / 18.9868 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3324.0000 / 3640.0000 / 3803.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 18.4758 / 27.1526 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3544.0000 / 3802.0000 / 3966.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 22.4257 / 21.2884 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3377.0000 / 3634.0000 / 3780.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.894 (corr skip/tower=0.452), h1=1.009 (corr skip/tower=-0.233), h2=0.895 (corr skip/tower=0.196).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-20T17:20:00 .. 2026-03-31T00:50:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5931, long_above 0.5214, short_below 0.4606, median 0.4887. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.30% | +1.63 | +3.36% | 345 |
| buy and hold | -3.74% | -2.66 | +9.63% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.47% .. +7.09%) | +0.85% | +1.12 | | |

The random null enters at the strategy's rate (0.0334 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 60% of its seeds on net return, 54% on net Sharpe and 60% on gross return.
