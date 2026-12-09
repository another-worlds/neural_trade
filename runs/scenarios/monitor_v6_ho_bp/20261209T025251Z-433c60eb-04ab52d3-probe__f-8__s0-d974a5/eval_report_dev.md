# Evaluation report - dev split - run `20261209T025251Z-433c60eb-04ab52d3-probe__f-8__s0-d974a5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10177 | 11016 | 11567 |
| n_eff of the scored moves (n scored // bars ahead) | 1017 | 734 | 578 |
| true up-rate | 0.4884 | 0.4898 | 0.4923 |
| calls up (predicted up-rate) | 0.2110 | 0.2481 | 0.2846 |
| accuracy | 0.5398 | 0.5388 | 0.5402 |
| balanced accuracy | 0.5331 | 0.5337 | 0.5369 |
| precision (up) | 0.5668 | 0.5576 | 0.5571 |
| recall / sensitivity (up) | 0.2449 | 0.2824 | 0.3221 |
| specificity (down) | 0.8214 | 0.7849 | 0.7517 |
| F1 (up) | 0.3420 | 0.3750 | 0.4082 |
| MCC | 0.0812 | 0.0779 | 0.0818 |
| AUC | 0.5617 | 0.5580 | 0.5620 |
| AUC unmasked (every bar that moved, no deadband) | 0.5476 | 0.5472 | 0.5542 |
| Brier | 0.2479 | 0.2479 | 0.2477 |
| ECE (positive class) | 0.0178 | 0.0171 | 0.0142 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0116 | 0.0102 | 0.0077 |
| TP / FP / TN / FN | 1217 / 930 / 4277 / 3753 | 1524 / 1209 / 4411 / 3872 | 1834 / 1458 / 4415 / 3860 |
| Gaussian readout: calls up | 0.5352 | 0.4399 | 0.5178 |
| Gaussian readout: MCC | 0.0674 | 0.0978 | 0.0948 |
| Gaussian readout: AUC | 0.5495 | 0.5673 | 0.5691 |
| Gaussian readout: Brier | 0.2494 | 0.2491 | 0.2493 |
| Gaussian readout: ECE | 0.0271 | 0.0430 | 0.0422 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 146.81 | 178.51 | 203.20 |
| RMSE ($), raw heads | 147.14 | 179.49 | 204.70 |
| RMSE ($), zero prediction | 146.86 | 178.61 | 203.27 |
| MAE ($), served | 90.98 | 111.58 | 128.83 |
| MAE ($), raw heads | 90.99 | 111.54 | 129.11 |
| MAE ($), zero prediction | 91.11 | 111.83 | 129.04 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0007 | 0.0011 | 0.0007 |
| skill vs zero, raw heads | -0.0038 | -0.0099 | -0.0140 |
| EV, served | 0.0007 | 0.0012 | 0.0007 |
| EV, raw heads | -0.0036 | -0.0096 | -0.0133 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0354 | 0.0414 | 0.0379 |
| corr, Spearman, raw heads | 0.0712 | 0.0959 | 0.0916 |
| mean predicted ($), served | 0.14 | 0.18 | 0.23 |
| mean predicted ($), raw heads | 1.16 | 1.50 | 3.17 |
| mean realised ($) | -1.74 | -2.55 | -3.36 |
| share predicted up, raw heads | 0.5390 | 0.4175 | 0.5241 |
| share realised up | 0.4942 | 0.4905 | 0.4920 |
| shrink beta (served = beta x raw, fit on cal) | 0.1217 | 0.1227 | 0.0725 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 68.84 | 85.44 | 97.45 |
| CRPSS vs constant variance | 0.1059 | 0.0928 | 0.0989 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1221 | 0.1170 | 0.1136 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1150 | 0.1093 | 0.1054 |
| NLL | 6.3503 | 6.5817 | 6.7712 |
| PIT KS | 0.0805 | 0.0801 | 0.0688 |
| var / err^2 Spearman | 0.3278 | 0.3070 | 0.2997 |
| coverage of the 90% interval | 0.8988 | 0.8977 | 0.8971 |
| width of the 90% interval ($) | 399.06 | 493.81 | 571.32 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0505 | [0.0125, 0.0914] | WORKS |
| h1 | 0.0438 | [0.0128, 0.0797] | WORKS |
| h2 | 0.0460 | [0.0058, 0.0842] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.122 / h1 0.123 / h2 0.072) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7097 | 0.7125 | 0.5916 |
| abs(d h1) <= abs(d h2) | 0.6423 | 0.3497 | 0.5686 |
| full chain h0 <= h1 <= h2 | 0.3984 | 0.1464 | 0.3030 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5544 | 0.7533 | 0.6733 | 0.4364 |
| expected if the two signs were independent | 0.4752 | 0.5453 | 0.4885 | 0.2915 |

- P(up) unanimity (all three horizons call the same side): 0.8736

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0812 vs 0.0858 (-0.0046): does not beat, noise (boot z -0.50) | 0.0779 vs 0.0813 (-0.0034): does not beat, noise (boot z -0.41) | 0.0818 vs 0.0696 (+0.0122): beats, noise (boot z +0.94) |
| logreg_lags | direction/auc | 0.5617 vs 0.5660 (-0.0043): does not beat, noise (boot z -0.74) | 0.5580 vs 0.5574 (+0.0006): beats, noise (boot z +0.12) | 0.5620 vs 0.5612 (+0.0008): beats, noise (boot z +0.12) |
| logreg_lags | direction/brier | 0.2479 vs 0.2481 (+0.0002): beats, noise (DM z +1.02) | 0.2479 vs 0.2481 (+0.0001): beats, noise (DM z +0.67) | 0.2477 vs 0.2483 (+0.0006): beats, noise (DM z +1.45) |
| logreg_lags | direction/ece_pos | 0.0178 vs 0.0234 (+0.0056): beats, noise (boot z +1.26) | 0.0171 vs 0.0198 (+0.0027): beats, noise (boot z +0.81) | 0.0142 vs 0.0159 (+0.0017): beats, noise (boot z +0.30) |
| logreg_lags | direction/acc | 0.5398 vs 0.5401 (-0.0003): does not beat, noise (DM z -0.08) | 0.5388 vs 0.5389 (-0.0002): does not beat, noise (DM z -0.05) | 0.5402 vs 0.5330 (+0.0073): beats, noise (DM z +1.20) |
| logreg_lags | direction/bal_acc | 0.5331 vs 0.5326 (+0.0005): beats, noise (boot z +0.15) | 0.5337 vs 0.5330 (+0.0006): beats, noise (boot z +0.17) | 0.5369 vs 0.5286 (+0.0084): beats, noise (boot z +1.38) |
| contrarian | direction/mcc | 0.0812 vs 0.0565 (+0.0246): beats, noise (boot z +1.49) | 0.0779 vs 0.0644 (+0.0135): beats, noise (boot z +0.96) | 0.0818 vs 0.0685 (+0.0133): beats, noise (boot z +0.78) |
| contrarian | direction/auc | 0.5617 vs 0.5454 (+0.0163): beats, noise (boot z +1.55) | 0.5580 vs 0.5580 (-0.0001): does not beat, noise (boot z -0.01) | 0.5620 vs 0.5676 (-0.0056): does not beat, noise (boot z -0.49) |
| contrarian | direction/brier | 0.2479 vs 0.2489 (+0.0010): beats (DM z +2.81) | 0.2479 vs 0.2483 (+0.0003): beats, noise (DM z +1.01) | 0.2477 vs 0.2483 (+0.0006): beats, noise (DM z +1.14) |
| contrarian | direction/ece_pos | 0.0178 vs 0.0145 (-0.0032): does not beat, noise (boot z -0.57) | 0.0171 vs 0.0145 (-0.0025): does not beat, noise (boot z -0.48) | 0.0142 vs 0.0195 (+0.0053): beats, noise (boot z +0.68) |
| contrarian | direction/acc | 0.5398 vs 0.5285 (+0.0113): beats, noise (DM z +1.70) | 0.5388 vs 0.5322 (+0.0065): beats, noise (DM z +1.13) | 0.5402 vs 0.5330 (+0.0073): beats, noise (DM z +0.98) |
| contrarian | direction/bal_acc | 0.5331 vs 0.5206 (+0.0126): beats, noise (boot z +1.91) | 0.5337 vs 0.5264 (+0.0072): beats, noise (boot z +1.20) | 0.5369 vs 0.5288 (+0.0081): beats, noise (boot z +1.07) |
| class_prior | direction/mcc | 0.0812 vs 0.0000 (+0.0812): beats (boot z +3.83) | 0.0779 vs 0.0000 (+0.0779): beats (boot z +3.41) | 0.0818 vs 0.0000 (+0.0818): beats (boot z +3.03) |
| class_prior | direction/auc | 0.5617 vs 0.5000 (+0.0617): beats (boot z +4.88) | 0.5580 vs 0.5000 (+0.0580): beats (boot z +4.39) | 0.5620 vs 0.5000 (+0.0620): beats (boot z +3.99) |
| class_prior | direction/brier | 0.2479 vs 0.2499 (+0.0020): beats (DM z +3.91) | 0.2479 vs 0.2499 (+0.0019): beats (DM z +3.43) | 0.2477 vs 0.2499 (+0.0023): beats (DM z +2.96) |
| class_prior | direction/ece_pos | 0.0178 vs 0.0013 (-0.0165): does not beat, significantly worse (boot z -2.06) | 0.0171 vs 0.0006 (-0.0164): does not beat, noise (boot z -1.84) | 0.0142 vs 0.0003 (-0.0139): does not beat, noise (boot z -1.54) |
| class_prior | direction/acc | 0.5398 vs 0.5116 (+0.0282): beats (DM z +2.76) | 0.5388 vs 0.5102 (+0.0286): beats (DM z +2.43) | 0.5402 vs 0.5077 (+0.0325): beats (DM z +2.24) |
| class_prior | direction/bal_acc | 0.5331 vs 0.5000 (+0.0331): beats (boot z +3.87) | 0.5337 vs 0.5000 (+0.0337): beats (boot z +3.43) | 0.5369 vs 0.5000 (+0.0369): beats (boot z +3.06) |
| zero_delta | delta/rmse | 146.81 vs 146.86 (+0.05, +0.04%): beats, noise (DM z +1.46) | 178.51 vs 178.61 (+0.10, +0.06%): beats, noise (DM z +1.19) | 203.20 vs 203.27 (+0.07, +0.04%): beats, noise (DM z +1.06) |
| zero_delta | delta/mae | 90.98 vs 91.11 (+0.13, +0.14%): beats (DM z +3.82) | 111.58 vs 111.83 (+0.25, +0.23%): beats (DM z +3.58) | 128.83 vs 129.04 (+0.20, +0.16%): beats (DM z +3.62) |
| mean_delta | delta/rmse | 146.81 vs 146.88 (+0.07, +0.05%): beats, noise (DM z +0.61) | 178.51 vs 178.66 (+0.15, +0.08%): beats, noise (DM z +0.61) | 203.20 vs 203.34 (+0.14, +0.07%): beats, noise (DM z +0.43) |
| mean_delta | delta/mae | 90.98 vs 91.16 (+0.18, +0.20%): beats, noise (DM z +1.82) | 111.58 vs 111.89 (+0.31, +0.28%): beats, noise (DM z +1.69) | 128.83 vs 129.17 (+0.33, +0.26%): beats, noise (DM z +1.25) |
| const_var | variance/crps | 68.84 vs 76.99 (+8.15, +10.59%): beats (DM z +19.22) | 85.44 vs 94.18 (+8.74, +9.28%): beats (DM z +13.22) | 97.45 vs 108.15 (+10.70, +9.89%): beats (DM z +12.20) |
| const_var | variance/nll | 6.3503 vs 6.4903 (+0.1400): beats (DM z +2.18) | 6.5817 vs 6.6867 (+0.1049): beats, noise (DM z +1.54) | 6.7712 vs 6.8194 (+0.0482): beats, noise (DM z +0.45) |
| const_var | variance/pit_ks | 0.0805 vs 0.1575 (+0.0771): beats (boot z +8.86) | 0.0801 vs 0.1581 (+0.0780): beats (boot z +7.82) | 0.0688 vs 0.1590 (+0.0902): beats (boot z +7.35) |
| const_var | variance/corr_var_err2_spearman | 0.3278 vs 0.0000 (+0.3278): beats (boot z +13.35) | 0.3070 vs 0.0000 (+0.3070): beats (boot z +11.85) | 0.2997 vs 0.0000 (+0.2997): beats (boot z +10.92) |
| rv_gauss | variance/crps | 68.84 vs 68.14 (-0.70, -1.02%): does not beat, significantly worse (DM z -3.51) | 85.44 vs 83.89 (-1.55, -1.85%): does not beat, significantly worse (DM z -4.96) | 97.45 vs 96.75 (-0.70, -0.72%): does not beat, significantly worse (DM z -2.11) |
| rv_gauss | variance/nll | 6.3503 vs 6.4915 (+0.1412): beats (DM z +2.69) | 6.5817 vs 6.7392 (+0.1575): beats (DM z +2.10) | 6.7712 vs 6.9117 (+0.1405): beats, noise (DM z +1.75) |
| rv_gauss | variance/pit_ks | 0.0805 vs 0.0217 (-0.0588): does not beat, significantly worse (boot z -10.21) | 0.0801 vs 0.0247 (-0.0554): does not beat, significantly worse (boot z -9.02) | 0.0688 vs 0.0252 (-0.0436): does not beat, significantly worse (boot z -5.38) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3278 vs 0.3175 (+0.0104): beats, noise (boot z +1.45) | 0.3070 vs 0.3058 (+0.0012): beats, noise (boot z +0.15) | 0.2997 vs 0.2937 (+0.0059): beats, noise (boot z +0.60) |
| har | variance/crps | 68.84 vs 67.59 (-1.25, -1.85%): does not beat, significantly worse (DM z -6.82) | 85.44 vs 83.16 (-2.28, -2.74%): does not beat, significantly worse (DM z -7.55) | 97.45 vs 95.87 (-1.59, -1.65%): does not beat, significantly worse (DM z -4.99) |
| har | variance/nll | 6.3503 vs 6.4443 (+0.0940): beats, noise (DM z +1.66) | 6.5817 vs 6.6880 (+0.1063): beats, noise (DM z +1.34) | 6.7712 vs 6.8485 (+0.0773): beats, noise (DM z +1.00) |
| har | variance/pit_ks | 0.0805 vs 0.0300 (-0.0505): does not beat, significantly worse (boot z -13.43) | 0.0801 vs 0.0284 (-0.0517): does not beat, significantly worse (boot z -12.23) | 0.0688 vs 0.0321 (-0.0367): does not beat, significantly worse (boot z -7.76) |
| har | variance/corr_var_err2_spearman | 0.3278 vs 0.3328 (-0.0050): does not beat, noise (boot z -0.70) | 0.3070 vs 0.3171 (-0.0101): does not beat, noise (boot z -1.20) | 0.2997 vs 0.3062 (-0.0065): does not beat, noise (boot z -0.67) |

## Backtest (costs included)

- n_trades: 326
- total_return: -0.0210
- sharpe_net: -2.2848
- sharpe_gross: -2.2848
- sortino: -3.0013
- max_drawdown: 0.0605
- hit_rate: 0.5153
- hit_rate_gross: 0.5153
- profit_factor: 0.9357
- avg_hold_bars: 13.0644
- exposure: 0.2868
- turnover: 638.4222
- fees_paid: 0.0000
- traded_notional: 6383846.2872
- breakeven_cost_bps: -0.6575
- gross_edge_per_trade_bps: -0.6140
- costs_paid: 0.0000
- gross_pnl: -209.8704
- net_pnl: -209.8704

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.9380, indicator 61.1487 (clip 20).
Clipped steps over the run: main 2.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8095 / 4.2265 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3398.0000 / 3649.0000 / 3879.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.6927 / 9.3943 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3382.0000 / 3632.0000 / 3821.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.6300 / 7.1344 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3359.0000 / 3696.0000 / 3819.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.3016 / 17.2769 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4043.0000 / 4389.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.9754 / 34.7805 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3382.0000 / 3620.0000 / 3803.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.9202 / 32.3460 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3324.0000 / 3640.0000 / 3803.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 31.9380 / 61.1487 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3544.0000 / 3802.0000 / 3966.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 18.5141 / 35.6539 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3377.0000 / 3634.0000 / 3780.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.869 (corr skip/tower=0.576), h1=0.974 (corr skip/tower=-0.103), h2=0.877 (corr skip/tower=0.222).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-20T17:20:00 .. 2026-03-31T00:50:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5962, long_above 0.5216, short_below 0.4596, median 0.4879. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -2.10% | -2.28 | +6.05% | 326 |
| buy and hold | -3.74% | -2.66 | +9.63% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.56% .. +6.93%) | +0.61% | +0.86 | | |

The random null enters at the strategy's rate (0.0308 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 28% of its seeds on net return, 30% on net Sharpe and 28% on gross return.
