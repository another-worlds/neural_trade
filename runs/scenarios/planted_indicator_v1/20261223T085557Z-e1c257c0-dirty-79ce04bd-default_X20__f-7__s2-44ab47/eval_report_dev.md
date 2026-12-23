# Evaluation report - dev split - run `20261223T085557Z-e1c257c0-dirty-79ce04bd-default_X20__f-7__s2-44ab47`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10095 | 10831 | 11444 |
| n_eff of the scored moves (n scored // bars ahead) | 1009 | 722 | 572 |
| true up-rate | 0.4521 | 0.4385 | 0.4253 |
| calls up (predicted up-rate) | 0.0193 | 0.0318 | 0.0066 |
| accuracy | 0.5524 | 0.5662 | 0.5763 |
| balanced accuracy | 0.5064 | 0.5087 | 0.5026 |
| precision (up) | 0.6154 | 0.5727 | 0.6184 |
| recall / sensitivity (up) | 0.0263 | 0.0415 | 0.0097 |
| specificity (down) | 0.9864 | 0.9758 | 0.9956 |
| F1 (up) | 0.0504 | 0.0774 | 0.0190 |
| MCC | 0.0460 | 0.0490 | 0.0319 |
| AUC | 0.5129 | 0.5194 | 0.5387 |
| AUC unmasked (every bar that moved, no deadband) | 0.5081 | 0.5117 | 0.5297 |
| Brier | 0.2480 | 0.2462 | 0.2449 |
| ECE (positive class) | 0.0290 | 0.0284 | 0.0373 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0479 | 0.0615 | 0.0747 |
| TP / FP / TN / FN | 120 / 75 / 5456 / 4444 | 197 / 147 / 5935 / 4552 | 47 / 29 / 6548 / 4820 |
| Gaussian readout: calls up | 0.1624 | 0.2225 | 0.2554 |
| Gaussian readout: MCC | 0.0723 | 0.0583 | 0.0636 |
| Gaussian readout: AUC | 0.5533 | 0.5324 | 0.5361 |
| Gaussian readout: Brier | 0.2488 | 0.2475 | 0.2478 |
| Gaussian readout: ECE | 0.0501 | 0.0484 | 0.0676 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 172.62 | 209.45 | 240.97 |
| RMSE ($), raw heads | 174.20 | 216.67 | 250.40 |
| RMSE ($), zero prediction | 172.92 | 209.99 | 242.02 |
| MAE ($), served | 119.99 | 146.23 | 170.45 |
| MAE ($), raw heads | 120.00 | 151.87 | 175.71 |
| MAE ($), zero prediction | 120.36 | 146.97 | 171.54 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0034 | 0.0051 | 0.0087 |
| skill vs zero, raw heads | -0.0149 | -0.0646 | -0.0705 |
| EV, served | 0.0022 | 0.0028 | 0.0067 |
| EV, raw heads | -0.0145 | -0.0635 | -0.0750 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0551 | 0.0529 | 0.0845 |
| corr, Spearman, raw heads | 0.0970 | 0.0617 | 0.0838 |
| mean predicted ($), served | -2.45 | -5.17 | -3.96 |
| mean predicted ($), raw heads | -17.65 | -27.64 | -23.38 |
| mean realised ($) | -8.53 | -12.74 | -16.94 |
| share predicted up, raw heads | 0.1571 | 0.2109 | 0.2461 |
| share realised up | 0.4619 | 0.4507 | 0.4370 |
| shrink beta (served = beta x raw, fit on cal) | 0.1388 | 0.1872 | 0.1693 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 89.12 | 107.97 | 126.45 |
| CRPSS vs constant variance | 0.2468 | 0.2598 | 0.2544 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.2594 | 0.2629 | 0.2612 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.2541 | 0.2573 | 0.2551 |
| NLL | 6.5149 | 6.7067 | 6.8557 |
| PIT KS | 0.0908 | 0.0768 | 0.0917 |
| var / err^2 Spearman | 0.3257 | 0.3143 | 0.2966 |
| coverage of the 90% interval | 0.9127 | 0.9154 | 0.9152 |
| width of the 90% interval ($) | 568.72 | 715.16 | 836.80 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0109 | [-0.0563, 0.0402] | NOISE |
| h1 | 0.0017 | [-0.0493, 0.0517] | NOISE |
| h2 | 0.0519 | [-0.0031, 0.1088] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.139 / h1 0.187 / h2 0.169) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7705 | 0.8365 | 0.5994 |
| abs(d h1) <= abs(d h2) | 0.5865 | 0.5210 | 0.5892 |
| full chain h0 <= h1 <= h2 | 0.4128 | 0.3964 | 0.3213 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8586 | 0.8177 | 0.7594 | 0.6746 |
| expected if the two signs were independent | 0.8318 | 0.7726 | 0.7511 | 0.6505 |

- P(up) unanimity (all three horizons call the same side): 0.9761

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0460 vs -0.0004 (+0.0465): beats (boot z +2.01) | 0.0490 vs -0.0190 (+0.0680): beats (boot z +2.09) | 0.0319 vs -0.0161 (+0.0480): beats, noise (boot z +1.77) |
| logreg_lags | direction/auc | 0.5129 vs 0.5115 (+0.0014): beats, noise (boot z +0.23) | 0.5194 vs 0.5130 (+0.0064): beats, noise (boot z +0.73) | 0.5387 vs 0.5132 (+0.0255): beats (boot z +2.77) |
| logreg_lags | direction/brier | 0.2480 vs 0.2475 (-0.0005): does not beat, noise (DM z -1.05) | 0.2462 vs 0.2459 (-0.0003): does not beat, noise (DM z -0.47) | 0.2449 vs 0.2444 (-0.0005): does not beat, noise (DM z -0.65) |
| logreg_lags | direction/ece_pos | 0.0290 vs 0.0073 (-0.0217): does not beat, significantly worse (boot z -2.04) | 0.0284 vs 0.0076 (-0.0208): does not beat, noise (boot z -1.81) | 0.0373 vs 0.0130 (-0.0242): does not beat, significantly worse (boot z -2.36) |
| logreg_lags | direction/acc | 0.5524 vs 0.5474 (+0.0050): beats, noise (DM z +1.51) | 0.5662 vs 0.5609 (+0.0053): beats, noise (DM z +1.00) | 0.5763 vs 0.5744 (+0.0019): beats, noise (DM z +0.87) |
| logreg_lags | direction/bal_acc | 0.5064 vs 0.5000 (+0.0064): beats, noise (boot z +1.58) | 0.5087 vs 0.4994 (+0.0092): beats, noise (boot z +1.49) | 0.5026 vs 0.4997 (+0.0029): beats, noise (boot z +1.12) |
| contrarian | direction/mcc | 0.0460 vs -0.0278 (+0.0738): beats (boot z +2.34) | 0.0490 vs -0.0281 (+0.0771): beats (boot z +2.30) | 0.0319 vs 0.0000 (+0.0319): beats, noise (boot z +1.14) |
| contrarian | direction/auc | 0.5129 vs 0.4896 (+0.0232): beats (boot z +2.05) | 0.5194 vs 0.4989 (+0.0205): beats, noise (boot z +1.65) | 0.5387 vs 0.4914 (+0.0473): beats (boot z +2.68) |
| contrarian | direction/brier | 0.2480 vs 0.2479 (-0.0001): does not beat, noise (DM z -0.08) | 0.2462 vs 0.2461 (-0.0001): does not beat, noise (DM z -0.09) | 0.2449 vs 0.2444 (-0.0005): does not beat, noise (DM z -0.41) |
| contrarian | direction/ece_pos | 0.0290 vs 0.0023 (-0.0267): does not beat, noise (boot z -1.63) | 0.0284 vs 0.0040 (-0.0244): does not beat, noise (boot z -1.34) | 0.0373 vs 0.0010 (-0.0363): does not beat, noise (boot z -1.96) |
| contrarian | direction/acc | 0.5524 vs 0.5462 (+0.0061): beats, noise (DM z +1.65) | 0.5662 vs 0.5602 (+0.0060): beats, noise (DM z +1.16) | 0.5763 vs 0.5747 (+0.0016): beats, noise (DM z +0.70) |
| contrarian | direction/bal_acc | 0.5064 vs 0.4986 (+0.0078): beats, noise (boot z +1.57) | 0.5087 vs 0.4988 (+0.0098): beats, noise (boot z +1.60) | 0.5026 vs 0.5000 (+0.0026): beats, noise (boot z +0.98) |
| class_prior | direction/mcc | 0.0460 vs 0.0000 (+0.0460): beats, noise (boot z +1.46) | 0.0490 vs 0.0000 (+0.0490): beats, noise (boot z +1.51) | 0.0319 vs 0.0000 (+0.0319): beats, noise (boot z +1.14) |
| class_prior | direction/auc | 0.5129 vs 0.5000 (+0.0129): beats, noise (boot z +0.76) | 0.5194 vs 0.5000 (+0.0194): beats, noise (boot z +1.11) | 0.5387 vs 0.5000 (+0.0387): beats (boot z +2.09) |
| class_prior | direction/brier | 0.2480 vs 0.2477 (-0.0003): does not beat, noise (DM z -0.38) | 0.2462 vs 0.2462 (+0.0000): beats, noise (DM z +0.05) | 0.2449 vs 0.2444 (-0.0005): does not beat, noise (DM z -0.37) |
| class_prior | direction/ece_pos | 0.0290 vs 0.0003 (-0.0287): does not beat, noise (boot z -1.82) | 0.0284 vs 0.0015 (-0.0269): does not beat, noise (boot z -1.54) | 0.0373 vs 0.0009 (-0.0363): does not beat, significantly worse (boot z -1.98) |
| class_prior | direction/acc | 0.5524 vs 0.5479 (+0.0045): beats, noise (DM z +1.15) | 0.5662 vs 0.5615 (+0.0046): beats, noise (DM z +0.87) | 0.5763 vs 0.5747 (+0.0016): beats, noise (DM z +0.70) |
| class_prior | direction/bal_acc | 0.5064 vs 0.5000 (+0.0064): beats, noise (boot z +1.27) | 0.5087 vs 0.5000 (+0.0087): beats, noise (boot z +1.38) | 0.5026 vs 0.5000 (+0.0026): beats, noise (boot z +0.98) |
| zero_delta | delta/rmse | 172.62 vs 172.92 (+0.29, +0.17%): beats, noise (DM z +1.61) | 209.45 vs 209.99 (+0.54, +0.26%): beats, noise (DM z +1.15) | 240.97 vs 242.02 (+1.05, +0.43%): beats, noise (DM z +1.58) |
| zero_delta | delta/mae | 119.99 vs 120.36 (+0.37, +0.31%): beats (DM z +3.77) | 146.23 vs 146.97 (+0.74, +0.50%): beats (DM z +2.40) | 170.45 vs 171.54 (+1.10, +0.64%): beats (DM z +2.71) |
| mean_delta | delta/rmse | 172.62 vs 172.72 (+0.10, +0.06%): beats, noise (DM z +0.40) | 209.45 vs 209.63 (+0.18, +0.09%): beats, noise (DM z +0.31) | 240.97 vs 241.47 (+0.50, +0.21%): beats, noise (DM z +0.55) |
| mean_delta | delta/mae | 119.99 vs 119.90 (-0.08, -0.07%): does not beat, noise (DM z -0.44) | 146.23 vs 146.09 (-0.14, -0.10%): does not beat, noise (DM z -0.35) | 170.45 vs 169.93 (-0.52, -0.30%): does not beat, noise (DM z -0.81) |
| const_var | variance/crps | 89.12 vs 118.33 (+29.20, +24.68%): beats (DM z +40.84) | 107.97 vs 145.87 (+37.90, +25.98%): beats (DM z +31.86) | 126.45 vs 169.60 (+43.15, +25.44%): beats (DM z +27.82) |
| const_var | variance/nll | 6.5149 vs 6.9824 (+0.4676): beats (DM z +13.69) | 6.7067 vs 7.1949 (+0.4882): beats (DM z +9.78) | 6.8557 vs 7.3457 (+0.4900): beats (DM z +12.52) |
| const_var | variance/pit_ks | 0.0908 vs 0.2226 (+0.1319): beats (boot z +14.26) | 0.0768 vs 0.2302 (+0.1534): beats (boot z +13.35) | 0.0917 vs 0.2298 (+0.1381): beats (boot z +9.63) |
| const_var | variance/corr_var_err2_spearman | 0.3257 vs 0.0000 (+0.3257): beats (boot z +15.88) | 0.3143 vs 0.0000 (+0.3143): beats (boot z +13.50) | 0.2966 vs 0.0000 (+0.2966): beats (boot z +11.20) |
| rv_gauss | variance/crps | 89.12 vs 88.26 (-0.86, -0.98%): does not beat, significantly worse (DM z -3.18) | 107.97 vs 108.33 (+0.37, +0.34%): beats, noise (DM z +0.87) | 126.45 vs 126.34 (-0.11, -0.08%): does not beat, noise (DM z -0.17) |
| rv_gauss | variance/nll | 6.5149 vs 6.5565 (+0.0416): beats, noise (DM z +1.25) | 6.7067 vs 6.7635 (+0.0568): beats (DM z +2.41) | 6.8557 vs 6.9026 (+0.0469): beats, noise (DM z +1.70) |
| rv_gauss | variance/pit_ks | 0.0908 vs 0.0450 (-0.0457): does not beat, significantly worse (boot z -8.14) | 0.0768 vs 0.0612 (-0.0156): does not beat, significantly worse (boot z -2.70) | 0.0917 vs 0.0727 (-0.0190): does not beat, significantly worse (boot z -3.15) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3257 vs 0.2900 (+0.0357): beats (boot z +3.42) | 0.3143 vs 0.2736 (+0.0406): beats (boot z +3.10) | 0.2966 vs 0.2585 (+0.0382): beats (boot z +2.59) |
| har | variance/crps | 89.12 vs 87.63 (-1.49, -1.70%): does not beat, significantly worse (DM z -6.03) | 107.97 vs 107.52 (-0.45, -0.42%): does not beat, noise (DM z -1.04) | 126.45 vs 125.30 (-1.15, -0.92%): does not beat, noise (DM z -1.80) |
| har | variance/nll | 6.5149 vs 6.5021 (-0.0128): does not beat, noise (DM z -0.56) | 6.7067 vs 6.7084 (+0.0017): beats, noise (DM z +0.13) | 6.8557 vs 6.8480 (-0.0077): does not beat, noise (DM z -0.48) |
| har | variance/pit_ks | 0.0908 vs 0.0494 (-0.0414): does not beat, significantly worse (boot z -7.29) | 0.0768 vs 0.0679 (-0.0090): does not beat, noise (boot z -1.59) | 0.0917 vs 0.0760 (-0.0156): does not beat, significantly worse (boot z -2.74) |
| har | variance/corr_var_err2_spearman | 0.3257 vs 0.3065 (+0.0193): beats, noise (boot z +1.90) | 0.3143 vs 0.2867 (+0.0276): beats (boot z +2.00) | 0.2966 vs 0.2743 (+0.0223): beats, noise (boot z +1.38) |

## Backtest (costs included)

- n_trades: 301
- total_return: 0.0107
- sharpe_net: 1.6396
- sharpe_gross: 1.6396
- sortino: 2.2902
- max_drawdown: 0.0423
- hit_rate: 0.5017
- hit_rate_gross: 0.5017
- profit_factor: 1.0397
- avg_hold_bars: 13.0731
- exposure: 0.2650
- turnover: 610.3667
- fees_paid: 0.0000
- traded_notional: 6103414.1855
- breakeven_cost_bps: 0.3509
- gross_edge_per_trade_bps: 0.3809
- costs_paid: 0.0000
- gross_pnl: 107.0884
- net_pnl: 107.0884

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 37.2757, indicator 61.8541 (clip 20).
Clipped steps over the run: main 2.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 37.2757 / 11.7854 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 4067.0000 / 4251.0000 / 4407.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6691 / 2.4408 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4097.0000 / 4245.0000 / 4404.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.5852 / 6.4001 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4046.0000 / 4292.0000 / 4408.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 14.3159 / 11.2623 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4891.0000 / 5152.0000 / 5255.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.4021 / 10.1121 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4072.0000 / 4253.0000 / 4375.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.9977 / 6.5708 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4044.0000 / 4251.0000 / 4362.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 19.3757 / 61.8541 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4240.0000 / 4427.0000 / 4585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 20.1403 / 25.9229 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 4083.0000 / 4292.0000 / 4377.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 15.2160 / 20.6814 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4046.0000 / 4254.0000 / 4386.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 2 | p_up_collapsed | soft | 0.0016 | < 0.0200 | P(up) collapsed to one side: the direction head predicts a constant class | val_pred_up_rate_h*, val_mean_dir_prob_h*; the direction head and its skip; the temperature fit |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.535 (corr skip/tower=0.081), h1=0.243 (corr skip/tower=0.054), h2=0.433 (corr skip/tower=0.284).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2041, long_above 0.4869, short_below 0.4584, median 0.4687. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.07% | +1.64 | +4.23% | 301 |
| buy and hold | -11.81% | -10.77 | +15.47% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.49% .. +5.85%) | +0.68% | +1.17 | | |

The random null enters at the strategy's rate (0.0276 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 54% of its seeds on net return, 49% on net Sharpe and 54% on gross return.
