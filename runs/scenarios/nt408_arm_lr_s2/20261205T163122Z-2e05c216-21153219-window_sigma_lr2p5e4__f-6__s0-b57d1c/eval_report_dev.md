# Evaluation report - dev split - run `20261205T163122Z-2e05c216-21153219-window_sigma_lr2p5e4__f-6__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.3896 | 0.3636 | 0.3463 |
| accuracy | 0.5166 | 0.5272 | 0.5312 |
| balanced accuracy | 0.5149 | 0.5263 | 0.5293 |
| precision (up) | 0.5116 | 0.5327 | 0.5362 |
| recall / sensitivity (up) | 0.4048 | 0.3900 | 0.3760 |
| specificity (down) | 0.6250 | 0.6625 | 0.6827 |
| F1 (up) | 0.4520 | 0.4503 | 0.4420 |
| MCC | 0.0306 | 0.0546 | 0.0616 |
| AUC | 0.5179 | 0.5242 | 0.5226 |
| AUC unmasked (every bar that moved, no deadband) | 0.5147 | 0.5199 | 0.5198 |
| Brier | 0.2496 | 0.2495 | 0.2496 |
| ECE (positive class) | 0.0014 | 0.0102 | 0.0148 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1764 / 1684 / 2807 / 2594 | 1913 / 1678 / 3294 / 2992 | 1961 / 1696 / 3649 / 3255 |
| Gaussian readout: calls up | 0.2681 | 0.2062 | 0.2065 |
| Gaussian readout: MCC | 0.0412 | 0.0593 | 0.0490 |
| Gaussian readout: AUC | 0.5216 | 0.5329 | 0.5394 |
| Gaussian readout: Brier | 0.2498 | 0.2496 | 0.2494 |
| Gaussian readout: ECE | 0.0150 | 0.0171 | 0.0080 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.62 | 125.43 | 142.41 |
| RMSE ($), raw heads | 105.06 | 126.20 | 144.18 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.81 | 88.47 | 101.74 |
| MAE ($), raw heads | 73.08 | 89.11 | 103.17 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0000 | 0.0010 | -0.0001 |
| skill vs zero, raw heads | -0.0085 | -0.0112 | -0.0251 |
| EV, served | -0.0002 | 0.0004 | -0.0011 |
| EV, raw heads | -0.0090 | -0.0099 | -0.0230 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0025 | 0.0212 | 0.0013 |
| corr, Spearman, raw heads | 0.0233 | 0.0439 | 0.0534 |
| mean predicted ($), served | -0.59 | -1.52 | -3.04 |
| mean predicted ($), raw heads | -3.26 | -9.53 | -13.34 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.2436 | 0.1910 | 0.1974 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.1815 | 0.1594 | 0.2276 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 54.05 | 65.64 | 74.97 |
| CRPSS vs constant variance | 0.1070 | 0.1043 | 0.1040 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 5.9853 | 6.1808 | 6.3173 |
| PIT KS | 0.0569 | 0.0599 | 0.0453 |
| var / err^2 Spearman | 0.2767 | 0.2695 | 0.2591 |
| coverage of the 90% interval | 0.8991 | 0.9017 | 0.9067 |
| width of the 90% interval ($) | 325.84 | 401.90 | 464.69 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0127 | [-0.0320, 0.0550] | NOISE |
| h1 | 0.0025 | [-0.0480, 0.0526] | NOISE |
| h2 | -0.0163 | [-0.0690, 0.0333] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.182 / h1 0.159 / h2 0.228) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8430 | 0.7989 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.7228 | 0.8426 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.5931 | 0.6691 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6983 | 0.7195 | 0.7616 | 0.6022 |
| expected if the two signs were independent | 0.5775 | 0.6005 | 0.6060 | 0.4689 |

- P(up) unanimity (all three horizons call the same side): 0.9235

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0306 vs 0.0439 (-0.0134): does not beat, noise (boot z -0.74) | 0.0546 vs 0.0607 (-0.0061): does not beat, noise (boot z -0.31) | 0.0616 vs 0.0425 (+0.0191): beats, noise (boot z +0.87) |
| logreg_lags | direction/auc | 0.5179 vs 0.5174 (+0.0005): beats, noise (boot z +0.12) | 0.5242 vs 0.5211 (+0.0031): beats, noise (boot z +0.69) | 0.5226 vs 0.5162 (+0.0064): beats, noise (boot z +1.27) |
| logreg_lags | direction/brier | 0.2496 vs 0.2497 (+0.0001): beats, noise (DM z +0.12) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +0.91) | 0.2496 vs 0.2506 (+0.0010): beats, noise (DM z +1.22) |
| logreg_lags | direction/ece_pos | 0.0014 vs 0.0087 (+0.0073): beats, noise (boot z +0.89) | 0.0102 vs 0.0184 (+0.0082): beats, noise (boot z +0.77) | 0.0148 vs 0.0215 (+0.0067): beats, noise (boot z +0.41) |
| logreg_lags | direction/acc | 0.5166 vs 0.5223 (-0.0058): does not beat, noise (DM z -0.59) | 0.5272 vs 0.5269 (+0.0003): beats, noise (DM z +0.03) | 0.5312 vs 0.5205 (+0.0107): beats, noise (DM z +0.99) |
| logreg_lags | direction/bal_acc | 0.5149 vs 0.5180 (-0.0031): does not beat, noise (boot z -0.37) | 0.5263 vs 0.5250 (+0.0013): beats, noise (boot z +0.14) | 0.5293 vs 0.5167 (+0.0126): beats, noise (boot z +1.26) |
| contrarian | direction/mcc | 0.0306 vs 0.0393 (-0.0088): does not beat, noise (boot z -0.38) | 0.0546 vs 0.0507 (+0.0039): beats, noise (boot z +0.15) | 0.0616 vs 0.0357 (+0.0259): beats, noise (boot z +1.09) |
| contrarian | direction/auc | 0.5179 vs 0.5289 (-0.0110): does not beat, noise (boot z -0.79) | 0.5242 vs 0.5290 (-0.0049): does not beat, noise (boot z -0.33) | 0.5226 vs 0.5191 (+0.0035): beats, noise (boot z +0.24) |
| contrarian | direction/brier | 0.2496 vs 0.2491 (-0.0005): does not beat, noise (DM z -1.03) | 0.2495 vs 0.2491 (-0.0004): does not beat, noise (DM z -0.77) | 0.2496 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.02) |
| contrarian | direction/ece_pos | 0.0014 vs 0.0101 (+0.0087): beats, noise (boot z +1.02) | 0.0102 vs 0.0128 (+0.0026): beats, noise (boot z +0.31) | 0.0148 vs 0.0056 (-0.0092): does not beat, noise (boot z -1.05) |
| contrarian | direction/acc | 0.5166 vs 0.5210 (-0.0044): does not beat, noise (DM z -0.40) | 0.5272 vs 0.5256 (+0.0016): beats, noise (DM z +0.13) | 0.5312 vs 0.5187 (+0.0125): beats, noise (DM z +1.08) |
| contrarian | direction/bal_acc | 0.5149 vs 0.5189 (-0.0040): does not beat, noise (boot z -0.36) | 0.5263 vs 0.5250 (+0.0013): beats, noise (boot z +0.10) | 0.5293 vs 0.5175 (+0.0118): beats, noise (boot z +1.03) |
| class_prior | direction/mcc | 0.0306 vs 0.0000 (+0.0306): beats, noise (boot z +1.26) | 0.0546 vs 0.0000 (+0.0546): beats, noise (boot z +1.95) | 0.0616 vs 0.0000 (+0.0616): beats (boot z +1.98) |
| class_prior | direction/auc | 0.5179 vs 0.5000 (+0.0179): beats, noise (boot z +1.20) | 0.5242 vs 0.5000 (+0.0242): beats, noise (boot z +1.36) | 0.5226 vs 0.5000 (+0.0226): beats, noise (boot z +1.12) |
| class_prior | direction/brier | 0.2496 vs 0.2500 (+0.0003): beats, noise (DM z +0.55) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.80) | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.64) |
| class_prior | direction/ece_pos | 0.0014 vs 0.0035 (+0.0020): beats, noise (boot z +0.32) | 0.0102 vs 0.0002 (-0.0100): does not beat, noise (boot z -1.21) | 0.0148 vs 0.0021 (-0.0127): does not beat, noise (boot z -1.20) |
| class_prior | direction/acc | 0.5166 vs 0.5075 (+0.0090): beats, noise (DM z +0.57) | 0.5272 vs 0.5034 (+0.0238): beats, noise (DM z +1.40) | 0.5312 vs 0.5061 (+0.0251): beats, noise (DM z +1.39) |
| class_prior | direction/bal_acc | 0.5149 vs 0.5000 (+0.0149): beats, noise (boot z +1.26) | 0.5263 vs 0.5000 (+0.0263): beats, noise (boot z +1.96) | 0.5293 vs 0.5000 (+0.0293): beats (boot z +2.00) |
| zero_delta | delta/rmse | 104.62 vs 104.62 (+0.00, +0.00%): beats, noise (DM z +0.01) | 125.43 vs 125.50 (+0.06, +0.05%): beats, noise (DM z +0.69) | 142.41 vs 142.40 (-0.01, -0.00%): does not beat, noise (DM z -0.03) |
| zero_delta | delta/mae | 72.81 vs 72.82 (+0.02, +0.02%): beats, noise (DM z +0.49) | 88.47 vs 88.53 (+0.06, +0.07%): beats, noise (DM z +0.91) | 101.74 vs 101.73 (-0.00, -0.00%): does not beat, noise (DM z -0.02) |
| mean_delta | delta/rmse | 104.62 vs 104.64 (+0.02, +0.02%): beats, noise (DM z +0.36) | 125.43 vs 125.54 (+0.11, +0.08%): beats, noise (DM z +0.96) | 142.41 vs 142.47 (+0.06, +0.04%): beats, noise (DM z +0.25) |
| mean_delta | delta/mae | 72.81 vs 72.83 (+0.02, +0.03%): beats, noise (DM z +0.54) | 88.47 vs 88.54 (+0.07, +0.08%): beats, noise (DM z +0.86) | 101.74 vs 101.75 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| const_var | variance/crps | 54.05 vs 60.52 (+6.47, +10.70%): beats (DM z +20.66) | 65.64 vs 73.28 (+7.64, +10.43%): beats (DM z +16.47) | 74.97 vs 83.67 (+8.70, +10.40%): beats (DM z +13.69) |
| const_var | variance/nll | 5.9853 vs 6.2182 (+0.2330): beats (DM z +13.13) | 6.1808 vs 6.4110 (+0.2301): beats (DM z +11.76) | 6.3173 vs 6.5428 (+0.2256): beats (DM z +9.26) |
| const_var | variance/pit_ks | 0.0569 vs 0.1580 (+0.1011): beats (boot z +15.99) | 0.0599 vs 0.1594 (+0.0995): beats (boot z +14.43) | 0.0453 vs 0.1590 (+0.1137): beats (boot z +12.46) |
| const_var | variance/corr_var_err2_spearman | 0.2767 vs 0.0000 (+0.2767): beats (boot z +11.31) | 0.2695 vs 0.0000 (+0.2695): beats (boot z +9.95) | 0.2591 vs 0.0000 (+0.2591): beats (boot z +8.50) |
| rv_gauss | variance/crps | 54.05 vs 53.56 (-0.49, -0.92%): does not beat, significantly worse (DM z -4.48) | 65.64 vs 64.99 (-0.65, -1.00%): does not beat, significantly worse (DM z -3.96) | 74.97 vs 74.54 (-0.43, -0.58%): does not beat, significantly worse (DM z -2.32) |
| rv_gauss | variance/nll | 5.9853 vs 6.0292 (+0.0440): beats (DM z +3.01) | 6.1808 vs 6.2250 (+0.0442): beats (DM z +2.66) | 6.3173 vs 6.3620 (+0.0447): beats (DM z +2.87) |
| rv_gauss | variance/pit_ks | 0.0569 vs 0.0283 (-0.0286): does not beat, significantly worse (boot z -3.94) | 0.0599 vs 0.0281 (-0.0317): does not beat, significantly worse (boot z -3.65) | 0.0453 vs 0.0272 (-0.0181): does not beat, noise (boot z -1.81) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2767 vs 0.2814 (-0.0048): does not beat, noise (boot z -1.44) | 0.2695 vs 0.2695 (-0.0000): does not beat, noise (boot z -0.00) | 0.2591 vs 0.2566 (+0.0025): beats, noise (boot z +0.94) |
| har | variance/crps | 54.05 vs 53.30 (-0.75, -1.41%): does not beat, significantly worse (DM z -5.75) | 65.64 vs 64.58 (-1.06, -1.64%): does not beat, significantly worse (DM z -5.31) | 74.97 vs 73.98 (-0.99, -1.33%): does not beat, significantly worse (DM z -4.09) |
| har | variance/nll | 5.9853 vs 5.9896 (+0.0043): beats, noise (DM z +0.33) | 6.1808 vs 6.1769 (-0.0039): does not beat, noise (DM z -0.30) | 6.3173 vs 6.3060 (-0.0113): does not beat, noise (DM z -1.04) |
| har | variance/pit_ks | 0.0569 vs 0.0229 (-0.0340): does not beat, significantly worse (boot z -6.72) | 0.0599 vs 0.0220 (-0.0378): does not beat, significantly worse (boot z -6.96) | 0.0453 vs 0.0213 (-0.0241): does not beat, significantly worse (boot z -3.72) |
| har | variance/corr_var_err2_spearman | 0.2767 vs 0.3020 (-0.0253): does not beat, significantly worse (boot z -2.95) | 0.2695 vs 0.2984 (-0.0289): does not beat, significantly worse (boot z -3.16) | 0.2591 vs 0.2894 (-0.0303): does not beat, significantly worse (boot z -2.85) |

## Backtest (costs included)

- n_trades: 348
- total_return: 0.0485
- sharpe_net: 7.9384
- sharpe_gross: 7.9384
- sortino: 11.1804
- max_drawdown: 0.0276
- hit_rate: 0.5517
- hit_rate_gross: 0.5517
- profit_factor: 1.2209
- avg_hold_bars: 13.7759
- exposure: 0.3229
- turnover: 718.3609
- fees_paid: 0.0000
- traded_notional: 7183953.1905
- breakeven_cost_bps: 1.3495
- gross_edge_per_trade_bps: 1.3769
- costs_paid: 0.0000
- gross_pnl: 484.7399
- net_pnl: 484.7399

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 28.4353, indicator 172.3086 (clip 20).
Clipped steps over the run: main 1.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.4353 / 20.7270 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.1928 / 2.9540 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.3111 / 3.6907 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 2.6578 / 17.5042 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 6.3675 / 10.5292 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 9.2883 / 172.3086 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 7.4236 / 20.2743 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 9.1928 / 40.2533 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 17.6201 / 37.7557 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3762.0000 / 4066.0000 / 4220.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.992 (corr skip/tower=0.481), h1=0.990 (corr skip/tower=0.534), h2=0.979 (corr skip/tower=0.676).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3636, long_above 0.5161, short_below 0.4655, median 0.4902. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.85% | +7.94 | +2.76% | 348 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.60% .. +4.01%) | -0.21% | -0.36 | | |

The random null enters at the strategy's rate (0.0346 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 96% of its seeds on net return, 94% on net Sharpe and 96% on gross return.
