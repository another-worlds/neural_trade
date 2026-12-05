# Evaluation report - dev split - run `20261205T065530Z-c0d9ba12-a7f86fd3-window_sigma__f-4__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5256 | 0.5113 | 0.4493 |
| accuracy | 0.5191 | 0.5243 | 0.5232 |
| balanced accuracy | 0.5194 | 0.5243 | 0.5233 |
| precision (up) | 0.5110 | 0.5247 | 0.5272 |
| recall / sensitivity (up) | 0.5453 | 0.5356 | 0.4726 |
| specificity (down) | 0.4936 | 0.5130 | 0.5741 |
| F1 (up) | 0.5276 | 0.5301 | 0.4984 |
| MCC | 0.0389 | 0.0486 | 0.0469 |
| AUC | 0.5284 | 0.5353 | 0.5350 |
| AUC unmasked (every bar that moved, no deadband) | 0.5238 | 0.5340 | 0.5356 |
| Brier | 0.2493 | 0.2492 | 0.2491 |
| ECE (positive class) | 0.0086 | 0.0074 | 0.0044 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2382 / 2279 / 2221 / 1986 | 2625 / 2378 / 2505 / 2276 | 2449 / 2196 / 2960 / 2733 |
| Gaussian readout: calls up | 0.9286 | 0.8071 | 0.7616 |
| Gaussian readout: MCC | -0.0098 | 0.0110 | 0.0162 |
| Gaussian readout: AUC | 0.5067 | 0.5158 | 0.5127 |
| Gaussian readout: Brier | 0.2501 | 0.2499 | 0.2500 |
| Gaussian readout: ECE | 0.0145 | 0.0018 | 0.0060 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.90 | 107.43 | 123.47 |
| RMSE ($), raw heads | 87.88 | 107.38 | 123.68 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.30 | 85.73 |
| MAE ($), raw heads | 60.70 | 74.44 | 86.10 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0009 | 0.0007 | 0.0010 |
| skill vs zero, raw heads | 0.0013 | 0.0017 | -0.0023 |
| EV, served | 0.0007 | 0.0006 | 0.0007 |
| EV, raw heads | 0.0016 | 0.0021 | -0.0018 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0402 | 0.0469 | 0.0264 |
| corr, Spearman, raw heads | -0.0016 | 0.0135 | 0.0095 |
| mean predicted ($), served | 0.83 | 0.53 | 1.73 |
| mean predicted ($), raw heads | 3.09 | 4.59 | 6.06 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.8985 | 0.7917 | 0.7484 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.2673 | 0.1165 | 0.2851 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.68 | 54.91 | 63.36 |
| CRPSS vs constant variance | 0.0567 | 0.0515 | 0.0495 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.8073 | 6.0148 | 6.1652 |
| PIT KS | 0.0365 | 0.0322 | 0.0346 |
| var / err^2 Spearman | 0.3346 | 0.3165 | 0.3204 |
| coverage of the 90% interval | 0.8925 | 0.8936 | 0.8954 |
| width of the 90% interval ($) | 264.15 | 329.96 | 381.53 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0205 | [-0.0090, 0.0475] | NOISE |
| h1 | 0.0417 | [0.0110, 0.0717] | WORKS |
| h2 | 0.0375 | [0.0025, 0.0725] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.267 / h1 0.116 / h2 0.285) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7706 | 0.3321 | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.6630 | 0.8750 | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.4770 | 0.2736 | 0.3090 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5423 | 0.5616 | 0.5766 | 0.3439 |
| expected if the two signs were independent | 0.5277 | 0.5129 | 0.4784 | 0.2806 |

- P(up) unanimity (all three horizons call the same side): 0.7484

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0389 vs 0.0405 (-0.0015): does not beat, noise (boot z -0.27) | 0.0486 vs 0.0507 (-0.0020): does not beat, noise (boot z -0.25) | 0.0469 vs 0.0409 (+0.0060): beats, noise (boot z +0.61) |
| logreg_lags | direction/auc | 0.5284 vs 0.5252 (+0.0032): beats, noise (boot z +0.84) | 0.5353 vs 0.5308 (+0.0045): beats, noise (boot z +0.96) | 0.5350 vs 0.5261 (+0.0089): beats, noise (boot z +1.50) |
| logreg_lags | direction/brier | 0.2493 vs 0.2495 (+0.0002): beats, noise (DM z +0.48) | 0.2492 vs 0.2493 (+0.0001): beats, noise (DM z +0.35) | 0.2491 vs 0.2494 (+0.0004): beats, noise (DM z +0.98) |
| logreg_lags | direction/ece_pos | 0.0086 vs 0.0108 (+0.0021): beats, noise (boot z +0.75) | 0.0074 vs 0.0098 (+0.0024): beats, noise (boot z +0.73) | 0.0044 vs 0.0047 (+0.0003): beats, noise (boot z +0.10) |
| logreg_lags | direction/acc | 0.5191 vs 0.5201 (-0.0010): does not beat, noise (DM z -0.35) | 0.5243 vs 0.5253 (-0.0010): does not beat, noise (DM z -0.26) | 0.5232 vs 0.5204 (+0.0028): beats, noise (DM z +0.53) |
| logreg_lags | direction/bal_acc | 0.5194 vs 0.5202 (-0.0008): does not beat, noise (boot z -0.27) | 0.5243 vs 0.5253 (-0.0010): does not beat, noise (boot z -0.25) | 0.5233 vs 0.5204 (+0.0029): beats, noise (boot z +0.59) |
| contrarian | direction/mcc | 0.0389 vs 0.0385 (+0.0004): beats, noise (boot z +0.03) | 0.0486 vs 0.0359 (+0.0127): beats, noise (boot z +0.87) | 0.0469 vs 0.0339 (+0.0131): beats, noise (boot z +0.88) |
| contrarian | direction/auc | 0.5284 vs 0.5223 (+0.0061): beats, noise (boot z +0.84) | 0.5353 vs 0.5263 (+0.0090): beats, noise (boot z +1.15) | 0.5350 vs 0.5240 (+0.0110): beats, noise (boot z +1.33) |
| contrarian | direction/brier | 0.2493 vs 0.2498 (+0.0004): beats, noise (DM z +1.20) | 0.2492 vs 0.2494 (+0.0003): beats, noise (DM z +0.71) | 0.2491 vs 0.2495 (+0.0005): beats, noise (DM z +1.17) |
| contrarian | direction/ece_pos | 0.0086 vs 0.0104 (+0.0018): beats, noise (boot z +0.42) | 0.0074 vs 0.0039 (-0.0035): does not beat, noise (boot z -0.67) | 0.0044 vs 0.0028 (-0.0016): does not beat, noise (boot z -0.33) |
| contrarian | direction/acc | 0.5191 vs 0.5192 (-0.0001): does not beat, noise (DM z -0.02) | 0.5243 vs 0.5180 (+0.0063): beats, noise (DM z +0.85) | 0.5232 vs 0.5168 (+0.0064): beats, noise (DM z +0.83) |
| contrarian | direction/bal_acc | 0.5194 vs 0.5193 (+0.0002): beats, noise (boot z +0.03) | 0.5243 vs 0.5180 (+0.0063): beats, noise (boot z +0.87) | 0.5233 vs 0.5169 (+0.0064): beats, noise (boot z +0.87) |
| class_prior | direction/mcc | 0.0389 vs 0.0000 (+0.0389): beats, noise (boot z +1.71) | 0.0486 vs 0.0000 (+0.0486): beats (boot z +2.10) | 0.0469 vs 0.0000 (+0.0469): beats, noise (boot z +1.87) |
| class_prior | direction/auc | 0.5284 vs 0.5000 (+0.0284): beats (boot z +2.03) | 0.5353 vs 0.5000 (+0.0353): beats (boot z +2.41) | 0.5350 vs 0.5000 (+0.0350): beats (boot z +2.16) |
| class_prior | direction/brier | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +1.28) | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.48) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.34) |
| class_prior | direction/ece_pos | 0.0086 vs 0.0078 (-0.0008): does not beat, noise (boot z -0.16) | 0.0074 vs 0.0001 (-0.0073): does not beat, noise (boot z -1.05) | 0.0044 vs 0.0019 (-0.0024): does not beat, noise (boot z -0.40) |
| class_prior | direction/acc | 0.5191 vs 0.4926 (+0.0265): beats, noise (DM z +1.55) | 0.5243 vs 0.5009 (+0.0234): beats, noise (DM z +1.23) | 0.5232 vs 0.4987 (+0.0245): beats, noise (DM z +1.20) |
| class_prior | direction/bal_acc | 0.5194 vs 0.5000 (+0.0194): beats, noise (boot z +1.71) | 0.5243 vs 0.5000 (+0.0243): beats (boot z +2.10) | 0.5233 vs 0.5000 (+0.0233): beats, noise (boot z +1.87) |
| zero_delta | delta/rmse | 87.90 vs 87.94 (+0.04, +0.04%): beats, noise (DM z +1.04) | 107.43 vs 107.47 (+0.04, +0.04%): beats, noise (DM z +1.25) | 123.47 vs 123.54 (+0.06, +0.05%): beats, noise (DM z +0.51) |
| zero_delta | delta/mae | 60.64 vs 60.64 (-0.00, -0.00%): does not beat, noise (DM z -0.08) | 74.30 vs 74.31 (+0.01, +0.01%): beats, noise (DM z +0.30) | 85.73 vs 85.71 (-0.02, -0.02%): does not beat, noise (DM z -0.27) |
| mean_delta | delta/rmse | 87.90 vs 87.95 (+0.05, +0.06%): beats, noise (DM z +1.01) | 107.43 vs 107.49 (+0.06, +0.06%): beats, noise (DM z +1.08) | 123.47 vs 123.58 (+0.10, +0.08%): beats, noise (DM z +0.63) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.02) | 74.30 vs 74.31 (+0.01, +0.01%): beats, noise (DM z +0.20) | 85.73 vs 85.74 (+0.00, +0.00%): beats, noise (DM z +0.02) |
| const_var | variance/crps | 44.68 vs 47.37 (+2.69, +5.67%): beats (DM z +12.76) | 54.91 vs 57.89 (+2.98, +5.15%): beats (DM z +9.79) | 63.36 vs 66.66 (+3.30, +4.95%): beats (DM z +8.02) |
| const_var | variance/nll | 5.8073 vs 5.9261 (+0.1187): beats (DM z +4.08) | 6.0148 vs 6.1233 (+0.1085): beats (DM z +3.38) | 6.1652 vs 6.2611 (+0.0959): beats (DM z +2.65) |
| const_var | variance/pit_ks | 0.0365 vs 0.1063 (+0.0698): beats (boot z +8.82) | 0.0322 vs 0.1055 (+0.0733): beats (boot z +10.35) | 0.0346 vs 0.1009 (+0.0663): beats (boot z +7.43) |
| const_var | variance/corr_var_err2_spearman | 0.3346 vs 0.0000 (+0.3346): beats (boot z +12.37) | 0.3165 vs 0.0000 (+0.3165): beats (boot z +11.04) | 0.3204 vs 0.0000 (+0.3204): beats (boot z +10.45) |
| rv_gauss | variance/crps | 44.68 vs 44.59 (-0.09, -0.21%): does not beat, noise (DM z -1.60) | 54.91 vs 54.83 (-0.08, -0.14%): does not beat, noise (DM z -1.01) | 63.36 vs 63.32 (-0.04, -0.07%): does not beat, noise (DM z -0.47) |
| rv_gauss | variance/nll | 5.8073 vs 5.8784 (+0.0711): beats (DM z +3.77) | 6.0148 vs 6.0907 (+0.0760): beats (DM z +3.38) | 6.1652 vs 6.2328 (+0.0677): beats (DM z +3.19) |
| rv_gauss | variance/pit_ks | 0.0365 vs 0.0261 (-0.0104): does not beat, noise (boot z -1.22) | 0.0322 vs 0.0267 (-0.0055): does not beat, noise (boot z -0.63) | 0.0346 vs 0.0246 (-0.0100): does not beat, noise (boot z -1.09) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3346 vs 0.3373 (-0.0028): does not beat, noise (boot z -1.64) | 0.3165 vs 0.3188 (-0.0022): does not beat, noise (boot z -1.66) | 0.3204 vs 0.3207 (-0.0003): does not beat, noise (boot z -0.13) |
| har | variance/crps | 44.68 vs 44.28 (-0.40, -0.91%): does not beat, significantly worse (DM z -5.53) | 54.91 vs 54.40 (-0.51, -0.93%): does not beat, significantly worse (DM z -4.95) | 63.36 vs 62.77 (-0.60, -0.95%): does not beat, significantly worse (DM z -4.49) |
| har | variance/nll | 5.8073 vs 5.7795 (-0.0279): does not beat, significantly worse (DM z -2.04) | 6.0148 vs 5.9815 (-0.0333): does not beat, significantly worse (DM z -2.10) | 6.1652 vs 6.1226 (-0.0426): does not beat, significantly worse (DM z -2.47) |
| har | variance/pit_ks | 0.0365 vs 0.0172 (-0.0193): does not beat, significantly worse (boot z -4.74) | 0.0322 vs 0.0166 (-0.0156): does not beat, significantly worse (boot z -4.39) | 0.0346 vs 0.0214 (-0.0132): does not beat, significantly worse (boot z -2.54) |
| har | variance/corr_var_err2_spearman | 0.3346 vs 0.3574 (-0.0228): does not beat, significantly worse (boot z -3.57) | 0.3165 vs 0.3401 (-0.0236): does not beat, significantly worse (boot z -3.09) | 0.3204 vs 0.3431 (-0.0227): does not beat, significantly worse (boot z -2.38) |

## Backtest (costs included)

- n_trades: 612
- total_return: -0.0003
- sharpe_net: 0.0579
- sharpe_gross: 0.0579
- sortino: 0.0784
- max_drawdown: 0.0293
- hit_rate: 0.6144
- hit_rate_gross: 0.6144
- profit_factor: 0.9990
- avg_hold_bars: 9.8203
- exposure: 0.4047
- turnover: 1216.2944
- fees_paid: 0.0000
- traded_notional: 12163019.5178
- breakeven_cost_bps: -0.0054
- gross_edge_per_trade_bps: 0.0051
- costs_paid: 0.0000
- gross_pnl: -3.2573
- net_pnl: -3.2573

## Training health

7 epoch(s). Pre-clip gradient norm maximum over the run: main 91.3190, indicator 192.4892 (clip 20).
Clipped steps over the run: main 6.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.4451 / 5.0179 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.8694 / 1.4042 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.1969 / 19.0271 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 15.8543 / 10.4185 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 91.3190 / 192.4892 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 21.5969 / 40.5974 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 35.3955 / 50.4536 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.998 (corr skip/tower=0.094), h1=1.000 (corr skip/tower=0.017), h2=0.999 (corr skip/tower=0.156).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7048, long_above 0.5235, short_below 0.4737, median 0.4987. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.03% | +0.06 | +2.93% | 612 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.74% .. +5.40%) | -0.04% | -0.04 | | |

The random null enters at the strategy's rate (0.0692 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 49% of its seeds on net return, 49% on net Sharpe and 49% on gross return.
