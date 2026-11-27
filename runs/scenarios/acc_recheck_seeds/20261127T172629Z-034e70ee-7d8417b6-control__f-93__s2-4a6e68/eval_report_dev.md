# Evaluation report - dev split - run `20261127T172629Z-034e70ee-7d8417b6-control__f-93__s2-4a6e68`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10324 | 10946 | 11486 |
| n_eff of the scored moves (n scored // bars ahead) | 1032 | 729 | 574 |
| true up-rate | 0.5120 | 0.5097 | 0.5145 |
| calls up (predicted up-rate) | 0.5371 | 0.6065 | 0.4457 |
| accuracy | 0.5067 | 0.5096 | 0.5031 |
| balanced accuracy | 0.5058 | 0.5075 | 0.5047 |
| precision (up) | 0.5174 | 0.5159 | 0.5198 |
| recall / sensitivity (up) | 0.5428 | 0.6139 | 0.4503 |
| specificity (down) | 0.4688 | 0.4012 | 0.5592 |
| F1 (up) | 0.5298 | 0.5606 | 0.4825 |
| MCC | 0.0116 | 0.0154 | 0.0095 |
| AUC | 0.5100 | 0.5116 | 0.4992 |
| Brier | 0.2508 | 0.2509 | 0.2511 |
| ECE (positive class) | 0.0195 | 0.0227 | 0.0176 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0120 | 0.0097 | 0.0145 |
| TP / FP / TN / FN | 2869 / 2676 / 2362 / 2417 | 3425 / 3214 / 2153 / 2154 | 2661 / 2458 / 3118 / 3249 |
| Gaussian readout: calls up | 0.6678 | 0.6538 | 0.6222 |
| Gaussian readout: MCC | 0.0190 | 0.0258 | 0.0250 |
| Gaussian readout: AUC | 0.5148 | 0.5137 | 0.5174 |
| Gaussian readout: Brier | 0.2497 | 0.2499 | 0.2499 |
| Gaussian readout: ECE | 0.0073 | 0.0054 | 0.0093 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 55.39 | 68.25 | 79.40 |
| RMSE ($), raw heads | 56.04 | 68.99 | 80.55 |
| RMSE ($), zero prediction | 55.38 | 68.23 | 79.34 |
| MAE ($), served | 34.92 | 42.59 | 49.47 |
| MAE ($), raw heads | 35.42 | 43.13 | 50.29 |
| MAE ($), zero prediction | 34.92 | 42.60 | 49.49 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0002 | -0.0005 | -0.0015 |
| skill vs zero, raw heads | -0.0237 | -0.0224 | -0.0309 |
| EV, served | -0.0005 | -0.0009 | -0.0021 |
| EV, raw heads | -0.0240 | -0.0236 | -0.0327 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0103 | -0.0173 | -0.0171 |
| corr, Spearman, raw heads | 0.0104 | 0.0121 | 0.0180 |
| mean predicted ($), served | 0.29 | 0.42 | 0.66 |
| mean predicted ($), raw heads | 3.08 | 3.38 | 3.43 |
| mean realised ($) | 1.67 | 2.49 | 3.33 |
| share predicted up, raw heads | 0.6748 | 0.6502 | 0.6192 |
| share realised up | 0.4982 | 0.5021 | 0.5025 |
| shrink beta (served = beta x raw, fit on cal) | 0.0949 | 0.1227 | 0.1935 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 26.73 | 32.74 | 37.97 |
| CRPSS vs constant variance | 0.0494 | 0.0474 | 0.0483 |
| NLL | 5.7067 | 5.9098 | 6.0713 |
| PIT KS | 0.0725 | 0.0657 | 0.0628 |
| var / err^2 Spearman | 0.3234 | 0.3075 | 0.3429 |
| coverage of the 90% interval | 0.8957 | 0.8939 | 0.8927 |
| width of the 90% interval ($) | 153.13 | 185.73 | 213.85 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0107 | [-0.0179, 0.0437] | NOISE |
| h1 | 0.0080 | [-0.0235, 0.0410] | NOISE |
| h2 | -0.0151 | [-0.0378, 0.0089] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.095 / h1 0.123 / h2 0.193) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7071 | 0.8579 | 0.5973 |
| abs(d h1) <= abs(d h2) | 0.7195 | 0.8892 | 0.5845 |
| full chain h0 <= h1 <= h2 | 0.4880 | 0.7656 | 0.3105 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6841 | 0.7210 | 0.6025 | 0.3014 |
| expected if the two signs were independent | 0.5119 | 0.5311 | 0.4855 | 0.1680 |

- P(up) unanimity (all three horizons call the same side): 0.3414

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0116 vs 0.0593 (-0.0477): does not beat, noise (boot z -1.76) | 0.0154 vs 0.0353 (-0.0199): does not beat, noise (boot z -0.86) | 0.0095 vs 0.0287 (-0.0192): does not beat, noise (boot z -0.95) |
| logreg_lags | direction/auc | 0.5100 vs 0.5347 (-0.0247): does not beat, noise (boot z -1.41) | 0.5116 vs 0.5204 (-0.0087): does not beat, noise (boot z -0.63) | 0.4992 vs 0.5116 (-0.0123): does not beat, noise (boot z -1.10) |
| logreg_lags | direction/brier | 0.2508 vs 0.2515 (+0.0007): beats, noise (DM z +0.38) | 0.2509 vs 0.2531 (+0.0022): beats, noise (DM z +1.49) | 0.2511 vs 0.2539 (+0.0029): beats, noise (DM z +1.47) |
| logreg_lags | direction/ece_pos | 0.0195 vs 0.0169 (-0.0026): does not beat, noise (boot z -0.30) | 0.0227 vs 0.0293 (+0.0066): beats, noise (boot z +0.75) | 0.0176 vs 0.0324 (+0.0148): beats, noise (boot z +1.37) |
| logreg_lags | direction/acc | 0.5067 vs 0.5302 (-0.0235): does not beat, noise (DM z -1.75) | 0.5096 vs 0.5182 (-0.0086): does not beat, noise (DM z -0.79) | 0.5031 vs 0.5163 (-0.0131): does not beat, noise (DM z -1.15) |
| logreg_lags | direction/bal_acc | 0.5058 vs 0.5296 (-0.0238): does not beat, noise (boot z -1.77) | 0.5075 vs 0.5176 (-0.0101): does not beat, noise (boot z -0.89) | 0.5047 vs 0.5142 (-0.0095): does not beat, noise (boot z -0.95) |
| class_prior | direction/mcc | 0.0116 vs 0.0000 (+0.0116): beats, noise (boot z +0.57) | 0.0154 vs 0.0000 (+0.0154): beats, noise (boot z +0.72) | 0.0095 vs 0.0000 (+0.0095): beats, noise (boot z +0.52) |
| class_prior | direction/auc | 0.5100 vs 0.5000 (+0.0100): beats, noise (boot z +0.72) | 0.5116 vs 0.5000 (+0.0116): beats, noise (boot z +0.82) | 0.4992 vs 0.5000 (-0.0008): does not beat, noise (boot z -0.07) |
| class_prior | direction/brier | 0.2508 vs 0.2499 (-0.0009): does not beat, noise (DM z -1.09) | 0.2509 vs 0.2499 (-0.0010): does not beat, noise (DM z -0.80) | 0.2511 vs 0.2498 (-0.0012): does not beat, significantly worse (DM z -1.99) |
| class_prior | direction/ece_pos | 0.0195 vs 0.0060 (-0.0135): does not beat, noise (boot z -1.58) | 0.0227 vs 0.0044 (-0.0182): does not beat, noise (boot z -1.66) | 0.0176 vs 0.0064 (-0.0113): does not beat, noise (boot z -1.48) |
| class_prior | direction/acc | 0.5067 vs 0.5120 (-0.0053): does not beat, noise (DM z -0.34) | 0.5096 vs 0.5097 (-0.0001): does not beat, noise (DM z -0.01) | 0.5031 vs 0.5145 (-0.0114): does not beat, noise (DM z -0.57) |
| class_prior | direction/bal_acc | 0.5058 vs 0.5000 (+0.0058): beats, noise (boot z +0.57) | 0.5075 vs 0.5000 (+0.0075): beats, noise (boot z +0.72) | 0.5047 vs 0.5000 (+0.0047): beats, noise (boot z +0.52) |
| zero_delta | delta/rmse | 55.39 vs 55.38 (-0.01, -0.01%): does not beat, noise (DM z -0.24) | 68.25 vs 68.23 (-0.02, -0.02%): does not beat, noise (DM z -0.39) | 79.40 vs 79.34 (-0.06, -0.07%): does not beat, noise (DM z -0.62) |
| zero_delta | delta/mae | 34.92 vs 34.92 (+0.01, +0.02%): beats, noise (DM z +0.48) | 42.59 vs 42.60 (+0.02, +0.04%): beats, noise (DM z +0.61) | 49.47 vs 49.49 (+0.01, +0.03%): beats, noise (DM z +0.22) |
| mean_delta | delta/rmse | 55.39 vs 55.38 (-0.01, -0.02%): does not beat, noise (DM z -0.48) | 68.25 vs 68.22 (-0.02, -0.03%): does not beat, noise (DM z -0.63) | 79.40 vs 79.32 (-0.07, -0.09%): does not beat, noise (DM z -0.78) |
| mean_delta | delta/mae | 34.92 vs 34.92 (+0.01, +0.02%): beats, noise (DM z +0.55) | 42.59 vs 42.60 (+0.01, +0.04%): beats, noise (DM z +0.61) | 49.47 vs 49.49 (+0.01, +0.02%): beats, noise (DM z +0.21) |
| const_var | variance/crps | 26.73 vs 28.12 (+1.39, +4.94%): beats (DM z +13.97) | 32.74 vs 34.37 (+1.63, +4.74%): beats (DM z +10.81) | 37.97 vs 39.90 (+1.93, +4.83%): beats (DM z +9.95) |
| const_var | variance/nll | 5.7067 vs 7.4610 (+1.7543): beats (DM z +7.82) | 5.9098 vs 7.6534 (+1.7436): beats (DM z +6.74) | 6.0713 vs 7.8083 (+1.7370): beats (DM z +6.14) |
| const_var | variance/pit_ks | 0.0725 vs 0.1245 (+0.0520): beats (boot z +9.16) | 0.0657 vs 0.1208 (+0.0551): beats (boot z +9.26) | 0.0628 vs 0.1242 (+0.0613): beats (boot z +9.07) |
| const_var | variance/corr_var_err2_spearman | 0.3234 vs 0.0000 (+0.3234): beats (boot z +14.10) | 0.3075 vs 0.0000 (+0.3075): beats (boot z +12.38) | 0.3429 vs 0.0000 (+0.3429): beats (boot z +13.31) |

## Backtest (costs included)

- n_trades: 766
- total_return: -0.0678
- sharpe_net: -5.9727
- sharpe_gross: -5.9727
- sortino: -8.4838
- max_drawdown: 0.0999
- hit_rate: 0.5196
- hit_rate_gross: 0.5196
- profit_factor: 0.8999
- avg_hold_bars: 8.6945
- exposure: 0.4485
- turnover: 1448.6177
- fees_paid: 0.0000
- traded_notional: 14487000.4835
- breakeven_cost_bps: -0.9366
- gross_edge_per_trade_bps: -0.8877
- costs_paid: 0.0000
- gross_pnl: -678.4526
- net_pnl: -678.4526

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 102.5449, indicator 645.1524 (clip 20).
Clipped steps over the run: main 32.0000, indicator 70.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 46.2812 / 12.1300 | 1.0000 / 0.0000 | 1.7% / 0.0% | 0.0000 | 2734.0000 / 3154.0000 / 3478.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 7.5535 / 2.8585 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3216.0000 / 3794.0000 / 4092.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 12.8309 / 9.5143 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3263.0000 / 3717.0000 / 4092.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 18.8151 / 216.9258 | 0.0000 / 4.0000 | 0.0% / 6.9% | 0.0000 | 3272.0000 / 3833.0000 / 4123.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 102.5449 / 90.8520 | 4.0000 / 5.0000 | 6.9% / 8.6% | 0.0000 | 2699.0000 / 3210.0000 / 3477.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 81.7928 / 81.6497 | 3.0000 / 4.0000 | 5.2% / 6.9% | 0.0000 | 2753.0000 / 3207.0000 / 3493.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 39.3620 / 122.2814 | 4.0000 / 7.0000 | 6.9% / 12.1% | 0.0000 | 3225.0000 / 3718.0000 / 4093.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 81.4089 / 191.5701 | 6.0000 / 10.0000 | 10.3% / 17.2% | 0.0000 | 3176.0000 / 3712.0000 / 4002.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 38.9123 / 645.1524 | 7.0000 / 14.0000 | 12.1% / 24.1% | 0.0000 | 3227.0000 / 3776.0000 / 4069.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 42.9366 / 69.3337 | 3.0000 / 15.0000 | 5.2% / 25.9% | 0.0000 | 2761.0000 / 3197.0000 / 3461.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 48.1573 / 57.8340 | 4.0000 / 11.0000 | 6.9% / 19.0% | 0.0000 | 2769.0000 / 3181.0000 / 3457.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.639 (corr skip/tower=-0.545), h1=1.036 (corr skip/tower=-0.510), h2=0.921 (corr skip/tower=-0.483).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -93 (TimeSeriesSplit fold 8, 96 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-02-13T01:15:00 .. 2023-02-23T08:45:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.305, long_above 0.5297, short_below 0.4828, median 0.5010. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -6.78% | -5.97 | +9.99% | 766 |
| buy and hold | +11.40% | +7.64 | +7.31% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.71% .. +9.42%) | -0.04% | -0.01 | | |

The random null enters at the strategy's rate (0.0935 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 10% of its seeds on net return, 15% on net Sharpe and 10% on gross return.
