# Evaluation report - dev split - run `20261201T190639Z-006d0d20-7df52aa2-control__f-9__s2-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10777 | 11541 | 11943 |
| n_eff of the scored moves (n scored // bars ahead) | 1077 | 769 | 597 |
| true up-rate | 0.4981 | 0.5011 | 0.5020 |
| calls up (predicted up-rate) | 0.5031 | 0.6037 | 0.5062 |
| accuracy | 0.5234 | 0.5144 | 0.5226 |
| balanced accuracy | 0.5234 | 0.5142 | 0.5225 |
| precision (up) | 0.5214 | 0.5128 | 0.5242 |
| recall / sensitivity (up) | 0.5266 | 0.6178 | 0.5286 |
| specificity (down) | 0.5202 | 0.4106 | 0.5165 |
| F1 (up) | 0.5240 | 0.5605 | 0.5264 |
| MCC | 0.0469 | 0.0290 | 0.0451 |
| AUC | 0.5282 | 0.5229 | 0.5285 |
| Brier | 0.2497 | 0.2500 | 0.2496 |
| ECE (positive class) | 0.0169 | 0.0138 | 0.0132 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0019 | 0.0011 | 0.0020 |
| TP / FP / TN / FN | 2827 / 2595 / 2814 / 2541 | 3573 / 3394 / 2364 / 2210 | 3169 / 2876 / 3072 / 2826 |
| Gaussian readout: calls up | 0.4412 | 0.2721 | 0.4101 |
| Gaussian readout: MCC | 0.0252 | 0.0154 | 0.0240 |
| Gaussian readout: AUC | 0.5100 | 0.5122 | 0.5101 |
| Gaussian readout: Brier | 0.2502 | 0.2513 | 0.2508 |
| Gaussian readout: ECE | 0.0036 | 0.0242 | 0.0135 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.68 | 177.56 | 204.10 |
| RMSE ($), raw heads | 146.60 | 178.46 | 206.08 |
| RMSE ($), zero prediction | 145.45 | 177.09 | 203.56 |
| MAE ($), served | 98.32 | 120.17 | 138.30 |
| MAE ($), raw heads | 98.95 | 120.99 | 140.10 |
| MAE ($), zero prediction | 98.27 | 119.90 | 137.99 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0032 | -0.0053 | -0.0053 |
| skill vs zero, raw heads | -0.0159 | -0.0155 | -0.0250 |
| EV, served | -0.0033 | -0.0047 | -0.0055 |
| EV, raw heads | -0.0160 | -0.0127 | -0.0247 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0106 | -0.0006 | -0.0135 |
| corr, Spearman, raw heads | 0.0170 | 0.0351 | 0.0193 |
| mean predicted ($), served | -0.68 | -7.08 | -3.08 |
| mean predicted ($), raw heads | -1.65 | -11.73 | -7.16 |
| mean realised ($) | -1.38 | -2.11 | -2.81 |
| share predicted up, raw heads | 0.4357 | 0.2623 | 0.4045 |
| share realised up | 0.5010 | 0.5003 | 0.5092 |
| shrink beta (served = beta x raw, fit on cal) | 0.4120 | 0.6038 | 0.4298 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 74.04 | 90.91 | 104.15 |
| CRPSS vs constant variance | 0.0214 | 0.0126 | 0.0189 |
| NLL | 6.3425 | 6.5698 | 6.7351 |
| PIT KS | 0.0623 | 0.0702 | 0.0589 |
| var / err^2 Spearman | 0.3032 | 0.2895 | 0.2925 |
| coverage of the 90% interval | 0.9094 | 0.9086 | 0.9046 |
| width of the 90% interval ($) | 459.31 | 564.82 | 652.27 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0118 | [-0.0203, 0.0427] | NOISE |
| h1 | 0.0180 | [-0.0094, 0.0474] | NOISE |
| h2 | 0.0116 | [-0.0174, 0.0395] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.412 / h1 0.604 / h2 0.430) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7006 | 0.7956 | 0.5938 |
| abs(d h1) <= abs(d h2) | 0.6351 | 0.4070 | 0.5682 |
| full chain h0 <= h1 <= h2 | 0.3907 | 0.2459 | 0.3015 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6208 | 0.4696 | 0.6183 | 0.2001 |
| expected if the two signs were independent | 0.4991 | 0.4507 | 0.4972 | 0.1288 |

- P(up) unanimity (all three horizons call the same side): 0.3192

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0469 vs 0.0500 (-0.0032): does not beat, noise (boot z -0.15) | 0.0290 vs 0.0579 (-0.0288): does not beat, noise (boot z -1.12) | 0.0451 vs 0.0419 (+0.0032): beats, noise (boot z +0.14) |
| logreg_lags | direction/auc | 0.5282 vs 0.5361 (-0.0080): does not beat, noise (boot z -0.65) | 0.5229 vs 0.5365 (-0.0136): does not beat, noise (boot z -0.90) | 0.5285 vs 0.5335 (-0.0050): does not beat, noise (boot z -0.40) |
| logreg_lags | direction/brier | 0.2497 vs 0.2491 (-0.0006): does not beat, noise (DM z -0.90) | 0.2500 vs 0.2492 (-0.0008): does not beat, noise (DM z -0.80) | 0.2496 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.20) |
| logreg_lags | direction/ece_pos | 0.0169 vs 0.0101 (-0.0068): does not beat, noise (boot z -0.70) | 0.0138 vs 0.0122 (-0.0017): does not beat, noise (boot z -0.15) | 0.0132 vs 0.0123 (-0.0009): does not beat, noise (boot z -0.07) |
| logreg_lags | direction/acc | 0.5234 vs 0.5234 (+0.0000): does not beat, noise (DM z +0.00) | 0.5144 vs 0.5270 (-0.0126): does not beat, noise (DM z -1.07) | 0.5226 vs 0.5201 (+0.0024): beats, noise (DM z +0.19) |
| logreg_lags | direction/bal_acc | 0.5234 vs 0.5240 (-0.0005): does not beat, noise (boot z -0.05) | 0.5142 vs 0.5266 (-0.0124): does not beat, noise (boot z -1.03) | 0.5225 vs 0.5194 (+0.0031): beats, noise (boot z +0.30) |
| class_prior | direction/mcc | 0.0469 vs 0.0000 (+0.0469): beats (boot z +2.45) | 0.0290 vs 0.0000 (+0.0290): beats, noise (boot z +1.64) | 0.0451 vs 0.0000 (+0.0451): beats (boot z +2.08) |
| class_prior | direction/auc | 0.5282 vs 0.5000 (+0.0282): beats (boot z +2.28) | 0.5229 vs 0.5000 (+0.0229): beats (boot z +2.02) | 0.5285 vs 0.5000 (+0.0285): beats (boot z +2.08) |
| class_prior | direction/brier | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +1.24) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.49) | 0.2496 vs 0.2502 (+0.0006): beats, noise (DM z +1.14) |
| class_prior | direction/ece_pos | 0.0169 vs 0.0107 (-0.0061): does not beat, noise (boot z -0.59) | 0.0138 vs 0.0127 (-0.0012): does not beat, noise (boot z -0.09) | 0.0132 vs 0.0126 (-0.0006): does not beat, noise (boot z -0.05) |
| class_prior | direction/acc | 0.5234 vs 0.4981 (+0.0253): beats, noise (DM z +1.66) | 0.5144 vs 0.5011 (+0.0133): beats, noise (DM z +0.95) | 0.5226 vs 0.5020 (+0.0206): beats, noise (DM z +1.10) |
| class_prior | direction/bal_acc | 0.5234 vs 0.5000 (+0.0234): beats (boot z +2.45) | 0.5142 vs 0.5000 (+0.0142): beats, noise (boot z +1.64) | 0.5225 vs 0.5000 (+0.0225): beats (boot z +2.08) |
| zero_delta | delta/rmse | 145.68 vs 145.45 (-0.24, -0.16%): does not beat, noise (DM z -1.35) | 177.56 vs 177.09 (-0.47, -0.27%): does not beat, noise (DM z -1.19) | 204.10 vs 203.56 (-0.54, -0.27%): does not beat, noise (DM z -1.45) |
| zero_delta | delta/mae | 98.32 vs 98.27 (-0.05, -0.05%): does not beat, noise (DM z -0.44) | 120.17 vs 119.90 (-0.26, -0.22%): does not beat, noise (DM z -0.89) | 138.30 vs 137.99 (-0.31, -0.23%): does not beat, noise (DM z -1.10) |
| mean_delta | delta/rmse | 145.68 vs 145.46 (-0.23, -0.16%): does not beat, noise (DM z -1.26) | 177.56 vs 177.11 (-0.45, -0.25%): does not beat, noise (DM z -1.08) | 204.10 vs 203.59 (-0.51, -0.25%): does not beat, noise (DM z -1.29) |
| mean_delta | delta/mae | 98.32 vs 98.27 (-0.05, -0.05%): does not beat, noise (DM z -0.41) | 120.17 vs 119.91 (-0.26, -0.22%): does not beat, noise (DM z -0.82) | 138.30 vs 137.97 (-0.33, -0.24%): does not beat, noise (DM z -1.11) |
| const_var | variance/crps | 74.04 vs 75.66 (+1.62, +2.14%): beats (DM z +4.69) | 90.91 vs 92.07 (+1.16, +1.26%): beats (DM z +2.10) | 104.15 vs 106.16 (+2.01, +1.89%): beats (DM z +2.97) |
| const_var | variance/nll | 6.3425 vs 6.4033 (+0.0609): beats (DM z +2.33) | 6.5698 vs 6.6017 (+0.0319): beats, noise (DM z +0.97) | 6.7351 vs 6.7425 (+0.0074): beats, noise (DM z +0.14) |
| const_var | variance/pit_ks | 0.0623 vs 0.0921 (+0.0298): beats (boot z +4.07) | 0.0702 vs 0.0974 (+0.0272): beats, noise (boot z +1.90) | 0.0589 vs 0.0982 (+0.0393): beats (boot z +3.50) |
| const_var | variance/corr_var_err2_spearman | 0.3032 vs 0.0000 (+0.3032): beats (boot z +11.88) | 0.2895 vs 0.0000 (+0.2895): beats (boot z +11.26) | 0.2925 vs 0.0000 (+0.2925): beats (boot z +11.00) |

## Backtest (costs included)

- n_trades: 361
- total_return: -0.0176
- sharpe_net: -1.7250
- sharpe_gross: -1.7250
- sortino: -2.3724
- max_drawdown: 0.0762
- hit_rate: 0.5235
- hit_rate_gross: 0.5235
- profit_factor: 0.9528
- avg_hold_bars: 10.4072
- exposure: 0.2530
- turnover: 725.6669
- fees_paid: 0.0000
- traded_notional: 7255983.6804
- breakeven_cost_bps: -0.4860
- gross_edge_per_trade_bps: -0.4517
- costs_paid: 0.0000
- gross_pnl: -176.3333
- net_pnl: -176.3333

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 143.3925, indicator 686.5400 (clip 20).
Clipped steps over the run: main 38.0000, indicator 44.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 83.6593 / 359.2446 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3099.0000 / 3448.0000 / 3619.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 8.3937 / 12.5036 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3116.0000 / 3432.0000 / 3580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.6502 / 8.6475 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3138.0000 / 3496.0000 / 3653.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.8886 / 18.2120 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3729.0000 / 4114.0000 / 4366.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 92.7523 / 108.5372 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3134.0000 / 3433.0000 / 3586.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 143.3925 / 84.0661 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3044.0000 / 3372.0000 / 3596.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 18.9085 / 200.5799 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3229.0000 / 3535.0000 / 3741.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 71.6933 / 69.3278 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3143.0000 / 3453.0000 / 3634.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 29.8340 / 44.2906 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3079.0000 / 3412.0000 / 3629.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 90.3732 / 291.7263 | 13.0000 / 16.0000 | 30.2% / 37.2% | 0.0000 | 3098.0000 / 3372.0000 / 3588.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 61.8790 / 686.5400 | 16.0000 / 13.0000 | 37.2% / 30.2% | 0.0000 | 3077.0000 / 3427.0000 / 3647.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.819 (corr skip/tower=-0.786), h1=1.305 (corr skip/tower=-0.802), h2=0.791 (corr skip/tower=-0.532).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-17T18:47:00 .. 2026-02-28T02:17:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.384, long_above 0.5081, short_below 0.4916, median 0.4993. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.76% | -1.72 | +7.62% | 361 |
| buy and hold | -2.97% | -1.73 | +8.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.09% .. +6.10%) | -0.47% | -0.66 | | |

The random null enters at the strategy's rate (0.0325 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 38% of its seeds on net return, 43% on net Sharpe and 38% on gross return.
