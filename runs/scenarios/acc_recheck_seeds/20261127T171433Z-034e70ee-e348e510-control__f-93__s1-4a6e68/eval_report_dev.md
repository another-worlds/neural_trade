# Evaluation report - dev split - run `20261127T171433Z-034e70ee-e348e510-control__f-93__s1-4a6e68`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10324 | 10946 | 11486 |
| n_eff of the scored moves (n scored // bars ahead) | 1032 | 729 | 574 |
| true up-rate | 0.5120 | 0.5097 | 0.5145 |
| calls up (predicted up-rate) | 0.3826 | 0.4961 | 0.5164 |
| accuracy | 0.5184 | 0.5051 | 0.5113 |
| balanced accuracy | 0.5212 | 0.5052 | 0.5109 |
| precision (up) | 0.5397 | 0.5149 | 0.5250 |
| recall / sensitivity (up) | 0.4033 | 0.5012 | 0.5269 |
| specificity (down) | 0.6391 | 0.5092 | 0.4948 |
| F1 (up) | 0.4617 | 0.5079 | 0.5260 |
| MCC | 0.0437 | 0.0104 | 0.0217 |
| AUC | 0.5223 | 0.5067 | 0.5122 |
| Brier | 0.2503 | 0.2508 | 0.2520 |
| ECE (positive class) | 0.0146 | 0.0128 | 0.0247 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0120 | 0.0097 | 0.0145 |
| TP / FP / TN / FN | 2132 / 1818 / 3220 / 3154 | 2796 / 2634 / 2733 / 2783 | 3114 / 2817 / 2759 / 2796 |
| Gaussian readout: calls up | 0.3673 | 0.5957 | 0.5784 |
| Gaussian readout: MCC | 0.0388 | 0.0364 | 0.0231 |
| Gaussian readout: AUC | 0.5260 | 0.5143 | 0.5195 |
| Gaussian readout: Brier | 0.2498 | 0.2499 | 0.2504 |
| Gaussian readout: ECE | 0.0197 | 0.0108 | 0.0202 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 55.50 | 68.28 | 79.62 |
| RMSE ($), raw heads | 55.69 | 68.71 | 80.14 |
| RMSE ($), zero prediction | 55.38 | 68.23 | 79.34 |
| MAE ($), served | 34.94 | 42.62 | 49.52 |
| MAE ($), raw heads | 35.02 | 43.03 | 49.86 |
| MAE ($), zero prediction | 34.92 | 42.60 | 49.49 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0041 | -0.0014 | -0.0071 |
| skill vs zero, raw heads | -0.0113 | -0.0143 | -0.0204 |
| EV, served | -0.0033 | -0.0010 | -0.0064 |
| EV, raw heads | -0.0092 | -0.0125 | -0.0189 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0366 | 0.0040 | -0.0275 |
| corr, Spearman, raw heads | 0.0260 | 0.0185 | 0.0187 |
| mean predicted ($), served | -0.64 | -0.39 | -0.63 |
| mean predicted ($), raw heads | -1.35 | -1.29 | -1.24 |
| mean realised ($) | 1.67 | 2.49 | 3.33 |
| share predicted up, raw heads | 0.3664 | 0.5954 | 0.5742 |
| share realised up | 0.4982 | 0.5021 | 0.5025 |
| shrink beta (served = beta x raw, fit on cal) | 0.4742 | 0.3034 | 0.5080 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 26.67 | 32.62 | 37.98 |
| CRPSS vs constant variance | 0.0516 | 0.0508 | 0.0480 |
| NLL | 5.5535 | 5.7430 | 5.9560 |
| PIT KS | 0.0623 | 0.0575 | 0.0580 |
| var / err^2 Spearman | 0.3020 | 0.3097 | 0.3188 |
| coverage of the 90% interval | 0.8948 | 0.8931 | 0.8915 |
| width of the 90% interval ($) | 152.78 | 185.53 | 213.56 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0095 | [-0.0191, 0.0388] | NOISE |
| h1 | 0.0148 | [-0.0098, 0.0444] | NOISE |
| h2 | 0.0002 | [-0.0278, 0.0285] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.474 / h1 0.303 / h2 0.508) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6738 | 0.4965 | 0.5973 |
| abs(d h1) <= abs(d h2) | 0.6924 | 0.8725 | 0.5845 |
| full chain h0 <= h1 <= h2 | 0.4425 | 0.4345 | 0.3105 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6465 | 0.6859 | 0.6502 | 0.3551 |
| expected if the two signs were independent | 0.5301 | 0.5003 | 0.5035 | 0.2113 |

- P(up) unanimity (all three horizons call the same side): 0.5342

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0437 vs 0.0593 (-0.0156): does not beat, noise (boot z -0.67) | 0.0104 vs 0.0353 (-0.0249): does not beat, noise (boot z -1.06) | 0.0217 vs 0.0287 (-0.0070): does not beat, noise (boot z -0.41) |
| logreg_lags | direction/auc | 0.5223 vs 0.5347 (-0.0124): does not beat, noise (boot z -0.80) | 0.5067 vs 0.5204 (-0.0137): does not beat, noise (boot z -0.84) | 0.5122 vs 0.5116 (+0.0006): beats, noise (boot z +0.06) |
| logreg_lags | direction/brier | 0.2503 vs 0.2515 (+0.0012): beats, noise (DM z +0.72) | 0.2508 vs 0.2531 (+0.0023): beats, noise (DM z +1.12) | 0.2520 vs 0.2539 (+0.0019): beats, noise (DM z +1.36) |
| logreg_lags | direction/ece_pos | 0.0146 vs 0.0169 (+0.0023): beats, noise (boot z +0.28) | 0.0128 vs 0.0293 (+0.0165): beats, noise (boot z +1.66) | 0.0247 vs 0.0324 (+0.0077): beats, noise (boot z +1.08) |
| logreg_lags | direction/acc | 0.5184 vs 0.5302 (-0.0118): does not beat, noise (DM z -0.98) | 0.5051 vs 0.5182 (-0.0131): does not beat, noise (DM z -1.10) | 0.5113 vs 0.5163 (-0.0050): does not beat, noise (DM z -0.58) |
| logreg_lags | direction/bal_acc | 0.5212 vs 0.5296 (-0.0084): does not beat, noise (boot z -0.73) | 0.5052 vs 0.5176 (-0.0124): does not beat, noise (boot z -1.06) | 0.5109 vs 0.5142 (-0.0034): does not beat, noise (boot z -0.40) |
| class_prior | direction/mcc | 0.0437 vs 0.0000 (+0.0437): beats (boot z +2.49) | 0.0104 vs 0.0000 (+0.0104): beats, noise (boot z +0.57) | 0.0217 vs 0.0000 (+0.0217): beats, noise (boot z +1.06) |
| class_prior | direction/auc | 0.5223 vs 0.5000 (+0.0223): beats (boot z +1.99) | 0.5067 vs 0.5000 (+0.0067): beats, noise (boot z +0.56) | 0.5122 vs 0.5000 (+0.0122): beats, noise (boot z +0.95) |
| class_prior | direction/brier | 0.2503 vs 0.2499 (-0.0004): does not beat, noise (DM z -1.10) | 0.2508 vs 0.2499 (-0.0009): does not beat, noise (DM z -1.29) | 0.2520 vs 0.2498 (-0.0022): does not beat, noise (DM z -1.78) |
| class_prior | direction/ece_pos | 0.0146 vs 0.0060 (-0.0085): does not beat, noise (boot z -1.51) | 0.0128 vs 0.0044 (-0.0084): does not beat, noise (boot z -1.36) | 0.0247 vs 0.0064 (-0.0184): does not beat, noise (boot z -1.93) |
| class_prior | direction/acc | 0.5184 vs 0.5120 (+0.0064): beats, noise (DM z +0.36) | 0.5051 vs 0.5097 (-0.0046): does not beat, noise (DM z -0.26) | 0.5113 vs 0.5145 (-0.0032): does not beat, noise (DM z -0.18) |
| class_prior | direction/bal_acc | 0.5212 vs 0.5000 (+0.0212): beats (boot z +2.49) | 0.5052 vs 0.5000 (+0.0052): beats, noise (boot z +0.57) | 0.5109 vs 0.5000 (+0.0109): beats, noise (boot z +1.06) |
| zero_delta | delta/rmse | 55.50 vs 55.38 (-0.11, -0.21%): does not beat, significantly worse (DM z -2.02) | 68.28 vs 68.23 (-0.05, -0.07%): does not beat, noise (DM z -0.61) | 79.62 vs 79.34 (-0.28, -0.36%): does not beat, noise (DM z -1.48) |
| zero_delta | delta/mae | 34.94 vs 34.92 (-0.01, -0.04%): does not beat, noise (DM z -0.37) | 42.62 vs 42.60 (-0.01, -0.03%): does not beat, noise (DM z -0.27) | 49.52 vs 49.49 (-0.03, -0.07%): does not beat, noise (DM z -0.30) |
| mean_delta | delta/rmse | 55.50 vs 55.38 (-0.12, -0.21%): does not beat, significantly worse (DM z -2.02) | 68.28 vs 68.22 (-0.06, -0.08%): does not beat, noise (DM z -0.70) | 79.62 vs 79.32 (-0.30, -0.37%): does not beat, noise (DM z -1.52) |
| mean_delta | delta/mae | 34.94 vs 34.92 (-0.01, -0.04%): does not beat, noise (DM z -0.34) | 42.62 vs 42.60 (-0.01, -0.03%): does not beat, noise (DM z -0.28) | 49.52 vs 49.49 (-0.03, -0.07%): does not beat, noise (DM z -0.31) |
| const_var | variance/crps | 26.67 vs 28.12 (+1.45, +5.16%): beats (DM z +10.53) | 32.62 vs 34.37 (+1.74, +5.08%): beats (DM z +9.48) | 37.98 vs 39.90 (+1.92, +4.80%): beats (DM z +9.03) |
| const_var | variance/nll | 5.5535 vs 7.4610 (+1.9075): beats (DM z +7.55) | 5.7430 vs 7.6534 (+1.9104): beats (DM z +6.87) | 5.9560 vs 7.8083 (+1.8523): beats (DM z +6.31) |
| const_var | variance/pit_ks | 0.0623 vs 0.1245 (+0.0622): beats (boot z +10.93) | 0.0575 vs 0.1208 (+0.0634): beats (boot z +10.24) | 0.0580 vs 0.1242 (+0.0661): beats (boot z +11.08) |
| const_var | variance/corr_var_err2_spearman | 0.3020 vs 0.0000 (+0.3020): beats (boot z +11.06) | 0.3097 vs 0.0000 (+0.3097): beats (boot z +10.70) | 0.3188 vs 0.0000 (+0.3188): beats (boot z +10.60) |

## Backtest (costs included)

- n_trades: 925
- total_return: -0.0709
- sharpe_net: -6.2500
- sharpe_gross: -6.2500
- sortino: -8.5503
- max_drawdown: 0.1043
- hit_rate: 0.5589
- hit_rate_gross: 0.5589
- profit_factor: 0.9026
- avg_hold_bars: 7.5622
- exposure: 0.4711
- turnover: 1781.3928
- fees_paid: 0.0000
- traded_notional: 17815158.0316
- breakeven_cost_bps: -0.7964
- gross_edge_per_trade_bps: -0.7719
- costs_paid: 0.0000
- gross_pnl: -709.4172
- net_pnl: -709.4172

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 232.4358, indicator 403.6963 (clip 20).
Clipped steps over the run: main 15.0000, indicator 45.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 36.3499 / 19.2532 | 1.0000 / 0.0000 | 1.7% / 0.0% | 0.0000 | 2753.0000 / 3186.0000 / 3449.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 10.7491 / 1.9119 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3182.0000 / 3712.0000 / 4071.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 10.0992 / 247.2477 | 0.0000 / 2.0000 | 0.0% / 3.4% | 0.0000 | 3258.0000 / 3734.0000 / 4088.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.8029 / 24.4942 | 0.0000 / 1.0000 | 0.0% / 1.7% | 0.0000 | 3158.0000 / 3704.0000 / 4069.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.7964 / 12.1645 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2705.0000 / 3178.0000 / 3466.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.2618 / 42.9544 | 0.0000 / 3.0000 | 0.0% / 5.2% | 0.0000 | 2733.0000 / 3198.0000 / 3550.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 17.3930 / 103.1183 | 0.0000 / 2.0000 | 0.0% / 3.4% | 0.0000 | 3150.0000 / 3744.0000 / 4129.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.5556 / 76.2009 | 0.0000 / 5.0000 | 0.0% / 8.6% | 0.0000 | 3190.0000 / 3688.0000 / 4075.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 232.4358 / 403.6963 | 5.0000 / 8.0000 | 8.6% / 13.8% | 0.0000 | 3130.0000 / 3668.0000 / 4034.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 75.1687 / 361.1448 | 5.0000 / 14.0000 | 8.6% / 24.1% | 0.0000 | 2750.0000 / 3214.0000 / 3504.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 26.7331 / 307.9136 | 4.0000 / 10.0000 | 6.9% / 17.2% | 0.0000 | 2755.0000 / 3138.0000 / 3424.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.919 (corr skip/tower=-0.718), h1=0.744 (corr skip/tower=-0.715), h2=0.987 (corr skip/tower=-0.296).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -93 (TimeSeriesSplit fold 8, 96 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-02-13T01:15:00 .. 2023-02-23T08:45:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.398, long_above 0.5127, short_below 0.4872, median 0.5010. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -7.09% | -6.25 | +10.43% | 925 |
| buy and hold | +11.40% | +7.64 | +7.31% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.10% .. +9.74%) | +0.03% | +0.04 | | |

The random null enters at the strategy's rate (0.1178 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 9% of its seeds on net return, 10% on net Sharpe and 9% on gross return.
