# Evaluation report - dev split - run `20261127T203240Z-e3f02624-39f67f08-no_skip__f-2__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8946 | 9920 | 10549 |
| n_eff of the scored moves (n scored // bars ahead) | 894 | 661 | 527 |
| true up-rate | 0.4964 | 0.5032 | 0.5045 |
| calls up (predicted up-rate) | 0.4832 | 0.5503 | 0.6126 |
| accuracy | 0.5019 | 0.5039 | 0.4953 |
| balanced accuracy | 0.5018 | 0.5036 | 0.4943 |
| precision (up) | 0.4983 | 0.5065 | 0.4998 |
| recall / sensitivity (up) | 0.4850 | 0.5539 | 0.6069 |
| specificity (down) | 0.5185 | 0.4533 | 0.3817 |
| F1 (up) | 0.4916 | 0.5291 | 0.5482 |
| MCC | 0.0036 | 0.0073 | -0.0117 |
| AUC | 0.5150 | 0.5088 | 0.4924 |
| Brier | 0.2498 | 0.2502 | 0.2506 |
| ECE (positive class) | 0.0071 | 0.0169 | 0.0211 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0036 | 0.0032 | 0.0045 |
| TP / FP / TN / FN | 2154 / 2169 / 2336 / 2287 | 2765 / 2694 / 2234 / 2227 | 3230 / 3232 / 1995 / 2092 |
| Gaussian readout: calls up | 0.6378 | 0.6669 | 0.6719 |
| Gaussian readout: MCC | -0.0031 | 0.0063 | 0.0029 |
| Gaussian readout: AUC | 0.4946 | 0.4984 | 0.4930 |
| Gaussian readout: Brier | 0.2509 | 0.2520 | 0.2533 |
| Gaussian readout: ECE | 0.0233 | 0.0345 | 0.0434 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 121.26 | 147.78 | 170.97 |
| RMSE ($), raw heads | 122.16 | 149.13 | 172.79 |
| RMSE ($), zero prediction | 121.20 | 147.57 | 170.49 |
| MAE ($), served | 78.59 | 96.13 | 110.87 |
| MAE ($), raw heads | 79.84 | 97.69 | 112.94 |
| MAE ($), zero prediction | 78.43 | 95.85 | 110.32 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0011 | -0.0029 | -0.0056 |
| skill vs zero, raw heads | -0.0160 | -0.0213 | -0.0271 |
| EV, served | -0.0008 | -0.0023 | -0.0050 |
| EV, raw heads | -0.0130 | -0.0182 | -0.0248 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0071 | 0.0163 | 0.0103 |
| corr, Spearman, raw heads | -0.0061 | 0.0067 | 0.0074 |
| mean predicted ($), served | 1.95 | 3.50 | 3.93 |
| mean predicted ($), raw heads | 6.44 | 7.99 | 8.06 |
| mean realised ($) | -0.16 | -0.18 | -0.19 |
| share predicted up, raw heads | 0.6404 | 0.6612 | 0.6693 |
| share realised up | 0.4953 | 0.4997 | 0.4996 |
| shrink beta (served = beta x raw, fit on cal) | 0.3023 | 0.4385 | 0.4876 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 58.32 | 71.31 | 82.37 |
| CRPSS vs constant variance | 0.0268 | 0.0258 | 0.0215 |
| NLL | 6.1569 | 6.3607 | 6.5374 |
| PIT KS | 0.0367 | 0.0327 | 0.0282 |
| var / err^2 Spearman | 0.2611 | 0.2916 | 0.2651 |
| coverage of the 90% interval | 0.9122 | 0.9091 | 0.9108 |
| width of the 90% interval ($) | 364.33 | 445.48 | 517.97 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0360 | [0.0065, 0.0739] | WORKS |
| h1 | 0.0099 | [-0.0189, 0.0473] | NOISE |
| h2 | -0.0058 | [-0.0382, 0.0290] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.302 / h1 0.439 / h2 0.488) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8332 | 0.9293 | 0.6003 |
| abs(d h1) <= abs(d h2) | 0.7669 | 0.8509 | 0.5806 |
| full chain h0 <= h1 <= h2 | 0.6307 | 0.7923 | 0.3178 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7304 | 0.8438 | 0.8991 | 0.6476 |
| expected if the two signs were independent | 0.4858 | 0.5119 | 0.5387 | 0.3361 |

- P(up) unanimity (all three horizons call the same side): 0.7081

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0036 vs 0.0456 (-0.0420): does not beat, noise (boot z -1.65) | 0.0073 vs 0.0441 (-0.0369): does not beat, noise (boot z -1.36) | -0.0117 vs 0.0532 (-0.0649): does not beat, significantly worse (boot z -2.07) |
| logreg_lags | direction/auc | 0.5150 vs 0.5289 (-0.0138): does not beat, noise (boot z -0.87) | 0.5088 vs 0.5338 (-0.0251): does not beat, noise (boot z -1.55) | 0.4924 vs 0.5344 (-0.0420): does not beat, significantly worse (boot z -2.29) |
| logreg_lags | direction/brier | 0.2498 vs 0.2495 (-0.0003): does not beat, noise (DM z -0.63) | 0.2502 vs 0.2493 (-0.0009): does not beat, noise (DM z -1.20) | 0.2506 vs 0.2495 (-0.0011): does not beat, noise (DM z -1.38) |
| logreg_lags | direction/ece_pos | 0.0071 vs 0.0068 (-0.0002): does not beat, noise (boot z -0.03) | 0.0169 vs 0.0100 (-0.0070): does not beat, noise (boot z -0.57) | 0.0211 vs 0.0117 (-0.0094): does not beat, noise (boot z -0.68) |
| logreg_lags | direction/acc | 0.5019 vs 0.5225 (-0.0206): does not beat, noise (DM z -1.64) | 0.5039 vs 0.5201 (-0.0161): does not beat, noise (DM z -1.09) | 0.4953 vs 0.5240 (-0.0287): does not beat, noise (DM z -1.54) |
| logreg_lags | direction/bal_acc | 0.5018 vs 0.5211 (-0.0194): does not beat, noise (boot z -1.55) | 0.5036 vs 0.5210 (-0.0174): does not beat, noise (boot z -1.31) | 0.4943 vs 0.5254 (-0.0311): does not beat, significantly worse (boot z -2.06) |
| class_prior | direction/mcc | 0.0036 vs 0.0000 (+0.0036): beats, noise (boot z +0.14) | 0.0073 vs 0.0000 (+0.0073): beats, noise (boot z +0.29) | -0.0117 vs 0.0000 (-0.0117): does not beat, noise (boot z -0.47) |
| class_prior | direction/auc | 0.5150 vs 0.5000 (+0.0150): beats, noise (boot z +1.00) | 0.5088 vs 0.5000 (+0.0088): beats, noise (boot z +0.56) | 0.4924 vs 0.5000 (-0.0076): does not beat, noise (boot z -0.47) |
| class_prior | direction/brier | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.60) | 0.2502 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.20) | 0.2506 vs 0.2501 (-0.0005): does not beat, noise (DM z -0.81) |
| class_prior | direction/ece_pos | 0.0071 vs 0.0024 (-0.0047): does not beat, noise (boot z -0.60) | 0.0169 vs 0.0075 (-0.0094): does not beat, noise (boot z -0.82) | 0.0211 vs 0.0086 (-0.0125): does not beat, noise (boot z -0.96) |
| class_prior | direction/acc | 0.5019 vs 0.5036 (-0.0017): does not beat, noise (DM z -0.09) | 0.5039 vs 0.4968 (+0.0072): beats, noise (DM z +0.34) | 0.4953 vs 0.4955 (-0.0002): does not beat, noise (DM z -0.01) |
| class_prior | direction/bal_acc | 0.5018 vs 0.5000 (+0.0018): beats, noise (boot z +0.14) | 0.5036 vs 0.5000 (+0.0036): beats, noise (boot z +0.29) | 0.4943 vs 0.5000 (-0.0057): does not beat, noise (boot z -0.47) |
| zero_delta | delta/rmse | 121.26 vs 121.20 (-0.07, -0.06%): does not beat, noise (DM z -0.58) | 147.78 vs 147.57 (-0.21, -0.15%): does not beat, noise (DM z -0.66) | 170.97 vs 170.49 (-0.48, -0.28%): does not beat, noise (DM z -1.05) |
| zero_delta | delta/mae | 78.59 vs 78.43 (-0.15, -0.19%): does not beat, noise (DM z -1.77) | 96.13 vs 95.85 (-0.28, -0.29%): does not beat, noise (DM z -1.23) | 110.87 vs 110.32 (-0.55, -0.50%): does not beat, noise (DM z -1.63) |
| mean_delta | delta/rmse | 121.26 vs 121.20 (-0.07, -0.05%): does not beat, noise (DM z -0.59) | 147.78 vs 147.57 (-0.21, -0.14%): does not beat, noise (DM z -0.68) | 170.97 vs 170.50 (-0.47, -0.28%): does not beat, noise (DM z -1.09) |
| mean_delta | delta/mae | 78.59 vs 78.44 (-0.14, -0.18%): does not beat, noise (DM z -1.76) | 96.13 vs 95.85 (-0.27, -0.29%): does not beat, noise (DM z -1.25) | 110.87 vs 110.33 (-0.54, -0.49%): does not beat, noise (DM z -1.65) |
| const_var | variance/crps | 58.32 vs 59.92 (+1.61, +2.68%): beats (DM z +7.74) | 71.31 vs 73.20 (+1.89, +2.58%): beats (DM z +6.11) | 82.37 vs 84.18 (+1.81, +2.15%): beats (DM z +4.30) |
| const_var | variance/nll | 6.1569 vs 6.2286 (+0.0717): beats (DM z +2.23) | 6.3607 vs 6.4227 (+0.0620): beats, noise (DM z +1.54) | 6.5374 vs 6.5670 (+0.0296): beats, noise (DM z +0.64) |
| const_var | variance/pit_ks | 0.0367 vs 0.0694 (+0.0327): beats (boot z +4.94) | 0.0327 vs 0.0696 (+0.0370): beats (boot z +4.28) | 0.0282 vs 0.0689 (+0.0407): beats (boot z +3.91) |
| const_var | variance/corr_var_err2_spearman | 0.2611 vs 0.0000 (+0.2611): beats (boot z +9.60) | 0.2916 vs 0.0000 (+0.2916): beats (boot z +10.10) | 0.2651 vs 0.0000 (+0.2651): beats (boot z +8.96) |

## Backtest (costs included)

- n_trades: 605
- total_return: 0.0008
- sharpe_net: 0.2422
- sharpe_gross: 0.2422
- sortino: 0.3484
- max_drawdown: 0.0331
- hit_rate: 0.5140
- hit_rate_gross: 0.5140
- profit_factor: 1.0028
- avg_hold_bars: 10.5339
- exposure: 0.4292
- turnover: 1207.8254
- fees_paid: 0.0000
- traded_notional: 12078363.4185
- breakeven_cost_bps: 0.0137
- gross_edge_per_trade_bps: 0.0232
- costs_paid: 0.0000
- gross_pnl: 8.2495
- net_pnl: 8.2495

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 132.9094, indicator 724.1474 (clip 20).
Clipped steps over the run: main 70.0000, indicator 70.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 34.1367 / 82.2318 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3403.0000 / 3652.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.8962 / 6.8671 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3372.0000 / 3677.0000 / 3889.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.1697 / 19.1385 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3380.0000 / 3679.0000 / 3854.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.3249 / 32.4362 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3997.0000 / 4332.0000 / 4588.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.0988 / 33.7923 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3332.0000 / 3678.0000 / 3800.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.8106 / 47.1825 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3386.0000 / 3637.0000 / 3880.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 27.6546 / 107.2190 | 4.0000 / 6.0000 | 9.3% / 14.0% | 0.0000 | 3519.0000 / 3768.0000 / 4022.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 48.5439 / 211.8360 | 8.0000 / 18.0000 | 18.6% / 41.9% | 0.0000 | 3332.0000 / 3640.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 34.4699 / 112.1978 | 9.0000 / 11.0000 | 20.9% / 25.6% | 0.0000 | 3330.0000 / 3650.0000 / 3839.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 123.2051 / 513.6969 | 22.0000 / 16.0000 | 51.2% / 37.2% | 0.0000 | 3377.0000 / 3709.0000 / 3825.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 132.9094 / 724.1474 | 25.0000 / 8.0000 | 58.1% / 18.6% | 0.0000 | 3386.0000 / 3749.0000 / 3864.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-01T17:36:00 .. 2026-09-12T01:06:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5315, long_above 0.5215, short_below 0.4827, median 0.5005. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.08% | +0.24 | +3.31% | 605 |
| buy and hold | -0.45% | -0.27 | +6.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.14% .. +5.34%) | -0.04% | -0.02 | | |

The random null enters at the strategy's rate (0.0714 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 48% of its seeds on net return, 48% on net Sharpe and 48% on gross return.
