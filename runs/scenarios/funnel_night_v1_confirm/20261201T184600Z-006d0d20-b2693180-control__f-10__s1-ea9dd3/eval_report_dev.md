# Evaluation report - dev split - run `20261201T184600Z-006d0d20-b2693180-control__f-10__s1-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8764 | 9725 | 10263 |
| n_eff of the scored moves (n scored // bars ahead) | 876 | 648 | 513 |
| true up-rate | 0.4932 | 0.4929 | 0.4967 |
| calls up (predicted up-rate) | 0.5496 | 0.3070 | 0.3875 |
| accuracy | 0.5019 | 0.5372 | 0.5322 |
| balanced accuracy | 0.5026 | 0.5344 | 0.5315 |
| precision (up) | 0.4955 | 0.5489 | 0.5373 |
| recall / sensitivity (up) | 0.5523 | 0.3420 | 0.4192 |
| specificity (down) | 0.4529 | 0.7269 | 0.6438 |
| F1 (up) | 0.5224 | 0.4214 | 0.4710 |
| MCC | 0.0053 | 0.0746 | 0.0646 |
| AUC | 0.5099 | 0.5538 | 0.5490 |
| Brier | 0.2497 | 0.2485 | 0.2490 |
| ECE (positive class) | 0.0073 | 0.0222 | 0.0172 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0068 | 0.0071 | 0.0033 |
| TP / FP / TN / FN | 2387 / 2430 / 2012 / 1935 | 1639 / 1347 / 3585 / 3154 | 2137 / 1840 / 3325 / 2961 |
| Gaussian readout: calls up | 0.6333 | 0.4821 | 0.4745 |
| Gaussian readout: MCC | 0.0393 | 0.0389 | 0.0444 |
| Gaussian readout: AUC | 0.5319 | 0.5345 | 0.5373 |
| Gaussian readout: Brier | 0.2492 | 0.2490 | 0.2489 |
| Gaussian readout: ECE | 0.0100 | 0.0058 | 0.0034 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.46 | 178.35 | 208.38 |
| RMSE ($), raw heads | 146.69 | 179.93 | 211.89 |
| RMSE ($), zero prediction | 145.26 | 178.52 | 208.51 |
| MAE ($), served | 92.57 | 113.98 | 131.48 |
| MAE ($), raw heads | 93.44 | 115.36 | 134.75 |
| MAE ($), zero prediction | 92.57 | 114.19 | 131.70 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0027 | 0.0019 | 0.0013 |
| skill vs zero, raw heads | -0.0198 | -0.0158 | -0.0327 |
| EV, served | -0.0025 | 0.0017 | 0.0012 |
| EV, raw heads | -0.0191 | -0.0164 | -0.0331 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0152 | 0.0450 | 0.0386 |
| corr, Spearman, raw heads | 0.0483 | 0.0527 | 0.0593 |
| mean predicted ($), served | 0.68 | -0.53 | -0.27 |
| mean predicted ($), raw heads | 1.56 | -1.49 | -1.09 |
| mean realised ($) | -4.15 | -6.23 | -8.31 |
| share predicted up, raw heads | 0.5814 | 0.4192 | 0.4235 |
| share realised up | 0.4918 | 0.4938 | 0.5012 |
| shrink beta (served = beta x raw, fit on cal) | 0.4343 | 0.3545 | 0.2463 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 71.01 | 86.47 | 100.23 |
| CRPSS vs constant variance | 0.1070 | 0.1158 | 0.1170 |
| NLL | 6.2827 | 6.4707 | 6.6104 |
| PIT KS | 0.0983 | 0.0819 | 0.0950 |
| var / err^2 Spearman | 0.3597 | 0.3707 | 0.3757 |
| coverage of the 90% interval | 0.9014 | 0.9043 | 0.9003 |
| width of the 90% interval ($) | 421.85 | 519.69 | 594.25 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0207 | [-0.0106, 0.0512] | NOISE |
| h1 | 0.0277 | [-0.0043, 0.0648] | NOISE |
| h2 | 0.0516 | [0.0141, 0.0889] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.434 / h1 0.355 / h2 0.246) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8003 | 0.7067 | 0.5993 |
| abs(d h1) <= abs(d h2) | 0.8740 | 0.5338 | 0.5729 |
| full chain h0 <= h1 <= h2 | 0.7169 | 0.3460 | 0.3116 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5517 | 0.7700 | 0.7808 | 0.3499 |
| expected if the two signs were independent | 0.5204 | 0.5380 | 0.5253 | 0.1835 |

- P(up) unanimity (all three horizons call the same side): 0.3000

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0053 vs 0.0269 (-0.0216): does not beat, noise (boot z -0.73) | 0.0746 vs 0.0330 (+0.0416): beats, noise (boot z +1.62) | 0.0646 vs 0.0472 (+0.0174): beats, noise (boot z +0.86) |
| logreg_lags | direction/auc | 0.5099 vs 0.5109 (-0.0010): does not beat, noise (boot z -0.06) | 0.5538 vs 0.5167 (+0.0372): beats (boot z +2.00) | 0.5490 vs 0.5366 (+0.0125): beats, noise (boot z +0.93) |
| logreg_lags | direction/brier | 0.2497 vs 0.2499 (+0.0001): beats, noise (DM z +0.36) | 0.2485 vs 0.2499 (+0.0014): beats (DM z +2.60) | 0.2490 vs 0.2496 (+0.0006): beats, noise (DM z +1.27) |
| logreg_lags | direction/ece_pos | 0.0073 vs 0.0054 (-0.0019): does not beat, noise (boot z -0.27) | 0.0222 vs 0.0102 (-0.0120): does not beat, noise (boot z -1.26) | 0.0172 vs 0.0146 (-0.0025): does not beat, noise (boot z -0.37) |
| logreg_lags | direction/acc | 0.5019 vs 0.5149 (-0.0130): does not beat, noise (DM z -0.78) | 0.5372 vs 0.5177 (+0.0194): beats, noise (DM z +1.75) | 0.5322 vs 0.5226 (+0.0096): beats, noise (DM z +0.91) |
| logreg_lags | direction/bal_acc | 0.5026 vs 0.5111 (-0.0084): does not beat, noise (boot z -0.61) | 0.5344 vs 0.5139 (+0.0206): beats, noise (boot z +1.78) | 0.5315 vs 0.5211 (+0.0104): beats, noise (boot z +1.07) |
| class_prior | direction/mcc | 0.0053 vs 0.0000 (+0.0053): beats, noise (boot z +0.23) | 0.0746 vs 0.0000 (+0.0746): beats (boot z +2.94) | 0.0646 vs 0.0000 (+0.0646): beats (boot z +2.22) |
| class_prior | direction/auc | 0.5099 vs 0.5000 (+0.0099): beats, noise (boot z +0.68) | 0.5538 vs 0.5000 (+0.0538): beats (boot z +3.32) | 0.5490 vs 0.5000 (+0.0490): beats (boot z +2.87) |
| class_prior | direction/brier | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.69) | 0.2485 vs 0.2500 (+0.0014): beats (DM z +2.96) | 0.2490 vs 0.2500 (+0.0009): beats, noise (DM z +1.53) |
| class_prior | direction/ece_pos | 0.0073 vs 0.0004 (-0.0069): does not beat, noise (boot z -0.92) | 0.0222 vs 0.0015 (-0.0207): does not beat, noise (boot z -1.84) | 0.0172 vs 0.0002 (-0.0169): does not beat, noise (boot z -1.57) |
| class_prior | direction/acc | 0.5019 vs 0.5068 (-0.0049): does not beat, noise (DM z -0.27) | 0.5372 vs 0.5071 (+0.0300): beats (DM z +2.07) | 0.5322 vs 0.5033 (+0.0289): beats, noise (DM z +1.54) |
| class_prior | direction/bal_acc | 0.5026 vs 0.5000 (+0.0026): beats, noise (boot z +0.23) | 0.5344 vs 0.5000 (+0.0344): beats (boot z +2.94) | 0.5315 vs 0.5000 (+0.0315): beats (boot z +2.22) |
| zero_delta | delta/rmse | 145.46 vs 145.26 (-0.20, -0.14%): does not beat, noise (DM z -0.62) | 178.35 vs 178.52 (+0.17, +0.09%): beats, noise (DM z +0.41) | 208.38 vs 208.51 (+0.14, +0.07%): beats, noise (DM z +0.27) |
| zero_delta | delta/mae | 92.57 vs 92.57 (-0.00, -0.00%): does not beat, noise (DM z -0.02) | 113.98 vs 114.19 (+0.20, +0.18%): beats, noise (DM z +0.83) | 131.48 vs 131.70 (+0.22, +0.17%): beats, noise (DM z +0.80) |
| mean_delta | delta/rmse | 145.46 vs 145.21 (-0.25, -0.17%): does not beat, noise (DM z -0.71) | 178.35 vs 178.42 (+0.07, +0.04%): beats, noise (DM z +0.15) | 208.38 vs 208.37 (-0.01, -0.00%): does not beat, noise (DM z -0.02) |
| mean_delta | delta/mae | 92.57 vs 92.59 (+0.02, +0.02%): beats, noise (DM z +0.10) | 113.98 vs 114.24 (+0.25, +0.22%): beats, noise (DM z +0.96) | 131.48 vs 131.85 (+0.37, +0.28%): beats, noise (DM z +1.18) |
| const_var | variance/crps | 71.01 vs 79.52 (+8.50, +10.70%): beats (DM z +24.37) | 86.47 vs 97.80 (+11.33, +11.58%): beats (DM z +19.61) | 100.23 vs 113.51 (+13.28, +11.70%): beats (DM z +17.36) |
| const_var | variance/nll | 6.2827 vs 6.4984 (+0.2157): beats (DM z +11.19) | 6.4707 vs 6.7001 (+0.2294): beats (DM z +8.53) | 6.6104 vs 6.8498 (+0.2394): beats (DM z +7.48) |
| const_var | variance/pit_ks | 0.0983 vs 0.1629 (+0.0646): beats (boot z +11.28) | 0.0819 vs 0.1616 (+0.0797): beats (boot z +15.31) | 0.0950 vs 0.1644 (+0.0694): beats (boot z +9.72) |
| const_var | variance/corr_var_err2_spearman | 0.3597 vs 0.0000 (+0.3597): beats (boot z +14.42) | 0.3707 vs 0.0000 (+0.3707): beats (boot z +13.44) | 0.3757 vs 0.0000 (+0.3757): beats (boot z +13.68) |

## Backtest (costs included)

- n_trades: 631
- total_return: 0.1259
- sharpe_net: 15.0216
- sharpe_gross: 15.0216
- sortino: 21.8256
- max_drawdown: 0.0374
- hit_rate: 0.5880
- hit_rate_gross: 0.5880
- profit_factor: 1.3711
- avg_hold_bars: 9.7052
- exposure: 0.4124
- turnover: 1374.6113
- fees_paid: 0.0000
- traded_notional: 13745724.3912
- breakeven_cost_bps: 1.8319
- gross_edge_per_trade_bps: 1.8953
- costs_paid: 0.0000
- gross_pnl: 1259.0441
- net_pnl: 1259.0441

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 325.5395, indicator 339.6358 (clip 20).
Clipped steps over the run: main 15.0000, indicator 42.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 37.5107 / 34.7964 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3836.0000 / 4099.0000 / 4181.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 19.9644 / 26.2881 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3869.0000 / 4100.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.9496 / 9.9307 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3849.0000 / 4046.0000 / 4230.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.8663 / 9.0265 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4656.0000 / 4903.0000 / 5075.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.6719 / 18.4648 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3814.0000 / 4087.0000 / 4188.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 22.2670 / 53.5232 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3795.0000 / 4069.0000 / 4207.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 15.5233 / 60.0846 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 4006.0000 / 4237.0000 / 4328.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 41.0209 / 41.0144 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3807.0000 / 4033.0000 / 4208.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 50.7049 / 328.0391 | 4.0000 / 7.0000 | 9.3% / 16.3% | 0.0000 | 3826.0000 / 4071.0000 / 4196.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 22.0097 / 68.4828 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3828.0000 / 4071.0000 / 4226.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 325.5395 / 339.6358 | 3.0000 / 10.0000 | 7.0% / 23.3% | 0.0000 | 3840.0000 / 4068.0000 / 4218.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 49.0893 / 262.2917 | 3.0000 / 9.0000 | 7.0% / 20.9% | 0.0000 | 3837.0000 / 4040.0000 / 4232.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.116 (corr skip/tower=-0.858), h1=0.577 (corr skip/tower=-0.783), h2=0.789 (corr skip/tower=-0.288).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-17T20:14:00 .. 2026-01-28T03:44:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3454, long_above 0.5079, short_below 0.4851, median 0.4965. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +12.59% | +15.02 | +3.74% | 631 |
| buy and hold | -6.52% | -5.89 | +9.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.97% .. +7.36%) | +0.61% | +0.87 | | |

The random null enters at the strategy's rate (0.0723 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 99% of its seeds on net return, 99% on net Sharpe and 99% on gross return.
