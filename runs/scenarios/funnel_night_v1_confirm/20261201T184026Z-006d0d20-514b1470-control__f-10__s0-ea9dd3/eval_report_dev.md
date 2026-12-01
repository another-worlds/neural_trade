# Evaluation report - dev split - run `20261201T184026Z-006d0d20-514b1470-control__f-10__s0-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8764 | 9725 | 10263 |
| n_eff of the scored moves (n scored // bars ahead) | 876 | 648 | 513 |
| true up-rate | 0.4932 | 0.4929 | 0.4967 |
| calls up (predicted up-rate) | 0.2513 | 0.3297 | 0.2744 |
| accuracy | 0.5199 | 0.5452 | 0.5389 |
| balanced accuracy | 0.5165 | 0.5428 | 0.5375 |
| precision (up) | 0.5259 | 0.5577 | 0.5650 |
| recall / sensitivity (up) | 0.2679 | 0.3730 | 0.3121 |
| specificity (down) | 0.7650 | 0.7125 | 0.7628 |
| F1 (up) | 0.3550 | 0.4471 | 0.4021 |
| MCC | 0.0379 | 0.0910 | 0.0839 |
| AUC | 0.5409 | 0.5596 | 0.5557 |
| Brier | 0.2497 | 0.2480 | 0.2486 |
| ECE (positive class) | 0.0168 | 0.0157 | 0.0214 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0068 | 0.0071 | 0.0033 |
| TP / FP / TN / FN | 1158 / 1044 / 3398 / 3164 | 1788 / 1418 / 3514 / 3005 | 1591 / 1225 / 3940 / 3507 |
| Gaussian readout: calls up | 0.3388 | 0.3343 | 0.3631 |
| Gaussian readout: MCC | 0.0308 | 0.0771 | 0.0787 |
| Gaussian readout: AUC | 0.5361 | 0.5482 | 0.5516 |
| Gaussian readout: Brier | 0.2495 | 0.2491 | 0.2491 |
| Gaussian readout: ECE | 0.0084 | 0.0276 | 0.0273 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.17 | 178.40 | 208.48 |
| RMSE ($), raw heads | 146.03 | 182.37 | 216.64 |
| RMSE ($), zero prediction | 145.26 | 178.52 | 208.51 |
| MAE ($), served | 92.49 | 114.02 | 131.52 |
| MAE ($), raw heads | 94.00 | 119.63 | 140.89 |
| MAE ($), zero prediction | 92.57 | 114.19 | 131.70 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0012 | 0.0013 | 0.0003 |
| skill vs zero, raw heads | -0.0107 | -0.0437 | -0.0795 |
| EV, served | 0.0008 | 0.0007 | -0.0003 |
| EV, raw heads | -0.0110 | -0.0396 | -0.0780 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0303 | 0.0257 | 0.0077 |
| corr, Spearman, raw heads | 0.0477 | 0.0656 | 0.0682 |
| mean predicted ($), served | -1.10 | -2.02 | -1.90 |
| mean predicted ($), raw heads | -7.34 | -19.21 | -20.07 |
| mean realised ($) | -4.15 | -6.23 | -8.31 |
| share predicted up, raw heads | 0.2937 | 0.2914 | 0.3288 |
| share realised up | 0.4918 | 0.4938 | 0.5012 |
| shrink beta (served = beta x raw, fit on cal) | 0.1494 | 0.1050 | 0.0946 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 71.44 | 87.13 | 101.51 |
| CRPSS vs constant variance | 0.1016 | 0.1091 | 0.1057 |
| NLL | 6.2946 | 6.4844 | 6.6355 |
| PIT KS | 0.1041 | 0.0915 | 0.1051 |
| var / err^2 Spearman | 0.3492 | 0.3620 | 0.3510 |
| coverage of the 90% interval | 0.9022 | 0.9038 | 0.9009 |
| width of the 90% interval ($) | 422.48 | 519.63 | 594.27 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0497 | [0.0167, 0.0814] | WORKS |
| h1 | 0.0255 | [-0.0052, 0.0612] | NOISE |
| h2 | 0.0274 | [-0.0080, 0.0628] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.149 / h1 0.105 / h2 0.095) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8894 | 0.7939 | 0.5993 |
| abs(d h1) <= abs(d h2) | 0.8480 | 0.7828 | 0.5729 |
| full chain h0 <= h1 <= h2 | 0.7517 | 0.6062 | 0.3116 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8207 | 0.8423 | 0.7999 | 0.6439 |
| expected if the two signs were independent | 0.6198 | 0.5804 | 0.5875 | 0.4035 |

- P(up) unanimity (all three horizons call the same side): 0.6955

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0379 vs 0.0269 (+0.0110): beats, noise (boot z +0.45) | 0.0910 vs 0.0330 (+0.0580): beats (boot z +2.29) | 0.0839 vs 0.0472 (+0.0367): beats, noise (boot z +1.13) |
| logreg_lags | direction/auc | 0.5409 vs 0.5109 (+0.0300): beats, noise (boot z +1.69) | 0.5596 vs 0.5167 (+0.0429): beats (boot z +2.46) | 0.5557 vs 0.5366 (+0.0192): beats, noise (boot z +0.88) |
| logreg_lags | direction/brier | 0.2497 vs 0.2499 (+0.0001): beats, noise (DM z +0.46) | 0.2480 vs 0.2499 (+0.0019): beats (DM z +2.01) | 0.2486 vs 0.2496 (+0.0010): beats, noise (DM z +1.67) |
| logreg_lags | direction/ece_pos | 0.0168 vs 0.0054 (-0.0113): does not beat, noise (boot z -1.22) | 0.0157 vs 0.0102 (-0.0055): does not beat, noise (boot z -0.61) | 0.0214 vs 0.0146 (-0.0068): does not beat, noise (boot z -0.63) |
| logreg_lags | direction/acc | 0.5199 vs 0.5149 (+0.0049): beats, noise (DM z +0.46) | 0.5452 vs 0.5177 (+0.0275): beats (DM z +2.37) | 0.5389 vs 0.5226 (+0.0164): beats, noise (DM z +1.24) |
| logreg_lags | direction/bal_acc | 0.5165 vs 0.5111 (+0.0054): beats, noise (boot z +0.51) | 0.5428 vs 0.5139 (+0.0289): beats (boot z +2.52) | 0.5375 vs 0.5211 (+0.0164): beats, noise (boot z +1.13) |
| class_prior | direction/mcc | 0.0379 vs 0.0000 (+0.0379): beats, noise (boot z +1.75) | 0.0910 vs 0.0000 (+0.0910): beats (boot z +4.10) | 0.0839 vs 0.0000 (+0.0839): beats (boot z +3.55) |
| class_prior | direction/auc | 0.5409 vs 0.5000 (+0.0409): beats (boot z +2.82) | 0.5596 vs 0.5000 (+0.0596): beats (boot z +4.10) | 0.5557 vs 0.5000 (+0.0557): beats (boot z +3.55) |
| class_prior | direction/brier | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +1.22) | 0.2480 vs 0.2500 (+0.0019): beats (DM z +2.11) | 0.2486 vs 0.2500 (+0.0014): beats (DM z +2.57) |
| class_prior | direction/ece_pos | 0.0168 vs 0.0004 (-0.0164): does not beat, noise (boot z -1.66) | 0.0157 vs 0.0015 (-0.0142): does not beat, noise (boot z -1.61) | 0.0214 vs 0.0002 (-0.0211): does not beat, significantly worse (boot z -2.21) |
| class_prior | direction/acc | 0.5199 vs 0.5068 (+0.0130): beats, noise (DM z +1.14) | 0.5452 vs 0.5071 (+0.0380): beats (DM z +2.53) | 0.5389 vs 0.5033 (+0.0357): beats (DM z +2.64) |
| class_prior | direction/bal_acc | 0.5165 vs 0.5000 (+0.0165): beats, noise (boot z +1.74) | 0.5428 vs 0.5000 (+0.0428): beats (boot z +4.08) | 0.5375 vs 0.5000 (+0.0375): beats (boot z +3.52) |
| zero_delta | delta/rmse | 145.17 vs 145.26 (+0.09, +0.06%): beats, noise (DM z +1.23) | 178.40 vs 178.52 (+0.12, +0.07%): beats, noise (DM z +0.92) | 208.48 vs 208.51 (+0.03, +0.02%): beats, noise (DM z +0.19) |
| zero_delta | delta/mae | 92.49 vs 92.57 (+0.08, +0.09%): beats, noise (DM z +1.42) | 114.02 vs 114.19 (+0.17, +0.15%): beats, noise (DM z +1.67) | 131.52 vs 131.70 (+0.18, +0.14%): beats, noise (DM z +1.27) |
| mean_delta | delta/rmse | 145.17 vs 145.21 (+0.03, +0.02%): beats, noise (DM z +0.38) | 178.40 vs 178.42 (+0.02, +0.01%): beats, noise (DM z +0.14) | 208.48 vs 208.37 (-0.11, -0.05%): does not beat, noise (DM z -0.46) |
| mean_delta | delta/mae | 92.49 vs 92.59 (+0.10, +0.11%): beats, noise (DM z +1.70) | 114.02 vs 114.24 (+0.22, +0.19%): beats (DM z +2.13) | 131.52 vs 131.85 (+0.33, +0.25%): beats (DM z +2.04) |
| const_var | variance/crps | 71.44 vs 79.52 (+8.08, +10.16%): beats (DM z +25.43) | 87.13 vs 97.80 (+10.67, +10.91%): beats (DM z +18.82) | 101.51 vs 113.51 (+12.00, +10.57%): beats (DM z +16.44) |
| const_var | variance/nll | 6.2946 vs 6.4984 (+0.2038): beats (DM z +11.01) | 6.4844 vs 6.7001 (+0.2157): beats (DM z +8.33) | 6.6355 vs 6.8498 (+0.2142): beats (DM z +7.87) |
| const_var | variance/pit_ks | 0.1041 vs 0.1629 (+0.0588): beats (boot z +13.34) | 0.0915 vs 0.1616 (+0.0701): beats (boot z +13.76) | 0.1051 vs 0.1644 (+0.0593): beats (boot z +9.39) |
| const_var | variance/corr_var_err2_spearman | 0.3492 vs 0.0000 (+0.3492): beats (boot z +14.55) | 0.3620 vs 0.0000 (+0.3620): beats (boot z +14.37) | 0.3510 vs 0.0000 (+0.3510): beats (boot z +13.07) |

## Backtest (costs included)

- n_trades: 557
- total_return: 0.0230
- sharpe_net: 3.3965
- sharpe_gross: 3.3965
- sortino: 4.7689
- max_drawdown: 0.0284
- hit_rate: 0.5368
- hit_rate_gross: 0.5368
- profit_factor: 1.0748
- avg_hold_bars: 10.3357
- exposure: 0.3877
- turnover: 1128.7000
- fees_paid: 0.0000
- traded_notional: 11286930.8854
- breakeven_cost_bps: 0.4076
- gross_edge_per_trade_bps: 0.4225
- costs_paid: 0.0000
- gross_pnl: 230.0455
- net_pnl: 230.0455

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 461.3578, indicator 688.1366 (clip 20).
Clipped steps over the run: main 35.0000, indicator 44.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.7158 / 28.0101 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3842.0000 / 4076.0000 / 4183.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.3939 / 11.2469 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3860.0000 / 4077.0000 / 4216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.4813 / 7.0655 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3810.0000 / 4021.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.8978 / 21.2659 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4602.0000 / 4884.0000 / 5077.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 297.4136 / 455.2993 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3869.0000 / 4102.0000 / 4208.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 22.4045 / 51.7886 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3867.0000 / 4091.0000 / 4211.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 132.3931 / 315.1736 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3947.0000 / 4253.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 17.6746 / 293.0993 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3795.0000 / 4079.0000 / 4226.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 461.3578 / 688.1366 | 3.0000 / 6.0000 | 7.0% / 14.0% | 0.0000 | 3849.0000 / 4076.0000 / 4218.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 38.0837 / 107.1575 | 5.0000 / 8.0000 | 11.6% / 18.6% | 0.0000 | 3823.0000 / 4081.0000 / 4187.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 70.1411 / 167.2645 | 8.0000 / 11.0000 | 18.6% / 25.6% | 0.0000 | 3871.0000 / 4101.0000 / 4266.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 29.9410 / 52.9285 | 15.0000 / 10.0000 | 34.9% / 23.3% | 0.0000 | 3852.0000 / 4024.0000 / 4184.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.929 (corr skip/tower=-0.837), h1=0.132 (corr skip/tower=-0.365), h2=0.486 (corr skip/tower=-0.659).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-17T20:14:00 .. 2026-01-28T03:44:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3927, long_above 0.5104, short_below 0.4710, median 0.4904. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.30% | +3.40 | +2.84% | 557 |
| buy and hold | -6.52% | -5.89 | +9.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.06% .. +6.03%) | +0.67% | +0.97 | | |

The random null enters at the strategy's rate (0.0612 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 63% of its seeds on net return, 63% on net Sharpe and 63% on gross return.
