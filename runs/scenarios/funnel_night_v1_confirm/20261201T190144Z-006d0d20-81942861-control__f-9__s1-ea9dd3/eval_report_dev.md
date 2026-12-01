# Evaluation report - dev split - run `20261201T190144Z-006d0d20-81942861-control__f-9__s1-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10777 | 11541 | 11943 |
| n_eff of the scored moves (n scored // bars ahead) | 1077 | 769 | 597 |
| true up-rate | 0.4981 | 0.5011 | 0.5020 |
| calls up (predicted up-rate) | 0.7219 | 0.6289 | 0.5382 |
| accuracy | 0.5075 | 0.5147 | 0.5015 |
| balanced accuracy | 0.5083 | 0.5144 | 0.5014 |
| precision (up) | 0.5039 | 0.5125 | 0.5033 |
| recall / sensitivity (up) | 0.7303 | 0.6433 | 0.5396 |
| specificity (down) | 0.2864 | 0.3856 | 0.4632 |
| F1 (up) | 0.5963 | 0.5705 | 0.5208 |
| MCC | 0.0186 | 0.0298 | 0.0028 |
| AUC | 0.5164 | 0.5207 | 0.5060 |
| Brier | 0.2500 | 0.2498 | 0.2501 |
| ECE (positive class) | 0.0053 | 0.0082 | 0.0081 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0019 | 0.0011 | 0.0020 |
| TP / FP / TN / FN | 3920 / 3860 / 1549 / 1448 | 3720 / 3538 / 2220 / 2063 | 3235 / 3193 / 2755 / 2760 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7915 | 0.8219 | 0.7848 |
| Gaussian readout of the raw heads: MCC | 0.0271 | 0.0416 | 0.0159 |
| Gaussian readout of the raw heads: AUC | 0.5189 | 0.5269 | 0.5165 |
| Gaussian readout of the raw heads: Brier | 0.2514 | 0.2526 | 0.2553 |
| Gaussian readout of the raw heads: ECE | 0.0365 | 0.0402 | 0.0614 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.45 | 177.09 | 203.56 |
| RMSE ($), raw heads | 146.07 | 178.39 | 208.08 |
| RMSE ($), zero prediction | 145.45 | 177.09 | 203.56 |
| MAE ($), served | 98.27 | 119.90 | 137.99 |
| MAE ($), raw heads | 98.75 | 120.55 | 140.82 |
| MAE ($), zero prediction | 98.27 | 119.90 | 137.99 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0086 | -0.0147 | -0.0449 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0042 | -0.0073 | -0.0290 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0311 | 0.0200 | -0.0074 |
| corr, Spearman, raw heads | 0.0309 | 0.0457 | 0.0249 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 8.36 | 13.27 | 23.03 |
| mean realised ($) | -1.38 | -2.11 | -2.81 |
| share predicted up, raw heads | 0.7945 | 0.8246 | 0.7834 |
| share realised up | 0.5010 | 0.5003 | 0.5092 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 73.38 | 89.85 | 103.57 |
| CRPSS vs constant variance | 0.0302 | 0.0241 | 0.0244 |
| NLL | 6.3143 | 6.5237 | 6.6783 |
| PIT KS | 0.0575 | 0.0715 | 0.0778 |
| var / err^2 Spearman | 0.3190 | 0.3135 | 0.3076 |
| coverage of the 90% interval | 0.9098 | 0.9104 | 0.9055 |
| width of the 90% interval ($) | 459.40 | 565.42 | 654.02 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0015 | [-0.0304, 0.0370] | NOISE |
| h1 | 0.0196 | [-0.0131, 0.0521] | NOISE |
| h2 | 0.0226 | [-0.0045, 0.0500] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7837 | n/a (beta = 0: served delta is 0) | 0.5938 |
| abs(d h1) <= abs(d h2) | 0.7692 | n/a (beta = 0: served delta is 0) | 0.5682 |
| full chain h0 <= h1 <= h2 | 0.5932 | n/a (beta = 0: served delta is 0) | 0.3015 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7521 | 0.7417 | 0.5550 | 0.3654 |
| expected if the two signs were independent | 0.6453 | 0.5823 | 0.5231 | 0.2792 |

- P(up) unanimity (all three horizons call the same side): 0.4612

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0186 vs 0.0500 (-0.0315): does not beat, noise (boot z -1.44) | 0.0298 vs 0.0579 (-0.0281): does not beat, noise (boot z -1.07) | 0.0028 vs 0.0419 (-0.0391): does not beat, noise (boot z -1.47) |
| logreg_lags | direction/auc | 0.5164 vs 0.5361 (-0.0198): does not beat, noise (boot z -1.29) | 0.5207 vs 0.5365 (-0.0158): does not beat, noise (boot z -0.99) | 0.5060 vs 0.5335 (-0.0275): does not beat, noise (boot z -1.62) |
| logreg_lags | direction/brier | 0.2500 vs 0.2491 (-0.0009): does not beat, noise (DM z -1.11) | 0.2498 vs 0.2492 (-0.0007): does not beat, noise (DM z -0.67) | 0.2501 vs 0.2493 (-0.0007): does not beat, noise (DM z -0.65) |
| logreg_lags | direction/ece_pos | 0.0053 vs 0.0101 (+0.0048): beats, noise (boot z +0.64) | 0.0082 vs 0.0122 (+0.0040): beats, noise (boot z +0.40) | 0.0081 vs 0.0123 (+0.0041): beats, noise (boot z +0.39) |
| logreg_lags | direction/acc | 0.5075 vs 0.5234 (-0.0160): does not beat, noise (DM z -1.62) | 0.5147 vs 0.5270 (-0.0123): does not beat, noise (DM z -1.02) | 0.5015 vs 0.5201 (-0.0186): does not beat, noise (DM z -1.35) |
| logreg_lags | direction/bal_acc | 0.5083 vs 0.5240 (-0.0157): does not beat, noise (boot z -1.55) | 0.5144 vs 0.5266 (-0.0122): does not beat, noise (boot z -0.99) | 0.5014 vs 0.5194 (-0.0180): does not beat, noise (boot z -1.43) |
| class_prior | direction/mcc | 0.0186 vs 0.0000 (+0.0186): beats, noise (boot z +0.96) | 0.0298 vs 0.0000 (+0.0298): beats, noise (boot z +1.34) | 0.0028 vs 0.0000 (+0.0028): beats, noise (boot z +0.16) |
| class_prior | direction/auc | 0.5164 vs 0.5000 (+0.0164): beats, noise (boot z +1.31) | 0.5207 vs 0.5000 (+0.0207): beats, noise (boot z +1.43) | 0.5060 vs 0.5000 (+0.0060): beats, noise (boot z +0.53) |
| class_prior | direction/brier | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.58) | 0.2498 vs 0.2502 (+0.0003): beats, noise (DM z +0.89) | 0.2501 vs 0.2502 (+0.0001): beats, noise (DM z +0.17) |
| class_prior | direction/ece_pos | 0.0053 vs 0.0107 (+0.0055): beats, noise (boot z +0.63) | 0.0082 vs 0.0127 (+0.0044): beats, noise (boot z +0.39) | 0.0081 vs 0.0126 (+0.0044): beats, noise (boot z +0.38) |
| class_prior | direction/acc | 0.5075 vs 0.4981 (+0.0094): beats, noise (DM z +0.87) | 0.5147 vs 0.5011 (+0.0136): beats, noise (DM z +0.93) | 0.5015 vs 0.5020 (-0.0004): does not beat, noise (DM z -0.02) |
| class_prior | direction/bal_acc | 0.5083 vs 0.5000 (+0.0083): beats, noise (boot z +0.96) | 0.5144 vs 0.5000 (+0.0144): beats, noise (boot z +1.34) | 0.5014 vs 0.5000 (+0.0014): beats, noise (boot z +0.16) |
| zero_delta | delta/rmse | 145.45 vs 145.45 (+0.00, +0.00%): does not beat | 177.09 vs 177.09 (+0.00, +0.00%): does not beat | 203.56 vs 203.56 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 98.27 vs 98.27 (+0.00, +0.00%): does not beat | 119.90 vs 119.90 (+0.00, +0.00%): does not beat | 137.99 vs 137.99 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 145.45 vs 145.46 (+0.01, +0.01%): beats, noise (DM z +0.53) | 177.09 vs 177.11 (+0.02, +0.01%): beats, noise (DM z +0.54) | 203.56 vs 203.59 (+0.03, +0.02%): beats, noise (DM z +0.54) |
| mean_delta | delta/mae | 98.27 vs 98.27 (+0.00, +0.00%): beats, noise (DM z +0.11) | 119.90 vs 119.91 (+0.00, +0.00%): beats, noise (DM z +0.12) | 137.99 vs 137.97 (-0.02, -0.02%): does not beat, noise (DM z -0.45) |
| const_var | variance/crps | 73.38 vs 75.66 (+2.28, +3.02%): beats (DM z +8.44) | 89.85 vs 92.07 (+2.22, +2.41%): beats (DM z +5.28) | 103.57 vs 106.16 (+2.60, +2.44%): beats (DM z +4.78) |
| const_var | variance/nll | 6.3143 vs 6.4033 (+0.0891): beats (DM z +5.25) | 6.5237 vs 6.6017 (+0.0780): beats (DM z +3.73) | 6.6783 vs 6.7425 (+0.0641): beats (DM z +2.28) |
| const_var | variance/pit_ks | 0.0575 vs 0.0921 (+0.0346): beats (boot z +5.28) | 0.0715 vs 0.0974 (+0.0259): beats (boot z +3.61) | 0.0778 vs 0.0982 (+0.0204): beats (boot z +3.03) |
| const_var | variance/corr_var_err2_spearman | 0.3190 vs 0.0000 (+0.3190): beats (boot z +13.13) | 0.3135 vs 0.0000 (+0.3135): beats (boot z +12.44) | 0.3076 vs 0.0000 (+0.3076): beats (boot z +11.49) |

## Backtest (costs included)

- n_trades: 445
- total_return: -0.0123
- sharpe_net: -1.1525
- sharpe_gross: -1.1525
- sortino: -1.5382
- max_drawdown: 0.0575
- hit_rate: 0.5910
- hit_rate_gross: 0.5910
- profit_factor: 0.9698
- avg_hold_bars: 9.5236
- exposure: 0.2854
- turnover: 885.6194
- fees_paid: 0.0000
- traded_notional: 8856481.1414
- breakeven_cost_bps: -0.2786
- gross_edge_per_trade_bps: -0.2485
- costs_paid: 0.0000
- gross_pnl: -123.3557
- net_pnl: -123.3557

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 95.1973, indicator 397.8009 (clip 20).
Clipped steps over the run: main 18.0000, indicator 47.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 37.0069 / 16.2440 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3144.0000 / 3440.0000 / 3575.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 8.8740 / 30.3143 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3108.0000 / 3416.0000 / 3612.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.3165 / 22.8385 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3068.0000 / 3434.0000 / 3621.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.0693 / 23.7766 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3719.0000 / 4141.0000 / 4369.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 35.7038 / 394.1660 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3155.0000 / 3456.0000 / 3647.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 10.9374 / 32.1604 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3090.0000 / 3423.0000 / 3605.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 27.9053 / 115.0633 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 3208.0000 / 3548.0000 / 3756.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.5817 / 253.6521 | 3.0000 / 11.0000 | 7.0% / 25.6% | 0.0000 | 3104.0000 / 3349.0000 / 3582.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 32.1743 / 230.5318 | 5.0000 / 11.0000 | 11.6% / 25.6% | 0.0000 | 3127.0000 / 3457.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 95.1973 / 397.8009 | 6.0000 / 10.0000 | 14.0% / 23.3% | 0.0000 | 3123.0000 / 3407.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.695 (corr skip/tower=-0.803), h1=0.299 (corr skip/tower=-0.799), h2=1.113 (corr skip/tower=-0.640).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-17T18:47:00 .. 2026-02-28T02:17:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.234, long_above 0.5070, short_below 0.4920, median 0.5007. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.23% | -1.15 | +5.75% | 445 |
| buy and hold | -2.97% | -1.73 | +8.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.72% .. +5.33%) | -0.82% | -1.02 | | |

The random null enters at the strategy's rate (0.0419 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 46% of its seeds on net return, 47% on net Sharpe and 46% on gross return.
