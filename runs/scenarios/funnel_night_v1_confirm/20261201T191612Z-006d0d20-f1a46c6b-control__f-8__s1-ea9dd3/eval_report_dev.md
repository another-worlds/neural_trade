# Evaluation report - dev split - run `20261201T191612Z-006d0d20-f1a46c6b-control__f-8__s1-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10177 | 11016 | 11567 |
| n_eff of the scored moves (n scored // bars ahead) | 1017 | 734 | 578 |
| true up-rate | 0.4884 | 0.4898 | 0.4923 |
| calls up (predicted up-rate) | 0.4931 | 0.2643 | 0.4897 |
| accuracy | 0.5183 | 0.5310 | 0.5013 |
| balanced accuracy | 0.5182 | 0.5263 | 0.5012 |
| precision (up) | 0.5068 | 0.5395 | 0.4935 |
| recall / sensitivity (up) | 0.5117 | 0.2911 | 0.4909 |
| specificity (down) | 0.5247 | 0.7614 | 0.5115 |
| F1 (up) | 0.5092 | 0.3782 | 0.4922 |
| MCC | 0.0363 | 0.0595 | 0.0024 |
| AUC | 0.5235 | 0.5384 | 0.5046 |
| Brier | 0.2498 | 0.2497 | 0.2499 |
| ECE (positive class) | 0.0113 | 0.0240 | 0.0077 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0116 | 0.0102 | 0.0077 |
| TP / FP / TN / FN | 2543 / 2475 / 2732 / 2427 | 1571 / 1341 / 4279 / 3825 | 2795 / 2869 / 3004 / 2899 |
| Gaussian readout: calls up | 0.1036 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0034 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5313 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2499 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0100 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.1036 | 0.0947 | 0.1178 |
| Gaussian readout of the raw heads: MCC | 0.0034 | 0.0683 | 0.0274 |
| Gaussian readout of the raw heads: AUC | 0.5313 | 0.5566 | 0.5357 |
| Gaussian readout of the raw heads: Brier | 0.2541 | 0.2494 | 0.2513 |
| Gaussian readout of the raw heads: ECE | 0.0689 | 0.0447 | 0.0473 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 146.85 | 178.61 | 203.27 |
| RMSE ($), raw heads | 148.61 | 180.17 | 205.67 |
| RMSE ($), zero prediction | 146.86 | 178.61 | 203.27 |
| MAE ($), served | 91.09 | 111.83 | 129.04 |
| MAE ($), raw heads | 92.97 | 112.75 | 131.01 |
| MAE ($), zero prediction | 91.11 | 111.83 | 129.04 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0001 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0239 | -0.0175 | -0.0238 |
| EV, served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0090 | -0.0072 | -0.0120 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0007 | 0.0133 | 0.0091 |
| corr, Spearman, raw heads | 0.0612 | 0.0804 | 0.0492 |
| mean predicted ($), served | -0.42 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -19.79 | -20.85 | -25.67 |
| mean realised ($) | -1.74 | -2.55 | -3.36 |
| share predicted up, raw heads | 0.0885 | 0.0973 | 0.1215 |
| share realised up | 0.4942 | 0.4905 | 0.4920 |
| shrink beta (served = beta x raw, fit on cal) | 0.0213 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 70.42 | 86.84 | 99.92 |
| CRPSS vs constant variance | 0.0854 | 0.0780 | 0.0762 |
| NLL | 6.4069 | 6.6202 | 6.7643 |
| PIT KS | 0.0958 | 0.0914 | 0.0904 |
| var / err^2 Spearman | 0.2673 | 0.2538 | 0.2395 |
| coverage of the 90% interval | 0.8983 | 0.8978 | 0.8964 |
| width of the 90% interval ($) | 398.71 | 495.07 | 571.67 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0232 | [-0.0070, 0.0559] | NOISE |
| h1 | 0.0282 | [-0.0024, 0.0651] | NOISE |
| h2 | 0.0110 | [-0.0179, 0.0362] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.021 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4746 | n/a (beta = 0: served delta is 0) | 0.5916 |
| abs(d h1) <= abs(d h2) | 0.6354 | n/a (beta = 0: served delta is 0) | 0.5686 |
| full chain h0 <= h1 <= h2 | 0.3420 | n/a (beta = 0: served delta is 0) | 0.3030 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5244 | 0.7630 | 0.5258 | 0.2289 |
| expected if the two signs were independent | 0.4933 | 0.6983 | 0.5146 | 0.2121 |

- P(up) unanimity (all three horizons call the same side): 0.3686

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0363 vs 0.0858 (-0.0494): does not beat, significantly worse (boot z -2.06) | 0.0595 vs 0.0813 (-0.0217): does not beat, noise (boot z -1.02) | 0.0024 vs 0.0696 (-0.0673): does not beat, significantly worse (boot z -2.29) |
| logreg_lags | direction/auc | 0.5235 vs 0.5660 (-0.0425): does not beat, significantly worse (boot z -3.01) | 0.5384 vs 0.5574 (-0.0189): does not beat, noise (boot z -1.43) | 0.5046 vs 0.5612 (-0.0566): does not beat, significantly worse (boot z -3.31) |
| logreg_lags | direction/brier | 0.2498 vs 0.2481 (-0.0017): does not beat, significantly worse (DM z -3.24) | 0.2497 vs 0.2481 (-0.0016): does not beat, significantly worse (DM z -3.17) | 0.2499 vs 0.2483 (-0.0017): does not beat, significantly worse (DM z -3.00) |
| logreg_lags | direction/ece_pos | 0.0113 vs 0.0234 (+0.0121): beats, noise (boot z +1.50) | 0.0240 vs 0.0198 (-0.0043): does not beat, noise (boot z -0.47) | 0.0077 vs 0.0159 (+0.0082): beats, noise (boot z +0.95) |
| logreg_lags | direction/acc | 0.5183 vs 0.5401 (-0.0218): does not beat, noise (DM z -1.59) | 0.5310 vs 0.5389 (-0.0079): does not beat, noise (DM z -0.93) | 0.5013 vs 0.5330 (-0.0316): does not beat, significantly worse (DM z -2.04) |
| logreg_lags | direction/bal_acc | 0.5182 vs 0.5326 (-0.0144): does not beat, noise (boot z -1.35) | 0.5263 vs 0.5330 (-0.0068): does not beat, noise (boot z -0.75) | 0.5012 vs 0.5286 (-0.0274): does not beat, significantly worse (boot z -2.08) |
| class_prior | direction/mcc | 0.0363 vs 0.0000 (+0.0363): beats, noise (boot z +1.86) | 0.0595 vs 0.0000 (+0.0595): beats (boot z +3.07) | 0.0024 vs 0.0000 (+0.0024): beats, noise (boot z +0.12) |
| class_prior | direction/auc | 0.5235 vs 0.5000 (+0.0235): beats, noise (boot z +1.85) | 0.5384 vs 0.5000 (+0.0384): beats (boot z +2.75) | 0.5046 vs 0.5000 (+0.0046): beats, noise (boot z +0.39) |
| class_prior | direction/brier | 0.2498 vs 0.2499 (+0.0001): beats, noise (DM z +0.15) | 0.2497 vs 0.2499 (+0.0002): beats, noise (DM z +0.81) | 0.2499 vs 0.2499 (+0.0000): beats, noise (DM z +0.08) |
| class_prior | direction/ece_pos | 0.0113 vs 0.0013 (-0.0101): does not beat, noise (boot z -1.44) | 0.0240 vs 0.0006 (-0.0234): does not beat, significantly worse (boot z -2.04) | 0.0077 vs 0.0003 (-0.0074): does not beat, noise (boot z -1.03) |
| class_prior | direction/acc | 0.5183 vs 0.5116 (+0.0067): beats, noise (DM z +0.43) | 0.5310 vs 0.5102 (+0.0209): beats, noise (DM z +1.91) | 0.5013 vs 0.5077 (-0.0064): does not beat, noise (DM z -0.35) |
| class_prior | direction/bal_acc | 0.5182 vs 0.5000 (+0.0182): beats, noise (boot z +1.86) | 0.5263 vs 0.5000 (+0.0263): beats (boot z +3.08) | 0.5012 vs 0.5000 (+0.0012): beats, noise (boot z +0.12) |
| zero_delta | delta/rmse | 146.85 vs 146.86 (+0.00, +0.00%): beats, noise (DM z +0.33) | 178.61 vs 178.61 (+0.00, +0.00%): does not beat | 203.27 vs 203.27 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 91.09 vs 91.11 (+0.02, +0.02%): beats, noise (DM z +1.91) | 111.83 vs 111.83 (+0.00, +0.00%): does not beat | 129.04 vs 129.04 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 146.85 vs 146.88 (+0.03, +0.02%): beats, noise (DM z +0.25) | 178.61 vs 178.66 (+0.04, +0.02%): beats, noise (DM z +0.22) | 203.27 vs 203.34 (+0.07, +0.03%): beats, noise (DM z +0.23) |
| mean_delta | delta/mae | 91.09 vs 91.16 (+0.08, +0.08%): beats, noise (DM z +0.91) | 111.83 vs 111.89 (+0.06, +0.05%): beats, noise (DM z +0.36) | 129.04 vs 129.17 (+0.13, +0.10%): beats, noise (DM z +0.52) |
| const_var | variance/crps | 70.42 vs 76.99 (+6.57, +8.54%): beats (DM z +16.18) | 86.84 vs 94.18 (+7.34, +7.80%): beats (DM z +12.01) | 99.92 vs 108.15 (+8.24, +7.62%): beats (DM z +10.17) |
| const_var | variance/nll | 6.4069 vs 6.4903 (+0.0834): beats, noise (DM z +1.19) | 6.6202 vs 6.6867 (+0.0665): beats, noise (DM z +1.10) | 6.7643 vs 6.8194 (+0.0551): beats, noise (DM z +0.83) |
| const_var | variance/pit_ks | 0.0958 vs 0.1575 (+0.0618): beats (boot z +8.06) | 0.0914 vs 0.1581 (+0.0667): beats (boot z +8.39) | 0.0904 vs 0.1590 (+0.0685): beats (boot z +6.88) |
| const_var | variance/corr_var_err2_spearman | 0.2673 vs 0.0000 (+0.2673): beats (boot z +11.12) | 0.2538 vs 0.0000 (+0.2538): beats (boot z +9.81) | 0.2395 vs 0.0000 (+0.2395): beats (boot z +8.79) |

## Backtest (costs included)

- n_trades: 417
- total_return: -0.0366
- sharpe_net: -4.2069
- sharpe_gross: -4.2069
- sortino: -5.6111
- max_drawdown: 0.0551
- hit_rate: 0.5683
- hit_rate_gross: 0.5683
- profit_factor: 0.8991
- avg_hold_bars: 9.5612
- exposure: 0.2685
- turnover: 827.5835
- fees_paid: 0.0000
- traded_notional: 8275009.1558
- breakeven_cost_bps: -0.8849
- gross_edge_per_trade_bps: -0.8662
- costs_paid: 0.0000
- gross_pnl: -366.1134
- net_pnl: -366.1134

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 52.4430, indicator 197.2247 (clip 20).
Clipped steps over the run: main 8.0000, indicator 37.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 38.0798 / 13.0334 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3371.0000 / 3645.0000 / 3801.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 10.1716 / 5.1267 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3381.0000 / 3624.0000 / 3796.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.9498 / 17.7693 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3392.0000 / 3661.0000 / 3868.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.5167 / 10.5578 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4081.0000 / 4414.0000 / 4607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.9350 / 17.3799 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3332.0000 / 3648.0000 / 3863.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.8071 / 21.3928 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3395.0000 / 3674.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 12.9836 / 70.6119 | 0.0000 / 6.0000 | 0.0% / 14.0% | 0.0000 | 3493.0000 / 3740.0000 / 3936.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.8462 / 122.6102 | 0.0000 / 10.0000 | 0.0% / 23.3% | 0.0000 | 3333.0000 / 3681.0000 / 3832.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 52.4430 / 197.2247 | 2.0000 / 8.0000 | 4.7% / 18.6% | 0.0000 | 3399.0000 / 3637.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 28.3959 / 120.1185 | 5.0000 / 12.0000 | 11.6% / 27.9% | 0.0000 | 3338.0000 / 3694.0000 / 3833.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.393 (corr skip/tower=-0.889), h1=0.591 (corr skip/tower=-0.784), h2=1.016 (corr skip/tower=-0.713).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-20T17:20:00 .. 2026-03-31T00:50:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6592, long_above 0.5090, short_below 0.4886, median 0.4980. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -3.66% | -4.21 | +5.51% | 417 |
| buy and hold | -3.74% | -2.66 | +9.63% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.54% .. +5.97%) | +0.79% | +1.16 | | |

The random null enters at the strategy's rate (0.0384 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 15% of its seeds on net return, 20% on net Sharpe and 15% on gross return.
