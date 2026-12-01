# Evaluation report - dev split - run `20261201T192651Z-006d0d20-8e137274-control__f-7__s0-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9069 | 10113 | 10763 |
| n_eff of the scored moves (n scored // bars ahead) | 906 | 674 | 538 |
| true up-rate | 0.5144 | 0.5153 | 0.5136 |
| calls up (predicted up-rate) | 0.2409 | 0.2424 | 0.2163 |
| accuracy | 0.4879 | 0.5078 | 0.5009 |
| balanced accuracy | 0.4954 | 0.5156 | 0.5086 |
| precision (up) | 0.5048 | 0.5475 | 0.5335 |
| recall / sensitivity (up) | 0.2364 | 0.2575 | 0.2247 |
| specificity (down) | 0.7543 | 0.7738 | 0.7926 |
| F1 (up) | 0.3220 | 0.3503 | 0.3162 |
| MCC | -0.0108 | 0.0365 | 0.0209 |
| AUC | 0.4944 | 0.5233 | 0.4990 |
| Brier | 0.2500 | 0.2499 | 0.2500 |
| ECE (positive class) | 0.0145 | 0.0164 | 0.0146 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0144 | 0.0153 | 0.0136 |
| TP / FP / TN / FN | 1103 / 1082 / 3322 / 3562 | 1342 / 1109 / 3793 / 3869 | 1242 / 1086 / 4149 / 4286 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.1659 | 0.2984 | 0.3688 |
| Gaussian readout of the raw heads: MCC | 0.0094 | -0.0018 | -0.0330 |
| Gaussian readout of the raw heads: AUC | 0.4843 | 0.4898 | 0.4760 |
| Gaussian readout of the raw heads: Brier | 0.2561 | 0.2537 | 0.2559 |
| Gaussian readout of the raw heads: ECE | 0.0582 | 0.0508 | 0.0680 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 115.76 | 142.07 | 162.99 |
| RMSE ($), raw heads | 116.78 | 142.85 | 164.80 |
| RMSE ($), zero prediction | 115.76 | 142.07 | 162.99 |
| MAE ($), served | 77.81 | 96.49 | 111.55 |
| MAE ($), raw heads | 79.72 | 97.80 | 114.33 |
| MAE ($), zero prediction | 77.81 | 96.49 | 111.55 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0177 | -0.0110 | -0.0223 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0070 | -0.0085 | -0.0208 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0162 | 0.0282 | 0.0102 |
| corr, Spearman, raw heads | -0.0064 | -0.0007 | -0.0215 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -11.48 | -6.40 | -5.45 |
| mean realised ($) | 0.47 | 0.73 | 1.03 |
| share predicted up, raw heads | 0.1549 | 0.2892 | 0.3583 |
| share realised up | 0.5131 | 0.5086 | 0.5132 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.57 | 74.52 | 86.30 |
| CRPSS vs constant variance | 0.0655 | 0.0659 | 0.0598 |
| NLL | 6.1561 | 6.3565 | 6.5073 |
| PIT KS | 0.1083 | 0.1063 | 0.1113 |
| var / err^2 Spearman | 0.2280 | 0.2218 | 0.2145 |
| coverage of the 90% interval | 0.8929 | 0.8898 | 0.8882 |
| width of the 90% interval ($) | 345.90 | 428.21 | 494.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0022 | [-0.0338, 0.0337] | NOISE |
| h1 | 0.0210 | [-0.0120, 0.0552] | NOISE |
| h2 | -0.0150 | [-0.0478, 0.0174] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4031 | n/a (beta = 0: served delta is 0) | 0.6004 |
| abs(d h1) <= abs(d h2) | 0.7443 | n/a (beta = 0: served delta is 0) | 0.5755 |
| full chain h0 <= h1 <= h2 | 0.2807 | n/a (beta = 0: served delta is 0) | 0.3114 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7639 | 0.7383 | 0.7068 | 0.4928 |
| expected if the two signs were independent | 0.6903 | 0.6167 | 0.5850 | 0.3712 |

- P(up) unanimity (all three horizons call the same side): 0.6284

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0108 vs 0.0594 (-0.0702): does not beat, significantly worse (boot z -2.37) | 0.0365 vs 0.0448 (-0.0083): does not beat, noise (boot z -0.46) | 0.0209 vs 0.0618 (-0.0409): does not beat, noise (boot z -1.68) |
| logreg_lags | direction/auc | 0.4944 vs 0.5461 (-0.0517): does not beat, significantly worse (boot z -2.63) | 0.5233 vs 0.5450 (-0.0217): does not beat, noise (boot z -1.75) | 0.4990 vs 0.5451 (-0.0461): does not beat, significantly worse (boot z -2.67) |
| logreg_lags | direction/brier | 0.2500 vs 0.2491 (-0.0009): does not beat, noise (DM z -1.56) | 0.2499 vs 0.2492 (-0.0007): does not beat, noise (DM z -1.09) | 0.2500 vs 0.2493 (-0.0007): does not beat, noise (DM z -0.87) |
| logreg_lags | direction/ece_pos | 0.0145 vs 0.0228 (+0.0083): beats, noise (boot z +1.36) | 0.0164 vs 0.0262 (+0.0098): beats, noise (boot z +1.12) | 0.0146 vs 0.0289 (+0.0142): beats, noise (boot z +1.86) |
| logreg_lags | direction/acc | 0.4879 vs 0.5197 (-0.0318): does not beat, significantly worse (DM z -2.52) | 0.5078 vs 0.5114 (-0.0037): does not beat, noise (DM z -0.47) | 0.5009 vs 0.5163 (-0.0154): does not beat, noise (DM z -1.61) |
| logreg_lags | direction/bal_acc | 0.4954 vs 0.5264 (-0.0310): does not beat, significantly worse (boot z -2.41) | 0.5156 vs 0.5193 (-0.0036): does not beat, noise (boot z -0.47) | 0.5086 vs 0.5246 (-0.0160): does not beat, noise (boot z -1.65) |
| class_prior | direction/mcc | -0.0108 vs 0.0000 (-0.0108): does not beat, noise (boot z -0.50) | 0.0365 vs 0.0000 (+0.0365): beats, noise (boot z +1.63) | 0.0209 vs 0.0000 (+0.0209): beats, noise (boot z +1.04) |
| class_prior | direction/auc | 0.4944 vs 0.5000 (-0.0056): does not beat, noise (boot z -0.41) | 0.5233 vs 0.5000 (+0.0233): beats, noise (boot z +1.78) | 0.4990 vs 0.5000 (-0.0010): does not beat, noise (boot z -0.07) |
| class_prior | direction/brier | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.99) | 0.2499 vs 0.2499 (+0.0000): beats, noise (DM z +0.28) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.28) |
| class_prior | direction/ece_pos | 0.0145 vs 0.0117 (-0.0028): does not beat, noise (boot z -0.59) | 0.0164 vs 0.0127 (-0.0037): does not beat, noise (boot z -0.62) | 0.0146 vs 0.0133 (-0.0013): does not beat, noise (boot z -0.30) |
| class_prior | direction/acc | 0.4879 vs 0.5144 (-0.0265): does not beat, noise (DM z -1.17) | 0.5078 vs 0.5153 (-0.0075): does not beat, noise (DM z -0.29) | 0.5009 vs 0.5136 (-0.0127): does not beat, noise (DM z -0.45) |
| class_prior | direction/bal_acc | 0.4954 vs 0.5000 (-0.0046): does not beat, noise (boot z -0.50) | 0.5156 vs 0.5000 (+0.0156): beats, noise (boot z +1.63) | 0.5086 vs 0.5000 (+0.0086): beats, noise (boot z +1.04) |
| zero_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): does not beat | 142.07 vs 142.07 (+0.00, +0.00%): does not beat | 162.99 vs 162.99 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): does not beat | 96.49 vs 96.49 (+0.00, +0.00%): does not beat | 111.55 vs 111.55 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): beats, noise (DM z +0.18) | 142.07 vs 142.07 (+0.00, +0.00%): beats, noise (DM z +0.20) | 162.99 vs 162.99 (+0.00, +0.00%): beats, noise (DM z +0.21) |
| mean_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): beats, noise (DM z +1.42) | 96.49 vs 96.49 (+0.00, +0.00%): beats, noise (DM z +0.81) | 111.55 vs 111.56 (+0.00, +0.00%): beats, noise (DM z +1.07) |
| const_var | variance/crps | 60.57 vs 64.81 (+4.24, +6.55%): beats (DM z +23.15) | 74.52 vs 79.77 (+5.26, +6.59%): beats (DM z +18.83) | 86.30 vs 91.79 (+5.49, +5.98%): beats (DM z +16.65) |
| const_var | variance/nll | 6.1561 vs 6.2818 (+0.1257): beats (DM z +12.61) | 6.3565 vs 6.4835 (+0.1270): beats (DM z +10.82) | 6.5073 vs 6.6214 (+0.1140): beats (DM z +9.91) |
| const_var | variance/pit_ks | 0.1083 vs 0.1504 (+0.0422): beats (boot z +16.79) | 0.1063 vs 0.1487 (+0.0424): beats (boot z +14.41) | 0.1113 vs 0.1489 (+0.0376): beats (boot z +12.26) |
| const_var | variance/corr_var_err2_spearman | 0.2280 vs 0.0000 (+0.2280): beats (boot z +10.59) | 0.2218 vs 0.0000 (+0.2218): beats (boot z +9.12) | 0.2145 vs 0.0000 (+0.2145): beats (boot z +8.14) |

## Backtest (costs included)

- n_trades: 597
- total_return: 0.0481
- sharpe_net: 7.1312
- sharpe_gross: 7.1312
- sortino: 10.2646
- max_drawdown: 0.0245
- hit_rate: 0.5611
- hit_rate_gross: 0.5611
- profit_factor: 1.1581
- avg_hold_bars: 9.0285
- exposure: 0.3629
- turnover: 1238.6232
- fees_paid: 0.0000
- traded_notional: 12386338.8775
- breakeven_cost_bps: 0.7768
- gross_edge_per_trade_bps: 0.7990
- costs_paid: 0.0000
- gross_pnl: 481.0875
- net_pnl: 481.0875

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 157.9236, indicator 8505.6934 (clip 20).
Clipped steps over the run: main 36.0000, indicator 45.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.6911 / 38.3557 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3871.0000 / 4122.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 13.5470 / 39.8830 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3865.0000 / 4174.0000 / 4283.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.2517 / 14.5004 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3881.0000 / 4114.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.8968 / 15.2597 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4680.0000 / 4993.0000 / 5108.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.6513 / 10.7018 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3880.0000 / 4130.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 112.9204 / 457.9069 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3898.0000 / 4108.0000 / 4254.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 19.9015 / 202.0295 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3997.0000 / 4275.0000 / 4417.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 82.0152 / 128.6469 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3888.0000 / 4166.0000 / 4259.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 157.9236 / 8505.6934 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 3941.0000 / 4143.0000 / 4244.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 43.4408 / 305.9749 | 6.0000 / 8.0000 | 14.0% / 18.6% | 0.0000 | 3910.0000 / 4155.0000 / 4256.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 138.3021 / 362.7648 | 8.0000 / 8.0000 | 18.6% / 18.6% | 0.0000 | 3894.0000 / 4164.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 47.2896 / 379.9605 | 16.0000 / 12.0000 | 37.2% / 27.9% | 0.0000 | 3935.0000 / 4105.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.990 (corr skip/tower=-0.917), h1=0.132 (corr skip/tower=-0.308), h2=0.645 (corr skip/tower=-0.679).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-20T15:53:00 .. 2026-04-30T23:23:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6343, long_above 0.5014, short_below 0.4970, median 0.4985. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.81% | +7.13 | +2.45% | 597 |
| buy and hold | +0.99% | +1.18 | +5.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.99% .. +4.87%) | -0.47% | -0.78 | | |

The random null enters at the strategy's rate (0.0631 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 94% of its seeds on net return, 89% on net Sharpe and 94% on gross return.
