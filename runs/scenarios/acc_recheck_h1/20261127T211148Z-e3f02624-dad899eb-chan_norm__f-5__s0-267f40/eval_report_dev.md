# Evaluation report - dev split - run `20261127T211148Z-e3f02624-dad899eb-chan_norm__f-5__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12037 | 12397 | 12743 |
| n_eff of the scored moves (n scored // bars ahead) | 1203 | 826 | 637 |
| true up-rate | 0.4614 | 0.4599 | 0.4567 |
| calls up (predicted up-rate) | 0.6247 | 0.7111 | 0.6643 |
| accuracy | 0.4911 | 0.4887 | 0.4988 |
| balanced accuracy | 0.5007 | 0.5056 | 0.5131 |
| precision (up) | 0.4620 | 0.4639 | 0.4665 |
| recall / sensitivity (up) | 0.6255 | 0.7171 | 0.6785 |
| specificity (down) | 0.3759 | 0.2941 | 0.3477 |
| F1 (up) | 0.5314 | 0.5633 | 0.5529 |
| MCC | 0.0014 | 0.0123 | 0.0276 |
| AUC | 0.5062 | 0.5101 | 0.5269 |
| Brier | 0.2500 | 0.2502 | 0.2500 |
| ECE (positive class) | 0.0387 | 0.0433 | 0.0442 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0386 | 0.0401 | 0.0433 |
| TP / FP / TN / FN | 3474 / 4046 / 2437 / 2080 | 4089 / 4726 / 1969 / 1613 | 3949 / 4516 / 2407 / 1871 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6772 | 0.8638 | 0.7304 |
| Gaussian readout of the raw heads: MCC | 0.0018 | 0.0271 | 0.0313 |
| Gaussian readout of the raw heads: AUC | 0.5034 | 0.5174 | 0.5301 |
| Gaussian readout of the raw heads: Brier | 0.2583 | 0.2666 | 0.2685 |
| Gaussian readout of the raw heads: ECE | 0.0755 | 0.1234 | 0.1272 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 176.99 | 215.16 | 247.49 |
| RMSE ($), raw heads | 179.17 | 220.70 | 255.45 |
| RMSE ($), zero prediction | 176.99 | 215.16 | 247.49 |
| MAE ($), served | 126.96 | 154.67 | 178.61 |
| MAE ($), raw heads | 129.84 | 161.28 | 186.96 |
| MAE ($), zero prediction | 126.96 | 154.67 | 178.61 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0248 | -0.0522 | -0.0654 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0148 | -0.0096 | -0.0297 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0461 | 0.0523 | 0.0665 |
| corr, Spearman, raw heads | 0.0083 | 0.0420 | 0.0495 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 11.69 | 34.53 | 34.15 |
| mean realised ($) | -7.53 | -11.29 | -15.06 |
| share predicted up, raw heads | 0.6818 | 0.8614 | 0.7288 |
| share realised up | 0.4647 | 0.4664 | 0.4646 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 92.62 | 113.32 | 130.71 |
| CRPSS vs constant variance | 0.0151 | 0.0143 | 0.0152 |
| NLL | 6.5540 | 6.7550 | 6.9357 |
| PIT KS | 0.0461 | 0.0542 | 0.0488 |
| var / err^2 Spearman | 0.2444 | 0.2397 | 0.2265 |
| coverage of the 90% interval | 0.9086 | 0.9088 | 0.9057 |
| width of the 90% interval ($) | 567.09 | 698.88 | 798.26 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0021 | [-0.0266, 0.0238] | NOISE |
| h1 | -0.0033 | [-0.0318, 0.0297] | NOISE |
| h2 | 0.0086 | [-0.0174, 0.0324] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7742 | n/a (beta = 0: served delta is 0) | 0.5932 |
| abs(d h1) <= abs(d h2) | 0.6332 | n/a (beta = 0: served delta is 0) | 0.5813 |
| full chain h0 <= h1 <= h2 | 0.4423 | n/a (beta = 0: served delta is 0) | 0.3141 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6712 | 0.7136 | 0.7067 | 0.3852 |
| expected if the two signs were independent | 0.5476 | 0.6529 | 0.5754 | 0.2648 |

- P(up) unanimity (all three horizons call the same side): 0.4493

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0014 vs 0.0446 (-0.0432): does not beat, noise (boot z -1.68) | 0.0123 vs 0.0304 (-0.0181): does not beat, noise (boot z -0.78) | 0.0276 vs 0.0389 (-0.0113): does not beat, noise (boot z -0.43) |
| logreg_lags | direction/auc | 0.5062 vs 0.5280 (-0.0218): does not beat, noise (boot z -1.22) | 0.5101 vs 0.5316 (-0.0214): does not beat, noise (boot z -1.39) | 0.5269 vs 0.5353 (-0.0084): does not beat, noise (boot z -0.48) |
| logreg_lags | direction/brier | 0.2500 vs 0.2513 (+0.0013): beats, noise (DM z +1.07) | 0.2502 vs 0.2511 (+0.0008): beats, noise (DM z +0.63) | 0.2500 vs 0.2514 (+0.0014): beats, noise (DM z +0.90) |
| logreg_lags | direction/ece_pos | 0.0387 vs 0.0572 (+0.0186): beats (boot z +3.37) | 0.0433 vs 0.0621 (+0.0188): beats (boot z +3.31) | 0.0442 vs 0.0659 (+0.0218): beats (boot z +4.59) |
| logreg_lags | direction/acc | 0.4911 vs 0.5172 (-0.0261): does not beat, noise (DM z -1.95) | 0.4887 vs 0.5084 (-0.0198): does not beat, noise (DM z -1.68) | 0.4988 vs 0.5084 (-0.0097): does not beat, noise (DM z -0.76) |
| logreg_lags | direction/bal_acc | 0.5007 vs 0.5222 (-0.0215): does not beat, noise (boot z -1.70) | 0.5056 vs 0.5150 (-0.0094): does not beat, noise (boot z -0.85) | 0.5131 vs 0.5190 (-0.0059): does not beat, noise (boot z -0.47) |
| class_prior | direction/mcc | 0.0014 vs 0.0000 (+0.0014): beats, noise (boot z +0.08) | 0.0123 vs 0.0000 (+0.0123): beats, noise (boot z +0.71) | 0.0276 vs 0.0000 (+0.0276): beats, noise (boot z +1.61) |
| class_prior | direction/auc | 0.5062 vs 0.5000 (+0.0062): beats, noise (boot z +0.51) | 0.5101 vs 0.5000 (+0.0101): beats, noise (boot z +0.87) | 0.5269 vs 0.5000 (+0.0269): beats (boot z +2.35) |
| class_prior | direction/brier | 0.2500 vs 0.2501 (+0.0001): beats (DM z +3.31) | 0.2502 vs 0.2501 (-0.0002): does not beat, noise (DM z -1.18) | 0.2500 vs 0.2503 (+0.0003): beats (DM z +3.23) |
| class_prior | direction/ece_pos | 0.0387 vs 0.0397 (+0.0010): beats (boot z +2.31) | 0.0433 vs 0.0407 (-0.0026): does not beat, significantly worse (boot z -5.70) | 0.0442 vs 0.0461 (+0.0020): beats, noise (boot z +1.62) |
| class_prior | direction/acc | 0.4911 vs 0.4614 (+0.0297): beats (DM z +2.37) | 0.4887 vs 0.4599 (+0.0287): beats (DM z +2.62) | 0.4988 vs 0.4567 (+0.0421): beats (DM z +3.22) |
| class_prior | direction/bal_acc | 0.5007 vs 0.5000 (+0.0007): beats, noise (boot z +0.08) | 0.5056 vs 0.5000 (+0.0056): beats, noise (boot z +0.71) | 0.5131 vs 0.5000 (+0.0131): beats, noise (boot z +1.61) |
| zero_delta | delta/rmse | 176.99 vs 176.99 (+0.00, +0.00%): does not beat | 215.16 vs 215.16 (+0.00, +0.00%): does not beat | 247.49 vs 247.49 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 126.96 vs 126.96 (+0.00, +0.00%): does not beat | 154.67 vs 154.67 (+0.00, +0.00%): does not beat | 178.61 vs 178.61 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 176.99 vs 177.03 (+0.04, +0.02%): beats, noise (DM z +1.94) | 215.16 vs 215.24 (+0.08, +0.04%): beats, noise (DM z +1.95) | 247.49 vs 247.61 (+0.12, +0.05%): beats, noise (DM z +1.96) |
| mean_delta | delta/mae | 126.96 vs 127.03 (+0.07, +0.05%): beats (DM z +3.76) | 154.67 vs 154.77 (+0.10, +0.06%): beats (DM z +2.98) | 178.61 vs 178.75 (+0.14, +0.08%): beats (DM z +2.74) |
| const_var | variance/crps | 92.62 vs 94.03 (+1.42, +1.51%): beats (DM z +5.06) | 113.32 vs 114.96 (+1.64, +1.43%): beats (DM z +4.84) | 130.71 vs 132.73 (+2.02, +1.52%): beats (DM z +4.15) |
| const_var | variance/nll | 6.5540 vs 6.6982 (+0.1442): beats (DM z +5.64) | 6.7550 vs 6.8900 (+0.1351): beats (DM z +5.13) | 6.9357 vs 7.0321 (+0.0964): beats (DM z +3.04) |
| const_var | variance/pit_ks | 0.0461 vs 0.0413 (-0.0048): does not beat, noise (boot z -0.60) | 0.0542 vs 0.0453 (-0.0088): does not beat, noise (boot z -0.90) | 0.0488 vs 0.0478 (-0.0010): does not beat, noise (boot z -0.11) |
| const_var | variance/corr_var_err2_spearman | 0.2444 vs 0.0000 (+0.2444): beats (boot z +11.14) | 0.2397 vs 0.0000 (+0.2397): beats (boot z +9.38) | 0.2265 vs 0.0000 (+0.2265): beats (boot z +8.59) |

## Backtest (costs included)

- n_trades: 983
- total_return: 0.0036
- sharpe_net: 0.5047
- sharpe_gross: 0.5047
- sortino: 0.7211
- max_drawdown: 0.1339
- hit_rate: 0.4883
- hit_rate_gross: 0.4883
- profit_factor: 1.0040
- avg_hold_bars: 8.0000
- exposure: 0.5296
- turnover: 1930.1426
- fees_paid: 0.0000
- traded_notional: 19301026.9976
- breakeven_cost_bps: 0.0374
- gross_edge_per_trade_bps: 0.0711
- costs_paid: 0.0000
- gross_pnl: 36.0549
- net_pnl: 36.0549

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 33.4727, indicator 65.8986 (clip 20).
Clipped steps over the run: main 5.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 33.4727 / 21.6898 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3455.0000 / 3751.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.8673 / 3.3537 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3442.0000 / 3729.0000 / 3868.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.8456 / 8.4453 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3432.0000 / 3742.0000 / 3893.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.0201 / 24.3739 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4118.0000 / 4456.0000 / 4710.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 19.5941 / 5.6868 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3464.0000 / 3746.0000 / 3919.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 19.4157 / 17.1166 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3493.0000 / 3745.0000 / 3960.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 21.8638 / 65.8986 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3548.0000 / 3804.0000 / 3977.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 18.1916 / 37.4264 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3419.0000 / 3711.0000 / 3886.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 23.3203 / 62.4165 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3451.0000 / 3707.0000 / 3867.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.742 (corr skip/tower=-0.931), h1=0.423 (corr skip/tower=-0.346), h2=0.355 (corr skip/tower=-0.772).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-31T21:57:00 .. 2026-06-11T05:27:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4513, long_above 0.5047, short_below 0.4956, median 0.5003. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.36% | +0.50 | +13.39% | 983 |
| buy and hold | -15.27% | -8.60 | +20.26% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -13.56% .. +13.17%) | -0.04% | -0.03 | | |

The random null enters at the strategy's rate (0.1407 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 53% of its seeds on net return, 53% on net Sharpe and 53% on gross return.
