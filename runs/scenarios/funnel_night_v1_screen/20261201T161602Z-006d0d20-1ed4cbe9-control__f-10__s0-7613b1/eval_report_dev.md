# Evaluation report - dev split - run `20261201T161602Z-006d0d20-1ed4cbe9-control__f-10__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.0955 | 0.1817 | 0.1314 |
| accuracy | 0.4951 | 0.5154 | 0.4974 |
| balanced accuracy | 0.4999 | 0.5220 | 0.5057 |
| precision (up) | 0.5054 | 0.5708 | 0.5332 |
| recall / sensitivity (up) | 0.0954 | 0.2032 | 0.1370 |
| specificity (down) | 0.9044 | 0.8407 | 0.8745 |
| F1 (up) | 0.1605 | 0.2997 | 0.2180 |
| MCC | -0.0004 | 0.0570 | 0.0170 |
| AUC | 0.4714 | 0.4948 | 0.4917 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0062 | 0.0153 | 0.0115 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 420 / 411 / 3888 / 3983 | 1004 / 755 / 3985 / 3936 | 730 / 639 / 4451 / 4597 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.1390 | 0.1401 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0460 | 0.0442 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.4915 | 0.4858 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2501 | 0.2503 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0130 | 0.0168 |
| Gaussian readout of the raw heads: calls up | 0.1107 | 0.1390 | 0.1401 |
| Gaussian readout of the raw heads: MCC | 0.0211 | 0.0460 | 0.0442 |
| Gaussian readout of the raw heads: AUC | 0.4890 | 0.4915 | 0.4858 |
| Gaussian readout of the raw heads: Brier | 0.2616 | 0.2707 | 0.2792 |
| Gaussian readout of the raw heads: ECE | 0.0810 | 0.1072 | 0.1306 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.63 | 172.59 | 197.47 |
| RMSE ($), raw heads | 148.03 | 183.01 | 212.34 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.83 | 113.87 | 131.44 |
| MAE ($), raw heads | 98.56 | 124.80 | 147.75 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0008 | -0.0012 |
| skill vs zero, raw heads | -0.0772 | -0.1253 | -0.1577 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0005 | -0.0006 |
| EV, raw heads | -0.0432 | -0.0699 | -0.0784 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0495 | -0.0419 | -0.0216 |
| corr, Spearman, raw heads | -0.0354 | -0.0309 | -0.0346 |
| mean predicted ($), served | 0.00 | -0.97 | -2.22 |
| mean predicted ($), raw heads | -24.16 | -37.42 | -51.32 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.0875 | 0.1139 | 0.1178 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0260 | 0.0432 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 71.72 | 85.75 | 98.63 |
| CRPSS vs constant variance | 0.1161 | 0.1303 | 0.1311 |
| NLL | 6.2937 | 6.4445 | 6.5941 |
| PIT KS | 0.1087 | 0.0866 | 0.0873 |
| var / err^2 Spearman | 0.3716 | 0.4040 | 0.4161 |
| coverage of the 90% interval | 0.8811 | 0.8851 | 0.8934 |
| width of the 90% interval ($) | 390.54 | 483.37 | 560.75 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0507 | [-0.0924, -0.0126] | INVERTED |
| h1 | -0.0503 | [-0.0911, -0.0134] | INVERTED |
| h2 | -0.0253 | [-0.0683, 0.0125] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.026 / h2 0.043) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8442 | n/a (beta = 0: served delta is 0) | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.9250 | 0.9714 | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.7863 | n/a (beta = 0: served delta is 0) | 0.3260 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.9060 | 0.8631 | 0.9067 | 0.7643 |
| expected if the two signs were independent | 0.8519 | 0.7453 | 0.7963 | 0.6566 |

- P(up) unanimity (all three horizons call the same side): 0.7875

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0004 vs 0.0327 (-0.0331): does not beat, noise (boot z -1.27) | 0.0570 vs 0.0296 (+0.0274): beats, noise (boot z +1.09) | 0.0170 vs 0.0107 (+0.0064): beats, noise (boot z +0.24) |
| logreg_lags | direction/auc | 0.4714 vs 0.5254 (-0.0540): does not beat, significantly worse (boot z -2.78) | 0.4948 vs 0.5321 (-0.0374): does not beat, significantly worse (boot z -2.03) | 0.4917 vs 0.5523 (-0.0606): does not beat, significantly worse (boot z -2.74) |
| logreg_lags | direction/brier | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.11) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.27) |
| logreg_lags | direction/ece_pos | 0.0062 vs 0.0225 (+0.0163): beats, noise (boot z +1.94) | 0.0153 vs 0.0291 (+0.0138): beats, noise (boot z +0.91) | 0.0115 vs 0.0299 (+0.0184): beats, noise (boot z +1.71) |
| logreg_lags | direction/acc | 0.4951 vs 0.5040 (-0.0090): does not beat, noise (DM z -1.29) | 0.5154 vs 0.4961 (+0.0193): beats (DM z +2.00) | 0.4974 vs 0.4912 (+0.0061): beats, noise (DM z +0.74) |
| logreg_lags | direction/bal_acc | 0.4999 vs 0.5090 (-0.0091): does not beat, noise (boot z -1.22) | 0.5220 vs 0.5056 (+0.0163): beats (boot z +2.00) | 0.5057 vs 0.5019 (+0.0039): beats, noise (boot z +0.55) |
| class_prior | direction/mcc | -0.0004 vs 0.0000 (-0.0004): does not beat, noise (boot z -0.02) | 0.0570 vs 0.0000 (+0.0570): beats (boot z +2.88) | 0.0170 vs 0.0000 (+0.0170): beats, noise (boot z +0.90) |
| class_prior | direction/auc | 0.4714 vs 0.5000 (-0.0286): does not beat, noise (boot z -1.91) | 0.4948 vs 0.5000 (-0.0052): does not beat, noise (boot z -0.36) | 0.4917 vs 0.5000 (-0.0083): does not beat, noise (boot z -0.54) |
| class_prior | direction/brier | 0.2500 vs 0.2504 (+0.0004): beats, noise (DM z +1.00) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.14) |
| class_prior | direction/ece_pos | 0.0062 vs 0.0220 (+0.0159): beats, noise (boot z +1.76) | 0.0153 vs 0.0274 (+0.0121): beats, noise (boot z +0.79) | 0.0115 vs 0.0272 (+0.0157): beats, noise (boot z +1.57) |
| class_prior | direction/acc | 0.4951 vs 0.4940 (+0.0010): beats, noise (DM z +0.16) | 0.5154 vs 0.4897 (+0.0257): beats (DM z +2.64) | 0.4974 vs 0.4886 (+0.0087): beats, noise (DM z +1.06) |
| class_prior | direction/bal_acc | 0.4999 vs 0.5000 (-0.0001): does not beat, noise (boot z -0.02) | 0.5220 vs 0.5000 (+0.0220): beats (boot z +2.87) | 0.5057 vs 0.5000 (+0.0057): beats, noise (boot z +0.90) |
| zero_delta | delta/rmse | 142.63 vs 142.63 (+0.00, +0.00%): does not beat | 172.59 vs 172.52 (-0.07, -0.04%): does not beat, noise (DM z -1.66) | 197.47 vs 197.34 (-0.12, -0.06%): does not beat, noise (DM z -1.22) |
| zero_delta | delta/mae | 92.83 vs 92.83 (+0.00, +0.00%): does not beat | 113.87 vs 113.81 (-0.06, -0.05%): does not beat, significantly worse (DM z -1.98) | 131.44 vs 131.31 (-0.13, -0.10%): does not beat, noise (DM z -1.66) |
| mean_delta | delta/rmse | 142.63 vs 142.87 (+0.25, +0.17%): beats, noise (DM z +1.65) | 172.59 vs 172.98 (+0.39, +0.22%): beats, noise (DM z +1.61) | 197.47 vs 198.05 (+0.58, +0.29%): beats, noise (DM z +1.69) |
| mean_delta | delta/mae | 92.83 vs 93.12 (+0.30, +0.32%): beats (DM z +2.30) | 113.87 vs 114.38 (+0.50, +0.44%): beats (DM z +2.45) | 131.44 vs 132.08 (+0.64, +0.49%): beats (DM z +2.21) |
| const_var | variance/crps | 71.72 vs 81.14 (+9.42, +11.61%): beats (DM z +27.49) | 85.75 vs 98.59 (+12.84, +13.03%): beats (DM z +21.95) | 98.63 vs 113.51 (+14.88, +13.11%): beats (DM z +18.90) |
| const_var | variance/nll | 6.2937 vs 6.5293 (+0.2356): beats (DM z +18.39) | 6.4445 vs 6.7201 (+0.2756): beats (DM z +13.98) | 6.5941 vs 6.8607 (+0.2666): beats (DM z +10.45) |
| const_var | variance/pit_ks | 0.1087 vs 0.1771 (+0.0684): beats (boot z +8.56) | 0.0866 vs 0.1768 (+0.0902): beats (boot z +10.87) | 0.0873 vs 0.1837 (+0.0964): beats (boot z +13.72) |
| const_var | variance/corr_var_err2_spearman | 0.3716 vs 0.0000 (+0.3716): beats (boot z +14.68) | 0.4040 vs 0.0000 (+0.4040): beats (boot z +15.70) | 0.4161 vs 0.0000 (+0.4161): beats (boot z +15.31) |

## Backtest (costs included)

- n_trades: 0
- total_return: 0.0000
- sharpe_net: 0.0000
- sharpe_gross: 0.0000
- sortino: 0.0000
- max_drawdown: 0.0000
- hit_rate: n/a
- hit_rate_gross: n/a
- profit_factor: n/a
- avg_hold_bars: 0.0000
- exposure: 0.0000
- turnover: 0.0000
- fees_paid: 0.0000
- traded_notional: 0.0000
- breakeven_cost_bps: n/a
- gross_edge_per_trade_bps: n/a
- costs_paid: 0.0000
- gross_pnl: 0.0000
- net_pnl: 0.0000

## Training health

13 epoch(s). Pre-clip gradient norm maximum over the run: main 266.6846, indicator 1113.2997 (clip 20).
Clipped steps over the run: main 87.0000, indicator 80.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 39.0467 / 45.9762 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 6.9033 / 16.1009 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 19.3708 / 22.5746 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.8738 / 21.3798 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 27.6438 / 177.2425 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 23.7515 / 113.8203 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 43.7854 / 53.3969 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 266.6846 / 1113.2997 | 6.0000 / 6.0000 | 14.0% / 14.0% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 36.8111 / 129.1730 | 5.0000 / 7.0000 | 11.6% / 16.3% | 0.0000 | 3888.0000 / 4053.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 43.7005 / 147.8649 | 7.0000 / 8.0000 | 16.3% / 18.6% | 0.0000 | 3857.0000 / 4040.0000 / 4196.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 36.4933 / 540.2616 | 20.0000 / 9.0000 | 46.5% / 20.9% | 0.0000 | 3963.0000 / 4135.0000 / 4258.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 102.2303 / 225.1077 | 24.0000 / 18.0000 | 55.8% / 41.9% | 0.0000 | 3888.0000 / 4134.0000 / 4212.0000 | 0.0000 / 0.0000 / 0.0000 |
| 12 | 75.5375 / 267.3420 | 19.0000 / 16.0000 | 44.2% / 37.2% | 0.0000 | 3936.0000 / 4110.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.103 (corr skip/tower=-0.870), h1=0.151 (corr skip/tower=-0.315), h2=0.411 (corr skip/tower=-0.506).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3545, long_above 0.5000, short_below 0.5000, median 0.5000. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.00% | +0.00 | +0.00% | 0 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |

No random null: the strategy made no trade (or the scenario set random_seeds to 0).
