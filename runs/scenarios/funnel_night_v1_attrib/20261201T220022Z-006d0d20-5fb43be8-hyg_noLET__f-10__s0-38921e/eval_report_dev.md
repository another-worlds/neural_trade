# Evaluation report - dev split - run `20261201T220022Z-006d0d20-5fb43be8-hyg_noLET__f-10__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.1286 | 0.0752 | 0.0568 |
| accuracy | 0.5091 | 0.4988 | 0.4994 |
| balanced accuracy | 0.5135 | 0.5075 | 0.5095 |
| precision (up) | 0.5585 | 0.5604 | 0.5946 |
| recall / sensitivity (up) | 0.1419 | 0.0826 | 0.0661 |
| specificity (down) | 0.8851 | 0.9325 | 0.9528 |
| F1 (up) | 0.2264 | 0.1440 | 0.1189 |
| MCC | 0.0404 | 0.0286 | 0.0409 |
| AUC | 0.5365 | 0.5229 | 0.5495 |
| Brier | 0.2498 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0101 | 0.0103 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 625 / 494 / 3805 / 3778 | 408 / 320 / 4420 / 4532 | 352 / 240 / 4850 / 4975 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4178 | 0.4649 | 0.5023 |
| Gaussian readout of the raw heads: MCC | 0.0192 | 0.0135 | 0.0017 |
| Gaussian readout of the raw heads: AUC | 0.5121 | 0.5056 | 0.5074 |
| Gaussian readout of the raw heads: Brier | 0.2519 | 0.2540 | 0.2577 |
| Gaussian readout of the raw heads: ECE | 0.0357 | 0.0472 | 0.0754 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.63 | 172.52 | 197.34 |
| RMSE ($), raw heads | 144.27 | 175.06 | 201.73 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.83 | 113.81 | 131.31 |
| MAE ($), raw heads | 94.00 | 115.51 | 135.31 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0231 | -0.0296 | -0.0450 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0224 | -0.0294 | -0.0454 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0051 | 0.0056 | 0.0205 |
| corr, Spearman, raw heads | 0.0192 | 0.0200 | 0.0322 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -2.19 | -0.88 | 2.54 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.4336 | 0.4746 | 0.5188 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 68.92 | 83.96 | 97.53 |
| CRPSS vs constant variance | 0.1506 | 0.1484 | 0.1408 |
| NLL | 6.1767 | 6.3809 | 6.5520 |
| PIT KS | 0.0787 | 0.0735 | 0.0861 |
| var / err^2 Spearman | 0.4704 | 0.4750 | 0.4925 |
| coverage of the 90% interval | 0.8811 | 0.8852 | 0.8931 |
| width of the 90% interval ($) | 390.54 | 482.45 | 559.74 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0367 | [0.0055, 0.0673] | WORKS |
| h1 | 0.0187 | [-0.0209, 0.0533] | NOISE |
| h2 | 0.0431 | [-0.0047, 0.0877] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7375 | n/a (beta = 0: served delta is 0) | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.7848 | n/a (beta = 0: served delta is 0) | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.5629 | n/a (beta = 0: served delta is 0) | 0.3260 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5924 | 0.5534 | 0.5221 | 0.3911 |
| expected if the two signs were independent | 0.5532 | 0.5224 | 0.4830 | 0.3565 |

- P(up) unanimity (all three horizons call the same side): 0.9101

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0404 vs 0.0327 (+0.0077): beats, noise (boot z +0.59) | 0.0286 vs 0.0296 (-0.0010): does not beat, noise (boot z -0.05) | 0.0409 vs 0.0107 (+0.0302): beats, noise (boot z +1.19) |
| logreg_lags | direction/auc | 0.5365 vs 0.5254 (+0.0110): beats, noise (boot z +1.39) | 0.5229 vs 0.5321 (-0.0093): does not beat, noise (boot z -0.86) | 0.5495 vs 0.5523 (-0.0028): does not beat, noise (boot z -0.21) |
| logreg_lags | direction/brier | 0.2498 vs 0.2501 (+0.0003): beats, noise (DM z +0.65) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0101 vs 0.0225 (+0.0124): beats, noise (boot z +1.36) | 0.0103 vs 0.0291 (+0.0188): beats, noise (boot z +1.78) | 0.0114 vs 0.0299 (+0.0185): beats, noise (boot z +1.49) |
| logreg_lags | direction/acc | 0.5091 vs 0.5040 (+0.0051): beats, noise (DM z +1.22) | 0.4988 vs 0.4961 (+0.0027): beats, noise (DM z +0.59) | 0.4994 vs 0.4912 (+0.0082): beats, noise (DM z +1.46) |
| logreg_lags | direction/bal_acc | 0.5135 vs 0.5090 (+0.0045): beats, noise (boot z +1.06) | 0.5075 vs 0.5056 (+0.0019): beats, noise (boot z +0.39) | 0.5095 vs 0.5019 (+0.0076): beats, noise (boot z +1.34) |
| class_prior | direction/mcc | 0.0404 vs 0.0000 (+0.0404): beats (boot z +2.04) | 0.0286 vs 0.0000 (+0.0286): beats, noise (boot z +1.47) | 0.0409 vs 0.0000 (+0.0409): beats, noise (boot z +1.54) |
| class_prior | direction/auc | 0.5365 vs 0.5000 (+0.0365): beats (boot z +3.13) | 0.5229 vs 0.5000 (+0.0229): beats, noise (boot z +1.55) | 0.5495 vs 0.5000 (+0.0495): beats (boot z +2.87) |
| class_prior | direction/brier | 0.2498 vs 0.2504 (+0.0006): beats, noise (DM z +1.85) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0101 vs 0.0220 (+0.0119): beats, noise (boot z +1.23) | 0.0103 vs 0.0274 (+0.0170): beats, noise (boot z +1.59) | 0.0114 vs 0.0272 (+0.0158): beats, noise (boot z +1.34) |
| class_prior | direction/acc | 0.5091 vs 0.4940 (+0.0151): beats (DM z +2.20) | 0.4988 vs 0.4897 (+0.0091): beats, noise (DM z +1.70) | 0.4994 vs 0.4886 (+0.0108): beats, noise (DM z +1.75) |
| class_prior | direction/bal_acc | 0.5135 vs 0.5000 (+0.0135): beats (boot z +2.06) | 0.5075 vs 0.5000 (+0.0075): beats, noise (boot z +1.49) | 0.5095 vs 0.5000 (+0.0095): beats, noise (boot z +1.54) |
| zero_delta | delta/rmse | 142.63 vs 142.63 (+0.00, +0.00%): does not beat | 172.52 vs 172.52 (+0.00, +0.00%): does not beat | 197.34 vs 197.34 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 92.83 vs 92.83 (+0.00, +0.00%): does not beat | 113.81 vs 113.81 (+0.00, +0.00%): does not beat | 131.31 vs 131.31 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 142.63 vs 142.87 (+0.25, +0.17%): beats, noise (DM z +1.65) | 172.52 vs 172.98 (+0.46, +0.26%): beats, noise (DM z +1.71) | 197.34 vs 198.05 (+0.71, +0.36%): beats, noise (DM z +1.77) |
| mean_delta | delta/mae | 92.83 vs 93.12 (+0.30, +0.32%): beats (DM z +2.30) | 113.81 vs 114.38 (+0.57, +0.50%): beats (DM z +2.48) | 131.31 vs 132.08 (+0.77, +0.59%): beats (DM z +2.25) |
| const_var | variance/crps | 68.92 vs 81.14 (+12.22, +15.06%): beats (DM z +26.27) | 83.96 vs 98.59 (+14.63, +14.84%): beats (DM z +20.93) | 97.53 vs 113.51 (+15.98, +14.08%): beats (DM z +19.14) |
| const_var | variance/nll | 6.1767 vs 6.5293 (+0.3526): beats (DM z +18.16) | 6.3809 vs 6.7201 (+0.3392): beats (DM z +13.46) | 6.5520 vs 6.8607 (+0.3087): beats (DM z +13.61) |
| const_var | variance/pit_ks | 0.0787 vs 0.1771 (+0.0984): beats (boot z +11.06) | 0.0735 vs 0.1768 (+0.1033): beats (boot z +9.69) | 0.0861 vs 0.1837 (+0.0976): beats (boot z +9.84) |
| const_var | variance/corr_var_err2_spearman | 0.4704 vs 0.0000 (+0.4704): beats (boot z +20.57) | 0.4750 vs 0.0000 (+0.4750): beats (boot z +19.90) | 0.4925 vs 0.0000 (+0.4925): beats (boot z +19.43) |

## Backtest (costs included)

- n_trades: 874
- total_return: 0.0389
- sharpe_net: 5.1610
- sharpe_gross: 5.1610
- sortino: 7.2181
- max_drawdown: 0.0280
- hit_rate: 0.5824
- hit_rate_gross: 0.5824
- profit_factor: 1.0866
- avg_hold_bars: 6.2117
- exposure: 0.3656
- turnover: 1798.6286
- fees_paid: 0.0000
- traded_notional: 17986543.9797
- breakeven_cost_bps: 0.4329
- gross_edge_per_trade_bps: 0.4486
- costs_paid: 0.0000
- gross_pnl: 389.2759
- net_pnl: 389.2759

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 50.1629, indicator 316.5426 (clip 20).
Clipped steps over the run: main 22.0000, indicator 20.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.7867 / 5.8910 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.0271 / 1.6715 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.5870 / 13.5325 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.7147 / 11.4853 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 27.3696 / 46.6224 | 3.0000 / 1.0000 | 7.0% / 2.3% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 49.7088 / 316.5426 | 3.0000 / 2.0000 | 7.0% / 4.7% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.3710 / 53.2553 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 50.1629 / 97.2251 | 11.0000 / 6.0000 | 25.6% / 14.0% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 20.8992 / 80.5699 | 3.0000 / 6.0000 | 7.0% / 14.0% | 0.0000 | 3888.0000 / 4053.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.814 (corr skip/tower=0.075), h1=0.747 (corr skip/tower=-0.135), h2=0.688 (corr skip/tower=-0.127).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3179, long_above 0.4996, short_below 0.4920, median 0.4953. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.89% | +5.16 | +2.80% | 874 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.99% .. +5.00%) | -0.34% | -0.58 | | |

The random null enters at the strategy's rate (0.0928 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 85% of its seeds on net return, 81% on net Sharpe and 85% on gross return.
