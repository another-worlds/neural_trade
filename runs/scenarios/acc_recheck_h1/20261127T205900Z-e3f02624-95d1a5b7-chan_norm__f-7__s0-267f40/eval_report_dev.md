# Evaluation report - dev split - run `20261127T205900Z-e3f02624-95d1a5b7-chan_norm__f-7__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9904 | 10749 | 11190 |
| n_eff of the scored moves (n scored // bars ahead) | 990 | 716 | 559 |
| true up-rate | 0.4979 | 0.4939 | 0.5013 |
| calls up (predicted up-rate) | 0.6315 | 0.5159 | 0.5496 |
| accuracy | 0.4983 | 0.5255 | 0.5007 |
| balanced accuracy | 0.4988 | 0.5257 | 0.5006 |
| precision (up) | 0.4970 | 0.5188 | 0.5018 |
| recall / sensitivity (up) | 0.6303 | 0.5419 | 0.5502 |
| specificity (down) | 0.3674 | 0.5096 | 0.4510 |
| F1 (up) | 0.5557 | 0.5301 | 0.5249 |
| MCC | -0.0024 | 0.0515 | 0.0012 |
| AUC | 0.5024 | 0.5308 | 0.5055 |
| Brier | 0.2500 | 0.2496 | 0.2504 |
| ECE (positive class) | 0.0022 | 0.0093 | 0.0173 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0021 | 0.0061 | 0.0013 |
| TP / FP / TN / FN | 3108 / 3146 / 1827 / 1823 | 2877 / 2668 / 2772 / 2432 | 3086 / 3064 / 2517 / 2523 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.4358 | 0.8062 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | -0.0219 | -0.0148 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.4880 | 0.4785 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2505 | 0.2508 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0218 | 0.0206 |
| Gaussian readout of the raw heads: calls up | 0.6232 | 0.4358 | 0.8062 |
| Gaussian readout of the raw heads: MCC | 0.0013 | -0.0219 | -0.0148 |
| Gaussian readout of the raw heads: AUC | 0.4982 | 0.4880 | 0.4785 |
| Gaussian readout of the raw heads: Brier | 0.2540 | 0.2561 | 0.2636 |
| Gaussian readout of the raw heads: ECE | 0.0448 | 0.0643 | 0.0928 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.18 | 153.61 | 176.97 |
| RMSE ($), raw heads | 126.55 | 156.08 | 182.36 |
| RMSE ($), zero prediction | 125.18 | 153.33 | 176.76 |
| MAE ($), served | 84.51 | 104.00 | 119.77 |
| MAE ($), raw heads | 85.92 | 105.48 | 124.92 |
| MAE ($), zero prediction | 84.51 | 103.93 | 119.52 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0037 | -0.0024 |
| skill vs zero, raw heads | -0.0220 | -0.0362 | -0.0644 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0034 | -0.0034 |
| EV, raw heads | -0.0224 | -0.0345 | -0.0560 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0309 | -0.0379 | -0.0298 |
| corr, Spearman, raw heads | -0.0034 | -0.0186 | -0.0214 |
| mean predicted ($), served | 0.00 | -0.71 | 4.04 |
| mean predicted ($), raw heads | 5.04 | -3.39 | 23.46 |
| mean realised ($) | 3.05 | 4.55 | 6.11 |
| share predicted up, raw heads | 0.6441 | 0.4406 | 0.8142 |
| share realised up | 0.4955 | 0.4931 | 0.4966 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.2085 | 0.1724 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.33 | 77.04 | 88.96 |
| CRPSS vs constant variance | 0.1500 | 0.1572 | 0.1568 |
| NLL | 6.1436 | 6.3159 | 6.4693 |
| PIT KS | 0.0757 | 0.0521 | 0.0590 |
| var / err^2 Spearman | 0.3635 | 0.3713 | 0.3606 |
| coverage of the 90% interval | 0.8997 | 0.8984 | 0.8996 |
| width of the 90% interval ($) | 363.98 | 449.25 | 519.39 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0079 | [-0.0264, 0.0440] | NOISE |
| h1 | 0.0073 | [-0.0289, 0.0418] | NOISE |
| h2 | 0.0103 | [-0.0239, 0.0421] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.209 / h2 0.172) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5893 | n/a (beta = 0: served delta is 0) | 0.5952 |
| abs(d h1) <= abs(d h2) | 0.7403 | 0.6903 | 0.5662 |
| full chain h0 <= h1 <= h2 | 0.3782 | n/a (beta = 0: served delta is 0) | 0.3056 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5478 | 0.6076 | 0.5965 | 0.2475 |
| expected if the two signs were independent | 0.5262 | 0.5027 | 0.5076 | 0.1752 |

- P(up) unanimity (all three horizons call the same side): 0.5720

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0024 vs 0.0362 (-0.0386): does not beat, noise (boot z -1.53) | 0.0515 vs 0.0215 (+0.0300): beats, noise (boot z +1.59) | 0.0012 vs 0.0162 (-0.0150): does not beat, noise (boot z -0.64) |
| logreg_lags | direction/auc | 0.5024 vs 0.5296 (-0.0271): does not beat, noise (boot z -1.52) | 0.5308 vs 0.5212 (+0.0096): beats, noise (boot z +0.87) | 0.5055 vs 0.5193 (-0.0139): does not beat, noise (boot z -1.04) |
| logreg_lags | direction/brier | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -1.06) | 0.2496 vs 0.2497 (+0.0002): beats, noise (DM z +0.18) | 0.2504 vs 0.2500 (-0.0004): does not beat, noise (DM z -0.59) |
| logreg_lags | direction/ece_pos | 0.0022 vs 0.0078 (+0.0056): beats, noise (boot z +0.66) | 0.0093 vs 0.0064 (-0.0029): does not beat, noise (boot z -0.26) | 0.0173 vs 0.0132 (-0.0040): does not beat, noise (boot z -0.30) |
| logreg_lags | direction/acc | 0.4983 vs 0.5168 (-0.0185): does not beat, noise (DM z -1.16) | 0.5255 vs 0.5123 (+0.0132): beats, noise (DM z +1.05) | 0.5007 vs 0.5060 (-0.0053): does not beat, noise (DM z -0.33) |
| logreg_lags | direction/bal_acc | 0.4988 vs 0.5157 (-0.0169): does not beat, noise (boot z -1.47) | 0.5257 vs 0.5090 (+0.0167): beats, noise (boot z +1.91) | 0.5006 vs 0.5067 (-0.0061): does not beat, noise (boot z -0.57) |
| class_prior | direction/mcc | -0.0024 vs 0.0000 (-0.0024): does not beat, noise (boot z -0.12) | 0.0515 vs 0.0000 (+0.0515): beats (boot z +2.11) | 0.0012 vs 0.0000 (+0.0012): beats, noise (boot z +0.05) |
| class_prior | direction/auc | 0.5024 vs 0.5000 (+0.0024): beats, noise (boot z +0.18) | 0.5308 vs 0.5000 (+0.0308): beats, noise (boot z +1.89) | 0.5055 vs 0.5000 (+0.0055): beats, noise (boot z +0.36) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.09) | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.37) | 0.2504 vs 0.2501 (-0.0003): does not beat, noise (DM z -0.47) |
| class_prior | direction/ece_pos | 0.0022 vs 0.0046 (+0.0025): beats, noise (boot z +0.32) | 0.0093 vs 0.0019 (-0.0074): does not beat, noise (boot z -0.81) | 0.0173 vs 0.0076 (-0.0096): does not beat, noise (boot z -0.81) |
| class_prior | direction/acc | 0.4983 vs 0.5021 (-0.0038): does not beat, noise (DM z -0.20) | 0.5255 vs 0.5061 (+0.0194): beats, noise (DM z +0.99) | 0.5007 vs 0.4987 (+0.0020): beats, noise (DM z +0.09) |
| class_prior | direction/bal_acc | 0.4988 vs 0.5000 (-0.0012): does not beat, noise (boot z -0.12) | 0.5257 vs 0.5000 (+0.0257): beats (boot z +2.11) | 0.5006 vs 0.5000 (+0.0006): beats, noise (boot z +0.05) |
| zero_delta | delta/rmse | 125.18 vs 125.18 (+0.00, +0.00%): does not beat | 153.61 vs 153.33 (-0.28, -0.18%): does not beat, noise (DM z -1.68) | 176.97 vs 176.76 (-0.21, -0.12%): does not beat, noise (DM z -0.79) |
| zero_delta | delta/mae | 84.51 vs 84.51 (+0.00, +0.00%): does not beat | 104.00 vs 103.93 (-0.07, -0.07%): does not beat, noise (DM z -0.71) | 119.77 vs 119.52 (-0.25, -0.21%): does not beat, noise (DM z -1.31) |
| mean_delta | delta/rmse | 125.18 vs 125.48 (+0.30, +0.24%): beats (DM z +2.07) | 153.61 vs 153.88 (+0.27, +0.18%): beats, noise (DM z +1.07) | 176.97 vs 177.61 (+0.64, +0.36%): beats, noise (DM z +1.15) |
| mean_delta | delta/mae | 84.51 vs 84.69 (+0.17, +0.20%): beats, noise (DM z +1.42) | 104.00 vs 104.18 (+0.18, +0.17%): beats, noise (DM z +0.78) | 119.77 vs 120.03 (+0.27, +0.22%): beats, noise (DM z +0.55) |
| const_var | variance/crps | 63.33 vs 74.51 (+11.18, +15.00%): beats (DM z +26.69) | 77.04 vs 91.41 (+14.37, +15.72%): beats (DM z +19.55) | 88.96 vs 105.50 (+16.54, +15.68%): beats (DM z +17.03) |
| const_var | variance/nll | 6.1436 vs 6.4525 (+0.3088): beats (DM z +16.46) | 6.3159 vs 6.6528 (+0.3368): beats (DM z +9.59) | 6.4693 vs 6.7939 (+0.3247): beats (DM z +8.71) |
| const_var | variance/pit_ks | 0.0757 vs 0.1880 (+0.1122): beats (boot z +15.85) | 0.0521 vs 0.1936 (+0.1415): beats (boot z +15.48) | 0.0590 vs 0.1974 (+0.1384): beats (boot z +9.74) |
| const_var | variance/corr_var_err2_spearman | 0.3635 vs 0.0000 (+0.3635): beats (boot z +14.83) | 0.3713 vs 0.0000 (+0.3713): beats (boot z +13.32) | 0.3606 vs 0.0000 (+0.3606): beats (boot z +12.33) |

## Backtest (costs included)

- n_trades: 559
- total_return: -0.0451
- sharpe_net: -5.7632
- sharpe_gross: -5.7632
- sortino: -7.6629
- max_drawdown: 0.0812
- hit_rate: 0.5564
- hit_rate_gross: 0.5564
- profit_factor: 0.8909
- avg_hold_bars: 11.2290
- exposure: 0.4227
- turnover: 1121.4106
- fees_paid: 0.0000
- traded_notional: 11214212.4001
- breakeven_cost_bps: -0.8035
- gross_edge_per_trade_bps: -0.8056
- costs_paid: 0.0000
- gross_pnl: -450.5042
- net_pnl: -450.5042

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 80.7555, indicator 190.5137 (clip 20).
Clipped steps over the run: main 4.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 36.9237 / 15.7020 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3750.0000 / 3982.0000 / 4104.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.4961 / 2.3854 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3769.0000 / 3960.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.9519 / 3.5977 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3789.0000 / 3983.0000 / 4088.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.9554 / 10.5454 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4541.0000 / 4801.0000 / 4937.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.2534 / 13.0725 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3753.0000 / 3993.0000 / 4144.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 26.3616 / 36.5229 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3754.0000 / 3975.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 12.2512 / 40.6367 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3929.0000 / 4148.0000 / 4263.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 80.7555 / 190.5137 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3747.0000 / 3966.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 15.4118 / 72.4061 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3742.0000 / 4030.0000 / 4077.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.884 (corr skip/tower=-0.919), h1=0.284 (corr skip/tower=-0.239), h2=0.103 (corr skip/tower=-0.786).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-31T00:51:00 .. 2026-04-10T08:21:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.306, long_above 0.5459, short_below 0.4724, median 0.5050. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -4.51% | -5.76 | +8.12% | 559 |
| buy and hold | +6.89% | +5.91 | +5.00% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.66% .. +7.25%) | +0.27% | +0.34 | | |

The random null enters at the strategy's rate (0.0652 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 18% of its seeds on net return, 17% on net Sharpe and 18% on gross return.
