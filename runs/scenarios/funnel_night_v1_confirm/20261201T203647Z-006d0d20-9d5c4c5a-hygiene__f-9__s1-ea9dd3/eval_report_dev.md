# Evaluation report - dev split - run `20261201T203647Z-006d0d20-9d5c4c5a-hygiene__f-9__s1-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10777 | 11541 | 11943 |
| n_eff of the scored moves (n scored // bars ahead) | 1077 | 769 | 597 |
| true up-rate | 0.4981 | 0.5011 | 0.5020 |
| calls up (predicted up-rate) | 0.7784 | 0.8226 | 0.7898 |
| accuracy | 0.5133 | 0.5121 | 0.5138 |
| balanced accuracy | 0.5144 | 0.5114 | 0.5126 |
| precision (up) | 0.5073 | 0.5080 | 0.5100 |
| recall / sensitivity (up) | 0.7928 | 0.8340 | 0.8023 |
| specificity (down) | 0.2359 | 0.1888 | 0.2229 |
| F1 (up) | 0.6187 | 0.6314 | 0.6236 |
| MCC | 0.0346 | 0.0298 | 0.0310 |
| AUC | 0.5373 | 0.5375 | 0.5369 |
| Brier | 0.2494 | 0.2494 | 0.2493 |
| ECE (positive class) | 0.0100 | 0.0108 | 0.0099 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0019 | 0.0011 | 0.0020 |
| TP / FP / TN / FN | 4256 / 4133 / 1276 / 1112 | 4823 / 4671 / 1087 / 960 | 4810 / 4622 / 1326 / 1185 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.8149 | 0.7230 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0238 | 0.0399 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5174 | 0.5196 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2498 | 0.2497 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0036 | 0.0093 |
| Gaussian readout of the raw heads: calls up | 0.6499 | 0.8149 | 0.7230 |
| Gaussian readout of the raw heads: MCC | 0.0340 | 0.0238 | 0.0399 |
| Gaussian readout of the raw heads: AUC | 0.5206 | 0.5174 | 0.5196 |
| Gaussian readout of the raw heads: Brier | 0.2502 | 0.2527 | 0.2515 |
| Gaussian readout of the raw heads: ECE | 0.0157 | 0.0478 | 0.0299 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.45 | 177.05 | 203.55 |
| RMSE ($), raw heads | 145.87 | 179.60 | 206.23 |
| RMSE ($), zero prediction | 145.45 | 177.09 | 203.56 |
| MAE ($), served | 98.27 | 119.81 | 137.88 |
| MAE ($), raw heads | 98.44 | 121.24 | 139.62 |
| MAE ($), zero prediction | 98.27 | 119.90 | 137.99 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0004 | 0.0000 |
| skill vs zero, raw heads | -0.0058 | -0.0285 | -0.0264 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0007 | 0.0005 |
| EV, raw heads | -0.0048 | -0.0201 | -0.0217 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0168 | 0.0280 | 0.0236 |
| corr, Spearman, raw heads | 0.0261 | 0.0281 | 0.0281 |
| mean predicted ($), served | 0.00 | 1.54 | 2.21 |
| mean predicted ($), raw heads | 3.42 | 14.22 | 11.43 |
| mean realised ($) | -1.38 | -2.11 | -2.81 |
| share predicted up, raw heads | 0.6591 | 0.8183 | 0.7190 |
| share realised up | 0.5010 | 0.5003 | 0.5092 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.1080 | 0.1929 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 72.96 | 89.32 | 103.49 |
| CRPSS vs constant variance | 0.0357 | 0.0299 | 0.0252 |
| NLL | 6.3025 | 6.5037 | 6.6707 |
| PIT KS | 0.0716 | 0.0722 | 0.0772 |
| var / err^2 Spearman | 0.3623 | 0.3341 | 0.3178 |
| coverage of the 90% interval | 0.9098 | 0.9101 | 0.9065 |
| width of the 90% interval ($) | 459.40 | 565.67 | 653.60 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0403 | [0.0092, 0.0746] | WORKS |
| h1 | 0.0458 | [0.0009, 0.0878] | WORKS |
| h2 | 0.0493 | [0.0086, 0.0934] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.108 / h2 0.193) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8127 | n/a (beta = 0: served delta is 0) | 0.5938 |
| abs(d h1) <= abs(d h2) | 0.5338 | 0.8021 | 0.5682 |
| full chain h0 <= h1 <= h2 | 0.4019 | n/a (beta = 0: served delta is 0) | 0.3015 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7327 | 0.8469 | 0.7613 | 0.5967 |
| expected if the two signs were independent | 0.5957 | 0.7143 | 0.6329 | 0.4618 |

- P(up) unanimity (all three horizons call the same side): 0.9234

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0346 vs 0.0500 (-0.0154): does not beat, noise (boot z -1.52) | 0.0298 vs 0.0579 (-0.0281): does not beat, significantly worse (boot z -1.99) | 0.0310 vs 0.0419 (-0.0109): does not beat, noise (boot z -0.96) |
| logreg_lags | direction/auc | 0.5373 vs 0.5361 (+0.0012): beats, noise (boot z +0.28) | 0.5375 vs 0.5365 (+0.0011): beats, noise (boot z +0.24) | 0.5369 vs 0.5335 (+0.0034): beats, noise (boot z +0.52) |
| logreg_lags | direction/brier | 0.2494 vs 0.2491 (-0.0003): does not beat, noise (DM z -0.56) | 0.2494 vs 0.2492 (-0.0002): does not beat, noise (DM z -0.36) | 0.2493 vs 0.2493 (+0.0001): beats, noise (DM z +0.10) |
| logreg_lags | direction/ece_pos | 0.0100 vs 0.0101 (+0.0000): beats, noise (boot z +0.01) | 0.0108 vs 0.0122 (+0.0014): beats, noise (boot z +0.36) | 0.0099 vs 0.0123 (+0.0024): beats, noise (boot z +0.44) |
| logreg_lags | direction/acc | 0.5133 vs 0.5234 (-0.0101): does not beat, noise (DM z -1.70) | 0.5121 vs 0.5270 (-0.0149): does not beat, significantly worse (DM z -2.16) | 0.5138 vs 0.5201 (-0.0064): does not beat, noise (DM z -1.05) |
| logreg_lags | direction/bal_acc | 0.5144 vs 0.5240 (-0.0096): does not beat, significantly worse (boot z -2.04) | 0.5114 vs 0.5266 (-0.0152): does not beat, significantly worse (boot z -2.40) | 0.5126 vs 0.5194 (-0.0068): does not beat, noise (boot z -1.31) |
| class_prior | direction/mcc | 0.0346 vs 0.0000 (+0.0346): beats, noise (boot z +1.79) | 0.0298 vs 0.0000 (+0.0298): beats, noise (boot z +1.26) | 0.0310 vs 0.0000 (+0.0310): beats, noise (boot z +1.20) |
| class_prior | direction/auc | 0.5373 vs 0.5000 (+0.0373): beats (boot z +2.92) | 0.5375 vs 0.5000 (+0.0375): beats (boot z +2.38) | 0.5369 vs 0.5000 (+0.0369): beats (boot z +2.16) |
| class_prior | direction/brier | 0.2494 vs 0.2501 (+0.0007): beats (DM z +2.31) | 0.2494 vs 0.2502 (+0.0008): beats (DM z +1.97) | 0.2493 vs 0.2502 (+0.0009): beats, noise (DM z +1.73) |
| class_prior | direction/ece_pos | 0.0100 vs 0.0107 (+0.0007): beats, noise (boot z +0.15) | 0.0108 vs 0.0127 (+0.0019): beats, noise (boot z +0.38) | 0.0099 vs 0.0126 (+0.0027): beats, noise (boot z +0.45) |
| class_prior | direction/acc | 0.5133 vs 0.4981 (+0.0152): beats, noise (DM z +1.57) | 0.5121 vs 0.5011 (+0.0110): beats, noise (DM z +1.10) | 0.5138 vs 0.5020 (+0.0118): beats, noise (DM z +1.02) |
| class_prior | direction/bal_acc | 0.5144 vs 0.5000 (+0.0144): beats, noise (boot z +1.80) | 0.5114 vs 0.5000 (+0.0114): beats, noise (boot z +1.27) | 0.5126 vs 0.5000 (+0.0126): beats, noise (boot z +1.20) |
| zero_delta | delta/rmse | 145.45 vs 145.45 (+0.00, +0.00%): does not beat | 177.05 vs 177.09 (+0.04, +0.02%): beats, noise (DM z +0.33) | 203.55 vs 203.56 (+0.00, +0.00%): beats, noise (DM z +0.02) |
| zero_delta | delta/mae | 98.27 vs 98.27 (+0.00, +0.00%): does not beat | 119.81 vs 119.90 (+0.10, +0.08%): beats, noise (DM z +1.27) | 137.88 vs 137.99 (+0.12, +0.09%): beats, noise (DM z +0.68) |
| mean_delta | delta/rmse | 145.45 vs 145.46 (+0.01, +0.01%): beats, noise (DM z +0.53) | 177.05 vs 177.11 (+0.06, +0.03%): beats, noise (DM z +0.56) | 203.55 vs 203.59 (+0.04, +0.02%): beats, noise (DM z +0.15) |
| mean_delta | delta/mae | 98.27 vs 98.27 (+0.00, +0.00%): beats, noise (DM z +0.11) | 119.81 vs 119.91 (+0.10, +0.08%): beats, noise (DM z +1.51) | 137.88 vs 137.97 (+0.10, +0.07%): beats, noise (DM z +0.61) |
| const_var | variance/crps | 72.96 vs 75.66 (+2.70, +3.57%): beats (DM z +13.97) | 89.32 vs 92.07 (+2.75, +2.99%): beats (DM z +6.26) | 103.49 vs 106.16 (+2.67, +2.52%): beats (DM z +4.55) |
| const_var | variance/nll | 6.3025 vs 6.4033 (+0.1008): beats (DM z +8.45) | 6.5037 vs 6.6017 (+0.0980): beats (DM z +4.91) | 6.6707 vs 6.7425 (+0.0718): beats (DM z +3.06) |
| const_var | variance/pit_ks | 0.0716 vs 0.0921 (+0.0205): beats (boot z +5.14) | 0.0722 vs 0.0974 (+0.0252): beats (boot z +3.64) | 0.0772 vs 0.0982 (+0.0210): beats (boot z +2.82) |
| const_var | variance/corr_var_err2_spearman | 0.3623 vs 0.0000 (+0.3623): beats (boot z +14.85) | 0.3341 vs 0.0000 (+0.3341): beats (boot z +13.14) | 0.3178 vs 0.0000 (+0.3178): beats (boot z +11.78) |

## Backtest (costs included)

- n_trades: 328
- total_return: 0.0416
- sharpe_net: 4.1785
- sharpe_gross: 4.1785
- sortino: 5.6432
- max_drawdown: 0.0718
- hit_rate: 0.5762
- hit_rate_gross: 0.5762
- profit_factor: 1.1046
- avg_hold_bars: 11.5427
- exposure: 0.2549
- turnover: 666.1489
- fees_paid: 0.0000
- traded_notional: 6661789.4144
- breakeven_cost_bps: 1.2500
- gross_edge_per_trade_bps: 1.3010
- costs_paid: 0.0000
- gross_pnl: 416.3506
- net_pnl: 416.3506

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 20.2478, indicator 176.6509 (clip 20).
Clipped steps over the run: main 1.0000, indicator 6.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 15.4898 / 13.2024 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3144.0000 / 3440.0000 / 3575.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.8616 / 3.4316 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3108.0000 / 3416.0000 / 3612.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.8186 / 4.3397 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3068.0000 / 3434.0000 / 3621.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 4.6667 / 2.3629 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3719.0000 / 4141.0000 / 4369.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.8564 / 11.9315 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3155.0000 / 3456.0000 / 3647.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.2478 / 176.6509 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3090.0000 / 3423.0000 / 3605.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 12.1604 / 32.0051 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3208.0000 / 3548.0000 / 3756.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 14.3969 / 26.1725 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3104.0000 / 3349.0000 / 3582.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.930 (corr skip/tower=0.555), h1=0.925 (corr skip/tower=0.490), h2=0.862 (corr skip/tower=0.524).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-17T18:47:00 .. 2026-02-28T02:17:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.41, long_above 0.5290, short_below 0.4819, median 0.5088. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.16% | +4.18 | +7.18% | 328 |
| buy and hold | -2.97% | -1.73 | +8.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.65% .. +6.19%) | -0.64% | -0.83 | | |

The random null enters at the strategy's rate (0.0296 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 82% of its seeds on net return, 77% on net Sharpe and 82% on gross return.
