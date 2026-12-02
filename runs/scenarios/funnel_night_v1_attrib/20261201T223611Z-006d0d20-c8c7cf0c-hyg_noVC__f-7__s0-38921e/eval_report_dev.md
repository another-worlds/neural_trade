# Evaluation report - dev split - run `20261201T223611Z-006d0d20-c8c7cf0c-hyg_noVC__f-7__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9950 | 10794 | 11303 |
| n_eff of the scored moves (n scored // bars ahead) | 995 | 719 | 565 |
| true up-rate | 0.5172 | 0.5207 | 0.5198 |
| calls up (predicted up-rate) | 0.3390 | 0.3810 | 0.2937 |
| accuracy | 0.5243 | 0.5260 | 0.5253 |
| balanced accuracy | 0.5299 | 0.5310 | 0.5336 |
| precision (up) | 0.5612 | 0.5613 | 0.5768 |
| recall / sensitivity (up) | 0.3679 | 0.4107 | 0.3260 |
| specificity (down) | 0.6919 | 0.6513 | 0.7412 |
| F1 (up) | 0.4444 | 0.4743 | 0.4165 |
| MCC | 0.0631 | 0.0638 | 0.0736 |
| AUC | 0.5370 | 0.5366 | 0.5416 |
| Brier | 0.2494 | 0.2497 | 0.2494 |
| ECE (positive class) | 0.0262 | 0.0290 | 0.0323 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0172 | 0.0207 | 0.0198 |
| TP / FP / TN / FN | 1893 / 1480 / 3324 / 3253 | 2308 / 1804 / 3370 / 3312 | 1915 / 1405 / 4023 / 3960 |
| Gaussian readout: calls up | 0.3162 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0194 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5102 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0186 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3162 | 0.4184 | 0.2116 |
| Gaussian readout of the raw heads: MCC | 0.0194 | -0.0106 | 0.0267 |
| Gaussian readout of the raw heads: AUC | 0.5102 | 0.4948 | 0.5194 |
| Gaussian readout of the raw heads: Brier | 0.2522 | 0.2541 | 0.2619 |
| Gaussian readout of the raw heads: ECE | 0.0399 | 0.0540 | 0.0962 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 124.90 | 153.35 | 177.09 |
| RMSE ($), raw heads | 125.21 | 153.75 | 180.19 |
| RMSE ($), zero prediction | 124.94 | 153.35 | 177.09 |
| MAE ($), served | 85.93 | 105.70 | 122.06 |
| MAE ($), raw heads | 86.52 | 106.50 | 126.14 |
| MAE ($), zero prediction | 85.93 | 105.70 | 122.06 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0006 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0044 | -0.0053 | -0.0353 |
| EV, served | 0.0007 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0015 | -0.0045 | -0.0104 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0468 | 0.0382 | 0.0456 |
| corr, Spearman, raw heads | 0.0140 | -0.0056 | 0.0264 |
| mean predicted ($), served | -0.35 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -4.50 | -1.76 | -23.17 |
| mean realised ($) | 2.68 | 3.99 | 5.24 |
| share predicted up, raw heads | 0.3181 | 0.4241 | 0.1921 |
| share realised up | 0.5113 | 0.5193 | 0.5196 |
| shrink beta (served = beta x raw, fit on cal) | 0.0772 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.50 | 77.79 | 90.18 |
| CRPSS vs constant variance | 0.1487 | 0.1487 | 0.1440 |
| NLL | 6.1744 | 6.4067 | 6.5465 |
| PIT KS | 0.0613 | 0.0417 | 0.0542 |
| var / err^2 Spearman | 0.3038 | 0.2890 | 0.2859 |
| coverage of the 90% interval | 0.9055 | 0.9049 | 0.9040 |
| width of the 90% interval ($) | 393.35 | 486.19 | 562.36 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0267 | [-0.0105, 0.0638] | NOISE |
| h1 | 0.0293 | [-0.0093, 0.0691] | NOISE |
| h2 | 0.0266 | [-0.0101, 0.0627] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.077 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6036 | n/a (beta = 0: served delta is 0) | 0.5972 |
| abs(d h1) <= abs(d h2) | 0.8284 | n/a (beta = 0: served delta is 0) | 0.5736 |
| full chain h0 <= h1 <= h2 | 0.4654 | n/a (beta = 0: served delta is 0) | 0.3075 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6016 | 0.5709 | 0.7338 | 0.3837 |
| expected if the two signs were independent | 0.5697 | 0.5188 | 0.6336 | 0.3218 |

- P(up) unanimity (all three horizons call the same side): 0.7958

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0631 vs 0.0527 (+0.0104): beats, noise (boot z +0.91) | 0.0638 vs 0.0799 (-0.0161): does not beat, noise (boot z -1.25) | 0.0736 vs 0.0776 (-0.0040): does not beat, noise (boot z -0.44) |
| logreg_lags | direction/auc | 0.5370 vs 0.5297 (+0.0073): beats, noise (boot z +1.25) | 0.5366 vs 0.5412 (-0.0046): does not beat, noise (boot z -1.58) | 0.5416 vs 0.5441 (-0.0025): does not beat, noise (boot z -1.04) |
| logreg_lags | direction/brier | 0.2494 vs 0.2498 (+0.0004): beats, noise (DM z +0.71) | 0.2497 vs 0.2496 (-0.0001): does not beat, noise (DM z -0.12) | 0.2494 vs 0.2495 (+0.0001): beats, noise (DM z +0.20) |
| logreg_lags | direction/ece_pos | 0.0262 vs 0.0246 (-0.0016): does not beat, noise (boot z -0.43) | 0.0290 vs 0.0294 (+0.0004): beats, noise (boot z +0.07) | 0.0323 vs 0.0312 (-0.0012): does not beat, noise (boot z -0.35) |
| logreg_lags | direction/acc | 0.5243 vs 0.5148 (+0.0095): beats, noise (DM z +1.67) | 0.5260 vs 0.5245 (+0.0016): beats, noise (DM z +0.22) | 0.5253 vs 0.5198 (+0.0056): beats, noise (DM z +1.07) |
| logreg_lags | direction/bal_acc | 0.5299 vs 0.5231 (+0.0068): beats, noise (boot z +1.25) | 0.5310 vs 0.5347 (-0.0037): does not beat, noise (boot z -0.60) | 0.5336 vs 0.5314 (+0.0021): beats, noise (boot z +0.49) |
| class_prior | direction/mcc | 0.0631 vs 0.0000 (+0.0631): beats (boot z +2.83) | 0.0638 vs 0.0000 (+0.0638): beats (boot z +2.84) | 0.0736 vs 0.0000 (+0.0736): beats (boot z +3.47) |
| class_prior | direction/auc | 0.5370 vs 0.5000 (+0.0370): beats (boot z +2.66) | 0.5366 vs 0.5000 (+0.0366): beats (boot z +2.45) | 0.5416 vs 0.5000 (+0.0416): beats (boot z +2.86) |
| class_prior | direction/brier | 0.2494 vs 0.2502 (+0.0008): beats, noise (DM z +0.91) | 0.2497 vs 0.2503 (+0.0006): beats, noise (DM z +0.68) | 0.2494 vs 0.2503 (+0.0009): beats, noise (DM z +1.13) |
| class_prior | direction/ece_pos | 0.0262 vs 0.0225 (-0.0037): does not beat, noise (boot z -0.93) | 0.0290 vs 0.0268 (-0.0022): does not beat, noise (boot z -0.45) | 0.0323 vs 0.0260 (-0.0063): does not beat, noise (boot z -1.52) |
| class_prior | direction/acc | 0.5243 vs 0.4828 (+0.0415): beats (DM z +3.11) | 0.5260 vs 0.4793 (+0.0467): beats (DM z +3.02) | 0.5253 vs 0.4802 (+0.0451): beats (DM z +3.48) |
| class_prior | direction/bal_acc | 0.5299 vs 0.5000 (+0.0299): beats (boot z +2.83) | 0.5310 vs 0.5000 (+0.0310): beats (boot z +2.83) | 0.5336 vs 0.5000 (+0.0336): beats (boot z +3.45) |
| zero_delta | delta/rmse | 124.90 vs 124.94 (+0.04, +0.03%): beats, noise (DM z +1.39) | 153.35 vs 153.35 (+0.00, +0.00%): does not beat | 177.09 vs 177.09 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 85.93 vs 85.93 (+0.00, +0.00%): beats, noise (DM z +0.18) | 105.70 vs 105.70 (+0.00, +0.00%): does not beat | 122.06 vs 122.06 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 124.90 vs 125.18 (+0.28, +0.22%): beats (DM z +2.18) | 153.35 vs 153.79 (+0.44, +0.29%): beats, noise (DM z +1.84) | 177.09 vs 177.76 (+0.67, +0.38%): beats, noise (DM z +1.84) |
| mean_delta | delta/mae | 85.93 vs 86.21 (+0.28, +0.33%): beats (DM z +2.70) | 105.70 vs 106.28 (+0.58, +0.54%): beats (DM z +2.93) | 122.06 vs 122.89 (+0.84, +0.68%): beats (DM z +2.84) |
| const_var | variance/crps | 63.50 vs 74.59 (+11.09, +14.87%): beats (DM z +26.93) | 77.79 vs 91.38 (+13.59, +14.87%): beats (DM z +20.49) | 90.18 vs 105.35 (+15.17, +14.40%): beats (DM z +18.28) |
| const_var | variance/nll | 6.1744 vs 6.4531 (+0.2787): beats (DM z +8.29) | 6.4067 vs 6.6533 (+0.2467): beats (DM z +4.12) | 6.5465 vs 6.7937 (+0.2472): beats (DM z +4.63) |
| const_var | variance/pit_ks | 0.0613 vs 0.1888 (+0.1276): beats (boot z +23.19) | 0.0417 vs 0.1882 (+0.1465): beats (boot z +18.15) | 0.0542 vs 0.1886 (+0.1345): beats (boot z +16.33) |
| const_var | variance/corr_var_err2_spearman | 0.3038 vs 0.0000 (+0.3038): beats (boot z +12.54) | 0.2890 vs 0.0000 (+0.2890): beats (boot z +10.78) | 0.2859 vs 0.0000 (+0.2859): beats (boot z +9.82) |

## Backtest (costs included)

- n_trades: 447
- total_return: 0.0726
- sharpe_net: 8.4790
- sharpe_gross: 8.4790
- sortino: 11.6923
- max_drawdown: 0.0286
- hit_rate: 0.6286
- hit_rate_gross: 0.6286
- profit_factor: 1.1827
- avg_hold_bars: 10.8098
- exposure: 0.3254
- turnover: 934.1914
- fees_paid: 0.0000
- traded_notional: 9342450.0036
- breakeven_cost_bps: 1.5535
- gross_edge_per_trade_bps: 1.5947
- costs_paid: 0.0000
- gross_pnl: 725.6536
- net_pnl: 725.6536

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 71.9175, indicator 156.3645 (clip 20).
Clipped steps over the run: main 7.0000, indicator 13.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.0880 / 11.0378 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3978.0000 / 4192.0000 / 4309.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6396 / 1.1186 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3943.0000 / 4166.0000 / 4276.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.0815 / 5.9868 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3971.0000 / 4181.0000 / 4290.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.4064 / 11.0848 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4805.0000 / 4994.0000 / 5165.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.5421 / 7.8194 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3967.0000 / 4197.0000 / 4299.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.5085 / 15.9318 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4017.0000 / 4209.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 39.4361 / 94.6634 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 4179.0000 / 4356.0000 / 4462.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.8962 / 81.4473 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3953.0000 / 4154.0000 / 4285.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 71.9175 / 156.3645 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3978.0000 / 4169.0000 / 4314.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.892 (corr skip/tower=0.227), h1=0.897 (corr skip/tower=0.181), h2=0.887 (corr skip/tower=0.192).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2697, long_above 0.5336, short_below 0.4595, median 0.4897. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +7.26% | +8.48 | +2.86% | 447 |
| buy and hold | +5.54% | +4.90 | +5.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.06% .. +5.65%) | +0.15% | +0.27 | | |

The random null enters at the strategy's rate (0.0446 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 94% on net Sharpe and 98% on gross return.
