# Evaluation report - dev split - run `20261201T230847Z-006d0d20-6de218b3-hyg_noTIN__f-5__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.7389 | 0.7510 | 0.6349 |
| accuracy | 0.5177 | 0.5162 | 0.5102 |
| balanced accuracy | 0.5138 | 0.5123 | 0.5081 |
| precision (up) | 0.5175 | 0.5161 | 0.5142 |
| recall / sensitivity (up) | 0.7525 | 0.7630 | 0.6428 |
| specificity (down) | 0.2751 | 0.2615 | 0.3733 |
| F1 (up) | 0.6132 | 0.6157 | 0.5713 |
| MCC | 0.0314 | 0.0284 | 0.0167 |
| AUC | 0.5227 | 0.5218 | 0.5157 |
| Brier | 0.2499 | 0.2499 | 0.2498 |
| ECE (positive class) | 0.0138 | 0.0129 | 0.0056 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 3657 / 3410 / 1294 / 1203 | 4093 / 3838 / 1359 / 1271 | 3626 / 3426 / 2041 / 2015 |
| Gaussian readout: calls up | 0.4487 | 0.4516 | 0.5630 |
| Gaussian readout: MCC | 0.0196 | 0.0125 | -0.0109 |
| Gaussian readout: AUC | 0.5083 | 0.5090 | 0.4941 |
| Gaussian readout: Brier | 0.2499 | 0.2500 | 0.2502 |
| Gaussian readout: ECE | 0.0081 | 0.0093 | 0.0117 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.98 | 124.00 | 143.15 |
| RMSE ($), raw heads | 102.29 | 124.52 | 144.63 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.25 | 85.06 | 98.54 |
| MAE ($), raw heads | 69.60 | 85.57 | 99.75 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0000 | 0.0001 | -0.0017 |
| skill vs zero, raw heads | -0.0062 | -0.0083 | -0.0225 |
| EV, served | 0.0000 | 0.0001 | -0.0018 |
| EV, raw heads | -0.0063 | -0.0081 | -0.0226 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0172 | 0.0140 | -0.0307 |
| corr, Spearman, raw heads | 0.0201 | 0.0183 | -0.0056 |
| mean predicted ($), served | 0.16 | -0.18 | 0.58 |
| mean predicted ($), raw heads | 0.46 | -0.76 | 3.37 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.4473 | 0.4349 | 0.5526 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.3461 | 0.2316 | 0.1728 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.02 | 63.68 | 73.95 |
| CRPSS vs constant variance | 0.0390 | 0.0396 | 0.0351 |
| NLL | 5.9799 | 6.1759 | 6.3217 |
| PIT KS | 0.0878 | 0.0809 | 0.0823 |
| var / err^2 Spearman | 0.2757 | 0.2432 | 0.2233 |
| coverage of the 90% interval | 0.9071 | 0.9055 | 0.9045 |
| width of the 90% interval ($) | 321.34 | 396.83 | 460.46 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0366 | [-0.0048, 0.0822] | NOISE |
| h1 | 0.0261 | [-0.0126, 0.0676] | NOISE |
| h2 | 0.0271 | [-0.0162, 0.0711] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.346 / h1 0.232 / h2 0.173) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6927 | 0.4631 | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.6668 | 0.4787 | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.3926 | 0.1110 | 0.3134 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5043 | 0.5142 | 0.6395 | 0.4031 |
| expected if the two signs were independent | 0.4750 | 0.4668 | 0.5132 | 0.3288 |

- P(up) unanimity (all three horizons call the same side): 0.8345

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0314 vs 0.0412 (-0.0099): does not beat, noise (boot z -1.59) | 0.0284 vs 0.0409 (-0.0125): does not beat, noise (boot z -1.60) | 0.0167 vs 0.0257 (-0.0090): does not beat, noise (boot z -0.61) |
| logreg_lags | direction/auc | 0.5227 vs 0.5243 (-0.0016): does not beat, noise (boot z -0.98) | 0.5218 vs 0.5249 (-0.0031): does not beat, noise (boot z -1.25) | 0.5157 vs 0.5219 (-0.0062): does not beat, noise (boot z -1.41) |
| logreg_lags | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.10) | 0.2499 vs 0.2498 (-0.0000): does not beat, noise (DM z -0.04) | 0.2498 vs 0.2497 (-0.0001): does not beat, noise (DM z -0.06) |
| logreg_lags | direction/ece_pos | 0.0138 vs 0.0063 (-0.0075): does not beat, noise (boot z -0.91) | 0.0129 vs 0.0070 (-0.0058): does not beat, noise (boot z -0.64) | 0.0056 vs 0.0098 (+0.0041): beats, noise (boot z +0.38) |
| logreg_lags | direction/acc | 0.5177 vs 0.5222 (-0.0045): does not beat, noise (DM z -1.40) | 0.5162 vs 0.5219 (-0.0057): does not beat, noise (DM z -1.37) | 0.5102 vs 0.5149 (-0.0048): does not beat, noise (DM z -0.68) |
| logreg_lags | direction/bal_acc | 0.5138 vs 0.5190 (-0.0052): does not beat, noise (boot z -1.83) | 0.5123 vs 0.5188 (-0.0066): does not beat, noise (boot z -1.82) | 0.5081 vs 0.5118 (-0.0037): does not beat, noise (boot z -0.53) |
| class_prior | direction/mcc | 0.0314 vs 0.0000 (+0.0314): beats, noise (boot z +1.41) | 0.0284 vs 0.0000 (+0.0284): beats, noise (boot z +1.21) | 0.0167 vs 0.0000 (+0.0167): beats, noise (boot z +0.67) |
| class_prior | direction/auc | 0.5227 vs 0.5000 (+0.0227): beats, noise (boot z +1.60) | 0.5218 vs 0.5000 (+0.0218): beats, noise (boot z +1.42) | 0.5157 vs 0.5000 (+0.0157): beats, noise (boot z +0.94) |
| class_prior | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.32) | 0.2499 vs 0.2500 (+0.0001): beats, noise (DM z +0.29) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.38) |
| class_prior | direction/ece_pos | 0.0138 vs 0.0031 (-0.0107): does not beat, noise (boot z -0.97) | 0.0129 vs 0.0036 (-0.0093): does not beat, noise (boot z -0.82) | 0.0056 vs 0.0059 (+0.0003): beats, noise (boot z +0.03) |
| class_prior | direction/acc | 0.5177 vs 0.5082 (+0.0095): beats, noise (DM z +0.77) | 0.5162 vs 0.5079 (+0.0083): beats, noise (DM z +0.65) | 0.5102 vs 0.5078 (+0.0023): beats, noise (DM z +0.13) |
| class_prior | direction/bal_acc | 0.5138 vs 0.5000 (+0.0138): beats, noise (boot z +1.41) | 0.5123 vs 0.5000 (+0.0123): beats, noise (boot z +1.21) | 0.5081 vs 0.5000 (+0.0081): beats, noise (boot z +0.66) |
| zero_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): beats, noise (DM z +0.02) | 124.00 vs 124.00 (+0.00, +0.00%): beats, noise (DM z +0.03) | 143.15 vs 143.03 (-0.12, -0.08%): does not beat, noise (DM z -0.78) |
| zero_delta | delta/mae | 69.25 vs 69.23 (-0.03, -0.04%): does not beat, noise (DM z -0.40) | 85.06 vs 85.06 (+0.00, +0.00%): beats, noise (DM z +0.05) | 98.54 vs 98.48 (-0.05, -0.05%): does not beat, noise (DM z -0.71) |
| mean_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): beats, noise (DM z +0.04) | 124.00 vs 124.01 (+0.01, +0.01%): beats, noise (DM z +0.06) | 143.15 vs 143.04 (-0.11, -0.08%): does not beat, noise (DM z -0.75) |
| mean_delta | delta/mae | 69.25 vs 69.24 (-0.01, -0.02%): does not beat, noise (DM z -0.15) | 85.06 vs 85.09 (+0.03, +0.03%): beats, noise (DM z +0.25) | 98.54 vs 98.52 (-0.02, -0.02%): does not beat, noise (DM z -0.13) |
| const_var | variance/crps | 52.02 vs 54.13 (+2.11, +3.90%): beats (DM z +13.97) | 63.68 vs 66.30 (+2.63, +3.96%): beats (DM z +11.15) | 73.95 vs 76.64 (+2.69, +3.51%): beats (DM z +8.67) |
| const_var | variance/nll | 5.9799 vs 6.0733 (+0.0934): beats (DM z +6.41) | 6.1759 vs 6.2715 (+0.0956): beats (DM z +6.07) | 6.3217 vs 6.4138 (+0.0921): beats (DM z +5.65) |
| const_var | variance/pit_ks | 0.0878 vs 0.1130 (+0.0252): beats (boot z +3.24) | 0.0809 vs 0.1103 (+0.0295): beats (boot z +3.64) | 0.0823 vs 0.1107 (+0.0284): beats (boot z +3.43) |
| const_var | variance/corr_var_err2_spearman | 0.2757 vs 0.0000 (+0.2757): beats (boot z +11.03) | 0.2432 vs 0.0000 (+0.2432): beats (boot z +8.62) | 0.2233 vs 0.0000 (+0.2233): beats (boot z +7.37) |

## Backtest (costs included)

- n_trades: 261
- total_return: 0.0209
- sharpe_net: 2.9984
- sharpe_gross: 2.9984
- sortino: 4.2351
- max_drawdown: 0.0302
- hit_rate: 0.5517
- hit_rate_gross: 0.5517
- profit_factor: 1.0905
- avg_hold_bars: 12.4636
- exposure: 0.2191
- turnover: 527.1096
- fees_paid: 0.0000
- traded_notional: 5271338.2358
- breakeven_cost_bps: 0.7923
- gross_edge_per_trade_bps: 0.8218
- costs_paid: 0.0000
- gross_pnl: 208.8125
- net_pnl: 208.8125

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 87.4965, indicator 372.6822 (clip 20).
Clipped steps over the run: main 35.0000, indicator 52.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.9692 / 9.8652 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5308 / 2.4444 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 14.2302 / 30.4867 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.9914 / 8.8764 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.4401 / 211.2457 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.3241 / 372.6822 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 87.4965 / 173.0286 | 4.0000 / 11.0000 | 9.3% / 25.6% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 40.9731 / 228.5900 | 9.0000 / 13.0000 | 20.9% / 30.2% | 0.0000 | 3381.0000 / 3692.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 63.7253 / 265.3733 | 21.0000 / 21.0000 | 48.8% / 48.8% | 0.0000 | 3316.0000 / 3644.0000 / 3792.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.972 (corr skip/tower=0.380), h1=0.965 (corr skip/tower=0.181), h2=0.892 (corr skip/tower=0.285).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.861, long_above 0.5108, short_below 0.4972, median 0.5024. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.09% | +3.00 | +3.02% | 261 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.32% .. +4.03%) | -0.24% | -0.41 | | |

The random null enters at the strategy's rate (0.0225 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 78% of its seeds on net return, 73% on net Sharpe and 78% on gross return.
