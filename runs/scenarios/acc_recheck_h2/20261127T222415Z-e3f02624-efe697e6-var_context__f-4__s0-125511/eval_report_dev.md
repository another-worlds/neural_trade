# Evaluation report - dev split - run `20261127T222415Z-e3f02624-efe697e6-var_context__f-4__s0-125511`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9661 | 10585 | 11185 |
| n_eff of the scored moves (n scored // bars ahead) | 966 | 705 | 559 |
| true up-rate | 0.5153 | 0.5130 | 0.5123 |
| calls up (predicted up-rate) | 0.4820 | 0.5407 | 0.4858 |
| accuracy | 0.5028 | 0.5308 | 0.5104 |
| balanced accuracy | 0.5034 | 0.5297 | 0.5108 |
| precision (up) | 0.5188 | 0.5405 | 0.5234 |
| recall / sensitivity (up) | 0.4853 | 0.5696 | 0.4963 |
| specificity (down) | 0.5215 | 0.4898 | 0.5252 |
| F1 (up) | 0.5015 | 0.5546 | 0.5095 |
| MCC | 0.0068 | 0.0596 | 0.0215 |
| AUC | 0.4972 | 0.5380 | 0.5174 |
| Brier | 0.2501 | 0.2494 | 0.2498 |
| ECE (positive class) | 0.0153 | 0.0233 | 0.0123 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0130 | 0.0123 |
| TP / FP / TN / FN | 2416 / 2241 / 2442 / 2562 | 3093 / 2630 / 2525 / 2337 | 2844 / 2590 / 2865 / 2886 |
| Gaussian readout: calls up | 0.4726 | 0.4426 | 0.5445 |
| Gaussian readout: MCC | 0.0337 | 0.0444 | 0.0536 |
| Gaussian readout: AUC | 0.5228 | 0.5319 | 0.5339 |
| Gaussian readout: Brier | 0.2499 | 0.2499 | 0.2495 |
| Gaussian readout: ECE | 0.0153 | 0.0191 | 0.0183 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 99.88 | 121.39 | 139.53 |
| RMSE ($), raw heads | 100.06 | 121.81 | 140.54 |
| RMSE ($), zero prediction | 99.89 | 121.41 | 139.61 |
| MAE ($), served | 69.08 | 84.30 | 97.47 |
| MAE ($), raw heads | 69.26 | 84.68 | 98.42 |
| MAE ($), zero prediction | 69.09 | 84.32 | 97.56 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0003 | 0.0003 | 0.0012 |
| skill vs zero, raw heads | -0.0033 | -0.0066 | -0.0134 |
| EV, served | 0.0003 | 0.0003 | 0.0010 |
| EV, raw heads | -0.0034 | -0.0056 | -0.0144 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0259 | 0.0424 | 0.0313 |
| corr, Spearman, raw heads | 0.0346 | 0.0526 | 0.0484 |
| mean predicted ($), served | 0.02 | -0.05 | 0.40 |
| mean predicted ($), raw heads | 0.25 | -1.51 | 2.24 |
| mean realised ($) | 2.81 | 4.21 | 5.58 |
| share predicted up, raw heads | 0.4780 | 0.4543 | 0.5553 |
| share realised up | 0.5072 | 0.5078 | 0.5115 |
| shrink beta (served = beta x raw, fit on cal) | 0.0748 | 0.0330 | 0.1766 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.48 | 62.52 | 71.96 |
| CRPSS vs constant variance | 0.0251 | 0.0251 | 0.0266 |
| NLL | 5.9496 | 6.1476 | 6.2748 |
| PIT KS | 0.0819 | 0.0839 | 0.0812 |
| var / err^2 Spearman | 0.3232 | 0.3343 | 0.3414 |
| coverage of the 90% interval | 0.9109 | 0.9112 | 0.9134 |
| width of the 90% interval ($) | 313.09 | 390.10 | 453.47 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0075 | [-0.0359, 0.0268] | NOISE |
| h1 | 0.0212 | [-0.0128, 0.0523] | NOISE |
| h2 | 0.0157 | [-0.0160, 0.0471] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.075 / h1 0.033 / h2 0.177) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8160 | 0.3225 | 0.5939 |
| abs(d h1) <= abs(d h2) | 0.7798 | 0.9670 | 0.5769 |
| full chain h0 <= h1 <= h2 | 0.6193 | 0.3083 | 0.3065 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7884 | 0.7441 | 0.7453 | 0.5089 |
| expected if the two signs were independent | 0.5011 | 0.4958 | 0.4984 | 0.2510 |

- P(up) unanimity (all three horizons call the same side): 0.5978

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0068 vs 0.0700 (-0.0632): does not beat, significantly worse (boot z -2.47) | 0.0596 vs 0.0515 (+0.0081): beats, noise (boot z +0.43) | 0.0215 vs 0.0546 (-0.0330): does not beat, noise (boot z -1.28) |
| logreg_lags | direction/auc | 0.4972 vs 0.5389 (-0.0417): does not beat, significantly worse (boot z -2.69) | 0.5380 vs 0.5280 (+0.0100): beats, noise (boot z +0.89) | 0.5174 vs 0.5276 (-0.0102): does not beat, noise (boot z -0.69) |
| logreg_lags | direction/brier | 0.2501 vs 0.2489 (-0.0012): does not beat, noise (DM z -1.47) | 0.2494 vs 0.2497 (+0.0003): beats, noise (DM z +0.33) | 0.2498 vs 0.2497 (-0.0001): does not beat, noise (DM z -0.10) |
| logreg_lags | direction/ece_pos | 0.0153 vs 0.0138 (-0.0014): does not beat, noise (boot z -0.17) | 0.0233 vs 0.0075 (-0.0158): does not beat, noise (boot z -1.39) | 0.0123 vs 0.0078 (-0.0046): does not beat, noise (boot z -0.62) |
| logreg_lags | direction/acc | 0.5028 vs 0.5375 (-0.0347): does not beat, significantly worse (DM z -2.64) | 0.5308 vs 0.5282 (+0.0026): beats, noise (DM z +0.25) | 0.5104 vs 0.5294 (-0.0190): does not beat, noise (DM z -1.42) |
| logreg_lags | direction/bal_acc | 0.5034 vs 0.5342 (-0.0308): does not beat, significantly worse (boot z -2.44) | 0.5297 vs 0.5249 (+0.0048): beats, noise (boot z +0.52) | 0.5108 vs 0.5266 (-0.0158): does not beat, noise (boot z -1.25) |
| class_prior | direction/mcc | 0.0068 vs 0.0000 (+0.0068): beats, noise (boot z +0.33) | 0.0596 vs 0.0000 (+0.0596): beats (boot z +2.38) | 0.0215 vs 0.0000 (+0.0215): beats, noise (boot z +0.94) |
| class_prior | direction/auc | 0.4972 vs 0.5000 (-0.0028): does not beat, noise (boot z -0.21) | 0.5380 vs 0.5000 (+0.0380): beats (boot z +2.38) | 0.5174 vs 0.5000 (+0.0174): beats, noise (boot z +1.17) |
| class_prior | direction/brier | 0.2501 vs 0.2498 (-0.0002): does not beat, noise (DM z -1.05) | 0.2494 vs 0.2498 (+0.0004): beats, noise (DM z +1.16) | 0.2498 vs 0.2499 (+0.0001): beats, noise (DM z +0.18) |
| class_prior | direction/ece_pos | 0.0153 vs 0.0072 (-0.0081): does not beat, noise (boot z -1.33) | 0.0233 vs 0.0033 (-0.0200): does not beat, noise (boot z -1.67) | 0.0123 vs 0.0033 (-0.0090): does not beat, noise (boot z -1.20) |
| class_prior | direction/acc | 0.5028 vs 0.5153 (-0.0124): does not beat, noise (DM z -0.72) | 0.5308 vs 0.5130 (+0.0178): beats, noise (DM z +0.94) | 0.5104 vs 0.5123 (-0.0019): does not beat, noise (DM z -0.09) |
| class_prior | direction/bal_acc | 0.5034 vs 0.5000 (+0.0034): beats, noise (boot z +0.33) | 0.5297 vs 0.5000 (+0.0297): beats (boot z +2.38) | 0.5108 vs 0.5000 (+0.0108): beats, noise (boot z +0.94) |
| zero_delta | delta/rmse | 99.88 vs 99.89 (+0.02, +0.02%): beats, noise (DM z +1.11) | 121.39 vs 121.41 (+0.02, +0.02%): beats, noise (DM z +1.35) | 139.53 vs 139.61 (+0.08, +0.06%): beats, noise (DM z +0.74) |
| zero_delta | delta/mae | 69.08 vs 69.09 (+0.01, +0.02%): beats, noise (DM z +1.13) | 84.30 vs 84.32 (+0.02, +0.02%): beats, noise (DM z +1.76) | 97.47 vs 97.56 (+0.09, +0.09%): beats, noise (DM z +1.09) |
| mean_delta | delta/rmse | 99.88 vs 99.88 (+0.00, +0.00%): beats, noise (DM z +0.27) | 121.39 vs 121.39 (-0.00, -0.00%): does not beat, noise (DM z -0.05) | 139.53 vs 139.58 (+0.05, +0.04%): beats, noise (DM z +0.42) |
| mean_delta | delta/mae | 69.08 vs 69.09 (+0.01, +0.01%): beats, noise (DM z +0.57) | 84.30 vs 84.31 (+0.01, +0.01%): beats, noise (DM z +0.57) | 97.47 vs 97.55 (+0.07, +0.08%): beats, noise (DM z +0.86) |
| const_var | variance/crps | 51.48 vs 52.80 (+1.33, +2.51%): beats (DM z +8.34) | 62.52 vs 64.13 (+1.61, +2.51%): beats (DM z +7.89) | 71.96 vs 73.92 (+1.97, +2.66%): beats (DM z +7.15) |
| const_var | variance/nll | 5.9496 vs 6.0313 (+0.0816): beats (DM z +5.87) | 6.1476 vs 6.2260 (+0.0784): beats (DM z +5.04) | 6.2748 vs 6.3652 (+0.0903): beats (DM z +5.14) |
| const_var | variance/pit_ks | 0.0819 vs 0.0900 (+0.0081): beats, noise (boot z +1.82) | 0.0839 vs 0.0892 (+0.0053): beats, noise (boot z +1.00) | 0.0812 vs 0.0876 (+0.0064): beats, noise (boot z +1.31) |
| const_var | variance/corr_var_err2_spearman | 0.3232 vs 0.0000 (+0.3232): beats (boot z +13.21) | 0.3343 vs 0.0000 (+0.3343): beats (boot z +12.72) | 0.3414 vs 0.0000 (+0.3414): beats (boot z +12.27) |

## Backtest (costs included)

- n_trades: 577
- total_return: 0.0081
- sharpe_net: 1.2319
- sharpe_gross: 1.2319
- sortino: 1.7193
- max_drawdown: 0.0520
- hit_rate: 0.5425
- hit_rate_gross: 0.5425
- profit_factor: 1.0230
- avg_hold_bars: 10.6135
- exposure: 0.4124
- turnover: 1130.6475
- fees_paid: 0.0000
- traded_notional: 11306760.6557
- breakeven_cost_bps: 0.1438
- gross_edge_per_trade_bps: 0.1559
- costs_paid: 0.0000
- gross_pnl: 81.2892
- net_pnl: 81.2892

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 514.3188, indicator 1334.3588 (clip 20).
Clipped steps over the run: main 56.0000, indicator 51.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 42.4146 / 110.0701 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3036.0000 / 3357.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.9346 / 20.1054 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3004.0000 / 3407.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.3127 / 21.2822 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3065.0000 / 3395.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 16.0945 / 61.3347 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3570.0000 / 4067.0000 / 4315.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.1027 / 53.2885 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3059.0000 / 3392.0000 / 3620.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.4105 / 33.1106 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 2984.0000 / 3353.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 65.3511 / 223.0033 | 5.0000 / 6.0000 | 11.6% / 14.0% | 0.0000 | 3141.0000 / 3535.0000 / 3747.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 26.5587 / 89.7086 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3042.0000 / 3356.0000 / 3590.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 514.3188 / 1016.3062 | 7.0000 / 8.0000 | 16.3% / 18.6% | 0.0000 | 3026.0000 / 3308.0000 / 3559.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 98.2837 / 1334.3588 | 18.0000 / 13.0000 | 41.9% / 30.2% | 0.0000 | 2997.0000 / 3336.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 248.6687 / 421.9044 | 22.0000 / 9.0000 | 51.2% / 20.9% | 0.0000 | 3022.0000 / 3399.0000 / 3638.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.568 (corr skip/tower=-0.927), h1=0.415 (corr skip/tower=-0.137), h2=0.268 (corr skip/tower=-0.710).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-01T20:30:00 .. 2026-07-12T04:00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9728, long_above 0.5089, short_below 0.4938, median 0.5004. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.81% | +1.23 | +5.20% | 577 |
| buy and hold | +7.06% | +6.46 | +4.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.35% .. +4.57%) | -0.74% | -1.03 | | |

The random null enters at the strategy's rate (0.0661 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 65% of its seeds on net return, 64% on net Sharpe and 65% on gross return.
