# Evaluation report - dev split - run `20261127T184110Z-1cb46ac2-a925c53c-control__f-7__s0-d698d1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9904 | 10749 | 11190 |
| n_eff of the scored moves (n scored // bars ahead) | 990 | 716 | 559 |
| true up-rate | 0.4979 | 0.4939 | 0.5013 |
| calls up (predicted up-rate) | 0.5662 | 0.6168 | 0.4749 |
| accuracy | 0.5080 | 0.5247 | 0.5068 |
| balanced accuracy | 0.5083 | 0.5261 | 0.5069 |
| precision (up) | 0.5052 | 0.5151 | 0.5085 |
| recall / sensitivity (up) | 0.5745 | 0.6432 | 0.4817 |
| specificity (down) | 0.4420 | 0.4090 | 0.5320 |
| F1 (up) | 0.5376 | 0.5721 | 0.4947 |
| MCC | 0.0167 | 0.0537 | 0.0137 |
| AUC | 0.5238 | 0.5361 | 0.5182 |
| Brier | 0.2498 | 0.2492 | 0.2496 |
| ECE (positive class) | 0.0033 | 0.0134 | 0.0057 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0021 | 0.0061 | 0.0013 |
| TP / FP / TN / FN | 2833 / 2775 / 2198 / 2098 | 3415 / 3215 / 2225 / 1894 | 2702 / 2612 / 2969 / 2907 |
| Gaussian readout: calls up | 0.4478 | 0.6341 | 0.5336 |
| Gaussian readout: MCC | 0.0215 | 0.0311 | 0.0186 |
| Gaussian readout: AUC | 0.5184 | 0.5237 | 0.5084 |
| Gaussian readout: Brier | 0.2499 | 0.2500 | 0.2500 |
| Gaussian readout: ECE | 0.0079 | 0.0127 | 0.0086 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.20 | 153.32 | 176.76 |
| RMSE ($), raw heads | 126.64 | 156.10 | 182.50 |
| RMSE ($), zero prediction | 125.18 | 153.33 | 176.76 |
| MAE ($), served | 84.48 | 103.92 | 119.51 |
| MAE ($), raw heads | 85.10 | 105.83 | 123.67 |
| MAE ($), zero prediction | 84.51 | 103.93 | 119.52 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0004 | 0.0001 | 0.0000 |
| skill vs zero, raw heads | -0.0235 | -0.0365 | -0.0661 |
| EV, served | -0.0003 | 0.0001 | -0.0000 |
| EV, raw heads | -0.0230 | -0.0373 | -0.0673 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0086 | 0.0173 | 0.0007 |
| corr, Spearman, raw heads | 0.0283 | 0.0310 | 0.0214 |
| mean predicted ($), served | -0.09 | 0.09 | 0.07 |
| mean predicted ($), raw heads | -1.10 | 6.66 | 4.89 |
| mean realised ($) | 3.05 | 4.55 | 6.11 |
| share predicted up, raw heads | 0.4328 | 0.6301 | 0.5256 |
| share realised up | 0.4955 | 0.4931 | 0.4966 |
| shrink beta (served = beta x raw, fit on cal) | 0.0823 | 0.0138 | 0.0136 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 64.62 | 79.30 | 91.39 |
| CRPSS vs constant variance | 0.1326 | 0.1324 | 0.1337 |
| NLL | 6.1711 | 6.3633 | 6.5065 |
| PIT KS | 0.0990 | 0.0958 | 0.0961 |
| var / err^2 Spearman | 0.3423 | 0.3315 | 0.3260 |
| coverage of the 90% interval | 0.8989 | 0.8991 | 0.9005 |
| width of the 90% interval ($) | 363.91 | 450.03 | 521.57 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0408 | [0.0071, 0.0703] | WORKS |
| h1 | 0.0217 | [-0.0147, 0.0571] | NOISE |
| h2 | 0.0363 | [0.0027, 0.0661] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.082 / h1 0.014 / h2 0.014) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6995 | 0.1342 | 0.5952 |
| abs(d h1) <= abs(d h2) | 0.6819 | 0.6766 | 0.5662 |
| full chain h0 <= h1 <= h2 | 0.4426 | 0.0783 | 0.3056 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6535 | 0.7618 | 0.7456 | 0.4410 |
| expected if the two signs were independent | 0.4982 | 0.5283 | 0.4972 | 0.2218 |

- P(up) unanimity (all three horizons call the same side): 0.6015

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0167 vs 0.0362 (-0.0196): does not beat, noise (boot z -0.78) | 0.0537 vs 0.0215 (+0.0322): beats, noise (boot z +1.41) | 0.0137 vs 0.0162 (-0.0024): does not beat, noise (boot z -0.10) |
| logreg_lags | direction/auc | 0.5238 vs 0.5296 (-0.0058): does not beat, noise (boot z -0.39) | 0.5361 vs 0.5212 (+0.0149): beats, noise (boot z +1.28) | 0.5182 vs 0.5193 (-0.0011): does not beat, noise (boot z -0.07) |
| logreg_lags | direction/brier | 0.2498 vs 0.2495 (-0.0003): does not beat, noise (DM z -0.63) | 0.2492 vs 0.2497 (+0.0005): beats, noise (DM z +0.69) | 0.2496 vs 0.2500 (+0.0003): beats, noise (DM z +0.50) |
| logreg_lags | direction/ece_pos | 0.0033 vs 0.0078 (+0.0045): beats, noise (boot z +0.53) | 0.0134 vs 0.0064 (-0.0070): does not beat, noise (boot z -0.52) | 0.0057 vs 0.0132 (+0.0075): beats, noise (boot z +0.74) |
| logreg_lags | direction/acc | 0.5080 vs 0.5168 (-0.0088): does not beat, noise (DM z -0.63) | 0.5247 vs 0.5123 (+0.0124): beats, noise (DM z +0.81) | 0.5068 vs 0.5060 (+0.0008): beats, noise (DM z +0.06) |
| logreg_lags | direction/bal_acc | 0.5083 vs 0.5157 (-0.0074): does not beat, noise (boot z -0.64) | 0.5261 vs 0.5090 (+0.0171): beats, noise (boot z +1.66) | 0.5069 vs 0.5067 (+0.0002): beats, noise (boot z +0.01) |
| class_prior | direction/mcc | 0.0167 vs 0.0000 (+0.0167): beats, noise (boot z +0.76) | 0.0537 vs 0.0000 (+0.0537): beats (boot z +2.28) | 0.0137 vs 0.0000 (+0.0137): beats, noise (boot z +0.55) |
| class_prior | direction/auc | 0.5238 vs 0.5000 (+0.0238): beats, noise (boot z +1.77) | 0.5361 vs 0.5000 (+0.0361): beats (boot z +2.30) | 0.5182 vs 0.5000 (+0.0182): beats, noise (boot z +1.16) |
| class_prior | direction/brier | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.87) | 0.2492 vs 0.2500 (+0.0007): beats, noise (DM z +0.92) | 0.2496 vs 0.2501 (+0.0004): beats, noise (DM z +0.88) |
| class_prior | direction/ece_pos | 0.0033 vs 0.0046 (+0.0013): beats, noise (boot z +0.17) | 0.0134 vs 0.0019 (-0.0115): does not beat, noise (boot z -1.11) | 0.0057 vs 0.0076 (+0.0019): beats, noise (boot z +0.24) |
| class_prior | direction/acc | 0.5080 vs 0.5021 (+0.0059): beats, noise (DM z +0.33) | 0.5247 vs 0.5061 (+0.0186): beats, noise (DM z +0.87) | 0.5068 vs 0.4987 (+0.0080): beats, noise (DM z +0.40) |
| class_prior | direction/bal_acc | 0.5083 vs 0.5000 (+0.0083): beats, noise (boot z +0.76) | 0.5261 vs 0.5000 (+0.0261): beats (boot z +2.28) | 0.5069 vs 0.5000 (+0.0069): beats, noise (boot z +0.55) |
| zero_delta | delta/rmse | 125.20 vs 125.18 (-0.02, -0.02%): does not beat, noise (DM z -0.53) | 153.32 vs 153.33 (+0.01, +0.01%): beats, noise (DM z +0.55) | 176.76 vs 176.76 (+0.00, +0.00%): beats, noise (DM z +0.07) |
| zero_delta | delta/mae | 84.48 vs 84.51 (+0.03, +0.03%): beats, noise (DM z +1.13) | 103.92 vs 103.93 (+0.01, +0.01%): beats, noise (DM z +1.21) | 119.51 vs 119.52 (+0.01, +0.01%): beats, noise (DM z +0.81) |
| mean_delta | delta/rmse | 125.20 vs 125.48 (+0.28, +0.22%): beats, noise (DM z +1.86) | 153.32 vs 153.88 (+0.56, +0.37%): beats (DM z +2.06) | 176.76 vs 177.61 (+0.86, +0.48%): beats (DM z +2.04) |
| mean_delta | delta/mae | 84.48 vs 84.69 (+0.20, +0.24%): beats, noise (DM z +1.65) | 103.92 vs 104.18 (+0.26, +0.25%): beats, noise (DM z +1.17) | 119.51 vs 120.03 (+0.52, +0.44%): beats, noise (DM z +1.52) |
| const_var | variance/crps | 64.62 vs 74.51 (+9.88, +13.26%): beats (DM z +23.68) | 79.30 vs 91.41 (+12.11, +13.24%): beats (DM z +19.33) | 91.39 vs 105.50 (+14.11, +13.37%): beats (DM z +17.19) |
| const_var | variance/nll | 6.1711 vs 6.4525 (+0.2813): beats (DM z +17.89) | 6.3633 vs 6.6528 (+0.2894): beats (DM z +15.64) | 6.5065 vs 6.7939 (+0.2874): beats (DM z +13.55) |
| const_var | variance/pit_ks | 0.0990 vs 0.1880 (+0.0889): beats (boot z +12.27) | 0.0958 vs 0.1936 (+0.0977): beats (boot z +11.89) | 0.0961 vs 0.1974 (+0.1014): beats (boot z +10.56) |
| const_var | variance/corr_var_err2_spearman | 0.3423 vs 0.0000 (+0.3423): beats (boot z +13.36) | 0.3315 vs 0.0000 (+0.3315): beats (boot z +11.95) | 0.3260 vs 0.0000 (+0.3260): beats (boot z +11.12) |

## Backtest (costs included)

- n_trades: 451
- total_return: 0.0194
- sharpe_net: 2.7789
- sharpe_gross: 2.7789
- sortino: 3.8329
- max_drawdown: 0.0518
- hit_rate: 0.5854
- hit_rate_gross: 0.5854
- profit_factor: 1.0608
- avg_hold_bars: 11.6874
- exposure: 0.3549
- turnover: 928.7090
- fees_paid: 0.0000
- traded_notional: 9287452.2832
- breakeven_cost_bps: 0.4170
- gross_edge_per_trade_bps: 0.4453
- costs_paid: 0.0000
- gross_pnl: 193.6353
- net_pnl: 193.6353

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 122.2016, indicator 313.0901 (clip 20).
Clipped steps over the run: main 53.0000, indicator 74.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.1994 / 86.4720 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3750.0000 / 3982.0000 / 4104.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 9.1897 / 12.7724 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3769.0000 / 3960.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.5789 / 24.3360 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3789.0000 / 3983.0000 / 4088.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.6026 / 14.8086 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4541.0000 / 4801.0000 / 4937.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 44.4803 / 145.4729 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3753.0000 / 3993.0000 / 4144.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 122.2016 / 217.3574 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3754.0000 / 3975.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.0260 / 41.9522 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 3929.0000 / 4148.0000 / 4263.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 43.3850 / 131.6740 | 7.0000 / 9.0000 | 16.3% / 20.9% | 0.0000 | 3747.0000 / 3966.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 28.4211 / 66.8143 | 4.0000 / 10.0000 | 9.3% / 23.3% | 0.0000 | 3742.0000 / 4030.0000 / 4077.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 27.2698 / 126.3645 | 6.0000 / 13.0000 | 14.0% / 30.2% | 0.0000 | 3736.0000 / 4008.0000 / 4116.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 92.3956 / 313.0901 | 15.0000 / 12.0000 | 34.9% / 27.9% | 0.0000 | 3773.0000 / 3966.0000 / 4054.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 64.3743 / 143.5906 | 16.0000 / 14.0000 | 37.2% / 32.6% | 0.0000 | 3741.0000 / 3897.0000 / 4122.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
Learned periods sitting at their configured bound: period/donchian_period_2=60.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.042 (corr skip/tower=-0.902), h1=0.113 (corr skip/tower=-0.087), h2=0.032 (corr skip/tower=-0.675).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-31T00:51:00 .. 2026-04-10T08:21:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4485, long_above 0.5202, short_below 0.4866, median 0.5029. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.94% | +2.78 | +5.18% | 451 |
| buy and hold | +6.89% | +5.91 | +5.00% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.96% .. +7.28%) | +0.25% | +0.34 | | |

The random null enters at the strategy's rate (0.0471 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 67% of its seeds on net return, 66% on net Sharpe and 67% on gross return.
